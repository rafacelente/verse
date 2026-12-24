use std::path::Path;

use crate::config;
use crate::events::AgentEvent;
use crate::model_server::{ModelClient, StreamUpdate};
use crate::protocol::FunctionCallOutput;
use crate::protocol::{self, ItemKind, OutputItem, ToolDefinition, TurnItem};
use crate::session::{RestoredPath, SessionLine, SessionWriter};
use crate::tools::Tool;

use anyhow::{Context, Result, anyhow};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub struct AgentContext {
    history: Vec<TurnItem>,
    ids: Vec<u64>,
    session_writer: Option<SessionWriter>,
    next_id: u64,
}
impl AgentContext {
    pub fn new(session_writer: Option<SessionWriter>) -> Self {
        Self {
            history: Vec::new(),
            ids: Vec::new(),
            session_writer,
            next_id: 1u64,
        }
    }

    pub fn from_history(
        restored_path: RestoredPath,
        session_writer: Option<SessionWriter>,
    ) -> Self {
        Self {
            history: restored_path.history,
            ids: restored_path.ids,
            session_writer,
            next_id: restored_path.next_id,
        }
    }

    pub fn history(&self) -> &[TurnItem] {
        &self.history
    }

    async fn append_to_history(&mut self, turn: TurnItem) -> Result<()> {
        let id = self.next_id;
        self.next_id += 1;
        let parent = self.ids.last().copied();
        if let Some(writer) = &mut self.session_writer {
            writer
                .append(&SessionLine::Entry {
                    id,
                    parent,
                    item: &turn,
                })
                .await?;
        }
        self.history.push(turn);
        self.ids.push(id);
        Ok(())
    }

    fn truncate_history(&mut self, n: usize) {
        self.history.truncate(n);
        self.ids.truncate(n);
    }

    async fn repair_history(&mut self) -> Result<()> {
        match self.history().last() {
            Some(protocol::TurnItem::User(_)) => {
                let len = self.history().len();
                self.truncate_history(len - 1);
            }
            Some(protocol::TurnItem::Output(protocol::OutputItem::FunctionCall {
                call_id,
                ..
            })) => {
                let output = FunctionCallOutput::from_call_id_and_output(call_id, "aborted");
                self.append_to_history(protocol::TurnItem::FunctionOutput(output))
                    .await?;
            }
            _ => {}
        }
        Ok(())
    }
}

pub struct SystemPrompt {
    text: String,
}

impl SystemPrompt {
    pub fn from_text(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }

    pub fn from_path(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read system prompt at {}", path.display()))?;
        Ok(Self { text })
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

impl Default for SystemPrompt {
    fn default() -> Self {
        Self::from_text(include_str!("prompts/system_prompt.md"))
    }
}

pub struct Agent {
    config: config::Config,
    client: Box<dyn ModelClient>,
    tools: Vec<Box<dyn Tool>>,
    tool_definitions: Vec<ToolDefinition>,
    context: AgentContext,
    system_prompt: SystemPrompt,
}

impl Agent {
    pub fn new(
        config: config::Config,
        client: Box<dyn ModelClient>,
        tools: Vec<Box<dyn Tool>>,
        system_prompt: SystemPrompt,
        agent_context: AgentContext,
    ) -> Self {
        let tool_definitions = tools.iter().map(|t| t.definition()).collect();
        Self {
            config,
            client,
            tools,
            tool_definitions,
            context: agent_context,
            system_prompt,
        }
    }

    async fn sample(
        &self,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<protocol::ModelResponse> {
        let payload = protocol::Payload {
            model: &self.config.model_path,
            input: self.context.history(),
            tools: &self.tool_definitions,
            max_output_tokens: self.config.max_output_tokens,
            stream: true,
            instructions: self.system_prompt.text(),
        };
        let mut on_delta = |delta: StreamUpdate| {
            let event = match delta {
                StreamUpdate::ItemStarted(ItemKind::Message) => AgentEvent::AssistantMessageStart,
                StreamUpdate::ItemStarted(ItemKind::Reasoning) => AgentEvent::ReasoningStart,
                StreamUpdate::Text(text) => AgentEvent::AssistantMessageDelta { text },
                StreamUpdate::Reasoning(text) => AgentEvent::ReasoningDelta { text },
                StreamUpdate::ItemDone(OutputItem::Message { content, .. }) => {
                    let text = content
                        .iter()
                        .map(|p| p.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    AgentEvent::AssistantMessageEnd { text }
                }
                StreamUpdate::ItemDone(OutputItem::Reasoning { summary, .. }) => {
                    let text = summary
                        .iter()
                        .map(|p| p.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    AgentEvent::ReasoningEnd { text }
                }
                StreamUpdate::ItemStarted(ItemKind::Other)
                | StreamUpdate::ItemDone(OutputItem::FunctionCall { .. }) => return,
            };
            let _ = events.send(event);
        };
        self.client.sample(&payload, &mut on_delta).await
    }

    async fn run_tool(&self, name: &str, arguments: &str) -> Result<String> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.name() == name)
            .ok_or_else(|| anyhow!("unknown tool {name}"))?;
        let args = serde_json::from_str(arguments)
            .with_context(|| format!("invalid arguments for tool {name}"))?;
        tool.execute(&args).await
    }

    pub async fn run_loop(
        &mut self,
        user_prompt: String,
        events: mpsc::UnboundedSender<AgentEvent>,
        cancel: CancellationToken,
    ) -> Result<()> {
        let emit = |event: AgentEvent| {
            let _ = events.send(event);
        };
        self.context.repair_history().await?; // function calls get aborted output, unresponded user messages get rolledback
        let run_start = self.context.history().len();
        self.context
            .append_to_history(protocol::TurnItem::User(protocol::UserMessage {
                role: String::from("user"),
                content: user_prompt,
            }))
            .await?;
        emit(AgentEvent::AgentStart);
        'run: loop {
            emit(AgentEvent::TurnStart);
            let sampled = tokio::select! {
                response = self.sample(&events) => Some(response),
                _ = cancel.cancelled() => None,
            };

            let response = match sampled {
                Some(Ok(res)) => res,
                Some(Err(err)) => {
                    if self.context.history().len() == run_start + 1 {
                        self.context.truncate_history(run_start);
                    }
                    emit(AgentEvent::Error {
                        message: format!("{err:#}"),
                    });
                    emit(AgentEvent::TurnEnd);
                    break;
                }
                None => {
                    if self.context.history().len() == run_start + 1 {
                        self.context.truncate_history(run_start);
                    }
                    emit(AgentEvent::Interrupted);
                    emit(AgentEvent::TurnEnd);
                    break;
                }
            };

            let outputs = response.output;
            let last_is_function = matches!(
                outputs.last(),
                Some(protocol::OutputItem::FunctionCall { .. })
            );
            for output in outputs {
                self.context
                    .append_to_history(protocol::TurnItem::Output(output.clone()))
                    .await?;
                if let protocol::OutputItem::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                } = &output
                {
                    emit(AgentEvent::ToolCallStart {
                        name: name.clone(),
                        args: arguments.clone(),
                    });
                    let finished = tokio::select! {
                        result = self.run_tool(name, arguments) => Some(result),
                        _ = cancel.cancelled() => None,
                    };
                    let (result, is_err) = match &finished {
                        Some(Ok(output)) => (output.clone(), false),
                        Some(Err(err)) => (format!("ERROR: {err:#}"), true),
                        None => ("aborted".to_string(), true),
                    };
                    let function_call_output =
                        protocol::FunctionCallOutput::from_call_id_and_output(call_id, &result);
                    emit(AgentEvent::ToolCallEnd {
                        name: name.clone(),
                        output: result.clone(),
                        is_error: is_err,
                    });
                    self.context
                        .append_to_history(protocol::TurnItem::FunctionOutput(function_call_output))
                        .await?;

                    if finished.is_none() {
                        emit(AgentEvent::Interrupted);
                        emit(AgentEvent::TurnEnd);
                        break 'run;
                    }
                }
            }
            emit(AgentEvent::TurnEnd);
            if !last_is_function {
                break;
            }
        }
        emit(AgentEvent::AgentEnd);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::AgentEvent;
    use async_trait::async_trait;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    struct MockClient {
        responses: Mutex<VecDeque<protocol::ModelResponse>>,
    }

    struct HangingClient;

    #[async_trait]
    impl ModelClient for MockClient {
        async fn sample(
            &self,
            _payload: &protocol::Payload<'_>,
            on_delta: &mut (dyn FnMut(StreamUpdate) + Send),
        ) -> anyhow::Result<protocol::ModelResponse> {
            let response = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow!("mock ran out of responses"))?;

            for item in &response.output {
                let kind = match item {
                    OutputItem::Message { .. } => ItemKind::Message,
                    OutputItem::Reasoning { .. } => ItemKind::Reasoning,
                    OutputItem::FunctionCall { .. } => ItemKind::Other,
                };
                on_delta(StreamUpdate::ItemStarted(kind));
                on_delta(StreamUpdate::ItemDone(item.clone()));
            }
            Ok(response)
        }
    }

    #[async_trait]
    impl ModelClient for HangingClient {
        async fn sample(
            &self,
            _payload: &protocol::Payload<'_>,
            on_delta: &mut (dyn FnMut(StreamUpdate) + Send),
        ) -> anyhow::Result<protocol::ModelResponse> {
            on_delta(StreamUpdate::ItemStarted(ItemKind::Message));
            on_delta(StreamUpdate::Text("par".to_string()));
            std::future::pending().await
        }
    }

    struct EchoTool;
    struct InterruptedTool;

    #[async_trait]
    impl Tool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                kind: "function".to_string(),
                name: "echo".to_string(),
                description: "Echo the text back".to_string(),
                parameters: None,
            }
        }
        async fn execute(&self, args: &serde_json::Value) -> anyhow::Result<String> {
            Ok(args["text"].as_str().unwrap_or_default().to_string())
        }
    }

    #[async_trait]
    impl Tool for InterruptedTool {
        fn name(&self) -> &str {
            "interrupted"
        }
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                kind: "function".to_string(),
                name: "interrupted".to_string(),
                description: "function that is interrupted and doesn't return a function output"
                    .to_string(),
                parameters: None,
            }
        }
        async fn execute(&self, _: &serde_json::Value) -> anyhow::Result<String> {
            std::future::pending::<()>().await;
            Ok("hello".to_string())
        }
    }

    fn response(output: serde_json::Value) -> protocol::ModelResponse {
        serde_json::from_value(json!({
            "id": "resp_1", "object": "response", "created_at": 0,
            "status": "completed", "model": "mock", "output": output
        }))
        .unwrap()
    }

    fn test_agent(responses: Vec<protocol::ModelResponse>) -> Agent {
        test_agent_with_context(responses, AgentContext::new(None))
    }

    fn test_agent_with_context(
        responses: Vec<protocol::ModelResponse>,
        agent_context: AgentContext,
    ) -> Agent {
        let config = config::Config {
            model_path: "mock".into(),
            endpoint_url: "http://localhost".parse().unwrap(),
            max_context_length: 1000,
            max_output_tokens: 100,
            system_prompt_path: None,
        };
        let client = MockClient {
            responses: Mutex::new(responses.into()),
        };
        Agent::new(
            config,
            Box::new(client),
            vec![Box::new(EchoTool), Box::new(InterruptedTool)],
            SystemPrompt::from_text("Hello"),
            agent_context,
        )
    }

    fn agent_with_client(client: Box<dyn ModelClient>) -> Agent {
        let config = config::Config {
            model_path: "mock".into(),
            endpoint_url: "http://localhost".parse().unwrap(),
            max_context_length: 1000,
            max_output_tokens: 100,
            system_prompt_path: None,
        };
        let agent_context = AgentContext::new(None);
        Agent::new(
            config,
            client,
            vec![],
            SystemPrompt::from_text("Hello"),
            agent_context,
        )
    }

    async fn run(
        agent: &mut Agent,
        prompt: &str,
        cancel: Option<CancellationToken>,
    ) -> Vec<AgentEvent> {
        let cancel = cancel.unwrap_or_default();
        let mut events = Vec::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        agent
            .run_loop(prompt.to_string(), tx, cancel)
            .await
            .unwrap();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn runs_a_tool_call_then_finishes_on_message() -> Result<()> {
        let mut agent = test_agent(vec![
            response(json!([
            {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "echo", "arguments": r#"{"text": "hello"}"#, "status": "completed"
            }])),
            response(json!([{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }])),
        ]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::ToolCallStart {
                    name: "echo".into(),
                    args: r#"{"text": "hello"}"#.into()
                },
                AgentEvent::ToolCallEnd {
                    name: "echo".into(),
                    output: "hello".into(),
                    is_error: false
                },
                AgentEvent::TurnEnd,
                AgentEvent::TurnStart,
                AgentEvent::AssistantMessageStart,
                AgentEvent::AssistantMessageEnd {
                    text: "done".into()
                },
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        assert_eq!(agent.context.history().len(), 4);
        Ok(())
    }

    #[tokio::test]
    async fn run_failed_request() -> Result<()> {
        let mut agent = test_agent(vec![]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::Error {
                    message: "mock ran out of responses".into()
                },
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        assert_eq!(agent.context.history().len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn run_failed_request_after_tool() -> Result<()> {
        let mut agent = test_agent(vec![response(json!([
        {
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "echo", "arguments": r#"{"text": "hello"}"#, "status": "completed"
        }]))]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::ToolCallStart {
                    name: "echo".into(),
                    args: r#"{"text": "hello"}"#.into()
                },
                AgentEvent::ToolCallEnd {
                    name: "echo".into(),
                    output: "hello".into(),
                    is_error: false
                },
                AgentEvent::TurnEnd,
                AgentEvent::TurnStart,
                AgentEvent::Error {
                    message: "mock ran out of responses".into()
                },
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        assert_eq!(agent.context.history().len(), 3);
        assert!(matches!(
            agent.context.history().last(),
            Some(protocol::TurnItem::FunctionOutput(_))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn run_unknown_tool() -> Result<()> {
        let mut agent = test_agent(vec![
            response(json!([
            {
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "unknown_tool", "arguments": r#"{"text": "hello"}"#, "status": "completed"
            }])),
            response(json!([{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }])),
        ]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::ToolCallStart {
                    name: "unknown_tool".into(),
                    args: r#"{"text": "hello"}"#.into()
                },
                AgentEvent::ToolCallEnd {
                    name: "unknown_tool".into(),
                    output: "ERROR: unknown tool unknown_tool".into(),
                    is_error: true
                },
                AgentEvent::TurnEnd,
                AgentEvent::TurnStart,
                AgentEvent::AssistantMessageStart,
                AgentEvent::AssistantMessageEnd {
                    text: "done".into()
                },
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn run_failed_function_call_injects_aborted_response() -> Result<()> {
        let mut agent = test_agent(vec![response(json!([
        {
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "interrupted", "arguments": r#"{"text": "hello"}"#, "status": "completed"
        }]))]);
        let duration = std::time::Duration::from_millis(50);
        let cancel = CancellationToken::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut events = Vec::new();

        let dropped =
            tokio::time::timeout(duration, agent.run_loop("hi".to_string(), tx, cancel)).await;
        assert!(dropped.is_err());

        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::ToolCallStart {
                    name: "interrupted".into(),
                    args: r#"{"text": "hello"}"#.into()
                },
            ]
        );
        let _ = run(&mut agent, "hi", None).await;
        assert!(matches!(
            agent.context.history().last(),
            Some(protocol::TurnItem::FunctionOutput(
                protocol::FunctionCallOutput { .. }
            ))
        ));
        if let Some(protocol::TurnItem::FunctionOutput(protocol::FunctionCallOutput {
            call_id,
            ..
        })) = agent.context.history().last()
        {
            assert_eq!(call_id.to_string(), "call_1".to_string());
        }
        Ok(())
    }

    #[tokio::test]
    async fn run_cancelled_tool_call() -> Result<()> {
        let mut agent = test_agent(vec![response(json!([
        {
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "interrupted", "arguments": r#"{"text": "hello"}"#, "status": "completed"
        }]))]);
        let cancel = CancellationToken::new();
        let task = tokio::spawn({
            let cancel = cancel.clone();
            async move { run(&mut agent, "hi", Some(cancel)).await }
        });

        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
        cancel.cancel();

        let events = task.await.unwrap();
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::ToolCallStart {
                    name: "interrupted".into(),
                    args: r#"{"text": "hello"}"#.into()
                },
                AgentEvent::ToolCallEnd {
                    name: "interrupted".into(),
                    output: "aborted".into(),
                    is_error: true
                },
                AgentEvent::Interrupted,
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn cancel_during_a_request_rolls_back_the_prompt() -> Result<()> {
        let mut agent = agent_with_client(Box::new(HangingClient));
        let cancel = CancellationToken::new();
        let task = tokio::spawn({
            let cancel = cancel.clone();
            async move {
                let events = run(&mut agent, "hi", Some(cancel)).await;
                (agent, events)
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        cancel.cancel();
        let (agent, events) = task.await.unwrap();
        assert_eq!(
            events,
            vec![
                AgentEvent::AgentStart,
                AgentEvent::TurnStart,
                AgentEvent::AssistantMessageStart,
                AgentEvent::AssistantMessageDelta { text: "par".into() },
                AgentEvent::Interrupted,
                AgentEvent::TurnEnd,
                AgentEvent::AgentEnd,
            ]
        );
        assert_eq!(agent.context.history().len(), 0);
        Ok(())
    }

    fn message(text: &str) -> protocol::ModelResponse {
        response(json!([{
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }]))
    }

    async fn file_links(dir: &Path, id: uuid::Uuid) -> Result<Vec<(u64, Option<u64>)>> {
        let lines = crate::session::read_session(&dir.join(format!("{id}.jsonl"))).await?;
        Ok(lines
            .into_iter()
            .filter_map(|line| match line {
                SessionLine::Entry { id, parent, .. } => Some((id, parent)),
                SessionLine::Session { .. } => None,
            })
            .collect())
    }

    #[tokio::test]
    async fn resume_restores_the_conversation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (writer, id) = SessionWriter::create(dir.path(), Path::new("/")).await?;
        let mut agent = test_agent_with_context(
            vec![
                response(json!([{
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "echo", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
                message("done"),
            ],
            AgentContext::new(Some(writer)),
        );
        run(&mut agent, "hi", None).await;
        drop(agent);

        let (writer, restored) = SessionWriter::resume(dir.path(), id).await?;
        assert_eq!(restored.ids, vec![1, 2, 3, 4]);
        assert_eq!(restored.next_id, 5);

        let mut agent = test_agent_with_context(
            vec![message("again")],
            AgentContext::from_history(restored, Some(writer)),
        );
        run(&mut agent, "more", None).await;
        assert_eq!(agent.context.history().len(), 6);
        assert_eq!(
            file_links(dir.path(), id).await?,
            vec![
                (1, None),
                (2, Some(1)),
                (3, Some(2)),
                (4, Some(3)),
                (5, Some(4)),
                (6, Some(5)),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn resume_after_a_rolled_back_prompt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (writer, id) = SessionWriter::create(dir.path(), Path::new("/")).await?;
        // No responses: the first request fails and the prompt is rolled back in memory,
        // but its line stays in the file.
        let mut agent = test_agent_with_context(vec![], AgentContext::new(Some(writer)));
        run(&mut agent, "lost", None).await;
        assert_eq!(agent.context.history().len(), 0);
        drop(agent);

        let (writer, restored) = SessionWriter::resume(dir.path(), id).await?;
        assert_eq!(restored.ids, vec![1]);

        let mut agent = test_agent_with_context(
            vec![message("ok")],
            AgentContext::from_history(restored, Some(writer)),
        );
        run(&mut agent, "again", None).await;
        assert_eq!(agent.context.history().len(), 2);
        assert_eq!(
            file_links(dir.path(), id).await?,
            vec![(1, None), (2, None), (3, Some(2))]
        );
        drop(agent);

        let (_, restored) = SessionWriter::resume(dir.path(), id).await?;
        assert_eq!(restored.ids, vec![2, 3]);
        Ok(())
    }

    #[tokio::test]
    async fn resume_after_dying_mid_tool() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (writer, id) = SessionWriter::create(dir.path(), Path::new("/")).await?;
        let mut agent = test_agent_with_context(
            vec![response(json!([{
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "interrupted", "arguments": "{}", "status": "completed"
            }]))],
            AgentContext::new(Some(writer)),
        );
        let (tx, _rx) = mpsc::unbounded_channel();
        let dropped = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            agent.run_loop("hi".to_string(), tx, CancellationToken::new()),
        )
        .await;
        assert!(dropped.is_err());
        drop(agent);

        let (writer, restored) = SessionWriter::resume(dir.path(), id).await?;
        assert_eq!(restored.ids, vec![1, 2]);

        let mut agent = test_agent_with_context(
            vec![message("ok")],
            AgentContext::from_history(restored, Some(writer)),
        );
        run(&mut agent, "again", None).await;
        assert_eq!(agent.context.history().len(), 5);
        assert!(matches!(
            &agent.context.history()[2],
            TurnItem::FunctionOutput(output) if output.call_id == "call_1"
        ));
        assert_eq!(
            file_links(dir.path(), id).await?,
            vec![
                (1, None),
                (2, Some(1)),
                (3, Some(2)),
                (4, Some(3)),
                (5, Some(4)),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn resume_fails_on_a_cut_off_last_line() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (writer, id) = SessionWriter::create(dir.path(), Path::new("/")).await?;
        let mut agent =
            test_agent_with_context(vec![message("done")], AgentContext::new(Some(writer)));
        run(&mut agent, "hi", None).await;
        drop(agent);

        let path = dir.path().join(format!("{id}.jsonl"));
        let mut text = std::fs::read_to_string(&path)?;
        text.push_str(r#"{"type":"entry","id":3,"par"#);
        std::fs::write(&path, text)?;

        let err = SessionWriter::resume(dir.path(), id)
            .await
            .err()
            .expect("a cut-off line should fail");
        assert!(format!("{err:#}").starts_with("invalid session line 4"));
        Ok(())
    }

    #[tokio::test]
    async fn resume_fails_on_an_unknown_id() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let err = SessionWriter::resume(dir.path(), uuid::Uuid::now_v7())
            .await
            .err()
            .expect("an unknown id should fail");
        assert!(format!("{err:#}").starts_with("failed to open session file"));
        Ok(())
    }
}
