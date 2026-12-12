use std::path::PathBuf;
use std::ops::Range;

use crate::config;
use crate::events::{AgentEvent};
use crate::protocol::{self, ItemKind, OutputItem, ToolDefinition};
use crate::tools::{Tool};
use crate::model_server::{StreamUpdate, ModelClient};
use crate::protocol::FunctionCallOutput;

use anyhow::{Context, Result, anyhow};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;


pub struct AgentContext {
    history: Vec<protocol::TurnItem>
}
impl AgentContext {
    fn new() -> Self {
        Self {history: Vec::new()}
    }
    pub fn history(&self) -> &[protocol::TurnItem] {
        &self.history
    }
    pub fn set_history(&mut self, history: Vec<protocol::TurnItem>) {
        self.history = history;
    }
    pub fn extend_history(&mut self, history: Vec<protocol::TurnItem>) {
        self.history.extend(history);
    }
    pub fn append_to_history(&mut self, turn: protocol::TurnItem) {
        self.history.push(turn);
    }
    pub fn truncate_history(&mut self, n: usize) {
        self.history.truncate(n)
    }
}

pub struct SystemPrompt {
    path: Option<PathBuf>,
    raw_system_prompt: String,
    size: usize,
}

impl SystemPrompt {
    fn from_path(path: PathBuf) -> Self {
        if let Ok(content) = std::fs::read_to_string(path.clone()) {
            let content_len = content.len();
            Self {
                path: Some(path),
                raw_system_prompt: content,
                size: content_len,
            }
        }
        else {
            Self {
                path: Some(path),
                raw_system_prompt: "".to_string(),
                size: 0usize,
            }
        }
    }

    fn from_str(content: String) -> Self {
        let size = content.len();
        Self {
            path: None,
            raw_system_prompt: content,
            size: size.into(),
        }
    }

    fn find_placeholders(&self) -> Vec<(Range<usize>, String)> {
        let s = &self.raw_system_prompt;
        let bytes = s.as_bytes();
        let mut placeholders = Vec::new();
        let mut stack: Vec<usize> = Vec::new();
        let mut i = 0;

        while i + 1 < bytes.len() {
            match (bytes[i], bytes[i+1]) {
                (b'{', b'{') => {
                    stack.push(i + 2);
                    i += 2;
                },
                (b'}', b'}') => {
                    if let Some(start) = stack.pop() {
                        placeholders.push((start..i, s[start..i].to_string()));
                    }
                    i += 2;
                },
                _ => {i += 1}
            }
        }
        placeholders.sort_by_key(|(range, _)| range.start);
        placeholders
    }
}

pub struct Agent {
    config: config::Config,
    client: Box<dyn ModelClient>,
    tools: Vec<Box<dyn Tool>>,
    tool_definitions: Vec<ToolDefinition>,
    context: AgentContext,
}

impl Agent {
    pub fn new(
        config: config::Config,
        client: Box<dyn ModelClient>,
        tools: Vec<Box<dyn Tool>>,
    ) -> Self {
        let tool_definitions = tools.iter().map(|t| t.definition()).collect();
        let agent_context = AgentContext::new();
        Self {
            config,
            client,
            tools,
            tool_definitions,
            context: agent_context
        }
    }

    async fn sample(&self, events: &mpsc::UnboundedSender<AgentEvent>) -> Result<protocol::ModelResponse> {
        let payload = protocol::Payload {
            model: &self.config.model_path, 
            input: self.context.history(), 
            tools: &self.tool_definitions,
            max_output_tokens: self.config.max_output_tokens,
            stream: true,
        };
        let mut on_delta = |delta: StreamUpdate| {
            let event = match delta {
                StreamUpdate::ItemStarted(ItemKind::Message) => AgentEvent::AssistantMessageStart,
                StreamUpdate::ItemStarted(ItemKind::Reasoning) => AgentEvent::ReasoningStart,
                StreamUpdate::Text(text) => AgentEvent::AssistantMessageDelta { text },
                StreamUpdate::Reasoning(text) => AgentEvent::ReasoningDelta { text },
                StreamUpdate::ItemDone(OutputItem::Message {content, ..}) => {
                    let text = content.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("\n");
                    AgentEvent::AssistantMessageEnd { text }
                },
                StreamUpdate::ItemDone(OutputItem::Reasoning {summary, ..}) => {
                    let text = summary.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("\n");
                    AgentEvent::ReasoningEnd { text }
                },
                StreamUpdate::ItemStarted(ItemKind::Other) | StreamUpdate::ItemDone(OutputItem::FunctionCall { .. }) => return,
            };
            let _ = events.send(event);
        };
        self.client.sample(&payload, &mut on_delta).await
    }

    async fn run_tool(&self, name: &str, arguments: &str) -> Result<String> {
        let tool = self.tools.iter()
            .find(|t| t.name() == name)
            .ok_or_else(|| anyhow!("unknown tool {name}"))?;
        let args = serde_json::from_str(arguments)
            .with_context(|| format!("invalid arguments for tool {name}"))?;
        tool.execute(&args).await
    }

    fn repair_history(&mut self) {
        match self.context.history().last() {
            Some(protocol::TurnItem::User(_)) => {
                let len = self.context.history().len();
                self.context.truncate_history(len - 1);
            },
            Some(protocol::TurnItem::Output(protocol::OutputItem::FunctionCall {call_id, .. })) => {
                let output = FunctionCallOutput::from_call_id_and_output(call_id, "aborted");
                self.context.append_to_history(protocol::TurnItem::FunctionOutput(output));
            },
            _ => {}
        }
    }

    pub async fn run_loop(
        &mut self,
        user_prompt: String,
        events: mpsc::UnboundedSender<AgentEvent>,
        cancel: CancellationToken,
    ) -> Result<()> {
        let emit = |event: AgentEvent| {let _ = events.send(event);};
        self.repair_history(); // function calls get aborted output, unresponded user messages get rolledback
        let run_start = self.context.history().len();
        self.context.append_to_history(protocol::TurnItem::User(protocol::UserMessage {role: String::from("user"), content: user_prompt}));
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
                    emit(AgentEvent::Error {message: format!("{err:#}")});
                    emit(AgentEvent::TurnEnd);
                    break;
                },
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
            let last_is_function = matches!(outputs.last(), Some(protocol::OutputItem::FunctionCall { .. }));
            for output in outputs {
                self.context.append_to_history(protocol::TurnItem::Output(output.clone()));
                if let protocol::OutputItem::FunctionCall {call_id, name, arguments, ..} = &output {
                    emit(AgentEvent::ToolCallStart { name: name.clone(), args: arguments.clone() });
                    let finished = tokio::select! {
                        result = self.run_tool(name, arguments) => Some(result),
                        _ = cancel.cancelled() => None,
                    };
                    let (result, is_err) = match &finished {
                        Some(Ok(output)) => (output.clone(), false),
                        Some(Err(err)) => (format!("ERROR: {err:#}"), true),
                        None => ("aborted".to_string(), true)
                    };
                    let function_call_output = protocol::FunctionCallOutput::from_call_id_and_output(call_id, &result);
                    emit(AgentEvent::ToolCallEnd { name: name.clone(), output: result.clone(), is_error: is_err });
                    self.context.append_to_history(protocol::TurnItem::FunctionOutput(function_call_output));

                    if finished.is_none() {
                        emit(AgentEvent::Interrupted);
                        emit(AgentEvent::TurnEnd);
                        break 'run
                    }
                }
            }
            emit(AgentEvent::TurnEnd);
            if !last_is_function {break;}
        }
        emit(AgentEvent::AgentEnd);
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{AgentEvent};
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
        async fn sample(&self, _payload: &protocol::Payload<'_>, on_delta: &mut (dyn FnMut(StreamUpdate) + Send)) -> anyhow::Result<protocol::ModelResponse> {
            let response = self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow!("mock ran out of responses"))?;

            for item in &response.output {
                let kind = match item {
                    OutputItem::Message {..} => ItemKind::Message,
                    OutputItem::Reasoning {..} => ItemKind::Reasoning,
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
        async fn sample(&self, _payload: &protocol::Payload<'_>, on_delta: &mut (dyn FnMut(StreamUpdate) + Send)) -> anyhow::Result<protocol::ModelResponse> {
            on_delta(StreamUpdate::ItemStarted(ItemKind::Message));
            on_delta(StreamUpdate::Text("par".to_string()));
            std::future::pending().await
        }
    }

    struct EchoTool;
    struct InterruptedTool;

    #[async_trait]
    impl Tool for EchoTool {
        fn name(&self) -> &str {"echo"}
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
        fn name(&self) -> &str {"interrupted"}
        fn definition(&self) -> ToolDefinition {
            ToolDefinition { 
                kind: "function".to_string(),
                name: "interrupted".to_string(),
                description: "function that is interrupted and doesn't return a function output".to_string(),
                parameters: None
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
        })).unwrap()
    }

    fn test_agent(responses: Vec<protocol::ModelResponse>) -> Agent {
        let config = config::Config {
            model_path: "mock".into(),
            endpoint_url: "http://localhost".parse().unwrap(),
            max_context_length: 1000,
            max_output_tokens: 100,
        };
        let client = MockClient {responses: Mutex::new(responses.into()) };
        Agent::new(config, Box::new(client), vec![Box::new(EchoTool), Box::new(InterruptedTool)])
    }

    fn agent_with_client(client: Box<dyn ModelClient>) -> Agent {
        let config = config::Config {
            model_path: "mock".into(),
            endpoint_url: "http://localhost".parse().unwrap(),
            max_context_length: 1000,
            max_output_tokens: 100,
        };
        Agent::new(config, client, vec![])
    }

    async fn run(agent: &mut Agent, prompt: &str, cancel: Option<CancellationToken>) -> Vec<AgentEvent> {
        let cancel = cancel.unwrap_or_default();
        let mut events = Vec::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        agent.run_loop(prompt.to_string(), tx, cancel).await.unwrap();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn runs_a_tool_call_then_finishes_on_message() {
        let mut agent = test_agent(vec![
            response(json!([
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "echo", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
            response(json!([{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }]))
        ]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "echo".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd { name: "echo".into(), output: "hello".into(), is_error: false },
            AgentEvent::TurnEnd,
            AgentEvent::TurnStart,
            AgentEvent::AssistantMessageStart,
            AgentEvent::AssistantMessageEnd { text: "done".into() },
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
        assert_eq!(agent.context.history().len(), 4);
    }

    #[tokio::test]
    async fn run_failed_request() {
        let mut agent = test_agent(vec![]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::Error {message: "mock ran out of responses".into()},
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
        assert_eq!(agent.context.history().len(), 0);
    }

    #[tokio::test]
    async fn run_failed_request_after_tool() {
        let mut agent = test_agent(vec![
            response(json!([
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "echo", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
        ]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "echo".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd { name: "echo".into(), output: "hello".into(), is_error: false },
            AgentEvent::TurnEnd,
            AgentEvent::TurnStart,
            AgentEvent::Error {message: "mock ran out of responses".into()},
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
        assert_eq!(agent.context.history().len(), 3);
        assert!(matches!(
            agent.context.history().last(),
            Some(protocol::TurnItem::FunctionOutput(_))
        ));
    }

    #[tokio::test]
    async fn run_unknown_tool() {
        let mut agent = test_agent(vec![
            response(json!([
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "unknown_tool", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
            response(json!([{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }]))
        ]);
        let events = run(&mut agent, "hi", None).await;
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "unknown_tool".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd { name: "unknown_tool".into(), output: "ERROR: unknown tool unknown_tool".into(), is_error: true },
            AgentEvent::TurnEnd,
            AgentEvent::TurnStart,
            AgentEvent::AssistantMessageStart,
            AgentEvent::AssistantMessageEnd { text: "done".into() },
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
    }

    #[tokio::test]
    async fn run_failed_function_call_injects_aborted_response() {
        let mut agent = test_agent(vec![
            response(json!([
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "interrupted", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
        ]);
        let duration = std::time::Duration::from_millis(50);
        let cancel = CancellationToken::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut events = Vec::new();
        
        let dropped= tokio::time::timeout(duration, agent.run_loop("hi".to_string(), tx, cancel)).await;
        assert!(dropped.is_err());

        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "interrupted".into(), args: r#"{"text": "hello"}"#.into()},
        ]);
        let _ = run(&mut agent, "hi", None).await;
        assert!(matches!(agent.context.history().last(), Some(protocol::TurnItem::FunctionOutput(protocol::FunctionCallOutput { .. }))));
        if let Some(protocol::TurnItem::FunctionOutput(protocol::FunctionCallOutput { call_id, .. })) = agent.context.history().last() {
            assert_eq!(call_id.to_string(), "call_1".to_string());
        }

    }

    #[tokio::test]
    async fn run_cancelled_tool_call() {
        let mut agent = test_agent(vec![
            response(json!([
                {
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "interrupted", "arguments": r#"{"text": "hello"}"#, "status": "completed"
                }])),
        ]);
        let cancel = CancellationToken::new();
        let task = tokio::spawn( {
            let cancel = cancel.clone();
            async move {
                run(&mut agent, "hi", Some(cancel)).await
        }});

        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
        cancel.cancel();

        let events = task.await.unwrap();
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "interrupted".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd {name: "interrupted".into(), output: "aborted".into(), is_error: true},
            AgentEvent::Interrupted,
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);

    }

    #[tokio::test]
    async fn cancel_during_a_request_rolls_back_the_prompt() {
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
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::AssistantMessageStart,
            AgentEvent::AssistantMessageDelta { text: "par".into() },
            AgentEvent::Interrupted,
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
        assert_eq!(agent.context.history().len(), 0);
    }

    #[test]
    fn test_find_placeholders() {
        let test_system_prompt = SystemPrompt::from_str("
            Hello hello hello {{cwd}} {{test}}, how are you {{leklek}}
        ".to_string());

        let result = test_system_prompt.find_placeholders();
        let names: Vec<&str> = result.iter().map(|(_, name)| name.as_str()).collect();
        
        assert_eq!(names, vec!["cwd", "test", "leklek"]);
    }


}