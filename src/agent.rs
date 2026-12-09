use crate::config;
use crate::protocol;
use crate::model_server::{ModelClient};
use crate::events;
use crate::protocol::FunctionCallOutput;

use anyhow::{Context, Result, anyhow};

use crate::{protocol::ToolDefinition, tools::{Tool}};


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

    async fn sample(&self) -> Result<protocol::ModelResponse> {
        let payload = protocol::Payload {
            model: &self.config.model_path, 
            input: self.context.history(), 
            tools: &self.tool_definitions,
            max_output_tokens: self.config.max_output_tokens,
        };
        self.client.sample(&payload).await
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
        on_event: &mut dyn FnMut(events::AgentEvent)
    ) -> Result<()> {
        self.repair_history(); // function calls get aborted output, unresponded user messages get rolledback
        let run_start = self.context.history().len();
        self.context.append_to_history(protocol::TurnItem::User(protocol::UserMessage {role: String::from("user"), content: user_prompt}));
        on_event(events::AgentEvent::AgentStart);
        loop {
            on_event(events::AgentEvent::TurnStart);
            let try_response = self.sample().await;
            let response = match try_response {
                Ok(response) => response,
                Err(e) => {
                    on_event(events::AgentEvent::Error {message: format!("{e:#}")});
                    on_event(events::AgentEvent::TurnEnd);
                    if self.context.history().len() == run_start + 1 {
                        self.context.truncate_history(run_start);
                    }
                    break;
                }
            };

            let outputs = response.output;
            let last_is_function = matches!(outputs.last(), Some(protocol::OutputItem::FunctionCall { .. }));
            for output in outputs {
                self.context.append_to_history(protocol::TurnItem::Output(output.clone()));
                match &output {
                    protocol::OutputItem::Message {reasoning, content, .. } => {
                        if let Some(reasoning) = reasoning {
                            on_event(events::AgentEvent::Reasoning {text: reasoning.clone()});
                        }
                        let text = content.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("\n");
                        on_event(events::AgentEvent::AssistantMessageEnd { text });
                    }
                    protocol::OutputItem::Reasoning {summary, .. } => {
                        let text = summary.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join("\n");
                        on_event(events::AgentEvent::Reasoning { text });
                    }
                    protocol::OutputItem::FunctionCall {call_id, name, arguments, ..} => {
                        on_event(events::AgentEvent::ToolCallStart { name: name.clone(), args: arguments.clone() });
                        let try_result = self.run_tool(name, arguments).await;
                        let is_err = try_result.is_err();
                        let result = try_result.unwrap_or_else(|err| format!("ERROR: {err:#}"));
                        let function_call_output = protocol::FunctionCallOutput::from_call_id_and_output(call_id, &result);
                        on_event(events::AgentEvent::ToolCallEnd { name: name.clone(), output: result.clone(), is_error: is_err });
                        self.context.append_to_history(protocol::TurnItem::FunctionOutput(function_call_output));
                    }
                }
            }
            on_event(events::AgentEvent::TurnEnd);
            if !last_is_function {break;}
        }
        on_event(events::AgentEvent::AgentEnd);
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

    #[async_trait]
    impl ModelClient for MockClient {
        async fn sample(&self, _payload: &protocol::Payload<'_>) -> anyhow::Result<protocol::ModelResponse> {
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow!("mock ran out of responses"))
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
        let mut events = Vec::new();
        agent.run_loop("hi".to_string(), &mut |e| events.push(e)).await.unwrap();
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "echo".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd { name: "echo".into(), output: "hello".into(), is_error: false },
            AgentEvent::TurnEnd,
            AgentEvent::TurnStart,
            AgentEvent::AssistantMessageEnd { text: "done".into() },
            AgentEvent::TurnEnd,
            AgentEvent::AgentEnd,
        ]);
        assert_eq!(agent.context.history().len(), 4);
    }

    #[tokio::test]
    async fn run_failed_request() {
        let mut agent = test_agent(vec![]);
        let mut events = Vec::new();
        agent.run_loop("hi".to_string(), &mut |e| events.push(e)).await.unwrap();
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
        let mut events = Vec::new();
        agent.run_loop("hi".to_string(), &mut |e| events.push(e)).await.unwrap();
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
        let mut events = Vec::new();
        agent.run_loop("hi".to_string(), &mut |e| events.push(e)).await.unwrap();
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "unknown_tool".into(), args: r#"{"text": "hello"}"#.into()},
            AgentEvent::ToolCallEnd { name: "unknown_tool".into(), output: "ERROR: unknown tool unknown_tool".into(), is_error: true },
            AgentEvent::TurnEnd,
            AgentEvent::TurnStart,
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
        let mut events = Vec::new();
        let duration = std::time::Duration::from_millis(50);
        
        let _ = tokio::time::timeout(duration, agent.run_loop("hi".to_string(), &mut |e| events.push(e))).await;
        assert_eq!(events, vec![
            AgentEvent::AgentStart,
            AgentEvent::TurnStart,
            AgentEvent::ToolCallStart {name: "interrupted".into(), args: r#"{"text": "hello"}"#.into()},
        ]);
        agent.run_loop("hi".to_string(), &mut |e| events.push(e)).await.unwrap();
        assert!(matches!(agent.context.history().last(), Some(protocol::TurnItem::FunctionOutput(protocol::FunctionCallOutput { .. }))));
        if let Some(protocol::TurnItem::FunctionOutput(protocol::FunctionCallOutput { call_id, .. })) = agent.context.history().last() {
            assert_eq!(call_id.to_string(), "call_1".to_string());
        }

    }
}