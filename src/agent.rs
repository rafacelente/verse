use crate::config;
use crate::protocol;
use crate::model_server;
use crate::events;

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
}

pub struct Agent {
    config: config::Config,
    client: model_server::Endpoint,
    tools: Vec<Box<dyn Tool>>,
    tool_definitions: Vec<ToolDefinition>,
    context: AgentContext,
}

impl Agent {
    pub fn new(
        config: config::Config,
        tools: Vec<Box<dyn Tool>>,
    ) -> Self {
        let tool_definitions = tools.iter().map(|t| t.definition()).collect();
        let agent_context = AgentContext::new();
        let client = model_server::Endpoint::from_url(config.endpoint_url.clone());
        Self {
            config,
            client,
            tools,
            tool_definitions,
            context: agent_context
        }
    }

    fn sample(&self) -> Result<protocol::ModelResponse> {
        let payload = protocol::Payload {
            model: &self.config.model_path, 
            input: self.context.history(), 
            tools: &self.tool_definitions,
            max_output_tokens: self.config.max_output_tokens,
        };
        Ok(self.client.post(&payload)?)
    }

    pub fn run_loop(
        &mut self,
        user_prompt: String,
        on_event: &mut dyn FnMut(events::AgentEvent)
    ) -> Result<()> {
        self.context.append_to_history(protocol::TurnItem::User(protocol::UserMessage {role: String::from("user"), content: user_prompt}));
        on_event(events::AgentEvent::AgentStart);
        loop {
            on_event(events::AgentEvent::TurnStart);
            let try_response = self.sample();
            let response = match try_response {
                Ok(response) => response,
                Err(e) => {
                    on_event(events::AgentEvent::Error {message: format!("{e:#}")});
                    on_event(events::AgentEvent::TurnEnd);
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
                        on_event(events::AgentEvent::Reasoning { text: text});
                    }
                    protocol::OutputItem::FunctionCall {call_id, name, arguments, ..} => {
                        on_event(events::AgentEvent::ToolCallStart { name: name.clone(), args: arguments.clone() });
                        let try_result = self.tools.iter()
                                                        .find(|t| t.name() == name)
                                                        .ok_or_else(|| anyhow!("unknown tool {name}"))
                                                        .and_then(|tool| {
                                                            let args = serde_json::from_str(arguments)
                                                                    .with_context(|| format!("invalid arguments for tool {name}"))?;
                                                            tool.execute(&args)
                                                        });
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