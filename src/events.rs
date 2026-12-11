#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    AgentStart,
    TurnStart,
    AssistantMessageStart,
    AssistantMessageEnd {
        text: String,
    },
    Reasoning {
        text: String
    },
    ToolCallStart {
        name: String, args: String,
    },
    ToolCallUpdate,
    ToolCallEnd {
        name: String, output: String,
        is_error: bool,
    },
    TurnEnd,
    AgentEnd,
    Interrupted,
    Error { message: String },
}