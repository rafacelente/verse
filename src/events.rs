#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    AgentStart,
    TurnStart,
    AssistantMessageStart,
    AssistantMessageDelta {
        text: String,
    },
    AssistantMessageEnd {
        text: String,
    },
    ReasoningStart,
    ReasoningDelta {
        text: String,
    },
    ReasoningEnd {
        text: String,
    },
    ToolCallStart {
        name: String,
        args: String,
    },
    ToolCallUpdate,
    ToolCallEnd {
        name: String,
        output: String,
        is_error: bool,
    },
    TurnEnd,
    AgentEnd,
    Interrupted,
    Error {
        message: String,
    },
}
