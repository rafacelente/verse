use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    pub text: String,
    annotations: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SummaryPart {
    #[serde(rename = "type")]
    kind: String,
    pub text: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct FunctionCallOutput {
    #[serde(rename = "type")]
    kind: String,
    pub call_id: String,
    output: String,
}

impl FunctionCallOutput {
    pub fn from_call_id_and_output(call_id: &str, output: &str) -> Self {
        Self {
            kind: String::from("function_call_output"),
            call_id: String::from(call_id),
            output: String::from(output),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(tag = "type")]
pub enum OutputItem {
    #[serde(rename = "message")]
    Message {
        id: String,
        role: String,
        reasoning: Option<String>,
        tool_calls: Option<serde_json::Value>,
        tool_call_id: Option<String>,
        name: Option<String>,
        status: String,
        content: Vec<ContentPart>,
    },
    #[serde(rename = "function_call")]
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        status: String,
    },
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        summary: Vec<SummaryPart>,
        #[serde(skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
}

#[derive(Deserialize, Debug, Clone, Copy, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ItemKind {
    Message,
    Reasoning,
    #[serde(other)]
    Other,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ModelResponse {
    id: String,
    object: String,
    created_at: u32,
    status: String,
    error: Option<serde_json::Value>,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    model: String,
    pub output: Vec<OutputItem>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct UserMessage {
    pub role: String,
    pub content: String,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(untagged)]
pub enum TurnItem {
    User(UserMessage),
    Output(OutputItem),
    FunctionOutput(FunctionCallOutput),
}

#[derive(Serialize, Debug)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type")]
pub enum StreamEvent {
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta { delta: String },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ReasoningDelta { delta: String },
    #[serde(rename = "response.completed")]
    Completed { response: ModelResponse },
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded { item: ItemKind },
    #[serde(rename = "response.output_item.done")]
    OutputItemDone { item: OutputItem },
    #[serde(other)]
    Other,
}

#[derive(Serialize, Debug)]
pub struct Payload<'a> {
    pub model: &'a PathBuf,
    pub input: &'a [TurnItem],
    pub tools: &'a [ToolDefinition],
    pub max_output_tokens: u32,
    pub stream: bool,
    pub instructions: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(json: &str) -> StreamEvent {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn parses_item_done_with_full_item() {
        let parsed = event(
            r#"{"type": "response.output_item.done", "output_index": 1,
            "item": {"id": "msg_1", "role": "assistant", "status": "completed", "type": "message",
                "content": [{"annotations": [], "logprobs": [], "text": "Hey!", "type": "output_text"}]}}"#,
        );
        let StreamEvent::OutputItemDone {
            item: OutputItem::Message { content, .. },
        } = parsed
        else {
            panic!("expected a finished message, got {parsed:?}");
        };
        assert_eq!(content[0].text, "Hey!");
    }

    #[test]
    fn parses_item_added_with_a_partial_item() {
        let parsed = event(
            r#"{"type": "response.output_item.added", "output_index": 0,
            "item": {"id": "rs_1", "summary": [], "type": "reasoning"}}"#,
        );
        assert!(matches!(
            parsed,
            StreamEvent::OutputItemAdded {
                item: ItemKind::Reasoning
            }
        ));
    }

    #[test]
    fn ignores_events_it_does_not_know() {
        assert!(matches!(
            event(r#"{"type": "response.content_part.added", "part": {}}"#),
            StreamEvent::Other
        ));
    }
}
