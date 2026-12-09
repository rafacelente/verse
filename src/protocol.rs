use serde::{Serialize, Deserialize};
use std::{path::PathBuf};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    pub text: String,
    annotations: Vec<String>
}

#[derive(Serialize, Deserialize, Debug, Clone)]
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
    output: String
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




#[derive(Serialize, Deserialize, Debug, Clone)]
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
        encrypted_content: Option<String>
    }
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

#[derive(Serialize, Debug)]
pub struct Payload<'a> {
    pub model: &'a PathBuf,
    pub input: &'a [TurnItem],
    pub tools: &'a [ToolDefinition],
    pub max_output_tokens: u32,
}
