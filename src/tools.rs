use anyhow::Context;
use async_trait::async_trait;

use crate::protocol::ToolDefinition;


#[async_trait]
pub trait Tool {
    fn name(&self) -> &str;
    fn definition(&self) -> ToolDefinition;
    async fn execute(&self, args: &serde_json::Value) -> anyhow::Result<String>;
}

pub struct ShellTool;

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str { "shell" }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            kind: "function".to_string(),
            name: "shell".to_string(),
            description: "Run a shell command".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"]
            })),
        }
    }

    async fn execute(&self, args: &serde_json::Value) -> anyhow::Result<String> {
        let command = args.get("command").and_then(|v| v.as_str()).context("shell tool: missing 'command' argument.")?;
        let out = tokio::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(command)
            .output().await?;
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        Ok(format!("{code}\n{stdout}{stderr}"))
    }
    
}