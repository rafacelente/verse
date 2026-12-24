use anyhow::Context;
use async_trait::async_trait;

use crate::protocol::ToolDefinition;

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn definition(&self) -> ToolDefinition;
    async fn execute(&self, args: &serde_json::Value) -> anyhow::Result<String>;
}

pub struct ShellTool {
    pub timeout: std::time::Duration,
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        "shell"
    }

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
        let command = args
            .get("command")
            .and_then(|v| v.as_str())
            .context("shell tool: missing 'command' argument.")?;
        let mut cmd = tokio::process::Command::new("/bin/sh");
        cmd.arg("-c").arg(command).kill_on_drop(true);
        let out = tokio::time::timeout(self.timeout, cmd.output())
            .await
            .with_context(|| format!("command timed out after {:?}", self.timeout))??;
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        Ok(format!("{code}\n{stdout}{stderr}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMEOUT_MILISECS: u64 = 50;
    const SHELL_TOOL: ShellTool = ShellTool {
        timeout: std::time::Duration::from_millis(TIMEOUT_MILISECS),
    };

    #[tokio::test]
    async fn test_timeout() {
        let args = serde_json::from_str(r#"{"command": "sleep 5"}"#).unwrap();
        let err = SHELL_TOOL.execute(&args).await.unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("command timed out after {TIMEOUT_MILISECS}ms")
        );
    }
}
