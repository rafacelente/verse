use std::io::{self, Write};
use std::path::Path;

use clap::Parser;
use uuid::Uuid;

use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;

use anyhow::{Context, Result};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use verse::agent::{Agent, AgentContext, SystemPrompt};
use verse::config;
use verse::events::AgentEvent;
use verse::model_server::Endpoint;
use verse::session::SessionWriter;
use verse::tools::{ShellTool, Tool};

#[derive(Parser, Debug)]
#[command(version, about, long_about=None)]
struct Args {
    #[arg(long)]
    resume: Option<Uuid>, // TODO: --continue
}

enum Prompt {
    Line(String),
    Quit,
    Continue,
}

fn read_prompt(rl: &mut DefaultEditor) -> rustyline::Result<Prompt> {
    match rl.readline("> ") {
        Ok(line) => {
            if line.trim().is_empty() {
                return Ok(Prompt::Continue);
            }
            rl.add_history_entry(line.as_str())?;
            Ok(Prompt::Line(line))
        }
        Err(ReadlineError::Interrupted) | Err(ReadlineError::Eof) => Ok(Prompt::Quit),
        Err(err) => Err(err),
    }
}

fn render(event: AgentEvent) {
    match event {
        AgentEvent::ReasoningStart => {
            println!("\n--------------- Reasoning Start ------------------------")
        }
        AgentEvent::ReasoningEnd { .. } => {
            println!("\n---------------- Reasoning End -------------------------");
        }
        AgentEvent::ReasoningDelta { text } => {
            print!("{text}");
            let _ = io::stdout().flush();
        }
        AgentEvent::AssistantMessageStart => {
            println!("\n------------------ Message Start -------------------");
        }
        AgentEvent::AssistantMessageEnd { .. } => {
            println!("\n---------------- Message End ---------------------");
        }
        AgentEvent::AssistantMessageDelta { text } => {
            print!("{text}");
            let _ = io::stdout().flush();
        }
        AgentEvent::ToolCallStart { name, args } => println!("<running>: {name} with {args}"),
        AgentEvent::ToolCallEnd { output, .. } => println!("{output}"),
        AgentEvent::Error { message } => eprintln!("\nError: {message}"),
        AgentEvent::Interrupted => eprintln!("\nInterrupted."),
        _ => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config_path = "config.toml";
    let config = config::read_config(config_path)
        .with_context(|| format!("failed to read config at {config_path}."))?;
    let max_timeout_secs: u64 = 60; // TODO: move this to config or add timeout_secs as function paramter to bash tool
    let tools: Vec<Box<dyn Tool>> = vec![Box::new(ShellTool {
        timeout: std::time::Duration::from_secs(max_timeout_secs),
    })];
    let system_prompt = SystemPrompt::default();
    let client = Box::new(Endpoint::from_url(config.endpoint_url.clone()));
    let dir = Path::new(".verse");

    let context = match args.resume {
        Some(id) => {
            let (session_writer, restored) = SessionWriter::resume(dir, id).await?;
            println!("Starting session: {}", id);
            AgentContext::from_history(restored, Some(session_writer))
        }
        None => {
            let (session_writer, id) =
                SessionWriter::create(dir, &std::env::current_dir()?).await?;
            println!("Starting session: {}", id);
            AgentContext::new(Some(session_writer))
        }
    };

    let mut agent = Agent::new(config, client, tools, system_prompt, context).await?;

    let mut rl = DefaultEditor::new()?;

    loop {
        let user_message = read_prompt(&mut rl)?;
        let prompt = match user_message {
            Prompt::Line(line) => line,
            Prompt::Continue => continue,
            Prompt::Quit => {
                println!("Quit");
                break;
            }
        };

        let (tx, mut rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let task = tokio::spawn({
            let cancel = cancel.clone();
            async move {
                let result = agent.run_loop(prompt, tx, cancel).await;
                (agent, result)
            }
        });

        loop {
            tokio::select! {
                event = rx.recv() => match event {
                    Some(event) => render(event),
                    None => break,
                },
                _ = tokio::signal::ctrl_c() => cancel.cancel()
            }
        }

        let (returned, result) = task.await?;
        agent = returned;
        result?;
    }

    Ok(())
}
