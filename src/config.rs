use anyhow::Result;
use serde::Deserialize;
use std::{fs, path::PathBuf};
use url::Url;

#[derive(Deserialize)]
pub struct Config {
    pub model_path: PathBuf,
    pub endpoint_url: Url,
    pub max_context_length: u32,
    pub max_output_tokens: u32,
    pub system_prompt_path: Option<PathBuf>,
}

pub fn read_config(path: &str) -> Result<Config> {
    let text = fs::read_to_string(path)?;
    Ok(toml::from_str(&text)?)
}
