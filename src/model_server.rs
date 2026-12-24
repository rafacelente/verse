use crate::{
    protocol::{ItemKind, ModelResponse, OutputItem, Payload, StreamEvent},
    sse::SseParser,
};

use anyhow::{Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Response;
use url::Url;

#[derive(Debug, Clone, PartialEq)]
pub enum StreamUpdate {
    ItemStarted(ItemKind),
    Text(String),
    Reasoning(String),
    ItemDone(OutputItem),
}

#[async_trait]
pub trait ModelClient: Send + Sync {
    async fn sample(
        &self,
        payload: &Payload<'_>,
        on_delta: &mut (dyn FnMut(StreamUpdate) + Send),
    ) -> anyhow::Result<ModelResponse>;
}

#[async_trait]
impl ModelClient for Endpoint {
    async fn sample(
        &self,
        payload: &Payload<'_>,
        on_delta: &mut (dyn FnMut(StreamUpdate) + Send),
    ) -> Result<ModelResponse> {
        let mut body = self.post(payload).await?.bytes_stream();
        let mut parser = SseParser::default();
        while let Some(chunk) = body.next().await {
            for data in parser.push(&chunk?) {
                match serde_json::from_str(&data)? {
                    StreamEvent::OutputItemAdded { item } => {
                        on_delta(StreamUpdate::ItemStarted(item))
                    }
                    StreamEvent::OutputTextDelta { delta } => on_delta(StreamUpdate::Text(delta)),
                    StreamEvent::ReasoningDelta { delta } => {
                        on_delta(StreamUpdate::Reasoning(delta))
                    }
                    StreamEvent::Completed { response } => return Ok(response),
                    StreamEvent::OutputItemDone { item } => on_delta(StreamUpdate::ItemDone(item)),
                    StreamEvent::Other => {}
                }
            }
        }
        bail!("stream ended before the response completed");
    }
}

pub struct Endpoint {
    url: Url,
    client: reqwest::Client,
}

impl Endpoint {
    pub fn from_url(url: Url) -> Self {
        Self {
            url,
            client: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .read_timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("failed to build HTTP client"),
        }
    }

    async fn post(&self, data: &Payload<'_>) -> Result<Response, reqwest::Error> {
        self.client
            .post(self.url.clone())
            .json(data)
            .send()
            .await?
            .error_for_status()
    }
}
