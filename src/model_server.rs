use crate::protocol::{Payload, ModelResponse};

use anyhow::Result;
use async_trait::async_trait;
use url::Url;

#[async_trait]
pub trait ModelClient: Send + Sync {
    async fn sample(&self, payload: &Payload<'_>) -> anyhow::Result<ModelResponse>;
}

#[async_trait]
impl ModelClient for Endpoint {
    async fn sample(&self, payload: &Payload<'_>) -> anyhow::Result<ModelResponse> {
        Ok(self.post(payload).await?)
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
                    .timeout(std::time::Duration::from_secs(600))
                    .build()
                    .expect("failed to build HTTP client")
        }
    }

    pub async fn post(&self, data: &Payload<'_>) -> Result<ModelResponse, reqwest::Error> {
        self.client
            .post(self.url.clone())
            .json(data)
            .send().await?
            .error_for_status()?
            .json().await
    }
}
