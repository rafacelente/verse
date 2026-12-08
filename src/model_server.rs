use crate::protocol::{Payload, ModelResponse};

use anyhow::Result;
use url::Url;

pub trait ModelClient {
    fn sample(&self, payload: &Payload<'_>) -> anyhow::Result<ModelResponse>;
}

impl ModelClient for Endpoint {
    fn sample(&self, payload: &Payload<'_>) -> anyhow::Result<ModelResponse> {
        Ok(self.post(payload)?)
    }
}

pub struct Endpoint {
    url: Url,
    client: reqwest::blocking::Client,
}

impl Endpoint {
    pub fn from_url(url: Url) -> Self {
        Self {
            url,
            client: reqwest::blocking::Client::builder()
                    .timeout(std::time::Duration::from_secs(600))
                    .build()
                    .expect("failed to build HTTP client")
        }
    }

    pub fn post(&self, data: &Payload<'_>) -> Result<ModelResponse, reqwest::Error> {
        self.client
            .post(self.url.clone())
            .json(data)
            .send()?
            .error_for_status()?
            .json()
    }
}
