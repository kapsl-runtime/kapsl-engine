//! The runtime endpoints `kapsl try` calls. Each returns the response body,
//! which the modes parse and `--json` prints as it came.

use crate::app::cli::commands::model_list::{fetch_models, ListedModel};
use crate::app::cli::commands::runtime_client::{
    api_error, runtime_http_agent, runtime_response, runtime_stream_agent, with_authorization,
    Access, ApiError, RuntimeConnectionArgs,
};
use crate::DynError;
use kapsl_auth::ApiRole;
use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};
use std::time::Duration;

pub(super) struct TryClient {
    base_url: String,
    authorization: Option<String>,
    /// Error statuses come back as responses, so the runtime's message in
    /// their bodies can be shown.
    agent: ureq::Agent,
    response_timeout: Duration,
}

impl TryClient {
    /// `response_timeout` bounds the wait for each answer, which covers a
    /// model being reloaded or waiting for memory.
    pub(super) fn new(
        connection: &RuntimeConnectionArgs,
        response_timeout: Duration,
    ) -> Result<Self, DynError> {
        Ok(Self {
            base_url: connection.base_url()?,
            authorization: connection.authorization(ApiRole::Reader),
            agent: runtime_stream_agent(response_timeout),
            response_timeout,
        })
    }

    pub(super) fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The runtime's models, as `kapsl list` reads them.
    pub(super) fn list_models(&self) -> Result<Vec<ListedModel>, DynError> {
        let agent = runtime_http_agent(self.response_timeout);
        let (_, models) = fetch_models(
            &agent,
            &self.base_url,
            self.authorization.as_deref(),
            self.response_timeout,
        )
        .map_err(api_error)?;
        Ok(models)
    }

    pub(super) fn embed(&self, model: &str, texts: &[String]) -> Result<String, ApiError> {
        let body = serde_json::json!({ "model": model, "input": texts });
        self.post("/v1/embeddings", &body)
    }

    pub(super) fn rerank(
        &self,
        model: &str,
        query: &str,
        documents: &[String],
    ) -> Result<String, ApiError> {
        let body = serde_json::json!({ "model": model, "query": query, "documents": documents });
        self.post("/v1/rerank", &body)
    }

    /// One text as the model's UTF-8 input tensor.
    pub(super) fn infer_text(&self, model_id: u32, text: &str) -> Result<String, ApiError> {
        self.post(&infer_path(model_id), &text_infer_body(text))
    }

    /// A request body the person wrote, sent as it is.
    pub(super) fn infer_raw(&self, model_id: u32, body: &str) -> Result<String, ApiError> {
        self.send(&infer_path(model_id), body)
    }

    fn post(&self, path: &str, body: &serde_json::Value) -> Result<String, ApiError> {
        // A JSON value always serializes.
        self.send(path, &body.to_string())
    }

    fn send(&self, path: &str, body: &str) -> Result<String, ApiError> {
        let request = self
            .agent
            .post(format!("{}{}", self.base_url, path))
            .header("Accept", "application/json")
            .header("Content-Type", "application/json");
        let sent = with_authorization(request, self.authorization.as_deref()).send(body);
        let access = Access {
            required: ApiRole::Reader,
            token_sent: self.authorization.is_some(),
        };
        runtime_response(sent, &self.base_url, self.response_timeout, access)?
            .body_mut()
            .read_to_string()
            .map_err(|error| ApiError::InvalidResponse(error.to_string()))
    }
}

fn infer_path(model_id: u32) -> String {
    format!("/api/models/{model_id}/infer")
}

/// The infer route's tensor form of one UTF-8 text; the packet serializes
/// its bytes as `data_base64`.
fn text_infer_body(text: &str) -> serde_json::Value {
    let packet = BinaryTensorPacket {
        shape: vec![text.len() as i64],
        dtype: TensorDtype::Utf8,
        data: text.as_bytes().to_vec(),
    };
    serde_json::json!({ "input": packet })
}

#[cfg(test)]
mod tests {
    use super::text_infer_body;
    use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

    #[test]
    fn a_text_goes_as_one_utf8_tensor_the_runtime_reads_back() {
        let body = text_infer_body("héllo");
        assert!(body["input"]["data_base64"].is_string(), "{body}");
        let packet: BinaryTensorPacket = serde_json::from_value(body["input"].clone()).unwrap();
        assert_eq!(packet.dtype, TensorDtype::Utf8);
        assert_eq!(packet.shape, vec![6]);
        assert_eq!(packet.data, "héllo".as_bytes());
    }
}
