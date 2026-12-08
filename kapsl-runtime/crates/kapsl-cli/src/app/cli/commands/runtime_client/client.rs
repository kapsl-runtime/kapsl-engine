//! [`RuntimeClient`]: one runtime, the token sent to it and the agent that
//! calls it, so that what a refusal says matches what was sent.

use super::error::{runtime_response, Access, ApiError, Response};
use super::RuntimeConnectionArgs;
use crate::DynError;
use kapsl_auth::ApiRole;
use std::time::Duration;

/// How long a client command waits to connect to the runtime. Bounding the
/// connection on its own tells a runtime that cannot be reached from one
/// that is slow to answer.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Calls to one running runtime for a command whose endpoints need one role.
/// The role is both the one whose token is sent and the one a refusal names,
/// and the timeout is both the one the agent enforces and the one an error
/// reports, so neither pair can disagree.
pub(crate) struct RuntimeClient {
    base_url: String,
    authorization: Option<String>,
    required: ApiRole,
    agent: ureq::Agent,
    timeout: Duration,
}

impl RuntimeConnectionArgs {
    /// A client for request/response calls needing `required`: `timeout`
    /// bounds each whole call, the response body included.
    pub(crate) fn client(
        &self,
        required: ApiRole,
        timeout: Duration,
    ) -> Result<RuntimeClient, DynError> {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(connect_timeout(timeout)))
            .timeout_global(Some(timeout))
            .timeout_per_call(Some(timeout))
            .build()
            .into();
        RuntimeClient::new(self, required, agent, timeout)
    }

    /// A client for streamed replies needing `required`: `response_timeout`
    /// bounds the wait for the response headers; a body then streams for as
    /// long as it takes, so the caller must give the person a way to stop it.
    pub(crate) fn stream_client(
        &self,
        required: ApiRole,
        response_timeout: Duration,
    ) -> Result<RuntimeClient, DynError> {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_recv_response(Some(response_timeout))
            .build()
            .into();
        RuntimeClient::new(self, required, agent, response_timeout)
    }
}

/// The connection bound for a call that may take `timeout` in all: strictly
/// shorter, so that the whole-call bound only runs out after the runtime
/// was reached (see [`ApiError::from_request`]).
fn connect_timeout(timeout: Duration) -> Duration {
    CONNECT_TIMEOUT.min(timeout / 2)
}

impl RuntimeClient {
    /// Error statuses come back as responses from either agent, so their
    /// bodies, which carry the runtime's message, can be read.
    fn new(
        connection: &RuntimeConnectionArgs,
        required: ApiRole,
        agent: ureq::Agent,
        timeout: Duration,
    ) -> Result<Self, DynError> {
        Ok(Self {
            base_url: connection.base_url()?,
            authorization: connection.authorization(required),
            required,
            agent,
            timeout,
        })
    }

    /// The runtime's base URL, without a trailing slash.
    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The role this client's calls need, and whether a token is sent: what
    /// a status read as a failure is worded with.
    pub(crate) fn access(&self) -> Access {
        Access {
            required: self.required,
            token_sent: self.authorization.is_some(),
        }
    }

    /// `GET path` for JSON: the 2xx response, or why there was none.
    pub(crate) fn get(&self, path: &str) -> Result<Response, ApiError> {
        self.checked(self.call_get(path))
    }

    /// `POST path` with a JSON `body`: the 2xx response, or why there was
    /// none.
    pub(crate) fn post_json(&self, path: &str, body: &str) -> Result<Response, ApiError> {
        self.checked(self.call_post(path, "application/json", Some(body)))
    }

    /// `POST path` without a body: the 2xx response, or why there was none.
    pub(crate) fn post_empty(&self, path: &str) -> Result<Response, ApiError> {
        self.checked(self.call_post(path, "application/json", None))
    }

    /// `POST path` with a JSON `body` for a reply streamed as server-sent
    /// events: the 2xx response, or why there was none.
    pub(crate) fn post_json_for_events(
        &self,
        path: &str,
        body: &str,
    ) -> Result<Response, ApiError> {
        self.checked(self.call_post(path, "text/event-stream", Some(body)))
    }

    /// `GET path` for a call whose statuses are results: the response
    /// whatever its status; only a call that got none is an error.
    pub(crate) fn get_any_status(&self, path: &str) -> Result<Response, ApiError> {
        self.answered(self.call_get(path))
    }

    /// `POST path` with a JSON `body` for a call whose statuses are results:
    /// the response whatever its status; only a call that got none is an
    /// error.
    pub(crate) fn post_json_any_status(
        &self,
        path: &str,
        body: &str,
    ) -> Result<Response, ApiError> {
        self.answered(self.call_post(path, "application/json", Some(body)))
    }

    fn call_get(&self, path: &str) -> Result<Response, ureq::Error> {
        let request = self
            .agent
            .get(format!("{}{}", self.base_url, path))
            .header("Accept", "application/json");
        self.authorized(request).call()
    }

    fn call_post(
        &self,
        path: &str,
        accept: &str,
        body: Option<&str>,
    ) -> Result<Response, ureq::Error> {
        let request = self
            .agent
            .post(format!("{}{}", self.base_url, path))
            .header("Accept", accept);
        let request = self.authorized(request);
        match body {
            Some(body) => request
                .header("Content-Type", "application/json")
                .send(body),
            None => request.send_empty(),
        }
    }

    /// `request` with the `Authorization` header when there is a token.
    fn authorized<B>(&self, request: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        match &self.authorization {
            Some(value) => request.header("Authorization", value.as_str()),
            None => request,
        }
    }

    fn checked(&self, sent: Result<Response, ureq::Error>) -> Result<Response, ApiError> {
        runtime_response(sent, &self.base_url, self.timeout, self.access())
    }

    fn answered(&self, sent: Result<Response, ureq::Error>) -> Result<Response, ApiError> {
        sent.map_err(|error| ApiError::from_request(error, &self.base_url, self.timeout))
    }
}

#[cfg(test)]
mod tests {
    use super::connect_timeout;
    use crate::app::cli::commands::runtime_client::RuntimeConnectionArgs;
    use kapsl_auth::ApiRole;
    use std::time::Duration;

    #[test]
    fn the_connection_bound_is_always_shorter_than_the_whole_call() {
        assert_eq!(
            connect_timeout(Duration::from_secs(600)),
            Duration::from_secs(10)
        );
        assert_eq!(
            connect_timeout(Duration::from_secs(30)),
            Duration::from_secs(10)
        );
        // A short --timeout-ms: a connection that hangs must still read as
        // unreachable, not as a runtime slow to answer.
        for timeout_ms in [1, 2_000, 10_000, 20_000] {
            let timeout = Duration::from_millis(timeout_ms);
            assert!(connect_timeout(timeout) < timeout, "{timeout_ms} ms");
        }
    }

    #[test]
    fn a_refusal_names_the_role_the_client_sends_a_token_for() {
        let connection = RuntimeConnectionArgs {
            http_port: 9095,
            http_host: "127.0.0.1".to_string(),
            http_url: None,
            auth_token: Some("secret".to_string()),
        };
        let client = connection
            .client(ApiRole::Writer, Duration::from_secs(5))
            .expect("a client");
        let access = client.access();
        assert_eq!(access.required, ApiRole::Writer);
        assert!(access.token_sent);
        assert_eq!(client.base_url(), "http://127.0.0.1:9095");
    }
}
