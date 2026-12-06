//! Why an access-management request did not go through.

use std::fmt;

/// Error of the use cases that change users, API keys or role tokens.
///
/// The message is what the HTTP API returns in its `error` field. The variant
/// tells a protocol adapter how to report it, so no adapter reads the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AuthError {
    /// The user or API key named in the request does not exist.
    NotFound(String),
    /// The request is not valid, or it would break an access rule.
    Rejected(String),
    /// The request was valid but could not be carried out, for example
    /// because the auth store could not be written.
    Failed(String),
}

impl AuthError {
    pub(crate) fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound(message.into())
    }

    pub(crate) fn rejected(message: impl Into<String>) -> Self {
        Self::Rejected(message.into())
    }

    pub(crate) fn failed(message: impl Into<String>) -> Self {
        Self::Failed(message.into())
    }

    fn message(&self) -> &str {
        match self {
            Self::NotFound(message) | Self::Rejected(message) | Self::Failed(message) => message,
        }
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for AuthError {}
