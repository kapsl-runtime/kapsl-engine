//! Authentication, authorization and access management for kapsl-engine.
//!
//! [`AuthService`] is the entry point: it owns the auth state, and the
//! engine's protocol adapters (HTTP, gRPC, MCP) call it with the credential
//! and peer address they extracted. The native transports' adapter calls
//! [`NativeAccess`], which adds their own admission rules. The crate knows
//! nothing about a transport, reads no environment variable, and is given
//! the path of its store file.
//!
//! The modules are split by responsibility: `model`, `policy`, `session`,
//! `native` and `credentials` hold the rules, `service` and `state` the use
//! cases, `store` the store file, and `contracts` the request and response
//! types of the access-management API.

mod contracts;
mod credentials;
mod error;
mod model;
mod native;
mod policy;
mod service;
mod session;
mod state;
mod store;
#[cfg(test)]
mod tests;

pub use contracts::*;
pub use credentials::*;
pub use error::*;
pub use model::*;
pub use native::*;
pub use policy::*;
pub use service::*;
pub use session::*;
pub use state::now_unix_seconds;
// The state behind `AuthService` and its store file. Only tests build or
// edit them directly, so they are public with the `test-util` feature alone.
#[cfg(feature = "test-util")]
pub use state::ApiAuthState;
#[cfg(feature = "test-util")]
pub use store::ApiAuthStoreFile;
