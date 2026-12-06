//! Authentication domain facade.
//!
//! The implementation is split by responsibility while this module keeps the
//! existing crate-level API stable for runtime, HTTP, packaging, and tests.
//! [`AuthService`] is the entry point: it owns the auth state, and the
//! protocol adapters call it instead of locking that state themselves.

mod contracts;
mod credentials;
mod error;
mod model;
mod policy;
mod service;
mod session;
mod state;
mod store;

pub(crate) use contracts::*;
pub(crate) use credentials::*;
pub(crate) use error::*;
pub(crate) use model::*;
pub(crate) use policy::*;
pub(crate) use service::*;
pub(crate) use session::*;
pub(crate) use state::now_unix_seconds;
// The state behind `AuthService` and its store file. Only tests build or
// edit them directly.
#[cfg(test)]
pub(crate) use state::ApiAuthState;
#[cfg(test)]
pub(crate) use store::ApiAuthStoreFile;
