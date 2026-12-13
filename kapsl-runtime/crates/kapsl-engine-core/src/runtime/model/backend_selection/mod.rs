//! Choosing the backend pack that serves a model.
//!
//! A load names a backend or leaves the choice to the engine
//! ([`BackendRequest`]). [`BackendSelector`] compares the model's contract
//! with the pack manifests for one host ([`BackendTarget`]) and returns a
//! [`BackendDecision`]. The pack then gets its [`PackSettings`].
//!
//! Nothing here knows a backend by name. A backend id is compared only with
//! the ids and aliases that pack manifests declare.

mod catalog;
mod request;
mod selector;
mod settings;
mod target;

pub use catalog::*;
pub use request::{backend_request_for, package_backend_request, BackendRequest, BackendSource};
pub(in crate::runtime::model) use request::{
    normalize_backend_id, BACKEND_METADATA_KEY, BACKEND_PACK_METADATA_KEY, SERVING_METADATA_KEY,
};
pub use selector::*;
pub use settings::*;
pub use target::*;

#[cfg(test)]
mod selection_tests;
#[cfg(test)]
mod tests;
