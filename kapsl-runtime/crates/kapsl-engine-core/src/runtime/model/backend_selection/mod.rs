//! Choosing the backend pack that serves a model.
//!
//! A load names a backend or leaves the choice to the engine
//! ([`BackendRequest`]). [`BackendSelector`] compares the model's contract
//! with the pack manifests for one host ([`BackendTarget`]) and returns a
//! [`BackendDecision`]. The pack then gets its [`PackSettings`], and the
//! engine reads its own KV settings for the model. A load
//! planner does all of it through [`PackRouting`] and keeps the result as
//! the load's [`PackRoute`].
//!
//! Nothing here knows a backend by name. A backend id is compared only with
//! the ids and aliases that pack manifests declare.

mod accelerators;
mod catalog;
mod kv;
mod request;
mod route;
mod selector;
mod settings;
mod target;

pub use accelerators::AcceleratorPreference;
pub use catalog::*;
/// The manifest of a backend pack, as [`PackRoute::pack`] returns it and
/// [`PackSettingDefaults`] reads it.
pub use kapsl_pack_manifest::PackManifest;
pub use request::{backend_request_for, package_backend_request, BackendRequest, BackendSource};
pub(in crate::runtime::model) use request::{
    normalize_backend_id, BACKEND_METADATA_KEY, BACKEND_PACK_METADATA_KEY, SERVING_METADATA_KEY,
};
pub use route::*;
pub use selector::*;
pub use settings::*;
pub use target::*;

#[cfg(test)]
mod selection_tests;
#[cfg(test)]
mod tests;
