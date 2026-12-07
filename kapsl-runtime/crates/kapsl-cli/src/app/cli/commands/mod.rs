//! Schemas for commands that do not start the inference runtime, and the
//! client side of the commands that manage models in a running runtime.

mod backends;
mod extension_client;
mod extensions;
mod model_client;
mod models;
mod packages;

pub(crate) use backends::*;
pub(crate) use extension_client::*;
pub(crate) use extensions::*;
pub(crate) use model_client::*;
pub(crate) use models::*;
pub(crate) use packages::*;
