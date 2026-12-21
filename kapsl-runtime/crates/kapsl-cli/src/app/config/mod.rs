//! Resolution of CLI and environment input into runtime policy.

pub(crate) mod constants;
mod model_loading;
pub(crate) mod onnx_session;
pub(crate) mod performance;
mod removed_settings;
mod runtime;

pub(crate) use runtime::*;
