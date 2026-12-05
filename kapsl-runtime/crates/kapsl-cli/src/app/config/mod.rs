//! Resolution of CLI and environment input into runtime policy.

pub(crate) mod constants;
mod model_loading;
pub(crate) mod onnx_session;
pub(crate) mod performance;
mod runtime;

pub(crate) use constants::*;
pub(crate) use runtime::*;
