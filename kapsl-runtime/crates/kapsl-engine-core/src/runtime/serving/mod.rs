//! Inference serving, the native transport's settings, and worker processes.

mod admission;
mod inference;
mod priority;
mod support;
mod text_input;
mod transport;
mod worker;

pub use admission::{AdmittedPriority, DEFAULT_LATENCY_SLOTS_PER_CALLER};
pub use inference::*;
pub use priority::*;
pub use support::*;
pub use text_input::one_string_text_shape;
pub use transport::*;
pub(crate) use worker::*;
