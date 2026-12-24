//! Inference serving and the native transport's settings.

mod admission;
mod inference;
mod priority;
mod support;
mod text_input;
mod transport;

pub use admission::{AdmittedPriority, DEFAULT_LATENCY_SLOTS_PER_CALLER};
pub use inference::*;
pub use priority::*;
pub use support::*;
pub use text_input::one_string_text_shape;
pub use transport::*;
