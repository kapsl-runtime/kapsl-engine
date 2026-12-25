//! Waiting on a backend from synchronous code that may run on the async
//! runtime.

use tokio::runtime::{Handle, RuntimeFlavor};

/// Run work that waits for a backend. On a worker of a multi-threaded
/// runtime the runtime is told, so its other tasks keep running while this
/// one waits. Elsewhere the work simply runs.
pub fn blocking<T>(work: impl FnOnce() -> T) -> T {
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}
