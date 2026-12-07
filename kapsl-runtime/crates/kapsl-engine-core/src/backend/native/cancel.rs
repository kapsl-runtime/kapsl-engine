//! Cancellation: forwarding a request's cancellation token to the
//! adapter's cancel function.

use crate::backend::native::allocator::GovernedDeviceHost;
use kapsl_backend_abi::*;
use kapsl_engine_api::CancellationToken;
use std::ffi::c_void;
use std::sync::{Arc, RwLock, RwLockWriteGuard};

#[derive(Clone, Copy)]
pub(super) struct LiveNativeCancelTarget {
    handle: usize,
    function: KapslBackendCancelFn,
}

pub(super) struct NativeCancelTarget {
    live: RwLock<Option<LiveNativeCancelTarget>>,
    pub(super) allocator: Option<Arc<GovernedDeviceHost>>,
}

impl NativeCancelTarget {
    pub(super) fn new(handle: *mut c_void, function: Option<KapslBackendCancelFn>) -> Self {
        Self {
            allocator: None,
            live: RwLock::new(function.map(|function| LiveNativeCancelTarget {
                handle: handle as usize,
                function,
            })),
        }
    }

    pub(super) fn cancel(&self, request_id: u64) -> Option<i32> {
        let live = self
            .live
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let target = *live.as_ref()?;
        if let Some(allocator) = &self.allocator {
            allocator.cancel(request_id);
        }
        // SAFETY: the read guard prevents instance shutdown from invalidating
        // the adapter handle until this cancellation call returns.
        Some(unsafe { (target.function)(target.handle as *mut c_void, request_id) })
    }

    pub(super) fn pause(&self) -> RwLockWriteGuard<'_, Option<LiveNativeCancelTarget>> {
        self.live
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(super) fn deactivate(&self) {
        *self.pause() = None;
    }
}

#[derive(Default)]
pub(super) struct NativeCancellationWatches {
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl NativeCancellationWatches {
    pub(super) fn spawn(
        runtime: Option<&tokio::runtime::Handle>,
        target: &Arc<NativeCancelTarget>,
        cancellations: impl IntoIterator<Item = (u64, CancellationToken)>,
    ) -> Self {
        let Some(runtime) = runtime else {
            return Self::default();
        };
        let tasks = cancellations
            .into_iter()
            .map(|(request_id, cancellation)| {
                let target = Arc::clone(target);
                runtime.spawn(async move {
                    cancellation.cancelled().await;
                    if let Some(status) = target.cancel(request_id) {
                        if status != KAPSL_STATUS_OK {
                            log::warn!(
                                "native backend cancellation for request {request_id} returned status {status}"
                            );
                        }
                    }
                })
            })
            .collect();
        Self { tasks }
    }
}

impl Drop for NativeCancellationWatches {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}
