//! Streaming: the callback an adapter pushes chunks through and the
//! receiver the engine reads them from.

use crate::native::{copy_single_result, generation_outcome, NativeCancelTarget};
use kapsl_backend_abi::*;
use kapsl_engine_api::{BinaryTensorPacket, CancellationToken, EngineError};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

pub(super) struct NativeStreamCallbackContext {
    pub(super) request_id: u64,
    /// Where the request's sender reads how the generation ended.
    pub(super) caller: Option<CancellationToken>,
    pub(super) sender: async_channel::Sender<Result<BinaryTensorPacket, EngineError>>,
    pub(super) callback_error: Option<EngineError>,
    pub(super) consumer_closed: bool,
}

pub(super) unsafe extern "C" fn native_stream_chunk(
    user_data: *mut c_void,
    request_id: u64,
    result: *const KapslInferenceResultV1,
) -> i32 {
    if user_data.is_null() {
        return KAPSL_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: dispatch_stream retains this context until infer_stream returns.
    let context = unsafe { &mut *user_data.cast::<NativeStreamCallbackContext>() };
    if context.consumer_closed {
        return KAPSL_STATUS_CANCELLED;
    }
    if context.callback_error.is_some() {
        return KAPSL_STATUS_BACKEND_ERROR;
    }

    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let packet = if request_id != context.request_id {
            Err(EngineError::backend(
                "native stream chunk belongs to a different request",
            ))
        } else if result.is_null() {
            Err(EngineError::backend(
                "native backend stream callback received a null result",
            ))
        } else {
            // SAFETY: stream chunks are borrowed for this callback invocation.
            let result = unsafe { &*result };
            if result.output_count == 0 {
                // The last chunk of a generation carries its report instead of
                // an output.
                if let Some(outcome) = generation_outcome(result) {
                    if let Some(caller) = context.caller.as_ref() {
                        caller.report_generation(outcome);
                    }
                    return KAPSL_STATUS_OK;
                }
            }
            copy_single_result(result)
        };
        match packet {
            Ok(packet) => match context.sender.send_blocking(Ok(packet)) {
                Ok(()) => KAPSL_STATUS_OK,
                Err(_) => {
                    context.consumer_closed = true;
                    KAPSL_STATUS_CANCELLED
                }
            },
            Err(error) => {
                context.callback_error = Some(error);
                KAPSL_STATUS_BACKEND_ERROR
            }
        }
    }))
    .unwrap_or_else(|_| {
        context.callback_error = Some(EngineError::backend(
            "native backend stream callback panicked",
        ));
        KAPSL_STATUS_PANIC
    })
}

pub(super) struct NativeStreamDropGuard {
    pub(super) target: Arc<NativeCancelTarget>,
    pub(super) request_id: u64,
    pub(super) completed: Arc<AtomicBool>,
}

impl Drop for NativeStreamDropGuard {
    fn drop(&mut self) {
        if !self.completed.load(Ordering::Acquire) {
            let _ = self.target.cancel(self.request_id);
        }
    }
}

pub(super) struct NativeStreamReceiver {
    pub(super) receiver: async_channel::Receiver<Result<BinaryTensorPacket, EngineError>>,
    pub(super) _drop_guard: NativeStreamDropGuard,
}

pub(super) fn native_bridge_runtime() -> Result<tokio::runtime::Handle, String> {
    static RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    match RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .thread_name("kapsl-native-bridge")
            .build()
            .map_err(|error| format!("create native backend bridge runtime: {error}"))
    }) {
        Ok(runtime) => Ok(runtime.handle().clone()),
        Err(error) => Err(error.clone()),
    }
}
