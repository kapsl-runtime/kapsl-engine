//! What crosses the pack's C ABI besides the calls themselves: the
//! cancellation and stream callbacks, buffers and error statuses.

use crate::llama_cpp::ActiveLlamaPack;
use futures::channel::mpsc;
use kapsl_backend_abi::*;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(super) struct CancellationContext {
    token: Option<kapsl_engine_api::CancellationToken>,
}

impl CancellationContext {
    pub(super) fn from_request(request: &InferenceRequest) -> Self {
        Self {
            token: request.cancellation.clone(),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.token
            .as_ref()
            .is_some_and(|token| token.is_cancelled())
    }
}

pub(super) struct StreamContext {
    pub(super) sender: mpsc::UnboundedSender<Result<BinaryTensorPacket, EngineError>>,
    pub(super) cancellation: CancellationContext,
}

pub(super) unsafe extern "C" fn request_cancelled(user_data: *mut c_void, _request_id: u64) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null() {
            return 0;
        }
        // SAFETY: request wire calls retain this context until the pack unregisters
        // its cancellation probe and returns from the synchronous ABI call.
        let context = unsafe { &*(user_data as *const CancellationContext) };
        u32::from(context.is_cancelled())
    }))
    .unwrap_or(1)
}

pub(super) unsafe extern "C" fn stream_chunk(
    user_data: *mut c_void,
    _request_id: u64,
    packet_json: KapslSlice,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if user_data.is_null() {
            return KAPSL_STATUS_INVALID_ARGUMENT;
        }
        // SAFETY: the streaming bridge owns this context until infer_stream returns.
        let context = unsafe { &mut *(user_data as *mut StreamContext) };
        if context.cancellation.is_cancelled() || context.sender.is_closed() {
            return KAPSL_STATUS_CANCELLED;
        }
        let Some(bytes) = (unsafe { packet_json.as_bytes() }) else {
            let _ = context.sender.unbounded_send(Err(EngineError::backend(
                "llama.cpp pack returned a null stream packet",
            )));
            return KAPSL_STATUS_BACKEND_ERROR;
        };
        match serde_json::from_slice(bytes) {
            Ok(packet) => match context.sender.unbounded_send(Ok(packet)) {
                Ok(()) => KAPSL_STATUS_OK,
                Err(_) => KAPSL_STATUS_CANCELLED,
            },
            Err(error) => {
                let _ = context
                    .sender
                    .unbounded_send(Err(EngineError::backend(format!(
                        "decode llama.cpp stream packet: {error}"
                    ))));
                KAPSL_STATUS_BACKEND_ERROR
            }
        }
    }))
    .unwrap_or(KAPSL_STATUS_PANIC)
}

pub(super) fn take_ffi_buffer(
    pack: &ActiveLlamaPack,
    buffer: KapslOwnedBuffer,
) -> Result<Vec<u8>, EngineError> {
    if buffer.len == 0 {
        if !buffer.ptr.is_null() {
            free_ffi_buffer(pack, buffer);
        }
        return Ok(Vec::new());
    }
    if buffer.ptr.is_null() || buffer.capacity < buffer.len {
        return Err(EngineError::backend(
            "llama.cpp pack returned an invalid owned buffer",
        ));
    }
    // SAFETY: validated ABI buffer remains live until free_buffer below.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.ptr, buffer.len) }.to_vec();
    free_ffi_buffer(pack, buffer);
    Ok(bytes)
}

pub(super) fn read_ffi_error(
    pack: &ActiveLlamaPack,
    status: i32,
    error: KapslOwnedBuffer,
) -> String {
    if error.ptr.is_null() || error.len == 0 || error.capacity < error.len {
        if !error.ptr.is_null() && error.capacity >= error.len {
            free_ffi_buffer(pack, error);
        }
        return format!("llama.cpp pack failed with status {status}");
    }
    // SAFETY: validated ABI buffer remains live until free_buffer below.
    let message = unsafe { std::slice::from_raw_parts(error.ptr, error.len) };
    let message = String::from_utf8_lossy(message).into_owned();
    free_ffi_buffer(pack, error);
    message
}

pub(super) fn free_ffi_buffer(pack: &ActiveLlamaPack, buffer: KapslOwnedBuffer) {
    unsafe {
        pack.api
            .free_buffer
            .expect("validated free-buffer function")(buffer);
    }
}

pub(super) fn status_engine_error(status: i32, message: String) -> EngineError {
    if status == KAPSL_STATUS_CANCELLED {
        EngineError::cancelled(message)
    } else {
        EngineError::backend(message)
    }
}
