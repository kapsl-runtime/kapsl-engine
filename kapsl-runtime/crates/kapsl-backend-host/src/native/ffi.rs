//! Small FFI helpers: result release, cancellation and log callbacks,
//! owned buffers and error mapping.

use crate::native::MAX_JSON_BUFFER_BYTES;
use kapsl_backend_abi::*;
use kapsl_engine_api::EngineError;
use std::ffi::c_void;

pub(super) struct ResultReleaseGuard<'a> {
    api: &'a KapslBackendApiV1,
    handle: *mut c_void,
    result: ResultPointer,
}

enum ResultPointer {
    Single(*mut KapslInferenceResultV1),
    Batch(*mut KapslInferenceBatchResultV1),
}

impl<'a> ResultReleaseGuard<'a> {
    pub(super) fn single(
        api: &'a KapslBackendApiV1,
        handle: *mut c_void,
        result: *mut KapslInferenceResultV1,
    ) -> Self {
        Self {
            api,
            handle,
            result: ResultPointer::Single(result),
        }
    }

    pub(super) fn batch(
        api: &'a KapslBackendApiV1,
        handle: *mut c_void,
        result: *mut KapslInferenceBatchResultV1,
    ) -> Self {
        Self {
            api,
            handle,
            result: ResultPointer::Batch(result),
        }
    }
}

impl Drop for ResultReleaseGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: each successful adapter result is released exactly once by
        // the matching function from the same validated table.
        unsafe {
            match self.result {
                ResultPointer::Single(result) => self
                    .api
                    .release_result
                    .expect("validated result release function")(
                    self.handle, result
                ),
                ResultPointer::Batch(result) => self
                    .api
                    .release_batch_result
                    .expect("batch capability validated release function")(
                    self.handle, result
                ),
            }
        }
    }
}

pub(super) struct CancellationContext {
    pub(super) token: Option<kapsl_engine_api::CancellationToken>,
}

pub(super) unsafe extern "C" fn request_cancelled(user_data: *mut c_void, _request_id: u64) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if user_data.is_null() {
            return 0;
        }
        // SAFETY: the request bridge retains this context until the synchronous
        // ABI call returns.
        let context = unsafe { &*(user_data as *const CancellationContext) };
        u32::from(
            context
                .token
                .as_ref()
                .is_some_and(|token| token.is_cancelled()),
        )
    }))
    .unwrap_or(1)
}

pub(super) unsafe extern "C" fn host_log(_user_data: *mut c_void, level: u32, message: KapslSlice) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the backend promises a borrowed message for this callback.
        let text = unsafe { message.as_bytes() }
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("<invalid native backend log message>");
        match level {
            KAPSL_LOG_ERROR => log::error!(target: "kapsl_backend", "{text}"),
            KAPSL_LOG_WARN => log::warn!(target: "kapsl_backend", "{text}"),
            KAPSL_LOG_INFO => log::info!(target: "kapsl_backend", "{text}"),
            KAPSL_LOG_DEBUG => log::debug!(target: "kapsl_backend", "{text}"),
            _ => log::trace!(target: "kapsl_backend", "{text}"),
        }
    }));
}

pub(super) fn take_owned_buffer(
    api: &KapslBackendApiV1,
    buffer: KapslOwnedBuffer,
    label: &str,
) -> Result<Vec<u8>, String> {
    if buffer.ptr.is_null() {
        return if buffer.len == 0 && buffer.capacity == 0 {
            Ok(Vec::new())
        } else {
            Err(format!(
                "native backend returned an invalid null {label} buffer"
            ))
        };
    }
    let result = if buffer.len > buffer.capacity || buffer.len > MAX_JSON_BUFFER_BYTES {
        Err(format!(
            "native backend {label} buffer has invalid length {} and capacity {}",
            buffer.len, buffer.capacity
        ))
    } else {
        // SAFETY: the validated pack owns a readable buffer until free_buffer.
        Ok(unsafe { std::slice::from_raw_parts(buffer.ptr, buffer.len) }.to_vec())
    };
    // SAFETY: the buffer is returned exactly once to the table that produced it.
    unsafe { api.free_buffer.expect("validated free-buffer function")(buffer) };
    result
}

pub(super) fn read_ffi_error(
    api: &KapslBackendApiV1,
    status: i32,
    error: KapslOwnedBuffer,
) -> String {
    if error.ptr.is_null() {
        return format!("native backend returned status {status} without an error message");
    }
    match take_owned_buffer(api, error, "error") {
        Ok(bytes) => String::from_utf8(bytes).unwrap_or_else(|_| {
            format!("native backend returned non-UTF-8 error for status {status}")
        }),
        Err(message) => message,
    }
}

/// How the kapsl-llm engine inside a pack words one of its own refusals of a bad request
/// (`LLM execution error: ` + the `Invalid input: ` text of an `InvalidInput` error).
const PACK_LLM_INVALID_INPUT: &str = "LLM execution error: Invalid input: ";

/// The same refusal when the pack passes kapsl-llm's `InvalidInput` error on unchanged, as the
/// llama.cpp pack does (for example a prompt longer than the context of one sequence). Only
/// counts at the start of the message.
const LLM_INVALID_INPUT: &str = "Invalid input: ";

/// The refusal text of a pack that answered a request it rejected as `BACKEND_ERROR`.
///
/// A pack runs the generation loop on its own threads and reports a failure there as plain text
/// with the generic backend status, so the error type does not cross the C boundary. The refusals
/// that name a bad request (for example a prompt longer than the TensorRT shape profile) keep
/// kapsl-llm's `Invalid input:` wording; recognise that wording so these are answered as client
/// errors with the message unchanged. Anything else stays a backend error.
fn pack_invalid_input_message(message: &str) -> Option<&str> {
    let start = match message.find(PACK_LLM_INVALID_INPUT) {
        Some(at) => at + PACK_LLM_INVALID_INPUT.len(),
        None if message.starts_with(LLM_INVALID_INPUT) => LLM_INVALID_INPUT.len(),
        None => return None,
    };
    let text = message[start..].trim();
    (!text.is_empty()).then_some(text)
}

pub fn status_engine_error(status: i32, message: String) -> EngineError {
    match status {
        KAPSL_STATUS_INVALID_ARGUMENT | KAPSL_STATUS_INCOMPATIBLE_ABI => {
            EngineError::invalid_input(message)
        }
        KAPSL_STATUS_CANCELLED => EngineError::cancelled(message),
        KAPSL_STATUS_BACKEND_ERROR => match pack_invalid_input_message(&message) {
            Some(text) => EngineError::invalid_input(text),
            None => EngineError::backend(message),
        },
        _ => EngineError::backend(message),
    }
}
