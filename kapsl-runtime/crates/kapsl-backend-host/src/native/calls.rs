//! Calls into a loaded pack: reports, inference, streaming and batches.

use crate::native::{
    copy_batch_results, copy_single_result, native_bridge_runtime, native_stream_chunk,
    read_ffi_error, report_generation, status_engine_error, take_owned_buffer, NativeCallGuard,
    NativePackInstance, NativeStreamCallbackContext, NativeStreamDropGuard, NativeStreamReceiver,
    RequestBridge, ResultReleaseGuard, NATIVE_STREAM_BUFFER_CHUNKS,
};
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, CancellationToken, EngineError, EngineStream, InferenceRequest,
};
use serde::de::DeserializeOwned;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

impl NativePackInstance {
    pub(super) fn call_path_report<T: DeserializeOwned>(
        &self,
        path: &Path,
        function: KapslBackendPathReportFn,
    ) -> Result<T, EngineError> {
        let path = path.to_str().ok_or_else(|| {
            EngineError::invalid_input(format!("model path is not UTF-8: {}", path.display()))
        })?;
        let _guard = self.wait_exclusive_guard();
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: the handle is live and path bytes remain borrowed through the call.
        let status = unsafe {
            function(
                self.handle,
                KapslSlice::from_bytes(path.as_bytes()),
                &mut output,
                &mut error,
            )
        };
        self.decode_json(status, output, error)
    }

    pub(super) fn call_json_report<T: DeserializeOwned>(
        &self,
        function: KapslBackendJsonReportFn,
    ) -> Result<T, EngineError> {
        let guard = self.wait_report_guard();
        self.call_json_report_guarded(function, guard)
    }

    /// The report, or `None` when a call holds the pack and the report would
    /// have to wait for it.
    pub(super) fn try_call_json_report<T: DeserializeOwned>(
        &self,
        function: KapslBackendJsonReportFn,
    ) -> Option<Result<T, EngineError>> {
        let guard = self.try_report_guard()?;
        Some(self.call_json_report_guarded(function, guard))
    }

    fn call_json_report_guarded<T: DeserializeOwned>(
        &self,
        function: KapslBackendJsonReportFn,
        _guard: NativeCallGuard<'_>,
    ) -> Result<T, EngineError> {
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: the handle remains live for the synchronous call.
        let status = unsafe { function(self.handle, &mut output, &mut error) };
        self.decode_json(status, output, error)
    }

    pub(super) fn call_request_report<T: DeserializeOwned>(
        &self,
        request: &InferenceRequest,
    ) -> Result<T, EngineError> {
        let request_id = self.next_request_id()?;
        let mut timing = self
            .request_profile
            .start("planned_request_memory", request_id);
        let mut bridge = RequestBridge::new(request)?;
        let wire = bridge.wire(request_id);
        timing.mark("request_conversion");
        let _guard = self.wait_report_guard();
        timing.mark("call_lock");
        let mut output = KapslOwnedBuffer::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: all request views and callback context remain live through
        // this synchronous ABI call.
        let status = unsafe {
            self.pack
                .api
                .planned_request_memory
                .expect("validated request-memory function")(
                self.handle,
                &wire,
                &mut output,
                &mut error,
            )
        };
        timing.mark("adapter_report");
        let result = self.decode_json(status, output, error);
        timing.mark("report_conversion");
        result
    }

    fn decode_json<T: DeserializeOwned>(
        &self,
        status: i32,
        output: KapslOwnedBuffer,
        error: KapslOwnedBuffer,
    ) -> Result<T, EngineError> {
        if status != KAPSL_STATUS_OK {
            if !output.ptr.is_null() {
                let _ = take_owned_buffer(&self.pack.api, output, "discarded JSON output");
            }
            return Err(status_engine_error(
                status,
                read_ffi_error(&self.pack.api, status, error),
            ));
        }
        if !error.ptr.is_null() {
            let _ = take_owned_buffer(&self.pack.api, error, "unexpected successful error");
        }
        let bytes = take_owned_buffer(&self.pack.api, output, "native backend JSON report")
            .map_err(EngineError::backend)?;
        serde_json::from_slice(&bytes)
            .map_err(|error| EngineError::backend(format!("decode native backend JSON: {error}")))
    }

    pub(super) fn infer(
        &self,
        request: &InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let mut timing = self.request_profile.start("infer", 0);
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::cancelled(
                "native backend request was cancelled before dispatch",
            ));
        }
        let request_id = self.next_request_id()?;
        timing.request_id(request_id);
        let mut bridge = RequestBridge::new(request)?;
        let wire = bridge.wire(request_id);
        timing.mark("request_conversion");
        let _guard = self.inference_guard();
        self.require_loaded()?;
        timing.mark("call_lock");
        let _allocation_call = self
            .host
            .begin_requests([(request_id, request.cancellation.clone())])?;
        timing.mark("ownership_registration");
        let _cancellation_watches = self.watch_cancellations(
            request
                .cancellation
                .clone()
                .map(|cancellation| (request_id, cancellation)),
        );
        timing.mark("cancellation_registration");
        let mut result = KapslInferenceResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: request and result storage follows the synchronous ABI lifetime.
        let status = unsafe {
            self.pack.api.infer.expect("validated infer function")(
                self.handle,
                &wire,
                &mut result,
                &mut error,
            )
        };
        timing.mark("adapter_infer");
        if status != KAPSL_STATUS_OK {
            return Err(status_engine_error(
                status,
                read_ffi_error(&self.pack.api, status, error),
            ));
        }
        if !error.ptr.is_null() {
            let _ = take_owned_buffer(&self.pack.api, error, "unexpected infer error");
        }
        let _release = ResultReleaseGuard::single(&self.pack.api, self.handle, &mut result);
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::cancelled(
                "native backend request was cancelled during execution",
            ));
        }
        let output = copy_single_result(&result);
        report_generation(request, &result);
        timing.mark("result_conversion");
        output
    }

    pub(super) fn infer_stream(self: &Arc<Self>, request: InferenceRequest) -> EngineStream {
        if request
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Box::pin(futures::stream::once(async {
                Err(EngineError::cancelled(
                    "native backend stream was cancelled before dispatch",
                ))
            }));
        }
        let request_id = match self.next_request_id() {
            Ok(request_id) => request_id,
            Err(error) => return Box::pin(futures::stream::once(async move { Err(error) })),
        };
        let runtime = match native_bridge_runtime() {
            Ok(runtime) => runtime,
            Err(error) => {
                return Box::pin(futures::stream::once(async move {
                    Err(EngineError::backend(error))
                }))
            }
        };
        let (sender, receiver) = async_channel::bounded(NATIVE_STREAM_BUFFER_CHUNKS);
        let completed = Arc::new(AtomicBool::new(false));
        let worker_completed = Arc::clone(&completed);
        let instance = Arc::clone(self);
        runtime.spawn_blocking(move || {
            // Keep this sender alive until completion is published. Otherwise
            // the receiver can observe a closed channel in the small window
            // between dispatch_stream returning and the flag store, and its
            // drop guard would issue a late cancellation for completed work.
            instance.dispatch_stream(request_id, &request, sender.clone());
            worker_completed.store(true, Ordering::Release);
        });

        let state = NativeStreamReceiver {
            receiver,
            _drop_guard: NativeStreamDropGuard {
                target: Arc::clone(&self.cancel_target),
                request_id,
                completed,
            },
        };
        Box::pin(futures::stream::unfold(state, |state| async move {
            state.receiver.recv().await.ok().map(|item| (item, state))
        }))
    }

    fn dispatch_stream(
        &self,
        request_id: u64,
        request: &InferenceRequest,
        sender: async_channel::Sender<Result<BinaryTensorPacket, EngineError>>,
    ) {
        let terminal = (|| -> Result<(), EngineError> {
            let mut bridge = RequestBridge::new(request)?;
            let wire = bridge.wire(request_id);
            let _guard = self.inference_guard();
            self.require_loaded()?;
            let _allocation_call = self
                .host
                .begin_requests([(request_id, request.cancellation.clone())])?;
            let _cancellation_watches = self.watch_cancellations(
                request
                    .cancellation
                    .clone()
                    .map(|cancellation| (request_id, cancellation)),
            );
            if sender.is_closed() {
                return Ok(());
            }
            let mut context = NativeStreamCallbackContext {
                request_id,
                caller: request.cancellation.clone(),
                sender: sender.clone(),
                callback_error: None,
                consumer_closed: false,
            };
            let mut error = KapslOwnedBuffer::empty();
            // SAFETY: the request bridge and callback context remain live until
            // the synchronous stream call returns. Every chunk is copied in the
            // callback before the adapter may reuse its borrowed storage.
            let status = unsafe {
                self.pack
                    .api
                    .infer_stream
                    .expect("streaming capability validated infer-stream function")(
                    self.handle,
                    &wire,
                    (&mut context as *mut NativeStreamCallbackContext).cast(),
                    Some(native_stream_chunk),
                    &mut error,
                )
            };
            let status_error = if status == KAPSL_STATUS_OK {
                if !error.ptr.is_null() {
                    let _ = take_owned_buffer(
                        &self.pack.api,
                        error,
                        "unexpected successful stream error",
                    );
                }
                None
            } else {
                Some(status_engine_error(
                    status,
                    read_ffi_error(&self.pack.api, status, error),
                ))
            };
            if context.consumer_closed {
                return Ok(());
            }
            if let Some(error) = context.callback_error {
                return Err(error);
            }
            if let Some(error) = status_error {
                return Err(error);
            }
            if request
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                return Err(EngineError::cancelled(
                    "native backend stream was cancelled during execution",
                ));
            }
            Ok(())
        })();
        if let Err(error) = terminal {
            let _ = sender.send_blocking(Err(error));
        }
    }

    pub(super) fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.iter().any(|request| {
            request
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        }) {
            return Err(EngineError::cancelled(
                "native backend batch was cancelled before dispatch",
            ));
        }
        if self.pack.api.capabilities & KAPSL_BACKEND_CAP_BATCHING == 0 {
            return requests.iter().map(|request| self.infer(request)).collect();
        }

        let mut bridges = requests
            .iter()
            .map(RequestBridge::new)
            .collect::<Result<Vec<_>, _>>()?;
        let request_ids = (0..bridges.len())
            .map(|_| self.next_request_id())
            .collect::<Result<Vec<_>, _>>()?;
        let wires = bridges
            .iter_mut()
            .zip(&request_ids)
            .map(|(bridge, request_id)| bridge.wire(*request_id))
            .collect::<Vec<_>>();
        let batch = KapslInferenceBatchV1 {
            struct_size: std::mem::size_of::<KapslInferenceBatchV1>() as u32,
            request_count: u32::try_from(wires.len())
                .map_err(|_| EngineError::invalid_input("native batch exceeds ABI v1"))?,
            requests: wires.as_ptr(),
        };
        let _guard = self.inference_guard();
        self.require_loaded()?;
        let _allocation_call = self.host.begin_requests(
            request_ids
                .iter()
                .zip(requests)
                .map(|(id, request)| (*id, request.cancellation.clone())),
        )?;
        let _cancellation_watches =
            self.watch_cancellations(requests.iter().zip(&request_ids).filter_map(
                |(request, request_id)| {
                    request
                        .cancellation
                        .clone()
                        .map(|cancellation| (*request_id, cancellation))
                },
            ));
        let mut result = KapslInferenceBatchResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: every request bridge and output slot remains live through the call.
        let status = unsafe {
            self.pack
                .api
                .infer_batch
                .expect("capability-validated batch function")(
                self.handle,
                &batch,
                &mut result,
                &mut error,
            )
        };
        if status != KAPSL_STATUS_OK {
            return Err(status_engine_error(
                status,
                read_ffi_error(&self.pack.api, status, error),
            ));
        }
        if !error.ptr.is_null() {
            let _ = take_owned_buffer(&self.pack.api, error, "unexpected batch error");
        }
        let _release = ResultReleaseGuard::batch(&self.pack.api, self.handle, &mut result);
        if requests.iter().any(|request| {
            request
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        }) {
            return Err(EngineError::cancelled(
                "native backend batch was cancelled during execution",
            ));
        }
        copy_batch_results(&result, requests)
    }
}
