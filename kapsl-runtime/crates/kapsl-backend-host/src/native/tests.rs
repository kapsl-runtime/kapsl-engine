use crate::native::{
    copy_native_backend_api, copy_output_tensor, describe_backend, native_bridge_runtime,
    native_stream_chunk, pack_capabilities_from_abi, report_generation, status_engine_error,
    validate_native_backend_api, validate_native_backend_descriptor, KapslBackendApiPrefixV1,
    NativeCancelTarget, NativeCancellationWatches, NativePackManifest, NativeStreamCallbackContext,
    NativeStreamDropGuard, RequestBridge,
};
use crate::{BackendExecutionMode, BackendPackManifest};
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, CancellationToken, EngineError, GenerationFinishReason, GenerationOutcome,
    InferenceRequest, TensorDtype,
};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct CancelProbe {
    request_id: Mutex<Option<u64>>,
    changed: std::sync::Condvar,
}

unsafe extern "C" fn describe(output: *mut KapslOwnedBuffer, _error: *mut KapslOwnedBuffer) -> i32 {
    if !output.is_null() {
        let mut bytes = br#"{"backend":"test"}"#.to_vec();
        let buffer = KapslOwnedBuffer {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            capacity: bytes.capacity(),
        };
        std::mem::forget(bytes);
        // SAFETY: output was checked above.
        unsafe { *output = buffer };
    }
    KAPSL_STATUS_OK
}

unsafe extern "C" fn initialize(
    _config: *const KapslBackendConfigV1,
    _handle: *mut *mut c_void,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn path_report(
    _handle: *mut c_void,
    _path: KapslSlice,
    _output: *mut KapslOwnedBuffer,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn load(
    _handle: *mut c_void,
    _path: KapslSlice,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn request_report(
    _handle: *mut c_void,
    _request: *const KapslInferenceRequestV1,
    _output: *mut KapslOwnedBuffer,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn infer(
    _handle: *mut c_void,
    _request: *const KapslInferenceRequestV1,
    _result: *mut KapslInferenceResultV1,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn infer_stream(
    _handle: *mut c_void,
    _request: *const KapslInferenceRequestV1,
    _user_data: *mut c_void,
    _on_chunk: Option<KapslBackendStreamChunkFn>,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn cancel(handle: *mut c_void, request_id: u64) -> i32 {
    if handle.is_null() {
        return KAPSL_STATUS_OK;
    }
    // SAFETY: cancellation tests retain this probe until the target is
    // deactivated and every watcher has been dropped.
    let probe = unsafe { &*handle.cast::<CancelProbe>() };
    *probe
        .request_id
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(request_id);
    probe.changed.notify_all();
    KAPSL_STATUS_OK
}

unsafe extern "C" fn json_report(
    _handle: *mut c_void,
    _output: *mut KapslOwnedBuffer,
    _error: *mut KapslOwnedBuffer,
) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn health(_handle: *mut c_void, _error: *mut KapslOwnedBuffer) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn unload(_handle: *mut c_void, _error: *mut KapslOwnedBuffer) -> i32 {
    KAPSL_STATUS_OK
}

unsafe extern "C" fn shutdown(_handle: *mut c_void) {}
unsafe extern "C" fn release(_handle: *mut c_void, _result: *mut KapslInferenceResultV1) {}

unsafe extern "C" fn free_buffer(buffer: KapslOwnedBuffer) {
    if !buffer.ptr.is_null() {
        // SAFETY: tests create buffers from Vec with the recorded layout.
        unsafe {
            drop(Vec::from_raw_parts(buffer.ptr, buffer.len, buffer.capacity));
        }
    }
}

fn complete_api(capabilities: u64) -> KapslBackendApiV1 {
    KapslBackendApiV1 {
        magic: KAPSL_BACKEND_ENTRYPOINT_MAGIC,
        abi_version: KAPSL_BACKEND_ABI_VERSION,
        struct_size: std::mem::size_of::<KapslBackendApiV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        capabilities,
        describe: Some(describe),
        initialize: Some(initialize),
        planned_memory: Some(path_report),
        load_model: Some(load),
        planned_request_memory: Some(request_report),
        infer: Some(infer),
        infer_batch: None,
        infer_stream: if capabilities & KAPSL_BACKEND_CAP_STREAMING != 0 {
            Some(infer_stream)
        } else {
            None
        },
        cancel: if capabilities & KAPSL_BACKEND_CAP_CANCELLATION != 0 {
            Some(cancel)
        } else {
            None
        },
        actual_memory: Some(json_report),
        metrics: Some(json_report),
        model_info: Some(json_report),
        kv_capabilities: None,
        kv_topology: None,
        batching_policy: Some(json_report),
        health_check: Some(health),
        unload: Some(unload),
        shutdown: Some(shutdown),
        release_result: Some(release),
        release_batch_result: None,
        free_buffer: Some(free_buffer),
    }
}

pub(super) fn test_manifest(accelerator_profile: &str, capabilities: u64) -> NativePackManifest {
    let profile = match accelerator_profile {
        "cpu" => "cpu",
        "cuda" => "cuda12",
        "tensorrt" => "tensorrt10",
        other => other,
    };
    NativePackManifest::from(&BackendPackManifest {
        schema_version: 1,
        backend: "onnx".to_string(),
        profile: profile.to_string(),
        pack_version: "1.0.0".to_string(),
        runtime_abi: 1,
        adapter_abi: Some(crate::STANDARD_NATIVE_ADAPTER_ABI.to_string()),
        compatible_kapsl: "*".to_string(),
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator_profile: accelerator_profile.to_string(),
        accelerator_requirements: super::super::BackendAcceleratorRequirements {
            kind: Some(accelerator_profile.to_string()),
            execution_providers: vec![accelerator_profile.to_string()],
            implicit_cpu_fallback: Some(false),
        },
        minimum_cuda: None,
        minimum_driver: None,
        execution_mode: BackendExecutionMode::Native,
        kv_mode: None,
        formats: vec!["onnx".to_string()],
        model_types: Vec::new(),
        tasks: vec!["forward".to_string()],
        capabilities: pack_capabilities_from_abi(capabilities),
        memory_behavior: super::super::BackendMemoryBehavior {
            allocation_scope: (capabilities & KAPSL_BACKEND_CAP_SCOPED_DEVICE_ALLOCATOR != 0)
                .then(|| "kapsl-scoped-device-allocator-v1".to_string()),
            device_allocation: Some(if accelerator_profile == "cpu" {
                "none".to_string()
            } else {
                "host-governed-scoped".to_string()
            }),
            planned_reporting: true,
            live_reporting: true,
            request_reporting: true,
            synchronize_before_free: accelerator_profile != "cpu",
        },
        entrypoint: "lib/libbackend.so".to_string(),
        artifact: "artifact.tar.gz".to_string(),
        download_bytes: 1,
        installed_bytes: 1,
        sha256: "00".repeat(32),
        signature: "signature".to_string(),
        memory: Default::default(),
        installer: Default::default(),
        container: None,
        files_blake3: None,
        files: Default::default(),
        licenses: Vec::new(),
        priority: 0,
    })
}

const OVER_LONG: &str = "Backend error: LLM execution error: Invalid input: prompt is 12002 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)";

#[test]
fn a_pack_refusal_of_a_bad_request_is_invalid_input_with_its_message() {
    let error = status_engine_error(KAPSL_STATUS_BACKEND_ERROR, OVER_LONG.to_string());
    match &error {
            EngineError::InvalidInput { message, .. } => assert_eq!(
                message,
                "prompt is 12002 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)"
            ),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    assert_eq!(
            error.to_string(),
            "Invalid input: prompt is 12002 tokens; this model's TensorRT profile allows up to 1024 (set metadata.llm.tensorrt.max_sequence_length or KAPSL_TRT_PROFILE_MAX_SEQ to raise it)"
        );
}

#[test]
fn a_kapsl_llm_refusal_passed_on_unchanged_is_invalid_input() {
    // the llama.cpp pack sends kapsl-llm's error text as it is
    let error = status_engine_error(
        KAPSL_STATUS_BACKEND_ERROR,
        "Invalid input: prompt has 2348 tokens, exceeding ctx_per_seq=2048".to_string(),
    );
    match &error {
        EngineError::InvalidInput { message, .. } => {
            assert_eq!(
                message,
                "prompt has 2348 tokens, exceeding ctx_per_seq=2048"
            )
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn other_pack_failures_stay_backend_errors() {
    for message in [
        "Backend error: LLM execution error: CUDA out of memory",
        "Backend error: LLM execution error: Invalid input: ",
        "Backend error: something Invalid input: elsewhere",
        "Invalid input: ",
        "decode failed: Invalid input: later in the text",
        "native backend returned status 3 without an error message",
    ] {
        assert!(
            matches!(
                status_engine_error(KAPSL_STATUS_BACKEND_ERROR, message.to_string()),
                EngineError::Backend { .. }
            ),
            "{message}"
        );
    }
    // the marker only counts on the generic backend status
    assert!(matches!(
        status_engine_error(KAPSL_STATUS_PANIC, OVER_LONG.to_string()),
        EngineError::Backend { .. }
    ));
    assert!(matches!(
        status_engine_error(KAPSL_STATUS_CANCELLED, OVER_LONG.to_string()),
        EngineError::Cancelled { .. }
    ));
}

#[test]
fn signed_profile_and_execution_capabilities_must_match_exactly() {
    let cpu = complete_api(KAPSL_BACKEND_CAP_CPU | KAPSL_BACKEND_CAP_MEMORY_REPORTING);
    assert!(validate_native_backend_api(&test_manifest("cpu", cpu.capabilities), &cpu).is_ok());

    let mixed = complete_api(
        KAPSL_BACKEND_CAP_CPU | KAPSL_BACKEND_CAP_CUDA | KAPSL_BACKEND_CAP_MEMORY_REPORTING,
    );
    assert!(
        validate_native_backend_api(&test_manifest("cpu", mixed.capabilities), &mixed).is_err()
    );

    let unmanaged_cuda = complete_api(KAPSL_BACKEND_CAP_CUDA | KAPSL_BACKEND_CAP_MEMORY_REPORTING);
    assert!(validate_native_backend_api(
        &test_manifest("cuda", unmanaged_cuda.capabilities),
        &unmanaged_cuda
    )
    .is_err());
    // Unless its signed manifest says it allocates its device memory itself.
    let mut owner = test_manifest("cuda", unmanaged_cuda.capabilities);
    owner.owns_device_memory = true;
    assert!(validate_native_backend_api(&owner, &unmanaged_cuda).is_ok());

    let governed_cuda = complete_api(
        KAPSL_BACKEND_CAP_CUDA
            | KAPSL_BACKEND_CAP_MEMORY_REPORTING
            | KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR,
    );
    assert!(validate_native_backend_api(
        &test_manifest("cuda", governed_cuda.capabilities),
        &governed_cuda
    )
    .is_ok());

    let mut mismatched = test_manifest("cuda", governed_cuda.capabilities);
    mismatched.accelerator_profile = "tensorrt".to_string();
    assert!(validate_native_backend_api(&mismatched, &governed_cuda).is_err());
}

#[test]
fn descriptor_must_match_the_signed_identity_and_capability_table() {
    let api = complete_api(
        KAPSL_BACKEND_CAP_CUDA
            | KAPSL_BACKEND_CAP_MEMORY_REPORTING
            | KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR,
    );
    let manifest = test_manifest("cuda", api.capabilities);
    let descriptor = serde_json::json!({
        "schema_version": KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1,
        "backend": "onnx",
        "profiles": ["cuda12"],
        "formats": ["onnx"],
        "tasks": ["forward"],
        "backend_abi": KAPSL_BACKEND_ABI_VERSION,
        "wire_format": KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        "execution_mode": "native",
        "governed_device_memory": true,
    });
    assert!(validate_native_backend_descriptor(&manifest, &api, &descriptor).is_ok());

    for (field, value) in [
        ("profiles", serde_json::json!(["cpu"])),
        ("governed_device_memory", serde_json::json!(false)),
        ("execution_mode", serde_json::json!("external")),
    ] {
        let mut invalid = descriptor.clone();
        invalid[field] = value;
        assert!(validate_native_backend_descriptor(&manifest, &api, &invalid).is_err());
    }
}

#[test]
fn cancellation_capability_requires_and_accepts_the_cancel_hook() {
    let capabilities =
        KAPSL_BACKEND_CAP_CPU | KAPSL_BACKEND_CAP_MEMORY_REPORTING | KAPSL_BACKEND_CAP_CANCELLATION;
    let cancellable = complete_api(capabilities);
    assert!(validate_native_backend_api(
        &test_manifest("cpu", cancellable.capabilities),
        &cancellable
    )
    .is_ok());

    let mut contradictory = cancellable;
    contradictory.cancel = None;
    assert!(validate_native_backend_api(
        &test_manifest("cpu", contradictory.capabilities),
        &contradictory
    )
    .is_err());
}

#[test]
fn streaming_capability_requires_and_accepts_the_stream_hook() {
    let capabilities =
        KAPSL_BACKEND_CAP_CPU | KAPSL_BACKEND_CAP_MEMORY_REPORTING | KAPSL_BACKEND_CAP_STREAMING;
    let streaming = complete_api(capabilities);
    assert!(
        validate_native_backend_api(&test_manifest("cpu", streaming.capabilities), &streaming)
            .is_ok()
    );

    let mut contradictory = streaming;
    contradictory.infer_stream = None;
    assert!(validate_native_backend_api(
        &test_manifest("cpu", contradictory.capabilities),
        &contradictory
    )
    .is_err());
}

#[test]
fn cancellation_token_invokes_native_hook_on_dedicated_runtime() {
    let runtime = native_bridge_runtime().unwrap();
    let probe = Box::new(CancelProbe::default());
    let handle = (&*probe as *const CancelProbe).cast_mut().cast::<c_void>();
    let target = Arc::new(NativeCancelTarget::new(handle, Some(cancel)));
    let cancellation = CancellationToken::new();
    let watches =
        NativeCancellationWatches::spawn(Some(&runtime), &target, [(91, cancellation.clone())]);

    cancellation.cancel();

    let observed = probe
        .request_id
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (observed, timeout) = probe
        .changed
        .wait_timeout_while(observed, std::time::Duration::from_secs(2), |value| {
            value.is_none()
        })
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(!timeout.timed_out());
    assert_eq!(*observed, Some(91));
    drop(observed);
    drop(watches);
    target.deactivate();
    assert_eq!(target.cancel(92), None);
}

#[test]
fn dropping_an_unfinished_native_stream_invokes_the_cancel_hook() {
    let probe = Box::new(CancelProbe::default());
    let handle = (&*probe as *const CancelProbe).cast_mut().cast::<c_void>();
    let target = Arc::new(NativeCancelTarget::new(handle, Some(cancel)));
    let completed = Arc::new(AtomicBool::new(false));
    drop(NativeStreamDropGuard {
        target: Arc::clone(&target),
        request_id: 93,
        completed,
    });
    assert_eq!(
        *probe
            .request_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
        Some(93)
    );
    target.deactivate();
}

#[test]
fn dropping_a_completed_native_stream_does_not_cancel_it() {
    let probe = Box::new(CancelProbe::default());
    let handle = (&*probe as *const CancelProbe).cast_mut().cast::<c_void>();
    let target = Arc::new(NativeCancelTarget::new(handle, Some(cancel)));
    let completed = Arc::new(AtomicBool::new(true));
    drop(NativeStreamDropGuard {
        target: Arc::clone(&target),
        request_id: 94,
        completed,
    });
    assert_eq!(
        *probe
            .request_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
        None
    );
    target.deactivate();
}

#[test]
fn request_bridge_borrows_contiguous_tensor_views_without_json_payloads() {
    let input = BinaryTensorPacket::new(
        vec![1, 2],
        TensorDtype::Float32,
        vec![0; 2 * std::mem::size_of::<f32>()],
    )
    .unwrap();
    let cancellation = CancellationToken::new();
    let mut request = InferenceRequest::new(input);
    request.cancellation = Some(cancellation.clone());
    let mut bridge = RequestBridge::new(&request).unwrap();
    let wire = bridge.wire(7);
    assert_eq!(wire.request_id, 7);
    assert_eq!(wire.input_count, 1);
    // SAFETY: the bridge and request remain live in this scope.
    let named = unsafe { &*wire.inputs };
    assert_eq!(named.tensor.data, request.input.data.as_ptr().cast());
    assert_eq!(named.tensor.byte_len, request.input.data.len() as u64);
    assert_eq!(named.tensor.memory_kind, KAPSL_MEMORY_HOST);
    assert_ne!(named.tensor.flags & KAPSL_TENSOR_FLAG_CONTIGUOUS, 0);
    // Only small request metadata is JSON; tensor bytes are direct views.
    assert!(bridge.metadata_json.len() < request.input.data.len() + 128);
    // The borrowed callback covers cancellation that races adapter dispatch
    // before the explicit cancel hook can find the request ID.
    assert_eq!(
        unsafe {
            wire.is_cancelled.expect("request cancellation callback")(
                wire.cancellation_context,
                wire.request_id,
            )
        },
        0
    );
    cancellation.cancel();
    assert_eq!(
        unsafe {
            wire.is_cancelled.expect("request cancellation callback")(
                wire.cancellation_context,
                wire.request_id,
            )
        },
        1
    );
}

/// The shape and byte length the bridge passes for one text input.
fn passed_text_tensor(shape: Vec<i64>, text: &[u8]) -> Result<(Vec<i64>, u64), EngineError> {
    let request = InferenceRequest::new(BinaryTensorPacket {
        shape,
        dtype: TensorDtype::Utf8,
        data: text.to_vec(),
    });
    let mut bridge = RequestBridge::new(&request)?;
    let wire = bridge.wire(1);
    // SAFETY: the bridge and request remain live in this scope.
    let tensor = unsafe { &(*wire.inputs).tensor };
    let shape = unsafe { std::slice::from_raw_parts(tensor.shape, tensor.rank as usize) };
    Ok((shape.to_vec(), tensor.byte_len))
}

#[test]
fn request_bridge_passes_a_one_string_prompt_by_its_byte_length() {
    // Clients send a prompt as one string ([1], or [1, 1] in the Python SDK
    // README), which Kapsl 0.3.2's llama.cpp host took.
    let prompt = b"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n";
    let len = prompt.len() as i64;
    for shape in [vec![], vec![1], vec![1, 1]] {
        assert_eq!(
            passed_text_tensor(shape.clone(), prompt).unwrap(),
            (vec![1, len], prompt.len() as u64),
            "shape {shape:?}"
        );
    }
    // Byte-length shapes pass as they are.
    for shape in [vec![len], vec![1, len]] {
        assert_eq!(passed_text_tensor(shape.clone(), prompt).unwrap().0, shape);
    }
    assert_eq!(passed_text_tensor(vec![1], b"x").unwrap().0, vec![1]);
    // Any other mismatch is still refused.
    for shape in [vec![2], vec![1, 2], vec![len + 1]] {
        let error = passed_text_tensor(shape.clone(), prompt).unwrap_err();
        assert!(
            error.to_string().contains("Data length mismatch"),
            "{shape:?}: {error}"
        );
    }
    assert!(passed_text_tensor(vec![1], b"").is_err());
    let numbers = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: vec![0; 8],
    });
    assert!(RequestBridge::new(&numbers).is_err());
}

#[test]
fn request_bridge_passes_one_string_additional_inputs_by_their_byte_length() {
    let mut request = InferenceRequest::new(
        BinaryTensorPacket::new(vec![5], TensorDtype::Utf8, b"query".to_vec()).unwrap(),
    );
    request
        .additional_inputs
        .push(kapsl_engine_api::NamedTensor {
            name: "document.0".to_string(),
            tensor: BinaryTensorPacket {
                shape: vec![1],
                dtype: TensorDtype::Utf8,
                data: b"a document".to_vec(),
            },
        });
    let mut bridge = RequestBridge::new(&request).unwrap();
    let wire = bridge.wire(1);
    assert_eq!(wire.input_count, 2);
    // SAFETY: the bridge and request remain live in this scope.
    let inputs = unsafe { std::slice::from_raw_parts(wire.inputs, 2) };
    let shape = |index: usize| unsafe {
        std::slice::from_raw_parts(
            inputs[index].tensor.shape,
            inputs[index].tensor.rank as usize,
        )
        .to_vec()
    };
    assert_eq!(shape(0), vec![5]);
    assert_eq!(shape(1), vec![1, 10]);
}

#[test]
fn output_bridge_rejects_device_or_noncontiguous_results() {
    let shape = [1_i64];
    let data = [0_u8; 4];
    let mut output = KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(b"output"),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: KAPSL_DTYPE_F32,
            memory_kind: KAPSL_MEMORY_CUDA,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS,
            device_id: 0,
            rank: 1,
            shape: shape.as_ptr(),
            strides: std::ptr::null(),
            data: data.as_ptr().cast(),
            byte_len: data.len() as u64,
        },
    };
    assert!(copy_output_tensor(&output).is_err());
    output.tensor.memory_kind = KAPSL_MEMORY_HOST;
    output.tensor.flags = 0;
    assert!(copy_output_tensor(&output).is_err());
    output.tensor.flags = KAPSL_TENSOR_FLAG_CONTIGUOUS;
    assert!(copy_output_tensor(&output).is_ok());
    output.tensor.flags = KAPSL_TENSOR_FLAG_CONTIGUOUS | (1 << 31);
    assert!(copy_output_tensor(&output).is_err());
}

#[test]
fn stream_callback_copies_borrowed_chunks_into_the_bounded_bridge() {
    let (sender, receiver) = async_channel::bounded(1);
    let mut context = NativeStreamCallbackContext {
        request_id: 9,
        caller: None,
        sender,
        callback_error: None,
        consumer_closed: false,
    };
    let shape = [1_i64, 5_i64];
    let mut data = b"hello".to_vec();
    let output = KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(b"token"),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: KAPSL_DTYPE_UTF8,
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
            device_id: -1,
            rank: shape.len() as u32,
            shape: shape.as_ptr(),
            strides: std::ptr::null(),
            data: data.as_ptr().cast(),
            byte_len: data.len() as u64,
        },
    };
    let result = KapslInferenceResultV1 {
        struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
        output_count: 1,
        outputs: &output,
        metadata_json: KapslSlice::empty(),
        owner_context: std::ptr::null_mut(),
    };
    // SAFETY: every borrowed callback value remains live for this call.
    assert_eq!(
        unsafe {
            native_stream_chunk(
                (&mut context as *mut NativeStreamCallbackContext).cast(),
                9,
                &result,
            )
        },
        KAPSL_STATUS_OK
    );
    data.fill(b'x');
    let packet = receiver.recv_blocking().expect("stream chunk").unwrap();
    assert_eq!(packet.dtype, TensorDtype::Utf8);
    assert_eq!(packet.shape, vec![1, 5]);
    assert_eq!(packet.data, b"hello");
}

#[test]
fn the_last_stream_chunk_reports_how_the_generation_ended() {
    let (sender, receiver) = async_channel::bounded(1);
    let caller = CancellationToken::new();
    let mut context = NativeStreamCallbackContext {
        request_id: 9,
        caller: Some(caller.clone()),
        sender,
        callback_error: None,
        consumer_closed: false,
    };
    let mut push = |metadata: &[u8]| {
        let mut result = KapslInferenceResultV1::empty();
        result.metadata_json = KapslSlice::from_bytes(metadata);
        // SAFETY: the context and the borrowed result are live for this call.
        unsafe {
            native_stream_chunk(
                (&mut context as *mut NativeStreamCallbackContext).cast(),
                9,
                &result,
            )
        }
    };

    let report = br#"{"generation": {"finish_reason": "length", "prompt_tokens": 12,
        "completion_tokens": 8, "later": 1}, "unknown": true}"#;
    assert_eq!(push(report), KAPSL_STATUS_OK);
    assert_eq!(
        caller.generation(),
        Some(GenerationOutcome::new(
            GenerationFinishReason::Length,
            12,
            8
        ))
    );
    assert!(receiver.try_recv().is_err(), "a report is not output");

    // A chunk with neither an output nor a report is still an error.
    assert_eq!(push(b""), KAPSL_STATUS_BACKEND_ERROR);
    assert!(context.callback_error.is_some());
}

#[test]
fn an_unreadable_generation_report_does_not_fail_the_reply() {
    for metadata in [
        &b""[..],
        b"not json",
        b"{}",
        br#"{"generation": {"finish_reason": "mystery", "prompt_tokens": 1, "completion_tokens": 1}}"#,
    ] {
        let caller = CancellationToken::new();
        let mut request = InferenceRequest::new(
            BinaryTensorPacket::new(vec![1, 2], TensorDtype::Utf8, b"hi".to_vec()).unwrap(),
        );
        request.cancellation = Some(caller.clone());
        let mut result = KapslInferenceResultV1::empty();
        result.metadata_json = KapslSlice::from_bytes(metadata);
        report_generation(&request, &result);
        assert_eq!(caller.generation(), None);
    }
}

#[test]
fn stream_callback_applies_backpressure_when_the_bounded_bridge_is_full() {
    let (sender, receiver) = async_channel::bounded(1);
    sender
        .send_blocking(Err(EngineError::backend("occupied")))
        .unwrap();
    let producer = std::thread::spawn(move || {
        let mut context = NativeStreamCallbackContext {
            request_id: 10,
            caller: None,
            sender,
            callback_error: None,
            consumer_closed: false,
        };
        let shape = [1_i64];
        let data = *b"x";
        let output = KapslNamedTensorViewV1 {
            struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
            reserved: 0,
            name: KapslSlice::from_bytes(b"token"),
            tensor: KapslTensorViewV1 {
                struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
                dtype: KAPSL_DTYPE_UTF8,
                memory_kind: KAPSL_MEMORY_HOST,
                flags: KAPSL_TENSOR_FLAG_CONTIGUOUS,
                device_id: -1,
                rank: 1,
                shape: shape.as_ptr(),
                strides: std::ptr::null(),
                data: data.as_ptr().cast(),
                byte_len: 1,
            },
        };
        let result = KapslInferenceResultV1 {
            struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
            output_count: 1,
            outputs: &output,
            metadata_json: KapslSlice::empty(),
            owner_context: std::ptr::null_mut(),
        };
        // SAFETY: every borrowed callback value remains live for this call.
        let status = unsafe {
            native_stream_chunk(
                (&mut context as *mut NativeStreamCallbackContext).cast(),
                10,
                &result,
            )
        };
        (
            status,
            context.consumer_closed,
            context.callback_error.is_none(),
        )
    });

    assert!(receiver.recv_blocking().expect("occupied slot").is_err());
    let (status, consumer_closed, callback_clean) = producer.join().unwrap();
    assert_eq!(status, KAPSL_STATUS_OK);
    assert!(!consumer_closed);
    assert!(callback_clean);
    let packet = receiver
        .recv_blocking()
        .expect("backpressured stream chunk")
        .unwrap();
    assert_eq!(packet.data, b"x");
}

#[test]
fn stream_callback_cancels_when_the_bounded_bridge_is_closed() {
    let (sender, receiver) = async_channel::bounded(1);
    drop(receiver);
    let mut context = NativeStreamCallbackContext {
        request_id: 10,
        caller: None,
        sender,
        callback_error: None,
        consumer_closed: false,
    };
    let shape = [1_i64];
    let data = *b"x";
    let output = KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(b"token"),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: KAPSL_DTYPE_UTF8,
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS,
            device_id: -1,
            rank: 1,
            shape: shape.as_ptr(),
            strides: std::ptr::null(),
            data: data.as_ptr().cast(),
            byte_len: 1,
        },
    };
    let result = KapslInferenceResultV1 {
        struct_size: std::mem::size_of::<KapslInferenceResultV1>() as u32,
        output_count: 1,
        outputs: &output,
        metadata_json: KapslSlice::empty(),
        owner_context: std::ptr::null_mut(),
    };
    // SAFETY: every borrowed callback value remains live for this call.
    assert_eq!(
        unsafe {
            native_stream_chunk(
                (&mut context as *mut NativeStreamCallbackContext).cast(),
                10,
                &result,
            )
        },
        KAPSL_STATUS_CANCELLED
    );
    assert!(context.consumer_closed);
    assert!(context.callback_error.is_none());
}

#[test]
fn descriptor_is_released_through_the_same_function_table() {
    let api = complete_api(KAPSL_BACKEND_CAP_CPU | KAPSL_BACKEND_CAP_MEMORY_REPORTING);
    let descriptor = describe_backend(&api).unwrap();
    assert_eq!(descriptor["backend"], "test");
}

#[test]
fn truncated_api_table_is_rejected_before_full_table_read() {
    let prefix = KapslBackendApiPrefixV1 {
        magic: KAPSL_BACKEND_ENTRYPOINT_MAGIC,
        abi_version: KAPSL_BACKEND_ABI_VERSION,
        struct_size: std::mem::size_of::<KapslBackendApiPrefixV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
    };
    // SAFETY: the helper reads only `prefix` after observing its truncated
    // size and returns before attempting to read a complete function table.
    let result = unsafe {
        copy_native_backend_api(
            (&prefix as *const KapslBackendApiPrefixV1).cast::<KapslBackendApiV1>(),
        )
    };
    assert!(result.is_err());
}
