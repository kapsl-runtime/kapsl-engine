//! Converting requests and results between engine types and the pack
//! ABI.

use crate::native::{
    request_cancelled, CancellationContext, MAX_JSON_BUFFER_BYTES, MAX_RESULT_TENSORS,
    MAX_TENSOR_RANK,
};
use kapsl_backend_abi::*;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, GenerationOutcome, InferenceRequest, TensorDtype,
};
use kapsl_engine_core::runtime::serving::one_string_text_shape;

pub(super) struct RequestBridge<'a> {
    request: &'a InferenceRequest,
    /// The shapes passed instead of the request's own (see
    /// [`one_string_text_shape`]); the views point into them.
    _shapes: Vec<Option<Vec<i64>>>,
    views: Vec<KapslNamedTensorViewV1>,
    input_count: u32,
    pub(super) metadata_json: Vec<u8>,
    cancellation: CancellationContext,
}

impl<'a> RequestBridge<'a> {
    pub(super) fn new(request: &'a InferenceRequest) -> Result<Self, EngineError> {
        let mut inputs = Vec::with_capacity(request.additional_inputs.len() + 1);
        inputs.push((b"input".as_slice(), &request.input));
        for input in &request.additional_inputs {
            if input.name.is_empty() {
                return Err(EngineError::invalid_input(
                    "native backend additional input name may not be empty",
                ));
            }
            inputs.push((input.name.as_bytes(), &input.tensor));
        }
        // A prompt sent as one string is passed by its byte length.
        let shapes: Vec<Option<Vec<i64>>> = inputs
            .iter()
            .map(|(_, packet)| one_string_text_shape(packet))
            .collect();
        for ((_, packet), shape) in inputs.iter().zip(&shapes) {
            if shape.is_none() {
                packet.validate()?;
            }
        }

        let views = inputs
            .iter()
            .zip(&shapes)
            .map(|((name, packet), shape)| {
                named_tensor_view(name, packet, shape.as_deref().unwrap_or(&packet.shape))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_count = u32::try_from(views.len())
            .map_err(|_| EngineError::invalid_input("native input count exceeds backend ABI v1"))?;
        let metadata_json = serde_json::to_vec(&serde_json::json!({
            "session_id": request.session_id,
            "metadata": request.metadata,
        }))
        .map_err(|error| EngineError::invalid_input(format!("encode request metadata: {error}")))?;
        if metadata_json.len() > MAX_JSON_BUFFER_BYTES {
            return Err(EngineError::invalid_input(format!(
                "native request metadata exceeds {MAX_JSON_BUFFER_BYTES} bytes"
            )));
        }
        Ok(Self {
            request,
            _shapes: shapes,
            views,
            input_count,
            metadata_json,
            cancellation: CancellationContext {
                token: request.cancellation.clone(),
            },
        })
    }

    pub(super) fn wire(&mut self, request_id: u64) -> KapslInferenceRequestV1 {
        let _hold = self.request;
        KapslInferenceRequestV1 {
            struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
            wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
            request_id,
            inputs: self.views.as_ptr(),
            input_count: self.input_count,
            reserved: 0,
            metadata_json: KapslSlice::from_bytes(&self.metadata_json),
            cancellation_context: (&mut self.cancellation as *mut CancellationContext).cast(),
            is_cancelled: Some(request_cancelled),
        }
    }
}

fn named_tensor_view(
    name: &[u8],
    packet: &BinaryTensorPacket,
    shape: &[i64],
) -> Result<KapslNamedTensorViewV1, EngineError> {
    let rank = u32::try_from(shape.len())
        .map_err(|_| EngineError::invalid_input("tensor rank exceeds backend ABI v1"))?;
    let byte_len = u64::try_from(packet.data.len())
        .map_err(|_| EngineError::invalid_input("tensor byte length exceeds backend ABI v1"))?;
    Ok(KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(name),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: dtype_to_abi(packet.dtype),
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
            device_id: -1,
            rank,
            shape: shape.as_ptr(),
            strides: std::ptr::null(),
            data: packet.data.as_ptr().cast(),
            byte_len,
        },
    })
}

fn dtype_to_abi(dtype: TensorDtype) -> u32 {
    match dtype {
        TensorDtype::Float32 => KAPSL_DTYPE_F32,
        TensorDtype::Float64 => KAPSL_DTYPE_F64,
        TensorDtype::Float16 => KAPSL_DTYPE_F16,
        TensorDtype::Int32 => KAPSL_DTYPE_I32,
        TensorDtype::Int64 => KAPSL_DTYPE_I64,
        TensorDtype::Uint8 => KAPSL_DTYPE_U8,
        TensorDtype::Utf8 => KAPSL_DTYPE_UTF8,
    }
}

fn dtype_from_abi(dtype: u32) -> Result<TensorDtype, EngineError> {
    match dtype {
        KAPSL_DTYPE_F32 => Ok(TensorDtype::Float32),
        KAPSL_DTYPE_F64 => Ok(TensorDtype::Float64),
        KAPSL_DTYPE_F16 => Ok(TensorDtype::Float16),
        KAPSL_DTYPE_I32 => Ok(TensorDtype::Int32),
        KAPSL_DTYPE_I64 => Ok(TensorDtype::Int64),
        KAPSL_DTYPE_U8 => Ok(TensorDtype::Uint8),
        KAPSL_DTYPE_UTF8 => Ok(TensorDtype::Utf8),
        other => Err(EngineError::backend(format!(
            "native backend returned unsupported tensor dtype {other}"
        ))),
    }
}

/// What a result's `metadata_json` may say (CONTRACT.md section 5). Members
/// the host does not know are ignored.
#[derive(serde::Deserialize)]
struct ResultMetadata {
    generation: Option<GenerationOutcome>,
}

/// How the generation ended, when the backend reports it. A reply is complete
/// without the report, so one the host cannot read costs only the report.
pub(super) fn generation_outcome(result: &KapslInferenceResultV1) -> Option<GenerationOutcome> {
    if result.struct_size < std::mem::size_of::<KapslInferenceResultV1>() as u32
        || result.metadata_json.len > MAX_JSON_BUFFER_BYTES
    {
        return None;
    }
    // SAFETY: the adapter keeps the metadata until the result is released.
    let bytes = unsafe { result.metadata_json.as_bytes() }.filter(|bytes| !bytes.is_empty())?;
    match serde_json::from_slice::<ResultMetadata>(bytes) {
        Ok(metadata) => metadata.generation,
        Err(error) => {
            log::debug!("ignoring unreadable native result metadata: {error}");
            None
        }
    }
}

/// Hand the result's generation report to whoever sent the request.
pub(super) fn report_generation(request: &InferenceRequest, result: &KapslInferenceResultV1) {
    if let (Some(caller), Some(outcome)) =
        (request.cancellation.as_ref(), generation_outcome(result))
    {
        caller.report_generation(outcome);
    }
}

pub(super) fn copy_single_result(
    result: &KapslInferenceResultV1,
) -> Result<BinaryTensorPacket, EngineError> {
    validate_struct_size::<KapslInferenceResultV1>(result.struct_size, "inference result")?;
    if result.output_count != 1 {
        return Err(EngineError::backend(format!(
            "native backend must return exactly one postprocessed output, returned {}",
            result.output_count
        )));
    }
    if result.outputs.is_null() {
        return Err(EngineError::backend(
            "native backend returned a null output array",
        ));
    }
    // SAFETY: the adapter owns one result entry until release_result below.
    let output = unsafe { &*result.outputs };
    copy_output_tensor(output)
}

pub(super) fn copy_batch_results(
    result: &KapslInferenceBatchResultV1,
    requests: &[InferenceRequest],
) -> Result<Vec<BinaryTensorPacket>, EngineError> {
    let expected = requests.len();
    validate_struct_size::<KapslInferenceBatchResultV1>(
        result.struct_size,
        "batch inference result",
    )?;
    let count = usize::try_from(result.result_count)
        .map_err(|_| EngineError::backend("native batch result count exceeds this platform"))?;
    if count != expected || count > MAX_RESULT_TENSORS {
        return Err(EngineError::backend(format!(
            "native backend returned {count} batch results for {expected} requests"
        )));
    }
    if count > 0 && result.results.is_null() {
        return Err(EngineError::backend(
            "native backend returned a null batch result array",
        ));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: count was bounded and the adapter retains the array until the
    // batch release guard is dropped.
    let results = unsafe { std::slice::from_raw_parts(result.results, count) };
    let outputs = results.iter().map(copy_single_result).collect();
    for (request, result) in requests.iter().zip(results) {
        report_generation(request, result);
    }
    outputs
}

pub(super) fn copy_output_tensor(
    output: &KapslNamedTensorViewV1,
) -> Result<BinaryTensorPacket, EngineError> {
    validate_struct_size::<KapslNamedTensorViewV1>(output.struct_size, "named tensor result")?;
    validate_struct_size::<KapslTensorViewV1>(output.tensor.struct_size, "tensor result")?;
    if output.reserved != 0 {
        return Err(EngineError::backend(
            "native backend returned non-zero reserved tensor metadata",
        ));
    }
    let supported_flags = KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY;
    if output.tensor.flags & !supported_flags != 0 {
        return Err(EngineError::backend(format!(
            "native backend returned unsupported tensor flags 0x{:x}",
            output.tensor.flags & !supported_flags
        )));
    }
    if !matches!(
        output.tensor.memory_kind,
        KAPSL_MEMORY_HOST | KAPSL_MEMORY_HOST_PINNED
    ) {
        return Err(EngineError::backend(format!(
            "native backend returned memory kind {}; engine tensor output requires host-visible storage",
            output.tensor.memory_kind
        )));
    }
    if output.tensor.flags & KAPSL_TENSOR_FLAG_CONTIGUOUS == 0 {
        return Err(EngineError::backend(
            "native backend returned a non-contiguous output tensor",
        ));
    }
    let rank = usize::try_from(output.tensor.rank)
        .map_err(|_| EngineError::backend("native output rank exceeds this platform"))?;
    if rank > MAX_TENSOR_RANK || (rank > 0 && output.tensor.shape.is_null()) {
        return Err(EngineError::backend(format!(
            "native backend returned invalid tensor rank {rank}"
        )));
    }
    let shape = if rank == 0 {
        Vec::new()
    } else {
        // SAFETY: the non-zero rank is bounded and shape storage belongs to
        // the live adapter result.
        unsafe { std::slice::from_raw_parts(output.tensor.shape, rank) }.to_vec()
    };
    let len = usize::try_from(output.tensor.byte_len)
        .map_err(|_| EngineError::backend("native output byte length exceeds this platform"))?;
    if len > 0 && output.tensor.data.is_null() {
        return Err(EngineError::backend(
            "native backend returned null storage for a non-empty tensor",
        ));
    }
    let data = if len == 0 {
        Vec::new()
    } else {
        // SAFETY: non-empty result storage is non-null and retained by the
        // release guard until after this copy.
        unsafe { std::slice::from_raw_parts(output.tensor.data.cast::<u8>(), len) }.to_vec()
    };
    BinaryTensorPacket::new(shape, dtype_from_abi(output.tensor.dtype)?, data)
}

fn validate_struct_size<T>(actual: u32, name: &str) -> Result<(), EngineError> {
    let expected = std::mem::size_of::<T>() as u32;
    if actual < expected {
        Err(EngineError::backend(format!(
            "native backend {name} struct is {actual} bytes, expected at least {expected}"
        )))
    } else {
        Ok(())
    }
}
