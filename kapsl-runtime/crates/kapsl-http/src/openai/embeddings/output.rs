//! The vectors of the reply: reading the model's output, cutting it to
//! the requested dimensions and encoding it.

use crate::openai::embeddings::EmbeddingEncoding;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

pub(super) fn decode_embedding_output(
    packet: BinaryTensorPacket,
    expected_batch: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if packet.dtype != TensorDtype::Float32 {
        return Err(format!(
            "Embedding backend returned {}, expected float32",
            packet.dtype
        ));
    }
    let [batch, dimensions] = packet.shape.as_slice() else {
        return Err(format!(
            "Embedding backend returned shape {:?}, expected [batch, dimensions]",
            packet.shape
        ));
    };
    let batch = usize::try_from(*batch)
        .ok()
        .filter(|batch| *batch > 0)
        .ok_or_else(|| format!("Embedding backend returned invalid batch dimension {batch}"))?;
    let dimensions = usize::try_from(*dimensions)
        .ok()
        .filter(|dimensions| *dimensions > 0)
        .ok_or_else(|| {
            format!("Embedding backend returned invalid output dimension {dimensions}")
        })?;
    if batch != expected_batch {
        return Err(format!(
            "Embedding backend returned {batch} rows, expected {expected_batch}"
        ));
    }
    let expected_values = batch
        .checked_mul(dimensions)
        .ok_or_else(|| "Embedding output shape overflow".to_string())?;
    let expected_bytes = expected_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "Embedding output byte length overflow".to_string())?;
    if packet.data.len() != expected_bytes {
        return Err(format!(
            "Embedding backend returned {} bytes but shape {:?} requires {expected_bytes}",
            packet.data.len(),
            packet.shape
        ));
    }

    let values = packet
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect::<Vec<_>>();
    if values.iter().any(|value| !value.is_finite()) {
        return Err("Embedding backend returned a non-finite value".to_string());
    }
    Ok(values
        .chunks_exact(dimensions)
        .map(<[f32]>::to_vec)
        .collect())
}

pub(super) fn apply_dimensions(
    values: &mut Vec<f32>,
    dimensions: Option<usize>,
) -> Result<(), String> {
    let Some(dimensions) = dimensions else {
        return Ok(());
    };
    if dimensions == 0 {
        return Err("dimensions must be at least 1".to_string());
    }
    if dimensions > values.len() {
        return Err(format!(
            "dimensions={dimensions} exceeds the model's native embedding size of {}",
            values.len()
        ));
    }
    if dimensions == values.len() {
        return Ok(());
    }

    values.truncate(dimensions);
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in values {
            *value /= norm;
        }
    }
    Ok(())
}

pub(super) fn encoded_embedding(values: &[f32], encoding: EmbeddingEncoding) -> serde_json::Value {
    match encoding {
        EmbeddingEncoding::Float => serde_json::json!(values),
        EmbeddingEncoding::Base64 => {
            let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            serde_json::Value::String(BASE64.encode(bytes))
        }
    }
}
