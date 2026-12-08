//! What a model that takes token IDs expects: the dtype and the length
//! of its token input, and the auxiliary inputs it names.

use kapsl_engine_api::{EngineModelInfo, TensorDtype};
use std::str::FromStr;

#[derive(Debug, Clone, Copy)]
pub(super) enum AuxiliaryInputKind {
    AttentionMask,
    TokenTypeIds,
    PositionIds,
}

#[derive(Debug, Clone)]
pub(super) struct AuxiliaryInput {
    pub(super) name: String,
    pub(super) dtype: TensorDtype,
    pub(super) kind: AuxiliaryInputKind,
}

#[derive(Debug, Clone)]
pub(super) struct EmbeddingModelContract {
    pub(super) input_dtype: TensorDtype,
    pub(super) fixed_sequence_length: Option<usize>,
    pub(super) native_output_dimensions: Option<usize>,
    pub(super) auxiliary_inputs: Vec<AuxiliaryInput>,
}

impl EmbeddingModelContract {
    pub(super) fn from_engine_info(info: &EngineModelInfo) -> Result<Self, String> {
        let Some(primary_name) = info.input_names.first() else {
            return Err("Embedding model reports no input tensors".to_string());
        };
        let primary_name_lower = primary_name.to_ascii_lowercase();
        if !primary_name_lower.contains("input_ids") && primary_name_lower != "input" {
            return Err(format!(
                "Embedding model's first input is '{primary_name}', expected an input_ids tensor"
            ));
        }

        let primary_dtype = model_input_dtype(info, 0)?;
        ensure_integer_dtype(primary_dtype, primary_name)?;
        let primary_shape = info.input_shapes.first().map(Vec::as_slice).unwrap_or(&[]);
        validate_rank_two(primary_name, primary_shape)?;
        if primary_shape
            .first()
            .copied()
            .is_some_and(|batch| batch > 0 && batch != 1)
        {
            return Err(format!(
                "Embedding model requires a fixed batch size of {}; the OpenAI adapter executes one input per scheduled request",
                primary_shape[0]
            ));
        }
        let fixed_sequence_length = primary_shape
            .get(1)
            .copied()
            .filter(|dimension| *dimension > 0)
            .and_then(|dimension| usize::try_from(dimension).ok());

        let mut auxiliary_inputs = Vec::new();
        for (index, name) in info.input_names.iter().enumerate().skip(1) {
            let lower = name.to_ascii_lowercase();
            let kind = if lower.contains("attention_mask") {
                AuxiliaryInputKind::AttentionMask
            } else if lower.contains("token_type_ids") || lower.contains("segment_ids") {
                AuxiliaryInputKind::TokenTypeIds
            } else if lower.contains("position_ids") {
                AuxiliaryInputKind::PositionIds
            } else {
                return Err(format!(
                    "Embedding model input '{name}' is not supported by the text adapter"
                ));
            };
            let dtype = model_input_dtype(info, index)?;
            ensure_integer_dtype(dtype, name)?;
            let shape = info
                .input_shapes
                .get(index)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            validate_rank_two(name, shape)?;
            if shape
                .first()
                .copied()
                .is_some_and(|batch| batch > 0 && batch != 1)
            {
                return Err(format!(
                    "Embedding model input '{name}' requires unsupported fixed batch size {}",
                    shape[0]
                ));
            }
            if let (Some(primary), Some(auxiliary)) = (
                fixed_sequence_length,
                shape
                    .get(1)
                    .copied()
                    .filter(|dimension| *dimension > 0)
                    .and_then(|dimension| usize::try_from(dimension).ok()),
            ) {
                if primary != auxiliary {
                    return Err(format!(
                        "Embedding model inputs disagree on fixed sequence length ({primary} vs {auxiliary} for '{name}')"
                    ));
                }
            }
            auxiliary_inputs.push(AuxiliaryInput {
                name: name.clone(),
                dtype,
                kind,
            });
        }

        if let Some(dtype) = info.output_dtypes.first() {
            if TensorDtype::from_str(dtype).ok() != Some(TensorDtype::Float32) {
                return Err(format!(
                    "Embedding model output dtype '{dtype}' is unsupported; expected float32"
                ));
            }
        }
        let native_output_dimensions = info
            .output_shapes
            .first()
            .and_then(|shape| shape.last())
            .copied()
            .filter(|dimension| *dimension > 0)
            .and_then(|dimension| usize::try_from(dimension).ok());

        Ok(Self {
            input_dtype: primary_dtype,
            fixed_sequence_length,
            native_output_dimensions,
            auxiliary_inputs,
        })
    }
}

fn model_input_dtype(info: &EngineModelInfo, index: usize) -> Result<TensorDtype, String> {
    let Some(dtype) = info.input_dtypes.get(index) else {
        // Older engine implementations did not report dtypes. ONNX text
        // encoders overwhelmingly use int64, which is the backend's own
        // auto-fill default for masks and position IDs.
        return Ok(TensorDtype::Int64);
    };
    TensorDtype::from_str(dtype).map_err(|_| {
        format!(
            "Embedding model input '{}' reports unsupported dtype '{dtype}'",
            info.input_names
                .get(index)
                .map(String::as_str)
                .unwrap_or("unknown")
        )
    })
}

fn ensure_integer_dtype(dtype: TensorDtype, name: &str) -> Result<(), String> {
    if matches!(dtype, TensorDtype::Int32 | TensorDtype::Int64) {
        Ok(())
    } else {
        Err(format!(
            "Embedding model input '{name}' uses {dtype}; only int32 and int64 token tensors are supported"
        ))
    }
}

fn validate_rank_two(name: &str, shape: &[i64]) -> Result<(), String> {
    if !shape.is_empty() && shape.len() != 2 {
        return Err(format!(
            "Embedding model input '{name}' has shape {shape:?}; expected [batch, sequence]"
        ));
    }
    Ok(())
}
