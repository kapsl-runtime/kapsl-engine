//! What a request asks for: its input, as text or as token arrays, and
//! the encoding of the vectors in the reply.

use crate::openai::embeddings::MAX_INPUTS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EmbeddingEncoding {
    Float,
    Base64,
}

impl EmbeddingEncoding {
    pub(super) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value
            .unwrap_or("float")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "float" => Ok(Self::Float),
            "base64" => Ok(Self::Base64),
            other => Err(format!(
                "encoding_format must be 'float' or 'base64', got '{other}'"
            )),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ParsedEmbeddingInput {
    Text(Vec<String>),
    Tokens(Vec<Vec<u32>>),
}

impl ParsedEmbeddingInput {
    pub(super) fn parse(value: &serde_json::Value) -> Result<Self, String> {
        if let Some(text) = value.as_str() {
            validate_text(text, 0)?;
            return Ok(Self::Text(vec![text.to_string()]));
        }

        let Some(items) = value.as_array() else {
            return Err(
                "input must be a string, an array of strings, an array of token IDs, or an array of token-ID arrays"
                    .to_string(),
            );
        };
        if items.is_empty() {
            return Err("input must contain at least one item".to_string());
        }

        let parsed = if items.iter().all(serde_json::Value::is_string) {
            let texts = items
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let text = value.as_str().expect("checked string");
                    validate_text(text, index)?;
                    Ok(text.to_string())
                })
                .collect::<Result<Vec<_>, String>>()?;
            Self::Text(texts)
        } else if items.iter().all(serde_json::Value::is_number) {
            Self::Tokens(vec![parse_token_array(items, 0)?])
        } else if items.iter().all(serde_json::Value::is_array) {
            let token_arrays = items
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    parse_token_array(value.as_array().expect("checked array"), index)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Self::Tokens(token_arrays)
        } else {
            return Err(
                "input arrays must contain only strings, only integer token IDs, or only token-ID arrays"
                    .to_string(),
            );
        };

        if parsed.len() > MAX_INPUTS {
            return Err(format!(
                "input contains {} items; at most {MAX_INPUTS} are supported",
                parsed.len()
            ));
        }
        Ok(parsed)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Text(values) => values.len(),
            Self::Tokens(values) => values.len(),
        }
    }
}

fn validate_text(text: &str, index: usize) -> Result<(), String> {
    if text.is_empty() {
        return Err(format!("input[{index}] must not be an empty string"));
    }
    Ok(())
}

fn parse_token_array(items: &[serde_json::Value], input_index: usize) -> Result<Vec<u32>, String> {
    if items.is_empty() {
        return Err(format!(
            "input[{input_index}] must contain at least one token ID"
        ));
    }
    items
        .iter()
        .enumerate()
        .map(|(token_index, value)| {
            let token = value.as_u64().ok_or_else(|| {
                format!(
                    "input[{input_index}][{token_index}] must be a non-negative integer token ID"
                )
            })?;
            u32::try_from(token).map_err(|_| {
                format!("input[{input_index}][{token_index}] exceeds the supported token-ID range")
            })
        })
        .collect()
}
