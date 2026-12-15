//! The tokenizer a model package ships: where it is found, the limits
//! its configuration sets, and a cache keyed by the files' fingerprints.

use kapsl_llm::model_paths::find_model_asset;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileFingerprint {
    len: u64,
    modified: Option<SystemTime>,
}

impl FileFingerprint {
    fn read(path: &Path) -> Result<Self, String> {
        let metadata = std::fs::metadata(path)
            .map_err(|error| format!("Failed to inspect {}: {error}", path.display()))?;
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TokenizerFingerprint {
    tokenizer: FileFingerprint,
    config: Option<FileFingerprint>,
}

pub(super) struct EmbeddingTokenizer {
    pub(super) tokenizer: Tokenizer,
    pub(super) pad_token_id: Option<u32>,
    pub(super) max_length: Option<usize>,
}

struct CachedTokenizer {
    fingerprint: TokenizerFingerprint,
    tokenizer: Arc<EmbeddingTokenizer>,
}

#[derive(Default)]
pub(super) struct TokenizerCache {
    entries: RwLock<HashMap<PathBuf, CachedTokenizer>>,
}

impl TokenizerCache {
    pub(super) fn load(&self, model_path: &Path) -> Result<Arc<EmbeddingTokenizer>, String> {
        let tokenizer_path = find_model_asset(model_path, "tokenizer.json").ok_or_else(|| {
            format!(
                "Embedding model '{}' does not include tokenizer.json; provide token IDs or rebuild the package with tokenizer assets",
                model_path.display()
            )
        })?;
        let config_path = find_model_asset(model_path, "tokenizer_config.json");
        let fingerprint = TokenizerFingerprint {
            tokenizer: FileFingerprint::read(&tokenizer_path)?,
            config: config_path
                .as_deref()
                .map(FileFingerprint::read)
                .transpose()?,
        };

        if let Some(cached) = self.entries.read().get(&tokenizer_path) {
            if cached.fingerprint == fingerprint {
                return Ok(cached.tokenizer.clone());
            }
        }

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            format!(
                "Failed to load embedding tokenizer {}: {error}",
                tokenizer_path.display()
            )
        })?;
        let tokenizer_padding_id = tokenizer.get_padding().map(|padding| padding.pad_id);
        let tokenizer_max_length = tokenizer
            .get_truncation()
            .map(|truncation| truncation.max_length);
        let config = config_path
            .as_deref()
            .map(read_tokenizer_config)
            .transpose()?
            .flatten();

        let config_pad_id = config
            .as_ref()
            .and_then(|config| config.pad_token.as_deref())
            .and_then(|token| tokenizer.token_to_id(token));
        let fallback_pad_id = ["[PAD]", "<pad>"]
            .iter()
            .find_map(|token| tokenizer.token_to_id(token));
        let pad_token_id = tokenizer_padding_id.or(config_pad_id).or(fallback_pad_id);
        let config_max_length = config.and_then(|config| config.max_length);
        let max_length = min_option(tokenizer_max_length, config_max_length);

        // The endpoint validates limits explicitly. Built-in tokenizer
        // truncation would silently change the caller's input, and built-in
        // padding would make exact token accounting impossible.
        tokenizer
            .with_truncation(None)
            .map_err(|error| format!("Failed to disable tokenizer truncation: {error}"))?;
        tokenizer.with_padding(None);

        let loaded = Arc::new(EmbeddingTokenizer {
            tokenizer,
            pad_token_id,
            max_length,
        });
        self.entries.write().insert(
            tokenizer_path,
            CachedTokenizer {
                fingerprint,
                tokenizer: loaded.clone(),
            },
        );
        Ok(loaded)
    }
}

struct TokenizerConfig {
    pad_token: Option<String>,
    max_length: Option<usize>,
}

fn read_tokenizer_config(path: &Path) -> Result<Option<TokenizerConfig>, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Failed to read {}: {error}", path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Invalid tokenizer config {}: {error}", path.display()))?;
    let pad_token = value.get("pad_token").and_then(|value| {
        value.as_str().map(str::to_string).or_else(|| {
            value
                .get("content")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
    });
    // Hugging Face uses enormous sentinel values for "unbounded". Ignore
    // those and retain the endpoint's explicit 8192-token ceiling.
    let max_length = value
        .get("model_max_length")
        .and_then(serde_json::Value::as_u64)
        .and_then(|length| usize::try_from(length).ok())
        .filter(|length| *length > 0 && *length <= 1_000_000);
    Ok(Some(TokenizerConfig {
        pad_token,
        max_length,
    }))
}

fn min_option(left: Option<usize>, right: Option<usize>) -> Option<usize> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}
