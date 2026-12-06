//! The authentication store file: its format, and reading and writing it.

use crate::features::auth::model::{ApiAuthKey, ApiAuthUser};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct ApiAuthStoreFile {
    #[serde(default)]
    pub(crate) users: Vec<ApiAuthUser>,
    #[serde(default)]
    pub(crate) api_keys: Vec<ApiAuthKey>,
}

impl ApiAuthStoreFile {
    pub(crate) fn load(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(parsed) => parsed,
            Err(error) => {
                log::warn!(
                    "Failed to parse auth store file {}: {}. Starting with empty store.",
                    path.display(),
                    error
                );
                Self::default()
            }
        }
    }

    /// Writes the store to `path` through a temporary file beside it.
    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "failed to create auth store directory {}: {}",
                    parent.display(),
                    error
                )
            })?;
        }
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|error| format!("failed to serialize auth store: {}", error))?;
        let tmp_path = path.with_extension("tmp");
        fs::write(&tmp_path, serialized).map_err(|error| {
            format!(
                "failed to write auth store temp file {}: {}",
                tmp_path.display(),
                error
            )
        })?;
        if path.exists() {
            fs::remove_file(path).map_err(|error| {
                format!(
                    "failed to replace existing auth store file {}: {}",
                    path.display(),
                    error
                )
            })?;
        }
        fs::rename(&tmp_path, path).map_err(|error| {
            format!(
                "failed to replace auth store file {}: {}",
                path.display(),
                error
            )
        })?;
        Ok(())
    }
}
