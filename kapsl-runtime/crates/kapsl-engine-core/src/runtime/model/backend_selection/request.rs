//! The backend a load asks for, and who asked for it.

use crate::runtime::resources::Placement;
use kapsl_core::loader::Manifest;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::str::FromStr;

pub(in crate::runtime::model) const SERVING_METADATA_KEY: &str = "serving";
pub(in crate::runtime::model) const BACKEND_METADATA_KEY: &str = "backend";
pub(in crate::runtime::model) const BACKEND_PACK_METADATA_KEY: &str = "backend_pack";
pub(in crate::runtime::model) const PLACEMENT_METADATA_KEY: &str = "placement";

const AUTO: &str = "auto";

/// A backend id as pack manifests spell ids: trimmed and in lower case, 1 to
/// 128 characters, a letter or digit first, then letters, digits, `.`, `_`
/// or `-`. `None` when `value` is not one.
pub(in crate::runtime::model) fn normalize_backend_id(value: &str) -> Option<String> {
    let normalized = value.trim().to_ascii_lowercase();
    let valid = !normalized.is_empty()
        && normalized.len() <= 128
        && normalized
            .bytes()
            .enumerate()
            .all(|(index, byte)| match byte {
                b'a'..=b'z' | b'0'..=b'9' => true,
                b'-' | b'_' | b'.' => index > 0,
                _ => false,
            });
    valid.then_some(normalized)
}

/// `metadata.serving` of a package, when it has one.
pub(super) fn serving_metadata(
    manifest: &Manifest,
) -> Result<Option<&serde_yaml::Mapping>, String> {
    let Some(serving) = manifest
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(SERVING_METADATA_KEY))
    else {
        return Ok(None);
    };
    serving
        .as_mapping()
        .map(Some)
        .ok_or_else(|| "metadata.serving must be an object".to_string())
}

/// The backend one load asks for.
///
/// A backend id is opaque: the engine only compares it with the ids and
/// aliases that pack manifests declare.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum BackendRequest {
    /// The engine chooses: the compatible pack with the highest priority.
    Auto,
    /// The backend that has this id or alias.
    Pack(String),
}

impl BackendRequest {
    /// Read `auto` or a backend id, as a user or a package writes it.
    pub fn parse(value: &str) -> Result<Self, String> {
        match normalize_backend_id(value) {
            Some(id) if id == AUTO => Ok(Self::Auto),
            Some(id) => Ok(Self::Pack(id)),
            None => Err(format!(
                "`{value}` is not a backend: expected `auto` or a backend id (1 to 128 letters, \
                 digits, '.', '_' or '-', starting with a letter or digit)"
            )),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Auto => AUTO,
            Self::Pack(id) => id,
        }
    }

    /// The id this request names. `None` for `auto`.
    pub fn pack_id(&self) -> Option<&str> {
        match self {
            Self::Auto => None,
            Self::Pack(id) => Some(id),
        }
    }
}

impl fmt::Display for BackendRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for BackendRequest {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl Serialize for BackendRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for BackendRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// Who named the backend of one load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackendSource {
    /// The load request. It replaces what the package says.
    LoadRequest,
    /// The package: `metadata.serving.backend` or
    /// `metadata.serving.backend_pack`.
    Package,
    /// Nobody: neither the load request nor the package names a backend, so
    /// the engine chooses.
    Auto,
}

impl BackendSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoadRequest => "load_request",
            Self::Package => "package",
            Self::Auto => "auto",
        }
    }
}

/// The backend a package asks for, when it asks for one.
///
/// `metadata.serving.backend` and `metadata.serving.backend_pack` are the
/// same request under two names. A named backend in one of them stands over
/// `auto` in the other; two different names are refused.
pub fn package_backend_request(manifest: &Manifest) -> Result<Option<BackendRequest>, String> {
    let Some(serving) = serving_metadata(manifest)? else {
        return Ok(None);
    };
    let read = |key: &str| -> Result<Option<BackendRequest>, String> {
        let Some(value) = serving.get(key) else {
            return Ok(None);
        };
        let value = value.as_str().ok_or_else(|| {
            format!("metadata.serving.{key} must be a string: `auto` or a backend id")
        })?;
        BackendRequest::parse(value)
            .map(Some)
            .map_err(|error| format!("metadata.serving.{key}: {error}"))
    };
    let backend = read(BACKEND_METADATA_KEY)?;
    let pack = read(BACKEND_PACK_METADATA_KEY)?;
    match (backend, pack) {
        (Some(BackendRequest::Pack(backend)), Some(BackendRequest::Pack(pack)))
            if backend != pack =>
        {
            Err(format!(
                "metadata.serving.backend `{backend}` and metadata.serving.backend_pack `{pack}` \
                 name different backends; keep one of them"
            ))
        }
        (Some(named @ BackendRequest::Pack(_)), _) | (_, Some(named @ BackendRequest::Pack(_))) => {
            Ok(Some(named))
        }
        (Some(auto), _) | (None, Some(auto)) => Ok(Some(auto)),
        (None, None) => Ok(None),
    }
}

/// Where a package asks for its replicas to run, when it asks:
/// `metadata.serving.placement`.
pub fn package_placement(manifest: &Manifest) -> Result<Option<Placement>, String> {
    let Some(value) =
        serving_metadata(manifest)?.and_then(|serving| serving.get(PLACEMENT_METADATA_KEY))
    else {
        return Ok(None);
    };
    let value = value.as_str().ok_or_else(|| {
        format!(
            "metadata.serving.{PLACEMENT_METADATA_KEY} must be a string: `native`, `process` or \
             `container`"
        )
    })?;
    Placement::parse(value)
        .map(Some)
        .map_err(|error| format!("metadata.serving.{PLACEMENT_METADATA_KEY}: {error}"))
}

/// The backend request of one load and who made it: the load request, else
/// the package, else `auto`.
///
/// A load request replaces the package's request whole, so a requested
/// `auto` undoes a backend the package names.
pub fn backend_request_for(
    manifest: &Manifest,
    load_request: Option<&BackendRequest>,
) -> Result<(BackendRequest, BackendSource), String> {
    if let Some(request) = load_request {
        return Ok((request.clone(), BackendSource::LoadRequest));
    }
    Ok(match package_backend_request(manifest)? {
        Some(request) => (request, BackendSource::Package),
        None => (BackendRequest::Auto, BackendSource::Auto),
    })
}
