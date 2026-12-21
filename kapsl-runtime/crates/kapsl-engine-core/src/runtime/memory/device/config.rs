//! Device memory configuration from the environment: byte values, the
//! pool mode and the safe budget.

use crate::runtime::config::optional_env_var;
use crate::runtime::env::{
    CUDA_DEVICE_MEMORY_LIMIT_ENV, GPU_DEVICE_POOL_BYTES_ENV, GPU_DEVICE_POOL_MODE_ENV,
    KAPSL_GPU_MEMORY_LIMIT_MB_ENV,
};
use crate::runtime::memory::device::DevicePoolMode;
use crate::runtime::memory::device_limits::parse_cuda_memory_limit;
use cudarc::driver::{result as cuda_result, CudaStream};
use std::sync::Arc;

pub(super) fn configured_bytes(name: &str, device_id: usize) -> Result<Option<usize>, String> {
    let per_device_name = format!("{name}_{device_id}");
    let Some(raw) = optional_env_var(&per_device_name).or_else(|| optional_env_var(name)) else {
        return Ok(None);
    };
    parse_cuda_memory_limit(&raw).map(Some).ok_or_else(|| {
        format!("invalid byte size `{raw}` for {name}; use a positive byte count or a k/m/g suffix")
    })
}

/// What the list setting `name` gives the backend pack called one of
/// `packs` on `device_id`: its `_<device>` form first, then the setting for
/// every device. `None` when neither names the pack. `zero_allowed`: whether
/// a pack may be given 0 bytes.
pub(super) fn configured_pack_bytes(
    name: &str,
    packs: &[&str],
    device_id: usize,
    zero_allowed: bool,
) -> Result<Option<usize>, String> {
    for name in [format!("{name}_{device_id}"), name.to_string()] {
        let Some(raw) = optional_env_var(&name) else {
            continue;
        };
        if let Some(bytes) = pack_bytes_in(&raw, &name, packs, zero_allowed)? {
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

/// The bytes `raw`, the value of the list setting `name`, gives the first
/// of `packs` it names. Every entry is checked, so a mistake in the list is
/// found whichever pack is asked for. An entry of 0 bytes is a mistake
/// unless `zero_allowed`.
pub(super) fn pack_bytes_in(
    raw: &str,
    name: &str,
    packs: &[&str],
    zero_allowed: bool,
) -> Result<Option<usize>, String> {
    let count = if zero_allowed {
        "byte count"
    } else {
        "positive byte count"
    };
    let mut found: Option<(usize, usize)> = None;
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let invalid = || {
            format!(
                "invalid entry `{entry}` in {name}; write <pack id>=<bytes>, comma separated, \
                 with a {count} or a k/m/g suffix"
            )
        };
        let (pack, bytes) = entry.split_once('=').ok_or_else(invalid)?;
        let (pack, bytes) = (pack.trim(), bytes.trim());
        if pack.is_empty() {
            return Err(invalid());
        }
        let bytes = if zero_allowed {
            parse_nonnegative_cuda_bytes(bytes)
        } else {
            parse_cuda_memory_limit(bytes)
        }
        .ok_or_else(invalid)?;
        if let Some(rank) = packs.iter().position(|candidate| *candidate == pack) {
            if found.is_none_or(|(best, _)| rank < best) {
                found = Some((rank, bytes));
            }
        }
    }
    Ok(found.map(|(_, bytes)| bytes))
}

fn configured_value(name: &str, device_id: usize) -> Option<(String, String)> {
    let per_device_name = format!("{name}_{device_id}");
    if let Some(value) = optional_env_var(&per_device_name) {
        return Some((per_device_name, value));
    }
    optional_env_var(name).map(|value| (name.to_string(), value))
}

pub(super) fn parse_nonnegative_cuda_bytes(raw: &str) -> Option<usize> {
    let lowered = raw.trim().to_ascii_lowercase();
    if lowered.is_empty() {
        return None;
    }
    let digits = lowered.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let multiplier = match &lowered[digits.len()..] {
        "" | "b" => 1usize,
        "k" | "kb" => 1024,
        "m" | "mb" => 1024 * 1024,
        "g" | "gb" => 1024 * 1024 * 1024,
        _ => return None,
    };
    digits
        .parse::<usize>()
        .ok()
        .and_then(|amount| amount.checked_mul(multiplier))
}

pub(super) fn configured_nonnegative_bytes(
    name: &str,
    device_id: usize,
) -> Result<Option<usize>, String> {
    let Some((resolved_name, raw)) = configured_value(name, device_id) else {
        return Ok(None);
    };
    parse_nonnegative_cuda_bytes(&raw).map(Some).ok_or_else(|| {
        format!(
            "invalid byte size `{raw}` for {resolved_name}; use a non-negative byte count or a k/m/g suffix"
        )
    })
}

pub(super) fn resolve_device_pool_mode(
    device_id: usize,
    pooling_disabled: bool,
) -> Result<DevicePoolMode, String> {
    if pooling_disabled {
        return Ok(DevicePoolMode::Off);
    }
    let bytes = configured_bytes(GPU_DEVICE_POOL_BYTES_ENV, device_id)?;
    let configured_mode = configured_value(GPU_DEVICE_POOL_MODE_ENV, device_id);
    resolve_device_pool_mode_values(
        pooling_disabled,
        bytes,
        configured_mode
            .as_ref()
            .map(|(name, value)| (name.as_str(), value.as_str())),
    )
}

/// The configured pool mode. Without a mode or a byte count it is implicit
/// automatic sizing, which creates a pool only on a device whose startup
/// models need one.
pub(super) fn resolve_device_pool_mode_values(
    pooling_disabled: bool,
    bytes: Option<usize>,
    configured_mode: Option<(&str, &str)>,
) -> Result<DevicePoolMode, String> {
    if pooling_disabled {
        return Ok(DevicePoolMode::Off);
    }
    let Some((resolved_name, raw_mode)) = configured_mode else {
        return Ok(bytes.map_or(
            DevicePoolMode::Auto { explicit: false },
            DevicePoolMode::Fixed,
        ));
    };

    match raw_mode.trim().to_ascii_lowercase().as_str() {
        "off" | "disabled" => {
            if bytes.is_some() {
                return Err(format!(
                    "{resolved_name}=off conflicts with {GPU_DEVICE_POOL_BYTES_ENV}; remove the byte override or select fixed mode"
                ));
            }
            Ok(DevicePoolMode::Off)
        }
        "fixed" => bytes.map(DevicePoolMode::Fixed).ok_or_else(|| {
            format!("{resolved_name}=fixed requires {GPU_DEVICE_POOL_BYTES_ENV}[_<device>]")
        }),
        "auto" => {
            if bytes.is_some() {
                return Err(format!(
                    "{resolved_name}=auto conflicts with {GPU_DEVICE_POOL_BYTES_ENV}; automatic sizing does not silently resize an explicit override"
                ));
            }
            Ok(DevicePoolMode::Auto { explicit: true })
        }
        _ => Err(format!(
            "invalid `{raw_mode}` for {resolved_name}; expected auto, fixed, or off"
        )),
    }
}

fn strict_device_vram_cap_bytes(device_id: usize) -> Result<Option<usize>, String> {
    if let Some((name, raw)) = configured_value(CUDA_DEVICE_MEMORY_LIMIT_ENV, device_id) {
        return parse_cuda_memory_limit(&raw).map(Some).ok_or_else(|| {
            format!(
                "invalid CUDA memory cap `{raw}` in {name}; automatic pool sizing requires a positive byte count or k/m/g suffix"
            )
        });
    }
    let Some(raw_mb) = optional_env_var(KAPSL_GPU_MEMORY_LIMIT_MB_ENV) else {
        return Ok(None);
    };
    raw_mb
        .parse::<usize>()
        .ok()
        .filter(|value| *value > 0)
        .and_then(|value| value.checked_mul(1024 * 1024))
        .map(Some)
        .ok_or_else(|| {
            format!(
                "invalid CUDA memory cap `{raw_mb}` in {KAPSL_GPU_MEMORY_LIMIT_MB_ENV}; expected a positive MiB count"
            )
        })
}

pub(super) fn auto_safe_budget(
    device_id: usize,
    physical_bytes: usize,
    cuda: &Arc<CudaStream>,
) -> Result<(usize, usize), String> {
    let declared_bytes = strict_device_vram_cap_bytes(device_id)?
        .map_or(physical_bytes, |cap| physical_bytes.min(cap));
    cuda.context()
        .bind_to_thread()
        .map_err(|error| format!("failed to bind CUDA device {device_id}: {error}"))?;
    let (free_bytes, _total_bytes) = cuda_result::mem_get_info()
        .map_err(|error| format!("failed to query CUDA device {device_id} memory: {error}"))?;
    let (safe_budget, driver_reserve) =
        auto_safe_budget_from_inputs(physical_bytes, Some(declared_bytes), free_bytes);
    log::info!(
        "[device-memory] CUDA device {} automatic sizing inputs: physical={} declared={} free={} driver_reserve={} safe_budget={} bytes",
        device_id,
        physical_bytes,
        declared_bytes,
        free_bytes,
        driver_reserve,
        safe_budget,
    );
    Ok((safe_budget, driver_reserve))
}

pub(super) fn auto_safe_budget_from_inputs(
    physical_bytes: usize,
    configured_cap_bytes: Option<usize>,
    free_bytes: usize,
) -> (usize, usize) {
    const DRIVER_RESERVE_FLOOR_BYTES: usize = 512 * 1024 * 1024;
    let declared_bytes = configured_cap_bytes.map_or(physical_bytes, |cap| physical_bytes.min(cap));
    let live_ceiling = declared_bytes.min(free_bytes);
    let driver_reserve = (declared_bytes / 10).max(DRIVER_RESERVE_FLOOR_BYTES);
    (live_ceiling.saturating_sub(driver_reserve), driver_reserve)
}
