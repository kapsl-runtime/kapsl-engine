//! `kapsl backend-plan`: the backend pack a model would be served by on
//! this host, or on the host `--cuda` describes, and whether it has to be
//! downloaded first.

use crate::manager::{BackendAccelerator, BackendManager};
use crate::pack_route::{routed_pack, RoutedPack};
use kapsl_core::loader::Manifest;
use kapsl_engine_core::runtime::model::{inspect_serving_manifest, BackendRequest};
use kapsl_engine_core::runtime::resources::{probe_devices, probe_usable_devices};
use kapsl_engine_core::DynError;
use kapsl_pack_manifest::ExecutionMode;
use std::path::PathBuf;

/// What `kapsl backend-plan` asks for. The command line's own argument type
/// is in `app/cli`, which converts it into this.
#[derive(Debug)]
pub struct BackendPlanRequest {
    /// Model package or raw model path to inspect.
    pub model: PathBuf,
    /// Override detected CUDA availability when planning for another host.
    pub cuda: Option<bool>,
    /// Do not fetch a backend index; use only a previously verified cached copy.
    pub offline: bool,
    /// Backend the load would ask for, in place of the package's
    /// `metadata.serving.backend`: `auto`, or a backend by pack id or alias.
    pub serving_backend: Option<BackendRequest>,
}

/// The plan of a model on the backend pack the signed index chose for it.
pub(crate) fn pack_plan(
    manager: &BackendManager,
    routed: &RoutedPack,
    manifest: &Manifest,
    has_cuda: bool,
    cuda_source: &str,
) -> serde_json::Value {
    let installed = manager
        .installed_pack_is_valid(&routed.entry)
        .unwrap_or(false);
    let decision = &routed.route.decision;
    serde_json::json!({
        "model": manifest.project_name,
        "policy": decision.requested.as_str(),
        "policy_source": decision.source.as_str(),
        "selected_backend": routed.entry.backend,
        "profile": routed.entry.profile,
        "installed": installed,
        "download_required": !installed,
        "download_bytes": if installed { 0 } else { routed.entry.download_bytes },
        "memory_admission": "accepted",
        "memory_required_bytes": None::<u64>,
        "memory_available_bytes": None::<u64>,
        "memory_reason":
            "the backend pack reports its memory plan at model load, where it is admitted",
        "execution_mode": routed.entry.execution_mode.as_str(),
        "external_process": routed.route.pack().execution_mode == ExecutionMode::Managed,
        "cuda": has_cuda,
        "cuda_source": cuda_source,
        "reason": decision.reason,
        "serving_reason": decision.reason,
    })
}

pub fn execute_backend_plan_command(args: BackendPlanRequest) -> Result<(), DynError> {
    let absolute_path = args.model.canonicalize().map_err(|error| {
        format!(
            "Invalid model path {}: {error}",
            args.model.to_string_lossy()
        )
    })?;
    let manifest = inspect_serving_manifest(&absolute_path)?;
    // With `--cuda` the plan is for the host the flag describes. Without it
    // the plan is for this process, which may see none of the host's GPUs.
    let planned_device_info = match args.cuda {
        Some(_) => probe_devices(),
        None => probe_usable_devices(),
    };
    let (has_cuda, cuda_source) = match args.cuda {
        Some(value) => (value, "override"),
        None => (planned_device_info.has_cuda, "detected"),
    };
    let synthetic_cuda_target = args.cuda == Some(true)
        && !planned_device_info
            .devices
            .iter()
            .any(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"));
    let (mut target, _) = crate::manager::host_install_target(&planned_device_info);
    match args.cuda {
        Some(true) => {
            target.accelerator = BackendAccelerator::Cuda;
            if synthetic_cuda_target {
                target.cuda_version = Some("999.0".to_string());
                target.driver_version = Some("9999.0".to_string());
            }
        }
        Some(false) => {
            target.accelerator = BackendAccelerator::Cpu;
            target.cuda_version = None;
            target.driver_version = None;
        }
        None => {}
    }
    let manager = BackendManager::from_env(args.offline)?;
    let routed = routed_pack(&manager, &target, &manifest, args.serving_backend.as_ref())?;
    let plan = pack_plan(&manager, &routed, &manifest, has_cuda, cuda_source);
    println!(
        "{}",
        serde_json::to_string_pretty(&plan)
            .map_err(|error| format!("Failed to encode backend plan: {error}"))?
    );
    Ok(())
}
