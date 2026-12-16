//! `kapsl backend-plan` and the preliminary memory admission that runs before
//! a backend download. The serving policy itself is in
//! `runtime::model::serving_policy`.

use crate::manager::{
    BackendAccelerator, BackendManager, BackendTarget, LlamaCppBackendPackProfile,
    OnnxBackendPackProfile,
};
use crate::pack_route::{routed_pack, RoutedPack};
use flate2::read::GzDecoder;
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_core::runtime::config::check_requested_device_usable;
use kapsl_engine_core::runtime::model::{
    inspect_serving_manifest, looks_like_model_file_path, resolve_serving_backend,
    serving_policy_keeps, validate_model_contract, BackendRequest, ResolvedServingBackend,
    ServingBackendDecision, ServingBackendPolicy,
};
use kapsl_engine_core::runtime::resources::probe_devices;
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;
use kapsl_pack_manifest::ExecutionMode;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use tar::Archive;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MemoryAdmissionStatus {
    Accepted,
    Rejected,
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct PreliminaryMemoryAdmission {
    pub(crate) status: MemoryAdmissionStatus,
    pub(crate) required_bytes: Option<u64>,
    pub(crate) available_bytes: Option<u64>,
    pub(crate) reason: String,
}

/// A host-only gate used before a multi-gigabyte backend download. The normal
/// memory authority still performs the final transactional admission directly
/// before model initialization; this estimate exists only to reject obvious
/// over-capacity vLLM deployments early.
pub(crate) fn preliminary_memory_admission(
    model_path: &Path,
    manifest: &Manifest,
    decision: ServingBackendDecision,
    device_info: &DeviceInfo,
) -> Result<PreliminaryMemoryAdmission, String> {
    if !decision.selected.is_managed_server() {
        return Ok(PreliminaryMemoryAdmission {
            status: MemoryAdmissionStatus::Accepted,
            required_bytes: None,
            available_bytes: None,
            reason:
                "the selected in-process backend performs authoritative admission at model load"
                    .to_string(),
        });
    }

    let weight_bytes = inspect_model_weight_bytes(model_path, manifest)?;
    let declared_bytes = manifest
        .hardware_requirements
        .gpu_memory_reservation_mb
        .or(manifest.hardware_requirements.gpu_memory_limit_mb)
        .or(manifest.hardware_requirements.min_vram_mb)
        .map(|mib| mib.saturating_mul(1024 * 1024));
    let estimated_bytes = weight_bytes.map(|weights| {
        let workspace = (weights / 8).max(256 * 1024 * 1024);
        weights.saturating_add(workspace)
    });
    let required = match (declared_bytes, estimated_bytes) {
        (Some(declared), Some(estimated)) => Some(declared.max(estimated)),
        (Some(declared), None) => Some(declared),
        (None, estimated) => estimated,
    };
    let allowed_ids = &manifest.hardware_requirements.gpu_device_ids;
    let requested_id = manifest.hardware_requirements.device_id;
    let cuda_map = kapsl_hal::cuda_ordinal::installed();
    check_requested_device_usable(
        &manifest.hardware_requirements,
        device_info,
        cuda_map.as_deref(),
    )
    .map_err(|error| error.to_string())?;
    let available = device_info
        .devices
        .iter()
        .filter(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"))
        // Only devices this process can use count toward capacity.
        .filter(|device| {
            cuda_map
                .as_deref()
                .is_none_or(|map| map.ordinal_or_error(device.id).is_ok())
        })
        .filter(|device| {
            (allowed_ids.is_empty() || allowed_ids.contains(&(device.id as i32)))
                && requested_id.is_none_or(|id| id == device.id as i32)
        })
        // Keep a conservative ten-percent driver/runtime guard. The runtime's
        // device authority may apply a stricter configured ceiling later.
        .map(|device| {
            device
                .memory_mb
                .saturating_mul(1024 * 1024)
                .saturating_mul(9)
                / 10
        })
        .max();

    match (required, available) {
        (Some(required), Some(available)) if required > available => {
            Ok(PreliminaryMemoryAdmission {
                status: MemoryAdmissionStatus::Rejected,
                required_bytes: Some(required),
                available_bytes: Some(available),
                reason: format!(
                    "estimated model weights and workspace require {required} bytes, but the largest eligible GPU has {available} guarded bytes"
                ),
            })
        }
        (Some(required), Some(available)) => Ok(PreliminaryMemoryAdmission {
            status: MemoryAdmissionStatus::Accepted,
            required_bytes: Some(required),
            available_bytes: Some(available),
            reason: format!(
                "estimated model weights and workspace require {required} bytes within a guarded {available} byte GPU budget"
            ),
        }),
        (_, None) => Ok(PreliminaryMemoryAdmission {
            status: MemoryAdmissionStatus::Rejected,
            required_bytes: required,
            available_bytes: None,
            reason: "no eligible CUDA GPU is available".to_string(),
        }),
        (None, Some(available)) => Ok(PreliminaryMemoryAdmission {
            status: MemoryAdmissionStatus::Unknown,
            required_bytes: None,
            available_bytes: Some(available),
            reason: "the package did not expose enough size information for a host-only estimate"
                .to_string(),
        }),
    }
}

pub(crate) fn inspect_model_weight_bytes(
    path: &Path,
    manifest: &Manifest,
) -> Result<Option<u64>, String> {
    if path.is_dir() {
        return sum_safetensors_in_directory(path).map(Some);
    }
    if looks_like_model_file_path(path) {
        return fs::metadata(path)
            .map(|metadata| Some(metadata.len()))
            .map_err(|error| format!("Failed to inspect model size {}: {error}", path.display()));
    }

    let file = File::open(path)
        .map_err(|error| format!("Failed to open package {}: {error}", path.display()))?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);
    let mut bytes = 0_u64;
    let mut found = false;
    let entries = archive
        .entries()
        .map_err(|error| format!("Failed to inspect package {}: {error}", path.display()))?;
    for (index, entry) in entries.enumerate() {
        if index >= 100_000 {
            return Err("Package contains too many entries for backend planning".to_string());
        }
        let entry = entry.map_err(|error| format!("Failed to inspect package entry: {error}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let entry_path = entry
            .path()
            .map_err(|error| format!("Failed to inspect package entry path: {error}"))?;
        let is_safetensors = entry_path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|value| value.eq_ignore_ascii_case("safetensors"));
        let is_declared_model = entry_path.as_ref() == Path::new(&manifest.model_file);
        if is_safetensors || is_declared_model {
            found = true;
            bytes = bytes.saturating_add(entry.size());
        }
    }
    Ok(found.then_some(bytes))
}

fn sum_safetensors_in_directory(path: &Path) -> Result<u64, String> {
    fn visit(path: &Path, depth: usize, total: &mut u64) -> Result<(), String> {
        if depth > 8 {
            return Err("Model directory nesting exceeds the planning limit".to_string());
        }
        for entry in fs::read_dir(path)
            .map_err(|error| format!("Failed to inspect {}: {error}", path.display()))?
        {
            let entry = entry.map_err(|error| format!("Failed to inspect model entry: {error}"))?;
            let metadata = entry.metadata().map_err(|error| {
                format!("Failed to inspect {}: {error}", entry.path().display())
            })?;
            if metadata.is_dir() {
                visit(&entry.path(), depth + 1, total)?;
            } else if metadata.is_file()
                && entry
                    .path()
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|value| value.eq_ignore_ascii_case("safetensors"))
            {
                *total = total.saturating_add(metadata.len());
            }
        }
        Ok(())
    }
    let mut total = 0;
    visit(path, 0, &mut total)?;
    Ok(total)
}

/// The plan of a model on the backend pack the pack manifests chose for it,
/// with the fields of every other plan.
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
        "memory_admission": MemoryAdmissionStatus::Accepted,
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
        "onnx_route": "not_applicable",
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
    let mut planned_device_info = probe_devices();
    let (has_cuda, cuda_source) = match args.cuda {
        Some(value) => (value, "override"),
        None => (planned_device_info.has_cuda, "detected"),
    };
    let synthetic_cuda_target = args.cuda == Some(true)
        && !planned_device_info
            .devices
            .iter()
            .any(|device| device.backend.to_string().eq_ignore_ascii_case("cuda"));
    // A model that no route of the serving policy keeps is planned on the
    // backend pack the pack manifests choose for it.
    let requested = args.serving_backend.as_ref();
    if !serving_policy_keeps(&manifest, requested) {
        let mut target = BackendTarget::current(&planned_device_info);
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
        if let Some(routed) = routed_pack(&manager, &target, &manifest, requested)? {
            let plan = pack_plan(&manager, &routed, &manifest, has_cuda, cuda_source);
            println!(
                "{}",
                serde_json::to_string_pretty(&plan)
                    .map_err(|error| format!("Failed to encode backend plan: {error}"))?
            );
            return Ok(());
        }
    }
    validate_model_contract(&manifest)?;
    // What is left names `auto` or one of the serving policy's backends.
    let requested = requested.and_then(ServingBackendPolicy::of_request);
    let decision = resolve_serving_backend(&manifest, requested, has_cuda)?;
    planned_device_info.has_cuda = has_cuda;
    let mut memory =
        preliminary_memory_admission(&absolute_path, &manifest, decision, &planned_device_info)?;
    if synthetic_cuda_target && memory.status == MemoryAdmissionStatus::Rejected {
        memory.status = MemoryAdmissionStatus::Unknown;
        memory.reason = "CUDA was enabled by --cuda, but this host exposes no GPU capacity; final memory admission must run on the target host".to_string();
    }
    let kind = EngineKind::resolve(&manifest);
    let uses_onnx = kind.uses_onnx_session();
    let platform = crate::current_platform();
    if (uses_onnx || kind.is_gguf()) && !crate::packs_published_for(&platform) {
        return Err(crate::packs_unpublished(&manifest, &platform).into());
    }
    let onnx_profile = if uses_onnx {
        match args.cuda {
            Some(true) => crate::onnx_pack_profile_for_target(&manifest, BackendAccelerator::Cuda)?,
            Some(false) => crate::onnx_pack_profile_for_target(&manifest, BackendAccelerator::Cpu)?,
            None => crate::onnx_pack_profile_for_manifest(&manifest, &planned_device_info)?,
        }
    } else {
        None
    };
    let llama_profile = match args.cuda {
        Some(true) => crate::llama_cpp_pack_profile_for_target(&manifest, BackendAccelerator::Cuda),
        Some(false) => crate::llama_cpp_pack_profile_for_target(&manifest, BackendAccelerator::Cpu),
        None => crate::llama_cpp_pack_profile_for_manifest(&manifest, &planned_device_info),
    };
    let mut selection_reason = decision.reason.to_string();
    let (selected_backend, installed, download_required, download_bytes, execution_mode, profile) =
        if decision.selected.is_managed_server() && memory.status != MemoryAdmissionStatus::Rejected
        {
            let mut target = BackendTarget::current(&planned_device_info);
            if synthetic_cuda_target {
                // `--cuda true` is a contract-planning override, so allow the
                // signed CUDA profile to resolve without pretending that this
                // host measured a particular target driver/runtime version.
                target.cuda_version = Some("999.0".to_string());
                target.driver_version = Some("9999.0".to_string());
            }
            let manager = BackendManager::from_env(args.offline)?;
            let plan = if decision.selected == ResolvedServingBackend::Sglang {
                manager.plan_sglang(&target)?
            } else {
                manager.plan_vllm(&target)?
            };
            selection_reason = plan.selection_reason.clone();
            (
                decision.selected.as_str().to_string(),
                plan.installed,
                plan.download_required,
                plan.download_bytes,
                plan.execution_mode,
                Some(plan.profile),
            )
        } else if decision.selected.is_managed_server() {
            (
                decision.selected.as_str().to_string(),
                false,
                false,
                0,
                "external".to_string(),
                None,
            )
        } else if let Some(onnx_profile) = onnx_profile {
            let mut target = BackendTarget::current(&planned_device_info);
            target.accelerator = onnx_profile.accelerator();
            if onnx_profile == OnnxBackendPackProfile::Cpu {
                target.cuda_version = None;
                target.driver_version = None;
            } else if synthetic_cuda_target {
                target.cuda_version = Some("999.0".to_string());
                target.driver_version = Some("9999.0".to_string());
            }
            let manager = BackendManager::from_env(args.offline)?;
            let requirements = crate::onnx_backend_pack_requirements(&manifest, onnx_profile)?;
            let plan = manager.plan_compatible_backend(&requirements, &target)?;
            selection_reason = plan.selection_reason.clone();
            (
                plan.selected_backend.clone(),
                plan.installed,
                plan.download_required,
                plan.download_bytes,
                plan.execution_mode,
                Some(plan.profile),
            )
        } else if let Some(llama_profile) = llama_profile {
            let mut target = BackendTarget::current(&planned_device_info);
            target.accelerator = llama_profile.accelerator();
            if llama_profile == LlamaCppBackendPackProfile::Cpu {
                target.cuda_version = None;
                target.driver_version = None;
            } else if synthetic_cuda_target {
                target.cuda_version = Some("999.0".to_string());
                target.driver_version = Some("9999.0".to_string());
            }
            let manager = BackendManager::from_env(args.offline)?;
            let plan = manager.plan_llama_cpp(llama_profile, &target)?;
            if EngineKind::resolve(&manifest).is_gguf_pooled() {
                crate::validate_llama_cpp_pooled_contract(&plan.manifest, &manifest)?;
            }
            selection_reason = plan.selection_reason.clone();
            memory = crate::preliminary_llama_cpp_memory_admission(
                llama_profile,
                &absolute_path,
                &manifest,
                &planned_device_info,
                &plan.manifest,
                None,
            )?;
            if synthetic_cuda_target && memory.status == MemoryAdmissionStatus::Rejected {
                memory.status = MemoryAdmissionStatus::Unknown;
                memory.reason = "CUDA was enabled by --cuda, but this host exposes no GPU capacity; final memory admission must run on the target host".to_string();
            }
            let admitted = memory.status != MemoryAdmissionStatus::Rejected;
            (
                "llama_cpp".to_string(),
                plan.installed,
                admitted && plan.download_required,
                if admitted { plan.download_bytes } else { 0 },
                plan.execution_mode,
                Some(plan.profile),
            )
        } else {
            (
                decision.selected.as_str().to_string(),
                true,
                false,
                0,
                "native".to_string(),
                None,
            )
        };
    let policy = decision
        .requested
        .map(ServingBackendPolicy::as_str)
        .unwrap_or("legacy");
    let output = serde_json::json!({
        "model": manifest.project_name,
        "policy": policy,
        "policy_source": decision.source.as_str(),
        "selected_backend": selected_backend,
        "profile": profile,
        "installed": installed,
        "download_required": download_required,
        "download_bytes": download_bytes,
        "memory_admission": memory.status,
        "memory_required_bytes": memory.required_bytes,
        "memory_available_bytes": memory.available_bytes,
        "memory_reason": memory.reason,
        "execution_mode": execution_mode,
        "external_process": decision.selected.is_managed_server(),
        "cuda": has_cuda,
        "cuda_source": cuda_source,
        "reason": selection_reason,
        "serving_reason": decision.reason,
        "onnx_route": if uses_onnx { "signed_pack" } else { "not_applicable" },
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&output)
            .map_err(|error| format!("Failed to encode backend plan: {error}"))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_hal::device::{Device, DeviceBackend};

    fn manifest(format: &str, model_type: &str, task: &str) -> Manifest {
        Manifest {
            project_name: "test-model".to_string(),
            framework: if format == "gguf" {
                "gguf".to_string()
            } else {
                "safetensors".to_string()
            },
            version: "1.0.0".to_string(),
            created_at: String::new(),
            model_file: format!("model.{format}"),
            format: Some(format.to_string()),
            model_type: Some(model_type.to_string()),
            task: Some(task.to_string()),
            metadata: None,
            hardware_requirements: kapsl_core::HardwareRequirements::default(),
            cron_jobs: Vec::new(),
        }
    }

    fn set_policy(manifest: &mut Manifest, backend: &str) {
        manifest.metadata = Some(
            serde_yaml::from_str(&format!("serving:\n  backend: {backend}\n"))
                .expect("policy metadata"),
        );
    }

    #[test]
    fn preliminary_vllm_admission_rejects_an_undersized_gpu() {
        let root = tempfile::tempdir().unwrap();
        let model_path = root.path().join("model.safetensors");
        fs::write(&model_path, b"small fixture").unwrap();
        let mut manifest = manifest("safetensors", "causal-lm", "generate");
        set_policy(&mut manifest, "vllm");
        let decision = resolve_serving_backend(&manifest, None, true).unwrap();
        let device_info = DeviceInfo {
            cpu_cores: 1,
            total_memory: 1024 * 1024 * 1024,
            os_type: "linux".to_string(),
            os_release: "test".to_string(),
            has_cuda: true,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: vec![Device {
                id: 0,
                name: "fixture GPU".to_string(),
                backend: DeviceBackend::Cuda,
                memory_mb: 128,
                compute_units: 1,
                pci_bus_id: None,
                partition_id: None,
                driver_version: Some("999.0".to_string()),
                cuda_version: Some("999.0".to_string()),
                compute_capability: Some("9.0".to_string()),
                utilization_gpu_pct: None,
                temperature_c: None,
                supports_fp16: true,
                supports_int8: true,
            }],
        };

        let admission =
            preliminary_memory_admission(&model_path, &manifest, decision, &device_info).unwrap();
        assert_eq!(admission.status, MemoryAdmissionStatus::Rejected);
        assert!(admission.required_bytes.unwrap() > admission.available_bytes.unwrap());
    }
}
