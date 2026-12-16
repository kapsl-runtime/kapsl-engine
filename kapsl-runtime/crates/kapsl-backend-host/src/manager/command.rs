//! The operations behind `kapsl backend`. Each returns what it did; the
//! command line words and prints it.

use crate::manager::{
    ensure_has_cuda, ensure_llama_profile, ensure_onnx_profile, BackendAccelerator,
    BackendCacheEntry, BackendManager, BackendManagerError, BackendTarget,
    LlamaCppBackendPackProfile, OnnxBackendPackProfile, PackConstraints,
    STANDARD_NATIVE_ADAPTER_ABI,
};
use kapsl_engine_core::runtime::release::{MANAGED_SGLANG_PACK_PROFILE, MANAGED_VLLM_PACK_PROFILE};
use kapsl_hal::device::DeviceInfo;
use std::collections::HashSet;
use std::path::PathBuf;

/// What `kapsl backend ensure` asks for: resolve, verify, and cache every
/// backend the models need.
#[derive(Debug)]
pub struct BackendEnsureRequest {
    /// Model packages or offline bundles whose backends should be prepared.
    pub model: Vec<PathBuf>,
    /// Refuse network access and report any missing pack.
    pub offline: bool,
    /// Install the pack for this target without probing hardware.
    pub target: Option<String>,
    /// Backend the models will be loaded with, in place of each package's
    /// `metadata.serving.backend`: `auto`, or a backend by pack id or alias.
    pub serving_backend: Option<kapsl_engine_core::runtime::model::BackendRequest>,
}

/// A backend whose pack `kapsl backend install` fetches without a model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InstallableBackend {
    LlamaCpp,
    Onnx,
    Vllm,
    Sglang,
}

impl InstallableBackend {
    fn name(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Onnx => "ONNX",
            Self::Vllm => "vLLM",
            Self::Sglang => "SGLang",
        }
    }

    /// A server Kapsl runs as a child process; it needs a CUDA build.
    fn is_managed_server(self) -> bool {
        matches!(self, Self::Vllm | Self::Sglang)
    }
}

/// What `kapsl backend install` asks for: one backend's pack for the target,
/// resolved, verified and cached before any model needs it.
#[derive(Debug)]
pub struct BackendInstallRequest {
    pub backend: InstallableBackend,
    /// Refuse network access and report a missing pack.
    pub offline: bool,
    /// Install the pack for this target without probing hardware.
    pub target: Option<String>,
}

/// What `kapsl backend prune` asks for: remove interrupted staging data
/// and, optionally, old runtime caches.
#[derive(Debug)]
pub struct BackendPruneRequest {
    /// Also remove caches that belong to other Kapsl runtime versions.
    pub old_versions: bool,
}

/// A backend pack a model needs, installed and verified at `path`; reported
/// as soon as it is known, in model order. A pack shared by several models is
/// reported once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsuredBackend {
    pub backend: String,
    pub profile: String,
    pub path: PathBuf,
    /// Why this pack was chosen, when a choice was made.
    pub selection_reason: Option<String>,
    /// The pack's host constraints, reported for an explicit `--target`.
    pub constraints: Option<PackConstraints>,
}

/// What `prune_backends` removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PruneSummary {
    pub entries: usize,
    pub bytes: u64,
}

/// Resolves, verifies and caches every backend the models need.
///
/// `report` is called synchronously, in model order, once each pack is
/// installed and verified (a pack an earlier model already reported is not
/// reported again). A failure, a model no pack serves included, comes
/// back as the error; the models reported before it keep their packs.
pub fn ensure_backends(
    args: BackendEnsureRequest,
    mut report: impl FnMut(EnsuredBackend),
) -> Result<(), kapsl_engine_core::DynError> {
    let device_info = kapsl_engine_core::runtime::resources::probe_devices();
    let requested = args
        .target
        .as_deref()
        .map(BackendTarget::from_triple)
        .transpose()?;
    let target = requested
        .clone()
        .unwrap_or_else(|| BackendTarget::current(&device_info));
    let has_cuda = ensure_has_cuda(&device_info, requested.as_ref());
    let model_paths = crate::expand_run_bundles(&args.model, &device_info)?;
    let manager = BackendManager::from_env(args.offline)?;
    let named_backend = args.serving_backend.as_ref();
    let mut ensured = HashSet::<(String, String)>::new();
    for model in model_paths {
        let absolute = model.canonicalize().map_err(|error| {
            BackendManagerError::new(format!("invalid model path {}: {error}", model.display()))
        })?;
        let manifest = kapsl_engine_core::runtime::model::inspect_serving_manifest(&absolute)?;
        // A model that no route of the serving policy keeps needs the
        // backend pack the pack manifests choose for it.
        if let Some(routed) =
            crate::pack_route::routed_pack(&manager, &target, &manifest, named_backend)?
        {
            if ensured.insert(routed.identity()) {
                report(EnsuredBackend {
                    path: manager.ensure_pack(&routed.entry)?,
                    constraints: requested
                        .as_ref()
                        .map(|_| PackConstraints::of(&routed.entry)),
                    backend: routed.entry.backend,
                    profile: routed.entry.profile,
                    selection_reason: Some(routed.route.decision.reason),
                });
            }
            continue;
        }
        kapsl_engine_core::runtime::model::validate_model_contract(&manifest)?;
        let decision = kapsl_engine_core::runtime::model::resolve_serving_backend(
            &manifest,
            // What is left names `auto` or one of the serving policy's backends.
            named_backend
                .and_then(kapsl_engine_core::runtime::model::ServingBackendPolicy::of_request),
            has_cuda,
        )?;
        kapsl_engine_core::runtime::model::validate_runtime_serving_backend(&manifest, decision)?;
        let memory =
            crate::preliminary_memory_admission(&absolute, &manifest, decision, &device_info)?;
        // An explicit target is prepared on a host that need not own the
        // accelerator, so admission is deferred to the serving host.
        if requested.is_none() && memory.status == crate::MemoryAdmissionStatus::Rejected {
            return Err(format!(
                "preliminary memory admission rejected `{}` before backend download: {}",
                manifest.project_name, memory.reason
            )
            .into());
        }
        let kind = kapsl_core::EngineKind::resolve(&manifest);
        if !decision.selected.is_managed_server()
            && (kind.uses_onnx_session() || kind.is_gguf())
            && !crate::packs_published_for(&target.platform)
        {
            return Err(crate::packs_unpublished(&manifest, &target.platform).into());
        }
        let onnx_profile = if kind.uses_onnx_session() {
            ensure_onnx_profile(&manifest, &device_info, requested.as_ref())?
        } else {
            None
        };
        let llama_profile = ensure_llama_profile(&manifest, &device_info, requested.as_ref());
        if decision.selected == kapsl_engine_core::runtime::model::ResolvedServingBackend::Vllm
            && ensured.insert(("vllm".to_string(), MANAGED_VLLM_PACK_PROFILE.to_string()))
        {
            report(EnsuredBackend {
                backend: "vllm".to_string(),
                profile: MANAGED_VLLM_PACK_PROFILE.to_string(),
                path: manager.ensure_vllm(&target)?,
                selection_reason: None,
                constraints: None,
            });
        } else if decision.selected
            == kapsl_engine_core::runtime::model::ResolvedServingBackend::Sglang
            && ensured.insert((
                "sglang".to_string(),
                MANAGED_SGLANG_PACK_PROFILE.to_string(),
            ))
        {
            report(EnsuredBackend {
                backend: "sglang".to_string(),
                profile: MANAGED_SGLANG_PACK_PROFILE.to_string(),
                path: manager.ensure_sglang(&target)?,
                selection_reason: None,
                constraints: None,
            });
        } else if let Some(profile) = onnx_profile {
            let mut onnx_target = target.clone();
            onnx_target.accelerator = profile.accelerator();
            if profile == OnnxBackendPackProfile::Cpu {
                onnx_target.cuda_version = None;
                onnx_target.driver_version = None;
            }
            let requirements = crate::onnx_backend_pack_requirements(&manifest, profile)?;
            let plan = manager.plan_compatible_backend(&requirements, &onnx_target)?;
            let identity = (plan.selected_backend.clone(), plan.profile.clone());
            if ensured.insert(identity) {
                report(EnsuredBackend {
                    path: manager.ensure_pack(&plan.manifest)?,
                    constraints: requested
                        .as_ref()
                        .map(|_| PackConstraints::of(&plan.manifest)),
                    backend: plan.selected_backend,
                    profile: plan.profile,
                    selection_reason: Some(plan.selection_reason),
                });
            }
        } else if let Some(profile) = llama_profile {
            let identity = ("llama-cpp".to_string(), profile.profile().to_string());
            if ensured.insert(identity) {
                let mut llama_target = target.clone();
                llama_target.accelerator = profile.accelerator();
                if profile == LlamaCppBackendPackProfile::Cpu {
                    llama_target.cuda_version = None;
                    llama_target.driver_version = None;
                }
                let plan = manager.plan_llama_cpp(profile, &llama_target)?;
                if requested.is_none() {
                    let admission = crate::preliminary_llama_cpp_memory_admission(
                        profile,
                        &absolute,
                        &manifest,
                        &device_info,
                        &plan.manifest,
                        None,
                    )?;
                    if admission.status == crate::MemoryAdmissionStatus::Rejected {
                        return Err(format!(
                            "preliminary memory admission rejected `{}` before backend download: {}",
                            manifest.project_name, admission.reason
                        )
                        .into());
                    }
                }
                report(EnsuredBackend {
                    backend: "llama-cpp".to_string(),
                    profile: profile.profile().to_string(),
                    path: manager.ensure_pack(&plan.manifest)?,
                    selection_reason: None,
                    constraints: requested
                        .as_ref()
                        .map(|_| PackConstraints::of(&plan.manifest)),
                });
            }
        } else if !decision.selected.is_managed_server() {
            return Err(format!(
                "model `{}` ({}) has no backend in Kapsl",
                manifest.project_name,
                kind.label()
            )
            .into());
        }
    }
    Ok(())
}

/// Installs and verifies the pack `args.backend` uses on the target: the one
/// named by `args.target`, or this host's. The pack is the one a model of that
/// backend would load, chosen by accelerator alone (llama.cpp: `cpu` or
/// `cuda12`; ONNX: `cpu`, `cuda12` or `tensorrt10`; vLLM and SGLang: their
/// one CUDA profile).
pub fn install_backend(
    args: BackendInstallRequest,
) -> Result<EnsuredBackend, kapsl_engine_core::DynError> {
    let requested = args
        .target
        .as_deref()
        .map(BackendTarget::from_triple)
        .transpose()?;
    // For this host, a pack it can never serve is refused. An explicit
    // target prepares another host, which may run a CUDA build.
    if requested.is_none() && args.backend.is_managed_server() && !cfg!(feature = "gpu-device-pool")
    {
        return Err(format!(
            "this build of Kapsl cannot serve {}: managed servers need a CUDA build; pass --target <os>-<architecture>-cuda to prepare the pack for another host",
            args.backend.name()
        )
        .into());
    }
    let report_constraints = requested.is_some();
    let target = match requested {
        Some(target) => target,
        None => host_install_target(
            args.backend,
            &kapsl_engine_core::runtime::resources::probe_devices(),
        )?,
    };
    let manager = BackendManager::from_env(args.offline)?;
    Ok(manager.install_backend(args.backend, target, report_constraints)?)
}

/// The target a load of `backend` on this host would use, or why this host
/// has none for it.
pub(crate) fn host_install_target(
    backend: InstallableBackend,
    device_info: &DeviceInfo,
) -> Result<BackendTarget, String> {
    let mut host = BackendTarget::current(device_info);
    match backend {
        // A portable build serves GGUF from the CPU pack even where a CUDA
        // device is visible.
        InstallableBackend::LlamaCpp => {
            host.accelerator = crate::llama_cpp_host_accelerator(device_info);
        }
        // The caller named no CPU target, so say why this host has none: a
        // platform without CUDA packs, or what the probe found. A GPU the host
        // cannot see, as in a container started without one, looks the same
        // as no GPU.
        InstallableBackend::Vllm | InstallableBackend::Sglang
            if host.accelerator == BackendAccelerator::Cpu =>
        {
            let platform_has_cuda = crate::published_pack_accelerators(&host.platform)
                .contains(&BackendAccelerator::Cuda);
            let (reason, cuda_platform) = if platform_has_cuda {
                (
                    "no CUDA device was found on this host".to_string(),
                    host.platform.as_str(),
                )
            } else {
                (
                    format!("Kapsl on {} serves models on the CPU only", host.platform),
                    "linux-x86_64",
                )
            };
            return Err(format!(
                "{reason}, and {} runs on CUDA only; pass --target {cuda_platform}-cuda to prepare the pack for another host",
                backend.name(),
            ));
        }
        InstallableBackend::Onnx | InstallableBackend::Vllm | InstallableBackend::Sglang => {}
    }
    Ok(host)
}

impl BackendManager {
    pub(crate) fn install_backend(
        &self,
        backend: InstallableBackend,
        mut target: BackendTarget,
        report_constraints: bool,
    ) -> Result<EnsuredBackend, BackendManagerError> {
        let name = backend.name();
        let published = match backend {
            InstallableBackend::LlamaCpp | InstallableBackend::Onnx => {
                crate::packs_published_for(&target.platform)
            }
            // The signed index alone says where the managed server packs exist.
            InstallableBackend::Vllm | InstallableBackend::Sglang => true,
        };
        if !published {
            return Err(BackendManagerError::new(format!(
                "signed {name} backend packs are not published for {}",
                target.platform
            )));
        }
        if target.accelerator == BackendAccelerator::Cpu {
            target.cuda_version = None;
            target.driver_version = None;
        }
        let pack = match backend {
            InstallableBackend::LlamaCpp => {
                // The llama.cpp packs have no TensorRT profile: such a host
                // runs the CUDA one, as `ensure` picks it.
                let profile = if target.accelerator == BackendAccelerator::Cpu {
                    LlamaCppBackendPackProfile::Cpu
                } else {
                    LlamaCppBackendPackProfile::Cuda12
                };
                target.accelerator = profile.accelerator();
                self.plan_llama_cpp(profile, &target)?.manifest
            }
            InstallableBackend::Onnx => {
                let profile = match target.accelerator {
                    BackendAccelerator::Cpu => OnnxBackendPackProfile::Cpu,
                    BackendAccelerator::Cuda => OnnxBackendPackProfile::Cuda12,
                    BackendAccelerator::TensorRt => OnnxBackendPackProfile::TensorRt10,
                };
                let pack = self.select_pack(
                    &self.load_index()?,
                    "onnx",
                    Some(profile.profile()),
                    &target,
                )?;
                // Activation accepts only the standard adapter ABI.
                if pack.adapter_abi.as_deref() != Some(STANDARD_NATIVE_ADAPTER_ABI) {
                    return Err(BackendManagerError::new(format!(
                        "the ONNX backend pack {}/{} does not implement {STANDARD_NATIVE_ADAPTER_ABI}",
                        pack.backend, pack.profile
                    )));
                }
                pack
            }
            InstallableBackend::Vllm | InstallableBackend::Sglang => {
                if target.accelerator == BackendAccelerator::Cpu {
                    return Err(BackendManagerError::new(format!(
                        "the {name} backend runs on CUDA only, and the {} target has none",
                        target.platform
                    )));
                }
                if backend == InstallableBackend::Vllm {
                    self.plan_vllm(&target)?.manifest
                } else {
                    self.plan_sglang(&target)?.manifest
                }
            }
        };
        Ok(EnsuredBackend {
            path: self.ensure_pack(&pack)?,
            constraints: report_constraints.then(|| PackConstraints::of(&pack)),
            backend: pack.backend,
            profile: pack.profile,
            selection_reason: None,
        })
    }
}

/// The installed backend packs, sorted by runtime version, backend and profile.
pub fn list_backends() -> Result<Vec<BackendCacheEntry>, kapsl_engine_core::DynError> {
    Ok(BackendManager::from_env(true)?.list()?)
}

pub fn prune_backends(
    args: BackendPruneRequest,
) -> Result<PruneSummary, kapsl_engine_core::DynError> {
    let (bytes, entries) = BackendManager::from_env(true)?.prune(args.old_versions)?;
    Ok(PruneSummary { entries, bytes })
}
