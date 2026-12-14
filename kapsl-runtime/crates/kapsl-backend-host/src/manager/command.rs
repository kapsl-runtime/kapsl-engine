//! The operations behind `kapsl backend`. Each returns what it did; the
//! command line words and prints it.

use crate::manager::{
    ensure_llama_profile, BackendAccelerator, BackendCacheEntry, BackendManager,
    BackendManagerError, BackendPackManifest, BackendTarget, LlamaCppBackendPackProfile,
    PackConstraints, SignedPackCatalog,
};
use kapsl_engine_core::runtime::model::{
    BackendRequest, BackendSelector, PackCatalog, ServingBackendPolicy,
};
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

/// What `kapsl backend install` asks for: one backend's pack for the target,
/// resolved, verified and cached before any model needs it.
#[derive(Debug)]
pub struct BackendInstallRequest {
    /// The backend, by the id or an alias of its packs.
    pub backend: BackendRequest,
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
        )?;
        kapsl_engine_core::runtime::model::validate_runtime_serving_backend(&manifest, decision)?;
        let kind = kapsl_core::EngineKind::resolve(&manifest);
        if kind.is_gguf() && !crate::packs_published_for(&target.platform) {
            return Err(crate::packs_unpublished(&manifest, &target.platform).into());
        }
        let llama_profile = ensure_llama_profile(&manifest, &device_info, requested.as_ref());
        if let Some(profile) = llama_profile {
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
        } else {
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

/// Installs and verifies the pack of `args.backend` for the target: the one
/// named by `args.target`, or this host's (see [`host_install_target`]). The
/// pack is the build a load on that target runs when its package asks for no
/// build: the build for the target's accelerator, else the next one
/// (`BackendSelector::select_backend`).
pub fn install_backend(
    args: BackendInstallRequest,
) -> Result<EnsuredBackend, kapsl_engine_core::DynError> {
    let requested = args
        .target
        .as_deref()
        .map(BackendTarget::from_triple)
        .transpose()?;
    let report_constraints = requested.is_some();
    let (target, cpu_host) = match requested {
        Some(target) => (target, None),
        None => host_install_target(&kapsl_engine_core::runtime::resources::probe_devices()),
    };
    let manager = BackendManager::from_env(args.offline)?;
    Ok(manager.install_backend(&args.backend, target, report_constraints, cpu_host.as_ref())?)
}

/// Why this host's install target is the CPU, for the message of a backend
/// that has no build for the CPU: the reason, and the platform whose CUDA
/// target prepares the backend's pack for another host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CpuHost {
    pub(crate) reason: String,
    pub(crate) cuda_platform: String,
}

/// The target a load on this host uses, and why it is the CPU when it is. A
/// build without the runtime's GPU device pool serves models on the CPU
/// only, so it installs CPU builds.
pub(crate) fn host_install_target(device_info: &DeviceInfo) -> (BackendTarget, Option<CpuHost>) {
    let mut host = BackendTarget::current(device_info);
    let platform_has_cuda =
        crate::published_pack_accelerators(&host.platform).contains(&BackendAccelerator::Cuda);
    let reason = if !platform_has_cuda {
        Some(format!(
            "Kapsl on {} serves models on the CPU only",
            host.platform
        ))
    } else if !cfg!(feature = "gpu-device-pool") {
        Some("this build of Kapsl serves models on the CPU only".to_string())
    } else if host.accelerator == BackendAccelerator::Cpu {
        // A GPU the host cannot see, as in a container started without one,
        // looks the same as no GPU.
        Some("no CUDA device was found on this host".to_string())
    } else {
        None
    };
    let cpu_host = reason.map(|reason| {
        host.accelerator = BackendAccelerator::Cpu;
        CpuHost {
            reason,
            cuda_platform: if platform_has_cuda {
                host.platform.clone()
            } else {
                "linux-x86_64".to_string()
            },
        }
    });
    (host, cpu_host)
}

impl BackendManager {
    /// Install the pack of `backend` for `target`. `cpu_host` says why this
    /// host's target is the CPU, when it is.
    pub(crate) fn install_backend(
        &self,
        backend: &BackendRequest,
        mut target: BackendTarget,
        report_constraints: bool,
        cpu_host: Option<&CpuHost>,
    ) -> Result<EnsuredBackend, BackendManagerError> {
        if target.accelerator == BackendAccelerator::Cpu {
            target.cuda_version = None;
            target.driver_version = None;
        }
        let pack =
            if ServingBackendPolicy::of_request(backend) == Some(ServingBackendPolicy::LlamaCpp) {
                self.llama_cpp_install_pack(target)?
            } else {
                let Some(id) = backend.pack_id() else {
                    return Err(BackendManagerError::new(
                        "`kapsl backend install` needs a backend: `auto` chooses one for each \
                         model",
                    ));
                };
                self.contract_install_pack(id, &target, cpu_host)?
            };
        Ok(EnsuredBackend {
            path: self.ensure_pack(&pack)?,
            constraints: report_constraints.then(|| PackConstraints::of(&pack)),
            backend: pack.backend,
            profile: pack.profile,
            selection_reason: None,
        })
    }

    /// The llama.cpp pack for `target`: `cpu`, or `cuda12` for an
    /// accelerator. llama.cpp has no TensorRT build: a TensorRT target runs
    /// the CUDA one, as `ensure` picks it.
    fn llama_cpp_install_pack(
        &self,
        mut target: BackendTarget,
    ) -> Result<BackendPackManifest, BackendManagerError> {
        if !crate::packs_published_for(&target.platform) {
            return Err(BackendManagerError::new(format!(
                "signed llama.cpp backend packs are not published for {}",
                target.platform
            )));
        }
        let profile = if target.accelerator == BackendAccelerator::Cpu {
            LlamaCppBackendPackProfile::Cpu
        } else {
            LlamaCppBackendPackProfile::Cuda12
        };
        target.accelerator = profile.accelerator();
        Ok(self.plan_llama_cpp(profile, &target)?.manifest)
    }

    /// The index entry of the pack of backend `id` that `target` runs
    /// without a model, among the backend contract v1 packs of the signed
    /// index.
    fn contract_install_pack(
        &self,
        id: &str,
        target: &BackendTarget,
        cpu_host: Option<&CpuHost>,
    ) -> Result<BackendPackManifest, BackendManagerError> {
        let catalog = SignedPackCatalog::new(self.clone());
        let packs = catalog.candidates().map_err(BackendManagerError::new)?;
        let selector = BackendSelector::new(target.clone(), self.runtime_version())
            .map_err(BackendManagerError::new)?;
        let selection = selector.select_backend(&packs, id).map_err(|error| {
            let known = packs.iter().any(|pack| pack.names().any(|name| name == id));
            match cpu_host {
                // The backend exists, and this host offers it only the CPU.
                Some(host) if known => BackendManagerError::new(format!(
                    "{}, and {error}; pass --target {}-cuda to prepare its pack for another host",
                    host.reason, host.cuda_platform
                )),
                _ => BackendManagerError::new(error),
            }
        })?;
        let (_, entry) = catalog
            .signed_entry(&selection)
            .map_err(BackendManagerError::new)?;
        Ok(entry)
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
