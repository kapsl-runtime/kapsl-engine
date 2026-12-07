//! The `kapsl backend` command.

use crate::backend::manager::{
    describe_pack_constraints, ensure_has_cuda, ensure_llama_profile, ensure_onnx_profile,
    BackendManager, BackendManagerError, BackendTarget, LlamaCppBackendPackProfile,
    OnnxBackendPackProfile,
};
use crate::runtime::managed::{MANAGED_SGLANG_PACK_PROFILE, MANAGED_VLLM_PACK_PROFILE};
use std::collections::HashSet;
use std::path::PathBuf;

/// What `kapsl backend` asks for. The command line's own argument types are
/// in `app/cli`, which converts them into this.
#[derive(Debug)]
pub enum BackendCommand {
    /// Resolve, verify, and cache every backend required by a model.
    Ensure(BackendEnsureRequest),
    /// List installed backend packs.
    List(BackendListRequest),
    /// Remove interrupted staging data and, optionally, old runtime caches.
    Prune(BackendPruneRequest),
}

#[derive(Debug)]
pub struct BackendEnsureRequest {
    /// Model packages or offline bundles whose backends should be prepared.
    pub model: Vec<PathBuf>,
    /// Refuse network access and report any missing pack.
    pub offline: bool,
    /// Install the pack for this target without probing hardware.
    pub target: Option<String>,
}

#[derive(Debug)]
pub struct BackendListRequest {
    /// Emit a JSON array instead of a table.
    pub json: bool,
}

#[derive(Debug)]
pub struct BackendPruneRequest {
    /// Also remove caches that belong to other Kapsl runtime versions.
    pub old_versions: bool,
}

pub fn execute_backend_command(command: BackendCommand) -> Result<(), crate::DynError> {
    match command {
        BackendCommand::Ensure(args) => {
            let device_info = crate::runtime::resources::probe_devices();
            let requested = args
                .target
                .as_deref()
                .map(BackendTarget::from_triple)
                .transpose()?;
            let target = requested
                .clone()
                .unwrap_or_else(|| BackendTarget::current(&device_info));
            let has_cuda = ensure_has_cuda(&device_info, requested.as_ref());
            let model_paths = crate::backend::expand_run_bundles(&args.model, &device_info)?;
            let manager = BackendManager::from_env(args.offline)?;
            let mut ensured = HashSet::<(String, String)>::new();
            for model in model_paths {
                let absolute = model.canonicalize().map_err(|error| {
                    BackendManagerError::new(format!(
                        "invalid model path {}: {error}",
                        model.display()
                    ))
                })?;
                let manifest = crate::runtime::model::inspect_serving_manifest(&absolute)?;
                crate::runtime::model::validate_model_contract(&manifest)?;
                let decision = crate::runtime::model::resolve_serving_backend(&manifest, has_cuda)?;
                crate::runtime::model::validate_runtime_serving_backend(&manifest, decision)?;
                let memory = crate::backend::preliminary_memory_admission(
                    &absolute,
                    &manifest,
                    decision,
                    &device_info,
                )?;
                // An explicit target is prepared on a host that need not own the
                // accelerator, so admission is deferred to the serving host.
                if requested.is_none()
                    && memory.status == crate::backend::MemoryAdmissionStatus::Rejected
                {
                    return Err(format!(
                        "preliminary memory admission rejected `{}` before backend download: {}",
                        manifest.project_name, memory.reason
                    )
                    .into());
                }
                let uses_onnx = kapsl_core::EngineKind::resolve(&manifest).uses_onnx_session();
                let signed_onnx_route = match requested.as_ref() {
                    Some(target) => {
                        crate::backend::generic_native_backend_packs_enabled_for(&target.platform)?
                    }
                    None => crate::backend::generic_native_backend_packs_enabled()?,
                };
                let lazy_onnx = match requested.as_ref() {
                    Some(target) => {
                        crate::backend::onnx_lazy_packs_supported_for_platform(&target.platform)
                    }
                    None => crate::backend::lazy_onnx_packs_enabled(),
                };
                let onnx_profile = if uses_onnx && signed_onnx_route {
                    if !lazy_onnx {
                        return Err(format!(
                            "model `{}` requires a signed native backend pack, but ONNX pack installation is disabled or unsupported on {}; set {}=0 only for an explicit embedded ORT rollback",
                            manifest.project_name,
                            crate::backend::current_platform(),
                            crate::backend::GENERIC_NATIVE_PACKS_ENV
                        )
                        .into());
                    }
                    ensure_onnx_profile(&manifest, &device_info, requested.as_ref())?
                } else {
                    None
                };
                let lazy_llama = match requested.as_ref() {
                    Some(target) => crate::backend::llama_cpp_lazy_packs_supported_for_platform(
                        &target.platform,
                    ),
                    None => crate::backend::lazy_llama_cpp_packs_enabled(),
                };
                let llama_profile = if lazy_llama {
                    ensure_llama_profile(&manifest, &device_info, requested.as_ref())
                } else {
                    None
                };
                if decision.selected == crate::runtime::model::ResolvedServingBackend::Vllm
                    && ensured.insert(("vllm".to_string(), MANAGED_VLLM_PACK_PROFILE.to_string()))
                {
                    let installed = manager.ensure_vllm(&target)?;
                    println!(
                        "Ensured backend vllm/{} at {}",
                        MANAGED_VLLM_PACK_PROFILE,
                        installed.display()
                    );
                } else if decision.selected == crate::runtime::model::ResolvedServingBackend::Sglang
                    && ensured.insert((
                        "sglang".to_string(),
                        MANAGED_SGLANG_PACK_PROFILE.to_string(),
                    ))
                {
                    let installed = manager.ensure_sglang(&target)?;
                    println!(
                        "Ensured backend sglang/{} at {}",
                        MANAGED_SGLANG_PACK_PROFILE,
                        installed.display()
                    );
                } else if let Some(profile) = onnx_profile {
                    let mut onnx_target = target.clone();
                    onnx_target.accelerator = profile.accelerator();
                    if profile == OnnxBackendPackProfile::Cpu {
                        onnx_target.cuda_version = None;
                        onnx_target.driver_version = None;
                    }
                    let requirements =
                        crate::backend::onnx_backend_pack_requirements(&manifest, profile)?;
                    let plan = manager.plan_compatible_backend(&requirements, &onnx_target)?;
                    let identity = (plan.selected_backend.clone(), plan.profile.clone());
                    if ensured.insert(identity) {
                        let installed = manager.ensure_pack(&plan.manifest)?;
                        println!(
                            "Ensured backend {}/{} at {} ({})",
                            plan.selected_backend,
                            plan.profile,
                            installed.display(),
                            plan.selection_reason
                        );
                        if requested.is_some() {
                            println!(
                                "  constraints: {}",
                                describe_pack_constraints(&plan.manifest)
                            );
                        }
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
                            let admission = crate::backend::preliminary_llama_cpp_memory_admission(
                                profile,
                                &absolute,
                                &manifest,
                                &device_info,
                                &plan.manifest,
                                None,
                            )?;
                            if admission.status == crate::backend::MemoryAdmissionStatus::Rejected {
                                return Err(format!(
                                    "preliminary memory admission rejected `{}` before backend download: {}",
                                    manifest.project_name, admission.reason
                                )
                                .into());
                            }
                        }
                        let installed = manager.ensure_pack(&plan.manifest)?;
                        println!(
                            "Ensured backend llama-cpp/{} at {}",
                            profile.profile(),
                            installed.display()
                        );
                        if requested.is_some() {
                            println!(
                                "  constraints: {}",
                                describe_pack_constraints(&plan.manifest)
                            );
                        }
                    }
                } else if uses_onnx && !signed_onnx_route {
                    let reason = crate::backend::embedded_onnx_rollback_reason(&manifest)?;
                    println!(
                        "{} uses the embedded ORT rollback ({})",
                        manifest.project_name, reason
                    );
                } else if !decision.selected.is_managed_server() {
                    println!(
                        "{} uses the in-process {} backend; no lazy pack is required by this runtime build",
                        manifest.project_name,
                        decision.selected.as_str()
                    );
                }
            }
            Ok(())
        }
        BackendCommand::List(args) => {
            let manager = BackendManager::from_env(true)?;
            let entries = manager.list()?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else if entries.is_empty() {
                println!("No backend packs are installed.");
            } else {
                println!("RUNTIME\tBACKEND\tPROFILE\tVERSION\tMODE\tSIZE\tSTATUS\tPATH");
                for entry in entries {
                    println!(
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        entry.runtime_version,
                        entry.backend,
                        entry.profile,
                        entry.pack_version,
                        entry.execution_mode,
                        entry.installed_bytes,
                        if entry.valid { "valid" } else { "invalid" },
                        entry.path.display()
                    );
                }
            }
            Ok(())
        }
        BackendCommand::Prune(args) => {
            let manager = BackendManager::from_env(true)?;
            let (bytes, entries) = manager.prune(args.old_versions)?;
            println!("Pruned {entries} backend cache item(s), reclaiming {bytes} bytes.");
            Ok(())
        }
    }
}
