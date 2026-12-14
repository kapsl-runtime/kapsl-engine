//! Choosing a pack from the signed index: the plans for each backend
//! family and the ranking between compatible packs.

use crate::manager::{
    BackendExecutionMode, BackendIndex, BackendManager, BackendManagerError, BackendPackManifest,
    BackendTarget, LlamaCppBackendPackProfile, ManagerResult,
};
use kapsl_engine_core::runtime::model::compare_pack_versions;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct BackendPackPlan {
    pub(crate) selected_backend: String,
    pub(crate) profile: String,
    pub(crate) selection_reason: String,
    pub(crate) installed: bool,
    pub(crate) download_required: bool,
    pub(crate) download_bytes: u64,
    pub(crate) execution_mode: String,
    #[serde(skip_serializing)]
    pub(crate) manifest: BackendPackManifest,
}

impl BackendManager {
    /// Plan the pack of `backend`, a backend whose pack runs as an adapter
    /// process that speaks `kapsl-managed-v1`: the profile that suits
    /// `target` best.
    pub(crate) fn plan_managed_pack(
        &self,
        backend: &str,
        name: &str,
        target: &BackendTarget,
    ) -> ManagerResult<BackendPackPlan> {
        let index = self.load_index()?;
        let pack = self.select_pack(&index, backend, None, target)?;
        if pack.execution_mode != BackendExecutionMode::Managed {
            return Err(BackendManagerError::new(format!(
                "the {name} backend pack {}/{} must use managed execution mode",
                pack.backend, pack.profile
            )));
        }
        let installed = self.installed_pack_is_valid(&pack).unwrap_or(false);
        Ok(BackendPackPlan {
            selected_backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            selection_reason: format!(
                "{name} profile `{}` matched the signed backend index",
                pack.profile
            ),
            installed,
            download_required: !installed,
            download_bytes: if installed { 0 } else { pack.download_bytes },
            execution_mode: pack.execution_mode.as_str().to_string(),
            manifest: pack,
        })
    }

    pub(crate) fn plan_llama_cpp(
        &self,
        profile: LlamaCppBackendPackProfile,
        target: &BackendTarget,
    ) -> ManagerResult<BackendPackPlan> {
        if target.accelerator != profile.accelerator() {
            return Err(BackendManagerError::new(format!(
                "llama.cpp profile `{}` requires a {} target, not {}",
                profile.profile(),
                profile.accelerator().as_str(),
                target.accelerator.as_str()
            )));
        }
        let index = self.load_index()?;
        let pack = self.select_pack(&index, "llama-cpp", Some(profile.profile()), target)?;
        if pack.execution_mode != BackendExecutionMode::Native {
            return Err(BackendManagerError::new(format!(
                "the llama.cpp backend pack {}/{} must use native execution mode",
                pack.backend, pack.profile
            )));
        }
        let installed = self.installed_pack_is_valid(&pack).unwrap_or(false);
        Ok(BackendPackPlan {
            selected_backend: pack.backend.clone(),
            profile: pack.profile.clone(),
            selection_reason: format!(
                "explicit llama.cpp profile `{}` matched the signed backend index",
                pack.profile
            ),
            installed,
            download_required: !installed,
            download_bytes: if installed { 0 } else { pack.download_bytes },
            execution_mode: pack.execution_mode.as_str().to_string(),
            manifest: pack,
        })
    }

    pub(crate) fn validate_pack_for_target(
        &self,
        pack: &BackendPackManifest,
        target: &BackendTarget,
    ) -> ManagerResult<()> {
        self.validate_pack_manifest(pack, Some(target))
    }

    pub(crate) fn select_pack(
        &self,
        index: &BackendIndex,
        backend: &str,
        preferred_profile: Option<&str>,
        target: &BackendTarget,
    ) -> ManagerResult<BackendPackManifest> {
        let mut rejected = Vec::new();
        let mut candidates = Vec::new();
        for pack in index.packs.iter().filter(|pack| pack.backend == backend) {
            if preferred_profile.is_some_and(|profile| pack.profile != profile) {
                continue;
            }
            match self.validate_pack_manifest(pack, Some(target)) {
                Ok(()) => candidates.push(pack.clone()),
                Err(error) => rejected.push(format!("{}: {error}", pack.profile)),
            }
        }
        candidates.sort_by(|left, right| {
            right
                .priority
                .cmp(&left.priority)
                .then_with(|| compare_pack_versions(&right.pack_version, &left.pack_version))
        });
        candidates.into_iter().next().ok_or_else(|| {
            BackendManagerError::new(format!(
                "no compatible signed backend pack for `{backend}` profile `{}` on {} ({}, CUDA {:?}, driver {:?}){}",
                preferred_profile.unwrap_or("auto"),
                target.platform,
                target.accelerator.as_str(),
                target.cuda_version,
                target.driver_version,
                if rejected.is_empty() {
                    String::new()
                } else {
                    format!("; rejected candidates: {}", rejected.join("; "))
                }
            ))
        })
    }
}
