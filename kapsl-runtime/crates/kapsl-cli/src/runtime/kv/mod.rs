//! Resolved external KV-control configuration and listener startup.

#[cfg(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix))))]
use crate::runtime::memory::GpuSharedPoolProvisioner;
use crate::runtime::resources::RuntimeResources;
use crate::runtime::serving::RuntimeTransportConfig;
use crate::DynError;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;

// Coordinator and accounting types are portable; control.rs gates the Unix
// socket transport internally so non-Unix fail-closed paths still compile.
mod control;
mod shared;

pub(crate) use control::*;
pub(crate) use shared::*;

#[derive(Clone, Debug)]
pub(crate) struct KvControlConfig {
    pub(crate) socket_path: Option<PathBuf>,
    pub(crate) lease_ttl_ms: u64,
    pub(crate) shared_pool_profiles: Vec<String>,
}

impl KvControlConfig {
    /// Adopt the control socket a managed backend settled on, and allow the
    /// shared-pool profiles its certified adapter attaches with.
    pub(crate) fn apply_managed_defaults(&mut self, control_socket: &Path, profiles: &[String]) {
        self.socket_path = Some(control_socket.to_path_buf());
        for profile in profiles {
            if !self
                .shared_pool_profiles
                .iter()
                .any(|candidate| candidate == profile)
            {
                self.shared_pool_profiles.push(profile.clone());
            }
        }
    }

    pub(crate) fn validate(&self, transport: &RuntimeTransportConfig) -> Result<(), DynError> {
        #[cfg(not(unix))]
        if self.socket_path.is_some() {
            return Err("--kv-control-socket currently requires a Unix host".into());
        }
        if self.socket_path.is_none() && !self.shared_pool_profiles.is_empty() {
            return Err("--kv-shared-pool-profile requires --kv-control-socket".into());
        }
        #[cfg(not(all(feature = "gpu-device-pool", target_os = "linux")))]
        if !self.shared_pool_profiles.is_empty() {
            return Err("--kv-shared-pool-profile requires a Linux gpu-device-pool build".into());
        }
        #[cfg(unix)]
        if let Some(kv_socket) = self.socket_path.as_ref() {
            if transport.mode.uses_ipc_socket() && kv_socket == Path::new(&transport.socket_path) {
                return Err(
                    "--kv-control-socket must differ from the inference --socket path".into(),
                );
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    pub(crate) async fn start(
        &self,
        resources: &Arc<RuntimeResources>,
    ) -> Result<Option<tokio::task::JoinHandle<std::io::Result<()>>>, DynError> {
        let Some(socket_path) = self.socket_path.as_ref() else {
            return Ok(None);
        };

        #[cfg(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix))))]
        let coordinator = ExternalKvCoordinator::new_with_shared_pool_provisioner(
            resources.memory().clone(),
            Duration::from_millis(self.lease_ttl_ms),
            Some(GpuSharedPoolProvisioner::new(resources.memory().clone())),
            parse_shared_pool_profiles(&self.shared_pool_profiles)?,
        )?;
        #[cfg(not(all(feature = "gpu-device-pool", any(target_os = "linux", all(test, unix)))))]
        let coordinator = ExternalKvCoordinator::new(
            resources.memory().clone(),
            Duration::from_millis(self.lease_ttl_ms),
        )?;

        if let Some(deployment) = resources.managed_vllm() {
            deployment.install_coordinator(coordinator.clone())?;
        }
        for deployment in resources.managed_servers() {
            deployment.install_coordinator(coordinator.clone())?;
        }
        let control_server = KvControlServer::bind(socket_path, coordinator).await?;
        log::info!(
            "KV participant control: unix://{} (maximum lease TTL={}ms)",
            socket_path.display(),
            self.lease_ttl_ms
        );
        Ok(Some(tokio::spawn(control_server.run())))
    }

    #[cfg(not(unix))]
    pub(crate) async fn start(
        &self,
        _resources: &Arc<RuntimeResources>,
    ) -> Result<Option<tokio::task::JoinHandle<std::io::Result<()>>>, DynError> {
        Ok(None)
    }
}
