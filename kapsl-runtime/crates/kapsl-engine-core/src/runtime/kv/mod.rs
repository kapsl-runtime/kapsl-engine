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
mod request_plan;

pub use control::*;
pub(crate) use request_plan::request_kv_plan;

#[derive(Clone, Debug)]
pub struct KvControlConfig {
    pub socket_path: Option<PathBuf>,
    pub lease_ttl_ms: u64,
    pub shared_pool_profiles: Vec<String>,
}

impl KvControlConfig {
    /// Adopt the control socket the managed pack host settled on. The shared
    /// pools of the packs it starts need no entry in `shared_pool_profiles`.
    pub fn adopt_control_socket(&mut self, control_socket: &Path) {
        self.socket_path = Some(control_socket.to_path_buf());
    }

    pub fn validate(&self, transport: &RuntimeTransportConfig) -> Result<(), DynError> {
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
    pub async fn start(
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

        for host in resources.pack_hosts() {
            host.install_kv(coordinator.clone())?;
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
    pub async fn start(
        &self,
        _resources: &Arc<RuntimeResources>,
    ) -> Result<Option<tokio::task::JoinHandle<std::io::Result<()>>>, DynError> {
        Ok(None)
    }
}
