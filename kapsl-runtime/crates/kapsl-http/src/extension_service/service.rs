use super::installer::download_and_install_marketplace_extension;
use super::ExtensionInstallRequest;
use crate::rag_service::RagService;
use kapsl_engine_core::DynError;
use kapsl_rag::extension::{
    ConnectorRuntimeHandle, ExtensionError, ExtensionManager, ExtensionRegistry, InstalledExtension,
};
use kapsl_rag::ConnectorClient;
use kapsl_rag_sdk::protocol::{ConnectorRequestKind, ConnectorResponseKind};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;

pub(super) type Connector = ConnectorClient<ConnectorRuntimeHandle>;

/// The extensions of one engine: which are installed, their settings per
/// workspace, and the connectors that run.
///
/// Most operations block on the disk, a download or a connector, and say so:
/// call those off the async workers.
#[derive(Clone)]
pub(crate) struct ExtensionService {
    pub(super) manager: Arc<ExtensionManager>,
    /// The running connectors by [`connector_key`].
    pub(super) running: Arc<Mutex<HashMap<String, Connector>>>,
    /// Where the documents a connector syncs go.
    pub(super) rag: RagService,
}

/// Why a connector was not launched.
#[derive(Debug)]
pub(crate) enum LaunchError {
    AlreadyRunning,
    NotInstalled {
        extension_id: String,
    },
    /// The installed extensions cannot be read.
    Unreadable(ExtensionError),
    /// The connector did not start, or refused its settings.
    Failed {
        reason: String,
    },
}

impl std::fmt::Display for LaunchError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyRunning => formatter.write_str("connector already running"),
            Self::NotInstalled { extension_id } => {
                write!(formatter, "Extension {extension_id} not found")
            }
            Self::Unreadable(error) => error.fmt(formatter),
            Self::Failed { reason } => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for LaunchError {}

pub(super) fn connector_key(workspace_id: &str, extension_id: &str) -> String {
    format!("{workspace_id}:{extension_id}")
}

impl ExtensionService {
    /// The service over the extensions installed under `extensions_root` and
    /// their settings under `config_root`. Creates both directories.
    pub(crate) fn open(
        extensions_root: &Path,
        config_root: &Path,
        rag: RagService,
    ) -> Result<Self, DynError> {
        std::fs::create_dir_all(extensions_root)?;
        std::fs::create_dir_all(config_root)?;
        Ok(Self {
            manager: Arc::new(ExtensionManager::new(
                ExtensionRegistry::new(extensions_root),
                config_root,
            )),
            running: Arc::new(Mutex::new(HashMap::new())),
            rag,
        })
    }

    pub(crate) fn installed(&self) -> Result<Vec<InstalledExtension>, ExtensionError> {
        self.manager.registry.discover()
    }

    /// Install the extension in the folder the request names, else the one
    /// the marketplace has under the ID it names. Blocks on the copy or the
    /// download.
    pub(crate) fn install(
        &self,
        request: &ExtensionInstallRequest,
    ) -> Result<InstalledExtension, String> {
        let path = request.path.as_deref().unwrap_or("").trim();
        let extension_id = request.extension_id.as_deref().unwrap_or("").trim();
        if path.is_empty() && extension_id.is_empty() {
            return Err("Provide either `path` or `extension_id`".to_string());
        }
        if path.is_empty() {
            return download_and_install_marketplace_extension(
                &self.manager.registry,
                extension_id,
                request.marketplace_url.as_deref(),
            );
        }
        let path = Path::new(path);
        if !path.exists() {
            return Err(format!("Extension path does not exist: {}", path.display()));
        }
        self.manager
            .registry
            .install_from_dir(path)
            .map_err(|error| error.to_string())
    }

    /// Delete an installed extension. Blocks on the disk.
    pub(crate) fn uninstall(&self, extension_id: &str) -> Result<(), ExtensionError> {
        self.manager.registry.uninstall(extension_id)
    }

    pub(crate) fn set_config(
        &self,
        workspace_id: &str,
        extension_id: &str,
        config: &serde_json::Value,
    ) -> Result<(), ExtensionError> {
        self.manager
            .set_workspace_config(workspace_id, extension_id, config)
    }

    pub(crate) fn config(
        &self,
        workspace_id: &str,
        extension_id: &str,
    ) -> Result<Option<serde_json::Value>, ExtensionError> {
        self.manager
            .get_workspace_config(workspace_id, extension_id)
    }

    /// Start the connector of an installed extension for a workspace and
    /// have it check the workspace's settings. A connector that refuses them
    /// is shut down again. Blocks on the connector.
    pub(crate) fn launch(&self, workspace_id: &str, extension_id: &str) -> Result<(), LaunchError> {
        let key = connector_key(workspace_id, extension_id);
        if self.running.blocking_lock().contains_key(&key) {
            return Err(LaunchError::AlreadyRunning);
        }
        let extension = self
            .installed()
            .map_err(LaunchError::Unreadable)?
            .into_iter()
            .find(|extension| extension.manifest.id == extension_id)
            .ok_or_else(|| LaunchError::NotInstalled {
                extension_id: extension_id.to_string(),
            })?;

        let mut client = self
            .manager
            .launch_connector(workspace_id, &extension)
            .map_err(|error| LaunchError::Failed {
                reason: error.to_string(),
            })?;
        if let Err(reason) = self.validate_config(&mut client, workspace_id, extension_id) {
            let _ = client.shutdown();
            return Err(LaunchError::Failed { reason });
        }

        // Another request may have launched it meanwhile.
        let mut running = self.running.blocking_lock();
        if running.contains_key(&key) {
            let _ = client.shutdown();
            return Err(LaunchError::AlreadyRunning);
        }
        running.insert(key, client);
        Ok(())
    }

    /// Have a connector check the settings its workspace has for it.
    fn validate_config(
        &self,
        client: &mut Connector,
        workspace_id: &str,
        extension_id: &str,
    ) -> Result<(), String> {
        let config = self
            .manager
            .get_workspace_connector_config(workspace_id, extension_id)
            .map_err(|error| error.to_string())?
            .unwrap_or_else(|| serde_json::json!({}));
        let response = client
            .request(ConnectorRequestKind::ValidateConfig { config })
            .map_err(|error| error.to_string())?;
        match response.kind {
            ConnectorResponseKind::Err(error) => Err(error.message),
            _ => Ok(()),
        }
    }
}
