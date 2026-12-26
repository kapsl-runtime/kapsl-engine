use super::service::{connector_key, Connector};
use super::{ExtensionService, SyncExtensionRequest};
use crate::rag_service::normalize_tenant_id;
use kapsl_rag::extension::ExtensionError;
use kapsl_rag_sdk::protocol::{ConnectorRequestKind, ConnectorResponseKind, ConnectorResult};
use kapsl_rag_sdk::types::{DeltaOp, DocumentDelta, DocumentPayload, SourceDescriptor};
use tokio::runtime::Handle;

/// Why a connector's documents were not synced.
#[derive(Debug)]
pub(crate) enum SyncError {
    MissingWorkspace,
    /// The workspace has no settings for the extension.
    NotConfigured {
        workspace_id: String,
    },
    /// The workspace's settings cannot be read.
    Unreadable(ExtensionError),
    NotRunning {
        workspace_id: String,
        extension_id: String,
    },
    /// The connector failed or refused the sync.
    Connector {
        reason: String,
    },
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingWorkspace => formatter.write_str("workspace_id is required"),
            Self::NotConfigured { workspace_id } => write!(
                formatter,
                "No connector config found for workspace `{workspace_id}`"
            ),
            Self::Unreadable(error) => error.fmt(formatter),
            Self::NotRunning {
                workspace_id,
                extension_id,
            } => write!(
                formatter,
                "Connector `{extension_id}` is not running for workspace `{workspace_id}`"
            ),
            Self::Connector { reason } => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for SyncError {}

/// What a sync changed in the RAG store.
#[derive(Debug, Default)]
pub(crate) struct SyncReport {
    pub(crate) workspace_id: String,
    pub(crate) source_id: String,
    pub(crate) tenant_id: String,
    /// Changes the connector reported.
    pub(crate) deltas: usize,
    pub(crate) upserted: usize,
    pub(crate) deleted: usize,
    /// Documents without text.
    pub(crate) skipped: usize,
    pub(crate) failed: usize,
    /// Chunks the upserted documents were stored as.
    pub(crate) chunks: usize,
    /// Where the next sync goes on: the newest change reported.
    pub(crate) next_cursor: Option<String>,
}

impl ExtensionService {
    /// Ask a workspace's running connector what changed since the request's
    /// cursor and bring the RAG store up to it. A document that cannot be
    /// fetched or stored is counted and does not end the sync. Blocks on the
    /// connector and the store, and panics when an async worker calls it.
    pub(crate) fn sync(
        &self,
        extension_id: &str,
        request: SyncExtensionRequest,
    ) -> Result<SyncReport, SyncError> {
        let workspace_id = request.workspace_id.trim().to_string();
        if workspace_id.is_empty() {
            return Err(SyncError::MissingWorkspace);
        }
        let config = self
            .manager
            .get_workspace_connector_config(&workspace_id, extension_id)
            .map_err(SyncError::Unreadable)?
            .ok_or_else(|| SyncError::NotConfigured {
                workspace_id: workspace_id.clone(),
            })?;
        let tenant_id = normalize_tenant_id(request.tenant_id.as_deref());

        let changes = {
            let mut running = self.running.blocking_lock();
            let client = running
                .get_mut(&connector_key(&workspace_id, extension_id))
                .ok_or_else(|| SyncError::NotRunning {
                    workspace_id: workspace_id.clone(),
                    extension_id: extension_id.to_string(),
                })?;
            read_connector_changes(client, extension_id, config, request)
                .map_err(|reason| SyncError::Connector { reason })?
        };
        Ok(Handle::current().block_on(self.store_changes(workspace_id, tenant_id, changes)))
    }

    /// Delete and ingest the documents a connector reported.
    async fn store_changes(
        &self,
        workspace_id: String,
        tenant_id: String,
        changes: ConnectorChanges,
    ) -> SyncReport {
        let mut report = SyncReport {
            workspace_id,
            source_id: changes.source_id,
            tenant_id,
            deltas: changes.deltas.len(),
            failed: changes.fetch_failures,
            next_cursor: changes
                .deltas
                .into_iter()
                .filter_map(|delta| delta.modified_at)
                .max(),
            ..SyncReport::default()
        };

        for document_id in changes.deletes {
            match self
                .rag
                .delete_document(
                    &report.tenant_id,
                    &report.workspace_id,
                    &report.source_id,
                    &document_id,
                )
                .await
            {
                Ok(()) => report.deleted += 1,
                Err(error) => {
                    report.failed += 1;
                    log::warn!(
                        "Failed to delete document from RAG store: workspace_id={} source_id={} doc_id={} error={}",
                        report.workspace_id,
                        report.source_id,
                        document_id,
                        error
                    );
                }
            }
        }

        for payload in changes.upserts {
            match self
                .rag
                .ingest_document(
                    &report.tenant_id,
                    &report.workspace_id,
                    &report.source_id,
                    &payload,
                )
                .await
            {
                Ok(chunks) if chunks > 0 => {
                    report.upserted += 1;
                    report.chunks += chunks;
                }
                Ok(_) => report.skipped += 1,
                Err(error)
                    if error.contains("unsupported non-text content type")
                        || error.contains("no text content") =>
                {
                    report.skipped += 1;
                }
                Err(error) => {
                    report.failed += 1;
                    log::warn!(
                        "Failed to ingest document into RAG store: workspace_id={} source_id={} doc_id={} error={}",
                        report.workspace_id,
                        report.source_id,
                        payload.id,
                        error
                    );
                }
            }
        }
        report
    }
}

fn select_sync_source_id(
    explicit_source_id: Option<String>,
    connector_config: serde_json::Value,
    client: &mut Connector,
) -> Result<String, String> {
    if let Some(source_id) = explicit_source_id {
        let trimmed = source_id.trim();
        if trimmed.is_empty() {
            return Err("source_id cannot be empty".to_string());
        }
        return Ok(trimmed.to_string());
    }

    let sources_response = client
        .request(ConnectorRequestKind::ListSources {
            config: connector_config,
        })
        .map_err(|error| format!("failed to list connector sources: {error}"))?;
    match sources_response.kind {
        ConnectorResponseKind::Err(error) => Err(error.message),
        ConnectorResponseKind::Ok(ConnectorResult::Sources(sources)) => {
            pick_default_source_id(&sources)
        }
        _ => Err("connector returned unexpected response for ListSources".to_string()),
    }
}

/// What a connector's sync reported, and the documents to change for it.
struct ConnectorChanges {
    source_id: String,
    deltas: Vec<DocumentDelta>,
    upserts: Vec<DocumentPayload>,
    /// IDs of the documents to delete.
    deletes: Vec<String>,
    /// Documents the connector reported but did not hand over.
    fetch_failures: usize,
}

/// Ask a running connector what changed in a source since `request`'s cursor,
/// and fetch each new document. Blocks while the connector works.
fn read_connector_changes(
    client: &mut Connector,
    extension_id: &str,
    connector_config: serde_json::Value,
    request: SyncExtensionRequest,
) -> Result<ConnectorChanges, String> {
    let workspace_id = request.workspace_id.trim();
    let source_id = select_sync_source_id(request.source_id, connector_config, client)?;

    let sync_response = client
        .request(ConnectorRequestKind::Sync {
            source_id: source_id.clone(),
            cursor: request.cursor,
        })
        .map_err(|error| format!("Sync request failed: {error}"))?;
    let deltas = match sync_response.kind {
        ConnectorResponseKind::Err(error) => return Err(error.message),
        ConnectorResponseKind::Ok(ConnectorResult::Deltas(deltas)) => deltas,
        _ => return Err("connector returned unexpected Sync response".to_string()),
    };

    let mut upserts = Vec::new();
    let mut deletes = Vec::new();
    let mut fetch_failures = 0usize;
    for delta in &deltas {
        match delta.op {
            DeltaOp::Delete => deletes.push(delta.id.clone()),
            DeltaOp::Upsert => {
                let response = match client.request(ConnectorRequestKind::FetchDocument {
                    document_id: delta.id.clone(),
                }) {
                    Ok(response) => response,
                    Err(error) => {
                        fetch_failures += 1;
                        log::warn!(
                            "FetchDocument request failed: extension_id={} workspace_id={} source_id={} doc_id={} error={}",
                            extension_id,
                            workspace_id,
                            source_id,
                            delta.id,
                            error
                        );
                        continue;
                    }
                };

                match response.kind {
                    ConnectorResponseKind::Err(error) => {
                        fetch_failures += 1;
                        log::warn!(
                            "FetchDocument rejected by connector: extension_id={} workspace_id={} source_id={} doc_id={} error={}",
                            extension_id,
                            workspace_id,
                            source_id,
                            delta.id,
                            error.message
                        );
                    }
                    ConnectorResponseKind::Ok(ConnectorResult::Document(document)) => {
                        upserts.push(document);
                    }
                    _ => {
                        fetch_failures += 1;
                        log::warn!(
                            "FetchDocument returned unexpected response: extension_id={} workspace_id={} source_id={} doc_id={}",
                            extension_id,
                            workspace_id,
                            source_id,
                            delta.id
                        );
                    }
                }
            }
        }
    }

    Ok(ConnectorChanges {
        source_id,
        deltas,
        upserts,
        deletes,
        fetch_failures,
    })
}

fn pick_default_source_id(sources: &[SourceDescriptor]) -> Result<String, String> {
    let source = sources
        .first()
        .ok_or_else(|| "connector returned no sources".to_string())?;
    let source_id = source.id.trim();
    if source_id.is_empty() {
        return Err("connector returned an empty source id".to_string());
    }
    Ok(source_id.to_string())
}

#[cfg(test)]
mod tests {
    use super::pick_default_source_id;
    use kapsl_rag_sdk::types::SourceDescriptor;
    use std::collections::HashMap;

    #[test]
    fn default_source_uses_the_first_nonempty_descriptor_id() {
        let sources = [SourceDescriptor {
            id: " source-a ".to_string(),
            name: "Source A".to_string(),
            kind: "test".to_string(),
            metadata: HashMap::new(),
        }];
        assert_eq!(
            pick_default_source_id(&sources).expect("select source"),
            "source-a"
        );
        assert!(pick_default_source_id(&[]).is_err());
    }
}
