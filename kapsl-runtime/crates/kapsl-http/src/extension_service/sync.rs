use super::SyncExtensionRequest;
use kapsl_rag::extension::ConnectorRuntimeHandle;
use kapsl_rag::ConnectorClient;
use kapsl_rag_sdk::protocol::{ConnectorRequestKind, ConnectorResponseKind, ConnectorResult};
use kapsl_rag_sdk::types::{DeltaOp, DocumentDelta, DocumentPayload, SourceDescriptor};

pub(crate) fn extension_key(workspace_id: &str, extension_id: &str) -> String {
    format!("{workspace_id}:{extension_id}")
}

fn select_sync_source_id(
    explicit_source_id: Option<String>,
    connector_config: serde_json::Value,
    client: &mut ConnectorClient<ConnectorRuntimeHandle>,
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
pub(crate) struct ConnectorChanges {
    pub(crate) source_id: String,
    pub(crate) deltas: Vec<DocumentDelta>,
    pub(crate) upserts: Vec<DocumentPayload>,
    /// IDs of the documents to delete.
    pub(crate) deletes: Vec<String>,
    /// Documents the connector reported but did not hand over.
    pub(crate) fetch_failures: usize,
}

/// Ask a running connector what changed in a source since `request`'s cursor,
/// and fetch each new document. Blocks while the connector works.
pub(crate) fn read_connector_changes(
    client: &mut ConnectorClient<ConnectorRuntimeHandle>,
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
