//! The /api/extensions routes over a connector the tests write: a shell
//! script that speaks the sidecar protocol.

use crate::extensions::build_extension_routes;
use crate::rag_service::RagService;
use crate::route_tests::local_request;
use kapsl_rag::extension::{ExtensionManager, ExtensionRegistry};
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::FsDocStore;
use std::collections::HashMap;
use std::sync::Arc;
use tempfile::TempDir;
use warp::http::StatusCode;

type Routes = warp::filters::BoxedFilter<(warp::reply::Response,)>;

/// The directories of one engine's extensions and RAG documents.
pub(super) struct Stores {
    root: TempDir,
}

impl Stores {
    pub(super) fn new() -> Self {
        Self {
            root: tempfile::tempdir().expect("temporary directory"),
        }
    }
}

pub(super) fn extension_routes(stores: &Stores) -> Routes {
    let root = stores.root.path();
    let docs = root.join("docs");
    std::fs::create_dir_all(&docs).expect("document directory");
    let rag = RagService::new(
        Arc::new(SqliteVectorStore::open(&root.join("vectors.sqlite3")).expect("vector store")),
        Arc::new(FsDocStore::new(&docs)),
    );
    let extensions = ExtensionManager::new(
        ExtensionRegistry::new(root.join("extensions")),
        root.join("config"),
    );
    build_extension_routes(
        Arc::new(extensions),
        Arc::new(tokio::sync::Mutex::new(HashMap::new())),
        rag,
    )
}

async fn post(routes: &Routes, path: &str, body: serde_json::Value) -> (StatusCode, String) {
    let reply = local_request()
        .method("POST")
        .path(path)
        .json(&body)
        .reply(routes)
        .await;
    let written = String::from_utf8(reply.body().to_vec()).expect("UTF-8 reply");
    (reply.status(), written)
}

#[tokio::test]
async fn an_install_names_what_to_install() {
    let stores = Stores::new();
    let routes = extension_routes(&stores);
    let missing = stores.root.path().join("missing");

    let (status, reply) = post(
        &routes,
        "/api/extensions/install",
        serde_json::json!({"path": " "}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        reply,
        r#"{"error":"Provide either `path` or `extension_id`"}"#
    );

    let (status, reply) = post(
        &routes,
        "/api/extensions/install",
        serde_json::json!({"path": missing.to_string_lossy()}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let refusal: serde_json::Value = serde_json::from_str(&reply).expect("JSON reply");
    assert_eq!(
        refusal,
        serde_json::json!({
            "error": format!("Extension path does not exist: {}", missing.display())
        })
    );
}

#[tokio::test]
async fn an_extension_that_is_not_installed_neither_launches_nor_syncs() {
    let stores = Stores::new();
    let routes = extension_routes(&stores);
    let workspace = serde_json::json!({"workspace_id": "team"});

    assert_eq!(
        post(&routes, "/api/extensions/absent/launch", workspace.clone()).await,
        (
            StatusCode::NOT_FOUND,
            r#"{"error":"Extension absent not found"}"#.to_string()
        )
    );
    assert_eq!(
        post(&routes, "/api/extensions/absent/sync", workspace).await,
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":"No connector config found for workspace `team`"}"#.to_string()
        )
    );
    assert_eq!(
        post(
            &routes,
            "/api/extensions/absent/sync",
            serde_json::json!({"workspace_id": "  "})
        )
        .await,
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":"workspace_id is required"}"#.to_string()
        )
    );
    let (status, _) = post(
        &routes,
        "/api/extensions/absent/uninstall",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// Connectors are executables, and a script only is one on Unix.
#[cfg(unix)]
mod connector {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    /// Held by every test that writes and starts a connector: a process
    /// forked while another test still has its script open for writing makes
    /// starting that script fail with "Text file busy".
    static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    const CONNECTOR: &str = r#"#!/bin/sh
here=$(dirname "$0")
ok() { printf '{"id":"%s","status":"Ok","result":%s}\n' "$id" "$1"; }
fail() { printf '{"id":"%s","status":"Err","result":{"message":"%s","code":null}}\n' "$id" "$1"; }
acl='{"allow_users":[],"allow_groups":[],"deny_users":[],"deny_groups":[]}'
delta() { printf '{"id":"%s","op":"%s","etag":null,"modified_at":%s,"metadata":{},"acl":%s}' "$1" "$2" "$3" "$acl"; }
document() { printf '{"type":"Document","value":{"id":"%s","content_type":"%s","bytes_b64":"%s","metadata":{},"acl":%s}}' "$1" "$2" "$3" "$acl"; }
while IFS= read -r line; do
  id=${line#*\"id\":\"}; id=${id%%\"*}
  method=${line#*\"method\":\"}; method=${method%%\"*}
  if [ -e "$here/hold-$method" ]; then
    : > "$here/holding"
    tries=0
    while [ ! -e "$here/release" ] && [ "$tries" -lt 60 ]; do
      tries=$((tries + 1)); sleep 0.05
    done
    if [ ! -e "$here/release" ]; then fail "no other request was answered meanwhile"; continue; fi
  fi
  case "$method" in
    ValidateConfig)
      case "$line" in
        *'"valid":false'*) fail "bad connector config" ;;
        *) ok '{"type":"Unit"}' ;;
      esac ;;
    ListSources) ok '{"type":"Sources","value":[{"id":"docs","name":"Docs","kind":"test","metadata":{}}]}' ;;
    Sync) ok "{\"type\":\"Deltas\",\"value\":[$(delta text upsert '"2026-01-02"'),$(delta image upsert '"2026-01-01"'),$(delta broken upsert null),$(delta gone delete null)]}" ;;
    FetchDocument)
      case "$line" in
        *'"document_id":"text"'*) ok "$(document text text/plain aGVsbG8gd29ybGQ=)" ;;
        *'"document_id":"image"'*) ok "$(document image image/png //4=)" ;;
        *) fail "document is broken" ;;
      esac ;;
    *) fail "unexpected method" ;;
  esac
done
"#;

    /// Install the connector as extension `connector.demo` of `stores`.
    fn install(stores: &Stores) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let extension = stores.root.path().join("extensions/connector.demo");
        std::fs::create_dir_all(&extension).expect("extension directory");
        std::fs::write(
            extension.join("rag-extension.toml"),
            "id = \"connector.demo\"\nname = \"Demo\"\nversion = \"1.0.0\"\nruntime = \"sidecar\"\ncapabilities = [\"sync\"]\nauth = [\"none\"]\npermissions = []\nentrypoint = \"connector\"\n",
        )
        .expect("manifest");
        let entrypoint = extension.join("connector");
        std::fs::write(&entrypoint, CONNECTOR).expect("connector");
        std::fs::set_permissions(&entrypoint, std::fs::Permissions::from_mode(0o755))
            .expect("executable connector");
        extension
    }

    async fn configure(routes: &Routes, config: serde_json::Value) {
        let (status, reply) = post(
            routes,
            "/api/extensions/connector.demo/config",
            serde_json::json!({"workspace_id": "team", "config": config}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
    }

    async fn call(routes: &Routes, action: &str) -> (StatusCode, String) {
        post(
            routes,
            &format!("/api/extensions/connector.demo/{action}"),
            serde_json::json!({"workspace_id": "team"}),
        )
        .await
    }

    #[tokio::test]
    async fn a_connector_launches_once_and_only_with_a_config_it_accepts() {
        let _one = ONE_AT_A_TIME.lock().await;
        let stores = Stores::new();
        install(&stores);
        let routes = extension_routes(&stores);
        let error =
            |status, message: &str| (status, serde_json::json!({ "error": message }).to_string());

        configure(&routes, serde_json::json!({"valid": false})).await;
        assert_eq!(
            call(&routes, "launch").await,
            error(StatusCode::BAD_REQUEST, "bad connector config")
        );
        // The connector that refused its config does not run.
        assert_eq!(
            call(&routes, "sync").await,
            error(
                StatusCode::CONFLICT,
                "Connector `connector.demo` is not running for workspace `team`"
            )
        );

        configure(&routes, serde_json::json!({"valid": true})).await;
        assert_eq!(
            call(&routes, "launch").await,
            (StatusCode::OK, r#"{"status":"ok"}"#.to_string())
        );
        assert_eq!(
            call(&routes, "launch").await,
            error(StatusCode::CONFLICT, "connector already running")
        );
    }

    #[tokio::test]
    async fn a_sync_counts_what_became_of_each_document() {
        let _one = ONE_AT_A_TIME.lock().await;
        let stores = Stores::new();
        install(&stores);
        let routes = extension_routes(&stores);
        configure(&routes, serde_json::json!({})).await;
        let (status, reply) = call(&routes, "launch").await;
        assert_eq!(status, StatusCode::OK, "{reply}");

        let (status, reply) = call(&routes, "sync").await;

        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(
            reply,
            serde_json::json!({
                "status": "ok",
                "workspace_id": "team",
                "extension_id": "connector.demo",
                "source_id": "docs",
                "tenant_id": "default",
                "deltas_total": 4,
                "upserted_docs": 1,
                "deleted_docs": 1,
                "skipped_docs": 1,
                "failed_docs": 1,
                "chunks_upserted": 1,
                "next_cursor": "2026-01-02",
            })
            .to_string()
        );
    }

    /// While the connector of `action` works, a worker answers another
    /// request.
    async fn leaves_the_workers_free(action: &'static str, method: &str) {
        let _one = ONE_AT_A_TIME.lock().await;
        let stores = Stores::new();
        let extension = install(&stores);
        let routes = extension_routes(&stores);
        configure(&routes, serde_json::json!({})).await;
        if action == "sync" {
            let (status, reply) = call(&routes, "launch").await;
            assert_eq!(status, StatusCode::OK, "{reply}");
        }
        std::fs::write(extension.join(format!("hold-{method}")), "").expect("hold the connector");

        let slow = tokio::spawn(async move { call(&routes, action).await });
        // This thread is no worker, so it may wait like this.
        let started = Instant::now();
        while !extension.join("holding").exists() {
            assert!(started.elapsed() < Duration::from_secs(10), "no {method}");
            std::thread::sleep(Duration::from_millis(10));
        }
        tokio::spawn(async {}).await.expect("a free worker");
        std::fs::write(extension.join("release"), "").expect("release the connector");

        let (status, reply) = slow.await.expect("slow request");
        assert_eq!(status, StatusCode::OK, "{reply}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_launch_leaves_the_workers_free() {
        leaves_the_workers_free("launch", "ValidateConfig").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_sync_leaves_the_workers_free() {
        leaves_the_workers_free("sync", "Sync").await;
    }

    /// Whether a file under `folder` holds `bytes`.
    fn is_stored(folder: &std::path::Path, bytes: &[u8]) -> bool {
        std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
            .any(|path| {
                is_stored(&path, bytes) || std::fs::read(&path).is_ok_and(|read| read == bytes)
            })
    }

    /// A sync goes on when its client goes away: what the connector hands
    /// over is stored.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_sync_ends_without_its_client() {
        let _one = ONE_AT_A_TIME.lock().await;
        let stores = Stores::new();
        let extension = install(&stores);
        let routes = extension_routes(&stores);
        configure(&routes, serde_json::json!({})).await;
        let (status, reply) = call(&routes, "launch").await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        std::fs::write(extension.join("hold-Sync"), "").expect("hold the connector");

        let request = tokio::spawn(async move { call(&routes, "sync").await });
        let started = Instant::now();
        while !extension.join("holding").exists() {
            assert!(started.elapsed() < Duration::from_secs(10), "no Sync");
            std::thread::sleep(Duration::from_millis(10));
        }
        request.abort();
        std::fs::write(extension.join("release"), "").expect("release the connector");
        let _ = request.await;

        let started = Instant::now();
        while !is_stored(stores.root.path(), b"hello world") {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "the document is not stored"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
