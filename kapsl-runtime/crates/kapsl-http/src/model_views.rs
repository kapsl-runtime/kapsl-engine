//! The models of `GET /api/models` and `GET /api/models/{id}`, in the types
//! the reader routes write and a client reads: `kapsl list`, `kapsl show` and
//! `kapsl try` read these same types.
//!
//! Each model in both routes is its registry entry (`kapsl_core::ModelInfo`),
//! its metrics, `healthy`, and then a [`ModelServingView`], all at the top
//! level of one object. Only the last is here: both routes write it the same,
//! while the registry entry is `kapsl-core`'s and the metrics differ between
//! the two routes.
//!
//! A client still reads an engine that does not report a field: the field
//! reads as empty. The exceptions are a pack's `backend` and a replica's
//! `placement`, which every engine that reports the pack or the replica
//! writes. The defaults change nothing the routes write.

use serde::{Deserialize, Serialize};

/// What the runtime knows of a model besides its registry entry, its metrics
/// and its health: whether it is stopped and why, the package it came from,
/// the backend pack that serves it and where that backend runs. The last
/// fields of each model in both routes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelServingView {
    /// The idle unloader stopped this model; `reloads_on_request` says
    /// whether the next request loads it again.
    pub idle_unloaded: bool,
    pub reloads_on_request: bool,
    /// The model this one is stopped for, or is being drained for; the
    /// runtime loads it again when there is room. `null` for every other
    /// model.
    pub preempted_by: Option<u32>,
    /// The model is stopped for memory pressure on its device; the runtime
    /// loads it again when that is over.
    pub stopped_for_pressure: bool,
    /// Idle timeout that applies to this model, if any.
    pub idle_unload_seconds: Option<u64>,
    /// Why the model's last load failed, for example a startup model that
    /// did not fit. `null` once it has loaded.
    pub load_error: Option<String>,
    /// The package the model was loaded from; `null` when the runtime does
    /// not know it.
    pub package_path: Option<String>,
    /// The backend pack that serves the model; `null` for a model that is
    /// not loaded.
    pub backend_pack: Option<ServingPack>,
    /// Where the backend of this replica runs and where the replica is in
    /// its life; `null` for a model that is not loaded.
    pub replica: Option<ReplicaView>,
}

/// The backend pack that serves a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServingPack {
    /// The backend it serves, for example `llama-cpp` or `vllm`.
    pub backend: String,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub version: String,
    /// `native` for a pack that brings a library, `managed` for one that
    /// brings a program of its own.
    #[serde(default)]
    pub execution_mode: String,
}

/// One replica of a model: where its backend runs and where the replica is
/// in its life.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaView {
    /// Where its backend runs: `native`, `process` or `container`.
    pub placement: String,
    /// `starting`, `ready`, `restarting`, `idle`, `stopping`, `gone` or
    /// `failed`; empty from a runtime that does not report it.
    #[serde(default)]
    pub stage: String,
    /// Why it is restarting or failed; `null` in every other stage.
    #[serde(default)]
    pub reason: Option<String>,
    /// The ID of the process its backend runs in, while a `process`
    /// replica's backend runs; left out otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// The container its backend runs in, while a `container` replica's
    /// backend runs; left out otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<ContainerView>,
}

/// The container the backend of a replica runs in.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContainerView {
    /// The name the engine gave it.
    pub name: String,
    /// The ID Docker gave it.
    pub id: String,
    /// Its image, as the pack's manifest names it: by digest.
    pub image: String,
}

#[cfg(test)]
mod tests {
    use super::{ContainerView, ModelServingView, ReplicaView, ServingPack};

    fn in_a_container() -> ModelServingView {
        ModelServingView {
            idle_unloaded: false,
            reloads_on_request: false,
            preempted_by: None,
            stopped_for_pressure: false,
            idle_unload_seconds: Some(300),
            load_error: None,
            package_path: Some("/models/bge.aimod".to_string()),
            backend_pack: Some(ServingPack {
                backend: "transformers".to_string(),
                profile: "cu130-container".to_string(),
                version: "0.3.4".to_string(),
                execution_mode: "managed".to_string(),
            }),
            replica: Some(ReplicaView {
                placement: "container".to_string(),
                stage: "ready".to_string(),
                reason: None,
                pid: None,
                container: Some(ContainerView {
                    name: "kapsl-812-18f3a9c2b1d4e000-0".to_string(),
                    id: "4f1d2c3b4a59".to_string(),
                    image: "ghcr.io/kapsl-runtime/kapsl-backend@sha256:0123abcd".to_string(),
                }),
            }),
        }
    }

    fn replica(stage: &str, reason: Option<&str>, pid: Option<u32>) -> ReplicaView {
        ReplicaView {
            placement: "process".to_string(),
            stage: stage.to_string(),
            reason: reason.map(str::to_string),
            pid,
            container: None,
        }
    }

    #[test]
    fn a_client_reads_back_what_the_runtime_writes() {
        let in_a_process = ModelServingView {
            replica: Some(replica("ready", None, Some(4242))),
            ..ModelServingView::default()
        };
        let restarting = ModelServingView {
            replica: Some(replica(
                "restarting",
                Some("its adapter exited with status 1"),
                None,
            )),
            ..ModelServingView::default()
        };
        let stopped = ModelServingView {
            idle_unloaded: true,
            reloads_on_request: true,
            preempted_by: Some(5),
            stopped_for_pressure: true,
            load_error: Some("needs 5.30 GB, 1.09 GB free".to_string()),
            ..ModelServingView::default()
        };
        for written in [
            in_a_container(),
            in_a_process,
            restarting,
            stopped,
            ModelServingView::default(),
        ] {
            let json = serde_json::to_string(&written).unwrap();
            let read: ModelServingView = serde_json::from_str(&json).unwrap();
            assert_eq!(read, written, "{json}");
        }
    }

    #[test]
    fn a_replica_writes_its_reason_as_null_and_leaves_out_what_does_not_run() {
        assert_eq!(
            serde_json::to_value(replica("ready", None, None)).unwrap(),
            serde_json::json!({"placement": "process", "stage": "ready", "reason": null})
        );
    }

    #[test]
    fn what_a_runtime_does_not_report_reads_as_empty() {
        let read: ModelServingView = serde_json::from_value(serde_json::json!({
            "load_error": null,
            "backend_pack": {"backend": "llama-cpp"},
            "replica": {"placement": "container", "container": {"name": "kapsl-1-0"}}
        }))
        .unwrap();
        assert_eq!(
            read,
            ModelServingView {
                backend_pack: Some(ServingPack {
                    backend: "llama-cpp".to_string(),
                    profile: String::new(),
                    version: String::new(),
                    execution_mode: String::new(),
                }),
                replica: Some(ReplicaView {
                    placement: "container".to_string(),
                    stage: String::new(),
                    reason: None,
                    pid: None,
                    container: Some(ContainerView {
                        name: "kapsl-1-0".to_string(),
                        ..ContainerView::default()
                    }),
                }),
                ..ModelServingView::default()
            }
        );

        // An entry from a runtime that reports none of these fields; the
        // entry's other fields are not this view's and are skipped.
        let read: ModelServingView =
            serde_json::from_str(r#"{"id":3,"name":"qwen","healthy":true}"#).unwrap();
        assert_eq!(read, ModelServingView::default());
    }
}
