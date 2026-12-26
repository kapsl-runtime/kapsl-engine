//! What the runtime says about memory, in the types the routes write and a
//! client reads: the memory authority of `GET /api/system/stats`, and the
//! reply of `POST /api/models/start`, whose refusal names the memory a load
//! asked for and the models that hold it. `kapsl list`, `kapsl show` and
//! `kapsl add-model` read these same types.
//!
//! A client still reads an engine that does not report a field: the field
//! reads as empty. The exceptions are the `model_id` of a model's usage and
//! of a holder, and the `domain` of a domain's usage and of a request, which
//! every engine that reports one writes. The defaults change nothing the
//! routes write.

use serde::{Deserialize, Serialize};

/// The memory authority in `GET /api/system/stats`: what each workload holds
/// and what each memory domain has left.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryAuthorityView {
    /// Sum of live, workload-attributed rows. A row contributes the largest of
    /// reserved, committed, or observed bytes so accounting states are not
    /// double-counted while a backend transitions between them.
    pub model_bytes: usize,
    pub domain_used_bytes: usize,
    pub domain_budget_bytes: usize,
    pub domain_available_bytes: usize,
    pub foreign_pressure_active: bool,
    /// The workload that holds the most first.
    pub models: Vec<ModelMemoryUsage>,
    pub domains: Vec<MemoryDomainUsage>,
}

/// What one workload holds: a model, with its replicas rolled up under its
/// base model ID, the runtime's own overhead on a device, or a backend
/// admitted through the KV control socket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMemoryUsage {
    pub model_id: u32,
    /// `model`, `runtime` or `external_kv_participant`.
    #[serde(default)]
    pub owner_kind: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub replica_count: usize,
    #[serde(default)]
    pub planned_bytes: usize,
    #[serde(default)]
    pub reserved_bytes: usize,
    #[serde(default)]
    pub committed_bytes: usize,
    #[serde(default)]
    pub observed_bytes: usize,
    /// The largest of reserved, committed and observed bytes of each row it
    /// owns, summed.
    #[serde(default)]
    pub used_bytes: usize,
    /// Its share of the authority's `model_bytes`, in percent.
    #[serde(default)]
    pub percentage: f64,
}

/// One memory domain, such as `host` or `cuda:0`: its budget, what is
/// planned, reserved, committed and observed there, and what is left.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDomainUsage {
    pub domain: String,
    #[serde(default)]
    pub budget_bytes: usize,
    #[serde(default)]
    pub planned_bytes: usize,
    #[serde(default)]
    pub reserved_bytes: usize,
    #[serde(default)]
    pub committed_bytes: usize,
    #[serde(default)]
    pub observed_bytes: usize,
    #[serde(default)]
    pub used_bytes: usize,
    /// What a new allocation on this domain would actually be granted: the
    /// stricter of the authority's room and the CUDA device ledger's (which
    /// also charges idle pool backing).
    #[serde(default)]
    pub available_bytes: usize,
    /// The authority's own room, before the ledger gate. Equal to
    /// `available_bytes` except on CUDA devices with an idle pool backing.
    #[serde(default)]
    pub authority_available_bytes: usize,
}

/// The reply of `POST /api/models/start`, whatever its status. Each reply
/// writes some of the fields and leaves the others out:
///
/// - `202`, the load is queued: `message` and `model_id`.
/// - With `?wait=true`, `200`, the model is active: `message`, `model_id`
///   and `status` `active`.
/// - `409`, the load is refused: `error`, `model_id`, `status` `denied` and
///   a `reason`: `memory_admission`, with `requested` and `held_by`, or
///   `device_unavailable`, with `device_id`.
/// - `500`, the load failed: `error`, `model_id` and `status` `failed`.
/// - `400`, a request refused before anything is loaded: `error` alone.
///
/// The fields are declared in alphabetical order, and so are those of the
/// types in it. The route wrote these replies with `serde_json::json!`,
/// whose objects write their keys sorted, while a struct writes its fields
/// in the order they are declared: this order keeps the bytes the route
/// wrote.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StartModelReply {
    /// The CUDA device a `device_unavailable` load asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_id: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The models that hold the memory a `memory_admission` refusal needed,
    /// when releasing what the load may take did not make room. Written,
    /// empty, with every such refusal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_by: Option<Vec<MemoryHolderView>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<u32>,
    /// Why a `denied` load was refused: `memory_admission` or
    /// `device_unavailable`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The bytes a `memory_admission` refusal asked of each domain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested: Option<Vec<RequestedMemory>>,
    /// With `?wait=true`: `active`, `denied` or `failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

/// The bytes a refused load asked of one memory domain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestedMemory {
    #[serde(default)]
    pub bytes: usize,
    /// `host`, `cuda:0`, ...
    pub domain: String,
}

/// A loaded model that holds memory where a refused load is short.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryHolderView {
    /// A request runs or waits on it.
    #[serde(default)]
    pub busy: bool,
    /// What it holds on `domain`.
    #[serde(default)]
    pub bytes: usize,
    #[serde(default)]
    pub domain: String,
    pub model_id: u32,
    #[serde(default)]
    pub priority_weight: u32,
}

#[cfg(test)]
mod tests {
    use super::{
        MemoryAuthorityView, MemoryDomainUsage, MemoryHolderView, ModelMemoryUsage,
        RequestedMemory, StartModelReply,
    };

    fn authority() -> MemoryAuthorityView {
        MemoryAuthorityView {
            model_bytes: 980,
            domain_used_bytes: 1_000,
            domain_budget_bytes: 4_000,
            domain_available_bytes: 3_000,
            foreign_pressure_active: false,
            models: vec![ModelMemoryUsage {
                model_id: 1,
                owner_kind: "model".to_string(),
                name: "chat".to_string(),
                replica_count: 2,
                planned_bytes: 900,
                reserved_bytes: 980,
                committed_bytes: 970,
                observed_bytes: 0,
                used_bytes: 980,
                percentage: 100.0,
            }],
            domains: vec![MemoryDomainUsage {
                domain: "cuda:0".to_string(),
                budget_bytes: 4_000,
                planned_bytes: 900,
                reserved_bytes: 980,
                committed_bytes: 970,
                observed_bytes: 1_000,
                used_bytes: 1_000,
                available_bytes: 2_900,
                authority_available_bytes: 3_000,
            }],
        }
    }

    fn denied() -> StartModelReply {
        StartModelReply {
            error: Some("memory admission failed".to_string()),
            held_by: Some(vec![MemoryHolderView {
                busy: true,
                bytes: 9_000_000_000,
                domain: "cuda:0".to_string(),
                model_id: 2,
                priority_weight: 5,
            }]),
            model_id: Some(3),
            reason: Some("memory_admission".to_string()),
            requested: Some(vec![
                RequestedMemory {
                    bytes: 120_000_000,
                    domain: "host".to_string(),
                },
                RequestedMemory {
                    bytes: 5_300_000_000,
                    domain: "cuda:0".to_string(),
                },
            ]),
            status: Some("denied".to_string()),
            ..StartModelReply::default()
        }
    }

    #[test]
    fn a_client_reads_back_what_the_runtime_writes() {
        let json = serde_json::to_string(&authority()).unwrap();
        let read: MemoryAuthorityView = serde_json::from_str(&json).unwrap();
        assert_eq!(read, authority(), "{json}");

        let queued = StartModelReply {
            message: Some("Model load started".to_string()),
            model_id: Some(4),
            ..StartModelReply::default()
        };
        let unavailable = StartModelReply {
            device_id: Some(1),
            error: Some("the model requests CUDA device 1".to_string()),
            model_id: Some(2),
            reason: Some("device_unavailable".to_string()),
            status: Some("denied".to_string()),
            ..StartModelReply::default()
        };
        let held_by_none = StartModelReply {
            held_by: Some(Vec::new()),
            ..denied()
        };
        for written in [
            denied(),
            held_by_none,
            queued,
            unavailable,
            StartModelReply::default(),
        ] {
            let json = serde_json::to_string(&written).unwrap();
            let read: StartModelReply = serde_json::from_str(&json).unwrap();
            assert_eq!(read, written, "{json}");
        }
    }

    /// The bytes are the ones the routes wrote before these types were shared:
    /// the memory authority's fields in the order its structs declared them,
    /// the start reply's sorted, as `serde_json::json!` wrote them.
    #[test]
    fn each_view_writes_its_fields_in_the_order_the_route_did() {
        assert_eq!(
            serde_json::to_string(&authority()).unwrap(),
            concat!(
                r#"{"model_bytes":980,"domain_used_bytes":1000,"domain_budget_bytes":4000,"#,
                r#""domain_available_bytes":3000,"foreign_pressure_active":false,"#,
                r#""models":[{"model_id":1,"owner_kind":"model","name":"chat","replica_count":2,"#,
                r#""planned_bytes":900,"reserved_bytes":980,"committed_bytes":970,"#,
                r#""observed_bytes":0,"used_bytes":980,"percentage":100.0}],"#,
                r#""domains":[{"domain":"cuda:0","budget_bytes":4000,"planned_bytes":900,"#,
                r#""reserved_bytes":980,"committed_bytes":970,"observed_bytes":1000,"#,
                r#""used_bytes":1000,"available_bytes":2900,"authority_available_bytes":3000}]}"#,
            )
        );
        assert_eq!(
            serde_json::to_string(&denied()).unwrap(),
            concat!(
                r#"{"error":"memory admission failed","#,
                r#""held_by":[{"busy":true,"bytes":9000000000,"domain":"cuda:0","model_id":2,"priority_weight":5}],"#,
                r#""model_id":3,"reason":"memory_admission","#,
                r#""requested":[{"bytes":120000000,"domain":"host"},{"bytes":5300000000,"domain":"cuda:0"}],"#,
                r#""status":"denied"}"#,
            )
        );
        // An empty list is written, empty, and not left out.
        let held_by_none = StartModelReply {
            held_by: Some(Vec::new()),
            requested: Some(Vec::new()),
            ..denied()
        };
        assert_eq!(
            serde_json::to_string(&held_by_none).unwrap(),
            concat!(
                r#"{"error":"memory admission failed","held_by":[],"model_id":3,"#,
                r#""reason":"memory_admission","requested":[],"status":"denied"}"#,
            )
        );
        // What a reply does not set is left out, not `null`.
        assert_eq!(
            serde_json::to_string(&StartModelReply::default()).unwrap(),
            "{}"
        );
    }

    #[test]
    fn what_a_runtime_does_not_report_reads_as_empty() {
        let read: MemoryAuthorityView = serde_json::from_str(
            r#"{"models":[{"model_id":1,"used_bytes":5}],"domains":[{"domain":"host"}]}"#,
        )
        .unwrap();
        assert_eq!(
            read,
            MemoryAuthorityView {
                models: vec![ModelMemoryUsage {
                    model_id: 1,
                    owner_kind: String::new(),
                    name: String::new(),
                    replica_count: 0,
                    planned_bytes: 0,
                    reserved_bytes: 0,
                    committed_bytes: 0,
                    observed_bytes: 0,
                    used_bytes: 5,
                    percentage: 0.0,
                }],
                domains: vec![MemoryDomainUsage {
                    domain: "host".to_string(),
                    budget_bytes: 0,
                    planned_bytes: 0,
                    reserved_bytes: 0,
                    committed_bytes: 0,
                    observed_bytes: 0,
                    used_bytes: 0,
                    available_bytes: 0,
                    authority_available_bytes: 0,
                }],
                ..MemoryAuthorityView::default()
            }
        );
        let read: MemoryAuthorityView = serde_json::from_str("{}").unwrap();
        assert_eq!(read, MemoryAuthorityView::default());

        let read: StartModelReply = serde_json::from_str(
            r#"{"status":"denied","reason":"memory_admission",
                "requested":[{"domain":"cuda:0"}],"held_by":[{"model_id":2}]}"#,
        )
        .unwrap();
        assert_eq!(
            read,
            StartModelReply {
                held_by: Some(vec![MemoryHolderView {
                    busy: false,
                    bytes: 0,
                    domain: String::new(),
                    model_id: 2,
                    priority_weight: 0,
                }]),
                reason: Some("memory_admission".to_string()),
                requested: Some(vec![RequestedMemory {
                    bytes: 0,
                    domain: "cuda:0".to_string(),
                }]),
                status: Some("denied".to_string()),
                ..StartModelReply::default()
            }
        );
        // A status or reason no engine wrote before still reads.
        let read: StartModelReply =
            serde_json::from_str(r#"{"status":"paused","reason":"later","extra":1}"#).unwrap();
        assert_eq!(read.status.as_deref(), Some("paused"));
        assert_eq!(read.reason.as_deref(), Some("later"));
    }
}
