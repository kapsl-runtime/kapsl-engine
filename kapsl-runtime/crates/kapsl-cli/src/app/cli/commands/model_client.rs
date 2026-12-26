//! Client side of `kapsl add-model` and `kapsl remove-model`, and the HTTP and
//! memory-view helpers they share with `kapsl list`. Each command calls the
//! HTTP API of a running runtime.

use super::model_list::{parse_model_page, NoModel};
use super::runtime_client::{retry_after_seconds, Access, ApiError, RuntimeClient};
use crate::app::cli::format::format_memory;
use crate::app::cli::{AddModelCommandArgs, RemoveModelCommandArgs};
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::ApiRole;
use kapsl_http::memory_views::{MemoryAuthorityView, RequestedMemory, StartModelReply};
use kapsl_terminal::Ansi;
use std::collections::HashMap;
use std::time::Duration;

/// What the model commands read of `GET /api/system/stats`: its memory
/// authority, in the type the runtime writes it from. A runtime that reports
/// none gives no memory figures.
#[derive(Debug, Default, serde::Deserialize)]
struct StatsBody {
    #[serde(default)]
    memory_authority: Option<MemoryAuthorityView>,
}

#[derive(Debug, Default)]
pub(super) struct MemoryView {
    /// model_id -> bytes held, using the runtime's own rule: the largest of
    /// reserved, committed, observed and used.
    pub(super) model_bytes: HashMap<u32, usize>,
    /// domain name ("cuda:0", "host", ...) -> bytes still available
    pub(super) available: HashMap<String, usize>,
}

pub(super) fn parse_memory_view(body: &str) -> Option<MemoryView> {
    let stats: StatsBody = serde_json::from_str(body).ok()?;
    let authority = stats.memory_authority?;
    let mut view = MemoryView::default();
    for model in authority.models {
        let bytes = model
            .reserved_bytes
            .max(model.committed_bytes)
            .max(model.observed_bytes)
            .max(model.used_bytes);
        let entry = view.model_bytes.entry(model.model_id).or_insert(0);
        *entry = entry.saturating_add(bytes);
    }
    for domain in authority.domains {
        view.available.insert(domain.domain, domain.available_bytes);
    }
    Some(view)
}

/// Best effort: a missing or old stats endpoint just means no memory figures.
pub(super) fn fetch_memory_view(client: &RuntimeClient) -> Option<MemoryView> {
    let body = client
        .get("/api/system/stats")
        .ok()?
        .body_mut()
        .read_to_string()
        .ok()?;
    parse_memory_view(&body)
}

pub(super) fn is_host_memory_domain(domain: &str) -> bool {
    domain.starts_with("host")
}

pub(crate) fn execute_remove_model_command(args: RemoveModelCommandArgs) -> Result<(), DynError> {
    let timeout = Duration::from_millis(args.timeout_ms.max(1));
    let client = args.connection.client(ApiRole::Admin, timeout)?;
    client
        .post_empty(&format!("/api/models/{}/remove", args.model_id))
        .map_err(|error| {
            dyn_error_from_message(format!(
                "Failed to remove model {}: {}",
                args.model_id, error
            ))
        })?;

    let a = Ansi::new();
    eprintln!("  {}  Model {} removed", a.green("✓"), args.model_id);
    Ok(())
}

/// How one `add-model` request ended, as printed on its result line.
#[derive(Debug, PartialEq)]
enum AddModelResult {
    /// Admitted and active. `bytes` is its lease when the stats endpoint reports it.
    Granted { model_id: u32, bytes: Option<usize> },
    /// Queued only (`--no-wait`).
    Queued { model_id: u32 },
    /// Rejected by the memory authority. `free` is only set when the request
    /// really exceeds the domain's free memory; when a narrower budget (for
    /// example a per-class cap) blocked it, `free` is None so the line never
    /// reads "needs 0.27 GB, 0.48 GB free".
    /// `held_by` names the models that hold the memory there, when the
    /// runtime could not make room by releasing what the load may take.
    Denied {
        needed: Option<usize>,
        free: Option<usize>,
        domain: Option<String>,
        held_by: Vec<String>,
    },
    /// Any other failure, with a short reason.
    Failed { reason: String },
}

/// The models of `reply` that hold memory on `domain` (on any domain when
/// it is `None`), each once, worded for the result line.
fn holders_on(reply: &StartModelReply, domain: Option<&str>) -> Vec<String> {
    let mut seen = Vec::new();
    reply
        .held_by
        .iter()
        .flatten()
        .filter(|holder| domain.is_none_or(|domain| holder.domain == domain))
        .filter(|holder| {
            let new = !seen.contains(&holder.model_id);
            seen.push(holder.model_id);
            new
        })
        .map(|holder| {
            format!(
                "model {} (weight {}, {})",
                holder.model_id,
                holder.priority_weight,
                if holder.busy { "busy" } else { "idle" }
            )
        })
        .collect()
}

/// Picks the accelerator domain that actually blocked the load: the first
/// non-host domain where the request exceeds what is free, else the first
/// non-host domain, else whatever was requested.
fn denial_from_reply(reply: &StartModelReply, memory: Option<&MemoryView>) -> AddModelResult {
    let free_for = |domain: &str| memory.and_then(|view| view.available.get(domain).copied());
    let requested = reply.requested.as_deref().unwrap_or_default();
    let mut candidates: Vec<&RequestedMemory> = requested
        .iter()
        .filter(|r| !is_host_memory_domain(&r.domain))
        .collect();
    if candidates.is_empty() {
        candidates = requested.iter().collect();
    }
    let chosen = candidates
        .iter()
        .find(|r| free_for(&r.domain).is_some_and(|free| r.bytes > free))
        .or_else(|| candidates.first())
        .copied();
    match chosen {
        Some(r) => AddModelResult::Denied {
            needed: Some(r.bytes).filter(|bytes| *bytes > 0),
            free: free_for(&r.domain).filter(|free| r.bytes > *free),
            domain: Some(r.domain.clone()),
            held_by: holders_on(reply, Some(&r.domain)),
        },
        None => AddModelResult::Denied {
            needed: None,
            free: None,
            domain: None,
            held_by: holders_on(reply, None),
        },
    }
}

/// Maps a start reply (any status) onto a result. `memory` is a stats snapshot
/// taken after the reply, used for the granted lease or the free figure;
/// `retry_after_seconds` and `access` word any other failure.
fn add_model_result(
    status: u16,
    body: &str,
    memory: Option<&MemoryView>,
    retry_after_seconds: Option<u64>,
    access: Access,
) -> AddModelResult {
    let reply: StartModelReply = serde_json::from_str(body).unwrap_or_default();
    match (status, reply.status.as_deref()) {
        (200, Some("active")) => {
            let model_id = reply.model_id.unwrap_or_default();
            AddModelResult::Granted {
                model_id,
                bytes: memory.and_then(|view| view.model_bytes.get(&model_id).copied()),
            }
        }
        (409, _) if reply.reason.as_deref() == Some("memory_admission") => {
            denial_from_reply(&reply, memory)
        }
        (200..=299, _) => match reply.model_id {
            Some(model_id) => AddModelResult::Queued { model_id },
            None => AddModelResult::Failed {
                reason: "runtime returned no model id".to_string(),
            },
        },
        _ => AddModelResult::Failed {
            reason: ApiError::from_status(status, body, retry_after_seconds, access).to_string(),
        },
    }
}

/// Where a load stands, from one answer of `GET /api/models/{id}`.
#[derive(Debug, PartialEq)]
enum LoadStage {
    /// Still loading, or the answer said nothing: ask again.
    Pending,
    Active,
    Failed {
        reason: String,
    },
}

/// The one field of a model a wait for its load needs, so that an answer
/// without the others still ends the wait.
#[derive(serde::Deserialize)]
struct LoadStatus {
    #[serde(default)]
    status: String,
}

/// Where a load stands, from an answer of `GET /api/models/{id}` with HTTP
/// status `code`.
fn load_stage(code: u16, body: &str) -> LoadStage {
    let page = parse_model_page::<LoadStatus>(body);
    if code == 404 || matches!(page, Err(NoModel::Error(_))) {
        return LoadStage::Failed {
            reason: "not loaded; this runtime predates admission results, see its log".to_string(),
        };
    }
    match page {
        Ok(model) => match model.status.as_str() {
            // Empty: a runtime that does not report the status.
            "starting" | "loading" | "" => LoadStage::Pending,
            "active" => LoadStage::Active,
            other => LoadStage::Failed {
                reason: format!("status {}", other),
            },
        },
        // No model and no error, such as an answer cut short.
        Err(_) => LoadStage::Pending,
    }
}

/// Older runtimes ignore `?wait=true` and answer 202. Poll the model until it
/// settles so the result line still tells the truth (without denial details).
fn poll_until_settled(
    client: &RuntimeClient,
    model_id: u32,
    timeout: std::time::Duration,
) -> AddModelResult {
    let deadline = std::time::Instant::now() + timeout;
    let model_path = format!("/api/models/{model_id}");
    loop {
        if let Ok(mut response) = client.get_any_status(&model_path) {
            let code = response.status().as_u16();
            let body = response.body_mut().read_to_string().unwrap_or_default();
            match load_stage(code, &body) {
                LoadStage::Pending => {}
                LoadStage::Active => {
                    let bytes = fetch_memory_view(client)
                        .and_then(|view| view.model_bytes.get(&model_id).copied());
                    return AddModelResult::Granted { model_id, bytes };
                }
                LoadStage::Failed { reason } => return AddModelResult::Failed { reason },
            }
        }
        if std::time::Instant::now() >= deadline {
            return AddModelResult::Failed {
                reason: "timed out waiting for the load".to_string(),
            };
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

fn add_model_result_line(display: &str, result: &AddModelResult, a: &Ansi) -> String {
    match result {
        AddModelResult::Granted { model_id, bytes } => {
            let lease = bytes
                .filter(|b| *b > 0)
                .map(|b| format!(" · {}", format_memory(b)))
                .unwrap_or_default();
            format!(
                "  {}  {} {}  {}{}",
                a.green("✓"),
                display,
                a.dim(&format!("(id={})", model_id)),
                a.green("granted"),
                a.dim(&lease)
            )
        }
        AddModelResult::Queued { model_id } => format!(
            "  {}  {} {}  {}",
            a.green("✓"),
            display,
            a.dim(&format!("(id={})", model_id)),
            a.dim("load started")
        ),
        AddModelResult::Denied {
            needed,
            free,
            domain,
            held_by,
        } => {
            let place = domain.as_deref().filter(|d| !d.is_empty());
            let detail = match (needed, free) {
                (Some(n), Some(f)) => {
                    format!(" · needs {}, {} free", format_memory(*n), format_memory(*f))
                }
                (Some(n), None) => match place {
                    Some(d) => format!(" · needs {}, over the {} budget", format_memory(*n), d),
                    None => format!(" · needs {}", format_memory(*n)),
                },
                _ => String::new(),
            };
            // "free" lines name the GPU only when it isn't the default one.
            let on = match (free, place) {
                (Some(_), Some(d)) if d != "cuda:0" => format!(" on {}", d),
                _ => String::new(),
            };
            let holders = if held_by.is_empty() {
                String::new()
            } else {
                format!(" · held by {}", held_by.join(", "))
            };
            format!(
                "  {}  {}  {}{}",
                a.red("✗"),
                display,
                a.red("denied"),
                a.dim(&format!("{}{}{}", detail, on, holders))
            )
        }
        AddModelResult::Failed { reason } => {
            format!(
                "  {}  {}  {}",
                a.red("✗"),
                display,
                a.dim(&format!("({})", reason))
            )
        }
    }
}

pub(crate) fn execute_add_model_command(args: AddModelCommandArgs) -> Result<(), DynError> {
    if args.model.is_empty() {
        return Err(dyn_error_from_message(
            "At least one --model PATH is required.",
        ));
    }

    let timeout = Duration::from_millis(args.timeout_ms.max(1));
    let client = args.connection.client(ApiRole::Admin, timeout)?;
    let start_path = if args.no_wait {
        "/api/models/start"
    } else {
        "/api/models/start?wait=true"
    };

    let a = Ansi::new();
    let mut any_error = false;
    for model_path in &args.model {
        let display = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_else(|| model_path.to_str().unwrap_or("?"));

        let absolute_path = match model_path.canonicalize() {
            Ok(p) => p,
            Err(e) => {
                let result = AddModelResult::Failed {
                    reason: e.to_string(),
                };
                eprintln!("{}", add_model_result_line(display, &result, &a));
                any_error = true;
                continue;
            }
        };

        let payload = args.start_request(&absolute_path);
        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| dyn_error_from_message(format!("Failed to serialize request: {}", e)))?;

        // Status codes are results here (409 = denied), so every response
        // is read.
        let result = match client.post_json_any_status(start_path, &payload_str) {
            Ok(mut response) => {
                let status = response.status().as_u16();
                let retry_after = retry_after_seconds(&response);
                let body = response.body_mut().read_to_string().unwrap_or_default();
                let memory = fetch_memory_view(&client);
                let access = client.access();
                match add_model_result(status, &body, memory.as_ref(), retry_after, access) {
                    AddModelResult::Queued { model_id } if !args.no_wait => {
                        poll_until_settled(&client, model_id, timeout)
                    }
                    other => other,
                }
            }
            Err(error) => AddModelResult::Failed {
                reason: error.to_string(),
            },
        };
        if matches!(
            result,
            AddModelResult::Denied { .. } | AddModelResult::Failed { .. }
        ) {
            any_error = true;
        }
        eprintln!("{}", add_model_result_line(display, &result, &a));
    }

    if any_error {
        // The result lines already explain what happened; exit non-zero
        // without the error line main() would add after them.
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::cli::commands::runtime_client::RuntimeConnectionArgs;
    use crate::app::cli::commands::test_support::strip_ansi;
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;
    use kapsl_http::memory_views::{MemoryDomainUsage, MemoryHolderView, ModelMemoryUsage};

    /// The result of a start reply without Retry-After, to a call sent
    /// without a token.
    fn start_result(status: u16, body: &str, memory: Option<&MemoryView>) -> AddModelResult {
        let access = Access {
            required: ApiRole::Admin,
            token_sent: false,
        };
        add_model_result(status, body, memory, None, access)
    }

    #[test]
    fn remove_model_command_parses_id_and_runtime_options() {
        let cli = Cli::try_parse_from([
            "kapsl",
            "remove-model",
            "42",
            "--http-host",
            "engine.local",
            "--http-port",
            "9195",
            "--auth-token",
            "admin-secret",
            "--timeout-ms",
            "2500",
        ])
        .expect("parse remove-model command");

        assert!(matches!(
            cli.command,
            Some(KapslCommand::RemoveModel(RemoveModelCommandArgs {
                model_id: 42,
                connection: RuntimeConnectionArgs {
                    http_host,
                    http_port: 9195,
                    http_url: None,
                    auth_token: Some(token),
                },
                timeout_ms: 2500,
            })) if http_host == "engine.local" && token == "admin-secret"
        ));
    }

    #[test]
    fn remove_model_command_requires_an_id() {
        let error = Cli::try_parse_from(["kapsl", "remove-model"])
            .expect_err("model id should be required");

        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }

    const STATS: &str = r#"{"memory_authority":{"models":[
        {"model_id":1,"name":"chat","reserved_bytes":980000000,"committed_bytes":970000000,"observed_bytes":0,"used_bytes":975000000},
        {"model_id":2,"name":"summarizer","reserved_bytes":0,"committed_bytes":960000000,"observed_bytes":966000000,"used_bytes":0}],
        "domains":[{"domain":"host","available_bytes":50000000000},{"domain":"cuda:0","available_bytes":1090000000}]}}"#;

    #[test]
    fn memory_view_takes_the_largest_accounting_state() {
        let view = parse_memory_view(STATS).expect("parse stats");
        assert_eq!(view.model_bytes[&1], 980_000_000);
        assert_eq!(view.model_bytes[&2], 966_000_000);
        assert_eq!(view.available["cuda:0"], 1_090_000_000);
        assert!(parse_memory_view(r#"{"pressure_state":"normal"}"#).is_none());
    }

    /// What the model commands read of the memory authority is what the
    /// runtime writes: the authority in the type the stats route writes it
    /// from.
    #[test]
    fn the_memory_figures_read_back_as_the_runtime_writes_them() {
        let usage = |model_id: u32,
                     reserved_bytes: usize,
                     committed_bytes: usize,
                     observed_bytes: usize| ModelMemoryUsage {
            model_id,
            owner_kind: "model".to_string(),
            name: format!("model {model_id}"),
            replica_count: 1,
            planned_bytes: 0,
            reserved_bytes,
            committed_bytes,
            observed_bytes,
            used_bytes: reserved_bytes.max(committed_bytes).max(observed_bytes),
            percentage: 50.0,
        };
        let domain = |domain: &str, available_bytes: usize| MemoryDomainUsage {
            domain: domain.to_string(),
            budget_bytes: 24_000_000_000,
            planned_bytes: 0,
            reserved_bytes: 0,
            committed_bytes: 0,
            observed_bytes: 0,
            used_bytes: 0,
            available_bytes,
            authority_available_bytes: available_bytes,
        };
        let authority = MemoryAuthorityView {
            model_bytes: 1_946_000_000,
            models: vec![
                usage(1, 980_000_000, 970_000_000, 0),
                usage(2, 0, 960_000_000, 966_000_000),
            ],
            domains: vec![
                domain("host", 50_000_000_000),
                domain("cuda:0", 1_090_000_000),
            ],
            ..MemoryAuthorityView::default()
        };
        let stats = serde_json::json!({
            "pid": 4242,
            "pressure_state": "normal",
            "memory_authority": authority,
        });

        let view = parse_memory_view(&stats.to_string()).expect("parse stats");
        assert_eq!(view.model_bytes[&1], 980_000_000);
        assert_eq!(view.model_bytes[&2], 966_000_000);
        assert_eq!(view.available["host"], 50_000_000_000);
        assert_eq!(view.available["cuda:0"], 1_090_000_000);
    }

    /// What `kapsl add-model` reads of a start is what the runtime writes:
    /// the reply in the type the start route writes it from.
    #[test]
    fn a_start_reply_reads_back_as_the_runtime_writes_it() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let holder =
            |model_id: u32, priority_weight: u32, busy: bool, domain: &str| MemoryHolderView {
                busy,
                bytes: 9_000_000_000,
                domain: domain.to_string(),
                model_id,
                priority_weight,
            };
        let refusal = StartModelReply {
            error: Some("memory admission failed".to_string()),
            held_by: Some(vec![
                holder(2, 5, true, "cuda:0"),
                holder(4, 1, false, "cuda:1"),
            ]),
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
        };
        let written = |reply: &StartModelReply| serde_json::to_string(reply).unwrap();
        assert_eq!(
            start_result(409, &written(&refusal), Some(&view)),
            AddModelResult::Denied {
                needed: Some(5_300_000_000),
                free: Some(1_090_000_000),
                domain: Some("cuda:0".to_string()),
                held_by: vec!["model 2 (weight 5, busy)".to_string()],
            }
        );

        let active = StartModelReply {
            message: Some("Model loaded".to_string()),
            model_id: Some(2),
            status: Some("active".to_string()),
            ..StartModelReply::default()
        };
        assert_eq!(
            start_result(200, &written(&active), Some(&view)),
            AddModelResult::Granted {
                model_id: 2,
                bytes: Some(966_000_000)
            }
        );

        let queued = StartModelReply {
            message: Some("Model load started".to_string()),
            model_id: Some(4),
            ..StartModelReply::default()
        };
        assert_eq!(
            start_result(202, &written(&queued), None),
            AddModelResult::Queued { model_id: 4 }
        );
    }

    /// `kapsl add-model` reads the status of a model it waits for from the
    /// registry entry the runtime writes.
    #[test]
    fn a_waited_load_reads_its_stage_from_the_model_page() {
        let page = |status: kapsl_core::ModelStatus| {
            let mut model = kapsl_core::ModelInfo::new(
                3,
                "echo".to_string(),
                "1".to_string(),
                "onnx".to_string(),
                "cpu".to_string(),
                "all".to_string(),
                "/models/echo/model.onnx".to_string(),
            );
            model.status = status;
            let mut page = serde_json::to_value(&model).unwrap();
            page["healthy"] = serde_json::json!(true);
            page.to_string()
        };
        use kapsl_core::ModelStatus::{Active, Inactive, Loading, Starting};
        assert_eq!(load_stage(200, &page(Starting)), LoadStage::Pending);
        assert_eq!(load_stage(200, &page(Loading)), LoadStage::Pending);
        assert_eq!(load_stage(200, &page(Active)), LoadStage::Active);
        assert_eq!(
            load_stage(200, &page(Inactive)),
            LoadStage::Failed {
                reason: "status inactive".to_string()
            }
        );

        let gone = LoadStage::Failed {
            reason: "not loaded; this runtime predates admission results, see its log".to_string(),
        };
        assert_eq!(load_stage(200, r#"{"error":"Model 3 not found"}"#), gone);
        assert_eq!(load_stage(404, ""), gone);
        assert_eq!(load_stage(404, r#"{"error":"Model 3 not found"}"#), gone);
        // Any error ends the wait, whatever its type, and a status counts
        // without the model's id and name.
        assert_eq!(load_stage(200, r#"{"error":{"code":7}}"#), gone);
        assert_eq!(load_stage(200, r#"{"status":"active"}"#), LoadStage::Active);
        assert_eq!(
            load_stage(200, r#"{"status":"inactive"}"#),
            LoadStage::Failed {
                reason: "status inactive".to_string()
            }
        );
        // An answer cut short, and a model from a runtime that reports no
        // status, are asked for again.
        assert_eq!(load_stage(200, ""), LoadStage::Pending);
        assert_eq!(
            load_stage(200, r#"{"id":3,"name":"echo"}"#),
            LoadStage::Pending
        );
    }

    #[test]
    fn add_model_waits_by_default_with_room_for_large_loads() {
        let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "a.aimod"])
            .expect("parse add-model");
        assert!(matches!(
            cli.command,
            Some(KapslCommand::AddModel(AddModelCommandArgs {
                no_wait: false,
                timeout_ms: 600000,
                ..
            }))
        ));
        let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "a.aimod", "--no-wait"])
            .expect("parse add-model --no-wait");
        assert!(matches!(
            cli.command,
            Some(KapslCommand::AddModel(AddModelCommandArgs {
                no_wait: true,
                ..
            }))
        ));
    }

    #[test]
    fn waited_start_reports_the_granted_lease() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let result = start_result(
            200,
            r#"{"message":"Model loaded","model_id":2,"status":"active"}"#,
            Some(&view),
        );
        assert_eq!(
            result,
            AddModelResult::Granted {
                model_id: 2,
                bytes: Some(966_000_000)
            }
        );
        let line = strip_ansi(&add_model_result_line(
            "summarizer.aimod",
            &result,
            &Ansi::new(),
        ));
        assert_eq!(line, "  ✓  summarizer.aimod (id=2)  granted · 0.97 GB");
    }

    #[test]
    fn admission_denial_names_the_blocking_accelerator_domain() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let result = start_result(
            409,
            r#"{"error":"memory admission failed","model_id":3,"status":"denied","reason":"memory_admission",
                "requested":[{"domain":"host","bytes":120000000},{"domain":"cuda:0","bytes":5300000000}]}"#,
            Some(&view),
        );
        assert_eq!(
            result,
            AddModelResult::Denied {
                needed: Some(5_300_000_000),
                free: Some(1_090_000_000),
                domain: Some("cuda:0".to_string()),
                held_by: Vec::new(),
            }
        );
        let line = strip_ansi(&add_model_result_line(
            "assistant-7b.aimod",
            &result,
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  assistant-7b.aimod  denied · needs 5.30 GB, 1.09 GB free"
        );
    }

    #[test]
    fn admission_denial_names_the_models_that_hold_the_memory() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let result = start_result(
            409,
            r#"{"error":"memory admission failed","model_id":3,"status":"denied","reason":"memory_admission",
                "requested":[{"domain":"host","bytes":120000000},{"domain":"cuda:0","bytes":5300000000}],
                "held_by":[{"model_id":2,"priority_weight":5,"busy":true,"domain":"cuda:0","bytes":9000000000},
                           {"model_id":4,"priority_weight":1,"busy":false,"domain":"cuda:1","bytes":9000000000},
                           {"model_id":6,"priority_weight":7,"busy":false,"domain":"cuda:0","bytes":2000000000}]}"#,
            Some(&view),
        );
        // Only the models on the GPU that blocked the load are named.
        let line = strip_ansi(&add_model_result_line(
            "assistant-7b.aimod",
            &result,
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  assistant-7b.aimod  denied · needs 5.30 GB, 1.09 GB free \
             · held by model 2 (weight 5, busy), model 6 (weight 7, idle)"
        );
    }

    #[test]
    fn denial_on_another_gpu_says_which_one() {
        let result = AddModelResult::Denied {
            needed: Some(2_000_000_000),
            free: Some(500_000_000),
            domain: Some("cuda:1".to_string()),
            held_by: Vec::new(),
        };
        let line = strip_ansi(&add_model_result_line("big.aimod", &result, &Ansi::new()));
        assert!(line.ends_with("needs 2.00 GB, 0.50 GB free on cuda:1"));
    }

    #[test]
    fn unwaited_or_legacy_start_is_queued_and_other_errors_fail() {
        assert_eq!(
            start_result(
                202,
                r#"{"message":"Model load started","model_id":4}"#,
                None
            ),
            AddModelResult::Queued { model_id: 4 }
        );
        assert_eq!(
            start_result(400, r#"{"error":"Model path does not exist"}"#, None),
            AddModelResult::Failed {
                reason: "Model path does not exist".to_string()
            }
        );
        assert_eq!(
            start_result(500, "", None),
            AddModelResult::Failed {
                reason: "the runtime returned HTTP 500.".to_string()
            }
        );
    }

    #[test]
    fn a_refused_start_asks_for_an_admin_token() {
        let AddModelResult::Failed { reason } =
            start_result(401, r#"{"error":"Unauthorized"}"#, None)
        else {
            panic!("a 401 is a failure");
        };
        assert_eq!(
            reason,
            "the runtime requires an API token: pass an admin token with --auth-token or set \
             KAPSL_API_TOKEN_ADMIN."
        );
    }

    #[test]
    fn a_failed_start_keeps_the_retry_hint_and_the_sent_token() {
        let sent = Access {
            required: ApiRole::Admin,
            token_sent: true,
        };
        let reason = |status, body, retry_after| match add_model_result(
            status,
            body,
            None,
            retry_after,
            sent,
        ) {
            AddModelResult::Failed { reason } => reason,
            other => panic!("HTTP {status} is a failure, not {other:?}"),
        };
        assert_eq!(
            reason(503, r#"{"error":"The runtime is starting."}"#, Some(5)),
            "The runtime is starting. Try again in 5 s."
        );
        assert_eq!(
            reason(401, r#"{"error":"Unauthorized"}"#, None),
            "the runtime refused the API token: check --auth-token or KAPSL_API_TOKEN_ADMIN; \
             an admin token is needed."
        );
    }

    #[test]
    fn denial_under_a_narrower_budget_never_claims_enough_free_memory() {
        let view = parse_memory_view(STATS).expect("parse stats");
        // 0.30 GB requested, 1.09 GB free on cuda:0: a class budget blocked it.
        let result = start_result(
            409,
            r#"{"status":"denied","reason":"memory_admission","requested":[{"domain":"cuda:0","bytes":300000000}]}"#,
            Some(&view),
        );
        assert_eq!(
            result,
            AddModelResult::Denied {
                needed: Some(300_000_000),
                free: None,
                domain: Some("cuda:0".to_string()),
                held_by: Vec::new(),
            }
        );
        let line = strip_ansi(&add_model_result_line("small.aimod", &result, &Ansi::new()));
        assert_eq!(
            line,
            "  ✗  small.aimod  denied · needs 0.30 GB, over the cuda:0 budget"
        );
    }

    #[test]
    fn a_cuda_denial_reads_needs_the_request_and_the_free_bytes() {
        // The 409 body carries the bytes the load asked of cuda:0.
        let body = r#"{"status":"denied","reason":"memory_admission","requested":[{"domain":"cuda:0","bytes":1625423128}]}"#;
        let view = parse_memory_view(STATS).expect("parse stats");
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-0.aimod",
            &start_result(409, body, Some(&view)),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-0.aimod  denied · needs 1.63 GB, 1.09 GB free"
        );
        // A class budget narrower than the free bytes: no free figure, the budget is named.
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-0.aimod",
            &start_result(409, body, None),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-0.aimod  denied · needs 1.63 GB, over the cuda:0 budget"
        );
    }

    // `pool_floor_refusal` exists only in a build with the CUDA device pool.
    #[cfg(feature = "gpu-device-pool")]
    #[test]
    fn a_pool_floor_refusal_and_a_hidden_device_reach_the_cli_as_a_failure_reason() {
        // The pool refusal is a plain error, not a memory denial.
        let reason = kapsl_engine_core::runtime::memory::pool_floor_refusal(
            0,
            268_435_456,
            1_088_552_216,
            "the pool has admitted workloads",
        );
        let body =
            serde_json::json!({"error": reason, "model_id": 1, "status": "failed"}).to_string();
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-0.aimod",
            &start_result(500, &body, None),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-0.aimod  (automatic CUDA pool on device 0 is 268435456 bytes but the dynamic load requires at least 1088552216 bytes; the pool has admitted workloads and cannot be rematerialized)"
        );
        // A device this process cannot use: HTTP 409 with reason device_unavailable (not memory_admission).
        let error = kapsl_engine_core::runtime::config::DeviceUnavailable {
            device_id: 1,
            detail: "engine CUDA device 1 is not visible to this process; CUDA devices this process can use: [0] (set CUDA_VISIBLE_DEVICES to include it, or request one of those devices)".to_string(),
        }
        .to_string();
        let body = serde_json::json!({"error": error, "model_id": 2, "status": "denied", "reason": "device_unavailable", "device_id": 1}).to_string();
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-1.aimod",
            &start_result(409, &body, None),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-1.aimod  (the model requests CUDA device 1, which this process cannot use: engine CUDA device 1 is not visible to this process; CUDA devices this process can use: [0] (set CUDA_VISIBLE_DEVICES to include it, or request one of those devices))"
        );
    }
}
