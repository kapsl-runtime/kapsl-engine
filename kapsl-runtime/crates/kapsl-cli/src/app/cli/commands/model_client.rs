//! Client side of `kapsl add-model` and `kapsl remove-model`, and the HTTP and
//! memory-view helpers they share with `kapsl list`. Each command calls the
//! HTTP API of a running runtime.

use crate::app::cli::{AddModelCommandArgs, RemoveModelCommandArgs};
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_engine_core::http_client::format_remote_http_error;
use kapsl_terminal::Ansi;
use std::collections::HashMap;

pub(super) fn runtime_base_url(
    http_url: Option<&str>,
    http_host: &str,
    http_port: u16,
) -> Result<String, DynError> {
    if let Some(url) = http_url {
        let url = url.trim().trim_end_matches('/');
        if url.is_empty() {
            return Err(dyn_error_from_message("--http-url cannot be empty."));
        }
        return Ok(url.to_string());
    }

    let host = http_host.trim();
    if host.is_empty() {
        return Err(dyn_error_from_message("--http-host cannot be empty."));
    }
    Ok(format!("http://{}:{}", host, http_port))
}

pub(super) fn runtime_http_agent(timeout_ms: u64) -> ureq::Agent {
    let timeout = std::time::Duration::from_millis(timeout_ms.max(1));
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_per_call(Some(timeout))
        .build()
        .into()
}

fn remove_model_error_detail(model_id: u32, error: ureq::Error) -> String {
    match error {
        ureq::Error::StatusCode(401) | ureq::Error::StatusCode(403) => {
            "the running engine rejected the request; pass an admin token with --auth-token"
                .to_string()
        }
        ureq::Error::StatusCode(404) => format!("model {} was not found", model_id),
        ureq::Error::StatusCode(status) => {
            format!("the running engine returned HTTP {}", status)
        }
        other => other.to_string(),
    }
}

/// Memory-authority view from `GET /api/system/stats`, reduced to what the
/// model commands print. Every field is optional so older runtimes still parse.
#[derive(Debug, Default, serde::Deserialize)]
struct StatsBody {
    #[serde(default)]
    memory_authority: Option<AuthorityBody>,
}

#[derive(Debug, Default, serde::Deserialize)]
struct AuthorityBody {
    #[serde(default)]
    models: Vec<AuthorityModel>,
    #[serde(default)]
    domains: Vec<AuthorityDomain>,
}

#[derive(Debug, Default, serde::Deserialize)]
struct AuthorityModel {
    model_id: u32,
    #[serde(default)]
    reserved_bytes: usize,
    #[serde(default)]
    committed_bytes: usize,
    #[serde(default)]
    observed_bytes: usize,
    #[serde(default)]
    used_bytes: usize,
}

#[derive(Debug, Default, serde::Deserialize)]
struct AuthorityDomain {
    domain: String,
    #[serde(default)]
    available_bytes: usize,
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
pub(super) fn fetch_memory_view(
    agent: &ureq::Agent,
    base_url: &str,
    auth_token: Option<&str>,
) -> Option<MemoryView> {
    let mut request = agent
        .get(&format!("{}/api/system/stats", base_url))
        .header("Accept", "application/json");
    if let Some(token) = auth_token {
        request = request.header("Authorization", &format!("Bearer {}", token));
    }
    let mut response = request.call().ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body = response.body_mut().read_to_string().ok()?;
    parse_memory_view(&body)
}

/// Decimal units: 980_000_000 -> "0.98 GB", below 0.1 GB -> "42 MB".
pub(super) fn format_memory(bytes: usize) -> String {
    if bytes >= 100_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", (bytes as f64 / 1e6).round() as u64)
    }
}

pub(super) fn is_host_memory_domain(domain: &str) -> bool {
    domain.starts_with("host")
}

pub(crate) fn execute_remove_model_command(args: RemoveModelCommandArgs) -> Result<(), DynError> {
    let base_url = runtime_base_url(args.http_url.as_deref(), &args.http_host, args.http_port)?;
    let remove_url = format!("{}/api/models/{}/remove", base_url, args.model_id);
    let agent = runtime_http_agent(args.timeout_ms);
    let mut request = agent.post(&remove_url).header("Accept", "application/json");
    if let Some(token) = &args.auth_token {
        request = request.header("Authorization", &format!("Bearer {}", token));
    }

    request.send_empty().map_err(|error| {
        let detail = remove_model_error_detail(args.model_id, error);
        dyn_error_from_message(format!(
            "Failed to remove model {} from {}: {}",
            args.model_id, base_url, detail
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
    Denied {
        needed: Option<usize>,
        free: Option<usize>,
        domain: Option<String>,
    },
    /// Any other failure, with a short reason.
    Failed { reason: String },
}

#[derive(Debug, Default, serde::Deserialize)]
struct StartModelReply {
    #[serde(default)]
    model_id: Option<u32>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    requested: Vec<RequestedMemory>,
}

#[derive(Debug, Default, serde::Deserialize)]
struct RequestedMemory {
    domain: String,
    #[serde(default)]
    bytes: usize,
}

/// Picks the accelerator domain that actually blocked the load: the first
/// non-host domain where the request exceeds what is free, else the first
/// non-host domain, else whatever was requested.
fn denial_from_reply(reply: &StartModelReply, memory: Option<&MemoryView>) -> AddModelResult {
    let free_for = |domain: &str| memory.and_then(|view| view.available.get(domain).copied());
    let mut candidates: Vec<&RequestedMemory> = reply
        .requested
        .iter()
        .filter(|r| !is_host_memory_domain(&r.domain))
        .collect();
    if candidates.is_empty() {
        candidates = reply.requested.iter().collect();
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
        },
        None => AddModelResult::Denied {
            needed: None,
            free: None,
            domain: None,
        },
    }
}

/// Maps a start reply (any status) onto a result. `memory` is a stats snapshot
/// taken after the reply, used for the granted lease or the free figure.
fn add_model_result(status: u16, body: &str, memory: Option<&MemoryView>) -> AddModelResult {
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
            reason: reply
                .error
                .unwrap_or_else(|| format!("the running engine returned HTTP {}", status)),
        },
    }
}

/// Older runtimes ignore `?wait=true` and answer 202. Poll the model until it
/// settles so the result line still tells the truth (without denial details).
fn poll_until_settled(
    agent: &ureq::Agent,
    base_url: &str,
    auth_token: Option<&str>,
    model_id: u32,
    timeout: std::time::Duration,
) -> AddModelResult {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let mut request = agent
            .get(&format!("{}/api/models/{}", base_url, model_id))
            .header("Accept", "application/json");
        if let Some(token) = auth_token {
            request = request.header("Authorization", &format!("Bearer {}", token));
        }
        if let Ok(mut response) = request.call() {
            let code = response.status().as_u16();
            let body = response.body_mut().read_to_string().unwrap_or_default();
            let value: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
            if code == 404 || value.get("error").is_some() {
                return AddModelResult::Failed {
                    reason: "not loaded; this runtime predates admission results, see its log"
                        .to_string(),
                };
            }
            match value.get("status").and_then(|s| s.as_str()) {
                Some("starting") | Some("loading") | None => {}
                Some("active") => {
                    let bytes = fetch_memory_view(agent, base_url, auth_token)
                        .and_then(|view| view.model_bytes.get(&model_id).copied());
                    return AddModelResult::Granted { model_id, bytes };
                }
                Some(other) => {
                    return AddModelResult::Failed {
                        reason: format!("status {}", other),
                    }
                }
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
            format!(
                "  {}  {}  {}{}",
                a.red("✗"),
                display,
                a.red("denied"),
                a.dim(&format!("{}{}", detail, on))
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

    let base_url = runtime_base_url(args.http_url.as_deref(), &args.http_host, args.http_port)?;
    // Status codes are results here (409 = denied), so read every body.
    let timeout = std::time::Duration::from_millis(args.timeout_ms.max(1));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_per_call(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into();
    let start_url = if args.no_wait {
        format!("{}/api/models/start", base_url)
    } else {
        format!("{}/api/models/start?wait=true", base_url)
    };
    let token = args.auth_token.as_deref();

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

        let mut payload = serde_json::json!({
            "model_path": absolute_path.to_string_lossy(),
            "topology": args.topology,
            "tp_degree": args.tp_degree,
        });
        if let Some(seconds) = args.idle_unload_seconds {
            payload["idle_unload_seconds"] = seconds.into();
        }
        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| dyn_error_from_message(format!("Failed to serialize request: {}", e)))?;

        let mut request = agent
            .post(&start_url)
            .header("Content-Type", "application/json");
        if let Some(token) = token {
            request = request.header("Authorization", &format!("Bearer {}", token));
        }

        let result = match request.send(payload_str) {
            Ok(mut response) => {
                let status = response.status().as_u16();
                let body = response.body_mut().read_to_string().unwrap_or_default();
                let memory = fetch_memory_view(&agent, &base_url, token);
                match add_model_result(status, &body, memory.as_ref()) {
                    AddModelResult::Queued { model_id } if !args.no_wait => {
                        poll_until_settled(&agent, &base_url, token, model_id, timeout)
                    }
                    other => other,
                }
            }
            Err(e) => AddModelResult::Failed {
                reason: format_remote_http_error(e),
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
        // without the Debug-formatted error main() would print.
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;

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
                http_host,
                http_port: 9195,
                http_url: None,
                auth_token: Some(token),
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

    #[test]
    fn remove_model_errors_explain_not_found_and_admin_auth() {
        assert_eq!(
            remove_model_error_detail(42, ureq::Error::StatusCode(404)),
            "model 42 was not found"
        );
        assert!(remove_model_error_detail(42, ureq::Error::StatusCode(403)).contains("admin token"));
    }

    #[test]
    fn runtime_base_url_prefers_and_normalizes_full_url() {
        assert_eq!(
            runtime_base_url(Some("  http://engine.example:9195///  "), "ignored", 1)
                .expect("valid URL"),
            "http://engine.example:9195"
        );
        assert_eq!(
            runtime_base_url(None, "engine.local", 9195).expect("valid host"),
            "http://engine.local:9195"
        );
    }

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\u{1b}' {
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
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

    #[test]
    fn memory_is_formatted_in_decimal_units() {
        assert_eq!(format_memory(980_000_000), "0.98 GB");
        assert_eq!(format_memory(2_450_000_000), "2.45 GB");
        assert_eq!(format_memory(42_000_000), "42 MB");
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
        let result = add_model_result(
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
        let result = add_model_result(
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
                domain: Some("cuda:0".to_string())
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
    fn denial_on_another_gpu_says_which_one() {
        let result = AddModelResult::Denied {
            needed: Some(2_000_000_000),
            free: Some(500_000_000),
            domain: Some("cuda:1".to_string()),
        };
        let line = strip_ansi(&add_model_result_line("big.aimod", &result, &Ansi::new()));
        assert!(line.ends_with("needs 2.00 GB, 0.50 GB free on cuda:1"));
    }

    #[test]
    fn unwaited_or_legacy_start_is_queued_and_other_errors_fail() {
        assert_eq!(
            add_model_result(
                202,
                r#"{"message":"Model load started","model_id":4}"#,
                None
            ),
            AddModelResult::Queued { model_id: 4 }
        );
        assert_eq!(
            add_model_result(400, r#"{"error":"Model path does not exist"}"#, None),
            AddModelResult::Failed {
                reason: "Model path does not exist".to_string()
            }
        );
        assert_eq!(
            add_model_result(500, "", None),
            AddModelResult::Failed {
                reason: "the running engine returned HTTP 500".to_string()
            }
        );
    }

    #[test]
    fn denial_under_a_narrower_budget_never_claims_enough_free_memory() {
        let view = parse_memory_view(STATS).expect("parse stats");
        // 0.30 GB requested, 1.09 GB free on cuda:0: a class budget blocked it.
        let result = add_model_result(
            409,
            r#"{"status":"denied","reason":"memory_admission","requested":[{"domain":"cuda:0","bytes":300000000}]}"#,
            Some(&view),
        );
        assert_eq!(
            result,
            AddModelResult::Denied {
                needed: Some(300_000_000),
                free: None,
                domain: Some("cuda:0".to_string())
            }
        );
        let line = strip_ansi(&add_model_result_line("small.aimod", &result, &Ansi::new()));
        assert_eq!(
            line,
            "  ✗  small.aimod  denied · needs 0.30 GB, over the cuda:0 budget"
        );
    }

    #[test]
    fn an_onnx_peak_plan_denial_reads_needs_the_peak_and_the_free_bytes() {
        // ONNX on ORT's own arena is admitted at its peak plan: YOLOX-nano at 4 sessions is
        // 1,625,423,128 B, and the 409 body carries that figure as the cuda:0 request.
        let peak =
            kapsl_engine_core::runtime::model::load_plan::onnx_arena_peak_bytes(3_702_598, 4);
        assert_eq!(peak, 1_625_423_128);
        let body = format!(
            r#"{{"status":"denied","reason":"memory_admission","requested":[{{"domain":"cuda:0","bytes":{peak}}}]}}"#
        );
        let view = parse_memory_view(STATS).expect("parse stats");
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-0.aimod",
            &add_model_result(409, &body, Some(&view)),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-0.aimod  denied · needs 1.63 GB, 1.09 GB free"
        );
        // A class budget narrower than the free bytes: no free figure, the budget is named.
        let line = strip_ansi(&add_model_result_line(
            "yolox-nano-cuda-0.aimod",
            &add_model_result(409, &body, None),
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
        // Opt-in path: the pool refusal is a plain error, not a memory denial.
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
            &add_model_result(500, &body, None),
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
            &add_model_result(409, &body, None),
            &Ansi::new(),
        ));
        assert_eq!(
            line,
            "  ✗  yolox-nano-cuda-1.aimod  (the model requests CUDA device 1, which this process cannot use: engine CUDA device 1 is not visible to this process; CUDA devices this process can use: [0] (set CUDA_VISIBLE_DEVICES to include it, or request one of those devices))"
        );
    }
}
