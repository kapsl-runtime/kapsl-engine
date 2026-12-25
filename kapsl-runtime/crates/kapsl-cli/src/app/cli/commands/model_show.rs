//! `kapsl show`: one model of a running runtime, all in one place: the model
//! and its package, the backend pack that serves it, where that backend runs,
//! its status, and the routes that call it.
//!
//! On a terminal the sections get a title and colour. Piped or redirected,
//! the same lines are plain text; `--json` prints the model's
//! `GET /api/models/{id}` response.

use super::guided::may_ask;
use super::model_choice::choose_listed_model;
use super::model_client::fetch_memory_view;
use super::model_list::{fetch_models, print_api_json, status_look, ListedModel};
use super::runtime_client::{api_error, ApiError, RuntimeClient, RuntimeConnectionArgs};
use crate::app::cli::format::format_memory;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::ApiRole;
use kapsl_terminal::{Output, Style};
use std::time::Duration;

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Show Options")]
pub(crate) struct ShowCommandArgs {
    /// Model to show: its name, `name:version`, or id (see `kapsl list`).
    /// Optional when only one model is loaded; otherwise an interactive
    /// session asks, unless --yes is given.
    #[arg(value_name = "MODEL")]
    pub(crate) model: Option<String>,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// Print the model's complete API response as JSON
    #[arg(long)]
    pub(crate) json: bool,

    /// HTTP request timeout (ms)
    #[arg(long, default_value_t = 30000, value_name = "MS")]
    pub(crate) timeout_ms: u64,

    /// Do not ask which model: with several loaded and none named, name them
    /// and stop, as in a pipe. Before the command, as in `kapsl --yes show`,
    /// it is this --yes.
    #[arg(short = 'y', long)]
    pub(crate) yes: bool,
}

pub(crate) fn execute_show_command(args: ShowCommandArgs) -> Result<(), DynError> {
    let timeout = Duration::from_millis(args.timeout_ms.max(1));
    let client = args.connection.client(ApiRole::Reader, timeout)?;
    let (_, models) = fetch_models(&client).map_err(api_error)?;
    let chosen = choose_listed_model(
        &models,
        client.base_url(),
        args.model.as_deref(),
        may_ask(args.yes),
        "show",
    )?;
    let body = fetch_model(&client, chosen.id).map_err(api_error)?;
    let model = parse_shown_model(&body).map_err(dyn_error_from_message)?;
    if args.json {
        return print_api_json(&body);
    }
    let memory = fetch_memory_view(&client)
        .and_then(|view| view.model_bytes.get(&model.id).copied())
        .filter(|bytes| *bytes > 0);
    let lines = show_lines(&model, memory, client.base_url(), &Output::for_stdout());
    for line in lines {
        println!("{line}");
    }
    Ok(())
}

/// `GET /api/models/{id}`: the response body.
fn fetch_model(client: &RuntimeClient, id: u32) -> Result<String, ApiError> {
    client
        .get(&format!("/api/models/{id}"))?
        .body_mut()
        .read_to_string()
        .map_err(|error| ApiError::InvalidResponse(format!("model {id}: {error}")))
}

/// The model in a `GET /api/models/{id}` response. A runtime that no longer
/// has the model answers with an error, which is the message here.
fn parse_shown_model(body: &str) -> Result<ListedModel, String> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| format!("The running engine returned invalid JSON: {error}"))?;
    if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
        return Err(format!("{error}."));
    }
    serde_json::from_value(value)
        .map_err(|error| format!("The running engine returned an unexpected model: {error}"))
}

/// One line of a section: what it is and its value.
struct Row {
    key: &'static str,
    value: String,
    style: Style,
}

impl Row {
    fn new(key: &'static str, value: impl Into<String>, style: Style) -> Self {
        Self {
            key,
            value: value.into(),
            style,
        }
    }

    fn plain(key: &'static str, value: impl Into<String>) -> Self {
        Self::new(key, value, Style::Plain)
    }

    /// `value`, or a dimmed `-` when there is nothing to show.
    fn or_dash(key: &'static str, value: &str) -> Self {
        if value.trim().is_empty() {
            Self::new(key, "-", Style::Dim)
        } else {
            Self::plain(key, value)
        }
    }
}

struct Section {
    heading: &'static str,
    rows: Vec<Row>,
}

/// What `kapsl show` prints for `model` of the runtime at `source`, one line
/// each. `memory` is the model's lease from the memory authority.
fn show_lines(
    model: &ListedModel,
    memory: Option<usize>,
    source: &str,
    look: &Output,
) -> Vec<String> {
    let a = &look.ansi;
    let sections = [
        model_section(model),
        pack_section(model),
        placement_section(model, memory),
        status_section(model, look.decorated),
        endpoints_section(model, source),
    ];
    let width = sections
        .iter()
        .flat_map(|section| &section.rows)
        .map(|row| row.key.len())
        .max()
        .unwrap_or(0);
    let indent = if look.decorated { "  " } else { "" };

    let mut lines = Vec::new();
    if look.decorated {
        lines.push(String::new());
        lines.push(format!(
            "  {}  {}",
            a.teal(&format!("▌ {}", model.name)),
            a.dim(source)
        ));
    }
    for (index, section) in sections.iter().enumerate() {
        if look.decorated || index > 0 {
            lines.push(String::new());
        }
        lines.push(format!("{indent}{}", a.bold(section.heading)));
        for row in &section.rows {
            let key = format!("{:<width$}", row.key);
            lines.push(format!(
                "{indent}  {}  {}",
                a.dim(&key),
                a.paint(row.style, &row.value)
            ));
        }
    }
    if look.decorated {
        lines.push(String::new());
    }
    lines
}

/// The model and its package.
fn model_section(model: &ListedModel) -> Section {
    let mut rows = vec![Row::plain("id", model.id.to_string())];
    if let Some(base) = model.base_model_id.filter(|base| *base != model.id) {
        rows.push(Row::plain("replica of", base.to_string()));
    }
    rows.push(Row::new("name", model.name.as_str(), Style::Bold));
    rows.push(Row::or_dash("version", &model.version));
    rows.push(Row::or_dash("format", model.format()));
    for (key, value) in [
        ("type", &model.model_type),
        ("task", &model.task),
        ("input", &model.preprocess),
    ] {
        if let Some(value) = value {
            rows.push(Row::plain(key, value.as_str()));
        }
    }
    if let Some(path) = &model.serving.package_path {
        rows.push(Row::plain("package", path.as_str()));
    }
    Section {
        heading: "Model",
        rows,
    }
}

/// The backend pack that serves the model; none while it is not loaded.
fn pack_section(model: &ListedModel) -> Section {
    let rows = match &model.serving.backend_pack {
        Some(pack) => vec![
            Row::or_dash("backend", &pack.backend),
            Row::or_dash("profile", &pack.profile),
            Row::or_dash("version", &pack.version),
            Row::or_dash(
                "kind",
                match pack.execution_mode.as_str() {
                    "native" => "library",
                    "managed" => "own program",
                    other => other,
                },
            ),
        ],
        None => vec![Row::or_dash("backend", "")],
    };
    Section {
        heading: "Backend pack",
        rows,
    }
}

/// Where the backend runs: the placement, the process or the container, the
/// device and the memory lease.
fn placement_section(model: &ListedModel, memory: Option<usize>) -> Section {
    let mut rows = vec![Row::or_dash("placement", model.placement())];
    if let Some(replica) = &model.serving.replica {
        if let Some(pid) = replica.pid {
            rows.push(Row::plain("pid", pid.to_string()));
        }
        if let Some(container) = &replica.container {
            let short_id: String = container.id.chars().take(12).collect();
            let named = match (container.name.is_empty(), short_id.is_empty()) {
                (false, false) => format!("{} ({short_id})", container.name),
                (false, true) => container.name.clone(),
                (true, _) => short_id,
            };
            rows.push(Row::or_dash("container", &named));
            rows.push(Row::or_dash("image", &container.image));
        }
    }
    rows.push(Row::or_dash("device", &model.device));
    rows.push(Row::or_dash(
        "memory",
        &memory.map(format_memory).unwrap_or_default(),
    ));
    Section {
        heading: "Where it runs",
        rows,
    }
}

/// Status and health, where the replica is in its life, and why a load
/// failed or a replica restarts.
fn status_section(model: &ListedModel, decorated: bool) -> Section {
    let status = model.display_status();
    let (marker, style) = status_look(&status);
    let status = if decorated {
        format!("{marker} {status}")
    } else {
        status.into_owned()
    };
    let mut rows = vec![
        Row::new("status", status, style),
        match model.healthy {
            Some(true) => Row::new("health", "healthy", Style::Green),
            Some(false) => Row::new("health", "unhealthy", Style::Red),
            None => Row::or_dash("health", ""),
        },
    ];
    if let Some(replica) = &model.serving.replica {
        if !replica.stage.is_empty() {
            rows.push(Row::plain("stage", replica.stage.as_str()));
        }
        if let Some(reason) = &replica.reason {
            rows.push(Row::new("reason", reason.as_str(), Style::Yellow));
        }
    }
    if let Some(error) = &model.serving.load_error {
        rows.push(Row::new("load error", error.as_str(), Style::Red));
    }
    Section {
        heading: "Status",
        rows,
    }
}

/// The routes that call the model: its inference route, and the
/// OpenAI-compatible one when its task has one.
fn endpoints_section(model: &ListedModel, source: &str) -> Section {
    let id = model.base_model_id.unwrap_or(model.id);
    let mut rows = vec![Row::plain(
        "infer",
        format!("POST {source}/api/models/{id}/infer"),
    )];
    if let Some(route) = openai_route(model) {
        rows.push(Row::plain(
            "openai",
            format!("POST {source}{route} (model \"{}\")", model.name),
        ));
    }
    Section {
        heading: "Endpoints",
        rows,
    }
}

/// The OpenAI-compatible route for the model's task, as the runtime serves
/// it: chat for `generate`, embeddings for `embed`, rerank for `rerank`. A
/// package without a task is read by its model type.
fn openai_route(model: &ListedModel) -> Option<&'static str> {
    let task = model.task.as_deref().map(str::to_ascii_lowercase);
    let model_type = model.model_type.as_deref().map(str::to_ascii_lowercase);
    match (task.as_deref(), model_type.as_deref()) {
        (Some("generate"), _) | (None, Some("causal-lm")) => Some("/v1/chat/completions"),
        (Some("embed"), _) | (None, Some("embedding")) => Some("/v1/embeddings"),
        (Some("rerank"), _) => Some("/v1/rerank"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_shown_model, show_lines, ShowCommandArgs};
    use crate::app::cli::commands::runtime_client::RuntimeConnectionArgs;
    use crate::app::cli::commands::test_support::strip_ansi;
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;
    use kapsl_terminal::Output;

    const SOURCE: &str = "http://127.0.0.1:9095";

    /// What `kapsl show` prints for the model in `body`, a
    /// `GET /api/models/{id}` response.
    fn shown(body: serde_json::Value, memory: Option<usize>, look: &Output) -> String {
        let model = parse_shown_model(&body.to_string()).expect("parse the model");
        let mut text = show_lines(&model, memory, SOURCE, look).join("\n");
        text.push('\n');
        text
    }

    /// A model page as the runtime answers it, with the metrics `kapsl show`
    /// does not print.
    fn page(fields: serde_json::Value) -> serde_json::Value {
        let mut page = serde_json::json!({
            "id": 3, "name": "qwen", "version": "1.0.0", "framework": "llm",
            "device": "cuda", "optimization_level": "all", "loaded_at": 1766620800,
            "model_path": "/var/lib/kapsl/extract/qwen/model", "status": "active",
            "replica_id": 0, "base_model_id": 3, "active_inferences": 0,
            "total_inferences": 12, "successful_inferences": 12, "failed_inferences": 0,
            "queue_depth": [0, 0], "memory_usage": 0, "healthy": true,
            "idle_unloaded": false, "reloads_on_request": false, "preempted_by": null,
            "stopped_for_pressure": false, "idle_unload_seconds": null,
            "load_error": null, "package_path": null, "backend_pack": null, "replica": null
        });
        for (key, value) in fields.as_object().unwrap() {
            page[key] = value.clone();
        }
        page
    }

    fn process_model() -> serde_json::Value {
        page(serde_json::json!({
            "format": "safetensors", "model_type": "causal-lm", "task": "generate",
            "package_path": "/models/qwen.aimod",
            "backend_pack": {"backend": "vllm", "profile": "cu130", "version": "0.3.4",
                             "execution_mode": "managed"},
            "replica": {"placement": "process", "stage": "ready", "reason": null, "pid": 4242}
        }))
    }

    #[test]
    fn a_process_model_shows_its_pid() {
        assert_eq!(
            shown(process_model(), Some(980_000_000), &Output::plain()),
            "Model\n\
             \x20 id         3\n\
             \x20 name       qwen\n\
             \x20 version    1.0.0\n\
             \x20 format     safetensors\n\
             \x20 type       causal-lm\n\
             \x20 task       generate\n\
             \x20 package    /models/qwen.aimod\n\
             \n\
             Backend pack\n\
             \x20 backend    vllm\n\
             \x20 profile    cu130\n\
             \x20 version    0.3.4\n\
             \x20 kind       own program\n\
             \n\
             Where it runs\n\
             \x20 placement  process\n\
             \x20 pid        4242\n\
             \x20 device     cuda\n\
             \x20 memory     0.98 GB\n\
             \n\
             Status\n\
             \x20 status     active\n\
             \x20 health     healthy\n\
             \x20 stage      ready\n\
             \n\
             Endpoints\n\
             \x20 infer      POST http://127.0.0.1:9095/api/models/3/infer\n\
             \x20 openai     POST http://127.0.0.1:9095/v1/chat/completions (model \"qwen\")\n"
        );
    }

    #[test]
    fn a_container_model_shows_its_container_and_image_on_a_terminal() {
        let model = page(serde_json::json!({
            "id": 5, "base_model_id": 5, "name": "bge-small", "format": "safetensors",
            "model_type": "embedding", "task": "embed",
            "backend_pack": {"backend": "transformers", "profile": "cu130-container",
                             "version": "0.3.4", "execution_mode": "managed"},
            "replica": {"placement": "container", "stage": "ready", "reason": null,
                        "container": {"name": "kapsl-812-18f3a9c2b1d4e000-0",
                                      "id": "4f1d2c3b4a5968778695a4b3c2d1e0f9a8b7c6d5e4f30211a0b9c8d7e6f5a4b3",
                                      "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:0123abcd"}}
        }));
        assert_eq!(
            shown(model, None, &Output::decorated(false)),
            "\n\
             \x20 ▌ bge-small  http://127.0.0.1:9095\n\
             \n\
             \x20 Model\n\
             \x20   id         5\n\
             \x20   name       bge-small\n\
             \x20   version    1.0.0\n\
             \x20   format     safetensors\n\
             \x20   type       embedding\n\
             \x20   task       embed\n\
             \n\
             \x20 Backend pack\n\
             \x20   backend    transformers\n\
             \x20   profile    cu130-container\n\
             \x20   version    0.3.4\n\
             \x20   kind       own program\n\
             \n\
             \x20 Where it runs\n\
             \x20   placement  container\n\
             \x20   container  kapsl-812-18f3a9c2b1d4e000-0 (4f1d2c3b4a59)\n\
             \x20   image      ghcr.io/kapsl-runtime/kapsl-backend@sha256:0123abcd\n\
             \x20   device     cuda\n\
             \x20   memory     -\n\
             \n\
             \x20 Status\n\
             \x20   status     ● active\n\
             \x20   health     healthy\n\
             \x20   stage      ready\n\
             \n\
             \x20 Endpoints\n\
             \x20   infer      POST http://127.0.0.1:9095/api/models/5/infer\n\
             \x20   openai     POST http://127.0.0.1:9095/v1/embeddings (model \"bge-small\")\n\
             \n"
        );
    }

    #[test]
    fn a_native_model_runs_in_the_engine_and_has_no_process_of_its_own() {
        let model = page(serde_json::json!({
            "format": "gguf", "model_type": "causal-lm", "device": "cpu",
            "backend_pack": {"backend": "llama-cpp", "profile": "cpu", "version": "0.3.4",
                             "execution_mode": "native"},
            "replica": {"placement": "native", "stage": "ready", "reason": null}
        }));
        let text = shown(model, Some(42_000_000), &Output::plain());
        assert!(
            text.contains(
                "Backend pack\n  backend    llama-cpp\n  profile    cpu\n  version    0.3.4\n  \
                 kind       library\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "Where it runs\n  placement  native\n  device     cpu\n  memory     42 MB\n"
            ),
            "{text}"
        );
        // A package without a task is a chat model by its model type.
        assert!(text.contains("/v1/chat/completions"), "{text}");
    }

    #[test]
    fn a_model_that_is_not_loaded_has_no_pack_and_runs_nowhere() {
        let model = page(serde_json::json!({
            "format": "onnx", "task": "classify", "status": "inactive",
            "package_path": "/models/emotion.aimod"
        }));
        let text = shown(model, None, &Output::plain());
        assert!(
            text.contains("  package    /models/emotion.aimod\n"),
            "{text}"
        );
        assert!(
            text.contains("Backend pack\n  backend    -\n\nWhere it runs\n  placement  -\n"),
            "{text}"
        );
        assert!(text.contains("  status     inactive\n"), "{text}");
        assert!(!text.contains("stage"), "{text}");
        // A classifier has its inference route and no OpenAI one.
        assert!(
            text.ends_with(
                "Endpoints\n  infer      POST http://127.0.0.1:9095/api/models/3/infer\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn a_failed_load_and_a_restarting_backend_say_why() {
        let failed = page(serde_json::json!({
            "status": "inactive", "load_error": "needs 5.30 GB, 1.09 GB free"
        }));
        let text = shown(failed, None, &Output::plain());
        assert!(text.contains("  status      failed\n"), "{text}");
        assert!(
            text.contains("  load error  needs 5.30 GB, 1.09 GB free\n"),
            "{text}"
        );

        let restarting = page(serde_json::json!({
            "healthy": false,
            "backend_pack": {"backend": "vllm", "profile": "cu130", "version": "0.3.4",
                             "execution_mode": "managed"},
            "replica": {"placement": "process", "stage": "restarting",
                        "reason": "its adapter exited with status 1"}
        }));
        let text = shown(restarting, None, &Output::plain());
        assert!(
            text.contains(
                "  health     unhealthy\n  stage      restarting\n  \
                 reason     its adapter exited with status 1\n"
            ),
            "{text}"
        );
        // No backend runs while it restarts, so it has no process to show.
        assert!(!text.contains("pid"), "{text}");
    }

    #[test]
    fn a_replica_names_its_model_and_is_called_through_it() {
        let replica = page(serde_json::json!({"id": 7, "replica_id": 1, "base_model_id": 3}));
        let text = shown(replica, None, &Output::plain());
        assert!(
            text.starts_with("Model\n  id          7\n  replica of  3\n"),
            "{text}"
        );
        assert!(text.contains("/api/models/3/infer"), "{text}");
    }

    #[test]
    fn colour_changes_no_text() {
        let coloured = shown(process_model(), None, &Output::decorated(true));
        assert!(coloured.contains("\x1b[32m● active\x1b[0m"), "{coloured}");
        assert_eq!(
            strip_ansi(&coloured),
            shown(process_model(), None, &Output::decorated(false))
        );
    }

    #[test]
    fn a_model_the_runtime_no_longer_has_is_an_error() {
        assert_eq!(
            parse_shown_model(r#"{"error":"Model 3 not found"}"#).unwrap_err(),
            "Model 3 not found."
        );
        assert!(parse_shown_model("not json").is_err());
    }

    fn parse(arguments: &[&str]) -> ShowCommandArgs {
        let mut argv = vec!["kapsl", "show"];
        argv.extend_from_slice(arguments);
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(KapslCommand::Show(args)) => args,
            other => panic!("not a show command: {other:?}"),
        }
    }

    #[test]
    fn show_takes_a_model_and_the_list_options() {
        let args = parse(&[
            "qwen:1.0.0",
            "--http-url",
            "http://engine.example:9195/",
            "--auth-token",
            "secret",
            "--timeout-ms",
            "2500",
            "--json",
        ]);
        assert_eq!(args.model.as_deref(), Some("qwen:1.0.0"));
        assert_eq!(
            args.connection.http_url.as_deref(),
            Some("http://engine.example:9195/")
        );
        assert_eq!(args.connection.auth_token.as_deref(), Some("secret"));
        assert_eq!(args.timeout_ms, 2500);
        assert!(args.json);
        assert!(!args.yes);
        for yes in ["--yes", "-y"] {
            assert!(parse(&[yes]).yes);
        }

        let defaults = parse(&[]);
        assert!(defaults.model.is_none());
        assert_eq!(
            defaults.connection,
            RuntimeConnectionArgs {
                http_port: 9095,
                http_host: "127.0.0.1".to_string(),
                http_url: None,
                auth_token: None,
            }
        );
        assert_eq!(defaults.timeout_ms, 30000);
        assert!(!defaults.json);
    }
}
