//! `kapsl list`: the models loaded in a running runtime.
//!
//! The last two columns say which backend pack serves each model and where
//! that backend runs. On a terminal the table gets a title, coloured status
//! markers, the reason behind any failed load and a summary line. Piped or
//! redirected, it stays a bare table so scripts can read it; `--json` prints
//! the API response.

use super::model_client::{fetch_memory_view, is_host_memory_domain, MemoryView};
use super::runtime_client::{api_error, ApiError, RuntimeClient};
use crate::app::cli::format::format_memory;
use crate::app::cli::ListCommandArgs;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::ApiRole;
use kapsl_http::model_views::ModelServingView;
use kapsl_terminal::{Align, Cell, Output, Style, Table};
use std::borrow::Cow;
use std::time::Duration;

/// A model in `GET /api/models`, and in `GET /api/models/{id}`: what the
/// commands read of its registry entry and its health, and the serving
/// fields in the type the runtime writes them from.
///
/// The registry entry is `kapsl_core::ModelInfo`, which is read here field by
/// field, each with a default, so that an engine that does not report a field
/// or reports a status this command does not know still lists its models.
#[derive(Debug, serde::Deserialize, PartialEq, Eq)]
pub(super) struct ListedModel {
    pub(super) id: u32,
    pub(super) name: String,
    #[serde(default)]
    pub(super) version: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    framework: String,
    #[serde(default)]
    pub(super) device: String,
    #[serde(default)]
    pub(super) status: String,
    #[serde(default)]
    pub(super) healthy: Option<bool>,
    /// The entry this one is a replica of; equal to `id` for a primary.
    #[serde(default)]
    pub(super) base_model_id: Option<u32>,
    /// Capability class from the manifest: `causal-lm`, `embedding`,
    /// `seq-classifier`, `seq2seq` or `opaque`.
    #[serde(default)]
    pub(super) model_type: Option<String>,
    /// Serving operation from the manifest: `generate`, `embed`, `classify`,
    /// `rerank`, `detect`, `transcribe` or `forward`.
    #[serde(default)]
    pub(super) task: Option<String>,
    /// Input front-end the package asks for: `vision` or `audio`.
    #[serde(default)]
    pub(super) preprocess: Option<String>,
    /// Whether it is stopped and why, its package, the backend pack that
    /// serves it and where that backend runs.
    #[serde(flatten)]
    pub(super) serving: ModelServingView,
}

impl ListedModel {
    /// Status shown in the table: an idle-unloaded model, one stopped to
    /// make room, and one whose load failed are told apart from one that was
    /// stopped explicitly.
    pub(super) fn display_status(&self) -> Cow<'_, str> {
        let serving = &self.serving;
        if let Some(by_model) = serving.preempted_by {
            // Still loaded while its running requests finish.
            return Cow::Owned(if self.status == "inactive" {
                format!("preempted by {by_model}")
            } else {
                format!("draining for {by_model}")
            });
        }
        if serving.stopped_for_pressure {
            return Cow::Borrowed(if self.status == "inactive" {
                "preempted (pressure)"
            } else {
                "stopping (pressure)"
            });
        }
        Cow::Borrowed(match (serving.idle_unloaded, serving.reloads_on_request) {
            (true, true) => "idle (reloads)",
            (true, false) => "idle",
            (false, _) if self.failed_to_load() => "failed",
            (false, _) => self.status.as_str(),
        })
    }

    fn failed_to_load(&self) -> bool {
        self.status == "inactive" && self.serving.load_error.is_some()
    }

    /// `native`, `process` or `container`; empty when the model has no
    /// replica.
    pub(super) fn placement(&self) -> &str {
        self.serving
            .replica
            .as_ref()
            .map_or("", |replica| replica.placement.as_str())
    }

    /// `backend/profile` of the pack that serves the model; empty when it is
    /// not loaded.
    fn backend(&self) -> String {
        self.serving
            .backend_pack
            .as_ref()
            .map_or_else(String::new, |pack| {
                format!("{}/{}", pack.backend, pack.profile)
            })
    }

    /// The format column: `format`, or for a runtime that reports none, the
    /// legacy `framework`.
    pub(super) fn format(&self) -> &str {
        self.format.as_deref().unwrap_or(&self.framework)
    }
}

/// Marker and colour for a status, as `display_status` words it.
pub(super) fn status_look(status: &str) -> (&'static str, Style) {
    match status {
        "active" => ("●", Style::Green),
        "starting" | "loading" | "stopping" | "stopping (pressure)" => ("◐", Style::Yellow),
        draining if draining.starts_with("draining for ") => ("◐", Style::Yellow),
        preempted if preempted.starts_with("preempted ") => ("○", Style::Yellow),
        "idle" | "idle (reloads)" => ("○", Style::Teal),
        "failed" => ("✗", Style::Red),
        _ => ("○", Style::Dim),
    }
}

fn parse_listed_models(body: &str) -> Result<Vec<ListedModel>, ApiError> {
    serde_json::from_str(body)
        .map_err(|error| ApiError::InvalidResponse(format!("model list: {error}")))
}

/// Why an answer of `GET /api/models/{id}` holds no model.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum NoModel {
    /// The runtime's error: it answers with one when it no longer has the
    /// model.
    Error(String),
    /// Not JSON, or JSON that is no model; what is wrong with it.
    Invalid(String),
}

/// The model in an answer of `GET /api/models/{id}`, read as a `T`: all of
/// it as [`ListedModel`], or only the fields a caller needs.
pub(super) fn parse_model_page<T: serde::de::DeserializeOwned>(body: &str) -> Result<T, NoModel> {
    let value: serde_json::Value = serde_json::from_str(body).map_err(|error| {
        NoModel::Invalid(format!("The running engine returned invalid JSON: {error}"))
    })?;
    if let Some(error) = value.get("error") {
        // An error that is no text is shown as the JSON it is.
        let error = error
            .as_str()
            .map_or_else(|| error.to_string(), str::to_string);
        return Err(NoModel::Error(error));
    }
    serde_json::from_value(value).map_err(|error| {
        NoModel::Invalid(format!(
            "The running engine returned an unexpected model: {error}"
        ))
    })
}

/// A cell for an optional value: `-`, dimmed, when there is nothing to show.
fn value_cell(value: &str, style: Style) -> Cell {
    if value.trim().is_empty() {
        Cell::new("-", Style::Dim)
    } else {
        Cell::new(value, style)
    }
}

fn render_model_list(
    models: &[ListedModel],
    memory: &MemoryView,
    source: &str,
    look: &Output,
) -> String {
    let a = &look.ansi;
    let mut models: Vec<&ListedModel> = models.iter().collect();
    models.sort_by_key(|model| model.id);

    let mut output = String::new();
    if look.decorated {
        output.push_str(&format!(
            "\n  {}  {}\n\n",
            a.teal("▌ Models"),
            a.dim(source)
        ));
    }
    let indent = if look.decorated { "  " } else { "" };

    if models.is_empty() {
        output.push_str(indent);
        output.push_str(&a.dim("No models are loaded."));
        output.push('\n');
    } else {
        let mut table = Table::new([
            ("ID", Align::Left),
            ("NAME", Align::Left),
            ("VERSION", Align::Left),
            ("FORMAT", Align::Left),
            ("DEVICE", Align::Left),
            ("MEMORY", Align::Right),
            ("STATUS", Align::Left),
            ("HEALTH", Align::Left),
            ("BACKEND", Align::Left),
            ("PLACEMENT", Align::Left),
        ])
        .indent(indent)
        .header_style(Style::Dim);
        for model in &models {
            let status = model.display_status();
            let (marker, status_style) = status_look(&status);
            let status_text = if look.decorated {
                format!("{} {}", marker, status)
            } else {
                status.to_string()
            };
            let memory_text = memory
                .model_bytes
                .get(&model.id)
                .filter(|bytes| **bytes > 0)
                .map(|bytes| format_memory(*bytes))
                .unwrap_or_default();
            let health = match model.healthy {
                Some(true) => Cell::new("healthy", Style::Green),
                Some(false) => Cell::new("unhealthy", Style::Red),
                None => value_cell("", Style::Plain),
            };
            table.push_row([
                Cell::plain(model.id.to_string()),
                value_cell(&model.name, Style::Bold),
                value_cell(&model.version, Style::Plain),
                value_cell(model.format(), Style::Plain),
                value_cell(&model.device, Style::Plain),
                value_cell(&memory_text, Style::Plain),
                value_cell(&status_text, status_style),
                health,
                value_cell(&model.backend(), Style::Plain),
                value_cell(model.placement(), Style::Plain),
            ]);
        }
        output.push_str(&table.render(a));
    }

    if !look.decorated {
        return output;
    }
    let failures: Vec<String> = models
        .iter()
        .filter(|model| model.failed_to_load())
        .map(|model| {
            format!(
                "  {}  {} {}  {}\n",
                a.red("✗"),
                a.bold(&model.name),
                a.dim(&format!("(id={})", model.id)),
                a.dim(model.serving.load_error.as_deref().unwrap_or_default())
            )
        })
        .collect();
    if !failures.is_empty() {
        output.push('\n');
        output.push_str(&failures.concat());
    }
    let summary = summary_line(&models, memory);
    if !summary.is_empty() {
        output.push_str(&format!("\n  {}\n", a.dim(&summary)));
    }
    output.push('\n');
    output
}

/// `2 models · 1 active · 1.95 GB held · 1.09 GB free on cuda:0`. Memory
/// figures are left out when the runtime did not report them.
fn summary_line(models: &[&ListedModel], memory: &MemoryView) -> String {
    let mut parts = Vec::new();
    if !models.is_empty() {
        let count = models.len();
        parts.push(format!(
            "{} model{}",
            count,
            if count == 1 { "" } else { "s" }
        ));
        let active = models.iter().filter(|m| m.status == "active").count();
        parts.push(format!("{} active", active));
        let held: usize = models
            .iter()
            .filter_map(|model| memory.model_bytes.get(&model.id))
            .sum();
        if held > 0 {
            parts.push(format!("{} held", format_memory(held)));
        }
    }
    let mut accelerators: Vec<(&String, &usize)> = memory
        .available
        .iter()
        .filter(|(domain, _)| !is_host_memory_domain(domain))
        .collect();
    accelerators.sort();
    for (domain, free) in accelerators {
        parts.push(format!("{} free on {}", format_memory(*free), domain));
    }
    parts.join(" · ")
}

/// `GET /api/models`: the response body and the models in it.
pub(super) fn fetch_models(client: &RuntimeClient) -> Result<(String, Vec<ListedModel>), ApiError> {
    let body = client
        .get("/api/models")?
        .body_mut()
        .read_to_string()
        .map_err(|error| ApiError::InvalidResponse(format!("model list: {error}")))?;

    let models = parse_listed_models(&body)?;
    Ok((body, models))
}

/// Print an API response `body` as indented JSON, for `--json`.
pub(super) fn print_api_json(body: &str) -> Result<(), DynError> {
    let value: serde_json::Value = serde_json::from_str(body).map_err(|error| {
        dyn_error_from_message(format!(
            "The running engine returned invalid JSON: {}",
            error
        ))
    })?;
    println!(
        "{}",
        serde_json::to_string_pretty(&value).map_err(|error| {
            dyn_error_from_message(format!("Failed to format the response: {}", error))
        })?
    );
    Ok(())
}

pub(crate) fn execute_list_command(args: ListCommandArgs) -> Result<(), DynError> {
    let timeout = Duration::from_millis(args.timeout_ms.max(1));
    let client = args.connection.client(ApiRole::Reader, timeout)?;
    let (body, models) = fetch_models(&client).map_err(api_error)?;
    if args.json {
        print_api_json(&body)?;
    } else {
        let memory = fetch_memory_view(&client).unwrap_or_default();
        print!(
            "{}",
            render_model_list(&models, &memory, client.base_url(), &Output::for_stdout())
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_listed_models, render_model_list, status_look, ListedModel};
    use crate::app::cli::commands::model_client::{parse_memory_view, MemoryView};
    use crate::app::cli::commands::runtime_client::RuntimeConnectionArgs;
    use crate::app::cli::commands::test_support::strip_ansi;
    use crate::app::cli::{Cli, KapslCommand, ListCommandArgs};
    use clap::Parser;
    use kapsl_http::model_views::{ContainerView, ModelServingView, ReplicaView, ServingPack};
    use kapsl_terminal::Output;

    fn listed_model(id: u32, name: &str) -> ListedModel {
        ListedModel {
            id,
            name: name.to_string(),
            version: "1.0.0".to_string(),
            format: Some("gguf".to_string()),
            framework: "llm".to_string(),
            device: "CUDA".to_string(),
            status: "active".to_string(),
            healthy: Some(true),
            base_model_id: Some(id),
            model_type: Some("causal-lm".to_string()),
            task: Some("generate".to_string()),
            preprocess: None,
            serving: ModelServingView {
                backend_pack: Some(ServingPack {
                    backend: "llama-cpp".to_string(),
                    profile: "cuda12".to_string(),
                    version: "0.3.4".to_string(),
                    execution_mode: "native".to_string(),
                }),
                replica: Some(ReplicaView {
                    placement: "native".to_string(),
                    stage: "ready".to_string(),
                    reason: None,
                    pid: None,
                    container: None,
                }),
                ..ModelServingView::default()
            },
        }
    }

    /// What a pipe or a file gets: no title, no colour, no summary.
    fn plain() -> Output {
        Output::plain()
    }

    /// What a terminal gets, with colour switched off so the text can be compared.
    fn terminal() -> Output {
        Output::decorated(false)
    }

    const SOURCE: &str = "http://127.0.0.1:9095";

    const STATS: &str = r#"{"memory_authority":{"models":[
        {"model_id":1,"name":"chat","reserved_bytes":980000000,"committed_bytes":970000000,"observed_bytes":0,"used_bytes":975000000},
        {"model_id":2,"name":"summarizer","reserved_bytes":0,"committed_bytes":960000000,"observed_bytes":966000000,"used_bytes":0}],
        "domains":[{"domain":"host","available_bytes":50000000000},{"domain":"cuda:0","available_bytes":1090000000}]}}"#;

    #[test]
    fn list_command_parses_runtime_connection_options() {
        let cli = Cli::try_parse_from([
            "kapsl",
            "list",
            "--http-url",
            "http://engine.example:9195/",
            "--auth-token",
            "secret",
            "--timeout-ms",
            "2500",
            "--json",
        ])
        .expect("parse list command");

        assert!(matches!(
            cli.command,
            Some(KapslCommand::List(ListCommandArgs {
                connection: RuntimeConnectionArgs {
                    http_url: Some(url),
                    auth_token: Some(token),
                    ..
                },
                timeout_ms: 2500,
                json: true,
                ..
            })) if url == "http://engine.example:9195/" && token == "secret"
        ));
    }

    #[test]
    fn list_command_uses_local_engine_defaults() {
        let cli = Cli::try_parse_from(["kapsl", "list"]).expect("parse list command");

        assert!(matches!(
            cli.command,
            Some(KapslCommand::List(ListCommandArgs {
                connection: RuntimeConnectionArgs {
                    http_host,
                    http_port: 9095,
                    http_url: None,
                    auth_token: None,
                },
                timeout_ms: 30000,
                json: false,
            })) if http_host == "127.0.0.1"
        ));
    }

    #[test]
    fn parses_model_list_and_ignores_additional_metrics() {
        let models = parse_listed_models(
            r#"[{"id":7,"name":"qwen","version":"2","format":"gguf","framework":"llm","device":"CUDA","status":"active","healthy":true,"active_inferences":3}]"#,
        )
        .expect("parse model list");

        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, 7);
        assert_eq!(models[0].name, "qwen");
        assert_eq!(models[0].healthy, Some(true));
        assert_eq!(models[0].serving, ModelServingView::default());
    }

    /// What `kapsl list` reads of a model is what the runtime writes of it:
    /// its registry entry, its health and its serving fields, at the top
    /// level of one object as both model routes write them.
    #[test]
    fn a_model_reads_back_as_the_runtime_writes_it() {
        let registry_entry = kapsl_core::ModelInfo::new_replica(
            7,
            1,
            3,
            "bge".to_string(),
            "2".to_string(),
            "transformers".to_string(),
            "cuda".to_string(),
            "all".to_string(),
            "/var/lib/kapsl/extract/bge/model".to_string(),
        )
        .with_model_axes(
            Some("safetensors".to_string()),
            Some("embedding".to_string()),
            Some("embed".to_string()),
            None,
        );
        let serving = ModelServingView {
            idle_unload_seconds: Some(300),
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
            ..ModelServingView::default()
        };
        let mut entry = serde_json::to_value(&registry_entry).unwrap();
        entry["active_inferences"] = serde_json::json!(2);
        entry["healthy"] = serde_json::json!(true);
        for (key, value) in serde_json::to_value(&serving).unwrap().as_object().unwrap() {
            entry[key] = value.clone();
        }

        let models =
            parse_listed_models(&serde_json::json!([entry]).to_string()).expect("parse model list");
        assert_eq!(
            models,
            [ListedModel {
                id: 7,
                name: "bge".to_string(),
                version: "2".to_string(),
                format: Some("safetensors".to_string()),
                framework: "transformers".to_string(),
                device: "cuda".to_string(),
                status: "active".to_string(),
                healthy: Some(true),
                base_model_id: Some(3),
                model_type: Some("embedding".to_string()),
                task: Some("embed".to_string()),
                preprocess: None,
                serving,
            }]
        );
    }

    #[test]
    fn model_table_is_sorted_and_uses_framework_as_legacy_format() {
        let mut second = listed_model(9, "vision");
        second.format = None;
        second.framework = "onnx".to_string();
        second.healthy = Some(false);
        let first = listed_model(2, "qwen");

        let output = render_model_list(&[second, first], &MemoryView::default(), SOURCE, &plain());
        let lines: Vec<&str> = output.lines().collect();

        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("ID") && lines[0].contains("HEALTH"));
        assert!(lines[1].starts_with('2') && lines[1].contains("gguf"));
        assert!(lines[2].starts_with('9') && lines[2].contains("onnx"));
        assert!(lines[0].ends_with("BACKEND           PLACEMENT"));
        assert!(lines[2].ends_with("unhealthy  llama-cpp/cuda12  native"));
    }

    #[test]
    fn model_table_tells_idle_unloaded_models_from_stopped_ones() {
        let models = parse_listed_models(
            r#"[{"id":1,"name":"stopped","status":"inactive"},
                {"id":2,"name":"parked","status":"inactive","idle_unloaded":true},
                {"id":3,"name":"sleeping","status":"inactive","idle_unloaded":true,"reloads_on_request":true}]"#,
        )
        .expect("parse model list");

        let output = render_model_list(&models, &MemoryView::default(), SOURCE, &plain());
        let status = |line: usize| status_cell(&output, line);
        assert_eq!(status(1), "inactive");
        assert_eq!(status(2), "idle");
        assert_eq!(status(3), "idle (reloads)");
    }

    #[test]
    fn model_table_names_the_model_a_preempted_one_is_stopped_for() {
        let models = parse_listed_models(
            r#"[{"id":1,"name":"stopped","status":"inactive"},
                {"id":2,"name":"preempted","status":"inactive","preempted_by":5},
                {"id":3,"name":"draining","status":"active","preempted_by":5},
                {"id":5,"name":"heavy","status":"starting","preempted_by":null},
                {"id":6,"name":"squeezed","status":"inactive","stopped_for_pressure":true}]"#,
        )
        .expect("parse model list");

        let output = render_model_list(&models, &MemoryView::default(), SOURCE, &plain());
        assert_eq!(status_cell(&output, 1), "inactive");
        assert_eq!(status_cell(&output, 2), "preempted by 5");
        assert_eq!(status_cell(&output, 3), "draining for 5");
        assert_eq!(status_cell(&output, 4), "starting");
        assert_eq!(status_cell(&output, 5), "preempted (pressure)");
        assert_eq!(status_look("preempted by 5").0, "○");
        assert_eq!(status_look("draining for 5").0, "◐");
        assert_eq!(status_look("preempted (pressure)").0, "○");
        assert_eq!(status_look("stopping (pressure)").0, "◐");
    }

    #[test]
    fn model_table_tells_a_failed_load_from_a_stopped_model() {
        let models = parse_listed_models(
            r#"[{"id":1,"name":"stopped","status":"inactive"},
                {"id":2,"name":"too-big","status":"inactive","load_error":"memory admission failed"},
                {"id":3,"name":"retrying","status":"loading","load_error":"memory admission failed"}]"#,
        )
        .expect("parse model list");

        let output = render_model_list(&models, &MemoryView::default(), SOURCE, &plain());
        assert_eq!(status_cell(&output, 1), "inactive");
        assert_eq!(status_cell(&output, 2), "failed");
        // A model loading again is shown as loading, not as its last failure.
        assert_eq!(status_cell(&output, 3), "loading");
    }

    #[test]
    fn model_table_says_which_backend_serves_each_model_and_where_it_runs() {
        let models = parse_listed_models(
            r#"[{"id":1,"name":"gguf","status":"active",
                 "backend_pack":{"backend":"llama-cpp","profile":"cpu","version":"0.3.4","execution_mode":"native"},
                 "replica":{"placement":"native","stage":"ready","reason":null}},
                {"id":2,"name":"vllm","status":"active",
                 "backend_pack":{"backend":"vllm","profile":"cu130","version":"0.3.4","execution_mode":"managed"},
                 "replica":{"placement":"process","stage":"ready","reason":null,"pid":4242}},
                {"id":3,"name":"stopped","status":"inactive","backend_pack":null,"replica":null},
                {"id":4,"name":"older-runtime","status":"active"}]"#,
        )
        .expect("parse model list");

        let output = render_model_list(&models, &MemoryView::default(), SOURCE, &plain());
        // The BACKEND and PLACEMENT cells of one line.
        let last_two = |line: usize| {
            let cells: Vec<&str> = output
                .lines()
                .nth(line)
                .unwrap()
                .split("  ")
                .map(str::trim)
                .filter(|cell| !cell.is_empty())
                .collect();
            (cells[cells.len() - 2], cells[cells.len() - 1])
        };
        assert_eq!(last_two(0), ("BACKEND", "PLACEMENT"));
        assert_eq!(last_two(1), ("llama-cpp/cpu", "native"));
        assert_eq!(last_two(2), ("vllm/cu130", "process"));
        assert_eq!(last_two(3), ("-", "-"));
        assert_eq!(last_two(4), ("-", "-"));
    }

    /// The STATUS cell of one line of a plain table.
    fn status_cell(output: &str, line: usize) -> String {
        output
            .lines()
            .nth(line)
            .unwrap()
            .split("  ")
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .nth(6)
            .unwrap()
            .to_string()
    }

    #[test]
    fn empty_model_table_has_a_clear_message() {
        assert_eq!(
            render_model_list(&[], &MemoryView::default(), SOURCE, &plain()),
            "No models are loaded.\n"
        );
    }

    #[test]
    fn model_table_shows_memory_per_model() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let output = render_model_list(
            &[listed_model(1, "chat"), listed_model(3, "no-lease")],
            &view,
            SOURCE,
            &plain(),
        );
        let lines: Vec<&str> = output.lines().collect();
        assert!(lines[0].contains("MEMORY"));
        assert!(lines[1].contains("0.98 GB"));
        assert!(lines[2].contains(" - "));
    }

    #[test]
    fn a_pipe_gets_the_bare_table() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let output = render_model_list(&[listed_model(1, "chat")], &view, SOURCE, &plain());
        assert_eq!(
            output,
            "ID  NAME  VERSION  FORMAT  DEVICE   MEMORY  STATUS  HEALTH   BACKEND           PLACEMENT\n\
             1   chat  1.0.0    gguf    CUDA    0.98 GB  active  healthy  llama-cpp/cuda12  native\n"
        );
    }

    #[test]
    fn a_terminal_gets_a_title_markers_failures_and_a_summary() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let mut summarizer = listed_model(2, "summarizer");
        summarizer.format = Some("onnx".to_string());
        summarizer.status = "loading".to_string();
        summarizer.healthy = None;
        // No pack serves a model until it has loaded.
        summarizer.serving.backend_pack = None;
        let mut too_big = listed_model(5, "assistant-7b");
        too_big.status = "inactive".to_string();
        too_big.healthy = None;
        too_big.serving.load_error = Some("needs 5.30 GB, 1.09 GB free".to_string());
        too_big.serving.backend_pack = None;
        too_big.serving.replica = None;

        let output = render_model_list(
            &[too_big, summarizer, listed_model(1, "chat")],
            &view,
            SOURCE,
            &terminal(),
        );
        assert_eq!(
            output,
            "\n  ▌ Models  http://127.0.0.1:9095\n\
             \n\
             \x20 ID  NAME          VERSION  FORMAT  DEVICE   MEMORY  STATUS     HEALTH   BACKEND           PLACEMENT\n\
             \x20 1   chat          1.0.0    gguf    CUDA    0.98 GB  ● active   healthy  llama-cpp/cuda12  native\n\
             \x20 2   summarizer    1.0.0    onnx    CUDA    0.97 GB  ◐ loading  -        -                 native\n\
             \x20 5   assistant-7b  1.0.0    gguf    CUDA          -  ✗ failed   -        -                 -\n\
             \n\
             \x20 ✗  assistant-7b (id=5)  needs 5.30 GB, 1.09 GB free\n\
             \n\
             \x20 3 models · 1 active · 1.95 GB held · 1.09 GB free on cuda:0\n\
             \n"
        );
    }

    #[test]
    fn colour_keeps_the_columns_where_they_were() {
        let view = parse_memory_view(STATS).expect("parse stats");
        let models = [listed_model(1, "chat"), listed_model(2, "summarizer")];
        let coloured = render_model_list(&models, &view, SOURCE, &Output::decorated(true));
        assert!(coloured.contains("\x1b[32m● active\x1b[0m"));
        assert_eq!(
            strip_ansi(&coloured),
            render_model_list(&models, &view, SOURCE, &terminal())
        );
    }

    #[test]
    fn an_empty_terminal_list_still_shows_the_free_memory() {
        let view = parse_memory_view(STATS).expect("parse stats");
        assert_eq!(
            render_model_list(&[], &view, SOURCE, &terminal()),
            "\n  ▌ Models  http://127.0.0.1:9095\n\n  No models are loaded.\n\n  1.09 GB free on cuda:0\n\n"
        );
    }
}
