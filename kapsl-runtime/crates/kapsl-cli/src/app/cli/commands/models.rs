//! Commands that manage models through a running runtime's HTTP API.

use super::runtime_client::RuntimeConnectionArgs;
use super::ServingBackendArg;
use kapsl_engine_core::runtime::model::SettingOverride;
use kapsl_engine_core::runtime::resources::Placement;
use std::path::{Path, PathBuf};

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Add-Model Options")]
pub(crate) struct AddModelCommandArgs {
    /// Path to a .aimod package to load. Repeat to add multiple models in one call.
    #[arg(short, long, required = true, value_name = "PATH")]
    pub(crate) model: Vec<PathBuf>,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// Parallelism topology for the new model(s) — same values as `kapsl run --topology`
    #[arg(long, default_value = "data-parallel", value_name = "TOPOLOGY")]
    pub(crate) topology: String,

    /// Tensor-parallel device count for the new model(s)
    #[arg(long, default_value_t = 1, value_name = "N")]
    pub(crate) tp_degree: usize,

    /// HTTP request timeout (ms) for the load call. Without --no-wait this covers
    /// memory admission and the full model load, so large models need room.
    #[arg(long, default_value_t = 600000, value_name = "MS")]
    pub(crate) timeout_ms: u64,

    /// Return as soon as the runtime queues the load instead of waiting for the
    /// memory authority to grant or deny it
    #[arg(long)]
    pub(crate) no_wait: bool,

    /// Idle timeout for the new model(s) only: stop a model after this many
    /// seconds without inference requests. 0 keeps it loaded even when the
    /// runtime has a default timeout. Omit to use the runtime's setting.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) idle_unload_seconds: Option<u64>,

    /// Backend to serve the new model(s) with, in place of the package's
    /// metadata.serving.backend: auto, llama_cpp, vllm, sglang, or another
    /// backend by pack id. vllm and sglang also need a runtime that started
    /// with a model on either of them, or with --kv-control-socket.
    #[arg(long, value_name = "BACKEND", value_parser = ServingBackendArg::parse)]
    pub(crate) serving_backend: Option<ServingBackendArg>,

    /// Where the backend of the new model(s) runs, in place of the package's
    /// metadata.serving.placement: native (inside the engine), process (a
    /// process of its own) or container. Without either, a backend runs
    /// where its pack is made to run.
    #[arg(long, value_name = "PLACEMENT", value_parser = Placement::parse)]
    pub(crate) placement: Option<Placement>,

    /// Set one setting of the backend pack that serves the new model(s), on
    /// top of the package's metadata.serving.<backend id>. A JSON value keeps
    /// its type, anything else is text, and null removes the setting. Repeat
    /// for more settings. Only a model served by a backend pack chosen from
    /// the pack manifests takes them.
    #[arg(long = "pack-setting", value_name = "KEY=VALUE")]
    pub(crate) pack_setting: Vec<SettingOverride>,

    /// Load shedding for the new model(s): refuse a request that waits
    /// longer than this many seconds for its turn, with HTTP 503 and
    /// Retry-After, in place of the package's
    /// metadata.scheduler.max_queue_wait_seconds; 0 turns it off.
    #[arg(long, value_name = "SECONDS", value_parser = crate::app::cli::run::parse_queue_wait_seconds)]
    pub(crate) max_queue_wait_seconds: Option<std::time::Duration>,
}

impl AddModelCommandArgs {
    /// The body of POST /api/models/start for one model.
    pub(crate) fn start_request(&self, model_path: &Path) -> serde_json::Value {
        let mut payload = serde_json::json!({
            "model_path": model_path.to_string_lossy(),
            "topology": self.topology,
            "tp_degree": self.tp_degree,
        });
        if let Some(seconds) = self.idle_unload_seconds {
            payload["idle_unload_seconds"] = seconds.into();
        }
        if let Some(backend) = &self.serving_backend {
            payload["serving_backend"] = backend.as_str().into();
        }
        if let Some(placement) = self.placement {
            payload["placement"] = placement.as_str().into();
        }
        if let Some(wait) = self.max_queue_wait_seconds {
            payload["max_queue_wait_seconds"] = wait.as_secs_f64().into();
        }
        if !self.pack_setting.is_empty() {
            // A key given twice keeps its last value, as the runtime applies
            // the settings of `kapsl run` in order.
            payload["pack_settings"] = self
                .pack_setting
                .iter()
                .map(|setting| (setting.key.clone(), setting.value.clone()))
                .collect::<serde_json::Map<_, _>>()
                .into();
        }
        payload
    }
}

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "List Options")]
pub(crate) struct ListCommandArgs {
    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// Print the complete API response as JSON instead of a table
    #[arg(long)]
    pub(crate) json: bool,

    /// HTTP request timeout (ms)
    #[arg(long, default_value_t = 30000, value_name = "MS")]
    pub(crate) timeout_ms: u64,
}

#[derive(clap::Args, Debug)]
// remove-model needs an admin token; its --auth-token help says so.
#[command(
    next_help_heading = "Remove-Model Options",
    mut_arg("auth_token", |arg| arg.help(
        "Admin bearer token if the runtime has API authentication enabled \
         (default: $KAPSL_API_TOKEN_ADMIN)"
    ))
)]
pub(crate) struct RemoveModelCommandArgs {
    /// ID of the model to remove (shown by `kapsl list`)
    #[arg(value_name = "MODEL_ID")]
    pub(crate) model_id: u32,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// HTTP request timeout (ms)
    #[arg(long, default_value_t = 30000, value_name = "MS")]
    pub(crate) timeout_ms: u64,
}
