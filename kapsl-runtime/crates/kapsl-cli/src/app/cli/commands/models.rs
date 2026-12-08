//! Commands that manage models through a running runtime's HTTP API.

use super::runtime_client::RuntimeConnectionArgs;
use std::path::PathBuf;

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
