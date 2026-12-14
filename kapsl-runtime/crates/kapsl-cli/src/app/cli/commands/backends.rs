//! Backend-pack command options.

use std::path::PathBuf;

use clap::Subcommand;

use super::{parse_serving_backend, ServingBackendArg};
use kapsl_backend_host::{
    BackendEnsureRequest, BackendInstallRequest, BackendPlanRequest, BackendPruneRequest,
};
use kapsl_engine_core::runtime::model::BackendRequest;

#[derive(clap::Args, Debug)]
pub(crate) struct BackendPlanCommandArgs {
    /// Model package or raw model path to inspect.
    #[arg(value_name = "MODEL")]
    pub(crate) model: PathBuf,

    /// Override detected CUDA availability when planning for another host.
    #[arg(long, value_name = "BOOL")]
    pub(crate) cuda: Option<bool>,

    /// Do not fetch a backend index; use only a previously verified cached copy.
    #[arg(long)]
    pub(crate) offline: bool,

    /// Plan for this backend instead of the package's
    /// metadata.serving.backend, as `kapsl run --serving-backend` would load
    /// it: auto, llama_cpp, vllm, sglang, or another backend by pack id.
    #[arg(long, value_name = "BACKEND", value_parser = parse_serving_backend)]
    pub(crate) serving_backend: Option<ServingBackendArg>,
}

impl From<BackendPlanCommandArgs> for BackendPlanRequest {
    fn from(args: BackendPlanCommandArgs) -> Self {
        Self {
            model: args.model,
            cuda: args.cuda,
            offline: args.offline,
            serving_backend: args.serving_backend,
        }
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct BackendCommandArgs {
    #[command(subcommand)]
    pub(crate) command: BackendSubcommand,
}

#[derive(Subcommand, Debug)]
pub(crate) enum BackendSubcommand {
    /// Resolve, verify, and cache every backend required by a model
    Ensure(BackendEnsureCommandArgs),
    /// Resolve, verify, and cache one backend's pack before any model needs it
    Install(BackendInstallCommandArgs),
    /// List installed backend packs
    List(BackendListCommandArgs),
    /// Remove interrupted staging data and, optionally, old runtime caches
    Prune(BackendPruneCommandArgs),
}

#[derive(clap::Args, Debug)]
pub(crate) struct BackendEnsureCommandArgs {
    /// Model package(s) or offline bundle(s) whose backends should be prepared
    #[arg(required = true, value_name = "MODEL_OR_BUNDLE")]
    pub(crate) model: Vec<PathBuf>,

    /// Refuse network access and report any missing pack
    #[arg(long)]
    pub(crate) offline: bool,

    /// Install the pack for this target without probing hardware, for example
    /// linux-x86_64-cuda, linux-x86_64-cpu, or linux-x86_64-tensorrt. Intended
    /// for image builds on hosts that lack the accelerator.
    #[arg(long, value_name = "TARGET")]
    pub(crate) target: Option<String>,

    /// Prepare this backend instead of each package's
    /// metadata.serving.backend, as `kapsl run --serving-backend` would load
    /// them: auto, llama_cpp, vllm, sglang, or another backend by pack id.
    #[arg(long, value_name = "BACKEND", value_parser = parse_serving_backend)]
    pub(crate) serving_backend: Option<ServingBackendArg>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct BackendInstallCommandArgs {
    /// Backend whose pack to install, by the id or an alias of its packs:
    /// onnx, llama-cpp, vllm, sglang, or another backend of the signed
    /// index. The pack is the build a load on the target's accelerator
    /// runs; vllm and sglang have CUDA builds only.
    #[arg(value_name = "BACKEND", value_parser = parse_installed_backend)]
    pub(crate) backend: ServingBackendArg,

    /// Refuse network access and report a missing pack
    #[arg(long)]
    pub(crate) offline: bool,

    /// Install the pack for this target without probing hardware, for example
    /// linux-x86_64-cuda, linux-x86_64-cpu, or linux-x86_64-tensorrt. Intended
    /// for installers and image builds on hosts that lack the accelerator.
    #[arg(long, value_name = "TARGET")]
    pub(crate) target: Option<String>,
}

/// Read the backend `kapsl backend install` installs. `auto` chooses a
/// backend for each model, so it names none to install.
fn parse_installed_backend(value: &str) -> Result<ServingBackendArg, String> {
    match parse_serving_backend(value)? {
        BackendRequest::Auto => {
            Err("`auto` chooses a backend for each model; name the backend to install".to_string())
        }
        named => Ok(named),
    }
}

impl From<BackendInstallCommandArgs> for BackendInstallRequest {
    fn from(args: BackendInstallCommandArgs) -> Self {
        Self {
            backend: args.backend,
            offline: args.offline,
            target: args.target,
        }
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct BackendListCommandArgs {
    /// Emit a JSON array instead of a table
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(clap::Args, Debug)]
pub(crate) struct BackendPruneCommandArgs {
    /// Also remove caches belonging to Kapsl runtime versions other than this one
    #[arg(long)]
    pub(crate) old_versions: bool,
}

impl From<BackendEnsureCommandArgs> for BackendEnsureRequest {
    fn from(args: BackendEnsureCommandArgs) -> Self {
        Self {
            model: args.model,
            offline: args.offline,
            target: args.target,
            serving_backend: args.serving_backend,
        }
    }
}

impl From<BackendPruneCommandArgs> for BackendPruneRequest {
    fn from(args: BackendPruneCommandArgs) -> Self {
        Self {
            old_versions: args.old_versions,
        }
    }
}
