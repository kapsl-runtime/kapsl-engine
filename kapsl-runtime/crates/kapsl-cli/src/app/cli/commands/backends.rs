//! Backend-pack and provider-pack command options.

use std::path::PathBuf;

use clap::{Subcommand, ValueEnum};

use kapsl_backend_host::{
    BackendCommand, BackendEnsureRequest, BackendListRequest, BackendPlanRequest,
    BackendPruneRequest, ProviderCommand, ProviderInstallRequest, ProviderPackage,
};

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
}

impl From<BackendPlanCommandArgs> for BackendPlanRequest {
    fn from(args: BackendPlanCommandArgs) -> Self {
        Self {
            model: args.model,
            cuda: args.cuda,
            offline: args.offline,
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

impl From<BackendCommandArgs> for BackendCommand {
    fn from(args: BackendCommandArgs) -> Self {
        match args.command {
            BackendSubcommand::Ensure(args) => Self::Ensure(BackendEnsureRequest {
                model: args.model,
                offline: args.offline,
                target: args.target,
            }),
            BackendSubcommand::List(args) => Self::List(BackendListRequest { json: args.json }),
            BackendSubcommand::Prune(args) => Self::Prune(BackendPruneRequest {
                old_versions: args.old_versions,
            }),
        }
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct ProviderCommandArgs {
    #[command(subcommand)]
    pub(crate) command: ProviderSubcommand,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ProviderSubcommand {
    /// Download and install a provider pack matching this Kapsl release
    Install(ProviderInstallCommandArgs),
}

#[derive(clap::Args, Debug)]
pub(crate) struct ProviderInstallCommandArgs {
    /// Accelerator runtime to install
    #[arg(value_enum)]
    pub(crate) provider: ProviderPackageArg,

    /// Reinstall the pack even when a complete matching pack is present
    #[arg(long)]
    pub(crate) force: bool,

    /// Override the destination directory containing kapsl.exe
    #[arg(long, value_name = "DIR", hide = true)]
    pub(crate) install_dir: Option<PathBuf>,
}

impl From<ProviderCommandArgs> for ProviderCommand {
    fn from(args: ProviderCommandArgs) -> Self {
        match args.command {
            ProviderSubcommand::Install(args) => Self::Install(ProviderInstallRequest {
                provider: args.provider.into(),
                force: args.force,
                install_dir: args.install_dir,
            }),
        }
    }
}

/// The values `kapsl provider install` accepts: the command-line form of the
/// pack host's `ProviderPackage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ProviderPackageArg {
    #[value(name = "cuda12", alias = "cuda")]
    Cuda12,
    #[value(name = "tensorrt10", alias = "tensorrt")]
    TensorRt10,
}

impl From<ProviderPackageArg> for ProviderPackage {
    fn from(value: ProviderPackageArg) -> Self {
        match value {
            ProviderPackageArg::Cuda12 => Self::Cuda12,
            ProviderPackageArg::TensorRt10 => Self::TensorRt10,
        }
    }
}
