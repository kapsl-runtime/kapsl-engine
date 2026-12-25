//! Command-line schema for the Kapsl executable.

use clap::{Parser, Subcommand};

mod commands;
mod format;
mod help;
mod invocation;
mod run;

pub(crate) use commands::*;
pub(crate) use help::*;
pub(crate) use invocation::*;
pub(crate) use run::*;

#[derive(Parser, Debug)]
#[command(
    name = "kapsl",
    author,
    version,
    about = "Run, package, and distribute AI models",
    long_about = "Kapsl is a high-performance AI inference runtime and packaging tool.\n\
                  \n\
                  Use `kapsl run` to serve one or more model packages, `kapsl build` to\n\
                  create a portable .aimod package from an ONNX or GGUF model, and\n\
                  `kapsl push`/`pull` to sync packages with a remote registry.",
    after_help = cli_after_help(),
    styles(kapsl_help_styles()),
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Option<KapslCommand>,

    #[command(flatten)]
    pub(crate) run: Args,
}

impl Cli {
    /// The command typed, with a `--yes` typed before it, as in
    /// `kapsl --yes build`, given to it: the engine images start every
    /// command that way, so a container never asks. `build` asks its
    /// questions, and `show` and `try` which model, only without it.
    /// `kapsl --yes run` needs nothing here: the runtime reads its command
    /// line again, `--yes` with it.
    pub(crate) fn into_command(self) -> Option<KapslCommand> {
        let Self { mut command, run } = self;
        match &mut command {
            Some(KapslCommand::Build(args)) => args.yes |= run.yes,
            Some(KapslCommand::Show(args)) => args.yes |= run.yes,
            Some(KapslCommand::Try(args)) => args.yes |= run.yes,
            _ => {}
        }
        command
    }
}

#[derive(Subcommand, Debug)]
pub(crate) enum KapslCommand {
    /// Start the inference server and load one or more model packages
    ///
    /// At a terminal, `kapsl run` with no model asks which to start (a
    /// package or bundle in the current directory, or none), then the serving
    /// backend and where it runs when neither the options nor the package's
    /// metadata names them, and the HTTP port. It then prints the command
    /// line that starts the same runtime without questions. A run that names
    /// its model asks nothing, nor does one with --yes, in a pipe, on CI or
    /// under a service.
    Run(Args),
    /// Package a model file or directory into a portable .aimod archive
    ///
    /// At a terminal, `kapsl build` asks what its options and the context's
    /// metadata.json leave open, each question with the answer it would take
    /// marked first, then prints the command line that builds the same
    /// package without questions. --yes takes the marked answers; in a pipe
    /// or on CI nothing is asked.
    Build(BuildCommandArgs),
    /// Create a self-contained model and backend bundle for offline deployment
    Bundle(BundleCommandArgs),
    /// Resolve a package's deployment backend policy for this host
    BackendPlan(BackendPlanCommandArgs),
    /// Inspect and manage lazily installed inference backends
    Backend(BackendCommandArgs),
    /// Upload a .aimod package to a remote registry
    Push(PushCommandArgs),
    /// Download a .aimod package from a remote registry
    Pull(PullCommandArgs),
    /// Log in to a remote registry and save credentials locally
    Login(LoginCommandArgs),
    /// Manage extensions in a running Kapsl Engine
    Extension(ExtensionCommandArgs),
    /// Hot-load a model into an already-running runtime (no restart required)
    AddModel(AddModelCommandArgs),
    /// List models loaded in a running Kapsl Engine
    List(ListCommandArgs),
    /// Show one model in a running Kapsl Engine: its package, its backend
    /// pack, and where and how that backend runs
    Show(ShowCommandArgs),
    /// Chat with a model in a running Kapsl Engine, or answer one prompt
    Chat(ChatCommandArgs),
    /// Send inputs to an embedding, rerank or classification model in a running Kapsl Engine
    Try(TryCommandArgs),
    /// Stop, unload, and unregister a model from a running Kapsl Engine
    RemoveModel(RemoveModelCommandArgs),
    /// Serve a backend pack's library to the engine that started this
    /// process (internal)
    #[command(hide = true)]
    PackRunner(PackRunnerCommandArgs),
}

#[cfg(test)]
mod tests;
