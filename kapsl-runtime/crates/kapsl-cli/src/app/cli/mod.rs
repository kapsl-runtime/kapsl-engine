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

#[derive(Subcommand, Debug)]
pub(crate) enum KapslCommand {
    /// Start the inference server and load one or more model packages
    ///
    /// At a terminal, `kapsl run` asks what its options and the packages'
    /// metadata leave open: the model when none is named (a package or
    /// bundle in the current directory, or none), the serving backend and
    /// where it runs, and the HTTP port. It then prints the command line that
    /// starts the same runtime without questions. --yes or KAPSL_YES asks
    /// nothing; in a pipe, on CI or under a service nothing is asked.
    Run(Args),
    /// Package a model file or directory into a portable .aimod archive
    ///
    /// At a terminal, `kapsl build` asks what its options and the context's
    /// metadata.json leave open, each question with the answer it would take
    /// marked first, then prints the command line that builds the same
    /// package without questions. --yes or KAPSL_YES takes the marked
    /// answers; in a pipe or on CI nothing is asked.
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
