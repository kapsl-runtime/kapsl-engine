use crate::app::cli::{
    execute_add_model_command, execute_backend_command, execute_build_command,
    execute_bundle_command, execute_chat_command, execute_extension_command, execute_list_command,
    execute_login_command, execute_pack_runner_command, execute_pull_command, execute_push_command,
    execute_remove_model_command, execute_try_command, guide_run, may_ask,
    parse_runtime_args_and_matches, runtime_argv_from_invocation, Cli, KapslCommand,
};
use crate::app::config::performance::arg_user_supplied;
use crate::app::config::resolve_runtime_config;
use crate::app::error::error_report;
use crate::app::startup::RuntimeBootstrap;
use clap::{CommandFactory, Parser};
use kapsl_backend_host::execute_backend_plan_command;
use kapsl_engine_core::runtime::resources::probe_devices;
use kapsl_engine_core::DynError;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

mod app;
mod observability;
mod transport;

#[cfg(test)]
mod tests;

/// Runs the command and reports its error as a message, not in the `Debug`
/// form the standard library prints for an `Err` returned from `main`.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {}", error_report(error.as_ref()));
            ExitCode::FAILURE
        }
    }
}

#[tokio::main]
async fn run() -> Result<(), DynError> {
    let raw_argv: Vec<String> = std::env::args().collect();
    let command = Cli::parse_from(&raw_argv).into_command();
    if !matches!(command, Some(KapslCommand::Run(_)) | None) {
        observability::init()?;
    }
    match command {
        Some(KapslCommand::Build(args)) => return execute_build_command(args),
        Some(KapslCommand::Bundle(args)) => return execute_bundle_command(args),
        Some(KapslCommand::BackendPlan(args)) => return execute_backend_plan_command(args.into()),
        Some(KapslCommand::Backend(args)) => return execute_backend_command(args),
        Some(KapslCommand::Push(args)) => return execute_push_command(args),
        Some(KapslCommand::Pull(args)) => return execute_pull_command(args),
        Some(KapslCommand::Login(args)) => return execute_login_command(args),
        Some(KapslCommand::Extension(args)) => return execute_extension_command(args),
        Some(KapslCommand::AddModel(args)) => return execute_add_model_command(args),
        Some(KapslCommand::List(args)) => return execute_list_command(args),
        Some(KapslCommand::Show(args)) => return crate::app::cli::execute_show_command(args),
        Some(KapslCommand::Chat(args)) => return execute_chat_command(args),
        Some(KapslCommand::Try(args)) => return execute_try_command(args),
        Some(KapslCommand::RemoveModel(args)) => return execute_remove_model_command(args),
        Some(KapslCommand::PackRunner(args)) => return execute_pack_runner_command(args),
        Some(KapslCommand::Run(_)) | None => {}
    }
    // `kapsl` alone, typed at a terminal, shows the help rather than start a
    // runtime with no model; `kapsl run` starts the guided run. Anywhere a
    // question cannot be asked, `kapsl` alone starts the runtime, as before.
    if raw_argv.len() == 1 && may_ask(false) {
        Cli::command().print_long_help()?;
        return Ok(());
    }

    let runtime_argv = runtime_argv_from_invocation(&raw_argv);
    let (mut args, matches) = parse_runtime_args_and_matches(&runtime_argv)?;
    // At a terminal a run that names no model asks which to start, and what
    // its options and packages leave open; in a pipe, under a service or with
    // --yes it asks nothing.
    if may_ask(args.yes) {
        let port_given = arg_user_supplied(&matches, "metrics_port");
        let typed = runtime_argv.get(1..).unwrap_or_default();
        guide_run(&mut args, typed, port_given)?;
    }
    let startup_started_at = Instant::now();
    let config = resolve_runtime_config(args, &matches)?;
    observability::init()?;
    config.validate_and_log()?;

    let device_info = Arc::new(probe_devices());
    RuntimeBootstrap::new(config, device_info)
        .prepare()
        .await?
        .run(startup_started_at)
        .await
}
