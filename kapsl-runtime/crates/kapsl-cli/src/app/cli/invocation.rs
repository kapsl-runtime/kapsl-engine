//! Parsing and normalization of runtime command invocations.

use clap::{ArgMatches, FromArgMatches};

use super::Args;
use crate::app::error::dyn_error_from_message;
use crate::DynError;

pub(crate) fn parse_runtime_args_and_matches(
    argv: &[String],
) -> Result<(Args, ArgMatches), DynError> {
    let cmd = <Args as clap::Args>::augment_args(clap::Command::new("kapsl"));
    let matches = cmd
        .try_get_matches_from(argv)
        .map_err(|error| dyn_error_from_message(error.to_string()))?;
    let args = Args::from_arg_matches(&matches)?;
    Ok((args, matches))
}

/// The command line the runtime reads: the invocation without its `run`
/// command word, which may follow a `--yes` typed before the command
/// (`kapsl --yes run ...`, as the engine images start every command).
pub(crate) fn runtime_argv_from_invocation(raw_argv: &[String]) -> Vec<String> {
    let before_command = raw_argv
        .iter()
        .skip(1)
        .take_while(|word| matches!(word.as_str(), "-y" | "--yes"))
        .count();
    let mut runtime_argv = raw_argv.to_vec();
    if raw_argv.get(1 + before_command).map(String::as_str) == Some("run") {
        runtime_argv.remove(1 + before_command);
    }
    runtime_argv
}
