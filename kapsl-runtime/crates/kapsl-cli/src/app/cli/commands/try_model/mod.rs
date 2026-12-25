//! `kapsl try`: send inputs to a model that is not a chat model (embedding,
//! rerank and classification models, or any model through a request body)
//! and show what comes back in a readable form.
//!
//! The runtime lists each model's task; the task decides the request. With a
//! terminal on standard input and no inputs it is an interactive session;
//! otherwise it answers the inputs given, or else the piped lines, once and
//! exits.

mod classify;
mod client;
mod embed;
mod rerank;
mod session;
mod target;
mod tensor;

use super::guided::may_ask;
use super::model_choice::choose_listed_model;
use super::runtime_client::RuntimeConnectionArgs;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use client::TryClient;
use session::Trial;
use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::time::Duration;

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Try Options")]
pub(crate) struct TryCommandArgs {
    /// Model to try: its name, `name:version`, or id (see `kapsl list`).
    /// Optional when only one model is loaded; otherwise an interactive
    /// session asks, unless --yes is given.
    // Positionals sort by display order, then name, after the options.
    #[arg(value_name = "MODEL", display_order = 1000)]
    pub(crate) model: Option<String>,

    /// Texts to embed or classify, or documents to rerank. Without any,
    /// piped standard input gives one per line.
    #[arg(value_name = "INPUT", display_order = 1001)]
    pub(crate) inputs: Vec<String>,

    /// Query to rank the documents against (rerank models)
    #[arg(long, value_name = "TEXT")]
    pub(crate) query: Option<String>,

    /// Number of classes to show (classification models)
    #[arg(long, default_value_t = 5, value_name = "N")]
    pub(crate) top: usize,

    /// Send this file as the body of POST /api/models/{id}/infer and show the
    /// output tensor (any model)
    #[arg(long, value_name = "FILE")]
    pub(crate) input_json: Option<PathBuf>,

    /// Print the runtime's JSON response instead of a summary
    #[arg(long)]
    pub(crate) json: bool,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// How long to wait (ms) for each answer, which includes a model being
    /// reloaded or waiting for memory
    #[arg(long, default_value_t = 600000, value_name = "MS")]
    pub(crate) timeout_ms: u64,

    /// Do not ask which model: with several loaded and none named, name them
    /// and stop, as in a pipe. Before the command, as in `kapsl --yes try`,
    /// it is this --yes.
    #[arg(short = 'y', long)]
    pub(crate) yes: bool,
}

pub(crate) fn execute_try_command(args: TryCommandArgs) -> Result<(), DynError> {
    let client = TryClient::new(
        &args.connection,
        Duration::from_millis(args.timeout_ms.max(1)),
    )?;
    let stdin_is_terminal = std::io::stdin().is_terminal();
    let request_body = args
        .input_json
        .as_ref()
        .map(|path| {
            std::fs::read_to_string(path).map_err(|error| {
                dyn_error_from_message(format!("cannot read {}: {error}", path.display()))
            })
        })
        .transpose()?;
    // Standard input is read only when nothing else was given: an open pipe
    // that never closes (a CI runner, a parent process) must not hang a
    // command whose inputs are on the command line.
    let mut inputs = args.inputs;
    if inputs.is_empty() && request_body.is_none() && !stdin_is_terminal {
        let mut piped = String::new();
        std::io::stdin().read_to_string(&mut piped)?;
        inputs.extend(piped_inputs(&piped));
    }

    let models = client.list_models()?;
    let model = choose_listed_model(
        &models,
        client.base_url(),
        args.model.as_deref(),
        may_ask(args.yes),
        "try",
    )?;
    let mode = target::mode_for(model, request_body.is_some()).map_err(dyn_error_from_message)?;
    let trial = Trial {
        client,
        model: model.name.clone(),
        model_id: model.id,
        mode,
        query: args.query,
        top: args.top,
        json: args.json,
    };

    if let Some(body) = request_body {
        return trial.run_request_body(&body);
    }
    if !inputs.is_empty() {
        return trial.run_once(&inputs);
    }
    if stdin_is_terminal {
        return trial.run_interactive();
    }
    Err(dyn_error_from_message(
        "Nothing to send: give inputs after the model name or pipe them in, one per line.",
    ))
}

/// One input per non-blank line of piped text.
fn piped_inputs(piped: &str) -> impl Iterator<Item = String> + '_ {
    piped
        .lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.trim().is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::{piped_inputs, TryCommandArgs};
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;

    fn parse(arguments: &[&str]) -> TryCommandArgs {
        let mut argv = vec!["kapsl", "try"];
        argv.extend_from_slice(arguments);
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(KapslCommand::Try(args)) => args,
            other => panic!("not a try command: {other:?}"),
        }
    }

    #[test]
    fn model_inputs_and_options_parse_in_any_order() {
        let args = parse(&["bge", "a cat", "--top", "3", "a dog", "--json"]);
        assert_eq!(args.model.as_deref(), Some("bge"));
        assert_eq!(args.inputs, vec!["a cat", "a dog"]);
        assert_eq!(args.top, 3);
        assert!(args.json);
        assert_eq!(args.connection.http_port, 9095);
        assert_eq!(args.timeout_ms, 600000);
        assert!(!args.yes);
        // --yes is an option, not an input.
        let asks_nothing = parse(&["bge", "-y", "a cat"]);
        assert!(asks_nothing.yes);
        assert_eq!(asks_nothing.inputs, vec!["a cat"]);

        let rerank = parse(&["jina", "--query", "pandas", "doc one", "doc two"]);
        assert_eq!(rerank.query.as_deref(), Some("pandas"));
        assert_eq!(rerank.inputs.len(), 2);

        let raw = parse(&["--input-json", "body.json", "net"]);
        assert_eq!(raw.model.as_deref(), Some("net"));
        assert!(raw.input_json.is_some());
        assert!(parse(&[]).model.is_none());
    }

    #[test]
    fn piped_text_gives_one_input_per_non_blank_line() {
        let inputs: Vec<String> = piped_inputs("first\r\n\n  \nsecond line\n").collect();
        assert_eq!(inputs, vec!["first", "second line"]);
    }
}
