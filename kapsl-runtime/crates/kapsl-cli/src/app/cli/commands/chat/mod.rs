//! `kapsl chat`: talk to a model in a running runtime through its
//! OpenAI-compatible API.
//!
//! With a terminal on standard input it is an interactive session; with
//! piped input or a prompt on the command line it answers once and exits,
//! so it also works in scripts.

mod api;
mod conversation;
mod input;
mod interrupt;
mod reply;
mod session;
mod sse;

use super::model_choice::choose_model;
use super::runtime_client::{api_error, RuntimeConnectionArgs};
use crate::DynError;
use api::{ChatClient, Sampling};
use conversation::Conversation;
use session::Session;
use std::io::{IsTerminal, Read};
use std::time::Duration;

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Chat Options")]
pub(crate) struct ChatCommandArgs {
    /// Model to talk to: its name, `name:version`, or id (see `kapsl list`).
    /// Optional when only one model is loaded; otherwise an interactive
    /// session asks.
    #[arg(value_name = "MODEL")]
    pub(crate) model: Option<String>,

    /// Answer this prompt and exit instead of starting a session. Piped
    /// standard input is appended to it.
    #[arg(value_name = "PROMPT")]
    pub(crate) prompt: Vec<String>,

    /// System prompt for the conversation
    #[arg(long, value_name = "TEXT")]
    pub(crate) system: Option<String>,

    /// Most tokens in one reply (the model's default when omitted)
    #[arg(long, value_name = "N")]
    pub(crate) max_tokens: Option<u32>,

    /// Sampling temperature (the model's default when omitted)
    #[arg(long, value_name = "T")]
    pub(crate) temperature: Option<f32>,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// How long to wait (ms) for a reply to start, which includes a model
    /// being reloaded or waiting for memory. A started reply streams until it
    /// ends; Ctrl+C stops it.
    #[arg(long, default_value_t = 600000, value_name = "MS")]
    pub(crate) timeout_ms: u64,
}

pub(crate) fn execute_chat_command(args: ChatCommandArgs) -> Result<(), DynError> {
    let client = ChatClient::new(
        &args.connection,
        Duration::from_millis(args.timeout_ms.max(1)),
    )?;
    let stdin_is_terminal = std::io::stdin().is_terminal();
    let one_shot = one_shot_message(&args.prompt, stdin_is_terminal, || {
        let mut piped = String::new();
        std::io::stdin().read_to_string(&mut piped)?;
        Ok(piped)
    })?;

    let available = client.list_models().map_err(api_error)?;
    let model = choose_model(
        &available,
        client.base_url(),
        args.model.as_deref(),
        stdin_is_terminal,
        "chat",
    )?;
    let conversation = Conversation::new(model, args.system);
    let sampling = Sampling {
        max_tokens: args.max_tokens,
        temperature: args.temperature,
    };
    let session = Session::new(client, conversation, sampling);
    match one_shot {
        Some(message) => session.run_once(message),
        None => session.run_interactive(),
    }
}

/// The message to answer once, or `None` for an interactive session: the
/// prompt words, then piped standard input after a blank line. A terminal on
/// standard input with no prompt means a session.
fn one_shot_message(
    prompt: &[String],
    stdin_is_terminal: bool,
    read_piped: impl FnOnce() -> std::io::Result<String>,
) -> Result<Option<String>, DynError> {
    let prompt = prompt.join(" ");
    let piped = if stdin_is_terminal {
        String::new()
    } else {
        read_piped()?
    };
    let message = [prompt.trim(), piped.trim()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if !message.is_empty() {
        return Ok(Some(message));
    }
    if stdin_is_terminal {
        Ok(None)
    } else {
        Err(crate::app::error::dyn_error_from_message(
            "Nothing to send: standard input was empty and no prompt was given.",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::one_shot_message;
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn a_terminal_without_a_prompt_starts_a_session() {
        let message = one_shot_message(&[], true, || unreachable!("stdin is a terminal"));
        assert_eq!(message.unwrap(), None);
    }

    #[test]
    fn a_prompt_or_piped_input_is_answered_once() {
        assert_eq!(
            one_shot_message(&words("why is the sky blue"), true, || unreachable!())
                .unwrap()
                .as_deref(),
            Some("why is the sky blue")
        );
        assert_eq!(
            one_shot_message(&[], false, || Ok("log line\n".to_string()))
                .unwrap()
                .as_deref(),
            Some("log line")
        );
        assert_eq!(
            one_shot_message(&words("summarize:"), false, || Ok("a\nb\n".to_string()))
                .unwrap()
                .as_deref(),
            Some("summarize:\n\na\nb")
        );
    }

    #[test]
    fn empty_piped_input_without_a_prompt_is_an_error() {
        assert!(one_shot_message(&[], false, || Ok("  \n".to_string())).is_err());
    }

    #[test]
    fn chat_takes_a_model_a_prompt_and_runtime_options() {
        let cli = Cli::try_parse_from([
            "kapsl",
            "chat",
            "qwen",
            "why",
            "is",
            "the",
            "sky",
            "blue",
            "--http-port",
            "9100",
        ])
        .expect("chat arguments parse");
        let Some(KapslCommand::Chat(args)) = cli.command else {
            panic!("expected the chat command");
        };
        assert_eq!(args.model.as_deref(), Some("qwen"));
        assert_eq!(args.prompt, words("why is the sky blue"));
        assert_eq!(args.connection.http_port, 9100);
        assert_eq!(args.timeout_ms, 600000);

        let bare = Cli::try_parse_from(["kapsl", "chat"]).expect("a bare chat parses");
        let Some(KapslCommand::Chat(args)) = bare.command else {
            panic!("expected the chat command");
        };
        assert_eq!(args.model, None);
        assert!(args.prompt.is_empty());
    }
}
