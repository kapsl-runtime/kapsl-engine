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
    /// standard input is added to it only with --stdin.
    #[arg(value_name = "PROMPT")]
    pub(crate) prompt: Vec<String>,

    /// Add piped standard input after PROMPT. Without a prompt, piped input
    /// is the message and this is not needed.
    #[arg(long)]
    pub(crate) stdin: bool,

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
    let one_shot = one_shot_message(&args.prompt, args.stdin, stdin_is_terminal, || {
        let mut piped = String::new();
        std::io::stdin().read_to_string(&mut piped)?;
        Ok(piped)
    })?;

    let available = client.list_models().map_err(api_error)?;
    let model = choose_model(
        &available,
        client.base_url(),
        args.model.as_deref(),
        kapsl_terminal::prompt::can_ask(),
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
///
/// Piped input is read when there is no prompt, or with a prompt only when
/// `append_stdin` (--stdin) asks for it: a pipe that stays open (a CI runner,
/// a parent process) would otherwise hang a command whose prompt is on the
/// command line, and a shell loop reading a file would lose the rest of the
/// file to its first command.
fn one_shot_message(
    prompt: &[String],
    append_stdin: bool,
    stdin_is_terminal: bool,
    read_piped: impl FnOnce() -> std::io::Result<String>,
) -> Result<Option<String>, DynError> {
    if append_stdin && stdin_is_terminal {
        return Err(crate::app::error::dyn_error_from_message(
            "--stdin adds piped input to the prompt, but standard input is a terminal.",
        ));
    }
    let prompt = prompt.join(" ");
    let read_stdin = !stdin_is_terminal && (append_stdin || prompt.trim().is_empty());
    let piped = if read_stdin {
        read_piped()?
    } else {
        String::new()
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

    /// Where standard input is in a test, and what reading it would give.
    #[derive(Clone, Copy)]
    enum Stdin {
        Terminal,
        /// A pipe that sends this text and closes.
        Pipe(&'static str),
        /// A pipe that stays open and silent: reading it would block, so a
        /// read fails the test.
        OpenPipe,
    }

    /// [`one_shot_message`] for `prompt` (split into words), with or without
    /// --stdin, and the message as text.
    fn message(prompt: &str, append_stdin: bool, stdin: Stdin) -> Result<Option<String>, String> {
        one_shot_message(
            &words(prompt),
            append_stdin,
            matches!(stdin, Stdin::Terminal),
            || match stdin {
                Stdin::Pipe(text) => Ok(text.to_string()),
                Stdin::Terminal | Stdin::OpenPipe => {
                    panic!("standard input must not be read here")
                }
            },
        )
        .map_err(|error| error.to_string())
    }

    #[test]
    fn a_terminal_without_a_prompt_starts_a_session() {
        assert_eq!(message("", false, Stdin::Terminal), Ok(None));
    }

    #[test]
    fn a_prompt_or_piped_input_is_answered_once() {
        let once = |text: &str| Ok(Some(text.to_string()));
        assert_eq!(
            message("why is the sky blue", false, Stdin::Terminal),
            once("why is the sky blue")
        );
        assert_eq!(
            message("", false, Stdin::Pipe("log line\n")),
            once("log line")
        );
        assert_eq!(
            message("summarize:", true, Stdin::Pipe("a\nb\n")),
            once("summarize:\n\na\nb")
        );
    }

    #[test]
    fn with_a_prompt_piped_input_is_read_only_on_request() {
        assert_eq!(
            message("hi", false, Stdin::OpenPipe),
            Ok(Some("hi".to_string()))
        );
        // Without a prompt, the pipe is the message; --stdin changes nothing.
        assert_eq!(
            message("", true, Stdin::Pipe("log line\n")),
            Ok(Some("log line".to_string()))
        );
    }

    #[test]
    fn stdin_from_a_terminal_is_refused() {
        let refused = message("summarize:", true, Stdin::Terminal).unwrap_err();
        assert!(refused.contains("--stdin"), "{refused}");
    }

    #[test]
    fn empty_piped_input_without_a_prompt_is_an_error() {
        assert!(message("", false, Stdin::Pipe("  \n")).is_err());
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
        assert!(!args.stdin);

        let appended = Cli::try_parse_from(["kapsl", "chat", "qwen", "summarize:", "--stdin"])
            .expect("--stdin parses");
        let Some(KapslCommand::Chat(args)) = appended.command else {
            panic!("expected the chat command");
        };
        assert!(args.stdin);
        assert_eq!(args.prompt, words("summarize:"));

        let bare = Cli::try_parse_from(["kapsl", "chat"]).expect("a bare chat parses");
        let Some(KapslCommand::Chat(args)) = bare.command else {
            panic!("expected the chat command");
        };
        assert_eq!(args.model, None);
        assert!(args.prompt.is_empty());
    }
}
