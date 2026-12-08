//! A chat session: the interactive loop, and the one-shot form used with
//! piped input or a prompt on the command line.

use super::api::{ChatClient, Sampling};
use super::conversation::Conversation;
use super::input::{Command, Input, LineReader, SystemChange, HELP};
use super::interrupt::Interrupt;
use super::reply::{spawn_reader, stream_reply, summary_line, Ending, Reply};
use super::sse::StreamError;
use crate::app::cli::commands::model_choice::{match_model, not_loaded};
use crate::app::cli::commands::runtime_client::api_error;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_terminal::{Ansi, Style};
use std::io::{BufRead, IsTerminal, Write};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

pub(super) struct Session {
    client: ChatClient,
    conversation: Conversation,
    sampling: Sampling,
    /// Styles for standard error: prompts, notices, summaries.
    ansi: Ansi,
    /// Whether standard error is a terminal, so summaries are worth showing.
    stderr_is_terminal: bool,
}

impl Session {
    pub(super) fn new(client: ChatClient, conversation: Conversation, sampling: Sampling) -> Self {
        Self {
            client,
            conversation,
            sampling,
            ansi: Ansi::new(),
            stderr_is_terminal: std::io::stderr().is_terminal(),
        }
    }

    /// Answers one message and returns. The reply goes to standard output;
    /// a failure is the command's error.
    pub(super) fn run_once(mut self, message: String) -> Result<(), DynError> {
        self.conversation.push_user(message);
        let sent_at = Instant::now();
        let events = self
            .client
            .start_reply(
                self.conversation.model(),
                &self.conversation.messages(),
                self.sampling,
            )
            .map_err(api_error)?;
        // Outside an interactive session Ctrl+C keeps its default behaviour
        // and ends the process, so nothing sets this flag.
        let never = Arc::new(AtomicBool::new(false));
        let deliveries = spawn_reader(events, never.clone())?;
        let mut stdout = std::io::stdout().lock();
        let reply = stream_reply(&deliveries, &mut stdout, &never, sent_at);
        if !reply.text.ends_with('\n') {
            let _ = writeln!(stdout);
        }
        drop(stdout);
        match &reply.ending {
            // The reader went away, as with `kapsl chat ... | head -1`.
            Ending::Failed(StreamError::Io(error))
                if error.kind() == std::io::ErrorKind::BrokenPipe =>
            {
                Ok(())
            }
            Ending::Failed(error) => Err(dyn_error_from_message(error.to_string())),
            Ending::Done | Ending::Stopped => {
                self.print_summary(&reply);
                Ok(())
            }
        }
    }

    /// The interactive loop, until `/bye`, Ctrl+D or Ctrl+C at the prompt.
    pub(super) fn run_interactive(mut self) -> Result<(), DynError> {
        let interrupt = Interrupt::install();
        eprintln!(
            "{}",
            self.ansi.dim(&format!(
                "Chatting with {} at {}. /help for commands, /bye to leave.",
                self.conversation.model(),
                self.client.base_url()
            ))
        );
        let stdin = std::io::stdin();
        let mut reader = LineReader::default();
        let mut line = String::new();
        loop {
            let prompt = if reader.in_block() { "... " } else { ">>> " };
            eprint!("{}", self.ansi.paint(Style::Teal, prompt));
            let _ = std::io::stderr().flush();
            line.clear();
            if stdin.lock().read_line(&mut line)? == 0 {
                interrupt.settle_end_of_input();
                eprintln!();
                return Ok(());
            }
            match reader.feed(line.trim_end_matches(['\r', '\n'])) {
                Input::Nothing => {}
                Input::Message(text) => self.send(text, &interrupt),
                Input::Command(Command::Exit) => return Ok(()),
                Input::Command(command) => self.run_command(command),
            }
        }
    }

    fn send(&mut self, text: String, interrupt: &Interrupt) {
        self.conversation.push_user(text);
        let sent_at = Instant::now();
        let started = self.client.start_reply(
            self.conversation.model(),
            &self.conversation.messages(),
            self.sampling,
        );
        let events = match started {
            Ok(events) => events,
            Err(error) => {
                self.conversation.discard_unanswered();
                self.print_error(&error.to_string());
                if error.is_context_overflow() && self.conversation.turn_count() > 0 {
                    self.notice("The conversation is too long for the model: /reset starts over.");
                }
                return;
            }
        };
        let stop = interrupt.begin_reply();
        let deliveries = match spawn_reader(events, stop.clone()) {
            Ok(deliveries) => deliveries,
            Err(error) => {
                interrupt.end_reply();
                self.conversation.discard_unanswered();
                return self.print_error(&error.to_string());
            }
        };
        let mut stdout = std::io::stdout().lock();
        let reply = stream_reply(&deliveries, &mut stdout, &stop, sent_at);
        interrupt.end_reply();
        if !reply.text.ends_with('\n') {
            let _ = writeln!(stdout);
        }
        drop(stdout);
        // A failed or cut-off reply is not kept: the next turn would build on
        // half an answer. A stopped one is, as far as it was shown.
        if let Ending::Failed(error) = &reply.ending {
            self.conversation.discard_unanswered();
            return self.print_error(&error.to_string());
        }
        self.print_summary(&reply);
        self.conversation.push_assistant(reply.text);
    }

    fn run_command(&mut self, command: Command) {
        match command {
            Command::Help => eprintln!("{HELP}"),
            Command::Models => match self.client.list_models() {
                Ok(models) => self.print_models(&models),
                Err(error) => self.print_error(&error.to_string()),
            },
            Command::Model(None) => {
                self.notice(&format!("Talking to {}.", self.conversation.model()))
            }
            Command::Model(Some(requested)) => self.switch_model(&requested),
            Command::System(SystemChange::Show) => match self.conversation.system() {
                Some(text) => eprintln!("{text}"),
                None => self.notice("No system prompt."),
            },
            Command::System(SystemChange::Set(text)) => {
                self.conversation.set_system(Some(text));
                self.notice("System prompt set.");
            }
            Command::System(SystemChange::Clear) => {
                self.conversation.set_system(None);
                self.notice("System prompt removed.");
            }
            Command::Reset => {
                self.conversation.reset();
                self.notice("Conversation cleared.");
            }
            Command::Unknown(name) => self.print_error(&format!(
                "Unknown command {name}. /help lists the commands."
            )),
            Command::Exit => {}
        }
    }

    fn switch_model(&mut self, requested: &str) {
        let available = match self.client.list_models() {
            Ok(models) => models,
            Err(error) => return self.print_error(&error.to_string()),
        };
        match match_model(&available, requested) {
            Some(model) => {
                let had_turns = self.conversation.turn_count() > 0;
                self.conversation.switch_model(model);
                let note = if had_turns { " New conversation." } else { "" };
                self.notice(&format!("Talking to {}.{note}", self.conversation.model()));
            }
            None => self.print_error(&not_loaded(requested, &available)),
        }
    }

    fn print_models(&self, models: &[String]) {
        if models.is_empty() {
            return self.notice("No models are loaded.");
        }
        for name in models {
            if name.eq_ignore_ascii_case(self.conversation.model()) {
                eprintln!("  {} {}", self.ansi.paint(Style::Teal, "●"), name);
            } else {
                eprintln!("    {name}");
            }
        }
    }

    fn print_summary(&self, reply: &Reply) {
        if !self.stderr_is_terminal {
            return;
        }
        if let Some(summary) = summary_line(reply) {
            eprintln!("{}", self.ansi.dim(&summary));
        }
    }

    fn notice(&self, text: &str) {
        eprintln!("{}", self.ansi.dim(text));
    }

    fn print_error(&self, message: &str) {
        eprintln!("{} {}", self.ansi.red("error:"), message);
    }
}
