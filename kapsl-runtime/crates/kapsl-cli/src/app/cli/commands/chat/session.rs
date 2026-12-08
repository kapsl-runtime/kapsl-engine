//! A chat session: choosing the model, the interactive loop, and the
//! one-shot form used with piped input or a prompt on the command line.

use super::api::{ApiError, ChatClient, Sampling};
use super::conversation::Conversation;
use super::input::{Command, Input, LineReader, SystemChange, HELP};
use super::interrupt::Interrupt;
use super::reply::{spawn_reader, stream_reply, summary_line, Ending, Reply};
use super::sse::StreamError;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_terminal::{Ansi, Style};
use std::io::{BufRead, IsTerminal, Write};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

/// The model `requested` names among `available`: the listed spelling when
/// it is listed (names match case-insensitively, as the runtime resolves
/// them), the text as given when it is an id or `name:version`, which the
/// runtime resolves itself, and `None` otherwise.
pub(super) fn match_model(available: &[String], requested: &str) -> Option<String> {
    let requested = requested.trim();
    if requested.is_empty() {
        return None;
    }
    if let Some(name) = available
        .iter()
        .find(|name| name.eq_ignore_ascii_case(requested))
    {
        return Some(name.clone());
    }
    let is_id = requested.parse::<u32>().is_ok();
    let is_versioned = requested
        .rsplit_once(':')
        .is_some_and(|(name, _)| available.iter().any(|n| n.eq_ignore_ascii_case(name)));
    (is_id || is_versioned).then(|| requested.to_string())
}

/// The model picked by an answer to the numbered list: its number or name.
pub(super) fn pick_model(available: &[String], answer: &str) -> Option<String> {
    let answer = answer.trim();
    match answer.parse::<usize>() {
        Ok(number) if (1..=available.len()).contains(&number) => {
            Some(available[number - 1].clone())
        }
        Ok(_) => None,
        Err(_) => match_model(available, answer),
    }
}

fn not_loaded(requested: &str, available: &[String]) -> String {
    if available.is_empty() {
        format!("The model '{requested}' is not loaded: no models are loaded.")
    } else {
        format!(
            "The model '{requested}' is not loaded. Available models: {}",
            available.join(", ")
        )
    }
}

/// Decides which model to talk to. With no name and several models loaded,
/// an interactive session asks; anything else is an error naming them.
pub(super) fn choose_model(
    client: &ChatClient,
    requested: Option<&str>,
    can_ask: bool,
) -> Result<String, DynError> {
    let available = client.list_models().map_err(api_error)?;
    if let Some(requested) = requested {
        return match_model(&available, requested)
            .ok_or_else(|| dyn_error_from_message(not_loaded(requested, &available)));
    }
    match available.as_slice() {
        [] => Err(dyn_error_from_message(format!(
            "No models are loaded in the runtime at {}. Load one with \
             `kapsl add-model --model <package>`.",
            client.base_url()
        ))),
        [only] => Ok(only.clone()),
        _ if can_ask => ask_for_model(&available),
        _ => Err(dyn_error_from_message(format!(
            "Several models are loaded ({}); name one: kapsl chat <MODEL>",
            available.join(", ")
        ))),
    }
}

fn ask_for_model(available: &[String]) -> Result<String, DynError> {
    let ansi = Ansi::new();
    eprintln!("{}", ansi.bold("Models loaded in the runtime:"));
    for (index, name) in available.iter().enumerate() {
        eprintln!("  {:>2}  {}", index + 1, name);
    }
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        eprint!("Model [1-{}]: ", available.len());
        let _ = std::io::stderr().flush();
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Err(dyn_error_from_message("No model chosen."));
        }
        match pick_model(available, &line) {
            Some(model) => return Ok(model),
            None => eprintln!(
                "{}",
                ansi.dim("Type a number from the list or a model name.")
            ),
        }
    }
}

fn api_error(error: ApiError) -> DynError {
    dyn_error_from_message(error.to_string())
}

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

#[cfg(test)]
mod tests {
    use super::{match_model, not_loaded, pick_model};

    fn loaded() -> Vec<String> {
        vec!["coder".to_string(), "qwen".to_string()]
    }

    #[test]
    fn a_listed_name_matches_in_its_listed_spelling() {
        assert_eq!(match_model(&loaded(), "QWEN").as_deref(), Some("qwen"));
        assert_eq!(match_model(&loaded(), " coder ").as_deref(), Some("coder"));
    }

    #[test]
    fn ids_and_versions_of_listed_models_are_left_to_the_runtime() {
        assert_eq!(match_model(&loaded(), "3").as_deref(), Some("3"));
        assert_eq!(
            match_model(&loaded(), "qwen:1.0").as_deref(),
            Some("qwen:1.0")
        );
        assert_eq!(match_model(&loaded(), "llama:1.0"), None);
        assert_eq!(match_model(&loaded(), "llama"), None);
        assert_eq!(match_model(&loaded(), "  "), None);
    }

    #[test]
    fn the_picker_takes_a_number_or_a_name() {
        assert_eq!(pick_model(&loaded(), "2\n").as_deref(), Some("qwen"));
        assert_eq!(pick_model(&loaded(), "coder").as_deref(), Some("coder"));
        assert_eq!(pick_model(&loaded(), "0"), None);
        assert_eq!(pick_model(&loaded(), "3"), None);
        assert_eq!(pick_model(&loaded(), ""), None);
    }

    #[test]
    fn a_missing_model_names_the_loaded_ones() {
        assert_eq!(
            not_loaded("llama", &loaded()),
            "The model 'llama' is not loaded. Available models: coder, qwen"
        );
        assert_eq!(
            not_loaded("llama", &[]),
            "The model 'llama' is not loaded: no models are loaded."
        );
    }
}
