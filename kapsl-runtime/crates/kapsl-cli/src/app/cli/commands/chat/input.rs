//! What a line typed at the chat prompt means.
//!
//! A line starting with `/` is a command; anything else is a message. A
//! message can span lines between `"""` marks, for pasting code or text with
//! blank lines; commands are not recognised inside such a block.

/// The help text shown by `/help`.
pub(super) const HELP: &str = "\
Commands:
  /models           list the models the runtime serves
  /model [NAME]     show the current model, or switch to NAME (starts a new conversation)
  /system [TEXT]    show the system prompt, or set it to TEXT
  /system clear     remove the system prompt
  /reset            forget the conversation (model and system prompt stay)
  /help             show this help
  /bye              leave (also /exit, /quit, Ctrl+D)

Write \"\"\" to start and end a message that spans several lines.
Ctrl+C stops a reply; at the prompt it leaves.";

#[derive(Debug, PartialEq, Eq)]
pub(super) enum SystemChange {
    Show,
    Set(String),
    Clear,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Command {
    Help,
    Models,
    /// `None` shows the current model.
    Model(Option<String>),
    System(SystemChange),
    Reset,
    Exit,
    Unknown(String),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Input {
    Message(String),
    Command(Command),
    /// Nothing to do: a blank line, or a line inside a `"""` block.
    Nothing,
}

const BLOCK_MARK: &str = "\"\"\"";

/// Turns typed lines into [`Input`], holding a `"""` block until it closes.
#[derive(Debug, Default)]
pub(super) struct LineReader {
    block: Option<String>,
}

impl LineReader {
    /// Whether a `"""` block is open, so the prompt can say so.
    pub(super) fn in_block(&self) -> bool {
        self.block.is_some()
    }

    /// The meaning of one line, without its line ending.
    pub(super) fn feed(&mut self, line: &str) -> Input {
        if let Some(mut block) = self.block.take() {
            return match line.trim_end().strip_suffix(BLOCK_MARK) {
                Some(last) => {
                    block.push_str(last);
                    message(block)
                }
                None => {
                    block.push_str(line);
                    block.push('\n');
                    self.block = Some(block);
                    Input::Nothing
                }
            };
        }

        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(BLOCK_MARK) {
            // `"""one line"""` is a complete message.
            if let Some(inner) = rest.strip_suffix(BLOCK_MARK) {
                return message(inner.to_string());
            }
            let mut block = String::new();
            if !rest.is_empty() {
                block.push_str(rest);
                block.push('\n');
            }
            self.block = Some(block);
            return Input::Nothing;
        }
        if trimmed.starts_with('/') {
            return Input::Command(parse_command(trimmed));
        }
        message(trimmed.to_string())
    }
}

fn message(text: String) -> Input {
    let text = text.trim().to_string();
    if text.is_empty() {
        Input::Nothing
    } else {
        Input::Message(text)
    }
}

fn parse_command(line: &str) -> Command {
    let (name, argument) = match line.split_once(char::is_whitespace) {
        Some((name, rest)) => (name, rest.trim()),
        None => (line, ""),
    };
    let argument = (!argument.is_empty()).then(|| argument.to_string());
    match name {
        "/help" | "/?" => Command::Help,
        "/models" => Command::Models,
        "/model" => Command::Model(argument),
        "/system" => Command::System(match argument {
            None => SystemChange::Show,
            Some(text) if text == "clear" => SystemChange::Clear,
            Some(text) => SystemChange::Set(text),
        }),
        "/reset" | "/clear" => Command::Reset,
        "/bye" | "/exit" | "/quit" => Command::Exit,
        other => Command::Unknown(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{Command, Input, LineReader, SystemChange};

    fn feed(lines: &[&str]) -> Vec<Input> {
        let mut reader = LineReader::default();
        lines.iter().map(|line| reader.feed(line)).collect()
    }

    fn command(line: &str) -> Command {
        match LineReader::default().feed(line) {
            Input::Command(command) => command,
            other => panic!("{line:?} should be a command, got {other:?}"),
        }
    }

    #[test]
    fn plain_lines_are_trimmed_messages_and_blank_lines_do_nothing() {
        assert_eq!(
            feed(&["  hello there ", "", "   "]),
            vec![
                Input::Message("hello there".to_string()),
                Input::Nothing,
                Input::Nothing
            ]
        );
    }

    #[test]
    fn commands_and_their_aliases() {
        assert_eq!(command("/help"), Command::Help);
        assert_eq!(command("/?"), Command::Help);
        assert_eq!(command("/models"), Command::Models);
        assert_eq!(command("/model"), Command::Model(None));
        assert_eq!(
            command("/model  coder:1.0 "),
            Command::Model(Some("coder:1.0".to_string()))
        );
        assert_eq!(command("/reset"), Command::Reset);
        assert_eq!(command("/clear"), Command::Reset);
        for exit in ["/bye", "/exit", "/quit"] {
            assert_eq!(command(exit), Command::Exit);
        }
        assert_eq!(
            command("/frobnicate x"),
            Command::Unknown("/frobnicate".to_string())
        );
    }

    #[test]
    fn the_system_command_shows_sets_and_clears() {
        assert_eq!(command("/system"), Command::System(SystemChange::Show));
        assert_eq!(
            command("/system Answer in French."),
            Command::System(SystemChange::Set("Answer in French.".to_string()))
        );
        assert_eq!(
            command("/system clear"),
            Command::System(SystemChange::Clear)
        );
    }

    #[test]
    fn a_block_keeps_its_lines_until_it_closes() {
        let mut reader = LineReader::default();
        assert_eq!(reader.feed("\"\"\"Explain this:"), Input::Nothing);
        assert!(reader.in_block());
        assert_eq!(reader.feed("fn main() {"), Input::Nothing);
        assert_eq!(reader.feed(""), Input::Nothing);
        assert_eq!(reader.feed("/model not-a-command"), Input::Nothing);
        assert_eq!(
            reader.feed("}\"\"\""),
            Input::Message("Explain this:\nfn main() {\n\n/model not-a-command\n}".to_string())
        );
        assert!(!reader.in_block());
    }

    #[test]
    fn a_block_on_one_line_is_one_message() {
        assert_eq!(
            feed(&["\"\"\"just this\"\"\""]),
            vec![Input::Message("just this".to_string())]
        );
    }

    #[test]
    fn an_empty_block_sends_nothing() {
        assert_eq!(
            feed(&["\"\"\"", "   ", "\"\"\""]),
            vec![Input::Nothing, Input::Nothing, Input::Nothing]
        );
    }
}
