//! ANSI styling and terminal-capability detection.

use std::borrow::Cow;
use std::io::IsTerminal;

/// Whether standard input is a terminal, so that a question can be asked.
pub fn cli_stdin_is_tty() -> bool {
    #[cfg(unix)]
    {
        std::io::stdin().is_terminal()
    }
    // Prompts have always been offered on other platforms.
    #[cfg(not(unix))]
    {
        true
    }
}

/// Whether standard output is a terminal, as opposed to a pipe or a file.
pub fn stdout_is_terminal() -> bool {
    std::io::stdout().is_terminal()
}

/// How a piece of text is printed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    #[default]
    Plain,
    Bold,
    Dim,
    Teal,
    Green,
    Yellow,
    Red,
}

impl Style {
    fn sgr(self) -> Option<&'static str> {
        match self {
            Self::Plain => None,
            Self::Bold => Some("1"),
            Self::Dim => Some("2"),
            Self::Teal => Some("38;5;43"),
            Self::Green => Some("32"),
            Self::Yellow => Some("33"),
            Self::Red => Some("31"),
        }
    }
}

/// Styles text for one output stream, or leaves it alone when colour is off
/// (`NO_COLOR`, `TERM=dumb`, or the stream is not a terminal).
pub struct Ansi {
    enabled: bool,
}

impl Default for Ansi {
    fn default() -> Self {
        Self::new()
    }
}

impl Ansi {
    /// For standard error, where progress, results and the banner go.
    pub fn new() -> Self {
        Self::with_color(color_enabled_for(&std::io::stderr()))
    }

    /// For standard output, where command results such as tables go.
    pub fn for_stdout() -> Self {
        Self::with_color(color_enabled_for(&std::io::stdout()))
    }

    /// Colour forced on or off, whatever the terminal says.
    pub fn with_color(enabled: bool) -> Self {
        Self { enabled }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// `value` in `style`; unchanged when colour is off or there is nothing
    /// to style.
    pub fn paint<'a>(&self, style: Style, value: &'a str) -> Cow<'a, str> {
        match style.sgr() {
            Some(code) if self.enabled && !value.is_empty() => {
                format!("\x1b[{}m{}\x1b[0m", code, value).into()
            }
            _ => value.into(),
        }
    }

    pub fn teal<'a>(&self, value: &'a str) -> Cow<'a, str> {
        self.paint(Style::Teal, value)
    }

    pub fn green<'a>(&self, value: &'a str) -> Cow<'a, str> {
        self.paint(Style::Green, value)
    }

    pub fn red<'a>(&self, value: &'a str) -> Cow<'a, str> {
        self.paint(Style::Red, value)
    }

    pub fn dim<'a>(&self, value: &'a str) -> Cow<'a, str> {
        self.paint(Style::Dim, value)
    }

    pub fn bold<'a>(&self, value: &'a str) -> Cow<'a, str> {
        self.paint(Style::Bold, value)
    }
}

/// The one colour rule: on when `stream` is a terminal, unless `NO_COLOR` is
/// set or `TERM=dumb`.
fn color_enabled_for(stream: &impl IsTerminal) -> bool {
    std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM").as_deref() != Ok("dumb")
        && stream.is_terminal()
}

#[cfg(test)]
mod tests {
    use super::{Ansi, Style};

    #[test]
    fn colour_off_leaves_the_text_alone() {
        let ansi = Ansi::with_color(false);
        assert_eq!(ansi.teal("kapsl"), "kapsl");
        assert_eq!(ansi.bold("kapsl"), "kapsl");
        assert_eq!(ansi.paint(Style::Yellow, "kapsl"), "kapsl");
    }

    #[test]
    fn colour_on_wraps_the_text_and_resets_after_it() {
        let ansi = Ansi::with_color(true);
        assert_eq!(ansi.green("ok"), "\x1b[32mok\x1b[0m");
        assert_eq!(ansi.dim("note"), "\x1b[2mnote\x1b[0m");
        assert_eq!(ansi.paint(Style::Yellow, "wait"), "\x1b[33mwait\x1b[0m");
    }

    #[test]
    fn plain_and_empty_text_get_no_escape_codes() {
        let ansi = Ansi::with_color(true);
        assert_eq!(ansi.paint(Style::Plain, "ok"), "ok");
        assert_eq!(ansi.red(""), "");
    }
}
