//! Questions asked of the person at the terminal: one answer picked from a
//! list with the arrow keys and Enter, or a line of text with a default.
//!
//! Questions are drawn on standard error, like everything else the command
//! line tells a person, so standard output keeps a command's results. Esc and
//! Ctrl-C cancel a question and leave the terminal as it was. Keys are read
//! through the `console` crate, which reads Ctrl-C as a key on Linux, macOS
//! and Windows, so a cancelled question never leaves the cursor hidden.

use std::fmt;
use std::io::{self, IsTerminal};

use console::{Key, Term};

use crate::ansi::Ansi;

/// The most answers of a list shown at once; the list scrolls past them.
const MOST_SHOWN: usize = 10;

/// Whether a question can be asked: standard input and standard error are
/// both terminals. Without them a command takes its defaults, as in a pipe
/// or on CI.
pub fn can_ask() -> bool {
    io::stdin().is_terminal() && io::stderr().is_terminal()
}

/// Why a question has no answer.
#[derive(Debug)]
pub enum PromptError {
    /// The person pressed Esc or Ctrl-C.
    Cancelled,
    /// The terminal could not be read or written.
    Io(io::Error),
}

impl fmt::Display for PromptError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => formatter.write_str("cancelled"),
            Self::Io(error) => write!(formatter, "cannot ask at the terminal: {error}"),
        }
    }
}

impl std::error::Error for PromptError {}

impl From<io::Error> for PromptError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// One answer of a list: what is picked, and a short note shown beside it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Choice {
    pub label: String,
    pub note: String,
}

impl Choice {
    pub fn new(label: impl Into<String>, note: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            note: note.into(),
        }
    }
}

/// Ask `question` and let the person pick one of `choices`: the arrow keys
/// move, Enter picks. The answer at `default` is marked first. Returns the
/// index of the answer.
pub fn select(question: &str, choices: &[Choice], default: usize) -> Result<usize, PromptError> {
    if choices.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{question}` has no answers to pick from"),
        )
        .into());
    }
    let term = terminal()?;
    term.hide_cursor()?;
    let answer = pick(&term, question, choices, default.min(choices.len() - 1));
    let _ = term.show_cursor();
    answer
}

fn pick(
    term: &Term,
    question: &str,
    choices: &[Choice],
    mut current: usize,
) -> Result<usize, PromptError> {
    let ansi = Ansi::new();
    // A terminal that reports no size is taken to be narrow, not empty.
    let width = usize::from(term.size().1).max(20);
    let mut drawn = 0;
    loop {
        term.clear_last_lines(drawn)?;
        let lines = select_lines(&ansi, question, choices, current, width);
        for line in &lines {
            term.write_line(line)?;
        }
        drawn = lines.len();
        match term.read_key_raw()? {
            Key::ArrowUp | Key::BackTab | Key::Char('k') => {
                current = current.checked_sub(1).unwrap_or(choices.len() - 1);
            }
            Key::ArrowDown | Key::Tab | Key::Char('j') => {
                current = (current + 1) % choices.len();
            }
            Key::Home | Key::PageUp => current = 0,
            Key::End | Key::PageDown => current = choices.len() - 1,
            Key::Enter => {
                term.clear_last_lines(drawn)?;
                term.write_line(&answered_line(&ansi, question, &choices[current].label))?;
                return Ok(current);
            }
            Key::Escape | Key::CtrlC => {
                term.clear_last_lines(drawn)?;
                term.write_line(&cancelled_line(&ansi, question))?;
                return Err(PromptError::Cancelled);
            }
            _ => {}
        }
    }
}

/// Ask `question` for a line of text. An empty answer is `default`. An
/// answer `check` refuses is shown with the reason, and asked again.
pub fn input(
    question: &str,
    default: &str,
    check: impl Fn(&str) -> Result<(), String>,
) -> Result<String, PromptError> {
    let term = terminal()?;
    let ansi = Ansi::new();
    let mut typed = String::new();
    let mut problem: Option<String> = None;
    // The reason an answer was refused is drawn on the line above the
    // question, so that the cursor stays where the text is typed.
    let mut problem_drawn = false;
    let clear = |problem_drawn: bool| -> io::Result<()> {
        term.clear_line()?;
        if problem_drawn {
            term.clear_last_lines(1)?;
        }
        Ok(())
    };
    loop {
        clear(problem_drawn)?;
        if let Some(problem) = &problem {
            term.write_line(&format!("  {}", ansi.red(problem)))?;
        }
        problem_drawn = problem.is_some();
        term.write_str(&input_line(&ansi, question, default, &typed))?;
        match term.read_key_raw()? {
            Key::Char(character) if !character.is_control() => {
                typed.push(character);
                problem = None;
            }
            Key::Backspace => {
                typed.pop();
            }
            Key::Enter => {
                let answer = match typed.trim() {
                    "" => default.trim(),
                    typed => typed,
                };
                match check(answer) {
                    Ok(()) => {
                        clear(problem_drawn)?;
                        term.write_line(&answered_line(&ansi, question, answer))?;
                        return Ok(answer.to_string());
                    }
                    Err(reason) => problem = Some(reason),
                }
            }
            Key::Escape | Key::CtrlC => {
                clear(problem_drawn)?;
                term.write_line(&cancelled_line(&ansi, question))?;
                return Err(PromptError::Cancelled);
            }
            _ => {}
        }
    }
}

/// Standard error, where questions are asked, when it is a terminal.
fn terminal() -> Result<Term, PromptError> {
    let term = Term::stderr();
    if term.is_term() {
        Ok(term)
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotConnected,
            "standard error is not a terminal",
        )
        .into())
    }
}

/// The lines of a list question: the question, then the answers around
/// `current`, each cut to `width` columns so that none wraps.
fn select_lines(
    ansi: &Ansi,
    question: &str,
    choices: &[Choice],
    current: usize,
    width: usize,
) -> Vec<String> {
    let mut lines = vec![format!(
        "{} {} {}",
        ansi.teal("?"),
        ansi.bold(question),
        ansi.dim("› ↑/↓ to move, Enter to pick, Esc to cancel")
    )];
    let label_width = choices
        .iter()
        .map(|choice| choice.label.chars().count())
        .max()
        .unwrap_or(0);
    let (first, end) = window(choices.len(), current, MOST_SHOWN);
    for (index, choice) in choices.iter().enumerate().take(end).skip(first) {
        let label = format!("{:<label_width$}", choice.label);
        let line = if index == current {
            format!(
                "{} {}  {}",
                ansi.teal("❯"),
                ansi.teal(&label),
                ansi.dim(&choice.note)
            )
        } else {
            format!("  {label}  {}", ansi.dim(&choice.note))
        };
        lines.push(line.trim_end().to_string());
    }
    if choices.len() > MOST_SHOWN {
        lines.push(format!(
            "  {}",
            ansi.dim(&format!("{} of {}", current + 1, choices.len()))
        ));
    }
    lines
        .into_iter()
        .map(|line| console::truncate_str(&line, width.saturating_sub(1), "…").into_owned())
        .collect()
}

/// The answers shown of `len`: `most` of them around `current`, as the range
/// `first..end`.
fn window(len: usize, current: usize, most: usize) -> (usize, usize) {
    if len <= most {
        return (0, len);
    }
    let first = current.saturating_sub(most / 2).min(len - most);
    (first, first + most)
}

fn input_line(ansi: &Ansi, question: &str, default: &str, typed: &str) -> String {
    let default = if default.is_empty() {
        String::new()
    } else {
        format!(" {}", ansi.dim(&format!("({default})")))
    };
    format!(
        "{} {}{default} {} {typed}",
        ansi.teal("?"),
        ansi.bold(question),
        ansi.dim("›")
    )
}

/// The marks of a question that was answered and of one that was cancelled,
/// as a finished spinner has them. Their heavy forms, U+2714 and U+2716, are
/// emoji: Windows Terminal draws those over the space that follows, and in
/// colors of its own.
const ANSWERED: &str = "✓";
const CANCELLED: &str = "✗";

fn answered_line(ansi: &Ansi, question: &str, answer: &str) -> String {
    format!(
        "{} {} {} {}",
        ansi.green(ANSWERED),
        ansi.bold(question),
        ansi.dim("·"),
        ansi.teal(answer)
    )
}

fn cancelled_line(ansi: &Ansi, question: &str) -> String {
    format!("{} {}", ansi.red(CANCELLED), ansi.bold(question))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choices(count: usize) -> Vec<Choice> {
        (0..count)
            .map(|index| Choice::new(format!("answer-{index}"), format!("note {index}")))
            .collect()
    }

    #[test]
    fn a_list_marks_the_current_answer_and_aligns_the_notes() {
        let ansi = Ansi::with_color(false);
        let listed = [
            Choice::new("auto", "the engine picks"),
            Choice::new("llama-cpp", "native or process"),
            Choice::new("onnx", ""),
        ];
        assert_eq!(
            select_lines(&ansi, "Serving backend", &listed, 1, 200),
            [
                "? Serving backend › ↑/↓ to move, Enter to pick, Esc to cancel",
                "  auto       the engine picks",
                "❯ llama-cpp  native or process",
                "  onnx",
            ]
        );
    }

    #[test]
    fn a_long_list_scrolls_and_no_line_is_wider_than_the_terminal() {
        let ansi = Ansi::with_color(false);
        let lines = select_lines(&ansi, "Model file", &choices(30), 20, 200);
        // The question, ten answers and where the list is.
        assert_eq!(lines.len(), 12);
        assert_eq!(lines[1], "  answer-15  note 15");
        assert_eq!(lines[6], "❯ answer-20  note 20");
        assert_eq!(lines[11], "  21 of 30");

        for line in select_lines(&ansi, "Model file", &choices(3), 0, 12) {
            assert!(console::measure_text_width(&line) <= 11, "{line}");
        }
    }

    #[test]
    fn the_window_stays_inside_the_list() {
        assert_eq!(window(3, 2, 10), (0, 3));
        assert_eq!(window(30, 0, 10), (0, 10));
        assert_eq!(window(30, 20, 10), (15, 25));
        assert_eq!(window(30, 29, 10), (20, 30));
    }

    #[test]
    fn a_text_question_shows_its_default_and_what_was_typed() {
        let ansi = Ansi::with_color(false);
        assert_eq!(
            input_line(&ansi, "Project name", "qwen", ""),
            "? Project name (qwen) › "
        );
        assert_eq!(
            input_line(&ansi, "Project name", "qwen", "my-model"),
            "? Project name (qwen) › my-model"
        );
        assert_eq!(input_line(&ansi, "Output", "", "x"), "? Output › x");
        assert_eq!(
            answered_line(&ansi, "Project name", "qwen"),
            "✓ Project name · qwen"
        );
        assert_eq!(cancelled_line(&ansi, "Project name"), "✗ Project name");
    }
}
