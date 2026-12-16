//! Loading spinner shared by synchronous and asynchronous operations.

use std::future::Future;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::ansi::Ansi;

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// The line a spinner redraws on standard error. The spinner's thread and
/// whoever prints a message both write there, so both go through this.
static SPINNER_LINE: Mutex<SpinnerLine> = Mutex::new(SpinnerLine { width: 0 });

fn spinner_line() -> MutexGuard<'static, SpinnerLine> {
    SPINNER_LINE.lock().unwrap_or_else(PoisonError::into_inner)
}

struct SpinnerLine {
    /// Columns drawn on the line the cursor is on; 0 when no spinner is there.
    width: usize,
}

impl SpinnerLine {
    fn draw(
        &mut self,
        out: &mut impl Write,
        ansi: &Ansi,
        frame: &str,
        label: &str,
    ) -> io::Result<()> {
        self.width = format!("  {frame}  {label}   ").chars().count();
        write!(out, "\r  {}  {}   ", ansi.teal(frame), ansi.dim(label))?;
        out.flush()
    }

    /// Blanks the spinner's line and puts `message` there instead. The spinner
    /// draws itself again on the line below.
    fn print_message(&mut self, out: &mut impl Write, message: &str) -> io::Result<()> {
        if self.width > 0 {
            write!(out, "\r{:width$}\r", "", width = self.width)?;
            self.width = 0;
        }
        writeln!(out, "{message}")
    }

    fn finish(&mut self, out: &mut impl Write, mark: &str, label: &str) -> io::Result<()> {
        self.width = 0;
        writeln!(out, "\r  {mark}  {label}   ")
    }
}

/// Prints `message` on a line of its own on standard error. What runs behind a
/// spinner must print through here: a plain `eprintln!` lands on the spinner's
/// line.
pub fn print_message(message: &str) {
    let _ = spinner_line().print_message(&mut io::stderr().lock(), message);
}

struct Spinner {
    ansi: Ansi,
    label: String,
    running: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Spinner {
    fn start(label: &str) -> Self {
        let ansi = Ansi::new();
        let running = Arc::new(AtomicBool::new(true));
        let spinner_running = Arc::clone(&running);
        let spinner_label = label.to_string();
        let colors_on = ansi.is_enabled();

        let handle = std::thread::spawn(move || {
            let ansi = Ansi::with_color(colors_on);
            let mut index = 0usize;
            while spinner_running.load(Ordering::Relaxed) {
                let frame = SPINNER_FRAMES[index % SPINNER_FRAMES.len()];
                let _ = spinner_line().draw(&mut io::stderr().lock(), &ansi, frame, &spinner_label);
                std::thread::sleep(Duration::from_millis(80));
                index = index.wrapping_add(1);
            }
        });

        Self {
            ansi,
            label: label.to_string(),
            running,
            handle: Some(handle),
        }
    }

    fn finish(mut self, ok: bool) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let mark = if ok {
            self.ansi.green("✓")
        } else {
            self.ansi.red("✗")
        };
        let _ = spinner_line().finish(&mut io::stderr().lock(), &mark, &self.label);
    }
}

/// Runs `action` behind a spinner labelled `label`, then marks it done or
/// failed. With JSON logs there is no spinner, only a log event.
pub fn run_with_loading<T, E, F>(label: &str, action: F) -> Result<T, E>
where
    F: FnOnce() -> Result<T, E>,
{
    if crate::uses_json_format() {
        let result = action();
        tracing::info!(
            operation = label,
            success = result.is_ok(),
            "operation completed"
        );
        return result;
    }
    let spinner = Spinner::start(label);
    let result = action();
    spinner.finish(result.is_ok());
    result
}

/// [`run_with_loading`] for a future.
pub async fn run_with_loading_async<T, E, Fut>(label: &str, future: Fut) -> Result<T, E>
where
    Fut: Future<Output = Result<T, E>>,
{
    if crate::uses_json_format() {
        let result = future.await;
        tracing::info!(
            operation = label,
            success = result.is_ok(),
            "operation completed"
        );
        return result;
    }
    let spinner = Spinner::start(label);
    let result = future.await;
    spinner.finish(result.is_ok());
    result
}

#[cfg(test)]
mod tests {
    use super::{Ansi, SpinnerLine};

    /// The lines a terminal shows after `output`: `\r` goes back to the first
    /// column, and what follows overwrites what was there.
    fn screen(output: &[u8]) -> Vec<String> {
        std::str::from_utf8(output)
            .expect("output is UTF-8")
            .split('\n')
            .map(|line| {
                let mut shown: Vec<char> = Vec::new();
                for part in line.split('\r') {
                    for (column, character) in part.chars().enumerate() {
                        match shown.get_mut(column) {
                            Some(cell) => *cell = character,
                            None => shown.push(character),
                        }
                    }
                }
                shown.into_iter().collect::<String>().trim_end().to_string()
            })
            .collect()
    }

    #[test]
    fn a_message_does_not_share_the_spinner_line() {
        let ansi = Ansi::with_color(false);
        let mut line = SpinnerLine { width: 0 };
        let mut out = Vec::new();
        line.draw(&mut out, &ansi, "⠹", "Uploading package")
            .unwrap();
        line.print_message(&mut out, "  Short").unwrap();
        line.draw(&mut out, &ansi, "⠇", "Uploading package")
            .unwrap();
        line.print_message(&mut out, "  A message longer than the spinner")
            .unwrap();
        line.draw(&mut out, &ansi, "⠏", "Uploading package")
            .unwrap();
        line.finish(&mut out, "✓", "Uploading package").unwrap();

        assert_eq!(
            screen(&out),
            [
                "  Short",
                "  A message longer than the spinner",
                "  ✓  Uploading package",
                "",
            ]
        );
    }

    #[test]
    fn without_a_spinner_a_message_is_printed_as_it_is() {
        let mut line = SpinnerLine { width: 0 };
        let mut out = Vec::new();
        line.print_message(&mut out, "  Waiting").unwrap();
        assert_eq!(out, b"  Waiting\n");
    }

    #[test]
    fn a_message_after_the_spinner_is_done_leaves_its_result_alone() {
        let ansi = Ansi::with_color(false);
        let mut line = SpinnerLine { width: 0 };
        let mut out = Vec::new();
        line.draw(&mut out, &ansi, "⠹", "Uploading package")
            .unwrap();
        line.finish(&mut out, "✓", "Uploading package").unwrap();
        line.print_message(&mut out, "  Done").unwrap();
        assert_eq!(screen(&out), ["  ✓  Uploading package", "  Done", ""]);
    }
}
