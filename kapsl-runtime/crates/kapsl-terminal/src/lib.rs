//! Terminal presentation for the `kapsl` command line and for the features
//! that talk to the person running it: ANSI styling, aligned tables, the
//! loading spinner, questions with answers to pick and terminal detection.

mod ansi;
mod output;
mod progress;
pub mod prompt;
mod table;

pub use ansi::{stdout_is_terminal, Ansi, Style};
pub use output::Output;
pub use progress::{print_message, run_with_loading, run_with_loading_async};
pub use table::{Align, Cell, Table};

/// Whether logs are written as JSON (`KAPSL_LOG_FORMAT=json`). What is meant
/// for a person, such as the spinner and the startup banner, is then reported
/// as log events.
pub fn uses_json_format() -> bool {
    std::env::var("KAPSL_LOG_FORMAT").is_ok_and(|format| format == "json")
}
