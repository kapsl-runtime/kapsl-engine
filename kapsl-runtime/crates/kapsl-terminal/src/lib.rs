//! Terminal presentation for the `kapsl` command line and for the features
//! that talk to the person running it: ANSI styling, the loading spinner and
//! terminal detection.

mod ansi;
mod progress;

pub use ansi::{cli_stdin_is_tty, Ansi};
pub use progress::{run_with_loading, run_with_loading_async};

/// Whether logs are written as JSON (`KAPSL_LOG_FORMAT=json`). What is meant
/// for a person, such as the spinner and the startup banner, is then reported
/// as log events.
pub fn uses_json_format() -> bool {
    std::env::var("KAPSL_LOG_FORMAT").is_ok_and(|format| format == "json")
}
