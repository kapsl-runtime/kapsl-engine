//! How a command prints its result on standard output.

use crate::ansi::{stdout_is_terminal, Ansi};

/// A command's result is written for whoever reads standard output. On a
/// terminal it is `decorated` for a person: titles, status markers, summary
/// lines. Piped or redirected it stays plain, in the form scripts already
/// read. Colour is decided separately by `ansi` (`NO_COLOR` keeps the
/// decoration but drops the colour).
pub struct Output {
    pub decorated: bool,
    pub ansi: Ansi,
}

impl Output {
    pub fn for_stdout() -> Self {
        Self {
            decorated: stdout_is_terminal(),
            ansi: Ansi::for_stdout(),
        }
    }

    /// What a pipe or a file gets.
    pub fn plain() -> Self {
        Self {
            decorated: false,
            ansi: Ansi::with_color(false),
        }
    }

    /// What a terminal gets, with colour on or off.
    pub fn decorated(color: bool) -> Self {
        Self {
            decorated: true,
            ansi: Ansi::with_color(color),
        }
    }
}
