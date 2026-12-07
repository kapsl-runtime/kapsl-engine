//! ANSI styling and terminal-capability detection.

/// Whether standard input is a terminal, so that a question can be asked.
pub fn cli_stdin_is_tty() -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        libc_isatty(std::io::stdin().as_raw_fd())
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Styles text for standard error, or leaves it alone when colour is off
/// (`NO_COLOR`, `TERM=dumb`, or standard error is not a terminal).
pub struct Ansi {
    enabled: bool,
}

impl Default for Ansi {
    fn default() -> Self {
        Self::new()
    }
}

impl Ansi {
    pub fn new() -> Self {
        Self {
            enabled: cli_color_enabled(),
        }
    }

    /// Colour forced on or off, whatever the terminal says.
    pub fn with_color(enabled: bool) -> Self {
        Self { enabled }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn teal<'a>(&self, value: &'a str) -> std::borrow::Cow<'a, str> {
        if self.enabled {
            format!("\x1b[38;5;43m{}\x1b[0m", value).into()
        } else {
            value.into()
        }
    }

    pub fn green<'a>(&self, value: &'a str) -> std::borrow::Cow<'a, str> {
        if self.enabled {
            format!("\x1b[32m{}\x1b[0m", value).into()
        } else {
            value.into()
        }
    }

    pub fn red<'a>(&self, value: &'a str) -> std::borrow::Cow<'a, str> {
        if self.enabled {
            format!("\x1b[31m{}\x1b[0m", value).into()
        } else {
            value.into()
        }
    }

    pub fn dim<'a>(&self, value: &'a str) -> std::borrow::Cow<'a, str> {
        if self.enabled {
            format!("\x1b[2m{}\x1b[0m", value).into()
        } else {
            value.into()
        }
    }

    pub fn bold<'a>(&self, value: &'a str) -> std::borrow::Cow<'a, str> {
        if self.enabled {
            format!("\x1b[1m{}\x1b[0m", value).into()
        } else {
            value.into()
        }
    }
}

fn cli_color_enabled() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if std::env::var("TERM").as_deref() == Ok("dumb") {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        libc_isatty(std::io::stderr().as_raw_fd())
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(unix)]
fn libc_isatty(fd: i32) -> bool {
    unsafe extern "C" {
        fn isatty(fd: i32) -> i32;
    }
    unsafe { isatty(fd) != 0 }
}

#[cfg(test)]
mod tests {
    use super::Ansi;

    #[test]
    fn colour_off_leaves_the_text_alone() {
        let ansi = Ansi::with_color(false);
        assert_eq!(ansi.teal("kapsl"), "kapsl");
        assert_eq!(ansi.bold("kapsl"), "kapsl");
    }

    #[test]
    fn colour_on_wraps_the_text_and_resets_after_it() {
        let ansi = Ansi::with_color(true);
        assert_eq!(ansi.green("ok"), "\x1b[32mok\x1b[0m");
        assert_eq!(ansi.dim("note"), "\x1b[2mnote\x1b[0m");
    }
}
