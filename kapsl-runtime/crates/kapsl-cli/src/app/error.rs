//! Application-level error construction and reporting.

use crate::DynError;

pub(crate) fn dyn_error_from_message(message: impl Into<String>) -> DynError {
    Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        message.into(),
    ))
}

/// An error as one line for the person: its message, then each cause that
/// the message does not already include.
pub(crate) fn error_report(error: &(dyn std::error::Error + 'static)) -> String {
    let mut report = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !report.contains(&cause_text) {
            report.push_str(": ");
            report.push_str(&cause_text);
        }
        source = cause.source();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::{dyn_error_from_message, error_report};

    #[derive(Debug)]
    struct Wrapped {
        message: &'static str,
        cause: std::io::Error,
    }

    impl std::fmt::Display for Wrapped {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.message)
        }
    }

    impl std::error::Error for Wrapped {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.cause)
        }
    }

    #[test]
    fn a_message_is_reported_as_it_is() {
        let error = dyn_error_from_message("The model 'llama' is not loaded.");
        assert_eq!(
            error_report(error.as_ref()),
            "The model 'llama' is not loaded."
        );
    }

    #[test]
    fn causes_the_message_leaves_out_are_added_once() {
        let error = Wrapped {
            message: "cannot read the manifest",
            cause: std::io::Error::other("permission denied"),
        };
        assert_eq!(
            error_report(&error),
            "cannot read the manifest: permission denied"
        );
        let repeated = Wrapped {
            message: "cannot read the manifest: permission denied",
            cause: std::io::Error::other("permission denied"),
        };
        assert_eq!(
            error_report(&repeated),
            "cannot read the manifest: permission denied"
        );
    }
}
