//! Process-wide logging for runtime, transports, and dependency diagnostics.
//!
//! Libraries emit events; only the executable installs the subscriber. The
//! subscriber also bridges `log` records, so existing SDK logs use this sink.

use std::io;
use tracing::Subscriber;
use tracing_subscriber::fmt::{self, MakeWriter};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{prelude::*, EnvFilter, Layer};

pub(crate) fn init() -> Result<(), crate::DynError> {
    let format = std::env::var("KAPSL_LOG_FORMAT").unwrap_or_else(|_| "text".to_string());
    let json = match format.as_str() {
        "text" => false,
        "json" => true,
        _ => return Err("KAPSL_LOG_FORMAT must be 'text' or 'json'".into()),
    };
    // Do not interpret field-value filter expressions as regular expressions.
    let filter = EnvFilter::builder()
        .with_regex(false)
        .with_default_directive(tracing::Level::WARN.into())
        .from_env()?;
    let name_sources = names_sources(std::env::var("RUST_LOG").ok().as_deref());
    tracing_subscriber::registry()
        .with(filter)
        .with(event_layer(json, name_sources, io::stderr))
        .try_init()?;
    Ok(())
}

/// Whether a text line names the source of its event, such as
/// `kapsl::app::config::runtime`: only for someone who set `RUST_LOG`
/// (`filter`), whose directives use those names. To anyone else the name says
/// nothing.
fn names_sources(filter: Option<&str>) -> bool {
    filter.is_some_and(|filter| !filter.trim().is_empty())
}

/// Writes each event to `writer`, as a line of text or of JSON. A JSON line
/// always has the source of its event, as `target`.
fn event_layer<S, W>(json: bool, name_sources: bool, writer: W) -> Box<dyn Layer<S> + Send + Sync>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    let layer = fmt::layer::<S>().with_ansi(false).with_writer(writer);
    if json {
        layer.json().boxed()
    } else {
        layer.with_target(name_sources).boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Sink(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Sink {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// The line a warning of this module is written as.
    fn warning(json: bool, name_sources: bool) -> String {
        let sink = Sink::default();
        let writer = sink.clone();
        let subscriber =
            tracing_subscriber::registry()
                .with(event_layer(json, name_sources, move || writer.clone()));
        tracing::subscriber::with_default(subscriber, || tracing::warn!("the disk is full"));
        let written = sink.0.lock().unwrap().clone();
        String::from_utf8(written).unwrap()
    }

    #[test]
    fn only_a_log_filter_brings_the_sources_into_text_lines() {
        assert!(!names_sources(None));
        assert!(!names_sources(Some(" ")));
        assert!(names_sources(Some("warn")));
        assert!(names_sources(Some("warn,kapsl::access=info")));
    }

    #[test]
    fn a_text_line_names_its_source_only_when_asked() {
        let source = module_path!();
        let plain = warning(false, false);
        assert!(plain.ends_with(" WARN the disk is full\n"), "{plain}");
        let named = warning(false, true);
        assert!(
            named.ends_with(&format!(" WARN {source}: the disk is full\n")),
            "{named}"
        );
        // A log tool reads JSON lines, and filters on the source.
        let json: serde_json::Value = serde_json::from_str(&warning(true, false)).unwrap();
        assert_eq!(json["target"], source);
        assert_eq!(json["fields"]["message"], "the disk is full");
    }
}
