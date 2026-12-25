//! Helpers shared by the command tests.

use kapsl_backend_host::BackendOffer;
use kapsl_engine_core::runtime::resources::Placement;
use kapsl_terminal::prompt::Choice;

/// `text` without its ANSI colour codes, to compare what a person sees.
pub(super) fn strip_ansi(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            chars.by_ref().find(|c| *c == 'm');
        } else {
            out.push(c);
        }
    }
    out
}

/// A backend whose packs serve the model, as `backends_serving` offers it.
pub(super) fn offer(backend: &str, aliases: &[&str], placements: &[Placement]) -> BackendOffer {
    BackendOffer {
        backend: backend.to_string(),
        aliases: aliases.iter().map(|alias| alias.to_string()).collect(),
        placements: placements.to_vec(),
    }
}

/// What a person picks from, of a list question's answers.
pub(super) fn labels(choices: &[Choice]) -> Vec<&str> {
    choices.iter().map(|choice| choice.label.as_str()).collect()
}
