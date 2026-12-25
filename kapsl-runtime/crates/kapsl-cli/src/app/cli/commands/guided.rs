//! What the guided `kapsl build` and `kapsl run` share: when they may ask,
//! how a cancelled question ends the command, the serving backend and
//! placement questions, and the command line that does the same without
//! questions.

use crate::app::config::constants::YES_ENV;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_backend_host::BackendOffer;
use kapsl_engine_core::runtime::config::env_flag;
use kapsl_engine_core::runtime::model::BackendRequest;
use kapsl_engine_core::runtime::resources::Placement;
use kapsl_terminal::prompt::{self, Choice, PromptError};
use kapsl_terminal::{run_with_loading, Ansi};

/// Whether a command may ask its questions: not with `--yes` (`yes`) or
/// `KAPSL_YES`, and only when standard input and standard error are both
/// terminals. Anywhere else, in a pipe, on CI or under a service, a command
/// asks nothing and does what it did before it had questions.
pub(crate) fn may_ask(yes: bool) -> bool {
    !yes && !env_flag(YES_ENV) && prompt::can_ask()
}

/// The answer of a question, or the error that ends the command: Esc or
/// Ctrl-C ends it with `cancelled`, which says what was left undone.
pub(super) fn answered<T>(answer: Result<T, PromptError>, cancelled: &str) -> Result<T, DynError> {
    answer.map_err(|error| match error {
        PromptError::Cancelled => dyn_error_from_message(cancelled),
        PromptError::Io(error) => error.into(),
    })
}

/// What `read` reads of the backend packs, behind a spinner. `None`, with a
/// note, when the packs cannot be listed, for example offline with no copy
/// of the signed index.
pub(super) fn read_offers<T>(read: impl FnOnce() -> Result<T, DynError>) -> Option<T> {
    match run_with_loading("Reading the backend packs", || {
        read().map_err(|error| error.to_string())
    }) {
        Ok(offers) => Some(offers),
        Err(error) => {
            eprintln!(
                "  {}",
                Ansi::new().dim(&format!("The backend packs cannot be listed: {error}"))
            );
            None
        }
    }
}

/// The backends to pick from, `auto` first and marked: then each backend
/// with a pack that serves the model, in `placement` when one is given.
pub(super) fn backend_choices(
    offers: &[BackendOffer],
    placement: Option<Placement>,
) -> Vec<Choice> {
    let mut choices = vec![Choice::new(
        BackendRequest::Auto.as_str(),
        "the engine picks the pack that fits the host it runs on",
    )];
    choices.extend(
        offers
            .iter()
            .filter(|offer| placement.is_none_or(|placement| offer.placements.contains(&placement)))
            .map(|offer| {
                Choice::new(
                    offer.backend.as_str(),
                    format!("runs {}", placements_named(&offer.placements)),
                )
            }),
    );
    choices
}

/// Where the packs of `backend` run, as `offers` say. `None` under `auto`,
/// where the pack is chosen when the model is loaded, and for a backend no
/// pack offers.
pub(super) fn placements_of<'a>(
    offers: &'a [BackendOffer],
    backend: &BackendRequest,
) -> Option<&'a [Placement]> {
    let id = backend.pack_id()?;
    offers
        .iter()
        .find(|offer| offer.is_named(id))
        .map(|offer| offer.placements.as_slice())
}

/// The placements to pick from for `backend`, the first marked. `None` when
/// there is nothing to choose: under `auto` the pack is chosen where the
/// model is loaded, and a backend whose packs run in one placement runs there
/// anyway.
pub(super) fn placement_choices(
    offers: &[BackendOffer],
    backend: &BackendRequest,
) -> Option<Vec<Placement>> {
    let placements = placements_of(offers, backend)?;
    (placements.len() > 1).then(|| placements.to_vec())
}

/// The placement question's answers: each placement, with where it runs.
pub(super) fn placement_answers(placements: &[Placement]) -> Vec<Choice> {
    placements
        .iter()
        .map(|placement| Choice::new(placement.as_str(), placement.described()))
        .collect()
}

/// `native or process`, for a backend's note.
pub(super) fn placements_named(placements: &[Placement]) -> String {
    let names: Vec<&str> = placements
        .iter()
        .map(|placement| placement.as_str())
        .collect();
    match names.split_last() {
        None => "nowhere this engine knows".to_string(),
        Some((last, [])) => last.to_string(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
    }
}

/// Where a model runs, for a summary: its backend and placement, when they
/// are named.
pub(super) fn runs_on(backend: Option<&BackendRequest>, placement: Option<Placement>) -> String {
    match (backend, placement) {
        (Some(BackendRequest::Pack(id)), Some(placement)) => {
            format!("{id}, {}", placement.as_str())
        }
        (Some(BackendRequest::Pack(id)), None) => format!("{id}, where its pack runs"),
        (_, Some(placement)) => format!("auto, {}", placement.as_str()),
        (_, None) => "auto, chosen when the model is loaded".to_string(),
    }
}

/// The command line `kapsl` followed by `words`, each as a shell reads it
/// back.
pub(super) fn command_line<S: AsRef<str>>(words: impl IntoIterator<Item = S>) -> String {
    let mut line = "kapsl".to_string();
    for word in words {
        line.push(' ');
        line.push_str(&quoted(word.as_ref()));
    }
    line
}

/// `word` as a shell reads it back: as it is when no shell treats any of its
/// characters specially, else in single quotes.
fn quoted(word: &str) -> String {
    let plain = !word.is_empty()
        && word.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || "-_./:=+".contains(character)
                || (cfg!(windows) && character == '\\')
        });
    if plain {
        word.to_string()
    } else if cfg!(windows) {
        // PowerShell doubles a quote inside single quotes.
        format!("'{}'", word.replace('\'', "''"))
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::cli::commands::test_support::{labels, offer};

    #[test]
    fn yes_asks_nothing_anywhere() {
        assert!(!may_ask(true));
    }

    #[test]
    fn the_backends_are_auto_and_the_ones_with_a_pack_for_the_model() {
        let offers = [
            offer(
                "llama-cpp",
                &["llama.cpp", "llama_cpp"],
                &[Placement::Native, Placement::Process],
            ),
            offer("vllm", &[], &[Placement::Process]),
        ];
        let choices = backend_choices(&offers, None);
        assert_eq!(labels(&choices), ["auto", "llama-cpp", "vllm"]);
        assert_eq!(choices[1].note, "runs native or process");
        assert_eq!(choices[2].note, "runs process");
        // --placement keeps the backends that run there.
        let choices = backend_choices(&offers, Some(Placement::Native));
        assert_eq!(labels(&choices), ["auto", "llama-cpp"]);
        let choices = backend_choices(&offers, Some(Placement::Container));
        assert_eq!(labels(&choices), ["auto"]);
    }

    #[test]
    fn a_placement_is_asked_only_where_a_backend_runs_in_several() {
        let offers = [
            offer(
                "llama-cpp",
                &["llama_cpp"],
                &[Placement::Native, Placement::Process],
            ),
            offer("vllm", &[], &[Placement::Process]),
            offer(
                "transformers",
                &[],
                &[Placement::Process, Placement::Container],
            ),
        ];
        // A backend is found by an alias too.
        let llama = BackendRequest::parse("llama_cpp").unwrap();
        assert_eq!(
            placement_choices(&offers, &llama),
            Some(vec![Placement::Native, Placement::Process])
        );
        let transformers = BackendRequest::parse("transformers").unwrap();
        assert_eq!(
            placement_choices(&offers, &transformers),
            Some(vec![Placement::Process, Placement::Container])
        );
        assert_eq!(
            labels(&placement_answers(&[
                Placement::Process,
                Placement::Container
            ])),
            ["process", "container"]
        );
        // vllm runs in a process only, auto leaves the choice to the load,
        // and a backend no pack offers has nothing to choose from.
        let vllm = BackendRequest::parse("vllm").unwrap();
        assert_eq!(
            placements_of(&offers, &vllm),
            Some(&[Placement::Process][..])
        );
        assert_eq!(placement_choices(&offers, &vllm), None);
        assert_eq!(placement_choices(&offers, &BackendRequest::Auto), None);
        let unknown = BackendRequest::parse("nobody").unwrap();
        assert_eq!(placements_of(&offers, &unknown), None);
        assert_eq!(placement_choices(&offers, &unknown), None);

        assert_eq!(placements_named(&[Placement::Process]), "process");
        assert_eq!(
            placements_named(&Placement::ALL),
            "native, process or container"
        );
    }

    #[test]
    fn a_summary_says_where_a_model_runs() {
        let llama = BackendRequest::parse("llama-cpp").unwrap();
        assert_eq!(
            runs_on(Some(&llama), Some(Placement::Native)),
            "llama-cpp, native"
        );
        assert_eq!(
            runs_on(Some(&llama), None),
            "llama-cpp, where its pack runs"
        );
        assert_eq!(
            runs_on(Some(&BackendRequest::Auto), Some(Placement::Process)),
            "auto, process"
        );
        assert_eq!(runs_on(None, None), "auto, chosen when the model is loaded");
    }

    #[test]
    fn a_command_line_quotes_what_a_shell_would_split_or_expand() {
        assert_eq!(
            command_line(["run", "qwen.aimod", "--yes"]),
            "kapsl run qwen.aimod --yes"
        );
        assert_eq!(
            command_line(["build", "--project-name", "my model"]),
            "kapsl build --project-name 'my model'"
        );
        assert_eq!(quoted("plain-1.0"), "plain-1.0");
        assert_eq!(quoted("a,b"), "'a,b'");
        assert_eq!(quoted(""), "''");
        if cfg!(windows) {
            assert_eq!(quoted(r".\models\qwen"), r".\models\qwen");
            assert_eq!(quoted("it's"), "'it''s'");
        } else {
            assert_eq!(quoted(r".\models"), r"'.\models'");
            assert_eq!(quoted("it's"), r"'it'\''s'");
        }
    }
}
