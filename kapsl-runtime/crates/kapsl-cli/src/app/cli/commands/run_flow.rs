//! The guided `kapsl run`. At a terminal, a run that names no model asks
//! which to start, one question at a time, as the guided `kapsl build` does:
//! a package or bundle in the current directory, or none. Then, for the
//! packages picked, the serving backend and where it runs, and the HTTP port.
//! An option answers before the package's `metadata.serving`; a question
//! either answers is not asked, nor one with a single answer. Then the run
//! shows what it starts and the command line that starts the same runtime
//! without questions.
//!
//! A run that names its model on the command line asks nothing: what the
//! options and the package leave open is `auto`, as before the run had
//! questions.
//!
//! `--serving-backend` and `--placement` apply to every model of the run, so
//! with several models picked those questions are asked for all of them at
//! once: only when none of their packages names an answer, and only with the
//! answers that suit them all. The answers are what runs on this host.
//!
//! The plain functions here decide which questions are asked, with which
//! answers; only [`guide_run`] talks to the terminal.

use super::guided::{
    answered, backend_choices, command_line, placement_answers, placements_of, read_offers, runs_on,
};
use crate::app::cli::Args;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_backend_host::{backends_running, is_offline_bundle, BackendOffer};
use kapsl_core::ModelContract;
use kapsl_engine_core::runtime::model::{
    inspect_serving_manifest, package_backend_request, package_placement, AcceleratorPreference,
    BackendRequest,
};
use kapsl_engine_core::runtime::resources::{probe_usable_devices, Placement};
use kapsl_terminal::prompt::{self, Choice, PromptError};
use kapsl_terminal::Ansi;
use std::path::{Path, PathBuf};

/// What one model of a run says about where it runs.
#[derive(Clone, Debug, Eq, PartialEq)]
enum RunInput {
    /// A model package.
    Package(RunPackage),
    /// An offline bundle, which brings the backend packs it was made for, or
    /// a package whose metadata cannot be read, which the load refuses with
    /// the reason. Nothing is asked about where it runs.
    Fixed,
}

/// What a model package says about where it runs.
#[derive(Clone, Debug, Eq, PartialEq)]
struct RunPackage {
    contract: ModelContract,
    /// The accelerator builds it asks for.
    accelerators: AcceleratorPreference,
    /// The backend and the placement its `metadata.serving` names.
    backend: Option<BackendRequest>,
    placement: Option<Placement>,
}

impl RunInput {
    /// What the package or bundle at `path` says, read as the load reads it.
    fn read(path: &Path) -> Self {
        if is_offline_bundle(path) {
            return Self::Fixed;
        }
        let Ok(manifest) = inspect_serving_manifest(path) else {
            return Self::Fixed;
        };
        match (
            package_backend_request(&manifest),
            package_placement(&manifest),
        ) {
            (Ok(backend), Ok(placement)) => Self::Package(RunPackage {
                contract: ModelContract::from_manifest(&manifest),
                accelerators: AcceleratorPreference::of(&manifest),
                backend,
                placement,
            }),
            _ => Self::Fixed,
        }
    }

    /// The note beside the model in the model question.
    fn note(&self, path: &Path) -> String {
        match self {
            Self::Package(RunPackage { contract, .. }) => format!(
                "{} {}, {}",
                contract.format, contract.model_type, contract.task
            ),
            Self::Fixed if is_offline_bundle(path) => "offline bundle".to_string(),
            Self::Fixed => String::new(),
        }
    }
}

/// The answers of a run before anything is asked, from its options. `None`
/// is a question the options leave open.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Given {
    /// Whether the command line names a model or a bundle.
    models: bool,
    serving_backend: Option<BackendRequest>,
    placement: Option<Placement>,
    /// Whether `--metrics-port` is given.
    port: bool,
}

impl Given {
    fn of(args: &Args, port_given: bool) -> Self {
        Self {
            models: !args.input.is_empty() || !args.model.is_empty(),
            serving_backend: args.serving_backend.clone(),
            placement: args.placement,
            port: port_given,
        }
    }
}

/// One question of the guided run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Question {
    Model,
    ServingBackend,
    Placement,
    Port,
}

/// The questions of a run, in the order they are asked. A run whose command
/// line (`given`) names a model is asked nothing. One that names none is
/// asked the model; then, for the models picked (`picked`), the serving
/// backend when neither an option nor a package names one, and the placement
/// when neither names one and no model runs under `auto`, which leaves the
/// placement to the load. Neither is asked of a run with an offline bundle.
/// Last the HTTP port, unless `--metrics-port` is given.
fn open_questions(given: &Given, picked: &[RunInput]) -> Vec<Question> {
    if given.models {
        return Vec::new();
    }
    let mut open = vec![Question::Model];
    let packages: Option<Vec<&RunPackage>> = picked
        .iter()
        .map(|input| match input {
            RunInput::Package(package) => Some(package),
            RunInput::Fixed => None,
        })
        .collect();
    if let Some(packages) = packages.filter(|packages| !packages.is_empty()) {
        if given.serving_backend.is_none()
            && packages.iter().all(|package| package.backend.is_none())
        {
            open.push(Question::ServingBackend);
        }
        let under_auto = packages.iter().any(|package| {
            given.serving_backend.as_ref().or(package.backend.as_ref())
                == Some(&BackendRequest::Auto)
        });
        if given.placement.is_none()
            && !under_auto
            && packages.iter().all(|package| package.placement.is_none())
        {
            open.push(Question::Placement);
        }
    }
    if !given.port {
        open.push(Question::Port);
    }
    open
}

/// Ask the model of a run whose command line names none, then what the
/// options and the packages picked leave open, and fill it into `args`, so
/// that the run that follows asks nothing; then show the run and its command
/// line. `typed` is what was typed after `kapsl run`, and `port_given` says
/// whether it gives `--metrics-port`. Esc or Ctrl-C ends the command before
/// anything starts.
pub(crate) fn guide_run(
    args: &mut Args,
    typed: &[String],
    port_given: bool,
) -> Result<(), DynError> {
    let given = Given::of(args, port_given);
    if open_questions(&given, &[]).is_empty() {
        // The command line names the model: the run starts as it did before
        // it had questions.
        return Ok(());
    }
    // The packages and bundles in the current directory. With none there the
    // run starts with no model, as before.
    let found = run_inputs_in(Path::new("."));
    if found.is_empty() {
        return Ok(());
    }
    let read: Vec<RunInput> = found
        .iter()
        .map(|file| RunInput::read(Path::new(file)))
        .collect();
    let noted: Vec<(String, String)> = found
        .iter()
        .zip(&read)
        .map(|(file, input)| (file.clone(), input.note(Path::new(file))))
        .collect();
    let index = ask(prompt::select("Model to run", &model_choices(&noted), 0))?;
    let picked: Vec<PathBuf> = models_picked(&found, index)
        .into_iter()
        .map(PathBuf::from)
        .collect();
    let inputs = models_picked(&read, index);
    args.input.clone_from(&picked);

    let open = open_questions(&given, &inputs);
    let backend_open = open.contains(&Question::ServingBackend);
    let placement_open = open.contains(&Question::Placement);
    if backend_open || placement_open {
        // Both questions are open only when every model is a package.
        let packages: Vec<&RunPackage> = inputs
            .iter()
            .filter_map(|input| match input {
                RunInput::Package(package) => Some(package),
                RunInput::Fixed => None,
            })
            .collect();
        let offline = args.offline;
        let offers = read_offers(|| {
            let devices = probe_usable_devices();
            packages
                .iter()
                .map(|package| {
                    backends_running(&package.contract, &package.accelerators, &devices, offline)
                })
                .collect::<Result<Vec<_>, _>>()
        });
        if let Some(offers) = offers {
            if backend_open {
                let placed: Vec<(Vec<BackendOffer>, Option<Placement>)> = offers
                    .iter()
                    .zip(&packages)
                    .map(|(offers, package)| {
                        (offers.clone(), given.placement.or(package.placement))
                    })
                    .collect();
                let choices = backend_choices(&common_offers(&placed), None);
                if choices.len() > 1 {
                    let index = ask(prompt::select("Serving backend", &choices, 0))?;
                    // `auto` is what the run takes without the question.
                    args.serving_backend = match BackendRequest::parse(&choices[index].label)
                        .map_err(dyn_error_from_message)?
                    {
                        BackendRequest::Auto => None,
                        named => Some(named),
                    };
                }
            }
            if placement_open {
                let backends: Vec<(Vec<BackendOffer>, Option<BackendRequest>)> = offers
                    .iter()
                    .zip(&packages)
                    .map(|(offers, package)| {
                        let backend = args.serving_backend.as_ref().or(package.backend.as_ref());
                        (offers.clone(), backend.cloned())
                    })
                    .collect();
                if let Some(placements) = run_placement_choices(&backends) {
                    let choices = placement_answers(&placements);
                    let index = ask(prompt::select("Placement", &choices, 0))?;
                    args.placement = Some(placements[index]);
                }
            }
        }
    }
    if open.contains(&Question::Port) {
        let port = ask(prompt::input(
            "HTTP port",
            &args.metrics_port.to_string(),
            port_check,
        ))?;
        args.metrics_port = port.trim().parse().map_err(|_| {
            dyn_error_from_message(format!("`{port}` is not a port from 1 to 65535"))
        })?;
    }

    let ansi = Ansi::new();
    eprintln!();
    for line in summary_lines(args, &picked, &inputs) {
        eprintln!("  {line}");
    }
    eprintln!();
    eprintln!("  {}", ansi.dim("The same run without questions:"));
    eprintln!(
        "  {}",
        equivalent_command(typed, &picked, &answer_words(&given, args))
    );
    eprintln!();
    Ok(())
}

/// The answer of a question, or the error that ends the run: a cancelled
/// question starts nothing.
fn ask<T>(answer: Result<T, PromptError>) -> Result<T, DynError> {
    answered(answer, "Run cancelled; nothing was started.")
}

fn port_check(answer: &str) -> Result<(), String> {
    match answer.trim().parse::<u16>() {
        Ok(port) if port > 0 => Ok(()),
        _ => Err("A port is a number from 1 to 65535.".to_string()),
    }
}

/// The packages and offline bundles in `directory` that a run can start
/// with, by file name, sorted. Nothing when the directory cannot be read.
fn run_inputs_in(directory: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut found: Vec<String> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && (is_package(path) || is_offline_bundle(path)))
        .filter_map(|path| path.file_name()?.to_str().map(str::to_string))
        .collect();
    found.sort();
    found
}

/// Whether `path` names a model package: its extension is `.aimod`, in any
/// case.
fn is_package(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("aimod"))
}

/// The answers of the model question: each file `found`, with its note, then
/// all of them when there are several, then no model at all.
fn model_choices(found: &[(String, String)]) -> Vec<Choice> {
    let mut choices: Vec<Choice> = found
        .iter()
        .map(|(file, note)| Choice::new(file, note))
        .collect();
    if found.len() > 1 {
        choices.push(Choice::new("all", format!("the {} above", found.len())));
    }
    choices.push(Choice::new(
        "none",
        "start with no model; add one later with kapsl add-model",
    ));
    choices
}

/// What the answer at `index` of [`model_choices`] picks of what was `found`
/// in the directory: one of them, all of them, or none.
fn models_picked<T: Clone>(found: &[T], index: usize) -> Vec<T> {
    match found.get(index) {
        Some(one) => vec![one.clone()],
        None if index == found.len() && found.len() > 1 => found.to_vec(),
        None => Vec::new(),
    }
}

/// The backends that serve every model of a run, each where it runs for all
/// of them. `offers` holds what serves each model, beside the placement the
/// model asks for, if any: a backend that does not run there is not offered.
fn common_offers(offers: &[(Vec<BackendOffer>, Option<Placement>)]) -> Vec<BackendOffer> {
    let mut models = offers.iter().map(|(offers, placement)| {
        offers
            .iter()
            .filter(|offer| placement.is_none_or(|placement| offer.placements.contains(&placement)))
            .cloned()
            .collect::<Vec<_>>()
    });
    let Some(mut common) = models.next() else {
        return Vec::new();
    };
    for other in models {
        common.retain_mut(|offer| {
            match other.iter().find(|theirs| theirs.backend == offer.backend) {
                Some(theirs) => {
                    offer
                        .placements
                        .retain(|placement| theirs.placements.contains(placement));
                    !offer.placements.is_empty()
                }
                None => false,
            }
        });
    }
    common
}

/// The placements to pick from for the models of a run, the first marked:
/// where the backend of each runs, kept to those where all of them run.
/// `models` holds what serves each model, beside its backend. `None` when
/// there is nothing to choose: a model runs under `auto` or on a backend no
/// pack offers, or they all run in one placement only.
fn run_placement_choices(
    models: &[(Vec<BackendOffer>, Option<BackendRequest>)],
) -> Option<Vec<Placement>> {
    let mut common: Option<Vec<Placement>> = None;
    for (offers, backend) in models {
        let here = placements_of(offers, backend.as_ref()?)?;
        common = Some(match common {
            None => here.to_vec(),
            Some(common) => common
                .into_iter()
                .filter(|placement| here.contains(placement))
                .collect(),
        });
    }
    common.filter(|common| common.len() > 1)
}

/// The options that say what the questions answered: those `given` leaves
/// out that `args` now has.
fn answer_words(given: &Given, args: &Args) -> Vec<String> {
    let mut words = Vec::new();
    if let (None, Some(backend)) = (&given.serving_backend, &args.serving_backend) {
        words.push("--serving-backend".to_string());
        words.push(backend.as_str().to_string());
    }
    if let (None, Some(placement)) = (given.placement, args.placement) {
        words.push("--placement".to_string());
        words.push(placement.as_str().to_string());
    }
    if !given.port {
        words.push("--metrics-port".to_string());
        words.push(args.metrics_port.to_string());
    }
    words
}

/// The command line that starts what the run starts, without questions:
/// what was typed after `kapsl run` (`typed`), with the models `picked` and
/// the options of the `answers`.
fn equivalent_command(typed: &[String], picked: &[PathBuf], answers: &[String]) -> String {
    // After `--` every word is a model, so the options go before it.
    let end = typed
        .iter()
        .position(|word| word == "--")
        .unwrap_or(typed.len());
    let mut words = vec!["run".to_string()];
    words.extend(
        picked
            .iter()
            .map(|model| model.to_string_lossy().into_owned()),
    );
    words.extend(typed[..end].iter().cloned());
    words.extend(answers.iter().cloned());
    words.push("--yes".to_string());
    words.extend(typed[end..].iter().cloned());
    command_line(words)
}

/// What the run will start, for the person to check before it does: each
/// model with where it runs, and where the HTTP API listens.
fn summary_lines(args: &Args, models: &[PathBuf], inputs: &[RunInput]) -> Vec<String> {
    let mut lines: Vec<String> = models
        .iter()
        .zip(inputs)
        .map(|(model, input)| {
            let model = model.to_string_lossy();
            match input {
                RunInput::Package(package) => {
                    let backend = args.serving_backend.as_ref().or(package.backend.as_ref());
                    let placement = args.placement.or(package.placement);
                    format!("Model    {model} · {}", runs_on(backend, placement))
                }
                RunInput::Fixed => format!("Model    {model}"),
            }
        })
        .collect();
    if lines.is_empty() {
        lines.push("Model    none; add one later with kapsl add-model".to_string());
    }
    let host = if args.http_bind.contains(':') {
        format!("[{}]", args.http_bind)
    } else {
        args.http_bind.clone()
    };
    lines.push(format!("API      http://{host}:{}", args.metrics_port));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::cli::commands::test_support::{labels, offer};
    use clap::Parser;

    fn run_args(arguments: &[&str]) -> Args {
        let mut words = vec!["kapsl", "run"];
        words.extend_from_slice(arguments);
        let cli = crate::app::cli::Cli::try_parse_from(words).expect("run CLI");
        match cli.command {
            Some(crate::app::cli::KapslCommand::Run(args)) => args,
            other => panic!("expected run command, got {other:?}"),
        }
    }

    fn package(backend: Option<&str>, placement: Option<Placement>) -> RunInput {
        RunInput::Package(RunPackage {
            contract: ModelContract {
                format: "gguf".to_string(),
                model_type: "causal-lm".to_string(),
                task: "generate".to_string(),
            },
            accelerators: AcceleratorPreference::default(),
            backend: backend.map(|backend| BackendRequest::parse(backend).unwrap()),
            placement,
        })
    }

    fn given(arguments: &[&str]) -> Given {
        let port = arguments.contains(&"--metrics-port");
        Given::of(&run_args(arguments), port)
    }

    #[test]
    fn a_run_that_names_its_model_is_asked_nothing() {
        // What the package leaves open is auto, as before the run had
        // questions, and the port is not asked on its own.
        let open = package(None, None);
        for named in [
            &["qwen.aimod"][..],
            &["--model", "qwen.aimod"],
            &["qwen.aimod", "--placement", "process"],
            &["--", "qwen.aimod"],
        ] {
            assert!(open_questions(&given(named), &[]).is_empty(), "{named:?}");
            assert!(
                open_questions(&given(named), &[open.clone()]).is_empty(),
                "{named:?}"
            );
        }
        assert!(open_questions(&given(&["qwen.kapsl-bundle"]), &[RunInput::Fixed]).is_empty());
    }

    #[test]
    fn a_run_that_names_no_model_asks_what_options_and_packages_leave_open() {
        use super::Question::{Model, Port, ServingBackend};
        let placement = Question::Placement;
        // Nothing picked yet: the model, and the port along with it.
        assert_eq!(open_questions(&given(&[]), &[]), [Model, Port]);
        assert_eq!(
            open_questions(&given(&["--metrics-port", "8080"]), &[]),
            [Model]
        );
        // A package picked that names nothing.
        let open = package(None, None);
        assert_eq!(
            open_questions(&given(&[]), &[open.clone()]),
            [Model, ServingBackend, placement, Port]
        );
        // The package names its backend and where it runs, or its backend
        // only.
        let named = package(Some("llama-cpp"), Some(Placement::Native));
        assert_eq!(open_questions(&given(&[]), &[named]), [Model, Port]);
        let llama = package(Some("llama-cpp"), None);
        assert_eq!(
            open_questions(&given(&[]), &[llama.clone()]),
            [Model, placement, Port]
        );
        // An option stands over the package.
        let vllm = given(&["--serving-backend", "vllm"]);
        assert_eq!(
            open_questions(&vllm, &[llama.clone()]),
            [Model, placement, Port]
        );
        let placed = given(&["--placement", "process"]);
        assert_eq!(
            open_questions(&placed, &[open.clone()]),
            [Model, ServingBackend, Port]
        );
        let both = given(&["--serving-backend", "vllm", "--placement", "process"]);
        assert_eq!(open_questions(&both, &[open.clone()]), [Model, Port]);
        // Under auto the load chooses the placement.
        let auto = given(&["--serving-backend", "auto"]);
        assert_eq!(open_questions(&auto, &[open.clone()]), [Model, Port]);
        assert_eq!(
            open_questions(&given(&[]), &[package(Some("auto"), None)]),
            [Model, Port]
        );
        // An offline bundle brings its backends.
        assert_eq!(
            open_questions(&given(&[]), &[open.clone(), RunInput::Fixed]),
            [Model, Port]
        );
        // --serving-backend would replace what one package names for the
        // other too, so the backend is asked only when no package names one.
        assert_eq!(
            open_questions(&given(&[]), &[open.clone(), llama]),
            [Model, placement, Port]
        );
        assert_eq!(
            open_questions(&given(&[]), &[open.clone(), open]),
            [Model, ServingBackend, placement, Port]
        );
    }

    #[test]
    fn the_backends_offered_serve_every_model_where_it_runs() {
        let llama = offer(
            "llama-cpp",
            &["llama_cpp"],
            &[Placement::Native, Placement::Process],
        );
        let vllm = offer("vllm", &[], &[Placement::Process]);
        let one = [(vec![llama.clone(), vllm.clone()], None)];
        assert_eq!(
            labels(&backend_choices(&common_offers(&one), None)),
            ["auto", "llama-cpp", "vllm"]
        );
        // A model that asks to run inside the engine keeps the backends
        // that run there.
        let native = [(vec![llama.clone(), vllm.clone()], Some(Placement::Native))];
        assert_eq!(common_offers(&native), [llama.clone()]);
        // Two models: the backends that serve both, where both run.
        let llama_in_a_process = offer("llama-cpp", &[], &[Placement::Process]);
        let two = [
            (vec![llama.clone(), vllm.clone()], None),
            (vec![llama_in_a_process], None),
        ];
        assert_eq!(
            common_offers(&two),
            [offer("llama-cpp", &["llama_cpp"], &[Placement::Process])]
        );
        let none_shared = [(vec![vllm], None), (vec![llama], Some(Placement::Native))];
        assert!(common_offers(&none_shared).is_empty());
        assert_eq!(
            labels(&backend_choices(&common_offers(&none_shared), None)),
            ["auto"]
        );
        assert!(common_offers(&[]).is_empty());
    }

    #[test]
    fn the_placements_offered_are_where_the_backend_of_every_model_runs() {
        let offers = vec![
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
        let on = |backend: &str| Some(BackendRequest::parse(backend).unwrap());
        assert_eq!(
            run_placement_choices(&[(offers.clone(), on("llama_cpp"))]),
            Some(vec![Placement::Native, Placement::Process])
        );
        assert_eq!(
            run_placement_choices(&[(offers.clone(), on("transformers"))]),
            Some(vec![Placement::Process, Placement::Container])
        );
        // One placement, auto, or a backend no pack offers: nothing to pick.
        assert_eq!(run_placement_choices(&[(offers.clone(), on("vllm"))]), None);
        assert_eq!(run_placement_choices(&[(offers.clone(), on("auto"))]), None);
        assert_eq!(run_placement_choices(&[(offers.clone(), None)]), None);
        assert_eq!(
            run_placement_choices(&[(offers.clone(), on("nobody"))]),
            None
        );
        // Two models on the same backend run where it runs for both; two on
        // backends that share one placement have nothing to pick.
        assert_eq!(
            run_placement_choices(&[
                (offers.clone(), on("llama-cpp")),
                (offers.clone(), on("llama-cpp")),
            ]),
            Some(vec![Placement::Native, Placement::Process])
        );
        assert_eq!(
            run_placement_choices(&[
                (offers.clone(), on("llama-cpp")),
                (offers, on("transformers")),
            ]),
            None
        );
    }

    #[test]
    fn the_model_question_lists_the_packages_and_bundles_here() {
        let directory = tempfile::tempdir().unwrap();
        for file in ["b.aimod", "A.KAPSL-BUNDLE", "model.gguf", "notes.txt"] {
            std::fs::write(directory.path().join(file), b"x").unwrap();
        }
        std::fs::create_dir(directory.path().join("folder.aimod")).unwrap();
        let found = run_inputs_in(directory.path());
        assert_eq!(found, ["A.KAPSL-BUNDLE", "b.aimod"]);
        assert!(run_inputs_in(&directory.path().join("missing")).is_empty());

        let noted = [
            ("A.KAPSL-BUNDLE".to_string(), "offline bundle".to_string()),
            ("b.aimod".to_string(), String::new()),
        ];
        let choices = model_choices(&noted);
        assert_eq!(
            labels(&choices),
            ["A.KAPSL-BUNDLE", "b.aimod", "all", "none"]
        );
        assert_eq!(choices[2].note, "the 2 above");
        assert_eq!(models_picked(&found, 1), ["b.aimod"]);
        assert_eq!(models_picked(&found, 2), ["A.KAPSL-BUNDLE", "b.aimod"]);
        assert!(models_picked(&found, 3).is_empty());
        // One file: it, or no model.
        let one = &noted[1..];
        assert_eq!(labels(&model_choices(one)), ["b.aimod", "none"]);
        assert_eq!(models_picked(&found[1..], 0), ["b.aimod"]);
        assert!(models_picked(&found[1..], 1).is_empty());
    }

    #[test]
    fn a_package_says_what_it_serves_and_where_it_runs() {
        let directory = tempfile::tempdir().unwrap();
        let metadata = serde_json::json!({
            "project_name": "qwen",
            "framework": "gguf",
            "version": "1.0.0",
            "created_at": "2026-12-25",
            "model_file": "model.gguf",
            "format": "gguf",
            "model_type": "causal-lm",
            "task": "generate",
            "metadata": {"serving": {"backend": "llama-cpp", "placement": "native"}}
        });
        std::fs::write(
            directory.path().join("metadata.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        let input = RunInput::read(directory.path());
        assert_eq!(input, package(Some("llama-cpp"), Some(Placement::Native)));
        assert_eq!(input.note(directory.path()), "gguf causal-lm, generate");
        // A bundle brings its backends; a package that cannot be read is
        // the load's to refuse.
        let bundle = Path::new("models.kapsl-bundle");
        assert_eq!(RunInput::read(bundle), RunInput::Fixed);
        assert_eq!(RunInput::Fixed.note(bundle), "offline bundle");
        let missing = directory.path().join("missing.aimod");
        assert_eq!(RunInput::read(&missing), RunInput::Fixed);
        assert_eq!(RunInput::Fixed.note(&missing), "");
    }

    #[test]
    fn the_summary_and_command_line_say_what_starts() {
        // The model, backend, placement and port were asked.
        let mut args = run_args(&["--offline"]);
        let given = Given::of(&args, false);
        let picked = vec![PathBuf::from("qwen.aimod")];
        args.input.clone_from(&picked);
        args.serving_backend = Some(BackendRequest::parse("llama-cpp").unwrap());
        args.placement = Some(Placement::Native);
        args.metrics_port = 8080;
        let typed = ["--offline".to_string()];
        assert_eq!(
            equivalent_command(&typed, &picked, &answer_words(&given, &args)),
            "kapsl run qwen.aimod --offline --serving-backend llama-cpp --placement native \
             --metrics-port 8080 --yes"
        );
        let inputs = [package(None, None)];
        assert_eq!(
            summary_lines(&args, &picked, &inputs),
            [
                "Model    qwen.aimod · llama-cpp, native",
                "API      http://127.0.0.1:8080",
            ]
        );

        // What an option answered stays where it was typed, and what the
        // package answers is not said again.
        let typed: Vec<String> = ["--placement", "process", "--http-bind", "::1"]
            .map(str::to_string)
            .to_vec();
        let mut args = run_args(&["--placement", "process", "--http-bind", "::1"]);
        let given = Given::of(&args, false);
        let picked = vec![PathBuf::from("a.aimod")];
        args.input.clone_from(&picked);
        assert_eq!(
            equivalent_command(&typed, &picked, &answer_words(&given, &args)),
            "kapsl run a.aimod --placement process --http-bind ::1 --metrics-port 9095 --yes"
        );
        let inputs = [package(Some("vllm"), None)];
        assert_eq!(
            summary_lines(&args, &picked, &inputs),
            [
                "Model    a.aimod · vllm, process",
                "API      http://[::1]:9095",
            ]
        );

        // No model: the runtime starts empty. After `--` every word is a
        // model, so the options go before it.
        let args = run_args(&[]);
        assert_eq!(
            summary_lines(&args, &[], &[]),
            [
                "Model    none; add one later with kapsl add-model",
                "API      http://127.0.0.1:9095",
            ]
        );
        let typed: Vec<String> = ["--offline", "--"].map(str::to_string).to_vec();
        assert_eq!(
            equivalent_command(
                &typed,
                &[PathBuf::from("my model.aimod")],
                &["--metrics-port".to_string(), "9095".to_string()]
            ),
            "kapsl run 'my model.aimod' --offline --metrics-port 9095 --yes --"
        );
        assert_eq!(
            summary_lines(
                &args,
                &[PathBuf::from("x.kapsl-bundle")],
                &[RunInput::Fixed]
            )[0],
            "Model    x.kapsl-bundle"
        );
    }

    #[test]
    fn a_port_is_a_number_from_1_to_65535() {
        assert!(port_check("9095").is_ok());
        assert!(port_check(" 8080 ").is_ok());
        assert!(port_check("0").is_err());
        assert!(port_check("65536").is_err());
        assert!(port_check("http").is_err());
    }
}
