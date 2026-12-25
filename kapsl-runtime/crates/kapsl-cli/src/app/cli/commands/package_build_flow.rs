//! The guided `kapsl build`. At a terminal, the build asks what its options
//! and the context's metadata.json leave open, one question at a time, as
//! `npx create-next-app` does: the model file, the project name, the model's
//! format, type and task, the serving backend, where it runs and the output
//! path. A flag answers before metadata.json, and metadata.json before what
//! the build detects; a question either answers is not asked, so a folder
//! whose metadata.json answers everything builds without a question. Each
//! question asked has the answer the build would take without it marked
//! first. Then the build shows what it will build, every value included, and
//! the command line that builds the same package without questions.
//!
//! The plain functions here decide which questions are asked, with which
//! answers; only [`guide_build`] talks to the terminal.

use crate::app::cli::BuildCommandArgs;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_backend_host::{backends_serving, BackendOffer};
use kapsl_core::ModelContract;
use kapsl_engine_core::runtime::model::{looks_like_model_file_path, BackendRequest};
use kapsl_engine_core::runtime::resources::Placement;
use kapsl_packaging::{
    build_contract, default_task_for_model_type, model_files_in_context, parse_context_manifest,
    resolve_axis_triple, task_options_for_model_type, AxisOverrides, ContextManifest,
    FORMAT_OPTIONS, MODEL_TYPE_OPTIONS,
};
use kapsl_terminal::prompt::{self, Choice, PromptError};
use kapsl_terminal::{run_with_loading, Ansi};
use std::path::{Path, PathBuf};

/// What a build packages: a directory with the model and its files, or one
/// model file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum BuildSource {
    Context(PathBuf),
    ModelFile(PathBuf),
}

impl BuildSource {
    /// What `args` builds: CONTEXT when it is a directory, or a path that is
    /// neither a directory nor a model file; CONTEXT or `--model` when it is
    /// a model file; else the current directory.
    pub(super) fn of(args: &BuildCommandArgs) -> Result<Self, DynError> {
        match args.context.as_ref() {
            Some(context) if context.is_dir() => Ok(Self::Context(context.clone())),
            Some(model) if looks_like_model_file_path(model) || model.is_file() => {
                if args.model.is_some() {
                    return Err(dyn_error_from_message(
                        "When CONTEXT is a model file, do not also pass --model.",
                    ));
                }
                Ok(Self::ModelFile(model.clone()))
            }
            Some(context) => Ok(Self::Context(context.clone())),
            None => Ok(match args.model.as_ref() {
                Some(model) => Self::ModelFile(model.clone()),
                // Docker-style default: `kapsl build` builds the current
                // directory.
                None => Self::Context(PathBuf::from(".")),
            }),
        }
    }
}

/// The answers of a build before anything is asked: each from its flag, else
/// from the context's metadata.json. `None` is a question still open.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Given {
    /// The model file: of a model-file build, or of a context by `--model`
    /// or metadata.json's `model_file`.
    model: Option<PathBuf>,
    project_name: Option<String>,
    /// Whether a legacy framework (`--framework`, else metadata.json's)
    /// says the format, model type and task in its own way.
    framework: bool,
    format: Option<String>,
    model_type: Option<String>,
    task: Option<String>,
    serving_backend: Option<BackendRequest>,
    placement: Option<Placement>,
}

/// One question of the guided build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Question {
    ModelFile,
    ProjectName,
    Format,
    ModelType,
    Task,
    ServingBackend,
    Placement,
}

/// What the flags of `args` and the context's `manifest` answer, a flag
/// first. `metadata` is the package metadata the build takes:
/// `--metadata-json`, else metadata.json's. A model-file build reads no
/// metadata.json, so `manifest` is empty for it.
fn given(
    source: &BuildSource,
    args: &BuildCommandArgs,
    manifest: &ContextManifest,
    metadata: Option<&serde_json::Value>,
) -> Given {
    fn named(value: &Option<String>) -> Option<String> {
        value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    }
    Given {
        model: match source {
            BuildSource::ModelFile(model) => Some(model.clone()),
            BuildSource::Context(_) => args
                .model
                .clone()
                .or_else(|| named(&manifest.model_file).map(PathBuf::from)),
        },
        project_name: named(&args.project_name).or_else(|| named(&manifest.project_name)),
        framework: named(&args.framework).is_some() || named(&manifest.framework).is_some(),
        format: named(&args.format).or_else(|| named(&manifest.format)),
        model_type: named(&args.model_type).or_else(|| named(&manifest.model_type)),
        task: named(&args.task).or_else(|| named(&manifest.task)),
        serving_backend: args
            .serving_backend
            .clone()
            .or_else(|| metadata.and_then(serving_backend_of)),
        placement: args.placement.or_else(|| metadata.and_then(placement_of)),
    }
}

/// The questions `given` leaves open, in the order they are asked. One is
/// asked only when there is something to choose: the model file between
/// several, the format when the extension does not fix it, the task among
/// several, the placement where the backend runs in several (never under
/// `auto`, which leaves it to the load). A framework answers the format,
/// model type and task. The output path is not on the list: it is asked
/// only along with another question.
fn open_questions(given: &Given) -> Vec<Question> {
    let mut open = Vec::new();
    if given.model.is_none() {
        open.push(Question::ModelFile);
    }
    if given.project_name.is_none() {
        open.push(Question::ProjectName);
    }
    if !given.framework {
        for (answer, question) in [
            (&given.format, Question::Format),
            (&given.model_type, Question::ModelType),
            (&given.task, Question::Task),
        ] {
            if answer.is_none() {
                open.push(question);
            }
        }
    }
    if given.serving_backend.is_none() {
        open.push(Question::ServingBackend);
    }
    if given.placement.is_none() && given.serving_backend != Some(BackendRequest::Auto) {
        open.push(Question::Placement);
    }
    open
}

/// Ask what `args` and the context's metadata.json leave open and fill it
/// into `args`, so that the build that follows asks nothing, then show the
/// build and its command line. `metadata` is the `--metadata-json` of the
/// build. Nothing is asked of a build that cannot start: it then fails as it
/// would without questions.
pub(super) fn guide_build(
    args: &mut BuildCommandArgs,
    metadata: Option<&serde_json::Value>,
) -> Result<(), DynError> {
    let source = BuildSource::of(args)?;
    let manifest = match &source {
        BuildSource::Context(context) if context.is_dir() => {
            parse_context_manifest(context).map_err(dyn_error_from_message)?
        }
        // A model-file build reads no metadata.json.
        BuildSource::ModelFile(model) if model.is_file() => ContextManifest::default(),
        _ => return Ok(()),
    };
    // --metadata-json replaces the metadata of metadata.json.
    let given = given(
        &source,
        args,
        &manifest,
        metadata.or(manifest.metadata.as_ref()),
    );
    let open = open_questions(&given);
    let mut asked = false;

    // The model file, as the build finds it, and as the command line names
    // it in the context.
    let (model_path, model_named) = match (&source, given.model.clone()) {
        (BuildSource::ModelFile(model), _) => (model.clone(), None),
        // The build looks a relative model file up in the context first.
        (BuildSource::Context(context), Some(model)) if context.join(&model).is_file() => {
            (context.join(&model), Some(model))
        }
        (BuildSource::Context(_), Some(model)) => (model.clone(), Some(model)),
        (BuildSource::Context(context), None) => {
            let files = context_model_files(context)?;
            let picked = match files.as_slice() {
                // No model file to package: the build says so.
                [] => return Ok(()),
                [only] => only.clone(),
                several => {
                    let choices: Vec<Choice> =
                        several.iter().map(|file| Choice::new(file, "")).collect();
                    let picked = ask(prompt::select("Model file", &choices, 0))?;
                    asked = true;
                    args.model = Some(PathBuf::from(&several[picked]));
                    // With CONTEXT left out, --model alone would build the
                    // file without its directory: name the context.
                    if args.context.is_none() {
                        args.context = Some(context.clone());
                    }
                    several[picked].clone()
                }
            };
            (context.join(&picked), Some(PathBuf::from(picked)))
        }
    };
    if !model_path.is_file() {
        return Ok(());
    }

    let project_name = match given.project_name.clone() {
        Some(name) => name,
        None => {
            let default = default_project_name(&source);
            let name = ask(prompt::input("Project name", &default, not_empty))?;
            asked = true;
            args.project_name = Some(name.clone());
            name
        }
    };

    // The model's format, type and task. A framework says them in its own
    // way, so they are asked only without one, and then only those that
    // neither a flag nor metadata.json gives.
    let contract = if given.framework {
        build_contract(
            &model_path,
            args.framework.as_deref(),
            &manifest,
            AxisOverrides {
                format: args.format.as_deref(),
                model_type: args.model_type.as_deref(),
                task: args.task.as_deref(),
            },
        )
    } else {
        let detected = build_contract(
            &model_path,
            None,
            &manifest,
            AxisOverrides {
                format: given.format.as_deref(),
                model_type: given.model_type.as_deref(),
                task: given.task.as_deref(),
            },
        );
        let mut asked_axis = false;
        let format = match (&given.format, fixed_format(&model_path)) {
            (Some(format), _) => format.clone(),
            (None, Some(format)) => format.to_string(),
            (None, None) => {
                asked_axis = true;
                ask(prompt::input("Format", &detected.format, not_empty))?
            }
        };
        let model_type = match &given.model_type {
            Some(model_type) => model_type.clone(),
            None => {
                let default = model_type_default(&detected, &format, given.task.as_deref());
                let (choices, marked) = model_type_choices(&default);
                let picked = ask(prompt::select("Model type", &choices, marked))?;
                asked_axis = true;
                choices[picked].label.clone()
            }
        };
        let task = match &given.task {
            Some(task) => task.clone(),
            None => {
                let hint = (model_type == detected.model_type).then_some(detected.task.as_str());
                let (choices, marked) = task_choices(&model_type, hint);
                if choices.len() > 1 {
                    let picked = ask(prompt::select("Task", &choices, marked))?;
                    asked_axis = true;
                    choices[picked].label.clone()
                } else {
                    choices[marked].label.clone()
                }
            }
        };
        // A typed axis makes the build fill the others from their defaults,
        // not from metadata.json: the build gets all three.
        let typed = args.format.is_some() || args.model_type.is_some() || args.task.is_some();
        if asked_axis || typed {
            args.format = Some(format.clone());
            args.model_type = Some(model_type.clone());
            args.task = Some(task.clone());
        }
        asked |= asked_axis;
        ModelContract {
            format,
            model_type,
            task,
        }
    };

    let backend_open = open.contains(&Question::ServingBackend);
    let placement_open = open.contains(&Question::Placement);
    let names_backend = given
        .serving_backend
        .as_ref()
        .is_some_and(|backend| backend.pack_id().is_some());
    if backend_open || (names_backend && placement_open) {
        let offers = match run_with_loading("Reading the backend packs", || {
            backends_serving(&contract).map_err(|error| error.to_string())
        }) {
            Ok(offers) => Some(offers),
            Err(error) => {
                eprintln!(
                    "  {}",
                    Ansi::new().dim(&format!("The backend packs cannot be listed: {error}"))
                );
                None
            }
        };
        if backend_open {
            let backend = match &offers {
                Some(offers) => {
                    let choices = backend_choices(offers, given.placement);
                    let picked = ask(prompt::select("Serving backend", &choices, 0))?;
                    BackendRequest::parse(&choices[picked].label).map_err(dyn_error_from_message)?
                }
                None => {
                    let typed = ask(prompt::input("Serving backend", "auto", |answer| {
                        BackendRequest::parse(answer).map(|_| ())
                    }))?;
                    BackendRequest::parse(&typed).map_err(dyn_error_from_message)?
                }
            };
            asked = true;
            args.serving_backend = Some(backend);
        }
        let backend = args
            .serving_backend
            .clone()
            .or(given.serving_backend.clone());
        if let (true, Some(offers), Some(backend)) = (placement_open, &offers, backend) {
            if let Some(placements) = placement_choices(offers, &backend) {
                let choices: Vec<Choice> = placements
                    .iter()
                    .map(|placement| Choice::new(placement.as_str(), placement.described()))
                    .collect();
                let picked = ask(prompt::select("Placement", &choices, 0))?;
                asked = true;
                args.placement = Some(placements[picked]);
            }
        }
    }

    if !asked {
        // Flags and metadata.json answered every question: the build runs
        // as it would without questions.
        return Ok(());
    }
    if args.output.is_none() {
        let default = default_output(&source, &project_name);
        let output = ask(prompt::input(
            "Output",
            &default.to_string_lossy(),
            not_empty,
        ))?;
        args.output = Some(PathBuf::from(output));
    }

    let shown = shown_build(args, &source, &given, model_named, project_name, &contract);
    let ansi = Ansi::new();
    eprintln!();
    for line in summary_lines(&shown, &model_path, &contract) {
        eprintln!("  {line}");
    }
    eprintln!();
    eprintln!("  {}", ansi.dim("The same build without questions:"));
    eprintln!("  {}", equivalent_command(&shown));
    eprintln!();
    Ok(())
}

/// The answer of a question, or the error that ends the build: a cancelled
/// question writes nothing.
fn ask<T>(answer: Result<T, PromptError>) -> Result<T, DynError> {
    answer.map_err(|error| match error {
        PromptError::Cancelled => dyn_error_from_message("Build cancelled; nothing was written."),
        PromptError::Io(error) => error.into(),
    })
}

fn not_empty(answer: &str) -> Result<(), String> {
    if answer.trim().is_empty() {
        Err("An answer is needed.".to_string())
    } else {
        Ok(())
    }
}

/// The model files of `context` a package can be built from, relative to it
/// and with `/` between directories, as metadata.json names them.
fn context_model_files(context: &Path) -> Result<Vec<String>, DynError> {
    let files = model_files_in_context(context).map_err(dyn_error_from_message)?;
    Ok(files
        .iter()
        .filter_map(|file| file.strip_prefix(context).ok())
        .map(|file| file.to_string_lossy().replace('\\', "/"))
        .collect())
}

/// The project name a build takes when neither `--project-name` nor
/// metadata.json names one: the name of the context directory or of the
/// model file.
fn default_project_name(source: &BuildSource) -> String {
    let found = match source {
        BuildSource::Context(context) => context
            .canonicalize()
            .ok()
            .and_then(|context| context.file_name().map(|name| name.to_owned())),
        BuildSource::ModelFile(model) => model
            .canonicalize()
            .ok()
            .and_then(|model| model.file_stem().map(|name| name.to_owned())),
    };
    found
        .and_then(|name| name.to_str().map(str::to_string))
        .unwrap_or_else(|| "kapsl-model".to_string())
}

/// The format a model file's extension fixes: a file with the extension of a
/// format Kapsl packages itself (`.onnx`, `.gguf`, `.safetensors`) is
/// packaged as that format. `None` for another extension, whose format a
/// backend pack names.
fn fixed_format(model: &Path) -> Option<&'static str> {
    let extension = model.extension()?.to_str()?.to_ascii_lowercase();
    FORMAT_OPTIONS
        .iter()
        .map(|(format, _)| *format)
        .find(|format| *format == extension)
}

/// The model type marked first for a model of `format`: the one the build
/// would declare, when it declares that format, else the format's own.
fn model_type_default(detected: &ModelContract, format: &str, task: Option<&str>) -> String {
    if format == detected.format {
        return detected.model_type.clone();
    }
    let axes = AxisOverrides {
        format: Some(format),
        model_type: None,
        task,
    };
    resolve_axis_triple(format, axes).1
}

/// The model types to pick from, and which is marked first: `default`,
/// offered too when no package of Kapsl's own declares it.
fn model_type_choices(default: &str) -> (Vec<Choice>, usize) {
    let mut choices: Vec<Choice> = MODEL_TYPE_OPTIONS
        .iter()
        .map(|(value, note)| Choice::new(*value, *note))
        .collect();
    let marked = match choices.iter().position(|choice| choice.label == default) {
        Some(index) => index,
        None => {
            choices.insert(0, Choice::new(default, ""));
            0
        }
    };
    (choices, marked)
}

/// The tasks of `model_type` to pick from, and which is marked first:
/// `detected` when the model type serves it, else the model type's default.
fn task_choices(model_type: &str, detected: Option<&str>) -> (Vec<Choice>, usize) {
    let choices: Vec<Choice> = task_options_for_model_type(model_type)
        .iter()
        .map(|(value, note)| Choice::new(*value, *note))
        .collect();
    let position = |task: &str| choices.iter().position(|choice| choice.label == task);
    let marked = detected
        .and_then(position)
        .or_else(|| position(default_task_for_model_type(model_type)))
        .unwrap_or(0);
    (choices, marked)
}

/// The backends to pick from, `auto` first and marked: then each backend
/// with a pack that serves the model, in `placement` when one is given.
fn backend_choices(offers: &[BackendOffer], placement: Option<Placement>) -> Vec<Choice> {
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

/// The placements to pick from for `backend`, the first marked. `None` when
/// there is nothing to choose: under `auto` the pack is chosen where the
/// model is loaded, and a backend whose packs run in one placement runs there
/// anyway.
fn placement_choices(offers: &[BackendOffer], backend: &BackendRequest) -> Option<Vec<Placement>> {
    let id = backend.pack_id()?;
    let placements = &offers.iter().find(|offer| offer.is_named(id))?.placements;
    (placements.len() > 1).then(|| placements.clone())
}

/// `native or process`, for a backend's note.
fn placements_named(placements: &[Placement]) -> String {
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

/// The backend a package's metadata names at `serving.backend` or
/// `serving.backend_pack`. As at load time, a backend named in one stands
/// over `auto` in the other.
fn serving_backend_of(metadata: &serde_json::Value) -> Option<BackendRequest> {
    let serving = metadata.get("serving")?;
    let named: Vec<BackendRequest> = ["backend", "backend_pack"]
        .into_iter()
        .filter_map(|key| serving.get(key)?.as_str())
        .filter_map(|value| BackendRequest::parse(value).ok())
        .collect();
    named
        .iter()
        .find(|backend| backend.pack_id().is_some())
        .or(named.first())
        .cloned()
}

/// The placement a package's metadata names at `serving.placement`.
fn placement_of(metadata: &serde_json::Value) -> Option<Placement> {
    let placement = metadata.get("serving")?.get("placement")?.as_str()?;
    Placement::parse(placement).ok()
}

/// Where a build writes the package without `--output`: in the context
/// directory, or in the current directory for a model file.
fn default_output(source: &BuildSource, project_name: &str) -> PathBuf {
    let file = format!("{project_name}.aimod");
    match source {
        BuildSource::Context(context) => context.join(file),
        BuildSource::ModelFile(_) => PathBuf::from(file),
    }
}

/// `args` with every value of the build filled in, those of metadata.json
/// and the detected ones included, for the summary and the command line.
/// `model` is the model file as the command line names it in a context.
fn shown_build(
    args: &BuildCommandArgs,
    source: &BuildSource,
    given: &Given,
    model: Option<PathBuf>,
    project_name: String,
    contract: &ModelContract,
) -> BuildCommandArgs {
    let mut shown = args.clone();
    if let BuildSource::Context(context) = source {
        shown.context = Some(context.clone());
        shown.model = shown.model.or(model);
    }
    shown.project_name = Some(project_name);
    // --framework says the format, model type and task its own way.
    if shown.framework.is_none() {
        shown.format = Some(contract.format.clone());
        shown.model_type = Some(contract.model_type.clone());
        shown.task = Some(contract.task.clone());
    }
    shown.serving_backend = shown.serving_backend.or(given.serving_backend.clone());
    shown.placement = shown.placement.or(given.placement);
    if shown.output.is_none() {
        let project_name = shown.project_name.as_deref().unwrap_or("kapsl-model");
        shown.output = Some(default_output(source, project_name));
    }
    shown
}

/// What the build will build, for the person to check before it does.
fn summary_lines(args: &BuildCommandArgs, model: &Path, contract: &ModelContract) -> Vec<String> {
    let runs = match (args.serving_backend.as_ref(), args.placement) {
        (Some(BackendRequest::Pack(id)), Some(placement)) => {
            format!("{id}, {}", placement.as_str())
        }
        (Some(BackendRequest::Pack(id)), None) => format!("{id}, where its pack runs"),
        (_, Some(placement)) => format!("auto, {}", placement.as_str()),
        (_, None) => "auto, chosen when the model is loaded".to_string(),
    };
    let model = args
        .model
        .clone()
        .unwrap_or_else(|| model.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let output = args
        .output
        .as_ref()
        .map(|output| output.to_string_lossy().into_owned())
        .unwrap_or_default();
    vec![
        format!("Model    {model}"),
        format!(
            "Serves   {} {}, {}",
            contract.format, contract.model_type, contract.task
        ),
        format!("Backend  {runs}"),
        format!("Package  {output}"),
    ]
}

/// The command line that builds what `args` builds, without questions.
fn equivalent_command(args: &BuildCommandArgs) -> String {
    fn path(value: &Option<PathBuf>) -> Option<String> {
        value
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned())
    }
    let mut words = vec!["kapsl".to_string(), "build".to_string()];
    if let Some(context) = path(&args.context) {
        words.push(quoted(&context));
    }
    let options = [
        ("--model", path(&args.model)),
        ("--project-name", args.project_name.clone()),
        ("--framework", args.framework.clone()),
        ("--format", args.format.clone()),
        ("--model-type", args.model_type.clone()),
        ("--task", args.task.clone()),
        (
            "--serving-backend",
            args.serving_backend
                .as_ref()
                .map(|backend| backend.as_str().to_string()),
        ),
        (
            "--placement",
            args.placement
                .map(|placement| placement.as_str().to_string()),
        ),
        ("--version", args.version.clone()),
        ("--metadata-json", args.metadata_json.clone()),
        ("--output", path(&args.output)),
    ];
    for (option, value) in options {
        if let Some(value) = value {
            words.push(option.to_string());
            words.push(quoted(&value));
        }
    }
    words.push("--yes".to_string());
    words.join(" ")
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
    use clap::Parser;

    fn offer(backend: &str, aliases: &[&str], placements: &[Placement]) -> BackendOffer {
        BackendOffer {
            backend: backend.to_string(),
            aliases: aliases.iter().map(|alias| alias.to_string()).collect(),
            placements: placements.to_vec(),
        }
    }

    fn contract(format: &str, model_type: &str, task: &str) -> ModelContract {
        ModelContract {
            format: format.to_string(),
            model_type: model_type.to_string(),
            task: task.to_string(),
        }
    }

    fn labels(choices: &[Choice]) -> Vec<&str> {
        choices.iter().map(|choice| choice.label.as_str()).collect()
    }

    fn build_args(arguments: &[&str]) -> BuildCommandArgs {
        let mut words = vec!["kapsl", "build"];
        words.extend_from_slice(arguments);
        let cli = crate::app::cli::Cli::try_parse_from(words).expect("build CLI");
        match cli.command {
            Some(crate::app::cli::KapslCommand::Build(args)) => args,
            other => panic!("expected build command, got {other:?}"),
        }
    }

    /// The `metadata.json` a build of `model.gguf` writes, with a backend
    /// and a placement: it answers every question.
    fn set_up_metadata() -> serde_json::Value {
        serde_json::json!({
            "project_name": "qwen",
            "framework": "gguf",
            "version": "1.0.0",
            "model_file": "model.gguf",
            "format": "gguf",
            "model_type": "causal-lm",
            "task": "generate",
            "metadata": {"serving": {"backend": "llama-cpp", "placement": "native"}}
        })
    }

    fn manifest_of(metadata: &serde_json::Value) -> ContextManifest {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("metadata.json"),
            serde_json::to_vec(metadata).unwrap(),
        )
        .unwrap();
        parse_context_manifest(directory.path()).unwrap()
    }

    #[test]
    fn a_folder_whose_metadata_answers_everything_is_asked_nothing() {
        let context = BuildSource::Context(PathBuf::from("."));
        let manifest = manifest_of(&set_up_metadata());
        let given = given(
            &context,
            &build_args(&[]),
            &manifest,
            manifest.metadata.as_ref(),
        );
        assert_eq!(
            given,
            Given {
                model: Some(PathBuf::from("model.gguf")),
                project_name: Some("qwen".to_string()),
                framework: true,
                format: Some("gguf".to_string()),
                model_type: Some("causal-lm".to_string()),
                task: Some("generate".to_string()),
                serving_backend: Some(BackendRequest::Pack("llama-cpp".to_string())),
                placement: Some(Placement::Native),
            }
        );
        assert!(open_questions(&given).is_empty());

        // The whole guided build: nothing is asked and nothing changes, so
        // the build runs as it would without questions.
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("model.gguf"), b"GGUF").unwrap();
        std::fs::write(directory.path().join("other.gguf"), b"GGUF").unwrap();
        std::fs::write(
            directory.path().join("metadata.json"),
            serde_json::to_vec(&set_up_metadata()).unwrap(),
        )
        .unwrap();
        let context = directory.path().to_string_lossy().into_owned();
        let mut args = build_args(&[context.as_str()]);
        guide_build(&mut args, None).expect("guided build");
        assert_eq!(args.model, None);
        assert_eq!(args.project_name, None);
        assert_eq!(args.format, None);
        assert_eq!(args.serving_backend, None);
        assert_eq!(args.placement, None);
        assert_eq!(args.output, None);
    }

    #[test]
    fn only_what_flags_and_metadata_leave_open_is_asked() {
        let context = BuildSource::Context(PathBuf::from("."));
        // metadata.json names the model file, format and backend; no
        // framework, so the model type and task are open.
        let manifest = manifest_of(&serde_json::json!({
            "model_file": "model.gguf",
            "format": "gguf",
            "metadata": {"serving": {"backend": "llama-cpp"}}
        }));
        let metadata = manifest.metadata.as_ref();
        let none = build_args(&[]);
        assert_eq!(
            open_questions(&given(&context, &none, &manifest, metadata)),
            [
                Question::ProjectName,
                Question::ModelType,
                Question::Task,
                Question::Placement
            ]
        );
        // A flag answers too, and before metadata.json.
        let flags = build_args(&[
            "--project-name",
            "mine",
            "--model-type",
            "embedding",
            "--serving-backend",
            "auto",
        ]);
        let answered = given(&context, &flags, &manifest, metadata);
        assert_eq!(answered.project_name.as_deref(), Some("mine"));
        assert_eq!(answered.model_type.as_deref(), Some("embedding"));
        assert_eq!(answered.serving_backend, Some(BackendRequest::Auto));
        // Under auto the load chooses the placement.
        assert_eq!(open_questions(&answered), [Question::Task]);
        // --metadata-json replaces metadata.json's metadata.
        let replaced = serde_json::json!({"serving": {"backend": "vllm", "placement": "process"}});
        let answered = given(&context, &none, &manifest, Some(&replaced));
        assert_eq!(
            answered.serving_backend,
            Some(BackendRequest::Pack("vllm".to_string()))
        );
        assert_eq!(answered.placement, Some(Placement::Process));

        // A legacy framework answers the format, model type and task.
        let legacy = manifest_of(&serde_json::json!({"framework": "llm"}));
        assert_eq!(
            open_questions(&given(&context, &none, &legacy, None)),
            [
                Question::ModelFile,
                Question::ProjectName,
                Question::ServingBackend,
                Question::Placement
            ]
        );
        // So does --framework; an empty answer answers nothing.
        let empty = manifest_of(&serde_json::json!({"project_name": " "}));
        let framework = build_args(&["--framework", "onnx"]);
        assert_eq!(
            open_questions(&given(&context, &framework, &empty, None)),
            [
                Question::ModelFile,
                Question::ProjectName,
                Question::ServingBackend,
                Question::Placement
            ]
        );

        // A model-file build has its model file and reads no metadata.json.
        let file = BuildSource::ModelFile(PathBuf::from("model.gguf"));
        assert_eq!(
            open_questions(&given(
                &file,
                &build_args(&["model.gguf"]),
                &ContextManifest::default(),
                None
            )),
            [
                Question::ProjectName,
                Question::Format,
                Question::ModelType,
                Question::Task,
                Question::ServingBackend,
                Question::Placement
            ]
        );
    }

    #[test]
    fn the_extension_of_a_kapsl_format_fixes_the_format() {
        assert_eq!(fixed_format(Path::new("m/model.GGUF")), Some("gguf"));
        assert_eq!(fixed_format(Path::new("model.onnx")), Some("onnx"));
        assert_eq!(
            fixed_format(Path::new("model.safetensors")),
            Some("safetensors")
        );
        assert_eq!(fixed_format(Path::new("model.json")), None);
        assert_eq!(fixed_format(Path::new("model")), None);
    }

    #[test]
    fn the_model_type_and_task_offer_only_what_fits() {
        // The build's own contract is marked; another format has its own.
        let llm = contract("onnx", "causal-lm", "generate");
        assert_eq!(model_type_default(&llm, "onnx", None), "causal-lm");
        assert_eq!(model_type_default(&llm, "gguf", None), "causal-lm");
        assert_eq!(
            model_type_default(&llm, "safetensors", Some("embed")),
            "embedding"
        );
        assert_eq!(model_type_default(&llm, "safetensors", None), "opaque");

        let (choices, marked) = model_type_choices("embedding");
        assert_eq!(
            labels(&choices),
            [
                "causal-lm",
                "embedding",
                "seq-classifier",
                "seq2seq",
                "opaque"
            ]
        );
        assert_eq!(marked, 1);
        // A type only a backend pack knows is kept.
        let (choices, marked) = model_type_choices("fake-echo");
        assert_eq!(choices[0].label, "fake-echo");
        assert_eq!(marked, 0);

        let (choices, marked) = task_choices("causal-lm", None);
        assert_eq!(labels(&choices), ["generate", "embed", "forward"]);
        assert_eq!(marked, 0);
        let (_, marked) = task_choices("causal-lm", Some("embed"));
        assert_eq!(marked, 1);
        // A reranker is a classifier; a task the type does not serve is not
        // marked.
        let (choices, marked) = task_choices("seq-classifier", Some("rerank"));
        assert_eq!(labels(&choices), ["classify", "rerank"]);
        assert_eq!(marked, 1);
        let (choices, marked) = task_choices("embedding", Some("generate"));
        assert_eq!(labels(&choices), ["embed"]);
        assert_eq!(marked, 0);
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
        // vllm runs in a process only, auto leaves the choice to the load,
        // and a backend no pack offers has nothing to choose from.
        let vllm = BackendRequest::parse("vllm").unwrap();
        assert_eq!(placement_choices(&offers, &vllm), None);
        assert_eq!(placement_choices(&offers, &BackendRequest::Auto), None);
        let unknown = BackendRequest::parse("nobody").unwrap();
        assert_eq!(placement_choices(&offers, &unknown), None);

        assert_eq!(placements_named(&[Placement::Process]), "process");
        assert_eq!(
            placements_named(&Placement::ALL),
            "native, process or container"
        );
    }

    #[test]
    fn the_package_metadata_names_the_backend_and_placement() {
        let metadata = serde_json::json!({
            "serving": {"backend": "Llama_CPP", "placement": "process"}
        });
        assert_eq!(
            serving_backend_of(&metadata),
            Some(BackendRequest::Pack("llama_cpp".to_string()))
        );
        assert_eq!(placement_of(&metadata), Some(Placement::Process));
        // A named backend stands over auto, as at load time.
        let onnx = serde_json::json!({
            "serving": {"backend": "auto", "backend_pack": "vendor.backend-1"}
        });
        assert_eq!(
            serving_backend_of(&onnx),
            Some(BackendRequest::Pack("vendor.backend-1".to_string()))
        );
        let auto = serde_json::json!({"serving": {"backend": "auto"}});
        assert_eq!(serving_backend_of(&auto), Some(BackendRequest::Auto));
        let nothing = serde_json::json!({"serving": {"placement": "vm"}});
        assert_eq!(serving_backend_of(&nothing), None);
        assert_eq!(placement_of(&nothing), None);
        assert_eq!(placement_of(&serde_json::json!({})), None);
    }

    #[test]
    fn the_defaults_are_what_the_build_takes() {
        let model = BuildSource::ModelFile(PathBuf::from("missing/model.gguf"));
        // A file that cannot be found has no name to take.
        assert_eq!(default_project_name(&model), "kapsl-model");
        let directory = tempfile::tempdir().unwrap();
        let context = directory.path().join("my-model");
        std::fs::create_dir(&context).unwrap();
        let file = context.join("tiny.gguf");
        std::fs::write(&file, b"GGUF").unwrap();
        assert_eq!(
            default_project_name(&BuildSource::Context(context.clone())),
            "my-model"
        );
        assert_eq!(default_project_name(&BuildSource::ModelFile(file)), "tiny");

        assert_eq!(
            default_output(&BuildSource::Context(context.clone()), "qwen"),
            context.join("qwen.aimod")
        );
        assert_eq!(default_output(&model, "qwen"), PathBuf::from("qwen.aimod"));
    }

    #[test]
    fn the_source_of_a_build_is_read_as_the_build_reads_it() {
        let directory = tempfile::tempdir().unwrap();
        let context = directory.path().to_string_lossy().into_owned();
        assert_eq!(
            BuildSource::of(&build_args(&[context.as_str()])).unwrap(),
            BuildSource::Context(directory.path().to_path_buf())
        );
        assert_eq!(
            BuildSource::of(&build_args(&["model.gguf"])).unwrap(),
            BuildSource::ModelFile(PathBuf::from("model.gguf"))
        );
        assert_eq!(
            BuildSource::of(&build_args(&["--model", "model.gguf"])).unwrap(),
            BuildSource::ModelFile(PathBuf::from("model.gguf"))
        );
        assert_eq!(
            BuildSource::of(&build_args(&[])).unwrap(),
            BuildSource::Context(PathBuf::from("."))
        );
        assert!(BuildSource::of(&build_args(&["model.gguf", "--model", "other.gguf"])).is_err());
    }

    #[test]
    fn the_summary_and_command_line_show_every_value() {
        // Only the output was asked; the rest comes from metadata.json.
        let source = BuildSource::Context(PathBuf::from("./models/qwen"));
        let manifest = manifest_of(&set_up_metadata());
        let mut args = build_args(&["./models/qwen"]);
        let given = given(&source, &args, &manifest, manifest.metadata.as_ref());
        args.output = Some(PathBuf::from("./qwen.aimod"));
        let served = contract("gguf", "causal-lm", "generate");
        let shown = shown_build(
            &args,
            &source,
            &given,
            given.model.clone(),
            "qwen".to_string(),
            &served,
        );
        assert_eq!(
            equivalent_command(&shown),
            "kapsl build ./models/qwen --model model.gguf --project-name qwen --format gguf \
             --model-type causal-lm --task generate --serving-backend llama-cpp \
             --placement native --output ./qwen.aimod --yes"
        );
        assert_eq!(
            summary_lines(&shown, Path::new("./models/qwen/model.gguf"), &served),
            [
                "Model    model.gguf",
                "Serves   gguf causal-lm, generate",
                "Backend  llama-cpp, native",
                "Package  ./qwen.aimod",
            ]
        );

        // The default output is shown, and --framework stands for the axes.
        let args = build_args(&["model.gguf", "--framework", "gguf"]);
        let file = BuildSource::ModelFile(PathBuf::from("model.gguf"));
        let shown = shown_build(
            &args,
            &file,
            &Given::default(),
            None,
            "model".to_string(),
            &served,
        );
        assert_eq!(
            equivalent_command(&shown),
            "kapsl build model.gguf --project-name model --framework gguf --output model.aimod \
             --yes"
        );
        assert_eq!(
            summary_lines(&shown, Path::new("model.gguf"), &served)[2],
            "Backend  auto, chosen when the model is loaded"
        );

        // What a shell would split or expand is quoted.
        let args = build_args(&[
            "model.gguf",
            "--project-name",
            "my model",
            "--metadata-json",
            r#"{"team":"inference"}"#,
        ]);
        assert_eq!(
            equivalent_command(&args),
            r#"kapsl build model.gguf --project-name 'my model' --metadata-json '{"team":"inference"}' --yes"#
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
