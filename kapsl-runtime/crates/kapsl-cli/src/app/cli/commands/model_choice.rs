//! Choosing one of the models a runtime has loaded: by the name given on the
//! command line, or picked from a list when a person is at the terminal.

use super::model_list::ListedModel;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_terminal::prompt::{self, Choice, PromptError};

/// The model `requested` names among `available`: the listed spelling when
/// it is listed (names match case-insensitively, as the runtime resolves
/// them), the text as given when it is an id or `name:version`, which the
/// runtime resolves itself, and `None` otherwise.
pub(crate) fn match_model(available: &[String], requested: &str) -> Option<String> {
    let requested = requested.trim();
    if requested.is_empty() {
        return None;
    }
    if let Some(name) = available
        .iter()
        .find(|name| name.eq_ignore_ascii_case(requested))
    {
        return Some(name.clone());
    }
    let is_id = requested.parse::<u32>().is_ok();
    let is_versioned = requested
        .rsplit_once(':')
        .is_some_and(|(name, _)| available.iter().any(|n| n.eq_ignore_ascii_case(name)));
    (is_id || is_versioned).then(|| requested.to_string())
}

pub(crate) fn not_loaded(requested: &str, available: &[String]) -> String {
    if available.is_empty() {
        format!("The model '{requested}' is not loaded: no models are loaded.")
    } else {
        format!(
            "The model '{requested}' is not loaded. Available models: {}",
            available.join(", ")
        )
    }
}

/// Decides which of the `available` models of the runtime at `base_url` to
/// use. With no name and several models loaded, an interactive session asks;
/// anything else is an error naming them and how to pick one with
/// `kapsl <command> <MODEL>`.
pub(crate) fn choose_model(
    available: &[String],
    base_url: &str,
    requested: Option<&str>,
    can_ask: bool,
    command: &str,
) -> Result<String, DynError> {
    if let Some(requested) = requested {
        return match_model(available, requested)
            .ok_or_else(|| dyn_error_from_message(not_loaded(requested, available)));
    }
    match available {
        [] => Err(dyn_error_from_message(format!(
            "No models are loaded in the runtime at {}. Load one with \
             `kapsl add-model --model <package>`.",
            base_url
        ))),
        [only] => Ok(only.clone()),
        _ if can_ask => ask_for_model(available),
        _ => Err(dyn_error_from_message(format!(
            "Several models are loaded ({}); name one: kapsl {command} <MODEL>",
            available.join(", ")
        ))),
    }
}

/// The model of `GET /api/models` to use, chosen as [`choose_model`] does
/// among the names of `models`.
pub(super) fn choose_listed_model<'a>(
    models: &'a [ListedModel],
    base_url: &str,
    requested: Option<&str>,
    can_ask: bool,
    command: &str,
) -> Result<&'a ListedModel, DynError> {
    let names = model_names(models);
    let chosen = choose_model(&names, base_url, requested, can_ask, command)?;
    find_model(models, &chosen)
        .ok_or_else(|| dyn_error_from_message(format!("The model '{chosen}' is not loaded.")))
}

/// The names of the models to choose from: one per primary entry (replicas
/// share their primary's name), sorted.
fn model_names(models: &[ListedModel]) -> Vec<String> {
    let mut names: Vec<String> = models
        .iter()
        .filter(|model| is_primary(model))
        .map(|model| model.name.clone())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The listed model `chosen` names: by name (as the model choice spells
/// it), by `name:version`, or by id.
fn find_model<'a>(models: &'a [ListedModel], chosen: &str) -> Option<&'a ListedModel> {
    let primaries = || models.iter().filter(|model| is_primary(model));
    if let Ok(id) = chosen.parse::<u32>() {
        if let Some(model) = models.iter().find(|model| model.id == id) {
            return Some(model);
        }
    }
    if let Some(model) = primaries().find(|model| model.name.eq_ignore_ascii_case(chosen)) {
        return Some(model);
    }
    let (name, version) = chosen.rsplit_once(':')?;
    primaries().find(|model| model.name.eq_ignore_ascii_case(name) && model.version == version)
}

fn is_primary(model: &ListedModel) -> bool {
    model.base_model_id.is_none_or(|base| base == model.id)
}

fn ask_for_model(available: &[String]) -> Result<String, DynError> {
    let choices: Vec<Choice> = available.iter().map(|name| Choice::new(name, "")).collect();
    match prompt::select("Model loaded in the runtime", &choices, 0) {
        Ok(picked) => Ok(available[picked].clone()),
        Err(PromptError::Cancelled) => Err(dyn_error_from_message("No model chosen.")),
        Err(PromptError::Io(error)) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{choose_listed_model, find_model, match_model, model_names, not_loaded};
    use crate::app::cli::commands::model_list::ListedModel;

    fn loaded() -> Vec<String> {
        vec!["coder".to_string(), "qwen".to_string()]
    }

    #[test]
    fn a_listed_name_matches_in_its_listed_spelling() {
        assert_eq!(match_model(&loaded(), "QWEN").as_deref(), Some("qwen"));
        assert_eq!(match_model(&loaded(), " coder ").as_deref(), Some("coder"));
    }

    #[test]
    fn ids_and_versions_of_listed_models_are_left_to_the_runtime() {
        assert_eq!(match_model(&loaded(), "3").as_deref(), Some("3"));
        assert_eq!(
            match_model(&loaded(), "qwen:1.0").as_deref(),
            Some("qwen:1.0")
        );
        assert_eq!(match_model(&loaded(), "llama:1.0"), None);
        assert_eq!(match_model(&loaded(), "llama"), None);
        assert_eq!(match_model(&loaded(), "  "), None);
    }

    fn listed(id: u32, name: &str, base_model_id: u32) -> ListedModel {
        serde_json::from_value(serde_json::json!({
            "id": id, "name": name, "version": "1", "base_model_id": base_model_id
        }))
        .unwrap()
    }

    #[test]
    fn replicas_do_not_repeat_their_primary() {
        let models = vec![
            listed(1, "bge", 1),
            listed(5, "bge", 1),
            listed(2, "jina", 2),
        ];
        assert_eq!(model_names(&models), vec!["bge", "jina"]);
        assert_eq!(find_model(&models, "BGE").unwrap().id, 1);
        assert_eq!(find_model(&models, "bge:1").unwrap().id, 1);
        assert_eq!(find_model(&models, "2").unwrap().name, "jina");
        // A replica is found by its own id.
        assert_eq!(find_model(&models, "5").unwrap().id, 5);
        assert!(find_model(&models, "bge:9").is_none());
        assert!(find_model(&models, "missing").is_none());
    }

    #[test]
    fn a_listed_model_is_chosen_as_a_name_is() {
        let models = vec![listed(1, "bge", 1), listed(2, "jina", 2)];
        let chosen = |requested| {
            choose_listed_model(&models, "http://127.0.0.1:9095", requested, false, "show")
                .map(|model| model.id)
                .map_err(|error| error.to_string())
        };
        assert_eq!(chosen(Some("jina")), Ok(2));
        assert_eq!(chosen(Some("1")), Ok(1));
        assert_eq!(
            chosen(Some("llama")),
            Err("The model 'llama' is not loaded. Available models: bge, jina".to_string())
        );
        // Several models and nobody to ask: name one.
        assert_eq!(
            chosen(None),
            Err("Several models are loaded (bge, jina); name one: kapsl show <MODEL>".to_string())
        );
        let only = vec![listed(4, "qwen", 4)];
        let model = choose_listed_model(&only, "http://127.0.0.1:9095", None, false, "show");
        assert_eq!(model.unwrap().id, 4);
    }

    #[test]
    fn a_missing_model_names_the_loaded_ones() {
        assert_eq!(
            not_loaded("llama", &loaded()),
            "The model 'llama' is not loaded. Available models: coder, qwen"
        );
        assert_eq!(
            not_loaded("llama", &[]),
            "The model 'llama' is not loaded: no models are loaded."
        );
    }
}
