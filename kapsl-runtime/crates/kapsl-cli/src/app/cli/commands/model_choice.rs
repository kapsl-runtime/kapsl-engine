//! Choosing one of the models a runtime has loaded: by the name given on the
//! command line, or from a numbered list when a person is at the terminal.

use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_terminal::Ansi;
use std::io::{BufRead, Write};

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

/// The model picked by an answer to the numbered list: its number or name.
fn pick_model(available: &[String], answer: &str) -> Option<String> {
    let answer = answer.trim();
    match answer.parse::<usize>() {
        Ok(number) if (1..=available.len()).contains(&number) => {
            Some(available[number - 1].clone())
        }
        Ok(_) => None,
        Err(_) => match_model(available, answer),
    }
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

fn ask_for_model(available: &[String]) -> Result<String, DynError> {
    let ansi = Ansi::new();
    eprintln!("{}", ansi.bold("Models loaded in the runtime:"));
    for (index, name) in available.iter().enumerate() {
        eprintln!("  {:>2}  {}", index + 1, name);
    }
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        eprint!("Model [1-{}]: ", available.len());
        let _ = std::io::stderr().flush();
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Err(dyn_error_from_message("No model chosen."));
        }
        match pick_model(available, &line) {
            Some(model) => return Ok(model),
            None => eprintln!(
                "{}",
                ansi.dim("Type a number from the list or a model name.")
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{match_model, not_loaded, pick_model};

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

    #[test]
    fn the_picker_takes_a_number_or_a_name() {
        assert_eq!(pick_model(&loaded(), "2\n").as_deref(), Some("qwen"));
        assert_eq!(pick_model(&loaded(), "coder").as_deref(), Some("coder"));
        assert_eq!(pick_model(&loaded(), "0"), None);
        assert_eq!(pick_model(&loaded(), "3"), None);
        assert_eq!(pick_model(&loaded(), ""), None);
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
