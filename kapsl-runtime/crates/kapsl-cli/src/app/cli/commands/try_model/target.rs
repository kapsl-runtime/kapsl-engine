//! Which model to try, and how: the runtime lists each model's task, and the
//! task decides the request.

use crate::app::cli::commands::model_list::ListedModel;

/// What `kapsl try` sends a model and shows from its answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// `POST /v1/embeddings`: vectors and how close the texts land.
    Embed,
    /// `POST /v1/rerank`: documents ordered against a query.
    Rerank,
    /// `POST /api/models/{id}/infer` with a text: the best classes.
    Classify,
    /// `POST /api/models/{id}/infer` with the body of `--input-json`: the
    /// output tensor.
    Tensor,
}

impl Mode {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Rerank => "rerank",
            Self::Classify => "classify",
            Self::Tensor => "tensor",
        }
    }
}

/// The names of the models to choose from: one per primary entry (replicas
/// share their primary's name), sorted.
pub(super) fn model_names(models: &[ListedModel]) -> Vec<String> {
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
pub(super) fn find_model<'a>(models: &'a [ListedModel], chosen: &str) -> Option<&'a ListedModel> {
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

/// How to try `model`, or why `kapsl try` cannot. `--input-json` sends its
/// body to any model.
pub(super) fn mode_for(model: &ListedModel, has_input_json: bool) -> Result<Mode, String> {
    if has_input_json {
        return Ok(Mode::Tensor);
    }
    let name = &model.name;
    let task = model.task.as_deref().unwrap_or("").to_ascii_lowercase();
    let is_chat =
        task == "generate" || (task.is_empty() && model.model_type.as_deref() == Some("causal-lm"));
    if is_chat {
        return Err(format!(
            "'{name}' is a chat model: talk to it with `kapsl chat {name}`."
        ));
    }
    if let Some(input) = &model.preprocess {
        return Err(format!(
            "'{name}' takes {input} input, which `kapsl try` cannot send yet. \
             Send a request body with --input-json FILE."
        ));
    }
    match task.as_str() {
        "embed" => Ok(Mode::Embed),
        "rerank" => Ok(Mode::Rerank),
        "classify" => Ok(Mode::Classify),
        _ => {
            let described = if task.is_empty() {
                "declares no task".to_string()
            } else {
                format!("serves `{task}`")
            };
            Err(format!(
                "'{name}' {described}, so its inputs are model-specific tensors. \
                 Send a request body with --input-json FILE."
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{find_model, mode_for, model_names, Mode};
    use crate::app::cli::commands::model_list::ListedModel;

    fn model(id: u32, name: &str, task: Option<&str>) -> ListedModel {
        let mut json = serde_json::json!({
            "id": id, "name": name, "version": "1", "base_model_id": id
        });
        if let Some(task) = task {
            json["task"] = serde_json::json!(task);
        }
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn replicas_do_not_repeat_their_primary() {
        let mut replica = model(5, "bge", Some("embed"));
        replica.base_model_id = Some(1);
        let models = vec![
            model(1, "bge", Some("embed")),
            replica,
            model(2, "jina", None),
        ];
        assert_eq!(model_names(&models), vec!["bge", "jina"]);
        assert_eq!(find_model(&models, "BGE").unwrap().id, 1);
        assert_eq!(find_model(&models, "bge:1").unwrap().id, 1);
        assert_eq!(find_model(&models, "2").unwrap().name, "jina");
        assert!(find_model(&models, "bge:9").is_none());
        assert!(find_model(&models, "missing").is_none());
    }

    #[test]
    fn the_task_picks_the_mode() {
        assert_eq!(
            mode_for(&model(1, "bge", Some("embed")), false),
            Ok(Mode::Embed)
        );
        assert_eq!(
            mode_for(&model(1, "j", Some("rerank")), false),
            Ok(Mode::Rerank)
        );
        assert_eq!(
            mode_for(&model(1, "e", Some("CLASSIFY")), false),
            Ok(Mode::Classify)
        );
        assert_eq!(
            mode_for(&model(1, "x", Some("forward")), true),
            Ok(Mode::Tensor)
        );
    }

    #[test]
    fn what_try_cannot_send_says_what_to_do_instead() {
        let chat = mode_for(&model(1, "qwen", Some("generate")), false).unwrap_err();
        assert!(chat.contains("`kapsl chat qwen`"), "{chat}");
        let mut legacy = model(1, "llama", None);
        legacy.model_type = Some("causal-lm".to_string());
        assert!(mode_for(&legacy, false).unwrap_err().contains("kapsl chat"));
        let mut vision = model(1, "yolo", Some("detect"));
        vision.preprocess = Some("vision".to_string());
        let media = mode_for(&vision, false).unwrap_err();
        assert!(
            media.contains("vision input") && media.contains("--input-json"),
            "{media}"
        );
        let forward = mode_for(&model(1, "net", Some("forward")), false).unwrap_err();
        assert!(forward.contains("serves `forward`"), "{forward}");
        let none = mode_for(&model(1, "net", None), false).unwrap_err();
        assert!(none.contains("declares no task"), "{none}");
    }
}
