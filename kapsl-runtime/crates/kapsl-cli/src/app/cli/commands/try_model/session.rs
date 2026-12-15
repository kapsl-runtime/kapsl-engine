//! A `kapsl try` run: the inputs given on the command line or piped in,
//! answered once, or an interactive session at a terminal. Results go to
//! standard output; prompts and notices to standard error.

use super::client::TryClient;
use super::target::Mode;
use super::{classify, embed, rerank, tensor};
use crate::app::cli::commands::runtime_client::api_error;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_terminal::Ansi;
use std::io::{BufRead, Write};

const HELP: &str = "\
Type an input and press Enter.
  embed     each line is embedded and compared with the earlier ones
  classify  each line is classified
  rerank    a query line, then one document per line; an empty line ranks them
Commands: /help, /bye (or Ctrl+D)";

pub(super) struct Trial {
    pub(super) client: TryClient,
    pub(super) model: String,
    pub(super) model_id: u32,
    pub(super) mode: Mode,
    pub(super) query: Option<String>,
    pub(super) top: usize,
    pub(super) json: bool,
}

impl Trial {
    /// Answers the inputs once.
    pub(super) fn run_once(&self, inputs: &[String]) -> Result<(), DynError> {
        quiet_when_reader_leaves(match self.mode {
            Mode::Embed => self.embed_batch(inputs),
            Mode::Rerank => {
                let query = self.query.as_deref().ok_or_else(|| {
                    dyn_error_from_message(format!(
                        "'{}' ranks documents against a query: give it with --query TEXT.",
                        self.model
                    ))
                })?;
                self.rerank(query, inputs)
            }
            Mode::Classify => inputs
                .iter()
                .try_for_each(|text| self.classify(text, inputs.len() > 1)),
            Mode::Tensor => Err(dyn_error_from_message(
                "a tensor request needs --input-json FILE",
            )),
        })
    }

    /// Sends a request body the person wrote and shows the output tensor.
    pub(super) fn run_request_body(&self, body: &str) -> Result<(), DynError> {
        let answer = self
            .client
            .infer_raw(self.model_id, body)
            .map_err(api_error)?;
        quiet_when_reader_leaves(self.show(&answer, |answer| {
            Ok(format!(
                "{}\n",
                tensor::render(&tensor::parse_packet(answer)?)
            ))
        }))
    }

    /// One input per line until `/bye` or the end of input.
    pub(super) fn run_interactive(&self) -> Result<(), DynError> {
        let ansi = Ansi::new();
        eprintln!(
            "{}",
            ansi.dim(&format!(
                "Trying '{}' ({}) at {}. /help for help, /bye or Ctrl+D to leave.",
                self.model,
                self.mode.label(),
                self.client.base_url()
            ))
        );
        let mut session = Interactive::default();
        let stdin = std::io::stdin();
        let mut line = String::new();
        loop {
            eprint!(
                "{}",
                ansi.teal(session.prompt(self.mode, self.query.is_some()))
            );
            let _ = std::io::stderr().flush();
            line.clear();
            if stdin.lock().read_line(&mut line)? == 0 {
                eprintln!();
                return Ok(());
            }
            let text = line.trim_end_matches(['\r', '\n']);
            match text.trim() {
                "/bye" | "/exit" | "/quit" => return Ok(()),
                "/help" => {
                    eprintln!("{HELP}");
                    continue;
                }
                _ => {}
            }
            if let Err(error) = quiet_when_reader_leaves(self.answer_line(&mut session, text)) {
                eprintln!("{}", ansi.red(&format!("error: {error}")));
            }
        }
    }

    fn answer_line(&self, session: &mut Interactive, text: &str) -> Result<(), DynError> {
        match self.mode {
            Mode::Embed if !text.trim().is_empty() => self.embed_one(session, text),
            Mode::Classify if !text.trim().is_empty() => self.classify(text, false),
            Mode::Rerank => {
                let query = self.query.clone().or_else(|| session.query.clone());
                match (query, text.trim().is_empty()) {
                    (None, true) => Ok(()),
                    (None, false) => {
                        session.query = Some(text.to_string());
                        Ok(())
                    }
                    (Some(_), false) => {
                        session.documents.push(text.to_string());
                        Ok(())
                    }
                    (Some(query), true) => {
                        let documents = std::mem::take(&mut session.documents);
                        session.query = None;
                        if documents.is_empty() {
                            return Ok(());
                        }
                        self.rerank(&query, &documents)
                    }
                }
            }
            _ => Ok(()),
        }
    }

    fn embed_batch(&self, texts: &[String]) -> Result<(), DynError> {
        let answer = self.client.embed(&self.model, texts).map_err(api_error)?;
        self.show(&answer, |answer| {
            let vectors = embed::parse_embeddings(answer)?;
            let mut text = String::new();
            for (index, (input, vector)) in texts.iter().zip(&vectors).enumerate() {
                text.push_str(&embed::summary_line(index + 1, input, vector));
                text.push('\n');
            }
            if (2..=embed::MAX_PAIRWISE).contains(&vectors.len()) {
                text.push_str("cosine similarity\n");
                for line in embed::pairwise_lines(&vectors) {
                    text.push_str(&format!("  {line}\n"));
                }
            }
            Ok(text)
        })
    }

    fn embed_one(&self, session: &mut Interactive, input: &str) -> Result<(), DynError> {
        let answer = self
            .client
            .embed(&self.model, &[input.to_string()])
            .map_err(api_error)?;
        let mut vector = None;
        self.show(&answer, |answer| {
            let parsed = embed::parse_embeddings(answer)?
                .into_iter()
                .next()
                .ok_or("the runtime returned no embedding")?;
            let mut text = embed::summary_line(session.embedded.len() + 1, input, &parsed);
            text.push('\n');
            for line in embed::nearest_lines(&parsed, &session.embedded) {
                text.push_str(&format!("    {line}\n"));
            }
            vector = Some(parsed);
            Ok(text)
        })?;
        if let Some(vector) = vector {
            session.embedded.push((input.to_string(), vector));
        }
        Ok(())
    }

    fn rerank(&self, query: &str, documents: &[String]) -> Result<(), DynError> {
        let answer = self
            .client
            .rerank(&self.model, query, documents)
            .map_err(api_error)?;
        self.show(&answer, |answer| {
            let results = rerank::parse_results(answer)?;
            Ok(rerank::render(&results, documents, &Ansi::for_stdout()))
        })
    }

    fn classify(&self, input: &str, label_input: bool) -> Result<(), DynError> {
        let answer = self
            .client
            .infer_text(self.model_id, input)
            .map_err(api_error)?;
        self.show(&answer, |answer| {
            let rows = tensor::float_rows(&tensor::parse_packet(answer)?)?;
            let scores = rows.first().ok_or("the runtime returned no scores")?;
            let mut text = String::new();
            if label_input {
                text.push_str(&embed::quoted(input));
                text.push('\n');
            }
            text.push_str(&classify::render(
                &classify::top_classes(scores, self.top),
                &Ansi::for_stdout(),
            ));
            Ok(text)
        })
    }

    /// Prints the runtime's answer: as it came with `--json`, else as
    /// `summarize` puts it.
    fn show(
        &self,
        answer: &str,
        summarize: impl FnOnce(&str) -> Result<String, Box<dyn std::error::Error + Send + Sync>>,
    ) -> Result<(), DynError> {
        let text = if self.json {
            pretty_json(answer)
        } else {
            summarize(answer).map_err(|error| {
                dyn_error_from_message(format!("the runtime sent an unexpected response: {error}"))
            })?
        };
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(text.as_bytes())?;
        if !text.ends_with('\n') {
            stdout.write_all(b"\n")?;
        }
        stdout.flush()?;
        Ok(())
    }
}

/// What an interactive session remembers between lines.
#[derive(Default)]
struct Interactive {
    /// Texts embedded so far, compared with each new one.
    embedded: Vec<(String, Vec<f32>)>,
    /// The rerank query being collected for, and its documents.
    query: Option<String>,
    documents: Vec<String>,
}

impl Interactive {
    fn prompt(&self, mode: Mode, fixed_query: bool) -> &'static str {
        match mode {
            Mode::Rerank if !fixed_query && self.query.is_none() => "query› ",
            Mode::Rerank => "document› ",
            _ => "› ",
        }
    }
}

fn pretty_json(answer: &str) -> String {
    serde_json::from_str::<serde_json::Value>(answer)
        .ok()
        .and_then(|value| serde_json::to_string_pretty(&value).ok())
        .unwrap_or_else(|| answer.to_string())
}

/// A closed standard output, as with `kapsl try ... | head -1`, ends the run
/// quietly.
fn quiet_when_reader_leaves(result: Result<(), DynError>) -> Result<(), DynError> {
    match result {
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            Ok(())
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::{pretty_json, quiet_when_reader_leaves, Interactive};
    use crate::app::cli::commands::try_model::target::Mode;
    use crate::app::error::dyn_error_from_message;

    #[test]
    fn rerank_prompts_for_a_query_then_documents() {
        let mut session = Interactive::default();
        assert_eq!(session.prompt(Mode::Rerank, false), "query› ");
        session.query = Some("q".to_string());
        assert_eq!(session.prompt(Mode::Rerank, false), "document› ");
        assert_eq!(
            Interactive::default().prompt(Mode::Rerank, true),
            "document› "
        );
        assert_eq!(Interactive::default().prompt(Mode::Embed, false), "› ");
    }

    #[test]
    fn json_is_pretty_printed_when_it_parses() {
        assert_eq!(pretty_json(r#"{"a":1}"#), "{\n  \"a\": 1\n}");
        assert_eq!(pretty_json("not json"), "not json");
    }

    #[test]
    fn only_a_closed_output_is_quiet() {
        let gone: crate::DynError = Box::new(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        assert!(quiet_when_reader_leaves(Err(gone)).is_ok());
        assert!(quiet_when_reader_leaves(Err(dyn_error_from_message("no"))).is_err());
    }
}
