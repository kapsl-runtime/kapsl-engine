//! Reranking: documents in the order a cross-encoder puts them.

use super::embed::quoted;
use kapsl_terminal::{Align, Ansi, Cell, Style, Table};

/// One document's place in `POST /v1/rerank`'s answer.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub(super) struct Ranked {
    /// The document's position in the request, from 0.
    pub(super) index: usize,
    pub(super) relevance_score: f32,
}

#[derive(serde::Deserialize)]
struct RerankResponse {
    results: Vec<Ranked>,
}

pub(super) fn parse_results(body: &str) -> Result<Vec<Ranked>, String> {
    serde_json::from_str::<RerankResponse>(body)
        .map(|response| response.results)
        .map_err(|error| format!("rerank response: {error}"))
}

/// The documents best first, with their raw scores (a cross-encoder's
/// scores are not probabilities, so only their order and gaps mean
/// something).
pub(super) fn render(results: &[Ranked], documents: &[String], ansi: &Ansi) -> String {
    let mut table = Table::new([
        ("RANK", Align::Right),
        ("SCORE", Align::Right),
        ("DOC", Align::Right),
        ("TEXT", Align::Left),
    ])
    .header_style(Style::Dim);
    for (rank, result) in results.iter().enumerate() {
        let text = documents
            .get(result.index)
            .map(|document| quoted(document))
            .unwrap_or_default();
        table.push_row([
            Cell::plain((rank + 1).to_string()),
            Cell::new(format!("{:.3}", result.relevance_score), Style::Teal),
            Cell::plain((result.index + 1).to_string()),
            Cell::plain(text),
        ]);
    }
    table.render(ansi)
}

#[cfg(test)]
mod tests {
    use super::{parse_results, render, Ranked};
    use kapsl_terminal::Ansi;

    #[test]
    fn the_runtime_answer_parses_and_renders_best_first() {
        let body = r#"{"model":"jina","object":"list","results":[
            {"index":1,"relevance_score":4.25},{"index":0,"relevance_score":-2.5}],
            "usage":{"prompt_tokens":0,"total_tokens":0}}"#;
        let results = parse_results(body).unwrap();
        assert_eq!(
            results,
            vec![
                Ranked {
                    index: 1,
                    relevance_score: 4.25
                },
                Ranked {
                    index: 0,
                    relevance_score: -2.5
                }
            ]
        );
        let documents = vec!["hi".to_string(), "The giant panda is a bear.".to_string()];
        let table = render(&results, &documents, &Ansi::with_color(false));
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("RANK") && lines[0].contains("TEXT"));
        assert!(lines[1].contains("4.250") && lines[1].contains("\"The giant panda is a bear.\""));
        assert!(lines[2].contains("-2.500") && lines[2].contains("\"hi\""));
        assert!(parse_results("[]").is_err());
    }
}
