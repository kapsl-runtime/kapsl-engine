//! Embeddings: what a vector looks like, and how close two texts land.

/// Values of a vector shown in its summary line.
const SHOWN_VALUES: usize = 4;
/// Texts compared pairwise in one run; beyond that the pairs would drown the
/// summaries.
pub(super) const MAX_PAIRWISE: usize = 12;
/// Earlier texts a new one is compared with in an interactive session.
pub(super) const NEAREST_SHOWN: usize = 5;

#[derive(serde::Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingEntry>,
}

#[derive(serde::Deserialize)]
struct EmbeddingEntry {
    index: usize,
    embedding: Vec<f32>,
}

/// The vectors in `POST /v1/embeddings`'s answer, in input order.
pub(super) fn parse_embeddings(body: &str) -> Result<Vec<Vec<f32>>, String> {
    let mut entries = serde_json::from_str::<EmbeddingResponse>(body)
        .map_err(|error| format!("embedding response: {error}"))?
        .data;
    entries.sort_by_key(|entry| entry.index);
    Ok(entries.into_iter().map(|entry| entry.embedding).collect())
}

pub(super) fn norm(vector: &[f32]) -> f32 {
    vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt() as f32
}

/// Cosine similarity; 0 when either vector is all zeros.
pub(super) fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let scale = f64::from(norm(left)) * f64::from(norm(right));
    if scale == 0.0 {
        0.0
    } else {
        (dot / scale) as f32
    }
}

/// `[n] dim 384 · norm 1.000 · 0.0123 -0.0456 0.0789 0.0012 …  text`
pub(super) fn summary_line(number: usize, text: &str, vector: &[f32]) -> String {
    let mut values = vector
        .iter()
        .take(SHOWN_VALUES)
        .map(|value| format!("{value:.4}"))
        .collect::<Vec<_>>()
        .join(" ");
    if vector.len() > SHOWN_VALUES {
        values.push_str(" …");
    }
    format!(
        "[{number}] dim {} · norm {:.3} · {values}  {}",
        vector.len(),
        norm(vector),
        quoted(text)
    )
}

/// Every pair of the vectors, in input order: `[1] ↔ [2]  0.873`.
pub(super) fn pairwise_lines(vectors: &[Vec<f32>]) -> Vec<String> {
    let mut lines = Vec::new();
    for (left_index, left) in vectors.iter().enumerate() {
        for (offset, right) in vectors[left_index + 1..].iter().enumerate() {
            let right_index = left_index + 1 + offset;
            lines.push(format!(
                "[{}] ↔ [{}]  {:.3}",
                left_index + 1,
                right_index + 1,
                cosine(left, right)
            ));
        }
    }
    lines
}

/// The earlier texts closest to `vector`, most similar first:
/// `↔ [3] 0.912  text`.
pub(super) fn nearest_lines(vector: &[f32], earlier: &[(String, Vec<f32>)]) -> Vec<String> {
    let mut scored: Vec<(usize, f32)> = earlier
        .iter()
        .enumerate()
        .map(|(index, (_, other))| (index, cosine(vector, other)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored
        .into_iter()
        .take(NEAREST_SHOWN)
        .map(|(index, score)| {
            format!(
                "↔ [{}] {score:.3}  {}",
                index + 1,
                quoted(&earlier[index].0)
            )
        })
        .collect()
}

/// A text as shown beside its numbers: quoted, on one line, cut at 60
/// characters.
pub(super) fn quoted(text: &str) -> String {
    const LIMIT: usize = 60;
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > LIMIT {
        let cut: String = flat.chars().take(LIMIT - 1).collect();
        format!("\"{cut}…\"")
    } else {
        format!("\"{flat}\"")
    }
}

#[cfg(test)]
mod tests {
    use super::{
        cosine, nearest_lines, norm, pairwise_lines, parse_embeddings, quoted, summary_line,
    };

    #[test]
    fn the_runtime_answer_parses_in_input_order() {
        let body = r#"{"object":"list","model":"bge","data":[
            {"object":"embedding","index":1,"embedding":[0.0,1.0]},
            {"object":"embedding","index":0,"embedding":[1.0,0.0]}],
            "usage":{"prompt_tokens":4,"total_tokens":4}}"#;
        assert_eq!(
            parse_embeddings(body).unwrap(),
            vec![vec![1.0, 0.0], vec![0.0, 1.0]]
        );
        assert!(parse_embeddings(r#"{"data":"no"}"#).is_err());
    }

    #[test]
    fn norms_and_cosines() {
        assert_eq!(norm(&[3.0, 4.0]), 5.0);
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 2.0]).abs() < 1e-6);
        assert!((cosine(&[1.0, 1.0], &[-1.0, -1.0]) + 1.0).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn a_summary_shows_size_norm_first_values_and_the_text() {
        assert_eq!(
            summary_line(2, "hello\n world", &[0.6, -0.8, 0.0, 0.0, 0.0]),
            "[2] dim 5 · norm 1.000 · 0.6000 -0.8000 0.0000 0.0000 …  \"hello world\""
        );
        assert_eq!(
            summary_line(1, "x", &[1.0]),
            "[1] dim 1 · norm 1.000 · 1.0000  \"x\""
        );
    }

    #[test]
    fn pairs_come_in_input_order_and_nearest_by_score() {
        let vectors = vec![vec![1.0, 0.0], vec![1.0, 1.0], vec![0.0, 1.0]];
        assert_eq!(
            pairwise_lines(&vectors),
            vec!["[1] ↔ [2]  0.707", "[1] ↔ [3]  0.000", "[2] ↔ [3]  0.707"]
        );
        let earlier = vec![
            ("east".to_string(), vec![1.0, 0.0]),
            ("north".to_string(), vec![0.0, 1.0]),
        ];
        assert_eq!(
            nearest_lines(&[0.1, 1.0], &earlier),
            vec!["↔ [2] 0.995  \"north\"", "↔ [1] 0.100  \"east\""]
        );
    }

    #[test]
    fn long_texts_are_cut() {
        let long = "word ".repeat(30);
        let shown = quoted(&long);
        assert_eq!(shown.chars().count(), 62);
        assert!(shown.ends_with("…\""));
    }
}
