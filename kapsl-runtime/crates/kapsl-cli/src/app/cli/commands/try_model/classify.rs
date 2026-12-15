//! Classification: the classes a model scores highest for a text.

use kapsl_terminal::{Align, Ansi, Cell, Style, Table};

/// The `top` best classes of `scores`, best first, as (class index, score).
pub(super) fn top_classes(scores: &[f32], top: usize) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(top.max(1));
    ranked
}

/// A table of classes and scores. Neither the runtime nor the packages name
/// the classes today, so they are shown by index.
pub(super) fn render(classes: &[(usize, f32)], ansi: &Ansi) -> String {
    let mut table =
        Table::new([("CLASS", Align::Right), ("SCORE", Align::Right)]).header_style(Style::Dim);
    for (index, score) in classes {
        table.push_row([
            Cell::plain(index.to_string()),
            Cell::new(format!("{score:.4}"), Style::Teal),
        ]);
    }
    table.render(ansi)
}

#[cfg(test)]
mod tests {
    use super::{render, top_classes};
    use kapsl_terminal::Ansi;

    #[test]
    fn the_best_classes_come_first_and_ties_keep_class_order() {
        assert_eq!(
            top_classes(&[0.1, 0.6, 0.1, 0.2], 3),
            vec![(1, 0.6), (3, 0.2), (0, 0.1)]
        );
        assert_eq!(top_classes(&[0.5, 0.5], 0), vec![(0, 0.5)]);
        assert_eq!(top_classes(&[1.0], 5), vec![(0, 1.0)]);
    }

    #[test]
    fn classes_render_as_a_table() {
        let table = render(&[(1, 0.6), (3, 0.25)], &Ansi::with_color(false));
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("CLASS") && lines[0].contains("SCORE"));
        assert!(lines[1].trim_start().starts_with('1') && lines[1].ends_with("0.6000"));
        assert!(lines[2].ends_with("0.2500"));
    }
}
