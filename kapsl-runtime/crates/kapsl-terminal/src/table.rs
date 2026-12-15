//! Column-aligned tables for terminal output.
//!
//! Cells are padded on their plain text and styled afterwards: padding a
//! styled string would count its escape codes as width and misalign the
//! columns whenever colour is on.

use crate::ansi::{Ansi, Style};

/// Which side of its column a cell is pushed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
}

/// One table cell: plain text and the style it is printed in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    text: String,
    style: Style,
}

impl Cell {
    pub fn new(text: impl Into<String>, style: Style) -> Self {
        Self {
            text: text.into(),
            style,
        }
    }

    pub fn plain(text: impl Into<String>) -> Self {
        Self::new(text, Style::Plain)
    }

    fn width(&self) -> usize {
        self.text.chars().count()
    }
}

/// A table with a header row, columns two spaces apart. A short row is
/// filled with empty cells.
pub struct Table {
    headers: Vec<&'static str>,
    aligns: Vec<Align>,
    rows: Vec<Vec<Cell>>,
    indent: &'static str,
    header_style: Style,
}

impl Table {
    pub fn new(columns: impl IntoIterator<Item = (&'static str, Align)>) -> Self {
        let (headers, aligns) = columns.into_iter().unzip();
        Self {
            headers,
            aligns,
            rows: Vec::new(),
            indent: "",
            header_style: Style::Plain,
        }
    }

    /// Text put in front of every line, header included.
    pub fn indent(mut self, indent: &'static str) -> Self {
        self.indent = indent;
        self
    }

    pub fn header_style(mut self, style: Style) -> Self {
        self.header_style = style;
        self
    }

    pub fn push_row(&mut self, cells: impl IntoIterator<Item = Cell>) {
        let mut row: Vec<Cell> = cells.into_iter().collect();
        debug_assert!(row.len() <= self.headers.len(), "more cells than columns");
        row.resize_with(self.headers.len(), || Cell::plain(""));
        self.rows.push(row);
    }

    /// The header and every row, one line each, each ending in a newline and
    /// none ending in spaces.
    pub fn render(&self, ansi: &Ansi) -> String {
        let mut widths: Vec<usize> = self.headers.iter().map(|h| h.chars().count()).collect();
        for row in &self.rows {
            for (width, cell) in widths.iter_mut().zip(row) {
                *width = (*width).max(cell.width());
            }
        }

        let header: Vec<Cell> = self
            .headers
            .iter()
            .map(|h| Cell::new(*h, self.header_style))
            .collect();
        let mut output = String::new();
        for row in std::iter::once(&header).chain(&self.rows) {
            let mut line = String::from(self.indent);
            for (index, cell) in row.iter().enumerate() {
                if index > 0 {
                    line.push_str("  ");
                }
                let pad = " ".repeat(widths[index] - cell.width());
                let text = ansi.paint(cell.style, &cell.text);
                match self.aligns[index] {
                    Align::Left => {
                        line.push_str(&text);
                        line.push_str(&pad);
                    }
                    Align::Right => {
                        line.push_str(&pad);
                        line.push_str(&text);
                    }
                }
            }
            output.push_str(line.trim_end_matches(' '));
            output.push('\n');
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Table {
        let mut table = Table::new([("NAME", Align::Left), ("SIZE", Align::Right)]);
        table.push_row([Cell::plain("tiny"), Cell::new("7 MB", Style::Green)]);
        table.push_row([Cell::plain("a-longer-name"), Cell::plain("1.20 GB")]);
        table
    }

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\u{1b}' {
                chars.by_ref().find(|c| *c == 'm');
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn columns_line_up_on_the_visible_text() {
        assert_eq!(
            sample().render(&Ansi::with_color(false)),
            "NAME              SIZE\n\
             tiny              7 MB\n\
             a-longer-name  1.20 GB\n"
        );
    }

    #[test]
    fn colour_does_not_change_the_alignment() {
        let table = sample().indent("  ").header_style(Style::Dim);
        let coloured = table.render(&Ansi::with_color(true));
        assert!(coloured.starts_with("  \x1b[2mNAME\x1b[0m"));
        assert!(coloured.contains("\x1b[32m7 MB\x1b[0m"));
        assert_eq!(
            strip_ansi(&coloured),
            table.render(&Ansi::with_color(false))
        );
    }

    #[test]
    fn no_line_ends_in_spaces() {
        let mut table = Table::new([("ID", Align::Left), ("STATUS", Align::Left)]);
        table.push_row([Cell::plain("1"), Cell::plain("ok")]);
        table.push_row([Cell::plain("2")]);
        assert_eq!(
            table.render(&Ansi::with_color(false)),
            "ID  STATUS\n1   ok\n2\n"
        );
    }
}
