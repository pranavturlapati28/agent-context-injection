//! The table shape every target reports through, and its renderer.
//!
//! Cells are typed rather than pre-rendered. `compare` has to subtract one
//! label's numbers from another's, and if a cell arrived as `String` that
//! subtraction would mean parsing digits back out of text that also
//! legitimately contains `3/4`, `n017`, and `—`. Typing the cell moves that
//! problem to the one place that knows the answer — the target building the
//! row — and leaves `compare` able to stay generic.
//!
//! Rendering is Markdown, because that is what the rest of this codebase
//! renders: `knowledge_core::render` emits Markdown and the CLI styles it
//! through termimad at the very edge (see `knowledge-cli/src/display.rs`).
//! An eval table therefore prints in the same skin as walk output, wraps at
//! the same width, and survives a pipe into a file as plain Markdown.
//!
//! Layout follows the same rule as every other view here: `Layout` is
//! supplied by the caller, never inferred, because this module does no I/O
//! and can't see a terminal. `Layout::List` exists for the same reason it
//! does in `knowledge_core::render` — below `NARROW_BELOW` columns termimad
//! breaks words mid-token to make columns fit, turning `consistent` into
//! `consi`/`stent`. The eval tables are wider than any other view in the
//! tool, so they meet that wall sooner, not later.

use std::fmt::Write as _;

pub use knowledge_core::render::{Layout, NARROW_BELOW};

/// One section of a report. A target returns as many as it has: the walk
/// target returns a per-case summary and a per-cue diagnostic, which are
/// different shapes and cannot be one table.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub title: String,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<Cell>>,
}

/// A single value. `Int` and `Num` are separated so a count renders as `3`
/// rather than `3.00`, and so `compare` can report a delta in the same
/// terms the value was given in.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Int(i64),
    Num(f64),
    Text(String),
}

/// Decimal places for `Num`. Two, because every rate in a report here is a
/// fraction between 0 and 1 where the second digit is the one that
/// distinguishes 0.67 from 0.75 and the third is noise from a three-run
/// sample.
const NUM_PRECISION: usize = 2;

/// What an absent value looks like — a case present in one label and not
/// the other, mostly. An em dash rather than an empty cell so the column
/// stays visible and the gap reads as deliberate.
pub const MISSING: &str = "—";

impl Table {
    /// Columns this table needs before a renderer has to start breaking
    /// words to fit it — its widest cell per column, plus the borders
    /// between them.
    ///
    /// The per-table analogue of `NARROW_BELOW`. That constant works for
    /// `knowledge_core::render` because those views have a fixed column set
    /// that can be measured once; an eval table's columns come from the
    /// target, and `compare` widens every cell again by folding two labels
    /// and a delta into it. A fixed threshold would call a ten-column
    /// `compare` narrow enough for columns at exactly the widths where it
    /// isn't.
    ///
    /// Reported rather than acted on: `Layout` stays the caller's choice,
    /// because this module can't see a terminal and mustn't start guessing
    /// at one. This is the number the caller needs to choose well.
    pub fn natural_width(&self) -> usize {
        let cols = self.headers.len();
        let content: usize = (0..cols)
            .map(|c| {
                let header = self.headers.get(c).map(|h| width_of(h)).unwrap_or(0);
                self.rows
                    .iter()
                    .map(|r| r.get(c).map(|cell| width_of(&cell.render())).unwrap_or(0))
                    .chain([header])
                    .max()
                    .unwrap_or(0)
            })
            .sum();
        // One border per column, plus the closing one.
        content + cols + 1
    }
}

/// Columns a string occupies. `chars().count()` rather than `len()` because
/// `—` and `→` are three bytes and one column each, and rather than a
/// unicode-width dependency because nothing that reaches a cell here is
/// double-width.
fn width_of(s: &str) -> usize {
    s.chars().count()
}

impl Cell {
    pub fn text(s: impl Into<String>) -> Self {
        Cell::Text(s.into())
    }

    /// The number this cell holds, if it holds one. `compare` uses this to
    /// decide whether a column can be subtracted; a `Text` column (a done
    /// reason, a cue id) simply gets shown side by side instead.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Cell::Int(n) => Some(*n as f64),
            Cell::Num(n) => Some(*n),
            Cell::Text(_) => None,
        }
    }

    fn is_numeric(&self) -> bool {
        self.as_f64().is_some()
    }

    pub fn render(&self) -> String {
        match self {
            Cell::Int(n) => n.to_string(),
            Cell::Num(n) => format!("{n:.NUM_PRECISION$}"),
            Cell::Text(s) => escape(s),
        }
    }
}

/// Collapses to one line and escapes pipes, so a value containing either
/// can't forge a row break or an extra column. The same guard
/// `knowledge_core::render::cell` applies for the same reason; it's four
/// lines rather than a dependency on that crate, which the harness
/// otherwise has no use for.
fn escape(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace('|', "\\|")
}

/// Right-align a column when every value in it is a number. Falls out of
/// the cell types with nothing to declare — a column of counts is
/// right-aligned because it is counts.
///
/// Worth knowing where this does and doesn't show up. It is correct
/// Markdown and a Markdown renderer acts on it, so a redirected
/// `eval report > report.md` right-aligns its numbers. **termimad, which is
/// what the CLI prints through, applies the spec to the header row only and
/// left-aligns every data cell** — it trims cell whitespace, so padding
/// can't force it either. Emitted anyway because it costs nothing and is
/// right for every consumer that isn't the terminal.
///
/// An empty column (no rows at all) aligns left: there's nothing to line up
/// and a header alone reads better flush.
fn alignment(rows: &[Vec<Cell>], col: usize) -> &'static str {
    let mut any = false;
    for row in rows {
        match row.get(col) {
            Some(cell) if cell.is_numeric() => any = true,
            // A `—` in an otherwise numeric column doesn't make it a text
            // column; it makes it a numeric column with a hole in it.
            Some(Cell::Text(s)) if s == MISSING => {}
            Some(_) => return ":-",
            None => {}
        }
    }
    if any { "-:" } else { ":-" }
}

/// `Table` in, Markdown out. Pure — no width probing, no terminal check, no
/// I/O — which is what makes the snapshot tests below meaningful rather
/// than a recording of whatever terminal happened to run them.
pub fn render(table: &Table, layout: Layout) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## {}", escape(&table.title));
    out.push('\n');

    if table.rows.is_empty() {
        // A label that ran zero cases, or a diagnostic with nothing to
        // diagnose. Printing the empty frame would suggest the columns had
        // been checked and found empty, which is a different claim.
        let _ = writeln!(out, "*no rows*");
        return out;
    }

    let cols = table.headers.len();

    if layout == Layout::List {
        for row in &table.rows {
            let _ = writeln!(out, "{}", list_item(&table.headers, row, cols));
        }
        return out;
    }

    let align: Vec<&str> = (0..cols).map(|c| alignment(&table.rows, c)).collect();

    let _ = writeln!(out, "|{}|", align.join("|"));
    let header: Vec<String> = table.headers.iter().map(|h| format!("**{}**", escape(h))).collect();
    let _ = writeln!(out, "|{}|", header.join("|"));
    let rule = format!("|{}|", vec!["-"; cols].join("|"));
    let _ = writeln!(out, "{rule}");

    for row in &table.rows {
        // Short rows are padded rather than rejected: a target that adds a
        // column and misses one row should produce a visibly empty cell,
        // not a panic in the middle of a twenty-minute eval run.
        let cells: Vec<String> = (0..cols)
            .map(|c| row.get(c).map(Cell::render).unwrap_or_else(|| MISSING.to_string()))
            .collect();
        let _ = writeln!(out, "|{}|", cells.join("|"));
    }
    let _ = writeln!(out, "{rule}");
    out
}

/// One row as a single logical line, so it wraps as prose under a hanging
/// indent instead of being forced into columns that can't fit it.
///
/// Column 0 leads, as the row key — the same convention `compare` matches
/// rows on (see `Evaluable::tables`). The rest follow as labelled fields,
/// joined the way `knowledge_core::render` joins its own list-form meta.
fn list_item(headers: &[String], row: &[Cell], cols: usize) -> String {
    let key = row.first().map(Cell::render).unwrap_or_else(|| MISSING.to_string());
    let fields: Vec<String> = (1..cols)
        .map(|c| {
            let value = row.get(c).map(Cell::render).unwrap_or_else(|| MISSING.to_string());
            match headers.get(c) {
                Some(h) => format!("*{}* {value}", escape(h)),
                None => value,
            }
        })
        .collect();
    if fields.is_empty() {
        return format!("* `{key}`");
    }
    format!("* `{key}` — {}", fields.join(" · "))
}

/// Every table in one string, blank-line separated. What the modes hand to
/// the CLI to print.
pub fn render_all(tables: &[Table], layout: Layout) -> String {
    tables.iter().map(|t| render(t, layout)).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Table {
        Table {
            title: "Cases".to_string(),
            headers: vec!["case".to_string(), "recall".to_string(), "runs".to_string()],
            rows: vec![
                vec![Cell::text("clicks"), Cell::Num(0.75), Cell::Int(3)],
                vec![Cell::text("latency"), Cell::Num(1.0), Cell::Int(3)],
            ],
        }
    }

    #[test]
    fn renders_a_table() {
        insta::assert_snapshot!(render(&table(), Layout::Table));
    }

    #[test]
    fn renders_a_narrow_terminal_as_a_list() {
        insta::assert_snapshot!(render(&table(), Layout::List));
    }

    #[test]
    fn the_default_layout_is_table_so_a_caller_that_says_nothing_gets_columns() {
        assert_eq!(Layout::default(), Layout::Table);
    }

    #[test]
    fn natural_width_measures_the_widest_cell_per_column() {
        // case(7 = "latency") + recall(6 = header) + runs(4 = header),
        // plus four borders.
        assert_eq!(table().natural_width(), 7 + 6 + 4 + 4);
    }

    #[test]
    fn a_wide_cell_widens_the_table_even_when_the_header_is_short() {
        let mut t = table();
        t.rows[0][1] = Cell::text("0.50 → 0.75 (+0.25)");
        assert_eq!(t.natural_width(), 7 + 19 + 4 + 4, "the arrow cell sets the column");
    }

    #[test]
    fn numeric_columns_are_right_aligned_and_text_columns_are_not() {
        let rendered = render(&table(), Layout::Table);
        // case is text, recall and runs are numbers.
        assert!(rendered.contains("|:-|-:|-:|"), "{rendered}");
    }

    #[test]
    fn a_missing_value_does_not_make_a_numeric_column_text() {
        let mut t = table();
        t.rows[1][1] = Cell::text(MISSING);
        assert_eq!(alignment(&t.rows, 1), "-:");
    }

    #[test]
    fn an_empty_table_says_so_rather_than_printing_a_frame() {
        let t = Table { title: "Cues".to_string(), headers: vec!["cue".to_string()], rows: vec![] };
        assert!(render(&t, Layout::Table).contains("*no rows*"));
    }

    #[test]
    fn a_pipe_in_a_value_cannot_forge_a_column() {
        let t = Table {
            title: "Cases".to_string(),
            headers: vec!["case".to_string()],
            rows: vec![vec![Cell::text("a|b")]],
        };
        assert!(render(&t, Layout::Table).contains(r"|a\|b|"));
    }

    #[test]
    fn a_newline_in_a_value_cannot_forge_a_row() {
        let t = Table {
            title: "Cases".to_string(),
            headers: vec!["case".to_string()],
            rows: vec![vec![Cell::text("a\nb")]],
        };
        assert!(render(&t, Layout::Table).contains("|a b|"));
    }

    #[test]
    fn a_short_row_is_padded_rather_than_panicking() {
        let t = Table {
            title: "Cases".to_string(),
            headers: vec!["a".to_string(), "b".to_string()],
            rows: vec![vec![Cell::Int(1)]],
        };
        assert!(render(&t, Layout::Table).contains(&format!("|1|{MISSING}|")));
    }
}
