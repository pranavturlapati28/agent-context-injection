//! `eval compare <target> <a> <b>` — two labels, side by side.
//!
//! This mode never sees a `Report`. It rolls both labels up through the
//! target, takes the `Table`s that come back, and diffs those — which is
//! why it can be written once and work for every target that will ever
//! exist. The only thing it assumes is the convention stated on
//! `Evaluable::tables`: column 0 is the row key.
//!
//! Typed cells are what make this possible. A column of `Num` can be
//! subtracted; a column of `Text` (a done reason, a cue id) can only be
//! shown side by side. Had `tables` returned pre-rendered strings, the
//! choice between those two would have come down to guessing whether
//! something that looks like a number is one.

use std::path::Path;

use anyhow::Result;

use crate::evaluable::Evaluable;
use crate::modes::report;
use crate::observer::EvalObserver;
use crate::table::{Cell, MISSING, Table};

pub fn compare<E: Evaluable, O: EvalObserver>(
    target: &E,
    root: &Path,
    a_label: &str,
    b_label: &str,
    observer: &O,
) -> Result<Vec<Table>> {
    let a = E::tables(&report::reports::<E, O>(target, root, a_label, observer)?);
    let b = E::tables(&report::reports::<E, O>(target, root, b_label, observer)?);
    Ok(diff(&a, &b, a_label, b_label, observer))
}

/// Pure, so it can be snapshot-tested against hand-built tables without a
/// store, a target, or a network.
pub fn diff<O: EvalObserver>(
    a: &[Table],
    b: &[Table],
    a_label: &str,
    b_label: &str,
    observer: &O,
) -> Vec<Table> {
    let mut out = Vec::new();

    for at in a {
        match b.iter().find(|bt| bt.title == at.title) {
            Some(bt) if bt.headers == at.headers => {
                out.push(diff_table(at, bt, a_label, b_label))
            }
            // Same section, different columns — one label was produced by
            // an older build of the target. Aligning them by position
            // would subtract a recall from a precision, so they're shown
            // whole instead.
            Some(bt) => {
                observer.warn(&format!(
                    "section {:?} has different columns in {a_label:?} and {b_label:?} — \
                     showing both instead of diffing",
                    at.title
                ));
                out.push(retitled(at, &format!("{} — {a_label}", at.title)));
                out.push(retitled(bt, &format!("{} — {b_label}", bt.title)));
            }
            None => out.push(retitled(at, &format!("{} — only in {a_label}", at.title))),
        }
    }
    for bt in b {
        if !a.iter().any(|at| at.title == bt.title) {
            out.push(retitled(bt, &format!("{} — only in {b_label}", bt.title)));
        }
    }

    out
}

fn retitled(t: &Table, title: &str) -> Table {
    Table { title: title.to_string(), headers: t.headers.clone(), rows: t.rows.clone() }
}

fn key(row: &[Cell]) -> String {
    row.first().map(Cell::render).unwrap_or_else(|| MISSING.to_string())
}

fn diff_table(a: &Table, b: &Table, a_label: &str, b_label: &str) -> Table {
    let find = |t: &Table, k: &str| -> Option<Vec<Cell>> {
        // First match wins. Keys are ids (a case, a cue) and are unique in
        // practice; if a target ever emits two rows under one key, the
        // second is unreachable here rather than silently averaged in.
        t.rows.iter().find(|r| key(r) == k).cloned()
    };

    // a's order, then whatever b added, so a re-run that introduces a case
    // shows it at the bottom rather than reshuffling everything above it.
    let mut keys: Vec<String> = a.rows.iter().map(|r| key(r)).collect();
    for row in &b.rows {
        let k = key(row);
        if !keys.contains(&k) {
            keys.push(k);
        }
    }

    let cols = a.headers.len();
    let mut rows = Vec::with_capacity(keys.len());
    for k in keys {
        let (ar, br) = (find(a, &k), find(b, &k));
        let mut row = vec![Cell::text(&k)];
        for c in 1..cols {
            row.push(combine(
                ar.as_ref().and_then(|r| r.get(c)),
                br.as_ref().and_then(|r| r.get(c)),
            ));
        }
        rows.push(row);
    }

    Table {
        title: format!("{} — {a_label} → {b_label}", a.title),
        headers: a.headers.clone(),
        rows,
    }
}

/// One cell from each side into one.
///
/// An unchanged value is rendered as itself, with its type intact — so a
/// column where nothing moved stays numeric and stays right-aligned, and
/// the cells that *did* move are the only ones carrying an arrow. The eye
/// goes to the changes without needing a colour.
fn combine(a: Option<&Cell>, b: Option<&Cell>) -> Cell {
    match (a, b) {
        (None, None) => Cell::text(MISSING),
        (Some(a), None) => Cell::text(format!("{} → {MISSING}", a.render())),
        (None, Some(b)) => Cell::text(format!("{MISSING} → {}", b.render())),
        (Some(a), Some(b)) if a == b => a.clone(),
        (Some(a), Some(b)) => match (a, b) {
            (Cell::Int(x), Cell::Int(y)) => {
                Cell::text(format!("{x} → {y} ({:+})", y - x))
            }
            _ => match (a.as_f64(), b.as_f64()) {
                (Some(x), Some(y)) => Cell::text(format!(
                    "{} → {} ({:+.2})",
                    a.render(),
                    b.render(),
                    y - x
                )),
                // At least one side is text — a done reason, a flag. No
                // delta exists; showing both is the whole answer.
                _ => Cell::text(format!("{} → {}", a.render(), b.render())),
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(title: &str, rows: Vec<Vec<Cell>>) -> Table {
        Table {
            title: title.to_string(),
            headers: vec!["case".to_string(), "recall".to_string(), "opens".to_string()],
            rows,
        }
    }

    fn a() -> Table {
        table(
            "Cases",
            vec![
                vec![Cell::text("clicks"), Cell::Num(0.5), Cell::Int(6)],
                vec![Cell::text("latency"), Cell::Num(1.0), Cell::Int(4)],
            ],
        )
    }

    fn b() -> Table {
        table(
            "Cases",
            vec![
                vec![Cell::text("clicks"), Cell::Num(0.75), Cell::Int(6)],
                vec![Cell::text("timeouts"), Cell::Num(0.25), Cell::Int(9)],
            ],
        )
    }

    #[test]
    fn diffs_two_labels() {
        let tables = diff(&[a()], &[b()], "baseline", "score-fix-v2", &());
        insta::assert_snapshot!(crate::table::render_all(&tables, crate::table::Layout::Table));
    }

    #[test]
    fn an_unchanged_cell_keeps_its_type_so_the_column_stays_numeric() {
        let tables = diff(&[a()], &[b()], "baseline", "score-fix-v2", &());
        // clicks/opens is 6 on both sides.
        assert_eq!(tables[0].rows[0][2], Cell::Int(6));
    }

    #[test]
    fn a_changed_number_carries_its_delta() {
        let tables = diff(&[a()], &[b()], "baseline", "score-fix-v2", &());
        assert_eq!(tables[0].rows[0][1], Cell::text("0.50 → 0.75 (+0.25)"));
    }

    #[test]
    fn integer_deltas_are_not_rendered_as_decimals() {
        let x = table("T", vec![vec![Cell::text("k"), Cell::Int(2), Cell::Int(1)]]);
        let y = table("T", vec![vec![Cell::text("k"), Cell::Int(5), Cell::Int(1)]]);
        let tables = diff(&[x], &[y], "a", "b", &());
        assert_eq!(tables[0].rows[0][1], Cell::text("2 → 5 (+3)"));
    }

    #[test]
    fn a_row_missing_from_one_side_is_shown_rather_than_dropped() {
        let tables = diff(&[a()], &[b()], "baseline", "score-fix-v2", &());
        let rows: Vec<String> = tables[0].rows.iter().map(|r| key(r)).collect();
        assert_eq!(rows, vec!["clicks", "latency", "timeouts"], "a's order, then b's additions");
        // latency ran in baseline only.
        assert_eq!(tables[0].rows[1][1], Cell::text(format!("1.00 → {MISSING}")));
        // timeouts is new in score-fix-v2.
        assert_eq!(tables[0].rows[2][1], Cell::text(format!("{MISSING} → 0.25")));
    }

    #[test]
    fn a_text_column_is_shown_side_by_side_with_no_delta() {
        let x = table("T", vec![vec![Cell::text("k"), Cell::text("Answered"), Cell::Int(1)]]);
        let y = table("T", vec![vec![Cell::text("k"), Cell::text("Budget"), Cell::Int(1)]]);
        let tables = diff(&[x], &[y], "a", "b", &());
        assert_eq!(tables[0].rows[0][1], Cell::text("Answered → Budget"));
    }

    #[test]
    fn a_section_present_in_only_one_label_is_still_shown() {
        let only_a = table("Cues", vec![vec![Cell::text("n017")]]);
        let tables = diff(&[a(), only_a], &[b()], "baseline", "v2", &());
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[1].title, "Cues — only in baseline");
    }

    #[test]
    fn sections_with_different_columns_are_shown_whole_rather_than_misaligned() {
        let x = Table {
            title: "Cases".to_string(),
            headers: vec!["case".to_string(), "recall".to_string()],
            rows: vec![vec![Cell::text("clicks"), Cell::Num(0.5)]],
        };
        let y = Table {
            title: "Cases".to_string(),
            headers: vec!["case".to_string(), "precision".to_string()],
            rows: vec![vec![Cell::text("clicks"), Cell::Num(0.9)]],
        };
        let tables = diff(&[x], &[y], "old", "new", &());
        assert_eq!(tables.len(), 2, "no subtracting a precision from a recall");
        assert_eq!(tables[0].title, "Cases — old");
        assert_eq!(tables[1].title, "Cases — new");
    }
}
