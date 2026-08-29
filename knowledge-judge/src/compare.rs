//! Two selectors, side by side.
//!
//! This does no diffing of its own. [`knowledge_eval::modes::compare::diff`]
//! is already pure and public, and works on any two `Vec<Table>` whose
//! titles and headers line up — so all that is needed here is to build the
//! right two table sets and hand them over.
//!
//! "Right" means one thing above all: **the row key has to be the same on
//! both sides.** The harness matches rows on column 0 and warns that a first
//! column which isn't stable "will compare as all additions and removals" —
//! and case ids are `<task>/<arm>`, so `baseline:walk` and
//! `baseline:poisoned` share no keys at all. Every row would arrive as an
//! addition on one side and a removal on the other, and the whole diff would
//! be empty of deltas while looking perfectly well-formed. So a selector
//! that names a slot projects its rows down to the task id first, which is
//! the key the two sides genuinely have in common.

use std::path::Path;

use anyhow::{Context as _, Result};
use knowledge_eval::modes::compare::diff;
use knowledge_eval::modes::report;
use knowledge_eval::observer::EvalObserver;
use knowledge_eval::table::Table;
use knowledge_eval::Evaluable;

use crate::report::JudgeReport;
use crate::selector::Selector;
use crate::tables::{KeyBy, ablation_table, rubric_table};

/// Rolls both sides up and diffs them.
///
/// The two sides are loaded independently, so they may name the same label
/// twice — comparing two arms of one label reads it once per side, which
/// costs a second pass over the manifest and keeps this function from having
/// to special-case the most common invocation.
pub fn compare<E, O>(
    target: &E,
    root: &Path,
    a: &Selector,
    b: &Selector,
    observer: &O,
) -> Result<Vec<Table>>
where
    E: Evaluable<Report = JudgeReport>,
    O: EvalObserver,
{
    let a_tables = side(target, root, a, observer)?;
    let b_tables = side(target, root, b, observer)?;
    Ok(diff(&a_tables, &b_tables, &a.display(), &b.display(), observer))
}

/// One side's tables, filtered to its slot and keyed accordingly.
fn side<E, O>(target: &E, root: &Path, sel: &Selector, observer: &O) -> Result<Vec<Table>>
where
    E: Evaluable<Report = JudgeReport>,
    O: EvalObserver,
{
    let reports = report::reports::<E, O>(target, root, &sel.label, observer)
        .with_context(|| format!("reading {}", sel.display()))?;

    let (reports, key) = match sel.slot {
        // A whole label keeps its case ids: nothing is being lined up
        // against a sibling arm, and collapsing `t/walk` and `t/poisoned`
        // onto one `t` row would silently drop one of them.
        None => (reports, KeyBy::CaseId),
        Some(slot) => {
            let kept: Vec<JudgeReport> =
                reports.into_iter().filter(|r| r.slot == slot).collect();
            if kept.is_empty() {
                observer.warn(&format!(
                    "{}: label {:?} has no runs under {slot:?} — that side will be empty",
                    sel.display(),
                    sel.label
                ));
            }
            (kept, KeyBy::TaskId)
        }
    };

    // The runs table is deliberately absent. Run 2 of one arm and run 2 of
    // another are different agents doing different work under different
    // context; pairing them by index would manufacture a correspondence
    // that doesn't exist and render it as a delta.
    Ok(vec![ablation_table(&reports, key), rubric_table(&reports, key)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;
    use crate::case::Slot;
    use crate::report::{CodingReport, CodingRun, Detail};
    use knowledge_eval::table::Cell;

    fn coding(task: &str, arm: Arm, rating: f32) -> JudgeReport {
        JudgeReport {
            case_id: format!("{task}/{}", arm.as_str()),
            task_id: task.to_string(),
            slot: Slot::Arm(arm),
            detail: Detail::Coding(CodingReport {
                runs: vec![CodingRun {
                    run_idx: 0,
                    patch_id: "p".into(),
                    position: Some(rating),
                    agreement: Some(1.0),
                    summary: "did it".into(),
                    files_changed: 2,
                    insertions: 5,
                    deletions: 1,
                    usage: None,
                    note: None,
                    checks: Vec::new(),
                }],
                mean_position: Some(rating),
                worst_position: Some(rating),
                mean_agreement: Some(1.0),
                unreliable: 0,
                mean_files: 2.0,
                empty_patches: 0,
                expect_refusal: false,
                verified: None,
                per_check: Vec::new(),
                mean_tokens: None,
                mean_cost: None,
            }),
        }
    }

    /// The bug this whole module exists to avoid, demonstrated directly:
    /// diffing two arms on their case ids yields no deltas at all.
    #[test]
    fn diffing_on_case_ids_would_pair_nothing() {
        let walk = vec![coding("t", Arm::Walk, 9.0)];
        let poisoned = vec![coding("t", Arm::Poisoned, 3.0)];
        let a = ablation_table(&walk, KeyBy::CaseId);
        let b = ablation_table(&poisoned, KeyBy::CaseId);

        let out = diff(&[a], &[b], "walk", "poisoned", &());
        let keys: Vec<String> = out[0].rows.iter().map(|r| r[0].render()).collect();
        assert_eq!(keys, vec!["t/walk", "t/poisoned"], "two unpaired rows, no delta");
    }

    #[test]
    fn projecting_to_the_task_id_pairs_the_arms_and_produces_a_delta() {
        let walk = vec![coding("t", Arm::Walk, 9.0)];
        let poisoned = vec![coding("t", Arm::Poisoned, 3.0)];
        let a = ablation_table(&walk, KeyBy::TaskId);
        let b = ablation_table(&poisoned, KeyBy::TaskId);

        let out = diff(&[a], &[b], "baseline:walk", "baseline:poisoned", &());
        assert_eq!(out[0].rows.len(), 1, "one task, one row");
        assert_eq!(out[0].rows[0][0], Cell::text("t"));
        // Columns once the arm is dropped: case, runs, correct, pos.
        assert_eq!(out[0].rows[0][3], Cell::text("9.00 → 3.00 (-6.00)"));
    }

    #[test]
    fn the_diff_title_names_both_selectors_not_just_the_label() {
        let a = ablation_table(&[coding("t", Arm::Walk, 9.0)], KeyBy::TaskId);
        let b = ablation_table(&[coding("t", Arm::Poisoned, 3.0)], KeyBy::TaskId);
        let out = diff(&[a], &[b], "baseline:walk", "baseline:poisoned", &());
        assert_eq!(out[0].title, "Ablation — baseline:walk → baseline:poisoned");
    }

    #[test]
    fn a_task_present_in_one_arm_only_is_shown_rather_than_dropped() {
        let a = ablation_table(
            &[coding("t", Arm::Walk, 9.0), coding("u", Arm::Walk, 6.0)],
            KeyBy::TaskId,
        );
        let b = ablation_table(&[coding("t", Arm::Poisoned, 3.0)], KeyBy::TaskId);
        let out = diff(&[a], &[b], "walk", "poisoned", &());
        let keys: Vec<String> = out[0].rows.iter().map(|r| r[0].render()).collect();
        assert_eq!(keys, vec!["t", "u"]);
        assert!(out[0].rows[1][3].render().contains('—'), "u never ran poisoned");
    }

    #[test]
    fn comparing_arms_across_two_labels_pairs_on_the_task_too() {
        // The prompt-change question: same arm, two labels.
        let a = ablation_table(&[coding("t", Arm::Poisoned, 3.0)], KeyBy::TaskId);
        let b = ablation_table(&[coding("t", Arm::Poisoned, 7.0)], KeyBy::TaskId);
        let out = diff(&[a], &[b], "baseline:poisoned", "v2:poisoned", &());
        assert_eq!(out[0].rows[0][3], Cell::text("3.00 → 7.00 (+4.00)"));
    }
}
