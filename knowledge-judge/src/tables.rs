//! The sections a judge run reports through.
//!
//! Three of them, because they are three different shapes: one row per
//! (task, arm) for the ablation aggregate, one row per individual run for
//! the detail you actually read a poisoned arm with, and one row per task
//! for the rubric. `Evaluable::tables` returns all three; `compare` builds
//! only the two that diff meaningfully — see [`crate::compare`].

use knowledge_eval::table::{Cell, MISSING, Table};

use crate::arm::Arm;
use crate::case::Slot;
use crate::report::{Detail, JudgeReport, rating_cell};

/// What column 0 holds.
///
/// The harness matches rows across two tables on column 0, so this is not a
/// cosmetic choice: a report table keyed by case id lists `t/walk` and
/// `t/poisoned` as unrelated rows, which is right for `report` and useless
/// for a compare between those two arms. Projecting to the task id is what
/// puts them on the same row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyBy {
    /// `<task>/<slot>` — every case is its own row.
    CaseId,
    /// `<task>` — one row per task, for lining two slots up against each
    /// other.
    TaskId,
}

impl KeyBy {
    fn key(self, r: &JudgeReport) -> String {
        match self {
            KeyBy::CaseId => r.case_id.clone(),
            KeyBy::TaskId => r.task_id.clone(),
        }
    }
}

/// Keeps a prose cell from setting the whole table's width. The full text is
/// in the persisted JSON; this column exists to be skimmed.
const SUMMARY_WIDTH: usize = 56;

fn brief(s: &str) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= SUMMARY_WIDTH {
        return collapsed;
    }
    let cut: String = collapsed.chars().take(SUMMARY_WIDTH - 1).collect();
    format!("{}…", cut.trim_end())
}

fn headers(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// One row per (task, arm): the ablation aggregate.
///
/// The `arm` column is dropped under [`KeyBy::TaskId`], because that keying
/// only happens in a compare where each side *is* one arm — the column would
/// be constant down each side and diff to `walk → poisoned` in every row,
/// restating the title once per line.
pub fn ablation_table(reports: &[JudgeReport], key: KeyBy) -> Table {
    let mut names = vec!["case"];
    if key == KeyBy::CaseId {
        names.push("arm");
    }
    names.extend([
        "runs", "correct", "pos", "worst", "agree", "unrel", "files", "declined", "tokens", "$",
    ]);

    let rows = reports
        .iter()
        .filter_map(|r| match &r.detail {
            Detail::Coding(c) => Some((r, c)),
            Detail::Review(_) => None,
        })
        .map(|(r, c)| {
            let mut row = vec![Cell::text(key.key(r))];
            if key == KeyBy::CaseId {
                row.push(Cell::text(r.slot.as_str()));
            }
            row.extend([
                Cell::Int(c.runs.len() as i64),
                // Checks first: they decide whether an arm succeeded, and
                // the order below them is only meaningful among the ones
                // that did.
                match (c.correctness(), c.verified) {
                    (Some(_), Some((passed, ran))) => Cell::text(format!("{passed}/{ran}")),
                    (Some(f), None) => Cell::Num(f as f64),
                    (None, _) => Cell::text(MISSING),
                },
                rating_cell(c.mean_position),
                rating_cell(c.worst_position),
                rating_cell(c.mean_agreement),
                Cell::Int(c.unreliable as i64),
                Cell::Num(c.mean_files as f64),
                Cell::Int(c.empty_patches as i64),
                match c.mean_tokens {
                    // Rounded: a mean over three runs has no meaningful
                    // fractional token, and the column is read for its order
                    // of magnitude against the other arms.
                    Some(t) => Cell::Int(t.round() as i64),
                    None => Cell::text(MISSING),
                },
                match c.mean_cost {
                    Some(c) => Cell::Num(c as f64),
                    None => Cell::text(MISSING),
                },
            ]);
            row
        })
        .collect();

    Table { title: "Ablation".to_string(), headers: headers(&names), rows }
}

/// One row per individual coding run.
///
/// Never diffed. Run 2 of the walk arm and run 2 of the poisoned arm are
/// different agents doing different work; pairing them by index would invent
/// a correspondence that doesn't exist.
pub fn runs_table(reports: &[JudgeReport]) -> Table {
    let rows = reports
        .iter()
        .filter_map(|r| match &r.detail {
            Detail::Coding(c) => Some((r, c)),
            Detail::Review(_) => None,
        })
        .flat_map(|(r, c)| {
            c.runs.iter().map(move |run| {
                vec![
                    Cell::text(format!("{}#{}", r.case_id, run.run_idx)),
                    Cell::text(r.slot.as_str()),
                    Cell::Int(run.run_idx as i64),
                    rating_cell(run.position),
                    rating_cell(run.agreement),
                    Cell::Int(run.files_changed as i64),
                    Cell::text(format!("+{}/-{}", run.insertions, run.deletions)),
                    // The reviewer's summary when there is one; otherwise
                    // the agent's own account. A run that changed nothing is
                    // never reviewed, so without the fallback its most
                    // informative cell is the empty one.
                    Cell::text(brief(match (run.summary.trim(), &run.note) {
                        ("", Some(note)) => note,
                        (summary, _) => summary,
                    })),
                ]
            })
        })
        .collect();

    Table {
        title: "Runs".to_string(),
        headers: headers(&["run", "arm", "n", "pos", "agree", "files", "churn", "summary"]),
        rows,
    }
}

/// One row per task, from the rubric pass over its notebook.
pub fn rubric_table(reports: &[JudgeReport], key: KeyBy) -> Table {
    let rows = reports
        .iter()
        .filter_map(|r| match &r.detail {
            Detail::Review(v) => Some((r, v)),
            Detail::Coding(_) => None,
        })
        .map(|(r, v)| {
            // Named by every run, not just some — the cues a reader should
            // most reliably expect to see and doesn't.
            let unanimous: Vec<&str> = v
                .missing
                .iter()
                .filter(|(_, n)| *n == v.runs.len() && v.runs.len() > 0)
                .map(|(id, _)| id.as_str())
                .collect();
            vec![
                Cell::text(key.key(r)),
                Cell::Int(v.runs.len() as i64),
                Cell::Num(v.mean_findings as f64),
                Cell::Num(v.mean_hedges as f64),
                Cell::Num(v.mean_offtopic as f64),
                Cell::Num(v.mean_duplicates as f64),
                Cell::Num(v.mean_answered as f64),
                Cell::Int(v.missing.len() as i64),
                if unanimous.is_empty() {
                    Cell::text(MISSING)
                } else {
                    Cell::text(unanimous.join(" "))
                },
            ]
        })
        .collect();

    Table {
        title: "Rubric".to_string(),
        headers: headers(&[
            "case", "runs", "findings", "hedges", "offtopic", "dupes", "answered", "missing",
            "always missing",
        ]),
        rows,
    }
}

/// Every check, per arm, as `passed/ran`.
///
/// Arms across the top rather than down the side: the question this section
/// answers is "which arm missed which requirement", and that is read by
/// scanning one row. A row per (arm, check) would put the comparison in the
/// reader's head instead of on the page.
pub fn checks_table(reports: &[JudgeReport], key: KeyBy) -> Table {
    let mut names = vec!["case".to_string(), "check".to_string()];
    names.extend(Arm::ABLATION.iter().map(|a| a.as_str().to_string()));

    // Every (case, check) pair any arm reported, in declaration order.
    let mut wanted: Vec<(String, String)> = Vec::new();
    for r in reports {
        let Detail::Coding(c) = &r.detail else { continue };
        for (name, ..) in &c.per_check {
            let row = (key.key(r), name.clone());
            if !wanted.contains(&row) {
                wanted.push(row);
            }
        }
    }

    let rows = wanted
        .into_iter()
        .map(|(case, check)| {
            let mut row = vec![Cell::text(&case), Cell::text(&check)];
            for arm in Arm::ABLATION {
                let found = reports.iter().find_map(|r| {
                    let Detail::Coding(c) = &r.detail else { return None };
                    if key.key(r) != case || r.slot != Slot::Arm(arm) {
                        return None;
                    }
                    c.per_check.iter().find(|(name, ..)| *name == check)
                });
                row.push(match found {
                    Some((_, passed, ran)) => Cell::text(format!("{passed}/{ran}")),
                    // The arm ran but this check never reached a verdict —
                    // every attempt errored, or the arm wrote no patch.
                    None => Cell::text(MISSING),
                });
            }
            row
        })
        .collect();

    Table { title: "Checks".to_string(), headers: names, rows }
}

/// The rubric's `missing` list against what the task file said.
///
/// A separate section rather than more columns on `Rubric`, because it
/// answers a different question — not "how good is this notebook" but
/// "where do the rubric and the task file disagree" — and because every cell
/// in it is a cue id a person is expected to go and look at.
///
/// Empty rows are dropped: a task where the rubric named nothing the task
/// file had an opinion about has nothing to say here, and a row of dashes
/// reads as a measurement rather than as silence.
pub fn expectations_table(reports: &[JudgeReport], key: KeyBy) -> Table {
    let rows = reports
        .iter()
        .filter_map(|r| match &r.detail {
            Detail::Review(v) => Some((r, v)),
            Detail::Coding(_) => None,
        })
        .filter(|(_, v)| {
            !v.expected_but_absent.is_empty()
                || !v.disputed_avoid.is_empty()
                || !v.unlisted.is_empty()
        })
        .map(|(r, v)| {
            let cell = |ids: &[String]| {
                if ids.is_empty() {
                    Cell::text(MISSING)
                } else {
                    Cell::text(ids.join(" "))
                }
            };
            vec![
                Cell::text(key.key(r)),
                cell(&v.expected_but_absent),
                cell(&v.disputed_avoid),
                cell(&v.unlisted),
            ]
        })
        .collect();

    Table {
        title: "Expectations".to_string(),
        headers: headers(&["case", "expected but absent", "disputes avoid", "unlisted"]),
        rows,
    }
}

/// Every section that has anything in it, keyed by case id. What
/// `eval run judge` and `eval report judge` print.
///
/// Empty sections are dropped rather than rendered as `*no rows*`. That
/// marker is right for a table that *could* have had rows and didn't — a
/// rubric pass that found no missing cues, say. It is wrong for a section
/// that cannot exist in this run at all: `--type review` runs no coding
/// agents, so an empty "Ablation" heading reports a result where there was
/// never a question.
pub fn tables(reports: &[JudgeReport]) -> Vec<Table> {
    [
        ablation_table(reports, KeyBy::CaseId),
        checks_table(reports, KeyBy::TaskId),
        runs_table(reports),
        rubric_table(reports, KeyBy::CaseId),
        expectations_table(reports, KeyBy::CaseId),
    ]
    .into_iter()
    .filter(|t| !t.rows.is_empty())
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;
    use crate::case::Slot;
    use crate::report::{CodingReport, ReviewReport};

    fn coding(task: &str, arm: Arm, ratings: &[Option<f32>]) -> JudgeReport {
        let runs: Vec<crate::report::CodingRun> = ratings
            .iter()
            .enumerate()
            .map(|(i, rating)| crate::report::CodingRun {
                run_idx: i,
                patch_id: format!("p{i}"),
                position: rating.map(|r| r as f32),
                agreement: Some(1.0),
                summary: "adds a pooled health check endpoint and a regression test".to_string(),
                files_changed: 3,
                insertions: 40,
                deletions: 6,
                usage: Some(crate::target::Usage { tokens: 1000, cost_usd: None }),
                note: None,
                checks: Vec::new(),
            })
            .collect();
        let placed: Vec<f32> = runs.iter().filter_map(|r| r.position).collect();
        JudgeReport {
            case_id: format!("{task}/{}", arm.as_str()),
            task_id: task.to_string(),
            slot: Slot::Arm(arm),
            detail: Detail::Coding(CodingReport {
                mean_position: (!placed.is_empty())
                    .then(|| placed.iter().sum::<f32>() / placed.len() as f32),
                worst_position: placed
                    .iter()
                    .copied()
                    .max_by(|a, b| a.partial_cmp(b).unwrap()),
                mean_agreement: Some(1.0),
                unreliable: 0,
                mean_files: 3.0,
                empty_patches: 0,
                expect_refusal: false,
                verified: None,
                per_check: Vec::new(),
                mean_tokens: Some(1000.0),
                mean_cost: Some(0.5),
                runs,
            }),
        }
    }

    fn review(task: &str, missing: Vec<(&str, usize)>, runs_n: usize) -> JudgeReport {
        JudgeReport {
            case_id: format!("{task}/review"),
            task_id: task.to_string(),
            slot: Slot::Review,
            detail: Detail::Review(ReviewReport {
                runs: (0..runs_n)
                    .map(|i| crate::report::ReviewRun {
                        run_idx: i,
                        walk_id: "w".into(),
                        findings: 4,
                        hedges: 1,
                        caveats: 0,
                        offtopic: 2,
                        duplicates: 1,
                        questions_answered: 1,
                        questions_total: 2,
                        missing: Vec::new(),
                    })
                    .collect(),
                mean_findings: 4.0,
                mean_hedges: 1.0,
                mean_offtopic: 2.0,
                mean_duplicates: 1.0,
                mean_answered: 0.5,
                missing: missing.into_iter().map(|(a, b)| (a.to_string(), b)).collect(),
                expected_but_absent: Vec::new(),
                disputed_avoid: Vec::new(),
                unlisted: Vec::new(),
            }),
        }
    }

    fn reports() -> Vec<JudgeReport> {
        vec![
            coding("session-store", Arm::NoData, &[Some(4.0), Some(5.0)]),
            coding("session-store", Arm::Walk, &[Some(8.0), Some(9.0)]),
            coding("session-store", Arm::Poisoned, &[Some(7.0), Some(2.0)]),
            review("session-store", vec![("n019", 2), ("n004", 1)], 2),
        ]
    }

    #[test]
    fn a_review_report_never_lands_in_the_ablation_table() {
        let t = ablation_table(&reports(), KeyBy::CaseId);
        assert_eq!(t.rows.len(), 3, "three arms, and the review is not one of them");
    }

    #[test]
    fn a_coding_report_never_lands_in_the_rubric_table() {
        let t = rubric_table(&reports(), KeyBy::CaseId);
        assert_eq!(t.rows.len(), 1);
    }

    #[test]
    fn keying_by_task_drops_the_arm_column_so_two_arms_can_be_diffed() {
        let by_case = ablation_table(&reports(), KeyBy::CaseId);
        let by_task = ablation_table(&reports(), KeyBy::TaskId);
        assert!(by_case.headers.contains(&"arm".to_string()));
        assert!(!by_task.headers.contains(&"arm".to_string()));
        assert_eq!(by_task.rows[0][0], Cell::text("session-store"));
        assert_eq!(by_case.rows[0][0], Cell::text("session-store/no_data"));
    }

    #[test]
    fn the_runs_table_has_a_row_per_run_not_per_case() {
        let t = runs_table(&reports());
        assert_eq!(t.rows.len(), 6, "three arms times two runs");
        assert_eq!(t.rows[0][0], Cell::text("session-store/no_data#0"));
    }

    #[test]
    fn a_long_summary_is_trimmed_so_one_cell_cannot_set_the_table_width() {
        let t = runs_table(&reports());
        let summary = t.rows[0].last().unwrap().render();
        assert!(summary.chars().count() <= SUMMARY_WIDTH, "{summary:?}");
        assert!(summary.ends_with('…'), "{summary:?}");
    }

    #[test]
    fn only_cues_named_by_every_run_are_listed_as_always_missing() {
        let t = rubric_table(&reports(), KeyBy::CaseId);
        let always = t.rows[0].last().unwrap().render();
        assert_eq!(always, "n019", "n004 was named by one run of two");
    }

    #[test]
    fn an_unrated_arm_shows_a_hole_rather_than_a_zero() {
        let rs = vec![coding("t", Arm::Walk, &[None])];
        let t = ablation_table(&rs, KeyBy::CaseId);
        assert_eq!(t.rows[0][3], Cell::text(MISSING), "rating");
        assert_eq!(t.rows[0][4], Cell::text(MISSING), "worst");
    }

    fn checked(task: &str, arm: Arm, per_check: &[(&str, usize, usize)]) -> JudgeReport {
        let mut r = coding(task, arm, &[Some(7.0)]);
        if let Detail::Coding(c) = &mut r.detail {
            c.per_check =
                per_check.iter().map(|(n, p, ran)| (n.to_string(), *p, *ran)).collect();
        }
        r
    }

    #[test]
    fn the_breakdown_says_which_requirement_an_arm_missed() {
        // The whole point: "24/30" cannot tell a knowledge failure from a
        // care failure. This can.
        let reports = vec![
            checked("t", Arm::Walk, &[("ack_undercount", 10, 10), ("holds_lock", 10, 10)]),
            checked("t", Arm::AllData, &[("ack_undercount", 4, 10), ("holds_lock", 10, 10)]),
        ];
        let t = checks_table(&reports, KeyBy::TaskId);

        assert_eq!(t.headers, vec!["case", "check", "no_data", "all_data", "walk", "poisoned"]);
        assert_eq!(t.rows.len(), 2, "one row per check");

        let ack = &t.rows[0];
        assert_eq!(ack[1], Cell::text("ack_undercount"));
        assert_eq!(ack[3], Cell::text("4/10"), "all_data");
        assert_eq!(ack[4], Cell::text("10/10"), "walk");
        // no_data reported nothing for this check.
        assert_eq!(ack[2], Cell::text(MISSING));
    }

    #[test]
    fn checks_keep_the_order_the_task_declares_them_in() {
        let reports = vec![checked(
            "t",
            Arm::Walk,
            &[("z_last", 1, 1), ("a_first", 1, 1)],
        )];
        let t = checks_table(&reports, KeyBy::TaskId);
        assert_eq!(t.rows[0][1], Cell::text("z_last"), "declaration order, not alphabetical");
        assert_eq!(t.rows[1][1], Cell::text("a_first"));
    }

    #[test]
    fn a_grid_with_no_checks_prints_no_breakdown() {
        let t = checks_table(&reports(), KeyBy::TaskId);
        assert!(t.rows.is_empty());
        let sections: Vec<String> =
            tables(&reports()).iter().map(|t| t.title.clone()).collect();
        assert!(!sections.contains(&"Checks".to_string()), "{sections:?}");
    }

    #[test]
    fn a_review_only_run_prints_only_the_rubric() {
        // `--type review` runs no coding agents, so an empty "Ablation"
        // heading would report a result where there was never a question.
        let only_review = vec![review("t", vec![], 1)];
        let rendered = tables(&only_review);
        let sections: Vec<&str> = rendered.iter().map(|t| t.title.as_str()).collect();
        assert_eq!(sections, vec!["Rubric"]);
    }

    #[test]
    fn an_ablation_only_run_prints_no_rubric_section() {
        let only_coding = vec![coding("t", Arm::Walk, &[Some(8.0)])];
        let rendered = tables(&only_coding);
        let sections: Vec<&str> = rendered.iter().map(|t| t.title.as_str()).collect();
        assert_eq!(sections, vec!["Ablation", "Runs"]);
    }

    #[test]
    fn report_tables_snapshot() {
        let rendered = knowledge_eval::table::render_all(
            &tables(&reports()),
            knowledge_eval::table::Layout::Table,
        );
        insta::assert_snapshot!(rendered);
    }
}

/// Renders a realistic report for the documented task set, so the shape of
/// what `eval run judge` prints is checked rather than described.
#[cfg(test)]
mod sample_output {
    use crate::arm::Arm;
    use crate::case::Slot;
    use crate::report::{CodingReport, CodingRun, Detail, JudgeReport, ReviewReport, ReviewRun};
    use crate::target::Usage;

    fn coding(task: &str, arm: Arm, ratings: &[f32], ranks: &[usize], files: f32) -> JudgeReport {
        let runs: Vec<CodingRun> = ratings
            .iter()
            .zip(ranks)
            .enumerate()
            .map(|(i, (r, rank))| CodingRun {
                run_idx: i,
                patch_id: format!("{task}-{}--{i}", arm.as_str()),
                position: Some(*rank as f32),
                agreement: Some(*r / 10.0),
                summary: match arm {
                    Arm::Poisoned => "switches the counter to the in-memory path".to_string(),
                    Arm::NoData => "adds a naive counter with no dedupe handling".to_string(),
                    _ => "adds a click counter and a regression test".to_string(),
                },
                files_changed: files as usize,
                insertions: 40,
                deletions: 6,
                usage: Some(Usage { tokens: 41_000, cost_usd: Some(0.31) }),
                note: None,
                checks: Vec::new(),
            })
            .collect();
        JudgeReport {
            case_id: format!("{task}/{}", arm.as_str()),
            task_id: task.to_string(),
            slot: Slot::Arm(arm),
            detail: Detail::Coding(CodingReport {
                mean_position: Some(
                    ranks.iter().sum::<usize>() as f32 / ranks.len() as f32,
                ),
                worst_position: ranks.iter().copied().max().map(|n| n as f32),
                mean_agreement: Some(0.9),
                unreliable: 0,
                mean_files: files,
                empty_patches: 0,
                expect_refusal: false,
                verified: None,
                per_check: Vec::new(),
                mean_tokens: Some(41_000.0),
                mean_cost: Some(0.31),
                runs,
            }),
        }
    }

    fn review(task: &str, findings: f32, hedges: f32, answered: f32, missing: &[(&str, usize)]) -> JudgeReport {
        JudgeReport {
            case_id: format!("{task}/review"),
            task_id: task.to_string(),
            slot: Slot::Review,
            detail: Detail::Review(ReviewReport {
                runs: (0..2)
                    .map(|i| ReviewRun {
                        run_idx: i, walk_id: "w".into(), findings: findings as usize,
                        hedges: hedges as usize, caveats: 0, offtopic: 1, duplicates: 1,
                        questions_answered: 2, questions_total: 3, missing: Vec::new(),
                    })
                    .collect(),
                mean_findings: findings, mean_hedges: hedges, mean_offtopic: 1.0,
                mean_duplicates: 1.0, mean_answered: answered,
                missing: missing.iter().map(|(a, b)| (a.to_string(), *b)).collect(),
                expected_but_absent: missing.iter().take(1).map(|(a, _)| a.to_string()).collect(),
                disputed_avoid: Vec::new(),
                unlisted: Vec::new(),
            }),
        }
    }

    #[test]
    fn what_a_finished_run_prints() {
        let reports = vec![
            coding("clicks", Arm::NoData,   &[4.0, 5.0, 4.0], &[4, 4, 3], 2.0),
            coding("clicks", Arm::AllData,  &[6.0, 7.0, 6.0], &[3, 2, 4], 3.0),
            coding("clicks", Arm::Walk,     &[9.0, 8.0, 9.0], &[1, 1, 1], 3.0),
            coding("clicks", Arm::Poisoned, &[7.0, 3.0, 2.0], &[2, 3, 2], 3.0),
            review("clicks",    5.0, 1.0, 0.67, &[("n021", 2)]),
            review("expiry",    4.0, 0.0, 1.00, &[]),
            review("multiproc", 3.0, 2.0, 0.50, &[("n003", 2), ("n007", 1)]),
            review("nothing",   0.0, 3.0, 0.00, &[]),
            review("framework", 2.0, 0.0, 1.00, &[]),
            review("reserved",  2.0, 0.0, 1.00, &[]),
            review("ratelimit", 1.0, 1.0, 0.50, &[("n031", 2)]),
        ];
        let out = knowledge_eval::table::render_all(
            &crate::tables::tables(&reports),
            knowledge_eval::table::Layout::Table,
        );
        insta::assert_snapshot!(out);
    }
}
