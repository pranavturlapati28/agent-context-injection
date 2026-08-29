//! The modes, driven end to end against an in-memory target.
//!
//! The fake below exists to prove the harness works without any target
//! that means anything — if these pass, the harness genuinely doesn't know
//! what it's evaluating. Nothing here touches a network or a real store.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::evaluable::Evaluable;
use crate::manifest::Manifest;
use crate::modes::run::RunOptions;
use crate::modes::{compare, report, run};
use crate::observer::{EvalObserver, RunOutcome};
use crate::table::{Cell, Table};

#[derive(Debug, Clone, Deserialize)]
struct Case {
    id: String,
    /// What a successful run of this case "measures".
    value: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Config {
    knob: u32,
}

/// Records what it produced, so `stats_for` has something to read back —
/// standing in for the trace files a real target would have written.
#[derive(Default)]
struct Fake {
    artifacts: RefCell<HashMap<String, i64>>,
    /// Case ids that should fail when run.
    fail: Vec<String>,
    /// Applied by `stats_for` and *not* by `run_case`, so a test can prove
    /// a report reads through the artifact rather than reusing whatever
    /// the run happened to return.
    scale: i64,
    counter: RefCell<usize>,
    /// Runs currently inside `run_case`, and the high-water mark. The only
    /// way to tell real overlap from a loop that merely finished quickly.
    in_flight: RefCell<usize>,
    peak_in_flight: RefCell<usize>,
}

impl Fake {
    fn new() -> Self {
        Self { scale: 1, ..Default::default() }
    }
}

impl Evaluable for Fake {
    type Case = Case;
    type Config = Config;
    type RunStats = i64;
    type Report = (String, Vec<i64>);

    fn name() -> &'static str {
        "fake"
    }

    fn case_id(case: &Self::Case) -> &str {
        &case.id
    }

    async fn run_case(
        &self,
        case: &Self::Case,
        _cfg: &Self::Config,
    ) -> anyhow::Result<(Self::RunStats, String)> {
        {
            let mut n = self.in_flight.borrow_mut();
            *n += 1;
            let mut peak = self.peak_in_flight.borrow_mut();
            *peak = (*peak).max(*n);
        }
        // A suspension point, so `buffer_unordered` can actually interleave
        // — without one every future would run to completion the first time
        // it was polled and overlap would be unobservable even when the
        // scheduling is right. `yield_now` rather than a sleep keeps this
        // deterministic and instant.
        tokio::task::yield_now().await;
        *self.in_flight.borrow_mut() -= 1;

        if self.fail.contains(&case.id) {
            anyhow::bail!("{} was told to fail", case.id);
        }
        let mut n = self.counter.borrow_mut();
        let artifact_id = format!("artifact-{n}");
        *n += 1;
        self.artifacts.borrow_mut().insert(artifact_id.clone(), case.value);
        // Deliberately a lie. Nothing should read this number: `report`
        // goes through `stats_for`, and a test below depends on it.
        Ok((-999, artifact_id))
    }

    fn stats_for(&self, artifact_id: &str) -> anyhow::Result<Self::RunStats> {
        let artifacts = self.artifacts.borrow();
        let value = artifacts
            .get(artifact_id)
            .ok_or_else(|| anyhow::anyhow!("no artifact {artifact_id}"))?;
        Ok(value * self.scale)
    }

    fn rollup(case: &Self::Case, runs: &[Self::RunStats]) -> Self::Report {
        (case.id.clone(), runs.to_vec())
    }

    fn tables(reports: &[Self::Report]) -> Vec<Table> {
        vec![Table {
            title: "Fake".to_string(),
            headers: vec!["case".to_string(), "total".to_string()],
            rows: reports
                .iter()
                .map(|(id, runs)| vec![Cell::text(id), Cell::Int(runs.iter().sum())])
                .collect(),
        }]
    }
}

#[derive(Default)]
struct Recorder {
    warnings: RefCell<Vec<String>>,
    started: RefCell<Vec<String>>,
    finished: RefCell<Vec<String>>,
}

impl EvalObserver for Recorder {
    fn run_started(&self, case_id: &str, run_idx: usize, overall: usize, total: usize) {
        self.started.borrow_mut().push(format!("{case_id}/{run_idx} {}of{total}", overall + 1));
    }
    fn run_finished(&self, case_id: &str, run_idx: usize, outcome: &RunOutcome<'_>) {
        let tag = match outcome {
            RunOutcome::Ok { .. } => "ok",
            RunOutcome::Failed { .. } => "failed",
        };
        self.finished.borrow_mut().push(format!("{case_id}/{run_idx} {tag}"));
    }
    fn warn(&self, message: &str) {
        self.warnings.borrow_mut().push(message.to_string());
    }
}

impl Recorder {
    fn warnings(&self) -> Vec<String> {
        self.warnings.borrow().clone()
    }
    fn warned_about(&self, needle: &str) -> bool {
        self.warnings().iter().any(|w| w.contains(needle))
    }
}

fn write_tasks(dir: &Path, cases: &str) -> std::path::PathBuf {
    let path = dir.join("tasks.json");
    std::fs::write(&path, cases).unwrap();
    path
}

const TWO_CASES: &str = r#"[{"id":"a","value":2},{"id":"b","value":5}]"#;

fn opts<'a>(root: &'a Path, tasks: &'a Path, label: &'a str, runs: usize) -> RunOptions<'a> {
    RunOptions { root, label, tasks, runs, concurrency: 1 }
}

fn opts_at<'a>(
    root: &'a Path,
    tasks: &'a Path,
    label: &'a str,
    runs: usize,
    concurrency: usize,
) -> RunOptions<'a> {
    RunOptions { root, label, tasks, runs, concurrency }
}

#[tokio::test]
async fn run_indexes_every_run_and_stores_the_cases() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();
    let rec = Recorder::default();

    let (manifest, summary) = run::run(
        &target,
        &Config { knob: 1 },
        &opts(dir.path(), &tasks, "baseline", 2),
        &rec,
    )
    .await
    .unwrap();

    assert_eq!((summary.succeeded, summary.failed), (4, 0));
    assert_eq!(manifest.runs.len(), 4);
    assert_eq!(manifest.target, "fake");
    // The cases are stored verbatim, so a later report doesn't need the
    // task file at all.
    assert_eq!(manifest.cases.len(), 2);
    assert!(manifest.cases.contains_key("a"));

    // And it's on disk, not just in memory.
    let loaded = Manifest::load(dir.path(), "baseline", "fake").unwrap();
    assert_eq!(loaded.runs.len(), 4);

    assert_eq!(
        rec.started.borrow().clone(),
        vec!["a/0 1of4", "a/1 2of4", "b/0 3of4", "b/1 4of4"],
        "the harness counts runs across every case, which no target could"
    );
    assert_eq!(rec.finished.borrow().len(), 4);
}

#[tokio::test]
async fn re_running_a_label_appends_rather_than_replacing() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();
    let cfg = Config { knob: 1 };

    run::run(&target, &cfg, &opts(dir.path(), &tasks, "baseline", 2), &()).await.unwrap();
    let (manifest, _) =
        run::run(&target, &cfg, &opts(dir.path(), &tasks, "baseline", 1), &()).await.unwrap();

    assert_eq!(manifest.runs.len(), 6, "2 cases x 2 runs, then 2 more");
    let a: Vec<usize> = manifest.runs_for("a").iter().map(|r| r.run_idx).collect();
    assert_eq!(a, vec![0, 1, 2], "indices continue instead of colliding");
}

#[tokio::test]
async fn appending_under_a_different_config_warns_but_still_appends() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();

    run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 1), &()).await.unwrap();
    let rec = Recorder::default();
    let (manifest, _) =
        run::run(&target, &Config { knob: 2 }, &opts(dir.path(), &tasks, "l", 1), &rec)
            .await
            .unwrap();

    assert!(rec.warned_about("different configuration"), "{:?}", rec.warnings());
    assert_eq!(manifest.runs.len(), 4, "the deliberate case still works");
    assert_eq!(manifest.distinct_configs().len(), 2, "and both configs are recorded per run");
}

#[tokio::test]
async fn editing_the_task_file_does_not_rewrite_an_existing_label() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();
    let cfg = Config { knob: 1 };
    run::run(&target, &cfg, &opts(dir.path(), &tasks, "l", 1), &()).await.unwrap();

    // Case "a" is redefined between runs.
    let tasks = write_tasks(dir.path(), r#"[{"id":"a","value":99},{"id":"b","value":5}]"#);
    let rec = Recorder::default();
    let (manifest, _) =
        run::run(&target, &cfg, &opts(dir.path(), &tasks, "l", 1), &rec).await.unwrap();

    assert!(rec.warned_about("defined differently"), "{:?}", rec.warnings());
    assert_eq!(
        manifest.cases["a"]["value"], 2,
        "the label keeps the definition its earlier runs were scored against"
    );
}

#[tokio::test]
async fn a_failing_case_does_not_cost_the_runs_that_succeeded() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake { fail: vec!["b".to_string()], ..Fake::new() };
    let rec = Recorder::default();

    let (manifest, summary) =
        run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 2), &rec)
            .await
            .unwrap();

    assert_eq!((summary.succeeded, summary.failed), (2, 2));
    assert_eq!(manifest.runs.len(), 2, "only the successful runs are indexed");
    assert!(rec.warned_about("was told to fail"), "{:?}", rec.warnings());
}

#[tokio::test]
async fn every_run_failing_is_an_error_rather_than_an_empty_label() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), r#"[{"id":"a","value":1}]"#);
    let target = Fake { fail: vec!["a".to_string()], ..Fake::new() };

    let err = run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 2), &())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("every run failed"), "{err}");
}

#[tokio::test]
async fn report_recomputes_stats_from_artifacts_rather_than_reusing_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let mut target = Fake::new();
    run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 2), &()).await.unwrap();

    // `run_case` returned -999 for every run. If the report were built from
    // those, the totals below would be negative.
    let tables = report::report(&target, dir.path(), "l", &()).unwrap();
    assert_eq!(tables[0].rows[0], vec![Cell::text("a"), Cell::Int(4)], "2 + 2");
    assert_eq!(tables[0].rows[1], vec![Cell::text("b"), Cell::Int(10)], "5 + 5");

    // The property this design exists for: change how the metric is
    // computed and every historical run re-scores, with nothing re-run.
    target.scale = 10;
    let tables = report::report(&target, dir.path(), "l", &()).unwrap();
    assert_eq!(tables[0].rows[0][1], Cell::Int(40));
}

#[tokio::test]
async fn report_leaves_out_an_unreadable_run_and_keeps_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), r#"[{"id":"a","value":2}]"#);
    let target = Fake::new();
    run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 3), &()).await.unwrap();

    // One artifact goes missing, as a deleted trace would.
    target.artifacts.borrow_mut().remove("artifact-0");
    let rec = Recorder::default();
    let tables = report::report(&target, dir.path(), "l", &rec).unwrap();

    assert!(rec.warned_about("couldn't read artifact"), "{:?}", rec.warnings());
    assert_eq!(tables[0].rows[0][1], Cell::Int(4), "the other two runs still report");
}

#[tokio::test]
async fn compare_diffs_two_labels_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let target = Fake::new();
    let cfg = Config { knob: 1 };

    let before = write_tasks(dir.path(), r#"[{"id":"a","value":2}]"#);
    run::run(&target, &cfg, &opts(dir.path(), &before, "before", 1), &()).await.unwrap();
    let after = write_tasks(dir.path(), r#"[{"id":"a","value":7}]"#);
    run::run(&target, &cfg, &opts(dir.path(), &after, "after", 1), &()).await.unwrap();

    let tables = compare::compare(&target, dir.path(), "before", "after", &()).unwrap();
    assert_eq!(tables[0].title, "Fake — before → after");
    assert_eq!(tables[0].rows[0][1], Cell::text("2 → 7 (+5)"));
}

#[tokio::test]
async fn a_label_belonging_to_another_target_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    Manifest::new("something-else", "l").save(dir.path()).unwrap();
    let target = Fake::new();

    let err = report::report(&target, dir.path(), "l", &()).unwrap_err().to_string();
    assert!(err.contains("reporting on label"), "{err}");
}

#[tokio::test]
async fn zero_runs_is_refused_rather_than_silently_doing_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let err = run::run(&Fake::new(), &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 0), &())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("--runs must be at least 1"), "{err}");
}

#[tokio::test]
async fn an_empty_task_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), "[]");
    let err = run::run(&Fake::new(), &Config { knob: 1 }, &opts(dir.path(), &tasks, "l", 1), &())
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("holds no cases"), "{err}");
}

#[tokio::test]
async fn concurrency_actually_overlaps_runs() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();

    run::run(&target, &Config { knob: 1 }, &opts_at(dir.path(), &tasks, "l", 3, 3), &())
        .await
        .unwrap();

    let peak = *target.peak_in_flight.borrow();
    assert!(peak > 1, "runs never overlapped: peak in flight was {peak}");
    assert!(peak <= 3, "and never exceeded the bound: {peak}");
}

#[tokio::test]
async fn concurrency_one_runs_strictly_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();

    run::run(&target, &Config { knob: 1 }, &opts_at(dir.path(), &tasks, "l", 3, 1), &())
        .await
        .unwrap();

    assert_eq!(*target.peak_in_flight.borrow(), 1, "the default must stay sequential");
}

#[tokio::test]
async fn a_concurrent_run_produces_the_same_manifest_as_a_sequential_one() {
    // The property that makes concurrency a flag rather than a mode: what
    // lands on disk must not depend on who finished first.
    let sequential = {
        let dir = tempfile::tempdir().unwrap();
        let tasks = write_tasks(dir.path(), TWO_CASES);
        let (m, _) = run::run(
            &Fake::new(),
            &Config { knob: 1 },
            &opts_at(dir.path(), &tasks, "l", 3, 1),
            &(),
        )
        .await
        .unwrap();
        m
    };
    let concurrent = {
        let dir = tempfile::tempdir().unwrap();
        let tasks = write_tasks(dir.path(), TWO_CASES);
        let (m, _) = run::run(
            &Fake::new(),
            &Config { knob: 1 },
            &opts_at(dir.path(), &tasks, "l", 3, 4),
            &(),
        )
        .await
        .unwrap();
        m
    };

    let key = |m: &Manifest| -> Vec<(String, usize)> {
        m.runs.iter().map(|r| (r.case_id.clone(), r.run_idx)).collect()
    };
    assert_eq!(key(&sequential), key(&concurrent), "same rows, same order");
    assert_eq!(sequential.cases, concurrent.cases);
}

#[tokio::test]
async fn run_indices_are_assigned_up_front_not_by_completion_order() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    // "b" fails, so completions arrive ragged.
    let target = Fake { fail: vec!["b".to_string()], ..Fake::new() };

    let (manifest, summary) =
        run::run(&target, &Config { knob: 1 }, &opts_at(dir.path(), &tasks, "l", 3, 3), &())
            .await
            .unwrap();

    assert_eq!((summary.succeeded, summary.failed), (3, 3));
    let a: Vec<usize> = manifest.runs_for("a").iter().map(|r| r.run_idx).collect();
    assert_eq!(a, vec![0, 1, 2], "contiguous and in order despite ragged completion");
}

#[tokio::test]
async fn appending_concurrently_continues_the_existing_indices() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();
    let cfg = Config { knob: 1 };

    run::run(&target, &cfg, &opts_at(dir.path(), &tasks, "l", 2, 2), &()).await.unwrap();
    let (manifest, _) =
        run::run(&target, &cfg, &opts_at(dir.path(), &tasks, "l", 2, 2), &()).await.unwrap();

    let a: Vec<usize> = manifest.runs_for("a").iter().map(|r| r.run_idx).collect();
    assert_eq!(a, vec![0, 1, 2, 3], "no collisions across a concurrent append");
}

#[tokio::test]
async fn concurrency_zero_is_treated_as_one_rather_than_hanging() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();

    let (manifest, _) =
        run::run(&target, &Config { knob: 1 }, &opts_at(dir.path(), &tasks, "l", 1, 0), &())
            .await
            .unwrap();

    // `buffer_unordered(0)` would poll nothing forever.
    assert_eq!(manifest.runs.len(), 2);
}

#[tokio::test]
async fn run_cases_indexes_an_expanded_grid_rather_than_one_case_per_file_line() {
    // The judge's shape: one task-file entry becomes several cases, each
    // needing its own run numbering and its own row in the manifest.
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), r#"[{"id":"a","value":2}]"#);
    let target = Fake::new();

    let expanded: Vec<(serde_json::Value, Case)> = ["a/walk", "a/poisoned", "a/review"]
        .iter()
        .map(|id| {
            let value = serde_json::json!({"id": id, "value": 2});
            let case: Case = serde_json::from_value(value.clone()).unwrap();
            (value, case)
        })
        .collect();

    let (manifest, summary) = run::run_cases(
        &target,
        &Config { knob: 1 },
        &opts(dir.path(), &tasks, "baseline", 2),
        expanded,
        &(),
    )
    .await
    .unwrap();

    assert_eq!((summary.succeeded, summary.failed), (6, 0), "3 expanded cases x 2 runs");
    assert_eq!(manifest.cases.len(), 3, "one file line, three cases in the manifest");
    // Each expanded case numbers independently, which is the whole point:
    // a failure in one arm can't renumber another.
    for id in ["a/walk", "a/poisoned", "a/review"] {
        let idx: Vec<usize> = manifest.runs_for(id).iter().map(|r| r.run_idx).collect();
        assert_eq!(idx, vec![0, 1], "{id}");
    }
}

#[tokio::test]
async fn run_cases_refuses_an_empty_grid_rather_than_recording_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();

    let err = run::run_cases(
        &target,
        &Config { knob: 1 },
        &opts(dir.path(), &tasks, "baseline", 1),
        Vec::new(),
        &(),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("no cases"), "{err}");
}

#[tokio::test]
async fn two_manifest_rows_pointing_at_one_artifact_count_it_once() {
    // Happens when a target assigns its own storage slot and a partial
    // failure lets that numbering drift from the manifest's. Reading the
    // artifact twice would double it in every mean it lands in.
    let dir = tempfile::tempdir().unwrap();
    let tasks = write_tasks(dir.path(), TWO_CASES);
    let target = Fake::new();
    let rec = Recorder::default();

    let (mut manifest, _) =
        run::run(&target, &Config { knob: 1 }, &opts(dir.path(), &tasks, "baseline", 1), &())
            .await
            .unwrap();

    // A second row for the same artifact, as the drift produces.
    let duplicate = manifest.runs[0].clone();
    manifest.runs.push(crate::manifest::Run { run_idx: 99, ..duplicate });

    let reports = report::reports_from(&target, &manifest, &rec).unwrap();
    let (_, stats) = reports.iter().find(|(id, _)| id == "a").unwrap();
    assert_eq!(stats.len(), 1, "the artifact is one run however many rows name it");
    assert!(rec.warned_about("two runs point at artifact"), "{:?}", rec.warnings());
}
