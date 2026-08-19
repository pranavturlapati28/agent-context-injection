//! `knowledge eval <mode> <target>`.
//!
//! Everything here is wiring: resolve flags into a target's `Config`,
//! construct the two observers, and hand off to `knowledge_eval::modes`.
//! No metric is computed in this file and no table is built — those belong
//! to the target and the harness respectively.
//!
//! Adding a second target means a second arm in each `match args.target`
//! below and an `impl Evaluable` in whichever crate owns it. Nothing in
//! `knowledge-eval` changes.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context as _, Result, bail};
use console::style;
use knowledge_core::notebook::Budget;
use knowledge_core::{Actor, Knowledge};
use knowledge_eval::modes::run::RunOptions;
use knowledge_eval::modes::{compare, report, run};
use knowledge_eval::observer::{EvalObserver, RunOutcome};
use knowledge_eval::table;
use knowledge_walk::eval::{WalkConfig, WalkTarget};
use knowledge_walk::llm::HttpJudge;

use crate::cli::{EvalArgs, EvalCompareArgs, EvalMode, EvalReportArgs, EvalRunArgs, EvalTarget};
use crate::progress::BlockDisplay;

pub async fn eval_cmd(root: &Path, args: &EvalArgs) -> Result<()> {
    match &args.mode {
        EvalMode::Run(args) => match args.target {
            EvalTarget::Walk => run_walk(root, args).await,
        },
        EvalMode::Report(args) => match args.target {
            EvalTarget::Walk => report_walk(root, args),
        },
        EvalMode::Compare(args) => match args.target {
            EvalTarget::Walk => compare_walk(root, args),
        },
        // The command tree is settled; these two aren't built. Failing with
        // the reason beats a mode that silently does nothing, and beats
        // inventing flags for a feature whose shape isn't decided.
        EvalMode::Sweep(_) => bail!(
            "`eval sweep` isn't implemented yet — it will run a grid of configurations \
             under one label. Use `eval run --label <label>` repeatedly for now; \
             re-running a label appends to it."
        ),
        EvalMode::Judge(_) => bail!(
            "`eval judge` isn't implemented yet — it will score saved runs with an LLM \
             judge. `eval report` covers the metrics that can be computed without one."
        ),
    }
}

/// Turns the budget flags into a `Budget`, through the same
/// `MinRounds::resolve` that `knowledge walk` uses.
fn budget(args: &EvalRunArgs) -> Budget {
    let (min_rounds, require_progress) = args.min_rounds.resolve(args.max_rounds);
    Budget {
        min_rounds,
        require_progress,
        max_rounds: args.max_rounds,
        beam_width: args.beam_width,
        max_opens: args.max_opens,
        max_descents: args.max_descents,
    }
}

async fn run_walk(root: &Path, args: &EvalRunArgs) -> Result<()> {
    let knowledge = Knowledge::open(root, Actor::Walker)?;
    let mut provider_cfg = knowledge.provider_config()?.context(
        "no provider configured for this store — run `knowledge init --provider \
         <openai|anthropic> --api-key <key> --model <model>` first",
    )?;
    if let Some(model) = &args.model {
        provider_cfg.model = Some(model.clone());
    }
    let judge = HttpJudge::new(&provider_cfg).map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let cfg = WalkConfig {
        budget: budget(args),
        dive: args.dive,
        model: provider_cfg.model.clone(),
    };
    let opts = RunOptions {
        root,
        label: &args.label,
        tasks: &args.tasks,
        runs: args.runs,
        concurrency: args.concurrency,
    };

    // Two observers, two granularities. `EvalProgress` reports run 4 of 9;
    // the `WalkProgress` inside it draws that walk's rounds and spinner.
    // Neither can report the other's level — the harness can't see a round,
    // and a walk doesn't know it's one of nine.
    // Total is known before anything runs, so the summary bar has a real
    // length to fill — unlike a walk's budget, which is a ceiling.
    let total = count_runs(&args.tasks, args.runs)?;

    let (manifest, summary) = match BlockDisplay::new(total) {
        Some(display) => {
            // A rate limit inside the client reports through the same
            // display, so a 20-second wait reads as a wait rather than a
            // stall.
            let judge = judge.with_notices(display.notice_sink());
            let progress = EvalProgress::new(&display);
            let target = WalkTarget::running(root, judge, &display);
            let result = run::run(&target, &cfg, &opts, &progress).await;
            display.finish();
            result
        }
        None => {
            let target = WalkTarget::running(root, judge, &());
            run::run(&target, &cfg, &opts, &()).await
        }
    }?;

    println!(
        "\n{} run(s) recorded under {:?}{}",
        summary.succeeded,
        args.label,
        if summary.failed > 0 { format!(", {} failed", summary.failed) } else { String::new() }
    );

    // Reported straight from the manifest just written, rather than by
    // re-reading it — but through the same `stats_for` path `eval report`
    // uses, so what prints here is exactly what printing it again later
    // would produce.
    let target = WalkTarget::reporting(root);
    let reports = report::reports_from(&target, &manifest, &())?;
    print_tables(&<WalkTarget as knowledge_eval::Evaluable>::tables(&reports));
    println!("Run `knowledge eval report walk --label {}` to see this again.", args.label);
    Ok(())
}

fn report_walk(root: &Path, args: &EvalReportArgs) -> Result<()> {
    let target = WalkTarget::reporting(root);
    let tables = report::report(&target, root, &args.label, &())?;
    print_tables(&tables);
    Ok(())
}

fn compare_walk(root: &Path, args: &EvalCompareArgs) -> Result<()> {
    let target = WalkTarget::reporting(root);
    let tables = compare::compare(&target, root, &args.a, &args.b, &())
        .with_context(|| format!("comparing {:?} against {:?}", args.a, args.b))?;
    print_tables(&tables);
    Ok(())
}

/// Prints eval tables the way every other view in this CLI prints, through
/// the grid half of the pair: `display::layout_for` picks columns or list
/// form against the terminal's real width, and `display::print_grid`
/// renders at that same width.
///
/// Grids rather than prose deliberately. `compare` carries a
/// `0.61 → 1.00 (+0.39)` in every cell and needs ~131 columns; capping it
/// at `PROSE_MAX_WIDTH` would force a list on the one view whose whole
/// purpose is showing two labels side by side.
fn print_tables(tables: &[table::Table]) {
    // Per table, not once for the batch: `Cases` and `Cues` have different
    // column counts, and a terminal that fits one may not fit the other.
    let rendered: Vec<String> = tables
        .iter()
        .map(|t| table::render(t, crate::display::layout_for(t.natural_width())))
        .collect();
    crate::display::print_grid(&rendered.join("\n"));
}

/// Counts the runs this invocation will make, so the summary bar has a
/// real length before the first one starts.
fn count_runs(tasks: &Path, runs: usize) -> Result<usize> {
    let raw = std::fs::read_to_string(tasks)
        .with_context(|| format!("reading {}", tasks.display()))?;
    let cases: Vec<serde_json::Value> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing {} as an array of cases", tasks.display()))?;
    Ok(cases.len() * runs.max(1))
}

/// The harness's half of the display: the run counter and the summary
/// line. The per-run blocks are `BlockDisplay`'s, minted through
/// `RunDisplay` as each run starts.
struct EvalProgress<'d> {
    display: &'d BlockDisplay,
    running: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicUsize,
}

impl<'d> EvalProgress<'d> {
    fn new(display: &'d BlockDisplay) -> Self {
        Self {
            display,
            running: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
        }
    }

    fn redraw(&self) {
        let get = |c: &AtomicUsize| c.load(Ordering::Relaxed);
        let (done, failed, running) = (get(&self.done), get(&self.failed), get(&self.running));
        let mut parts = vec![style(format!("{running} running")).cyan().to_string()];
        if failed > 0 {
            parts.push(style(format!("{failed} failed")).red().to_string());
        }
        self.display.set_summary(done + failed, parts.join(&style(" · ").dim().to_string()));
    }
}

impl EvalObserver for EvalProgress<'_> {
    fn run_started(&self, case_id: &str, run_idx: usize, overall: usize, total: usize) {
        // Stashed for the block that `observer_for` is about to create.
        // The two calls are adjacent with no await between them, so this
        // is a handoff rather than a guess.
        self.display.expect_run(format!(
            "{} {} {}",
            style(format!("[{}/{}]", overall + 1, total)).cyan().bold(),
            style(case_id).bold(),
            style(format!("run {run_idx}")).dim()
        ));
        self.running.fetch_add(1, Ordering::Relaxed);
        self.redraw();
    }

    fn run_finished(&self, case_id: &str, run_idx: usize, outcome: &RunOutcome<'_>) {
        self.running.fetch_sub(1, Ordering::Relaxed);
        match outcome {
            RunOutcome::Ok { .. } => self.done.fetch_add(1, Ordering::Relaxed),
            RunOutcome::Failed { .. } => self.failed.fetch_add(1, Ordering::Relaxed),
        };
        let label = format!("{} {}", style(case_id).bold(), style(format!("run {run_idx}")).dim());
        self.display.note(match outcome {
            RunOutcome::Ok { artifact_id } => format!(
                "  {} {label} {}",
                style("✔").green(),
                style(format!("trace {artifact_id}")).dim()
            ),
            RunOutcome::Failed { error } => {
                format!("  {} {label} {}", style("✖").red(), style(error).red())
            }
        });
        self.redraw();
    }

    fn warn(&self, message: &str) {
        self.display.note(format!("  {} {message}", style("!").yellow()));
    }
}
