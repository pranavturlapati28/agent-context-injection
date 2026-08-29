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
use std::time::Duration;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context as _, Result, bail};
use console::style;
use knowledge_core::notebook::Budget;
use knowledge_core::{Actor, Knowledge};
use knowledge_eval::modes::run::RunOptions;
use knowledge_eval::modes::{compare, report, run};
use knowledge_eval::observer::{EvalObserver, RunOutcome};
use knowledge_eval::table;
use knowledge_core::Anchors;
use knowledge_walk::eval::{WalkConfig, WalkTarget};
use knowledge_agent::LlmClient;
use knowledge_walk::llm::HttpJudge;

use crate::cli::{EvalArgs, EvalCompareArgs, EvalMode, EvalReportArgs, EvalRunArgs, EvalTarget};
use crate::progress::BlockDisplay;

pub async fn eval_cmd(root: &Path, args: &EvalArgs) -> Result<()> {
    match &args.mode {
        EvalMode::Run(args) => match args.target {
            EvalTarget::Walk => run_walk(root, args).await,
            EvalTarget::Judge => run_judge(root, args).await,
        },
        EvalMode::Report(args) => match args.target {
            EvalTarget::Walk => report_walk(root, args),
            EvalTarget::Judge => report_judge(root, args),
        },
        EvalMode::Compare(args) => match args.target {
            EvalTarget::Walk => compare_walk(root, args),
            EvalTarget::Judge => compare_judge(root, args),
        },
        // The command tree is settled; these two aren't built. Failing with
        // the reason beats a mode that silently does nothing, and beats
        // inventing flags for a feature whose shape isn't decided.
        EvalMode::Sweep(_) => bail!(
            "`eval sweep` isn't implemented yet — it will run a grid of configurations \
             under one label. Use `eval run --label <label>` repeatedly for now; \
             re-running a label appends to it."
        ),
        // The judge is an `Evaluable` target rather than a mode, so it runs
        // through `eval run judge` and reads back through `eval report
        // judge` — no mode of its own, and `compare` works on it unchanged.
        EvalMode::Judge(_) => bail!(
            "the judge is a target, not a mode — use `knowledge eval run judge --type \
             <ablation|review|full> --tasks <file> --label <label>`, then `eval report judge \
             --label <label>` to read it back."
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
        anchor_candidates: crate::cli::resolve_k(args.k, args.anchors),
        anchor_min_similarity: crate::cli::resolve_min_similarity(
            args.min_similarity,
            args.anchors,
        ),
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
        anchors: args.anchors,
    };

    // Built once for the whole eval, not per run: the model load is about
    // half a second and every case would otherwise pay it again. `None`
    // under `--anchors agentic`, which is what makes an agentic eval cost
    // no model load at all.
    let retriever = match args.anchors {
        Anchors::Agentic => None,
        Anchors::Ml => Some(
            crate::retrieve::SearchRetriever::open(root)
                .await
                .context("--anchors ml")?,
        ),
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
            let target = WalkTarget::running_with(root, judge, &display, retriever);
            let result = run::run(&target, &cfg, &opts, &progress).await;
            display.finish();
            result
        }
        None => {
            let target = WalkTarget::running_with(root, judge, &(), retriever);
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
    /// What the target calls the thing it persisted. A walk writes a trace;
    /// the judge writes a run artifact, and calling that a trace sends
    /// someone looking in `traces/` for a file that was never there.
    artifact: &'static str,
    running: AtomicUsize,
    done: AtomicUsize,
    failed: AtomicUsize,
}

impl<'d> EvalProgress<'d> {
    fn new(display: &'d BlockDisplay) -> Self {
        Self::named(display, "trace")
    }

    fn named(display: &'d BlockDisplay, artifact: &'static str) -> Self {
        Self {
            display,
            artifact,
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
                style(format!("{} {artifact_id}", self.artifact)).dim()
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

// ── judge ───────────────────────────────────────────────────────────────

/// The judging phase's half of the display.
///
/// Judging is the longest silent stretch in a judge run when the reviewer is
/// an agent: every patch is a full session that clones the repository and
/// reads it. Twenty of those with no output is indistinguishable from a
/// hang, which is exactly how it looked the first time it ran for real.
struct JudgeProgress<'d> {
    display: &'d BlockDisplay,
}

impl knowledge_judge::JudgeObserver for JudgeProgress<'_> {
    fn rating_started(&self, total: usize) {
        self.display.note(format!("  {} {total} patch(es) to order", style("·").dim()));
    }

    fn ranking_started(&self, blocks: usize) {
        self.display.note(format!(
            "  {} {blocks} block(s), {} judging(s) each",
            style("·").dim(),
            knowledge_judge::JUDGINGS
        ));
    }

    fn ranked(&self, task_id: &str, patches: usize) {
        self.display.note(format!(
            "  {} {} {}",
            style("✔").green(),
            style(task_id).bold(),
            style(format!("{patches} patch(es) ordered")).dim()
        ));
    }

    fn warn(&self, message: &str) {
        self.display.note(format!("  {} {message}", style("!").yellow()));
    }
}

/// The walking phase's half of the display.
///
/// The judge walks every task before the grid starts, which on a real store
/// is minutes of LLM calls with nothing to show for them yet. Without this
/// the phase is silent apart from whatever a walk warns about — and those
/// warnings arrive with no indication of which task produced them, which is
/// how "dropped 3 redundant edge proposal(s)" ends up on its own line meaning
/// nothing.
struct PrepareProgress<'d> {
    display: &'d BlockDisplay,
    done: AtomicUsize,
}

impl<'d> PrepareProgress<'d> {
    fn new(display: &'d BlockDisplay) -> Self {
        Self { display, done: AtomicUsize::new(0) }
    }
}

impl knowledge_judge::PrepareObserver for PrepareProgress<'_> {
    fn task_started(&self, task_id: &str, idx: usize, total: usize) {
        self.display.expect_run(format!(
            "{} {} {}",
            style(format!("[{}/{}]", idx + 1, total)).cyan().bold(),
            style(task_id).bold(),
            style("walking").dim()
        ));
        self.display.set_summary(
            self.done.load(Ordering::Relaxed),
            style("walking").cyan().to_string(),
        );
    }

    fn walked(&self, task_id: &str, walk_id: &str) {
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        self.display.note(format!(
            "  {} {} {}",
            style("✔").green(),
            style(task_id).bold(),
            style(format!("trace {walk_id}")).dim()
        ));
        self.display.set_summary(done, style("walking").cyan().to_string());
    }

    fn poisoned(&self, task_id: &str) {
        self.display.note(format!(
            "  {} {} {}",
            style("✔").green(),
            style(task_id).bold(),
            style("notebook inverted").dim()
        ));
    }

    fn warn(&self, message: &str) {
        self.display.note(format!("  {} {message}", style("!").yellow()));
    }
}

/// Everything the judge needs that isn't a walk flag, validated before any
/// money is spent.
///
/// Checked up front deliberately. Walking every task and poisoning every
/// notebook takes minutes and real API calls, and discovering *then* that
/// `--coder` was never given would throw all of it away for a flag typo.
fn judge_type(args: &EvalRunArgs) -> Result<knowledge_judge::JudgeType> {
    args.judge_type.context(
        "`eval run judge` needs --type <ablation|review|full>: ablation runs coding agents \
         across the four context arms, review scores the notebook against the rubric, full \
         does both from one walk",
    )
}

/// Flag combinations that can be judged without touching the disk, the
/// network, or the store.
///
/// Run first, before resolving a commit or opening anything. A missing
/// `--coder` in a directory that isn't a git repository would otherwise
/// surface as `fatal: not a git repository` — a true statement about the
/// wrong problem.
fn check_flags(args: &EvalRunArgs, ty: knowledge_judge::JudgeType) -> Result<()> {
    if ty.runs_ablation() && args.coder.is_none() && args.coder_cmd.is_none() {
        bail!(
            "--type {:?} runs coding agents, so a coder is required: `--coder claude`, or \
             `--coder-cmd '<command> {{prompt}}'` for a harness with no preset. \
             `--list-coders` shows what the presets expand to, and `--type review` scores \
             notebooks without any coder at all.",
            ty
        );
    }
    // Resolved, not merely counted. A preset name that doesn't exist and a
    // command line with an unbalanced quote are both flag errors, and both
    // would otherwise surface several minutes later as something about git
    // or a missing binary.
    if ty.runs_ablation() {
        coder_argv(args)?;
    }
    if args.reviewer.is_some() || args.reviewer_cmd.is_some() {
        reviewer_argv(args)?;
    }
    if !ty.runs_ablation() && (args.coder.is_some() || args.coder_cmd.is_some()) {
        bail!(
            "--type review scores notebooks and runs no coding agent, so a coder has nothing \
             to do — drop it, or use --type full to run both halves."
        );
    }
    Ok(())
}

/// The coder's argv, from a preset name or a command line.
fn coder_argv(args: &EvalRunArgs) -> Result<Vec<String>> {
    let model = args.agent_model.as_deref();
    match (&args.coder, &args.coder_cmd) {
        (Some(name), _) => knowledge_judge::preset::coder(name, model),
        (_, Some(cmd)) => knowledge_judge::preset::split(
            &knowledge_judge::preset::with_model(
                cmd,
                model.unwrap_or(knowledge_judge::preset::DEFAULT_MODEL),
            ),
        ),
        _ => unreachable!("check_flags rejected a missing coder"),
    }
}

/// The reviewing agent's argv, when one was asked for.
fn reviewer_argv(args: &EvalRunArgs) -> Result<Option<Vec<String>>> {
    let model = args.agent_model.as_deref();
    match (&args.reviewer, &args.reviewer_cmd) {
        (Some(name), _) => knowledge_judge::preset::reviewer(name, model).map(Some),
        (_, Some(cmd)) => knowledge_judge::preset::split(
            &knowledge_judge::preset::with_model(
                cmd,
                model.unwrap_or(knowledge_judge::preset::DEFAULT_MODEL),
            ),
        )
        .map(Some),
        _ => Ok(None),
    }
}

fn build_coder(
    root: &Path,
    args: &EvalRunArgs,
    base: String,
) -> Result<knowledge_judge::ExternalCoder> {
    let argv = coder_argv(args)?;
    let (program, rest) = argv.split_first().expect("split refuses an empty command");
    let repo = args.repo.clone().unwrap_or_else(|| root.to_path_buf());
    // Printed rather than only used: a preset that has gone stale against a
    // harness's newer flags is otherwise invisible until the agent silently
    // does nothing, and an empty patch is a plausible-looking result.
    println!("Coder: {}", argv.join(" "));
    Ok(knowledge_judge::ExternalCoder::new(repo, base, program, rest.to_vec())
        .timeout(Duration::from_secs(args.coder_timeout))
        .read_usage(!args.no_usage)
        .work_dir(args.work_dir.clone())
        .exclude(args.excludes.clone()))
}

/// What the blind reviewer is shown as "the codebase".
///
/// The tracked file list, not the files themselves — a repository does not
/// fit in a prompt, and the patch carries its own context lines for the code
/// it actually touches. This is what tells a reviewer where a change sits
/// and what conventions surround it.
async fn codebase_summary(repo: &Path) -> String {
    let listing = tokio::process::Command::new("git")
        .args(["ls-files"])
        .current_dir(repo)
        .output()
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();

    if listing.trim().is_empty() {
        return "(the file listing for this repository was unavailable)".to_string();
    }
    format!("Tracked files:\n\n```\n{}```", listing)
}

async fn run_judge(root: &Path, args: &EvalRunArgs) -> Result<()> {
    if args.list_coders {
        print!("{}", knowledge_judge::preset::listing());
        return Ok(());
    }
    let ty = judge_type(args)?;
    check_flags(args, ty)?;

    // The task file is read and fully validated before the store is opened,
    // a commit is resolved, or a provider is required. Everything here is a
    // mistake in a file the caller can see and fix, and every one of those
    // should be reported before anything that costs time or money — this
    // check has slid downhill three times, so it lives at the top now.
    let raw = std::fs::read_to_string(&args.tasks)
        .with_context(|| format!("reading {}", args.tasks.display()))?;
    let tasks: Vec<knowledge_judge::JudgeTask> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing {} as an array of tasks", args.tasks.display()))?;
    if tasks.is_empty() {
        bail!("{} holds no tasks", args.tasks.display());
    }

    // Expanded once here purely to check it can be, before a single walk
    // runs. `expand` is what rejects a task with no `code_task`, and it is
    // otherwise not called until after every task has been walked and
    // poisoned — which is minutes and real API spend to learn that a field
    // is missing from a file that was readable the whole time.
    // Ids are the manifest's keys and the row keys of every table, so a
    // repeat is not a harmless duplicate — the task would be walked twice,
    // its cases recorded twice, and its rows would collide in a `compare`.
    // Silently taking the last one would also make a file that looks like it
    // ablates a task quietly not do so.
    let mut seen: Vec<&str> = Vec::new();
    let mut repeated: Vec<&str> = Vec::new();
    for task in &tasks {
        let id = task.walk.id.as_str();
        if seen.contains(&id) {
            if !repeated.contains(&id) {
                repeated.push(id);
            }
        } else {
            seen.push(id);
        }
    }
    if !repeated.is_empty() {
        bail!(
            "{} defines {} more than once — each task id must be unique, since it keys the \
             manifest and every table row",
            args.tasks.display(),
            repeated.iter().map(|id| format!("{id:?}")).collect::<Vec<_>>().join(", ")
        );
    }

    // A label is one namespace across every target, so `--label baseline`
    // after `eval run walk --label baseline` is refused. Checked here rather
    // than when the manifest is first written, because the write happens
    // after every task has been walked and poisoned — minutes and real API
    // spend to learn that a name was taken.
    if knowledge_eval::Manifest::exists(root, &args.label) {
        knowledge_eval::Manifest::load(root, &args.label, knowledge_judge::TARGET_NAME)
            .with_context(|| {
                format!(
                    "label {:?} can't be used for a judge run — pick another name",
                    args.label
                )
            })?;
    }

    let skipped: Vec<&str> = tasks
        .iter()
        .filter(|t| knowledge_judge::case::skips_ablation(t, ty))
        .map(|t| t.walk.id.as_str())
        .collect();
    if !skipped.is_empty() {
        // Said out loud, never silently. A grid that is smaller than
        // intended because `code_task` was mistyped looks exactly like one
        // that was meant to be this size.
        println!(
            "{} {} task(s) have no `code_task` and get no coding arms: {}",
            style("!").yellow(),
            skipped.len(),
            skipped.join(", ")
        );
        if ty.runs_review() {
            println!("  their notebooks are still scored by the rubric.");
        }
    }
    if ty.runs_ablation() && skipped.len() == tasks.len() {
        bail!(
            "no task in {} has a `code_task`, so an ablation would run nothing — add one to \
             the tasks you want coded, or use `--type review`",
            args.tasks.display()
        );
    }


    // Written if absent, here and at `knowledge init`, through one function
    // so the two creation points can't drift into different defaults.
    if knowledge_judge::rubric::ensure(root)? == knowledge_judge::rubric::Created::Written {
        println!("Wrote a default rubric to .knowledge/rubric.md");
    }
    let rubric_text = match &args.rubric {
        Some(path) => std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?,
        None => knowledge_judge::rubric::load(root)?,
    };

    let repo = args.repo.clone().unwrap_or_else(|| root.to_path_buf());
    // Resolved once for the whole eval, before anything runs: every arm of
    // every task has to start from byte-identical code, or the ablation
    // measures the commits rather than the context.
    let needs_repo = ty.runs_ablation() || args.reviewer.is_some() || args.reviewer_cmd.is_some();
    let base = if needs_repo {
        match &args.base {
            Some(rev) => rev.clone(),
            None => knowledge_judge::resolve_base(&repo).await?,
        }
    } else {
        String::new()
    };
    // Reported, not refused: the checkout strips these itself. Said out
    // loud because a repository that tracks its own knowledge store has been
    // handing every arm the answer key, and that is worth seeing once rather
    // than inferring from a grid where `no_data` mysteriously wins.
    if ty.runs_ablation() {
        let leaked = knowledge_judge::coder::leaked_in_tree(&repo, &base).await?;
        if !leaked.is_empty() {
            println!(
                "{} {} is tracked in this repo — removing it from every checkout so the arms \
                 differ only in context",
                style("!").yellow(),
                leaked.join(", ")
            );
        }
        if !args.excludes.is_empty() {
            println!("Excluding from every checkout: {}", args.excludes.join(", "));
        }
    }

    // Constructed before the walks, so a missing --coder costs nothing.
    let coder = ty.runs_ablation().then(|| build_coder(root, args, base.clone())).transpose()?;

    let knowledge = Knowledge::open(root, Actor::Walker)?;
    let mut provider_cfg = knowledge.provider_config()?.context(
        "no provider configured for this store — run `knowledge init --provider \
         <openai|anthropic> --api-key <key> --model <model>` first",
    )?;
    if let Some(model) = &args.model {
        provider_cfg.model = Some(model.clone());
    }
    let walk_judge = HttpJudge::new(&provider_cfg).map_err(|e| anyhow::anyhow!(e.to_string()))?;

    // The reviewer and the rubric may run on a different model from the
    // walk: judging is a different job from searching, and the two budgets
    // are worth setting apart.
    let mut reviewer_cfg = provider_cfg.clone();
    if let Some(model) = &args.reviewer_model {
        reviewer_cfg.model = Some(model.clone());
    }
    let review_client =
        LlmClient::new(&reviewer_cfg).map_err(|e| anyhow::anyhow!(e.to_string()))?;

    let cfg = knowledge_judge::JudgeConfig {
        walk: WalkConfig {
            budget: budget(args),
            dive: args.dive,
            model: provider_cfg.model.clone(),
            anchors: args.anchors,
        },
        judge_type: ty,
        coder_model: Some(
            args.agent_model.clone().unwrap_or_else(|| {
                knowledge_judge::preset::DEFAULT_MODEL.to_string()
            }),
        ),
        reviewer_model: reviewer_cfg.model.clone(),
    };

    let store = knowledge_judge::JudgeStore::new(root, &args.label)?;
    let retriever = match args.anchors {
        Anchors::Agentic => None,
        Anchors::Ml => {
            Some(crate::retrieve::SearchRetriever::open(root).await.context("--anchors ml")?)
        }
    };

    println!("Walking {} task(s) before the grid starts...", tasks.len());
    let prepare_display = BlockDisplay::new(tasks.len());
    let (contexts, failed) = {
        let (displays, observer): (&dyn knowledge_walk::eval::RunDisplay, _) =
            match &prepare_display {
                Some(d) => (d, Some(PrepareProgress::new(d))),
                None => (&(), None),
            };
        // The walk judge reports rate limits through the same display, so a
        // 20-second wait reads as a wait rather than a stall.
        let walk_judge = match &prepare_display {
            Some(d) => walk_judge.with_notices(d.notice_sink()),
            None => walk_judge,
        };
        let result = match (&retriever, &observer) {
            (Some(r), Some(o)) => {
                knowledge_judge::prepare(
                    root, &store, &tasks, &cfg, &walk_judge, &review_client, r, displays, o,
                )
                .await
            }
            (Some(r), None) => {
                knowledge_judge::prepare(
                    root, &store, &tasks, &cfg, &walk_judge, &review_client, r, displays, &(),
                )
                .await
            }
            (None, Some(o)) => {
                knowledge_judge::prepare(
                    root, &store, &tasks, &cfg, &walk_judge, &review_client,
                    &knowledge_walk::retriever::WholeStore, displays, o,
                )
                .await
            }
            (None, None) => {
                knowledge_judge::prepare(
                    root, &store, &tasks, &cfg, &walk_judge, &review_client,
                    &knowledge_walk::retriever::WholeStore, displays, &(),
                )
                .await
            }
        };
        if let Some(d) = &prepare_display {
            d.finish();
        }
        result?
    };
    if !failed.is_empty() {
        println!("{} task(s) were dropped before the grid:", failed.len());
        for (id, why) in &failed {
            println!("  {} {id}: {why}", style("!").yellow());
        }
    }
    if contexts.is_empty() {
        bail!("no task produced a notebook, so there is nothing to run");
    }

    // Only tasks that actually have a notebook: expanding a grid over one
    // that failed would spend a run slot per arm to report the same walk
    // failure four times.
    let runnable = knowledge_judge::prepare::preparable(&tasks, &contexts);
    let mut cases = Vec::new();
    for task in &runnable {
        for case in knowledge_judge::expand(task, ty) {
            cases.push((serde_json::to_value(&case)?, case));
        }
    }

    let rubric = knowledge_judge::llm::HttpRubric::new(&review_client, rubric_text);
    let noop_coder = knowledge_judge::coder::ExternalCoder::new(&repo, "", "true", vec![]);
    let coder = coder.as_ref().unwrap_or(&noop_coder);

    // The two reviewers are different types, so the grid runs inside one
    // branch or the other rather than behind a boxed trait object. The
    // duplication is a `match` on two arms; boxing would put a `dyn` in the
    // hot path of every target method for no gain.
    match reviewer_argv(args)? {
        Some(argv) => {
            let (program, rest) = argv.split_first().expect("split refuses an empty command");
            println!("Reviewer: {} (agent, reads the codebase)", argv.join(" "));
            let reviewer = knowledge_judge::AgentReviewer::new(&repo, &base, program, rest.to_vec())
                .timeout(Duration::from_secs(args.coder_timeout))
                .work_dir(args.work_dir.clone())
                .exclude(args.excludes.clone());
            drive(root, args, ty, &cfg, contexts, cases, coder, &reviewer, &rubric).await
        }
        None => {
            println!("Reviewer: one API call, shown the diff and a file listing");
            let reviewer = knowledge_judge::llm::HttpReviewer::new(
                &review_client,
                codebase_summary(&repo).await,
            );
            drive(root, args, ty, &cfg, contexts, cases, coder, &reviewer, &rubric).await
        }
    }
}

/// Runs the grid, judges it, and prints it. Generic over the reviewer so the
/// two kinds share every line below.
#[allow(clippy::too_many_arguments)]
async fn drive<C, R, U>(
    root: &Path,
    args: &EvalRunArgs,
    ty: knowledge_judge::JudgeType,
    cfg: &knowledge_judge::JudgeConfig,
    contexts: std::collections::HashMap<String, knowledge_judge::TaskContext>,
    cases: Vec<(serde_json::Value, knowledge_judge::JudgeCase)>,
    coder: &C,
    reviewer: &R,
    rubric: &U,
) -> Result<()>
where
    C: knowledge_judge::Coder,
    R: knowledge_judge::Reviewer,
    U: knowledge_judge::Rubric,
{
    let target = knowledge_judge::JudgeTarget::running(
        knowledge_judge::JudgeStore::new(root, &args.label)?,
        contexts,
        coder,
        reviewer,
        rubric,
    );

    let opts = RunOptions {
        root,
        label: &args.label,
        tasks: &args.tasks,
        runs: args.runs,
        concurrency: args.concurrency,
    };
    // The same two-layer display the walk eval uses: this counts runs
    // across the whole grid, and each coding agent gets its own block
    // underneath. Without it a twelve-run ablation is twenty silent minutes.
    let total = cases.len() * args.runs.max(1);
    let (manifest, summary) = match BlockDisplay::new(total) {
        Some(display) => {
            let progress = EvalProgress::named(&display, "run");
            let result = run::run_cases(&target, cfg, &opts, cases, &progress).await;
            display.finish();
            result
        }
        None => run::run_cases(&target, cfg, &opts, cases, &()).await,
    }?;

    println!(
        "\n{} run(s) recorded under {:?}{}",
        summary.succeeded,
        args.label,
        if summary.failed > 0 { format!(", {} failed", summary.failed) } else { String::new() }
    );

    if ty.runs_ablation() {
        // A phase of its own, after every coding agent has finished. Reviews
        // are light next to a clone and a subprocess, so they get their own
        // concurrency — and a reviewer that falls over here costs no coding
        // run, because the patches are already on disk.
        println!("\nJudging patches...");
        let judge_display = BlockDisplay::new(0);
        let judged = match &judge_display {
            Some(d) => {
                let progress = JudgeProgress { display: d };
                let result =
                    target.judge_patches(&manifest, args.concurrency.max(4), &progress).await;
                d.finish();
                result
            }
            None => target.judge_patches(&manifest, args.concurrency.max(4), &()).await,
        }?;
        println!(
            "Judged {} block(s), ordered {} patch(es){}",
            judged.blocks,
            judged.ranked,
            if judged.unreliable > 0 {
                format!(
                    ", {} block(s) reported no order — the judgings disagreed",
                    judged.unreliable
                )
            } else {
                String::new()
            }
        );
    }

    let reports = report::reports_from(&target, &manifest, &())?;
    print_tables(&knowledge_judge::tables(&reports));
    println!("Run `knowledge eval report judge --label {}` to see this again.", args.label);
    Ok(())
}

fn report_judge(root: &Path, args: &EvalReportArgs) -> Result<()> {
    let target = reporting_judge(root, &args.label)?;
    let reports = report::reports::<_, ()>(&target, root, &args.label, &())?;
    print_tables(&knowledge_judge::tables(&reports));
    Ok(())
}

fn compare_judge(root: &Path, args: &EvalCompareArgs) -> Result<()> {
    let a = knowledge_judge::selector::parse(&args.a)?;
    let b = knowledge_judge::selector::parse(&args.b)?;
    // Either side may name a different label, so the target is built against
    // whichever one it is reading at the time.
    let target = reporting_judge(root, &a.label)?;
    let tables = knowledge_judge::compare::compare(&target, root, &a, &b, &())
        .with_context(|| format!("comparing {a} against {b}"))?;
    print_tables(&tables);
    Ok(())
}

/// A judge target that can only read artifacts back — no provider needed,
/// so a finished eval stays readable without an API key.
type ReportingJudge<'a> = knowledge_judge::JudgeTarget<
    'a,
    knowledge_judge::coder::ExternalCoder,
    knowledge_judge::llm::HttpReviewer<'a>,
    knowledge_judge::llm::HttpRubric<'a>,
>;

fn reporting_judge<'a>(root: &Path, label: &str) -> Result<ReportingJudge<'a>> {
    Ok(knowledge_judge::JudgeTarget::reporting(knowledge_judge::JudgeStore::new(root, label)?))
}
