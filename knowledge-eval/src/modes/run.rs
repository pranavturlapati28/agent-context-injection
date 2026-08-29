//! `eval run <target>` — execute every case `--runs` times and index what
//! comes out.
//!
//! Sequential, deliberately. Concurrency arrives with `sweep`, where it
//! pays for itself across a grid of configurations; here it would mostly
//! interleave the output of runs that a person is watching one at a time.

use std::path::Path;

use anyhow::{Context as _, Result, bail};
use futures_util::StreamExt as _;

use crate::evaluable::Evaluable;
use crate::manifest::{CaseRecord, Manifest, Run};
use crate::observer::{EvalObserver, RunOutcome};

pub struct RunOptions<'a> {
    /// The directory containing `.knowledge`.
    pub root: &'a Path,
    pub label: &'a str,
    /// JSON file holding an array of `E::Case`.
    pub tasks: &'a Path,
    /// How many times to run each case *in this invocation*. Appending to
    /// an existing label adds this many more.
    pub runs: usize,

    /// How many runs may be in flight at once. 1 is sequential.
    ///
    /// Bounded rather than unlimited because the ceiling that matters isn't
    /// this machine, it's the provider's rate limit — and the runs share
    /// one. Concurrency multiplies the request rate against that limit, so
    /// past a small number the extra runs buy backoff rather than speed.
    pub concurrency: usize,
}

/// What `run` did, for the caller to report. Failures don't abort the
/// eval — losing eight good runs because the ninth timed out would be the
/// most expensive possible response to a transient error — so the count of
/// them is the only way the caller knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunSummary {
    pub succeeded: usize,
    pub failed: usize,
}

/// One planned run, fixed before anything executes.
struct Scheduled<'a, E: Evaluable> {
    case: &'a E::Case,
    case_id: String,
    run_idx: usize,
}

pub async fn run<E: Evaluable, O: EvalObserver>(
    target: &E,
    cfg: &E::Config,
    opts: &RunOptions<'_>,
    observer: &O,
) -> Result<(Manifest, RunSummary)> {
    // Parsed twice on purpose: once into `Value` to store verbatim in the
    // manifest, once into `E::Case` for the target. Going `Case -> Value`
    // instead would need `Case: Serialize`, and would store the target's
    // re-serialization of the case rather than what the file actually said.
    let raw = std::fs::read_to_string(opts.tasks)
        .with_context(|| format!("reading {}", opts.tasks.display()))?;
    let values: Vec<serde_json::Value> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing {} as an array of cases", opts.tasks.display()))?;
    if values.is_empty() {
        bail!("{} holds no cases", opts.tasks.display());
    }

    let mut cases: Vec<(serde_json::Value, E::Case)> = Vec::with_capacity(values.len());
    for (i, value) in values.into_iter().enumerate() {
        let case: E::Case = serde_json::from_value(value.clone())
            .with_context(|| format!("case {i} in {}", opts.tasks.display()))?;
        cases.push((value, case));
    }

    run_cases(target, cfg, opts, cases, observer).await
}

/// [`run`], with the cases supplied rather than read from `opts.tasks`.
///
/// Exists because one line in a task file does not always mean one case. A
/// target may expand an entry into a grid — the judge turns one task into
/// four context arms plus a rubric pass — and each of those has to reach the
/// manifest as its own case if it is to get its own run numbering, its own
/// resume after a failure, and a row a `compare` can match on.
///
/// Deliberately target-agnostic: this knows nothing about arms, only that
/// cases can come from somewhere other than a file. `opts.tasks` is still
/// read for the warning below, which names the file a differing definition
/// came from.
///
/// Each case is supplied as the pair the manifest needs — the `Value` stored
/// verbatim, and the parsed `E::Case` handed to the target. A caller that
/// expands is responsible for the `Value` describing the case that actually
/// ran, not the file line it grew from.
pub async fn run_cases<E: Evaluable, O: EvalObserver>(
    target: &E,
    cfg: &E::Config,
    opts: &RunOptions<'_>,
    cases: Vec<(serde_json::Value, E::Case)>,
    observer: &O,
) -> Result<(Manifest, RunSummary)> {
    if opts.runs == 0 {
        bail!("--runs must be at least 1");
    }
    if cases.is_empty() {
        bail!("no cases to run");
    }

    let mut manifest = if Manifest::exists(opts.root, opts.label) {
        Manifest::load(opts.root, opts.label, E::name())?
    } else {
        Manifest::new(E::name(), opts.label)
    };

    // The append warning. Adding runs to a label is the supported way to
    // grow a sample, so this can't block — but a config that quietly
    // differs from the rows already there makes every later aggregate a
    // blend of two experiments, and that has to be visible.
    let cfg_value = serde_json::to_value(cfg)?;
    if !manifest.runs.is_empty() && !manifest.distinct_configs().contains(&&cfg_value) {
        observer.warn(&format!(
            "label {:?} already has {} run(s) under a different configuration — \
             appending anyway, but a report over this label will mix them",
            opts.label,
            manifest.runs.len()
        ));
    }

    for (value, case) in &cases {
        if manifest.record_case(E::case_id(case), value.clone()) == CaseRecord::Differs {
            observer.warn(&format!(
                "case {:?} is defined differently in {} than when label {:?} was first run — \
                 keeping the original definition, so these runs stay comparable",
                E::case_id(case),
                opts.tasks.display(),
                opts.label
            ));
        }
    }

    // The whole grid is planned before anything runs, so `run_idx` is
    // assigned deterministically rather than by completion order — two
    // invocations of the same command produce the same indices whether they
    // ran one at a time or twelve at once.
    let mut schedule: Vec<Scheduled<'_, E>> = Vec::new();
    for (_, case) in &cases {
        let case_id = E::case_id(case);
        let first = manifest.next_run_idx(case_id);
        for offset in 0..opts.runs {
            schedule.push(Scheduled {
                case,
                case_id: case_id.to_string(),
                run_idx: first + offset,
            });
        }
    }

    let total = schedule.len();
    let concurrency = opts.concurrency.max(1);
    let mut summary = RunSummary { succeeded: 0, failed: 0 };

    // `buffer_unordered` rather than `spawn`: these runs are waiting on
    // HTTP, not competing for CPU, so what's wanted is concurrency and not
    // parallelism. Everything stays on this one task, which is why nothing
    // below needs `Send`, nothing needs `'static`, and the manifest needs
    // no lock — results are applied here, one at a time, as they land.
    let mut in_flight = futures_util::stream::iter(schedule.into_iter().enumerate().map(
        |(overall, item)| async move {
            observer.run_started(&item.case_id, item.run_idx, overall, total);
            let outcome = target.run_case(item.case, cfg).await;
            (item, outcome)
        },
    ))
    .buffer_unordered(concurrency);

    while let Some((item, outcome)) = in_flight.next().await {
        let Scheduled { case_id, run_idx, .. } = item;
        match outcome {
            Ok((_stats, artifact_id)) => {
                observer.run_finished(
                    &case_id,
                    run_idx,
                    &RunOutcome::Ok { artifact_id: &artifact_id },
                );
                manifest.push(Run {
                    case_id: case_id.clone(),
                    run_idx,
                    artifact_id,
                    config: cfg_value.clone(),
                });
                summary.succeeded += 1;
                // Saved as each run lands, not once at the end. Nine walks
                // is minutes of LLM calls; a Ctrl-C or a crash partway
                // through should cost the runs still in flight, not every
                // run that already finished.
                manifest.save(opts.root)?;
            }
            Err(e) => {
                let error = format!("{e:#}");
                observer.run_finished(&case_id, run_idx, &RunOutcome::Failed { error: &error });
                observer.warn(&format!("{case_id} run {run_idx} failed: {error}"));
                summary.failed += 1;
            }
        }
    }

    // Completion order is arbitrary above concurrency 1. Sorting here keeps
    // the manifest byte-identical regardless of who finished first, so a
    // re-run produces a readable diff instead of a reshuffle.
    manifest.runs.sort_by(|a, b| a.case_id.cmp(&b.case_id).then(a.run_idx.cmp(&b.run_idx)));

    // The stats from `run_case` are deliberately dropped: `report`
    // recomputes them from the artifacts via `stats_for`, and keeping a
    // second path that aggregates the in-memory copy would let the two
    // disagree. Running is for producing artifacts; reporting reads them.
    manifest.save(opts.root)?;

    if summary.succeeded == 0 {
        bail!("every run failed ({} attempted) — nothing was recorded", summary.failed);
    }
    Ok((manifest, summary))
}
