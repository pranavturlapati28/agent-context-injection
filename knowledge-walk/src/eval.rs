//! The walk, as something `knowledge-eval` can evaluate.
//!
//! This is the entire walk-specific half of the harness: one `impl
//! Evaluable` block. Everything about running cases, indexing artifacts,
//! aggregating and rendering lives in `knowledge-eval` and knows nothing
//! about any of the below.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use knowledge_core::notebook::{Anchors, Budget, Spent};
use knowledge_core::{Actor, DoneReason, Knowledge, Notebook, TraceEvent};
use knowledge_eval::table::{Cell, MISSING, Table};
use knowledge_eval::Evaluable;
use serde::{Deserialize, Serialize};

use crate::commands::walk::walk_with;
use crate::retriever::{Retriever, WholeStore};
use crate::llm::{HttpJudge, env_for};
use crate::observer::WalkObserver;

/// One task and what a good walk of it should have opened.
#[derive(Debug, Clone, Deserialize)]
pub struct WalkCase {
    pub id: String,
    pub task: String,
    /// The cues a correct answer depends on. Recall is measured against
    /// this and nothing else.
    #[serde(default)]
    pub expect: Vec<String>,
    /// Genuinely relevant, but not required. Opening these is credit, not
    /// obligation — they separate a walk that found enough from one that
    /// found everything.
    #[serde(default)]
    pub bonus: Vec<String>,
    /// Cues a well-aimed walk shouldn't have spent an open on.
    #[serde(default)]
    pub avoid: Vec<String>,
}

/// The knobs one run was made with. Recorded per run in the manifest, so a
/// later `sweep` can vary them within one label.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkConfig {
    pub budget: Budget,
    pub dive: bool,
    /// `None` means whatever the store was configured with at `init`.
    pub model: Option<String>,
    /// Where this run's starting points came from.
    ///
    /// Recorded rather than merely passed, because it is the one knob whose
    /// effect is invisible in the artifact: two runs of the same case under
    /// the same budget produce notebooks that look alike whether the judge
    /// chose from twenty candidates or four hundred. Without this in the
    /// manifest, `compare` can show that two labels differ and never say
    /// this was why.
    ///
    /// `#[serde(default)]` so manifests written before this existed still
    /// load — and read as `Agentic`, which is what they were.
    #[serde(default)]
    pub anchors: Anchors,
}

/// What one walk is worth measuring, all derived from `Notebook.trace` and
/// `Notebook.entries`.
#[derive(Debug, Clone)]
pub struct RunStats {
    /// Distinct cues actually read.
    pub opened: BTreeSet<String>,
    /// Distinct cues that produced at least one entry.
    pub contributed: BTreeSet<String>,
    /// Every score a cue received while it was a candidate, across every
    /// round. A cue scored three times in one walk has three entries here
    /// and none in `opened` — which is the shape the per-cue rollup exists
    /// to surface, and the reason this is a `Vec` rather than a count.
    ///
    /// Keyed only by cues the scorer named *back*. `TraceEvent::Scored`
    /// also records how many were put in front of it, but a cue it declined
    /// to score can't be identified from the trace, so it can't be
    /// attributed here.
    pub scores: BTreeMap<String, Vec<f32>>,
    pub spent: Spent,
    pub done: Option<DoneReason>,
    pub questions_answered: usize,
    pub questions_total: usize,
    pub precision: f32,
}

/// Reads one finished notebook into the numbers worth aggregating. Pure, so
/// every metric below is testable against a hand-built `Notebook` with no
/// store and no network.
pub fn stats(nb: &Notebook) -> RunStats {
    let mut opened = BTreeSet::new();
    let mut scores: BTreeMap<String, Vec<f32>> = BTreeMap::new();

    for te in &nb.trace {
        match &te.event {
            TraceEvent::Opened { cue, .. } => {
                opened.insert(cue.clone());
            }
            TraceEvent::Scored { candidates, .. } => {
                for c in candidates {
                    scores.entry(c.cue.clone()).or_default().push(c.score);
                }
            }
            _ => {}
        }
    }

    // Distinct `entries[].cue_id`, with no filter on `Origin`. A dive
    // entry is `Origin::GroundTruth` and carries the id of the cue being
    // read, so a cue whose only contribution came through a dive did
    // contribute — counting `Proposition` alone would score exactly the
    // runs that used their descents best as the ones that wasted opens.
    let contributed: BTreeSet<String> =
        nb.entries.iter().map(|e| e.cue_id.clone()).collect();

    let done = nb.trace.iter().rev().find_map(|te| match &te.event {
        TraceEvent::Done { reason } => Some(*reason),
        _ => None,
    });

    RunStats {
        opened,
        contributed,
        scores,
        spent: nb.spent,
        done,
        questions_answered: nb.questions.iter().filter(|q| q.answered).count(),
        questions_total: nb.questions.len(),
        // The same distinct-contributing over distinct-opened the notebook
        // already computes for the walk view. Reused rather than restated
        // so the eval and the walk's own summary can't disagree.
        precision: nb.open_precision(),
    }
}

/// One cue's behaviour across every run of a case.
#[derive(Debug, Clone)]
pub struct CueRollup {
    pub cue: String,
    /// Where this cue sits in the case's expectations.
    pub role: CueRole,
    /// How many runs opened it.
    pub times_opened: usize,
    /// How many runs it produced at least one entry in.
    pub times_contributed: usize,
    /// How many times it was scored as a candidate — counted per offer,
    /// not per run, since a cue can lose the beam in every round of every
    /// run and the number of times that happened is the measurement.
    pub times_offered: usize,
    pub median_score: Option<f32>,
    /// Offered to the scorer at least once and never once opened.
    ///
    /// The diagnostic this whole table exists for. A cue that is relevant
    /// and keeps losing the beam is invisible in recall — recall says the
    /// walk didn't find it, and stops there. This says it was *reached*,
    /// weighed, and rejected, every time, which points at the scorer
    /// rather than at the graph.
    pub never_opened: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CueRole {
    Expect,
    Bonus,
    Avoid,
    Unlisted,
}

impl CueRole {
    fn label(self) -> &'static str {
        match self {
            CueRole::Expect => "expect",
            CueRole::Bonus => "bonus",
            CueRole::Avoid => "avoid",
            CueRole::Unlisted => "—",
        }
    }
}

/// One case's runs, aggregated.
#[derive(Debug, Clone)]
pub struct WalkReport {
    pub case_id: String,
    pub runs: usize,
    /// Mean fraction of `expect` opened per run.
    pub recall: f32,
    /// Runs that opened *every* cue in `expect`.
    ///
    /// Deliberately not derivable from `recall`: a config that finds
    /// everything two runs in three is worse than a slightly weaker one
    /// that finds most of it every time, and a mean hides exactly that
    /// difference.
    pub consistency: usize,
    pub mean_precision: f32,
    pub avoid_hits: usize,
    pub bonus_hits: usize,
    pub mean_opens: f32,
    pub mean_llm_calls: f32,
    /// Mean fraction of the walk's own questions it answered.
    pub mean_answered: f32,
    pub cues: Vec<CueRollup>,
}

fn mean(xs: impl IntoIterator<Item = f32>) -> f32 {
    let xs: Vec<f32> = xs.into_iter().collect();
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f32>() / xs.len() as f32
}

fn median(mut xs: Vec<f32>) -> Option<f32> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = xs.len() / 2;
    Some(if xs.len().is_multiple_of(2) { (xs[mid - 1] + xs[mid]) / 2.0 } else { xs[mid] })
}

/// Fraction of `wanted` present in `opened`.
///
/// An empty `wanted` is 1.0, not a division by zero. A case that asserts
/// the store has nothing to say about a task is passed by a walk that
/// finds nothing, and that reading has to be the deliberate one — the
/// alternative is a NaN propagating silently through every mean it lands in.
fn fraction_found(wanted: &[String], opened: &BTreeSet<String>) -> f32 {
    if wanted.is_empty() {
        return 1.0;
    }
    let hit = wanted.iter().filter(|id| opened.contains(*id)).count();
    hit as f32 / wanted.len() as f32
}

pub fn rollup(case: &WalkCase, runs: &[RunStats]) -> WalkReport {
    let recall = mean(runs.iter().map(|r| fraction_found(&case.expect, &r.opened)));
    let consistency = runs
        .iter()
        .filter(|r| case.expect.iter().all(|id| r.opened.contains(id)))
        .count();

    let count_hits = |wanted: &[String]| -> usize {
        runs.iter()
            .map(|r| wanted.iter().filter(|id| r.opened.contains(*id)).count())
            .sum()
    };

    // Every cue this case ever touched, from either side of the beam.
    let mut ids: BTreeSet<String> = BTreeSet::new();
    for r in runs {
        ids.extend(r.opened.iter().cloned());
        ids.extend(r.scores.keys().cloned());
    }
    // Every listed cue appears even if no run ever reached it. An expected
    // cue that was never so much as offered is a fact about the graph, and
    // an `avoid` cue that stopped being opened is the improvement you were
    // looking for — both vanish from the table if only touched cues are
    // listed, and a row missing from one side of a `compare` reads as an
    // absent measurement rather than as a zero.
    ids.extend(case.expect.iter().cloned());
    ids.extend(case.bonus.iter().cloned());
    ids.extend(case.avoid.iter().cloned());

    let role_of = |id: &str| {
        if case.expect.iter().any(|x| x == id) {
            CueRole::Expect
        } else if case.bonus.iter().any(|x| x == id) {
            CueRole::Bonus
        } else if case.avoid.iter().any(|x| x == id) {
            CueRole::Avoid
        } else {
            CueRole::Unlisted
        }
    };

    let mut cues: Vec<CueRollup> = ids
        .into_iter()
        .map(|cue| {
            let times_opened = runs.iter().filter(|r| r.opened.contains(&cue)).count();
            let all_scores: Vec<f32> =
                runs.iter().filter_map(|r| r.scores.get(&cue)).flatten().copied().collect();
            let times_offered = all_scores.len();
            CueRollup {
                role: role_of(&cue),
                times_opened,
                times_contributed: runs.iter().filter(|r| r.contributed.contains(&cue)).count(),
                times_offered,
                median_score: median(all_scores),
                never_opened: times_offered > 0 && times_opened == 0,
                cue,
            }
        })
        .collect();

    // The diagnostic first: cues that were reached and rejected every time,
    // then the ones that were opened most. Sorting the answer to the top
    // beats making someone scan for it.
    cues.sort_by(|a, b| {
        b.never_opened
            .cmp(&a.never_opened)
            .then(b.times_opened.cmp(&a.times_opened))
            .then(a.cue.cmp(&b.cue))
    });

    WalkReport {
        case_id: case.id.clone(),
        runs: runs.len(),
        recall,
        consistency,
        // `open_precision` is 0.0 for a walk that opened nothing, so a run
        // that correctly found nothing drags this mean down. Left as-is
        // because the walk's own summary reports precision the same way,
        // and two numbers for one name would be worse than one number with
        // a known edge.
        //
        // The edge, stated plainly so it isn't rediscovered as a bug: a run
        // that opened nothing and a run that opened five cues and got
        // nothing from any of them both score 0.00, and those are opposite
        // failures — one aimed at nothing, the other aimed badly. If empty
        // walks turn out to be common in practice, the fix is a separate
        // count of them rather than folding them into this mean. Not worth
        // doing preemptively.
        mean_precision: mean(runs.iter().map(|r| r.precision)),
        avoid_hits: count_hits(&case.avoid),
        bonus_hits: count_hits(&case.bonus),
        mean_opens: mean(runs.iter().map(|r| r.spent.opens as f32)),
        mean_llm_calls: mean(runs.iter().map(|r| r.spent.llm_calls as f32)),
        mean_answered: mean(runs.iter().map(|r| {
            if r.questions_total == 0 {
                1.0
            } else {
                r.questions_answered as f32 / r.questions_total as f32
            }
        })),
        cues,
    }
}

/// The per-case summary: one row per case.
pub fn case_table(reports: &[WalkReport]) -> Table {
    Table {
        title: "Cases".to_string(),
        headers: [
            "case", "runs", "recall", "consistent", "precision", "avoid", "bonus", "opens",
            "llm", "answered",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
        rows: reports
            .iter()
            .map(|r| {
                vec![
                    Cell::text(&r.case_id),
                    Cell::Int(r.runs as i64),
                    Cell::Num(r.recall as f64),
                    Cell::Int(r.consistency as i64),
                    Cell::Num(r.mean_precision as f64),
                    Cell::Int(r.avoid_hits as i64),
                    Cell::Int(r.bonus_hits as i64),
                    Cell::Num(r.mean_opens as f64),
                    Cell::Num(r.mean_llm_calls as f64),
                    Cell::Num(r.mean_answered as f64),
                ]
            })
            .collect(),
    }
}

/// The per-cue diagnostic, across every case.
///
/// Keyed `case/cue` rather than `cue`: the same cue can appear under two
/// cases with different roles, and `compare` matches rows on the first
/// column — a bare cue id would collide and diff two unrelated rows
/// against each other.
pub fn cue_table(reports: &[WalkReport]) -> Table {
    Table {
        title: "Cues".to_string(),
        headers: ["cue", "role", "opened", "contributed", "offered", "median", "lost"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        rows: reports
            .iter()
            .flat_map(|r| {
                r.cues.iter().map(move |c| {
                    vec![
                        Cell::text(format!("{}/{}", r.case_id, c.cue)),
                        Cell::text(c.role.label()),
                        Cell::Int(c.times_opened as i64),
                        Cell::Int(c.times_contributed as i64),
                        Cell::Int(c.times_offered as i64),
                        match c.median_score {
                            Some(m) => Cell::Num(m as f64),
                            None => Cell::text(MISSING),
                        },
                        // "no" rather than an empty cell: `compare` renders
                        // a change as `a → b`, and an empty second half
                        // reads as a truncated cell rather than as a cue
                        // that stopped losing the beam.
                        Cell::text(if c.never_opened { "yes" } else { "no" }),
                    ]
                })
            })
            .collect(),
    }
}

/// The walk as an eval target.
///
/// Holds the judge and the observer for the whole eval, so nine runs share
/// one client rather than reconstructing one per case.
pub struct WalkTarget<'o, R: Retriever = WholeStore> {
    root: PathBuf,
    /// `None` for a target built only to read artifacts back.
    ///
    /// `report` and `compare` recompute their stats from saved traces and
    /// make no LLM call at all, so requiring a configured provider to run
    /// them would mean a store you can't get an API key for is a store
    /// whose finished evals you can't read.
    judge: Option<HttpJudge>,
    /// Makes a display for each run as it starts.
    ///
    /// A factory rather than one observer, because runs overlap. A single
    /// shared observer receives `phase_start` from three walks at once with
    /// nothing to say which is which — the events are interleaved before
    /// anything downstream can separate them again. Handing each run its
    /// own means the routing happens where the information still exists.
    ///
    /// `Evaluable` knows nothing about this: the harness calls `run_case`,
    /// and where its progress goes is entirely this target's business.
    observers: &'o dyn RunDisplay,
    /// Supplies the shortlist when a case runs with `Anchors::Ml`.
    ///
    /// `None` for a target built without one, in which case `Ml` is an
    /// error rather than a silent fall back to the whole store — the same
    /// bargain `judge` makes above. A run that quietly measured the wrong
    /// arm would poison the comparison it was made for.
    retriever: Option<R>,
}

/// Supplies one `WalkObserver` per run, for a caller running several at
/// once. The observer is dropped when the run ends, which is the signal to
/// release whatever it was drawing into.
pub trait RunDisplay {
    fn observer_for(&self, case_id: &str) -> Box<dyn WalkObserver + '_>;
}

/// Watching nothing, per run.
impl RunDisplay for () {
    fn observer_for(&self, _case_id: &str) -> Box<dyn WalkObserver + '_> {
        Box::new(())
    }
}

impl<'o> WalkTarget<'o, WholeStore> {
    /// A target that can run walks, reporting each into its own display.
    ///
    /// Anchors on the whole store; `WalkConfig::anchors` set to `Ml` will
    /// be refused. Use `running_with` to supply a retriever.
    pub fn running(
        root: impl AsRef<Path>,
        judge: HttpJudge,
        observers: &'o dyn RunDisplay,
    ) -> Self {
        Self { root: root.as_ref().to_path_buf(), judge: Some(judge), observers, retriever: None }
    }

    /// A target that can only read back what earlier runs produced.
    pub fn reporting(root: impl AsRef<Path>) -> WalkTarget<'static, WholeStore> {
        WalkTarget {
            root: root.as_ref().to_path_buf(),
            judge: None,
            observers: &(),
            retriever: None,
        }
    }
}

impl<'o, R: Retriever> WalkTarget<'o, R> {
    /// A target that can run either arm.
    ///
    /// `retriever` is an `Option` rather than a second constructor per mode
    /// so one target can serve a mixed set of cases — and so a sweep that
    /// varies `anchors` across a single label is a config change rather
    /// than a rebuild.
    pub fn running_with(
        root: impl AsRef<Path>,
        judge: HttpJudge,
        observers: &'o dyn RunDisplay,
        retriever: Option<R>,
    ) -> Self {
        Self { root: root.as_ref().to_path_buf(), judge: Some(judge), observers, retriever }
    }

    fn open(&self) -> Result<Knowledge> {
        Knowledge::open(&self.root, Actor::Walker)
            .with_context(|| format!("opening the store at {}", self.root.display()))
    }
}

impl<R: Retriever> Evaluable for WalkTarget<'_, R> {
    type Case = WalkCase;
    type Config = WalkConfig;
    type RunStats = RunStats;
    type Report = WalkReport;

    fn name() -> &'static str {
        "walk"
    }

    fn case_id(case: &Self::Case) -> &str {
        &case.id
    }

    async fn run_case(
        &self,
        case: &Self::Case,
        cfg: &Self::Config,
    ) -> Result<(Self::RunStats, String)> {
        let knowledge = self.open()?;
        let model = match &cfg.model {
            Some(model) => model.clone(),
            None => knowledge
                .provider_config()?
                .and_then(|c| c.model)
                .unwrap_or_default(),
        };
        let env = env_for(&knowledge.list_cues()?, model);

        let judge = self.judge.as_ref().context(
            "this eval target was built for reporting only and can't run walks",
        )?;
        // Held for exactly the walk: dropped on the way out of this
        // function, success or failure, which is what frees the block it
        // was drawing into for the next run.
        let observer = self.observers.observer_for(&case.id);
        // The two arms differ only in which retriever is handed over, but
        // they are different types, so this cannot collapse into one call
        // without boxing a future that nothing else needs boxed.
        let nb = match cfg.anchors {
            Anchors::Agentic => {
                walk_with(
                    &self.root,
                    case.task.clone(),
                    cfg.budget,
                    judge,
                    env,
                    cfg.dive,
                    &WholeStore,
                    &observer.as_ref(),
                )
                .await
            }
            Anchors::Ml => {
                let retriever = self.retriever.as_ref().context(
                    "this eval target was built without a retriever and can't run \
                     --anchors ml",
                )?;
                walk_with(
                    &self.root,
                    case.task.clone(),
                    cfg.budget,
                    judge,
                    env,
                    cfg.dive,
                    retriever,
                    &observer.as_ref(),
                )
                .await
            }
        }
        .with_context(|| format!("walking case {:?}", case.id))?;

        // The artifact the manifest will index. Saved through the same path
        // `knowledge walk` uses, into the same `traces/` directory — an
        // eval run leaves traces indistinguishable from hand-run ones,
        // which is what lets `stats_for` re-read them later.
        knowledge.save_trace(&nb)?;
        Ok((stats(&nb), nb.walk_id))
    }

    fn stats_for(&self, artifact_id: &str) -> Result<Self::RunStats> {
        let nb = self
            .open()?
            .load_trace(artifact_id)
            .with_context(|| format!("loading trace {artifact_id}"))?;
        Ok(stats(&nb))
    }

    fn rollup(case: &Self::Case, runs: &[Self::RunStats]) -> Self::Report {
        rollup(case, runs)
    }

    fn tables(reports: &[Self::Report]) -> Vec<Table> {
        vec![case_table(reports), cue_table(reports)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use knowledge_core::notebook::{Candidate, Env, Question};
    use knowledge_core::{EdgeType, Entry, Origin};

    fn env() -> Env {
        Env {
            model: "test".to_string(),
            prompt_version: "test".to_string(),
            store_cue_count: 0,
            store_index_hash: "hash".to_string(),
        }
    }

    fn budget() -> Budget {
        Budget {
            max_rounds: 6,
            beam_width: 2,
            max_opens: 6,
            max_descents: 2,
            min_rounds: 2,
            require_progress: true,
            anchor_candidates: 25,
            anchor_min_similarity: None,
        }
    }

    /// A notebook with `questions` unanswered questions and nothing in it.
    /// Every fixture below builds on this by hand, so no test needs a
    /// store, a judge, or a network.
    fn nb(questions: usize) -> Notebook {
        let questions = (0..questions)
            .map(|i| Question { text: format!("q{i}"), answered: false, current_state: false })
            .collect();
        Notebook::new("task".to_string(), questions, env(), budget())
    }

    fn open(nb: &mut Notebook, cue: &str) {
        nb.record(TraceEvent::Opened {
            cue: cue.to_string(),
            round: 1,
            kept: 0,
            questions_hit: vec![],
        });
        nb.spent.opens += 1;
    }

    fn score(nb: &mut Notebook, round: usize, candidates: &[(&str, f32)]) {
        nb.record(TraceEvent::Scored {
            round,
            offered: candidates.len(),
            candidates: candidates
                .iter()
                .map(|(cue, s)| Candidate {
                    cue: cue.to_string(),
                    from: "n000".to_string(),
                    via: EdgeType::Related,
                    relevance: *s,
                    reach: 0.0,
                    score: *s,
                    why: String::new(),
                })
                .collect(),
            taken: vec![],
        });
    }

    fn contribute(nb: &mut Notebook, cue: &str, from: Origin) {
        nb.absorb([Entry {
            question_idx: 0,
            cue_id: cue.to_string(),
            text: format!("a finding from {cue}"),
            from,
            stale: false,
        }]);
    }

    fn case(expect: &[&str], bonus: &[&str], avoid: &[&str]) -> WalkCase {
        WalkCase {
            id: "clicks".to_string(),
            task: "why are click counts lower than expected".to_string(),
            expect: expect.iter().map(|s| s.to_string()).collect(),
            bonus: bonus.iter().map(|s| s.to_string()).collect(),
            avoid: avoid.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn find<'a>(report: &'a WalkReport, cue: &str) -> &'a CueRollup {
        report.cues.iter().find(|c| c.cue == cue).expect("cue is in the rollup")
    }

    #[test]
    fn a_cue_opened_that_contributes_nothing_is_opened_but_not_contributing() {
        let mut n = nb(1);
        open(&mut n, "n001");
        open(&mut n, "n002");
        contribute(&mut n, "n001", Origin::Proposition { ctx: 0, src: 0 });

        let s = stats(&n);
        assert_eq!(s.opened.len(), 2);
        assert_eq!(s.contributed.iter().cloned().collect::<Vec<_>>(), vec!["n001"]);
        assert!((s.precision - 0.5).abs() < f32::EPSILON, "{}", s.precision);
    }

    #[test]
    fn a_cue_whose_only_contribution_is_ground_truth_still_contributed() {
        // The dive case. Counting `Origin::Proposition` alone would call
        // this cue a wasted open, and would score the runs that used their
        // descents best as the least precise.
        let mut n = nb(1);
        open(&mut n, "n001");
        contribute(&mut n, "n001", Origin::GroundTruth { ctx: 0, src: 0 });

        let s = stats(&n);
        assert!(s.contributed.contains("n001"));
        assert!((s.precision - 1.0).abs() < f32::EPSILON, "{}", s.precision);
    }

    #[test]
    fn a_cue_offered_three_times_and_never_taken_is_flagged_and_sorted_first() {
        let mut n = nb(1);
        open(&mut n, "n001");
        contribute(&mut n, "n001", Origin::Proposition { ctx: 0, src: 0 });
        // Reached and weighed in three rounds, never opened in any of them.
        score(&mut n, 1, &[("n005", 0.2), ("n001", 0.9)]);
        score(&mut n, 2, &[("n005", 0.3)]);
        score(&mut n, 3, &[("n005", 0.4)]);

        let report = rollup(&case(&["n001"], &[], &[]), &[stats(&n)]);
        let lost = find(&report, "n005");
        assert!(lost.never_opened, "offered and never opened");
        assert_eq!(lost.times_offered, 3, "counted per offer, not per run");
        assert_eq!(lost.times_opened, 0);
        assert_eq!(lost.median_score, Some(0.3));
        assert_eq!(report.cues[0].cue, "n005", "the diagnostic sorts to the top");

        // A cue that was offered and then opened is not flagged.
        assert!(!find(&report, "n001").never_opened);
    }

    #[test]
    fn a_cue_never_offered_is_not_flagged_as_losing_the_beam() {
        // Absent from the graph's reach entirely — a different problem from
        // losing the beam, and it must not read as the same one.
        let mut n = nb(1);
        open(&mut n, "n001");

        let report = rollup(&case(&["n001", "n099"], &[], &[]), &[stats(&n)]);
        let never_reached = find(&report, "n099");
        assert!(!never_reached.never_opened);
        assert_eq!(never_reached.times_offered, 0);
        assert_eq!(never_reached.median_score, None);
    }

    #[test]
    fn an_empty_expect_is_full_recall_rather_than_a_divide_by_zero() {
        let mut n = nb(1);
        open(&mut n, "n001");

        let report = rollup(&case(&[], &[], &[]), &[stats(&n)]);
        assert_eq!(report.recall, 1.0, "a task the store can't answer passes by finding nothing");
        assert!(!report.recall.is_nan());
        assert_eq!(report.consistency, 1, "vacuously, every run opened all zero of them");
    }

    #[test]
    fn consistency_is_not_recoverable_from_recall() {
        // Two runs finding half each, versus both runs finding all of it
        // half the time — same mean recall, opposite reliability.
        let mut a = nb(1);
        open(&mut a, "n001");
        let mut b = nb(1);
        open(&mut b, "n002");
        let flaky = rollup(&case(&["n001", "n002"], &[], &[]), &[stats(&a), stats(&b)]);

        let mut c = nb(1);
        open(&mut c, "n001");
        open(&mut c, "n002");
        let d = nb(1);
        let reliable = rollup(&case(&["n001", "n002"], &[], &[]), &[stats(&c), stats(&d)]);

        assert_eq!(flaky.recall, reliable.recall, "0.5 either way");
        assert_eq!(flaky.consistency, 0, "neither run opened both");
        assert_eq!(reliable.consistency, 1, "one run opened both");
    }

    #[test]
    fn avoid_and_bonus_hits_total_across_runs() {
        let mut a = nb(1);
        open(&mut a, "n003");
        open(&mut a, "n022");
        let mut b = nb(1);
        open(&mut b, "n003");

        let report =
            rollup(&case(&[], &["n022", "n023"], &["n003", "n006"]), &[stats(&a), stats(&b)]);
        assert_eq!(report.avoid_hits, 2, "n003 opened in both runs");
        assert_eq!(report.bonus_hits, 1, "n022 in one run, n023 never");
    }

    #[test]
    fn a_median_over_an_even_number_of_scores_is_the_midpoint() {
        let mut n = nb(1);
        score(&mut n, 1, &[("n005", 0.2)]);
        score(&mut n, 2, &[("n005", 0.6)]);

        let report = rollup(&case(&[], &[], &[]), &[stats(&n)]);
        assert_eq!(find(&report, "n005").median_score, Some(0.4));
    }

    #[test]
    fn questions_answered_is_read_off_the_notebook() {
        let mut n = nb(2);
        open(&mut n, "n001");
        contribute(&mut n, "n001", Origin::Proposition { ctx: 0, src: 0 });

        let s = stats(&n);
        assert_eq!((s.questions_answered, s.questions_total), (1, 2));
        let report = rollup(&case(&[], &[], &[]), &[s]);
        assert_eq!(report.mean_answered, 0.5);
    }

    #[test]
    fn the_done_reason_is_the_last_one_recorded() {
        let mut n = nb(1);
        assert_eq!(stats(&n).done, None, "a walk with no Done event has no reason");
        n.record(TraceEvent::Done { reason: DoneReason::Answered });
        assert_eq!(stats(&n).done, Some(DoneReason::Answered));
    }

    /// The fixture both snapshots render: two cases, three runs each, with
    /// one cue that keeps losing the beam.
    fn reports() -> Vec<WalkReport> {
        let clicks = {
            let runs: Vec<RunStats> = (0..3)
                .map(|i| {
                    let mut n = nb(2);
                    open(&mut n, "n017");
                    contribute(&mut n, "n017", Origin::Proposition { ctx: 0, src: 0 });
                    open(&mut n, "n018");
                    contribute(&mut n, "n018", Origin::GroundTruth { ctx: 0, src: 0 });
                    // Opened, contributed nothing.
                    open(&mut n, "n003");
                    // Expected, reached every round, never taken.
                    score(&mut n, 1, &[("n020", 0.3), ("n018", 0.8)]);
                    score(&mut n, 2, &[("n020", 0.35)]);
                    if i == 0 {
                        open(&mut n, "n021");
                        contribute(&mut n, "n021", Origin::Proposition { ctx: 0, src: 0 });
                    }
                    n.spent.llm_calls = 7;
                    n.record(TraceEvent::Done { reason: DoneReason::Answered });
                    stats(&n)
                })
                .collect();
            rollup(
                &WalkCase {
                    id: "clicks".to_string(),
                    task: "why are click counts lower than expected".to_string(),
                    expect: ["n017", "n018", "n020", "n021"]
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                    bonus: vec!["n022".to_string()],
                    avoid: ["n003", "n006"].iter().map(|s| s.to_string()).collect(),
                },
                &runs,
            )
        };

        let empty = {
            let mut n = nb(1);
            n.spent.llm_calls = 3;
            n.record(TraceEvent::Done { reason: DoneReason::NoGain });
            rollup(
                &WalkCase {
                    id: "unanswerable".to_string(),
                    task: "something the store has nothing on".to_string(),
                    expect: vec![],
                    bonus: vec![],
                    avoid: vec![],
                },
                &[stats(&n)],
            )
        };

        vec![clicks, empty]
    }

    /// Guards the widths the CLI picks a layout on. `display::layout_for`
    /// compares these against the terminal, capped at `MAX_WIDTH` (100), so
    /// a column added here can silently push a view into list form for
    /// everyone. If this fails, that's the decision being made — take it
    /// deliberately.
    #[test]
    fn the_report_tables_fit_a_standard_terminal_and_compare_does_not() {
        let r = reports();
        assert!(case_table(&r).natural_width() <= 100, "{}", case_table(&r).natural_width());
        assert!(cue_table(&r).natural_width() <= 100, "{}", cue_table(&r).natural_width());

        // `compare` folds two labels and a delta into every numeric cell,
        // which roughly doubles the summary table. It renders as a list and
        // there is no width at which it wouldn't, since `MAX_WIDTH` caps
        // what the renderer is ever given.
        let mut moved = r.clone();
        for rep in &mut moved {
            rep.recall += 0.42;
            rep.mean_precision += 0.39;
            rep.mean_opens += 1.0;
            rep.mean_llm_calls += 1.33;
            rep.consistency += 2;
        }
        let compared = knowledge_eval::modes::compare::diff(
            &[case_table(&r)],
            &[case_table(&moved)],
            "baseline",
            "score-fix-v2",
            &(),
        );
        assert!(compared[0].natural_width() > 100, "{}", compared[0].natural_width());
    }

    #[test]
    fn case_table_snapshot() {
        insta::assert_snapshot!(knowledge_eval::table::render(&case_table(&reports()), knowledge_eval::table::Layout::Table));
    }

    #[test]
    fn cue_table_snapshot() {
        insta::assert_snapshot!(knowledge_eval::table::render(&cue_table(&reports()), knowledge_eval::table::Layout::Table));
    }

    #[test]
    fn a_case_file_parses() {
        let cases: Vec<WalkCase> = serde_json::from_str(
            r#"[{ "id": "clicks",
                  "task": "why are click counts lower than expected",
                  "expect": ["n017","n018","n020","n021"],
                  "bonus":  ["n022","n023"],
                  "avoid":  ["n003","n006","n007"] }]"#,
        )
        .unwrap();
        assert_eq!(cases[0].id, "clicks");
        assert_eq!(cases[0].expect.len(), 4);
    }

    #[test]
    fn expect_bonus_and_avoid_are_all_optional() {
        let cases: Vec<WalkCase> =
            serde_json::from_str(r#"[{ "id": "bare", "task": "t" }]"#).unwrap();
        assert!(cases[0].expect.is_empty() && cases[0].bonus.is_empty());
    }
}

