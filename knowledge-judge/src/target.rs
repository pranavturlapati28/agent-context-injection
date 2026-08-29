//! The judge as something `knowledge-eval` can run.
//!
//! Three collaborators, all traits: a [`Coder`] that writes code, a
//! [`Reviewer`] that rates and ranks patches without being told where they
//! came from, and a [`Rubric`] that scores a notebook. Traits for the same
//! reason [`knowledge_walk::judge::Judge`] is one — the interesting logic is
//! what this file does *around* the answers (a patch that touches nothing, a
//! review that fails, a rank naming a patch that wasn't offered), and that
//! is only testable if none of it needs a network or a checkout.
//!
//! What is *not* here: walking, poisoning, and building the four contexts.
//! Those happen once per task before the grid starts and arrive as
//! [`TaskContext`]. Doing them here would mean four arms of one task racing
//! to produce the same notebook, and a walk failure surfacing halfway
//! through a grid instead of before it.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use anyhow::{Context as _, Result, bail};
use futures_util::StreamExt as _;
use knowledge_eval::table::Table;
use knowledge_eval::{Evaluable, Manifest};
use knowledge_walk::eval::WalkConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::arm::{Arm, JudgeType};
use crate::case::{JudgeCase, Slot};
use crate::report::{CodingRun, JudgeReport, ReviewRun, RunStats};
use crate::store::{Artifact, JudgeStore};

/// One coding agent run.
#[derive(Debug, Clone)]
pub struct CodingRequest<'a> {
    pub case_id: &'a str,
    pub run_idx: usize,
    pub arm: Arm,
    /// Given to the agent *before* the task. Empty under [`Arm::NoData`].
    pub context: &'a str,
    /// The instruction. `JudgeCase::code_task`, never the walk's question.
    pub task: &'a str,
    /// The task's checks, run against the checkout once the agent is done
    /// and before it is destroyed. See [`crate::coder::verify_all`].
    pub verify: Option<&'a crate::coder::Verify>,
}

/// What one agent run cost.
///
/// Worth measuring per arm, not just per label: "does better context make
/// the agent cheaper" is half of what this eval is for, and an arm that
/// flails without context burning several times the tokens is both a finding
/// and a confound. `None` when the agent didn't report it — absent rather
/// than zero, so an unreported run doesn't drag a mean toward the floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    /// Every token the call was billed for, cache included.
    ///
    /// Cache tokens are the whole number for a harness like Claude Code: a
    /// trivial call reports `input_tokens: 2` beside a `cache_read` of
    /// 14,681, so counting the plain fields alone under-reports by four
    /// orders of magnitude — and 6 is a plausible enough number that nobody
    /// would notice.
    pub tokens: u64,
    /// What the harness says it cost, when it says.
    ///
    /// Preferred over tokens wherever it exists. It is unambiguous across
    /// models, and it already prices cache reads differently from fresh
    /// input, which a token count cannot.
    #[serde(default)]
    pub cost_usd: Option<f64>,
}

/// What one coding run produced.
#[derive(Debug, Clone, Default)]
pub struct CodingOutcome {
    /// A unified diff against the checkout the agent started from. Empty is
    /// legal and meaningful: the agent did nothing.
    pub diff: String,
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    /// What the agent spent, when it says so.
    pub usage: Option<Usage>,
    /// The agent's own account of what it did. See [`crate::coder::parse_note`].
    pub note: Option<String>,
    /// Every check the task defines, and what each said.
    pub checks: Vec<crate::coder::CheckResult>,
}

/// Runs a coding agent against a task, in isolation.
///
/// The implementation owns the checkout, the sandbox, and the cleanup. This
/// trait deliberately says nothing about any of it: whether that is a
/// worktree, a clone, or a container is not something the grid needs to
/// know, and pinning it here would make the isolation strategy a breaking
/// change rather than a swap.
#[allow(async_fn_in_trait)]
pub trait Coder {
    async fn run(&self, req: &CodingRequest<'_>) -> Result<CodingOutcome>;
}

/// One patch's blind review.
#[derive(Debug, Clone)]
pub struct Rating {
    /// 0-10.
    pub rating: f32,
    /// One line on what the patch does.
    pub summary: String,
}

/// Rates and ranks patches with no idea which arm produced them.
///
/// Blind only in the sense that nothing *labels* the patch. A poisoned-arm
/// patch will still read as contradicting the codebase around it, and that
/// is the signal, not a leak — but it does mean a rating conflates quality
/// with consistency, which is worth remembering when reading one.
#[allow(async_fn_in_trait)]

// ── comparative judging ─────────────────────────────────────────────────

/// One block handed to the ranker: the same task, one patch per arm.
///
/// Blocked by run index rather than pooled, so every comparison contains one
/// of each arm. That is what makes the ordering a statement about *arms*
/// rather than about which patches happened to land together — and it is why
/// twenty patches never go into one call again.
#[derive(Debug, Clone)]
pub struct CompareRequest<'a> {
    /// What the agents were asked to build.
    pub task: &'a str,
    /// What a complete, successful patch looks like. See
    /// [`crate::case::JudgeTask::criteria`].
    pub criteria: &'a [String],
    /// Neutrally labelled diffs, already shuffled. The label is what comes
    /// back; nothing in it says which arm wrote it.
    pub patches: &'a [(String, String)],
}

/// Neutral labels, in order: A, B, C, …
pub fn label_for(position: usize) -> String {
    // Beyond Z it wraps to AA, which no block will ever reach — a block is
    // one patch per arm.
    let mut n = position;
    let mut out = String::new();
    loop {
        out.insert(0, (b'A' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    out
}

/// How much three independent judgings of one block agreed.
///
/// The fraction of ordered pairs on which all three put the same patch
/// first. Six pairs for a four-arm block; 1.0 means the three orderings are
/// identical, 0.0 that no pair was ordered the same way by all of them.
///
/// Reported rather than averaged into the result, because an instrument that
/// contradicts itself should not get a vote that run — see
/// [`AGREEMENT_FLOOR`].
pub fn agreement(orderings: &[Vec<String>]) -> f32 {
    let Some(first) = orderings.first() else { return 0.0 };
    if orderings.len() < 2 || first.len() < 2 {
        return 0.0;
    }
    let position = |ordering: &Vec<String>, id: &str| -> Option<usize> {
        ordering.iter().position(|x| x == id)
    };

    let (mut agreed, mut total) = (0usize, 0usize);
    for (i, a) in first.iter().enumerate() {
        for b in first.iter().skip(i + 1) {
            total += 1;
            // Every judging has to place both, and place them the same way.
            let consistent = orderings.iter().all(|o| {
                match (position(o, a), position(o, b)) {
                    (Some(x), Some(y)) => x < y,
                    _ => false,
                }
            });
            if consistent {
                agreed += 1;
            }
        }
    }
    if total == 0 { 0.0 } else { agreed as f32 / total as f32 }
}

/// Below this, a block's ordering is reported as unreliable rather than as a
/// number.
///
/// Half the pairs. An instrument that flips more than half its comparisons
/// between identical runs is not measuring the patches, and averaging its
/// output into a column would launder that into a result.
pub const AGREEMENT_FLOOR: f32 = 0.5;

/// Consensus position per patch: the median of its positions across the
/// judgings, 1-based.
///
/// Median rather than mean, so one judging that puts a patch last cannot
/// drag it down when the other two agree it was first.
pub fn consensus(orderings: &[Vec<String>], ids: &[String]) -> Vec<(String, f32)> {
    ids.iter()
        .map(|id| {
            let mut seen: Vec<f32> = orderings
                .iter()
                .filter_map(|o| o.iter().position(|x| x == id))
                .map(|p| p as f32 + 1.0)
                .collect();
            seen.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = if seen.is_empty() {
                0.0
            } else if seen.len().is_multiple_of(2) {
                (seen[seen.len() / 2 - 1] + seen[seen.len() / 2]) / 2.0
            } else {
                seen[seen.len() / 2]
            };
            (id.clone(), median)
        })
        .collect()
}

/// How many times each block is judged.
///
/// Three, for two reasons that need the same number: it is the smallest
/// count that can show *disagreement* rather than just difference, and each
/// judging shuffles independently, so position bias washes out across them.
pub const JUDGINGS: usize = 3;

pub trait Reviewer {
    /// Orders one block, best first, returning the labels it was given.
    ///
    /// Labels rather than indices so a partial or reordered answer can be
    /// checked against what was offered instead of silently reindexed.
    async fn compare(&self, req: &CompareRequest<'_>) -> Result<Vec<String>>;
}

/// One rubric pass over one notebook.
#[derive(Debug, Clone, Default)]
pub struct RubricVerdict {
    pub findings: usize,
    pub hedges: usize,
    pub caveats: usize,
    pub offtopic: usize,
    pub duplicates: usize,
    pub questions_answered: usize,
    pub questions_total: usize,
    pub missing: Vec<String>,
}

/// Scores a notebook against the configured rubric.
#[allow(async_fn_in_trait)]
pub trait Rubric {
    /// `cue_listing` is the full store index, which the rubric needs to name
    /// cues that bear on the question and never made it into the notebook.
    /// Without it the "missing" half of the verdict cannot be asked at all.
    async fn score(&self, notebook: &str, cue_listing: &str) -> Result<RubricVerdict>;
}

/// Everything one task's arms were built from, produced before the grid runs.
#[derive(Debug, Clone)]
pub struct TaskContext {
    /// The trace the notebook came from, so a run points back at the walk
    /// rather than only at a copy of its rendering.
    pub walk_id: String,
    /// The notebook as markdown — what the `walk` arm is handed.
    pub notebook: String,
    /// The inverted variant. Generated once per task and reused across every
    /// run of the poisoned arm, so those N runs measure agent variance alone
    /// and stay comparable to the other three arms.
    pub poisoned: String,
    /// Every cue in the store, as `render::cue_index` lists them.
    pub all_data: String,
}

impl TaskContext {
    /// What this arm puts in front of the agent.
    pub fn for_arm(&self, arm: Arm) -> &str {
        match arm {
            Arm::NoData => "",
            Arm::AllData => &self.all_data,
            Arm::Walk => &self.notebook,
            Arm::Poisoned => &self.poisoned,
        }
    }
}

/// The knobs one judge run was made with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeConfig {
    /// How the walk underneath every arm was run. Reused wholesale rather
    /// than restated so a judge label records the walk settings in exactly
    /// the form a walk label does, and the two remain comparable.
    pub walk: WalkConfig,
    pub judge_type: JudgeType,
    /// `None` means whatever the store was configured with.
    #[serde(default)]
    pub coder_model: Option<String>,
    #[serde(default)]
    pub reviewer_model: Option<String>,
}

/// What the manifest records this target as.
///
/// Public so a caller can check a label belongs to the judge *before*
/// walking anything — `Manifest::load` refuses a label another target wrote,
/// and that refusal is worth reaching in the first second rather than after
/// every task has been walked and poisoned.
pub const TARGET_NAME: &str = "judge";

/// The judge target.
pub struct JudgeTarget<'a, C: Coder, R: Reviewer, U: Rubric> {
    store: JudgeStore,
    /// By `task_id`. Empty for a target built only to read artifacts back.
    contexts: HashMap<String, TaskContext>,
    coder: Option<&'a C>,
    reviewer: Option<&'a R>,
    rubric: Option<&'a U>,
    /// Next free run slot per case — see [`Self::claim_run_idx`].
    claimed: Mutex<HashMap<String, usize>>,
}

impl<'a, C: Coder, R: Reviewer, U: Rubric> JudgeTarget<'a, C, R, U> {
    pub fn running(
        store: JudgeStore,
        contexts: HashMap<String, TaskContext>,
        coder: &'a C,
        reviewer: &'a R,
        rubric: &'a U,
    ) -> Self {
        Self {
            store,
            contexts,
            coder: Some(coder),
            reviewer: Some(reviewer),
            rubric: Some(rubric),
            claimed: Mutex::new(HashMap::new()),
        }
    }

    /// A target that can only read back what earlier runs produced.
    ///
    /// `report` and `compare` recompute from saved artifacts and make no
    /// call at all, so requiring a configured provider to read them would
    /// mean a finished eval you can't look at without an API key — the same
    /// bargain `WalkTarget::reporting` makes.
    pub fn reporting(store: JudgeStore) -> Self {
        Self {
            store,
            contexts: HashMap::new(),
            coder: None,
            reviewer: None,
            rubric: None,
            claimed: Mutex::new(HashMap::new()),
        }
    }

    pub fn store(&self) -> &JudgeStore {
        &self.store
    }

    fn context(&self, case: &JudgeCase) -> Result<&TaskContext> {
        self.contexts.get(&case.task_id).with_context(|| {
            format!(
                "no walk was prepared for task {:?} — every arm is defined against its \
                 notebook, so the walk has to finish before the grid starts",
                case.task_id
            )
        })
    }

    async fn run_coding(
        &self,
        case: &JudgeCase,
        arm: Arm,
        run_idx: usize,
    ) -> Result<(RunStats, String)> {
        let ctx = self.context(case)?;
        let coder = self
            .coder
            .context("this judge target was built for reporting only and can't run coding agents")?;
        let task = case.code_task.as_deref().with_context(|| {
            format!("case {:?} reached a coding arm with no code_task", case.id)
        })?;

        let outcome = coder
            .run(&CodingRequest {
                case_id: &case.id,
                run_idx,
                arm,
                context: ctx.for_arm(arm),
                task,
                verify: case.verify.as_ref(),
            })
            .await
            .with_context(|| format!("running the coding agent for {}", case.id))?;

        let patch_id = JudgeStore::artifact_id(&case.id, run_idx);
        self.store.save_patch(&patch_id, &outcome.diff)?;

        // No review here. Judging is its own phase, after every coding agent
        // has finished — see `judge_patches`. Reviewing inline would make a
        // light API call share a concurrency slot with a subprocess that
        // clones a repository and runs for minutes, and would put a broken
        // reviewer in a position to cost coding runs that already succeeded.
        let stats = RunStats::Coding(CodingRun {
            run_idx,
            patch_id: patch_id.clone(),
            position: None,
            agreement: None,
            summary: String::new(),
            files_changed: outcome.files_changed,
            insertions: outcome.insertions,
            deletions: outcome.deletions,
            usage: outcome.usage,
            note: outcome.note,
            checks: outcome.checks,
        });

        let artifact_id = self.persist(case, &stats, run_idx)?;
        Ok((stats, artifact_id))
    }

    async fn run_review(&self, case: &JudgeCase, run_idx: usize) -> Result<(RunStats, String)> {
        let ctx = self.context(case)?;
        let rubric = self
            .rubric
            .context("this judge target was built for reporting only and can't score notebooks")?;

        let verdict = rubric
            .score(&ctx.notebook, &ctx.all_data)
            .await
            .with_context(|| format!("scoring the notebook for {}", case.id))?;

        let stats = RunStats::Review(ReviewRun {
            run_idx,
            walk_id: ctx.walk_id.clone(),
            findings: verdict.findings,
            hedges: verdict.hedges,
            caveats: verdict.caveats,
            offtopic: verdict.offtopic,
            duplicates: verdict.duplicates,
            questions_answered: verdict.questions_answered,
            questions_total: verdict.questions_total,
            missing: verdict.missing,
        });

        let artifact_id = self.persist(case, &stats, run_idx)?;
        Ok((stats, artifact_id))
    }

    fn persist(&self, case: &JudgeCase, stats: &RunStats, run_idx: usize) -> Result<String> {
        self.store.save_artifact(
            &Artifact {
                case_id: case.id.clone(),
                task_id: case.task_id.clone(),
                slot: case.slot,
                stats: stats.clone(),
            },
            run_idx,
        )
    }

    /// Every coding patch of a label, with its diff, in a stable order.
    ///
    /// Read off the manifest rather than the store directory, so a patch
    /// belongs to this label's runs and not to whatever else was left lying
    /// in `patches/`.
    fn patches_of(&self, manifest: &Manifest) -> Vec<Reviewable> {
        let mut out = Vec::new();
        for run in &manifest.runs {
            let Ok(artifact) = self.store.load_artifact(&run.artifact_id) else { continue };
            let RunStats::Coding(coding) = &artifact.stats else { continue };
            // The instruction the agent was given, read back out of the case
            // the manifest stored. Absent for a case written before tasks
            // carried one, which reviews as it always did.
            let task = manifest
                .cases
                .get(&run.case_id)
                .and_then(|c| c.get("code_task"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            // An empty patch is never judged. There is nothing to rate, and
            // a reviewer handed an empty diff invents a number that then
            // averages in beside real ones as though it measured something.
            // The run is still recorded — "the agent did nothing" is a
            // result, and `empty_patches` counts it.
            if coding.files_changed == 0 {
                continue;
            }
            let Ok(diff) = self.store.load_patch(&coding.patch_id) else { continue };
            let criteria = manifest
                .cases
                .get(&run.case_id)
                .and_then(|c| c.get("criteria"))
                .and_then(|c| serde_json::from_value::<Vec<String>>(c.clone()).ok())
                .unwrap_or_default();
            out.push(Reviewable {
                artifact_id: run.artifact_id.clone(),
                task_id: artifact.task_id.clone(),
                run_idx: run.run_idx,
                task,
                criteria,
                diff,
            });
        }
        out
    }

    /// Rates and ranks every patch, after all the coding is done.
    ///
    /// A phase of its own rather than something folded into each run. Three
    /// reasons, in the order they bite:
    ///
    /// * A coding agent clones a repository and runs for minutes; a review
    ///   is one API call. Sharing a concurrency slot paces the cheap thing
    ///   at the speed of the expensive one.
    /// * A reviewer that is rate-limited or misconfigured costs nothing here
    ///   — the patches are on disk and this can simply be run again. Inline,
    ///   it would take coding runs down with it.
    /// * Re-judging a saved label with a different reviewer is *this
    ///   function*, not a special path. The expensive half never re-runs.
    ///
    /// Ranking is per task: two tasks are different work, and one ordering
    /// over both would rank a good patch for an easy task above a good patch
    /// for a hard one.
    pub async fn judge_patches<O: JudgeObserver>(
        &self,
        manifest: &Manifest,
        concurrency: usize,
        observer: &O,
    ) -> Result<Judged> {
        let reviewer = self
            .reviewer
            .context("this judge target was built without a reviewer")?;

        let mut patches = self.patches_of(manifest);
        // Shuffled before anything is shown to the reviewer. Patches are
        // collected arm by arm, so without this the reviewer would see four
        // no_data patches, then four all_data ones, and could infer the
        // grouping from position alone.
        shuffle_ids(&mut patches);

        let mut judged = Judged::default();
        observer.rating_started(patches.len());

        // Ordering is comparative and blocked, not derived from the
        // per-patch ratings.
        //
        // Two problems with the alternative, both measured. Absolute scoring
        // is unstable — the same patch came back 8.5 and 2.0 on separate
        // runs — and a score given in isolation answers "is this good" when
        // the question is "which of these is better". Blocking one patch per
        // arm asks the second question directly, and holds the task fixed
        // while doing it.
        //
        // Each block is judged `JUDGINGS` times with an independent shuffle.
        // That buys two things at once: position bias washes out, and the
        // instrument's disagreement with *itself* becomes visible instead of
        // being averaged into the answer.
        let mut blocks: BTreeMap<(String, usize), Vec<&Reviewable>> = BTreeMap::new();
        for p in &patches {
            blocks.entry((p.task_id.clone(), p.run_idx)).or_default().push(p);
        }
        let blocks: Vec<((String, usize), Vec<&Reviewable>)> =
            blocks.into_iter().filter(|(_, p)| p.len() >= 2).collect();
        observer.ranking_started(blocks.len());

        // Blocks are independent of each other, so they run concurrently —
        // each is `JUDGINGS` calls, and doing thirty of those in series is
        // most of the phase's wall clock. The judgings *within* a block stay
        // sequential: they are three looks at the same question, and there
        // is nothing to gain by overlapping them.
        let judgings = futures_util::stream::iter(blocks.iter().map(|((task_id, _), members)| {
            let reviewer = &reviewer;
            async move {
                let ids: Vec<String> = members.iter().map(|m| m.artifact_id.clone()).collect();
                let mut orderings: Vec<Vec<String>> = Vec::new();
                let mut failures: Vec<String> = Vec::new();

                for judging in 0..JUDGINGS {
                    // A fresh permutation per judging, seeded on the patch
                    // and the judging index — reproducible, uncorrelated
                    // with the arm, and different each time round.
                    let mut shuffled: Vec<&&Reviewable> = members.iter().collect();
                    shuffled.sort_by_cached_key(|m| {
                        permutation_key(&format!("{}#{judging}", m.artifact_id))
                    });
                    let labelled: Vec<(String, String)> = shuffled
                        .iter()
                        .enumerate()
                        .map(|(i, m)| (label_for(i), m.diff.clone()))
                        .collect();

                    let order = reviewer
                        .compare(&CompareRequest {
                            task: &members[0].task,
                            criteria: &members[0].criteria,
                            patches: &labelled,
                        })
                        .await;
                    let order = match order {
                        Ok(o) => o,
                        Err(e) => {
                            failures.push(format!("{e:#}"));
                            continue;
                        }
                    };

                    // Labels back to artifacts. A label that wasn't offered,
                    // or offered twice, is dropped rather than reindexed
                    // onto whatever sits at that position.
                    let mut resolved: Vec<String> = Vec::new();
                    for label in &order {
                        let Some(pos) = labelled.iter().position(|(l, _)| l == label) else {
                            continue;
                        };
                        let id = shuffled[pos].artifact_id.clone();
                        if !resolved.contains(&id) {
                            resolved.push(id);
                        }
                    }
                    if !resolved.is_empty() {
                        orderings.push(resolved);
                    }
                }
                (task_id.clone(), ids, orderings, failures)
            }
        }))
        .buffer_unordered(concurrency.max(1))
        .collect::<Vec<_>>()
        .await;

        // Written back here, one at a time, so the store needs no lock.
        for (task_id, ids, orderings, failures) in judgings {
            for why in &failures {
                observer.warn(&format!("{task_id}: a judging failed: {why}"));
            }
            if orderings.is_empty() {
                continue;
            }
            let agree = agreement(&orderings);
            for (id, position) in consensus(&orderings, &ids) {
                self.store.update_coding(&id, |run| {
                    run.agreement = Some(agree);
                    // Below the floor the instrument contradicted itself, so
                    // it reports no position at all. Recording the median
                    // anyway would put a number in a column a reader has no
                    // way to distrust.
                    run.position =
                        (agree >= AGREEMENT_FLOOR && position > 0.0).then_some(position);
                })?;
                judged.ranked += 1;
            }
            judged.blocks += 1;
            if agree < AGREEMENT_FLOOR {
                judged.unreliable += 1;
                observer.warn(&format!(
                    "{task_id}: three judgings agreed on only {:.0}% of pairs — reporting no \
                     order for this block",
                    agree * 100.0
                ));
            }
            observer.ranked(&task_id, ids.len());
        }
        Ok(judged)
    }
}

/// One patch, with everything the judging phase needs about it.
struct Reviewable {
    artifact_id: String,
    task_id: String,
    /// Which run of its arm this is. Blocks are formed on it, so every
    /// comparison holds one patch from each arm.
    run_idx: usize,
    /// What the agent was asked to build.
    task: String,
    /// What a complete, successful patch looks like.
    criteria: Vec<String>,
    diff: String,
}

/// Watches the judging phase.
///
/// Its own trait rather than reuse of `EvalObserver`, which counts runs in a
/// grid — judging is a different shape: N patches rated concurrently, then
/// one ranking call per task. Every method no-ops, so a caller wanting no
/// output passes `()`.
pub trait JudgeObserver {
    /// About to rate `total` patches.
    fn rating_started(&self, _total: usize) {}
    /// One patch rated, or not. `done` is 1-based.
    fn rated(&self, _artifact_id: &str, _done: usize, _total: usize, _ok: bool) {}
    /// About to rank `tasks` groups of patches.
    fn ranking_started(&self, _tasks: usize) {}
    fn ranked(&self, _task_id: &str, _patches: usize) {}
    fn warn(&self, message: &str) {
        eprintln!("{message}");
    }
}

impl JudgeObserver for () {}

/// What one judging phase did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Judged {
    /// Blocks judged — one per (task, run index).
    pub blocks: usize,
    /// Patches given a consensus position.
    pub ranked: usize,
    /// Blocks whose judgings disagreed past the floor, and which therefore
    /// report no position at all.
    pub unreliable: usize,
}

/// A permutation keyed on the patch ids themselves.
///
/// Deterministic on purpose. The reason to shuffle at all is that patches
/// are collected arm by arm, so the reviewer would otherwise see four
/// no-data patches, then four all-data ones, and could infer the grouping
/// from position alone. A hash-ordered permutation breaks that correlation
/// while ranking the same grid the same way every time — which a genuinely
/// random shuffle would not, and an experiment wants reproducible.
fn shuffle_ids(patches: &mut [Reviewable]) {
    patches.sort_by_cached_key(|p| permutation_key(&p.artifact_id));
}

/// A stable sort key that has nothing to do with the arm.
///
/// Deterministic on purpose: the reason to shuffle is that patches are
/// collected arm by arm, so position would otherwise carry the grouping. A
/// genuinely random permutation would break that too, and also make a re-run
/// judge a different arrangement — which an experiment does not want.
fn permutation_key(seed: &str) -> u64 {
    let digest = Sha256::digest(seed.as_bytes());
    let mut key = [0u8; 8];
    key.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(key)
}

impl<C: Coder, R: Reviewer, U: Rubric> Evaluable for JudgeTarget<'_, C, R, U> {
    type Case = JudgeCase;
    type Config = JudgeConfig;
    type RunStats = RunStats;
    type Report = JudgeReport;

    fn name() -> &'static str {
        TARGET_NAME
    }

    fn case_id(case: &Self::Case) -> &str {
        &case.id
    }

    async fn run_case(&self, case: &Self::Case, cfg: &Self::Config) -> Result<(RunStats, String)> {
        // `run_idx` is the harness's to assign, and it does not pass it in.
        // Deriving it from what the manifest already holds would race every
        // other run in flight, so it is read off the store instead: the next
        // free artifact slot for this case.
        let run_idx = self.claim_run_idx(&case.id);

        match case.slot {
            Slot::Arm(arm) => {
                if !cfg.judge_type.runs_ablation() {
                    bail!(
                        "case {:?} is an ablation arm but --type is {:?}",
                        case.id,
                        cfg.judge_type
                    );
                }
                self.run_coding(case, arm, run_idx).await
            }
            Slot::Review => {
                if !cfg.judge_type.runs_review() {
                    bail!(
                        "case {:?} is a rubric pass but --type is {:?}",
                        case.id,
                        cfg.judge_type
                    );
                }
                self.run_review(case, run_idx).await
            }
        }
    }

    fn stats_for(&self, artifact_id: &str) -> Result<Self::RunStats> {
        Ok(self.store.load_artifact(artifact_id)?.stats)
    }

    fn rollup(case: &Self::Case, runs: &[Self::RunStats]) -> Self::Report {
        crate::report::rollup(case, runs)
    }

    fn tables(reports: &[Self::Report]) -> Vec<Table> {
        crate::tables::tables(reports)
    }
}

impl<C: Coder, R: Reviewer, U: Rubric> JudgeTarget<'_, C, R, U> {
    /// Takes the next run slot for a case, and takes it exclusively.
    ///
    /// `Evaluable::run_case` is not told which run it is — the harness knows
    /// but doesn't pass it — and the artifact id has to be unique per run or
    /// one run silently overwrites another. Probing the store for the first
    /// free slot at each call looks like it answers that and doesn't: two
    /// runs of one case in flight at `--concurrency 2` both probe before
    /// either writes, both find the same slot, and the grid quietly records
    /// one run where it made two.
    ///
    /// So the probe happens once per case, under the lock that hands out the
    /// numbers. Appends still continue an existing label's numbering,
    /// because the first claim of an invocation is what does the probing.
    ///
    /// The guard is dropped before any await — this is called at the top of
    /// `run_case`, before the coding agent is touched.
    fn claim_run_idx(&self, case_id: &str) -> usize {
        const CEILING: usize = 10_000;
        let mut claimed = self.claimed.lock().unwrap_or_else(|e| e.into_inner());
        let next = claimed.entry(case_id.to_string()).or_insert_with(|| {
            (0..CEILING)
                .find(|i| self.store.load_artifact(&JudgeStore::artifact_id(case_id, *i)).is_err())
                .unwrap_or(CEILING)
        });
        let idx = *next;
        *next += 1;
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::{JudgeTask, expand};
    use crate::report::Detail;
    use knowledge_eval::modes::run::{RunOptions, run_cases};
    use knowledge_eval::modes::report;
    use std::path::Path;

    /// Writes a diff whose size depends on the arm, so the ranking pass has
    /// something to order and a test can tell the arms apart afterwards.
    #[derive(Default)]
    struct MockCoder {
        seen: Mutex<Vec<(String, usize, String)>>,
        /// Arms that should produce an empty patch.
        empty: Vec<Arm>,
        fail: Vec<Arm>,
    }

    impl Coder for MockCoder {
        async fn run(&self, req: &CodingRequest<'_>) -> Result<CodingOutcome> {
            self.seen.lock().unwrap().push((
                req.case_id.to_string(),
                req.run_idx,
                req.context.to_string(),
            ));
            if self.fail.contains(&req.arm) {
                bail!("the coding agent fell over");
            }
            if self.empty.contains(&req.arm) {
                return Ok(CodingOutcome::default());
            }
            let n = req.arm as usize + 1;
            Ok(CodingOutcome {
                diff: format!("--- a/f\n+++ b/f\n@@ -1 +1 @@\n+{} {}\n", req.arm, req.run_idx),
                files_changed: n,
                insertions: n * 10,
                deletions: n,
                checks: Vec::new(),
                usage: Some(Usage { tokens: (n * 101) as u64, cost_usd: Some(n as f64 * 0.01) }),
                note: None,
            })
        }
    }

    #[derive(Default)]
    struct MockReviewer {
        fail_review: bool,
        /// Label sets it was shown, one entry per judging.
        seen: Mutex<Vec<String>>,
    }

    impl Reviewer for MockReviewer {
        async fn compare(&self, req: &CompareRequest<'_>) -> Result<Vec<String>> {
            if self.fail_review {
                bail!("the reviewer fell over");
            }
            self.seen.lock().unwrap().push(
                req.patches.iter().map(|(l, _)| l.clone()).collect::<Vec<_>>().join(","),
            );
            // Longest diff first, so the ordering is knowable in advance and
            // does not depend on the label a patch happened to get.
            let mut ordered: Vec<&(String, String)> = req.patches.iter().collect();
            ordered.sort_by_key(|(_, diff)| std::cmp::Reverse(diff.len()));
            Ok(ordered.into_iter().map(|(label, _)| label.clone()).collect())
        }
    }

    #[derive(Default)]
    struct MockRubric {
        saw: Mutex<Vec<String>>,
    }

    impl Rubric for MockRubric {
        async fn score(&self, notebook: &str, _cues: &str) -> Result<RubricVerdict> {
            self.saw.lock().unwrap().push(notebook.to_string());
            Ok(RubricVerdict {
                findings: 4,
                hedges: 1,
                offtopic: 2,
                duplicates: 1,
                questions_answered: 1,
                questions_total: 2,
                missing: vec!["n019".to_string()],
                ..RubricVerdict::default()
            })
        }
    }

    fn task(id: &str) -> JudgeTask {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "task": "what happened?",
            "code_task": "add a health check",
            "expect": ["n017"],
        }))
        .unwrap()
    }

    fn context(task_id: &str) -> (String, TaskContext) {
        (
            task_id.to_string(),
            TaskContext {
                walk_id: format!("walk-{task_id}"),
                notebook: format!("# notebook for {task_id}"),
                poisoned: format!("# INVERTED notebook for {task_id}"),
                all_data: format!("# every cue, for {task_id}"),
            },
        )
    }

    fn cfg(ty: JudgeType) -> JudgeConfig {
        JudgeConfig {
            walk: serde_json::from_value(serde_json::json!({
                "budget": {
                    "max_rounds": 6, "beam_width": 4, "max_opens": 20,
                    "max_descents": 10, "min_rounds": 0, "require_progress": false,
                    "anchor_candidates": 25, "anchor_min_similarity": null
                },
                "dive": false,
                "model": null,
                "anchors": "agentic"
            }))
            .unwrap(),
            judge_type: ty,
            coder_model: None,
            reviewer_model: None,
        }
    }

    fn opts<'a>(root: &'a Path, tasks: &'a Path, label: &'a str, runs: usize, c: usize) -> RunOptions<'a> {
        RunOptions { root, label, tasks, runs, concurrency: c }
    }

    fn cases(tasks: &[JudgeTask], ty: JudgeType) -> Vec<(serde_json::Value, JudgeCase)> {
        tasks
            .iter()
            .flat_map(|t| expand(t, ty))
            .map(|c| (serde_json::to_value(&c).unwrap(), c))
            .collect()
    }

    struct Harness {
        _dir: tempfile::TempDir,
        root: std::path::PathBuf,
        tasks: std::path::PathBuf,
    }

    fn harness() -> Harness {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let tasks = root.join("tasks.json");
        std::fs::write(&tasks, "[]").unwrap();
        Harness { _dir: dir, root, tasks }
    }

    #[tokio::test]
    async fn a_full_grid_runs_every_arm_and_the_rubric() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        let (manifest, summary) = run_cases(
            &target,
            &cfg(JudgeType::Full),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Full),
            &(),
        )
        .await
        .unwrap();

        assert_eq!((summary.succeeded, summary.failed), (5, 0), "4 arms + 1 rubric");
        assert_eq!(manifest.target, "judge");
        assert_eq!(manifest.cases.len(), 5);
        assert_eq!(rubric.saw.lock().unwrap().len(), 1, "the rubric ran once");
    }

    #[tokio::test]
    async fn each_arm_is_handed_its_own_context_and_the_task_second() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        let seen = coder.seen.lock().unwrap().clone();
        let by_case: HashMap<&str, &str> =
            seen.iter().map(|(c, _, ctx)| (c.as_str(), ctx.as_str())).collect();

        assert_eq!(by_case["t/no_data"], "", "the floor gets nothing");
        assert_eq!(by_case["t/all_data"], "# every cue, for t");
        assert_eq!(by_case["t/walk"], "# notebook for t");
        assert_eq!(by_case["t/poisoned"], "# INVERTED notebook for t");
    }

    #[tokio::test]
    async fn concurrent_runs_of_one_case_do_not_collide_on_a_run_index() {
        // The bug `claim_run_idx` exists for: probing the store per run has
        // both in-flight runs find the same free slot.
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        let (manifest, summary) = run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 3, 4),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        assert_eq!(summary.succeeded, 12, "4 arms x 3 runs");
        let ids: Vec<&str> = manifest.runs.iter().map(|r| r.artifact_id.as_str()).collect();
        let unique: std::collections::HashSet<&str> = ids.iter().copied().collect();
        assert_eq!(unique.len(), 12, "every run got its own artifact: {ids:?}");
    }

    #[tokio::test]
    async fn appending_to_a_label_continues_the_run_numbering_on_disk() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let run = async |label: &str, n: usize| {
            let target = JudgeTarget::running(
                JudgeStore::new(&h.root, label).unwrap(),
                [context("t")].into_iter().collect(),
                &coder,
                &reviewer,
                &rubric,
            );
            run_cases(
                &target,
                &cfg(JudgeType::Ablation),
                &opts(&h.root, &h.tasks, label, n, 1),
                cases(&[task("t")], JudgeType::Ablation),
                &(),
            )
            .await
            .unwrap()
            .0
        };

        run("baseline", 1).await;
        let manifest = run("baseline", 1).await;

        let ids: Vec<&str> = manifest
            .runs_for("t/walk")
            .iter()
            .map(|r| r.artifact_id.as_str())
            .collect();
        assert_eq!(ids, vec!["t-walk--0", "t-walk--1"], "the append didn't overwrite run 0");
    }

    #[tokio::test]
    async fn a_patch_that_changes_nothing_is_never_sent_for_review() {
        let h = harness();
        let coder = MockCoder { empty: vec![Arm::NoData], ..MockCoder::default() };
        let (reviewer, rubric) = (MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        let stats = target.stats_for("t-no_data--0").unwrap();
        match stats {
            RunStats::Coding(r) => {
                assert_eq!(r.position, None, "no invented order for an empty diff");
                assert_eq!(r.files_changed, 0);
                assert_eq!(r.summary, "", "nothing has judged it yet");
            }
            RunStats::Review(_) => panic!("wrong variant"),
        }
    }

    #[tokio::test]
    async fn a_failed_judging_costs_the_order_not_the_run() {
        let h = harness();
        let coder = MockCoder::default();
        let reviewer = MockReviewer { fail_review: true, ..MockReviewer::default() };
        let rubric = MockRubric::default();
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        let (_, summary) = run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        assert_eq!(summary.failed, 0, "the runs still succeeded");
        match target.stats_for("t-walk--0").unwrap() {
            RunStats::Coding(r) => assert_eq!(r.position, None),
            RunStats::Review(_) => panic!("wrong variant"),
        }
        // And the patch is still on disk, which is the point of keeping it.
        assert!(target.store().load_patch("t-walk--0").unwrap().contains("walk"));
    }

    #[tokio::test]
    async fn one_failing_arm_does_not_discard_the_others() {
        let h = harness();
        let coder = MockCoder { fail: vec![Arm::Poisoned], ..MockCoder::default() };
        let (reviewer, rubric) = (MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );

        let (manifest, summary) = run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        assert_eq!((summary.succeeded, summary.failed), (3, 1));
        assert!(manifest.runs_for("t/poisoned").is_empty());
        assert_eq!(manifest.runs_for("t/walk").len(), 1, "the arms that worked are kept");
    }

    #[tokio::test]
    async fn every_block_holds_one_patch_from_each_arm() {
        // The design's core claim: a comparison is a randomized block, not a
        // pool. Twenty patches never go into one call again.
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );
        let (manifest, _) = run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 2, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();

        let judged = target.judge_patches(&manifest, 4, &()).await.unwrap();
        assert_eq!(judged.blocks, 2, "two run indices, one block each");
        assert_eq!(judged.ranked, 8, "four arms x two blocks");

        // Three judgings per block, each shown four labels.
        let seen = reviewer.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2 * JUDGINGS);
        for shown in &seen {
            assert_eq!(shown, "A,B,C,D", "one patch per arm, neutrally labelled");
        }
    }

    #[tokio::test]
    async fn a_block_the_judgings_agree_on_gets_positions() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );
        let (manifest, _) = run_cases(
            &target,
            &cfg(JudgeType::Ablation),
            &opts(&h.root, &h.tasks, "baseline", 1, 1),
            cases(&[task("t")], JudgeType::Ablation),
            &(),
        )
        .await
        .unwrap();
        let judged = target.judge_patches(&manifest, 4, &()).await.unwrap();
        assert_eq!(judged.unreliable, 0, "the mock orders by diff length every time");

        let mut positions = Vec::new();
        for arm in Arm::ABLATION {
            match target.stats_for(&format!("t-{}--0", arm.as_str())).unwrap() {
                RunStats::Coding(r) => {
                    assert_eq!(r.agreement, Some(1.0), "{arm:?}");
                    positions.push(r.position.unwrap());
                }
                RunStats::Review(_) => panic!("wrong variant"),
            }
        }
        positions.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(positions, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[tokio::test]
    async fn a_grid_reports_end_to_end_through_the_saved_artifacts() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );
        let (manifest, _) = run_cases(
            &target,
            &cfg(JudgeType::Full),
            &opts(&h.root, &h.tasks, "baseline", 2, 1),
            cases(&[task("t")], JudgeType::Full),
            &(),
        )
        .await
        .unwrap();
        target.judge_patches(&manifest, 4, &()).await.unwrap();

        // A fresh reporting-only target, exactly as `eval report` builds one.
        let reader: JudgeTarget<'_, MockCoder, MockReviewer, MockRubric> =
            JudgeTarget::reporting(JudgeStore::new(&h.root, "baseline").unwrap());
        let reports = report::reports_from(&reader, &manifest, &()).unwrap();

        assert_eq!(reports.len(), 5, "four arms and the rubric");
        let walk = reports.iter().find(|r| r.case_id == "t/walk").unwrap();
        match &walk.detail {
            Detail::Coding(c) => {
                assert_eq!(c.runs.len(), 2);
                assert!(c.mean_position.is_some());
                assert!(c.runs.iter().all(|r| r.position.is_some()), "the judging pass landed");
            }
            Detail::Review(_) => panic!("wrong variant"),
        }
        let review = reports.iter().find(|r| r.case_id == "t/review").unwrap();
        match &review.detail {
            Detail::Review(v) => {
                assert_eq!(v.mean_findings, 4.0);
                assert_eq!(v.missing, vec![("n019".to_string(), 2)]);
            }
            Detail::Coding(_) => panic!("wrong variant"),
        }
    }

    #[tokio::test]
    async fn a_reporting_only_target_refuses_to_run_rather_than_producing_nothing() {
        let h = harness();
        let target: JudgeTarget<'_, MockCoder, MockReviewer, MockRubric> =
            JudgeTarget::reporting(JudgeStore::new(&h.root, "baseline").unwrap());
        let case = expand(&task("t"), JudgeType::Ablation).remove(0);

        let err = target.run_case(&case, &cfg(JudgeType::Ablation)).await.unwrap_err();
        assert!(format!("{err:#}").contains("no walk was prepared"), "{err:#}");
    }

    #[tokio::test]
    async fn a_case_whose_task_was_never_walked_says_so() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            HashMap::new(),
            &coder,
            &reviewer,
            &rubric,
        );
        let case = expand(&task("t"), JudgeType::Review).remove(0);

        let err = target.run_case(&case, &cfg(JudgeType::Review)).await.unwrap_err();
        assert!(format!("{err:#}").contains("before the grid starts"), "{err:#}");
    }

    #[tokio::test]
    async fn a_case_that_does_not_match_the_type_is_refused() {
        let h = harness();
        let (coder, reviewer, rubric) =
            (MockCoder::default(), MockReviewer::default(), MockRubric::default());
        let target = JudgeTarget::running(
            JudgeStore::new(&h.root, "baseline").unwrap(),
            [context("t")].into_iter().collect(),
            &coder,
            &reviewer,
            &rubric,
        );
        let review_case = expand(&task("t"), JudgeType::Review).remove(0);

        let err = target
            .run_case(&review_case, &cfg(JudgeType::Ablation))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("rubric pass but --type"), "{err}");
    }

    #[test]
    fn the_shuffle_is_a_permutation_and_the_same_one_every_time() {
        let make = || -> Vec<Reviewable> {
            Arm::ABLATION
                .iter()
                .map(|a| Reviewable {
                    artifact_id: format!("t-{}--0", a.as_str()),
                    task_id: "t".to_string(),
                    run_idx: 0,
                    task: String::new(),
                    criteria: Vec::new(),
                    diff: String::new(),
                })
                .collect()
        };
        let (mut a, mut b) = (make(), make());
        shuffle_ids(&mut a);
        shuffle_ids(&mut b);
        let ids_of = |v: &[Reviewable]| -> Vec<String> {
            v.iter().map(|p| p.artifact_id.clone()).collect()
        };
        assert_eq!(
            ids_of(&a),
            ids_of(&b),
            "reproducible, so a re-run reviews the same grid in the same order"
        );

        let mut ids: Vec<&str> = a.iter().map(|p| p.artifact_id.as_str()).collect();
        ids.sort();
        let mut original: Vec<String> =
            make().into_iter().map(|p| p.artifact_id).collect();
        original.sort();
        assert_eq!(ids, original, "nothing gained or lost");
    }
}

#[cfg(test)]
mod comparative_judging {
    use super::*;

    fn ordering(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn three_identical_judgings_agree_completely() {
        let o = ordering(&["a", "b", "c", "d"]);
        assert_eq!(agreement(&[o.clone(), o.clone(), o]), 1.0);
    }

    #[test]
    fn one_adjacent_swap_costs_one_pair_of_six() {
        let a = ordering(&["a", "b", "c", "d"]);
        let b = ordering(&["b", "a", "c", "d"]);
        // Six ordered pairs among four items; a/b is the only one that moved.
        let agree = agreement(&[a.clone(), b, a]);
        assert!((agree - 5.0 / 6.0).abs() < 1e-6, "{agree}");
    }

    #[test]
    fn a_complete_reversal_agrees_on_nothing() {
        let a = ordering(&["a", "b", "c"]);
        let b = ordering(&["c", "b", "a"]);
        assert_eq!(agreement(&[a.clone(), b, a]), 0.0);
    }

    #[test]
    fn disagreement_past_the_floor_is_what_suppresses_a_position() {
        // The rule that matters: an instrument contradicting itself does not
        // get a vote that run.
        let a = ordering(&["a", "b", "c", "d"]);
        let b = ordering(&["d", "c", "b", "a"]);
        let c = ordering(&["b", "d", "a", "c"]);
        assert!(agreement(&[a, b, c]) < AGREEMENT_FLOOR);
    }

    #[test]
    fn consensus_is_the_median_so_one_outlier_judging_cannot_move_it() {
        // Two judgings put `a` first, one puts it last. The median holds.
        let ids = ordering(&["a", "b", "c"]);
        let out = consensus(
            &[ordering(&["a", "b", "c"]), ordering(&["a", "c", "b"]), ordering(&["c", "b", "a"])],
            &ids,
        );
        let a = out.iter().find(|(id, _)| id == "a").unwrap();
        assert_eq!(a.1, 1.0, "a mean would have made this 1.67: {out:?}");
    }

    #[test]
    fn a_patch_no_judging_placed_gets_no_position() {
        let out = consensus(&[ordering(&["a"])], &ordering(&["a", "missing"]));
        assert_eq!(out.iter().find(|(id, _)| id == "missing").unwrap().1, 0.0);
    }

    #[test]
    fn labels_carry_nothing_but_position() {
        assert_eq!(label_for(0), "A");
        assert_eq!(label_for(3), "D");
        for i in 0..8 {
            let l = label_for(i);
            assert!(!l.contains("walk") && !l.contains("poisoned"), "{l}");
        }
    }

    #[test]
    fn each_judging_shuffles_differently_but_reproducibly() {
        // Independent shuffles are what wash out position bias; determinism
        // is what lets a re-run judge the same arrangement.
        let ids = ["t-walk--0", "t-no_data--0", "t-all_data--0", "t-poisoned--0"];
        let order_for = |judging: usize| -> Vec<&str> {
            let mut v: Vec<&str> = ids.to_vec();
            v.sort_by_cached_key(|id| permutation_key(&format!("{id}#{judging}")));
            v
        };
        assert_eq!(order_for(0), order_for(0), "reproducible");
        assert_ne!(order_for(0), order_for(1), "and different each round");
        assert_ne!(order_for(1), order_for(2));
    }

    #[test]
    fn a_single_judging_is_reported_as_no_agreement_at_all() {
        // One ordering cannot disagree with itself, and calling that
        // unanimous would give a lone judging more standing than three.
        assert_eq!(agreement(&[ordering(&["a", "b"])]), 0.0);
    }
}
