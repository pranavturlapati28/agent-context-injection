use std::collections::{HashMap, HashSet};
use std::ops::{Deref, DerefMut};
use std::path::Path;

use chrono::Utc;
use knowledge_core::cue::{Kind, Status};
use knowledge_core::notebook::{Budget, Candidate, Env};
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::{
    Actor, DoneReason, EdgeType, Entry, Knowledge, Notebook, Origin, SkipStage, TraceEvent,
};

use crate::judge::{DoneDecision, FrontierCandidate, Judge};
use crate::observer::{Phase, WalkObserver};
use crate::retriever::{Retriever, WholeStore};
use crate::view::summary;

/// How many real claims `plan` is shown from the store. Enough to make the
/// domain unmistakable, small enough that it doesn't crowd out the task.
const PLAN_SAMPLE_SIZE: usize = 12;

/// The confidence an anchor must clear to be opened. Model self-reports are
/// uncalibrated, so this is a coarse floor for doubt the judge actually
/// expressed — not a ranking signal, and not the main filter (that's
/// `AnchorPick::question_idx`).
const ANCHOR_CONFIDENCE_FLOOR: f32 = 0.5;

/// The notebook being built, plus whoever's watching it being built.
///
/// This exists for one reason: `record` below shadows `Notebook::record`
/// (an inherent method wins over one reached through `Deref`), so appending
/// a trace event and reporting it are the same call. Doing it at each of
/// `walk()`'s dozen-odd record sites instead would mean a `TraceEvent` added
/// later shows up in the saved trace but silently never in the live display.
///
/// Everything else about a `Notebook` — `spent`, `absorb`, `questions` —
/// reaches through `Deref`, so `walk()` reads as if it held the notebook
/// directly.
struct Journal<'o, O: WalkObserver> {
    notebook: Notebook,
    observer: &'o O,
}

impl<O: WalkObserver> Deref for Journal<'_, O> {
    type Target = Notebook;
    fn deref(&self) -> &Notebook {
        &self.notebook
    }
}

impl<O: WalkObserver> DerefMut for Journal<'_, O> {
    fn deref_mut(&mut self) -> &mut Notebook {
        &mut self.notebook
    }
}

impl<'o, O: WalkObserver> Journal<'o, O> {
    fn new(notebook: Notebook, observer: &'o O) -> Self {
        Self { notebook, observer }
    }

    fn record(&mut self, event: TraceEvent) {
        self.notebook.record(event);
        let just_recorded = self.notebook.trace.last().expect("record pushed an event");
        self.observer.recorded(&just_recorded.event, &self.notebook);
    }

    /// Announces an LLM call and counts it, as one operation.
    ///
    /// Both together because they are the same event: every `Phase` is
    /// exactly one judge call (see `crate::observer::Phase`), so a judge
    /// call added later cannot report progress without also being counted.
    /// Incrementing at each of the half-dozen call sites by hand is the
    /// version where the next one gets missed and `spent.llm_calls` quietly
    /// under-reports — worse than not reporting it at all, because a
    /// cost-per-run number that is merely wrong still reads as an answer.
    fn phase_start(&mut self, phase: &Phase) {
        self.notebook.spent.llm_calls += 1;
        self.observer.phase_start(phase);
    }

    fn phase_done(&self, phase: &Phase) {
        self.observer.phase_done(phase);
    }

    fn warn(&self, message: String) {
        self.observer.warn(&message);
    }

    /// A one-line warning when judge output gets dropped for a reason,
    /// pluralizing the count. A no-op when `count` is 0.
    fn note_dropped(&self, cue_id: &str, count: usize, reason: &str) {
        if count == 0 {
            return;
        }
        self.warn(format!(
            "{cue_id}: dropped {count} entr{} {reason}",
            if count == 1 { "y" } else { "ies" }
        ));
    }

    fn into_notebook(self) -> Notebook {
        self.notebook
    }
}

/// Drops the entries `keep` rejects and reports how many went, as one step.
/// Three of these run back to back on the same vec; done by hand each needs
/// its own count-before binding, and three bindings of the same name in a
/// row is exactly the shape where a filter ends up reporting the previous
/// filter's number.
fn retain_noting<O: WalkObserver>(
    entries: &mut Vec<Entry>,
    journal: &Journal<'_, O>,
    cue_id: &str,
    reason: &str,
    keep: impl FnMut(&Entry) -> bool,
) {
    let before = entries.len();
    entries.retain(keep);
    journal.note_dropped(cue_id, before - entries.len(), reason);
}

/// The most a promising neighbourhood can add, as a multiplier on
/// relevance. At full weight a candidate scores at most `1.8 x` its own
/// relevance, so a cue assessed at 0.2 cannot climb past 0.36 however
/// inviting its neighbours look.
const MAX_REACH_WEIGHT: f32 = 0.8;

/// How much reachability is worth right now.
///
/// Full weight while nothing is answered, decaying to nothing once
/// everything is. Early on, following a thin cue toward something unknown
/// is a good bet — the walk has no findings to lose and every door is worth
/// trying. Four rounds in with every question answered it is wandering, and
/// the same "may lead somewhere" that justified a good open in round 1
/// justifies a bad one in round 4.
///
/// Deliberately a function of what has been *answered* rather than of the
/// round number. A walk that answers everything in two rounds should stop
/// paying for reach in round 3; one that has answered nothing by round 5
/// still needs the exploration. The round number only correlates with
/// progress, and it is progress that this is about.
///
/// An empty question list is fully answered — there is nothing left to
/// reach toward, and the alternative is a division by zero.
fn reach_weight(answered: usize, total: usize) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let fraction_answered = answered as f32 / total as f32;
    MAX_REACH_WEIGHT * (1.0 - fraction_answered)
}

/// Combines the judge's two assessments into the one number the beam ranks
/// on: `relevance * (1 + reach_weight * reach)`.
///
/// Multiplicative rather than additive so that relevance *gates*. Under a
/// sum, a candidate with nothing to say for itself could out-score a
/// genuinely relevant one on the strength of its neighbourhood alone, which
/// is the failure this exists to stop. Under a product, reach can only
/// amplify a reason that was already there.
///
/// This does not weaken the thing reachability was added for. A hub whose
/// claim restates the notebook is not *irrelevant* — it is unoriginal, and
/// those are different. Its relevance stays high and reach lifts it
/// further; only a candidate that is genuinely thin on the question gets
/// held down.
///
/// Both inputs are clamped: they come from a model, and an unclamped
/// relevance of 5.0 would sail past every honest candidate on the board.
fn combined_score(relevance: f32, reach: f32, reach_weight: f32) -> f32 {
    let relevance = relevance.clamp(0.0, 1.0);
    let reach = reach.clamp(0.0, 1.0);
    relevance * (1.0 + reach_weight * reach)
}

/// Kinds that can carry an outcome. A current-state question — what was
/// done, what is still open, what constraints were left — can only be
/// answered by a cue of one of these: a `Fix` is what was done, an
/// `OpenIssue` is what wasn't, a `Decision` is what was settled, an
/// `Invariant` is what must hold now. An `Incident` or an `Observation`
/// describes what happened, which is the diagnosis, not the outcome.
const OUTCOME_KINDS: [Kind; 4] = [Kind::Fix, Kind::OpenIssue, Kind::Decision, Kind::Invariant];

/// A current-state question whose findings cannot answer it, by provenance
/// alone. Returns its index and the reason.
///
/// This is deliberately structural. `check_done` reads the findings and
/// judges whether they settle the question, which is exactly the judgment a
/// model makes badly when every finding is fluent and on-topic. "What was
/// done about it" cannot be answered by a cue that predates the doing, and
/// that holds regardless of how the finding is worded — so it is checked
/// here from `Cue::kind`, without reading a word of the text.
fn unanswerable_current_state(
    nb: &Notebook,
    by_id: &HashMap<&str, &knowledge_core::Cue>,
) -> Option<(usize, String)> {
    let (idx, _) = nb.questions.iter().enumerate().find(|(_, q)| q.current_state)?;

    let mut kinds_seen: Vec<Kind> = Vec::new();
    for e in nb.entries.iter().filter(|e| e.question_idx == idx) {
        if let Some(cue) = by_id.get(e.cue_id.as_str()) {
            if OUTCOME_KINDS.contains(&cue.kind) {
                return None;
            }
            if !kinds_seen.contains(&cue.kind) {
                kinds_seen.push(cue.kind);
            }
        }
    }

    let seen = if kinds_seen.is_empty() {
        "nothing has been filed against it".to_string()
    } else {
        format!(
            "everything filed against it comes from {}",
            kinds_seen.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join("/")
        )
    };
    Some((
        idx,
        format!(
            "asks what the current state is, but {seen} — no fix, open-issue, decision or \
             invariant cue has been opened, and none of those is what a diagnosis can supply"
        ),
    ))
}

/// How many of `id`'s neighbours the walk hasn't opened yet — the
/// reachability half of a candidate's worth. Read off the adjacency
/// snapshot rather than the store, so it costs nothing per candidate.
fn unvisited_neighbours(
    adjacent: &HashMap<&str, HashSet<&str>>,
    visited: &HashSet<String>,
    id: &str,
) -> usize {
    adjacent
        .get(id)
        .map(|nbrs| nbrs.iter().filter(|n| !visited.contains(**n)).count())
        .unwrap_or(0)
}

/// How many edge proposals were dropped as redundant, for `walk()`'s
/// stderr line. Tracked rather than silently discarded: a run where every
/// proposal is filtered means `extract` is spending its attention noticing
/// links the graph already has, and that's only visible if the count is.
#[derive(Default)]
struct ProposalDrops {
    already_adjacent: usize,
    common_neighbor: usize,
}

/// Walks the cue graph starting from `task`, making judgment calls through
/// `judge` (see `crate::judge::Judge`) to decide what to open, keep, and
/// stop at. Returns the finished `Notebook` — saving it is the caller's job
/// (`Knowledge::save_trace`).
///
/// `dive`: when a cue's `extract` flags a source worth reading in full
/// (`descend`), `dive` decides whether that's actually resolved — fetching
/// the real verbatim text via `Knowledge::get_source` and asking
/// `judge.examine_source` what it genuinely supports — or just recorded as
/// a note of intent with nothing fetched. Off by default because it's
/// extra LLM calls (one per resolved `descend`, up to `budget.max_descents`)
/// on top of the per-round ones.
pub async fn walk<J: Judge>(
    root: &Path,
    task: String,
    budget: Budget,
    judge: &J,
    env: Env,
    dive: bool,
) -> anyhow::Result<Notebook> {
    walk_with(root, task, budget, judge, env, dive, &WholeStore, &()).await
}

/// `walk()` with someone watching — see `crate::observer::WalkObserver`.
/// Identical in every other respect; the observer is told what's happening
/// and cannot influence it.
pub async fn walk_with<J: Judge, R: Retriever, O: WalkObserver>(
    root: &Path,
    task: String,
    budget: Budget,
    judge: &J,
    env: Env,
    dive: bool,
    retriever: &R,
    observer: &O,
) -> anyhow::Result<Notebook> {
    let knowledge = Knowledge::open(root, Actor::Walker)?;

    // list_cues before plan, not after: the planner is shown a sample of
    // what's actually in the store so its questions are asked in the
    // store's own vocabulary rather than invented from the task string.
    let cues = knowledge.list_cues()?;
    let questions = {
        observer.phase_start(&Phase::Planning);
        let planned = judge.plan(&task, &render::store_sample(&cues, PLAN_SAMPLE_SIZE)).await;
        observer.phase_done(&Phase::Planning);
        planned?
    };
    observer.planned(&questions);
    let mut nb = Journal::new(Notebook::new(task, questions, env, budget), observer);
    // `plan` ran before there was a notebook to count it in — it is what
    // produced the questions this notebook is built from. Every call after
    // this one goes through `Journal::phase_start` and counts itself.
    nb.spent.llm_calls = 1;

    // The one place every judge output gets checked against reality,
    // regardless of which Judge impl produced it — a hallucinated id from
    // HttpJudge and a typo in a hand-scripted MockJudge test both get
    // caught the same way.
    let known_ids: HashSet<String> = cues.iter().map(|c| c.id.clone()).collect();

    // Adjacency, read once from the cues already in memory rather than
    // through `Knowledge::neighbors` at each use. Nothing in a walk writes
    // to the store, so this snapshot can't go stale mid-run, and the two
    // call sites below are both inside the open loop — a `neighbors()` call
    // there is a directory read per lookup, which a run producing many
    // edge proposals would feel.
    //
    // Built symmetrically: `link` already writes both directions, but a
    // hand-edited cue file with a one-sided edge shouldn't make the
    // redundancy check below depend on which endpoint the model named first.
    let mut adjacent: HashMap<&str, HashSet<&str>> = HashMap::new();
    for cue in &cues {
        for target in cue.edges.values().flatten() {
            adjacent.entry(cue.id.as_str()).or_default().insert(target.as_str());
            adjacent.entry(target.as_str()).or_default().insert(cue.id.as_str());
        }
    }
    let by_id: HashMap<&str, &knowledge_core::Cue> =
        cues.iter().map(|c| (c.id.as_str(), c)).collect();

    // Which cues `select_anchors` is allowed to choose from — every cue in
    // the store under `WholeStore`, a retrieved shortlist otherwise.
    //
    // Deliberately outside `phase_start`: that counts an LLM call, and
    // retrieval isn't one. Counting it would inflate `spent.llm_calls` by
    // one per run, which is the direction nobody double-checks a cost
    // number in.
    //
    // An id that no longer resolves is dropped rather than fatal. A
    // retriever may be consulting an index that lags the cue files, and a
    // stale row there should cost one candidate, not the whole walk —
    // `known_ids` enforces the same rule on the judge's picks below.
    let candidate_ids =
        retriever.candidates(&nb.task, &nb.questions, &cues, (&nb.budget).into()).await?;
    // Narrowed through the options, with the *whole* store still passed in.
    // Handing over a pre-filtered slice instead would list the same cues but
    // resolve every edge leaving the shortlist as `(?)`, stripping the
    // listing of the one thing that says where an anchor leads — and doing
    // it in proportion to how much the shortlist narrowed, so it would be
    // near-total exactly where retrieval is worth having.
    //
    // An id that no longer resolves is simply not listed, which is the same
    // outcome the old lookup gave it.
    let opts = CueIndexOptions {
        only: Some(candidate_ids.into_iter().collect()),
        ..CueIndexOptions::default()
    };
    let index_text = render::cue_index(&cues, &opts);
    let anchors = {
        nb.phase_start(&Phase::Anchoring);
        let chosen =
            judge.select_anchors(&nb.task, &nb.questions, &index_text, &nb.budget).await;
        nb.phase_done(&Phase::Anchoring);
        chosen?
    };

    // Anchors are the one frontier the beam never used to touch: every
    // later round is capped at `beam_width`, but round 1 opened however
    // many ids came back. That made the least-informed decision in the walk
    // also the widest one. Each pick now has to survive the same questions
    // a scored candidate would — is it real, what is it for, and is there
    // room — before it costs an open.
    let mut anchor_cues: Vec<String> = Vec::new();
    let mut seen_anchors: HashSet<String> = HashSet::new();
    for pick in anchors.picks {
        if !known_ids.contains(&pick.cue) {
            nb.record(TraceEvent::Skipped {
                cue: pick.cue,
                why: "judge selected an anchor that isn't a real cue id".to_string(),
                stage: SkipStage::Index,
            });
            continue;
        }
        // The filter that does the work. "Seems related to the task" is not
        // a claim that can be checked, so a cue that only ever looked
        // topical used to sail through and get read in full. Naming a
        // question is a claim, and a pick that won't make one is the pick
        // worth losing.
        let Some(question_idx) = pick.question_idx else {
            nb.record(TraceEvent::Skipped {
                cue: pick.cue,
                why: "anchor doesn't say which question it serves".to_string(),
                stage: SkipStage::Index,
            });
            continue;
        };
        if question_idx >= nb.questions.len() {
            nb.record(TraceEvent::Skipped {
                cue: pick.cue,
                why: format!("anchor names question Q{question_idx}, which doesn't exist"),
                stage: SkipStage::Index,
            });
            continue;
        }
        if pick.confidence < ANCHOR_CONFIDENCE_FLOOR {
            nb.record(TraceEvent::Skipped {
                cue: pick.cue,
                why: format!(
                    "anchor confidence {:.2} is below the floor of {ANCHOR_CONFIDENCE_FLOOR:.2}",
                    pick.confidence
                ),
                stage: SkipStage::Index,
            });
            continue;
        }
        if !seen_anchors.insert(pick.cue.clone()) {
            continue;
        }
        if anchor_cues.len() >= nb.budget.beam_width {
            nb.record(TraceEvent::Skipped {
                cue: pick.cue,
                why: "more anchors than the beam is wide".to_string(),
                stage: SkipStage::Frontier,
            });
            continue;
        }
        anchor_cues.push(pick.cue);
    }
    nb.record(TraceEvent::Anchored {
        cues: anchor_cues.clone(),
        considered: anchors.considered,
        why: anchors.why,
    });

    let mut frontier: Vec<String> = anchor_cues;
    let mut visited: HashSet<String> = HashSet::new();
    let mut proposal_drops = ProposalDrops::default();

    loop {
        if frontier.is_empty() {
            nb.record(TraceEvent::Done { reason: DoneReason::NoGain });
            break;
        }
        // No separate "budget already exhausted" check here: the only way
        // back to the top of the loop is falling through the post-round
        // budget check below without breaking, which already guarantees
        // there's a round left to run.
        let round = nb.spent.rounds + 1;

        let mut next_candidates: Vec<FrontierCandidate> = Vec::new();
        // Findings this round actually absorbed — dives included, and after
        // every drop. What `Budget::require_progress` reads.
        let entries_before_round = nb.entries.len();

        for cue_id in std::mem::take(&mut frontier) {
            if visited.contains(&cue_id) {
                nb.record(TraceEvent::Skipped {
                    cue: cue_id,
                    why: "already visited".to_string(),
                    stage: SkipStage::Index,
                });
                continue;
            }
            if nb.spent.opens >= nb.budget.max_opens {
                nb.record(TraceEvent::Skipped {
                    cue: cue_id,
                    why: "open budget exhausted".to_string(),
                    stage: SkipStage::Index,
                });
                continue;
            }
            visited.insert(cue_id.clone());

            let cue = knowledge.load_cue(&cue_id)?;
            let ctxs = knowledge.get_context(&cue_id)?;
            let edges = knowledge.neighbors(&cue_id, None)?;
            let cue_md = render::context(&cue, &ctxs, &edges, render::Layout::Table);

            let view = summary(&nb);
            let decision = {
                let phase = Phase::Extracting { cue: cue_id.clone() };
                nb.phase_start(&phase);
                let extracted = judge.extract(&view, &cue_md).await;
                nb.phase_done(&phase);
                extracted?
            };

            // The judge isn't trusted to echo the cue id correctly (or at
            // all) — walk() already knows which cue this is.
            let mut entries = decision.entries;
            for e in &mut entries {
                e.cue_id = cue_id.clone();
            }
            // An out-of-range question_idx would otherwise absorb into
            // nowhere (Notebook::absorb's questions.get_mut just silently
            // no-ops) and the entry would render under no question at all.
            let question_count = nb.questions.len();
            retain_noting(&mut entries, &nb, &cue_id, "with an out-of-range question_idx", |e| {
                e.question_idx < question_count
            });

            // extract is never shown a source's real text (see
            // EXTRACT_SYSTEM), so it has no basis to produce a
            // GroundTruth-origin entry — that only ever comes from
            // examine_source, constructed below, never trusted from here.
            retain_noting(
                &mut entries,
                &nb,
                &cue_id,
                "claiming ground_truth origin directly from extract",
                |e| !matches!(e.from, Origin::GroundTruth { .. }),
            );

            // The prompt already asks extract not to restate a finding the
            // notebook has for that question (see EXTRACT_SYSTEM); it does
            // it anyway, and two cues genuinely covering the same ground
            // will produce the same finding twice even from a model that's
            // following instructions. This is the layer that actually holds.
            // Not a `retain` — deciding whether an entry is a repeat needs
            // the ones already kept from this same batch, not just the
            // notebook.
            let offered = entries.len();
            let entries = nb.novel(entries);
            nb.note_dropped(&cue_id, offered - entries.len(), "restating a finding already in the notebook");

            let kept = entries.len();
            let questions_hit: Vec<usize> = entries.iter().map(|e| e.question_idx).collect();
            nb.absorb(entries);
            nb.spent.opens += 1;
            nb.record(TraceEvent::Opened { cue: cue_id.clone(), round, kept, questions_hit });

            for d in decision.descend {
                if nb.spent.descents >= nb.budget.max_descents {
                    break;
                }
                nb.spent.descents += 1;
                nb.record(TraceEvent::Descended {
                    cue: cue_id.clone(),
                    ctx: d.ctx,
                    src: d.src,
                    why: d.why.clone(),
                });

                if !dive {
                    continue;
                }
                let source = match knowledge.get_source(&cue_id, d.ctx, d.src) {
                    Ok(s) => s,
                    Err(e) => {
                        nb.warn(format!(
                            "{cue_id}: failed to load source {}/{} for descend: {e}",
                            d.ctx, d.src
                        ));
                        continue;
                    }
                };
                let view = summary(&nb);
                let phase = Phase::Examining { cue: cue_id.clone(), ctx: d.ctx, src: d.src };
                nb.phase_start(&phase);
                let result = judge.examine_source(&view, &cue_md, &source.text, &d.why).await;
                nb.phase_done(&phase);
                let examined = match result {
                    Ok(e) => e,
                    Err(e) => {
                        nb.warn(format!(
                            "{cue_id}: examine_source failed for {}/{}: {e}",
                            d.ctx, d.src
                        ));
                        continue;
                    }
                };

                let raw_count = examined.findings.len();
                let findings: Vec<Entry> = examined
                    .findings
                    .into_iter()
                    .filter(|f| f.question_idx < question_count)
                    .map(|f| Entry {
                        question_idx: f.question_idx,
                        cue_id: cue_id.clone(),
                        text: f.text,
                        from: Origin::GroundTruth { ctx: d.ctx, src: d.src },
                        stale: f.stale,
                    })
                    .collect();
                nb.note_dropped(&cue_id, raw_count - findings.len(), "with an out-of-range question_idx");
                // Same dedupe as extract's, for the same reason — a dive
                // confirming a proposition usually restates it, and the
                // confirmation is only worth an entry if it says something
                // the paraphrase didn't.
                let offered = findings.len();
                let findings = nb.novel(findings);
                nb.note_dropped(&cue_id, offered - findings.len(), "restating a finding already in the notebook");
                nb.absorb(findings);
            }
            for m in decision.missing_edges {
                if !known_ids.contains(&m.a) || !known_ids.contains(&m.b) {
                    nb.warn(format!(
                        "dropped missing-edge note citing an unknown cue id: {} / {}",
                        m.a, m.b
                    ));
                    continue;
                }
                if m.a == m.b {
                    nb.warn(format!("dropped missing-edge note pointing a cue at itself: {}", m.a));
                    continue;
                }
                // Every proposal costs a human a yes/no, so the ones the
                // graph already answers shouldn't reach them. Two cues that
                // are already adjacent need no edge; two that share a
                // neighbor are already connected in two hops, and `extract`
                // noticing that path is not a missing edge — it's the graph
                // working. Both are checked here rather than at review time
                // so the trace itself stays honest about what was proposed.
                let empty = HashSet::new();
                let a_nb = adjacent.get(m.a.as_str()).unwrap_or(&empty);
                let b_nb = adjacent.get(m.b.as_str()).unwrap_or(&empty);
                if a_nb.contains(m.b.as_str()) {
                    proposal_drops.already_adjacent += 1;
                    continue;
                }
                if !a_nb.is_disjoint(b_nb) {
                    proposal_drops.common_neighbor += 1;
                    continue;
                }
                nb.record(TraceEvent::MissingEdge { a: m.a, b: m.b, why: m.why });
            }

            for n in edges {
                // Already-visited neighbors are dropped here, silently.
                // They used to fall through to the dedup pass below and get
                // a Skipped record each time, which meant a well-connected
                // cue appeared in the trace once per neighbor that pointed
                // back at it — noise, since "we already opened it" answers
                // "why wasn't this followed" completely and the Opened
                // record already says so.
                if visited.contains(&n.id) {
                    continue;
                }

                // A superseded cue is never opened and never scored: its
                // claim has been replaced, and spending a beam slot to read
                // the outdated version is exactly the mistake the status is
                // there to prevent. But it isn't a dead end either — the
                // live successor is usually what the walk was reaching for,
                // and dropping the neighbor outright severs the only path
                // to it. So resolve through: follow the superseded_by edge
                // one hop and offer the successor as the candidate instead.
                //
                // One hop, deliberately: a chain of supersessions would
                // otherwise be walked to its end inside the expand step,
                // off-budget and unscored. If the successor is itself
                // superseded, it comes back as a candidate, gets skipped on
                // the next round's expansion, and resolves one more hop
                // then — paced by the walk instead of racing ahead of it.
                if n.status == Status::Superseded {
                    nb.record(TraceEvent::Skipped {
                        cue: n.id.clone(),
                        why: "superseded — resolving to its successor instead".to_string(),
                        stage: SkipStage::Index,
                    });
                    let successors = by_id
                        .get(n.id.as_str())
                        .and_then(|c| c.edges.get(&EdgeType::SupersededBy))
                        .map(Vec::as_slice)
                        .unwrap_or_default();
                    for succ in successors {
                        // `neighbors()` used to resolve each target by
                        // loading it, so a target that didn't exist failed
                        // loudly right here. Reading the id list off the
                        // snapshot skips that, so check it explicitly —
                        // otherwise a dangling edge would be offered as a
                        // candidate and blow up on `load_cue` a round later.
                        if visited.contains(succ) || !known_ids.contains(succ) {
                            continue;
                        }
                        // The successor's own claim/kind/status, not the
                        // superseded cue's — the whole point of resolving
                        // through is that the stale cue is not what's
                        // being offered.
                        let Some(target) = by_id.get(succ.as_str()) else { continue };
                        next_candidates.push(FrontierCandidate {
                            cue: succ.clone(),
                            from: cue_id.clone(),
                            via: EdgeType::SupersededBy,
                            kind: target.kind,
                            status: target.status,
                            claim: target.claim.clone(),
                            unvisited: unvisited_neighbours(&adjacent, &visited, succ),
                        });
                    }
                    continue;
                }

                let unvisited = unvisited_neighbours(&adjacent, &visited, &n.id);
                // `Neighbor` carries status but not kind, and both come off
                // the snapshot anyway, so take them from one place.
                let Some(target) = by_id.get(n.id.as_str()) else {
                    // Can't happen — every edge target exists (validation
                    // #3) and the snapshot is the same read. Skipping beats
                    // inventing a kind for a cue we can't see.
                    nb.warn(format!("{}: neighbour {} is not in the store snapshot", cue_id, n.id));
                    continue;
                };
                next_candidates.push(FrontierCandidate {
                    cue: n.id,
                    from: cue_id.clone(),
                    via: n.ty,
                    kind: target.kind,
                    status: target.status,
                    claim: n.claim,
                    unvisited,
                });
            }
        }

        nb.spent.rounds += 1;

        // check_done runs before the budget cutoff, not after, so a walk
        // that legitimately finishes on its last allowed round is recorded
        // as Answered/NoGain — not misattributed to Budget just because
        // there happened to be no rounds left to confirm it further.
        let kept_this_round = nb.entries.len() - entries_before_round;

        // Two reasons not to ask, and neither spends the call.
        //
        // Below the floor: a walk that stops after two opens on a store of
        // thirty cues has almost certainly stopped too early.
        //
        // Still productive: the round just finished added findings, so the
        // walk is demonstrably still paying and there is nothing to weigh
        // yet. Only a round that added nothing is evidence it has stopped,
        // and that is the round the judge gets asked about.
        let below_floor = nb.spent.rounds < nb.budget.min_rounds;
        let still_productive = nb.budget.require_progress && kept_this_round > 0;
        let done = if below_floor || still_productive {
            DoneDecision { done: false, reason: None }
        } else {
            nb.phase_start(&Phase::CheckingDone);
            let verdict = judge.check_done(&summary(&nb)).await;
            nb.phase_done(&Phase::CheckingDone);
            verdict?
        };
        if done.done {
            // One structural veto over the judge's verdict — see
            // `unanswerable_current_state`. Bounded by the budget below, so
            // a store that genuinely holds no outcome cue runs out rather
            // than looping.
            match unanswerable_current_state(&nb, &by_id) {
                Some((question_idx, why)) => {
                    nb.warn(format!("judge said done; holding open — Q{question_idx} {why}"));
                    nb.record(TraceEvent::HeldOpen { question_idx, why });
                }
                None => {
                    nb.record(TraceEvent::Done {
                        reason: done.reason.unwrap_or(DoneReason::Answered),
                    });
                    break;
                }
            }
        }
        if nb.spent.rounds >= nb.budget.max_rounds {
            nb.record(TraceEvent::Done { reason: DoneReason::Budget });
            break;
        }

        // The backstop for what the collection loop above can't catch: a
        // cue offered by two different opens in the same round, or one
        // collected early in a round and then visited later in it. Both are
        // dropped without a trace record for the same reason the collection
        // loop drops visited neighbors silently — there's no decision here
        // worth auditing, only a candidate list with duplicates in it.
        let mut seen: HashSet<String> = HashSet::new();
        let mut deduped: Vec<FrontierCandidate> = Vec::new();
        for c in next_candidates {
            if visited.contains(&c.cue) || !seen.insert(c.cue.clone()) {
                continue;
            }
            deduped.push(c);
        }

        if deduped.is_empty() {
            nb.record(TraceEvent::Done { reason: DoneReason::NoGain });
            break;
        }

        let scored = {
            let phase = Phase::Scoring { candidates: deduped.len() };
            nb.phase_start(&phase);
            let verdict = judge.score_frontier(&summary(&nb), &deduped, &nb.budget).await;
            nb.phase_done(&phase);
            verdict?
        };

        // The two assessments become one comparable number here, not in
        // the judge — the weight depends on how much of the notebook is
        // still open, which the scoring call is never told.
        let weight = reach_weight(
            nb.questions.iter().filter(|q| q.answered).count(),
            nb.questions.len(),
        );
        let offered_by_id: HashMap<&str, &FrontierCandidate> =
            deduped.iter().map(|c| (c.cue.as_str(), c)).collect();
        let scored_candidates: Vec<Candidate> = scored
            .candidates
            .iter()
            .filter_map(|a| {
                // from/via are taken from what the walk offered rather than
                // from the judge, so a trace can't record an edge that was
                // never traversed.
                offered_by_id.get(a.cue.as_str()).map(|offered| Candidate {
                    cue: a.cue.clone(),
                    from: offered.from.clone(),
                    via: offered.via,
                    relevance: a.relevance.clamp(0.0, 1.0),
                    reach: a.reach.clamp(0.0, 1.0),
                    score: combined_score(a.relevance, a.reach, weight),
                    why: a.why.clone(),
                })
            })
            .collect();
        let score_of: HashMap<&str, f32> =
            scored_candidates.iter().map(|c| (c.cue.as_str(), c.score)).collect();

        // `taken` is validated and capped here rather than trusted from the
        // judge: a hallucinated id that was never offered as a candidate,
        // or more ids than the beam width allows, would otherwise flow
        // straight into next round's frontier and walk() would try to open
        // a cue that doesn't exist.
        let candidate_ids: HashSet<&str> = deduped.iter().map(|c| c.cue.as_str()).collect();
        // Ranked by the combined score before the beam width is applied,
        // rather than kept in the order the judge listed them. When the
        // judge takes more than the beam holds, this is where the gate
        // bites: the picks that survive are the ones relevance actually
        // supports, not the ones that happened to be named first.
        let mut ranked_taken: Vec<&String> = scored.taken.iter().collect();
        ranked_taken.sort_by(|a, b| {
            let (a, b) = (
                score_of.get(a.as_str()).copied().unwrap_or(0.0),
                score_of.get(b.as_str()).copied().unwrap_or(0.0),
            );
            b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut taken: Vec<String> = Vec::new();
        let mut seen_taken: HashSet<String> = HashSet::new();
        for id in ranked_taken {
            if !candidate_ids.contains(id.as_str()) {
                nb.record(TraceEvent::Skipped {
                    cue: id.clone(),
                    why: "judge marked as taken but it wasn't offered as a candidate".to_string(),
                    stage: SkipStage::Index,
                });
                continue;
            }
            if !seen_taken.insert(id.clone()) {
                continue;
            }
            if taken.len() >= nb.budget.beam_width {
                nb.record(TraceEvent::Skipped {
                    cue: id.clone(),
                    why: "beam width exceeded".to_string(),
                    stage: SkipStage::Frontier,
                });
                continue;
            }
            taken.push(id.clone());
        }

        // Scores naming cues that were never offered are dropped before
        // they reach here (see HttpJudge::score_frontier), silently.
        // Silently is the problem: a judge that answers about cues it saw
        // earlier in the view rather than about the candidate listing
        // loses its whole answer on the way in, and what arrives looks
        // exactly like careful restraint.
        let unscored = deduped.len().saturating_sub(scored.candidates.len());
        if unscored > 0 {
            nb.warn(format!(
                "round {round}: judge returned no score for {unscored} of {} offered candidate(s)",
                deduped.len()
            ));
        }

        // Telling "weighed them and chose none" apart from "never engaged
        // with the list". Both arrive as an empty `taken`, and reading the
        // second as the first ends the walk at NoGain with live candidates
        // still on the table — a walk that dies in round 1 holding an
        // unopened frontier.
        //
        // Restraint means scoring the candidates and naming none. Scoring
        // nothing that was offered, or naming only cues that weren't, is a
        // non-answer, and the walk should not call its own frontier
        // exhausted on the strength of one.
        let judge_engaged = !scored.candidates.is_empty() && scored.taken.is_empty();
        if taken.is_empty() && !judge_engaged && !deduped.is_empty() {
            nb.warn(format!(
                "round {round}: judge scored none of the {} offered candidate(s) — following the first {} in edge order rather than ending the walk on an unusable answer",
                deduped.len(),
                nb.budget.beam_width.min(deduped.len()),
            ));
            // No scores to rank by, so this is the walk a scorer-less
            // breadth-first traversal would have made: take the frontier in
            // the order the graph produced it. Deliberately not a retry —
            // one bad answer is cheap, and a retry loop spends budget on a
            // judge that may fail the same way twice.
            taken = deduped.iter().take(nb.budget.beam_width).map(|c| c.cue.clone()).collect();
        }

        let taken_set: HashSet<&str> = taken.iter().map(|s| s.as_str()).collect();
        for c in &scored.candidates {
            if !taken_set.contains(c.cue.as_str()) {
                nb.record(TraceEvent::Skipped {
                    cue: c.cue.clone(),
                    why: "scored below beam width".to_string(),
                    stage: SkipStage::Frontier,
                });
            }
        }
        nb.record(TraceEvent::Scored {
            round,
            offered: deduped.len(),
            candidates: scored_candidates,
            taken: taken.clone(),
        });
        frontier = taken;
    }

    if proposal_drops.already_adjacent + proposal_drops.common_neighbor > 0 {
        nb.warn(format!(
            "dropped {} redundant edge proposal(s): {} already adjacent, {} already connected through a common neighbor",
            proposal_drops.already_adjacent + proposal_drops.common_neighbor,
            proposal_drops.already_adjacent,
            proposal_drops.common_neighbor,
        ));
    }

    nb.finished_at = Some(Utc::now());
    Ok(nb.into_notebook())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judge::{
        AnchorDecision, AnchorPick, CandidateAssessment, DescendTrigger, DoneDecision, ExamineDecision,
        ExaminedFinding,
        ExtractDecision, MissingEdgeNote, MockJudge, ScoreDecision,
    };
    use knowledge_core::context::{Confidence, Context, Meta, Proposition, Source, SourceRole};
    use knowledge_core::cue::{Kind, Status, Validity};
    use knowledge_core::notebook::{Candidate, Question};
    use crate::observer::{Phase, WalkObserver};
    use knowledge_core::{Cue, EdgeType, Entry, Origin};
    use std::collections::HashMap;
    use tempfile::TempDir;

    fn init_store() -> (TempDir, std::path::PathBuf) {
        let dir = TempDir::new().expect("tempdir");
        let root = dir.path().to_path_buf();
        Knowledge::init(&root, Actor::Walker).expect("init");
        (dir, root)
    }

    fn add_cue(k: &mut Knowledge, claim: &str) -> String {
        let id = k.next_id().expect("next_id");
        let cue = Cue {
            id: id.clone(),
            claim: claim.to_string(),
            kind: Kind::Observation,
            status: Status::Open,
            valid: Validity::Timeless,
            context_path: Vec::new(),
            edges: HashMap::new(),
        };
        k.add_cue(cue).expect("add_cue");
        id
    }

    fn add_kinded_cue(k: &mut Knowledge, claim: &str, kind: Kind, status: Status) -> String {
        let id = k.next_id().expect("next_id");
        k.add_cue(Cue {
            id: id.clone(),
            claim: claim.to_string(),
            kind,
            status,
            valid: Validity::Timeless,
            context_path: Vec::new(),
            edges: HashMap::new(),
        })
        .expect("add_cue");
        id
    }

    fn budget(max_rounds: usize) -> Budget {
        Budget { max_rounds, beam_width: 2, max_opens: 10, max_descents: 5, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None }
    }

    fn env() -> Env {
        Env {
            model: "test".to_string(),
            prompt_version: "v1".to_string(),
            store_cue_count: 0,
            store_index_hash: "hash".to_string(),
        }
    }

    /// Like `add_cue`, but attaches a real context with one ground-truth
    /// source, so `get_source`/dive has something real to fetch.
    fn add_cue_with_source(k: &mut Knowledge, claim: &str, source_text: &str) -> String {
        let id = add_cue(k, claim);
        let mut cue = k.load_cue(&id).expect("load_cue");
        let context = Context {
            cue_id: String::new(),
            meta: Meta {
                confidence: Confidence::High,
                constraints: vec![],
                verified_by: None,
                owners: vec![],
                written_at: Utc::now(),
            },
            propositions: vec![Proposition { text: "a paraphrase".to_string(), src: 0, current: true }],
            ground_truth: vec![Source {
                origin: "test-source".to_string(),
                author: None,
                date: Utc::now(),
                role: SourceRole::Discussion,
                text: source_text.to_string(),
            }],
        };
        k.attach_context(&mut cue, context).expect("attach_context");
        k.update_cue(cue).expect("update_cue");
        id
    }

    /// A superseded cue and the live cue that replaced it, wired up the
    /// way the store's validation insists on: closed window, real
    /// `SupersededBy` edge, and the edge written before the status flips
    /// (a cue can't be marked Superseded until its replacement exists).
    /// Returns `(old_id, successor_id)`.
    fn add_superseded_pair(k: &mut Knowledge, old_claim: &str, new_claim: &str) -> (String, String) {
        let successor = add_cue(k, new_claim);

        let old_id = k.next_id().expect("next_id");
        let start = Utc::now() - chrono::Duration::days(30);
        let cue = Cue {
            id: old_id.clone(),
            claim: old_claim.to_string(),
            kind: Kind::Observation,
            status: Status::Open,
            valid: Validity::Window { start, end: Some(Utc::now()) },
            context_path: Vec::new(),
            edges: HashMap::new(),
        };
        k.add_cue(cue).expect("add_cue");

        k.link(&old_id, EdgeType::SupersededBy, &successor).expect("link superseded_by");
        let mut old = k.load_cue(&old_id).expect("load_cue");
        old.status = Status::Superseded;
        k.update_cue(old).expect("update_cue");

        (old_id, successor)
    }

    /// A confident anchor that names Q0 — what a well-behaved judge returns.
    /// Tests that care about a specific rule build the pick by hand instead.
    fn anchor(cue: &str) -> AnchorPick {
        AnchorPick { cue: cue.to_string(), question_idx: Some(0), confidence: 0.9 }
    }

    fn entry(question_idx: usize, cue_id: &str, text: &str) -> Entry {
        Entry {
            question_idx,
            cue_id: cue_id.to_string(),
            text: text.to_string(),
            from: Origin::Proposition { ctx: 0, src: 0 },
            stale: false,
        }
    }

    #[tokio::test]
    async fn stops_when_check_done_says_done() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n1, "found x")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert_eq!(nb.entries.len(), 1);
        assert!(nb.questions[0].answered);
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::Answered }
        )));
        // score_frontier was never scripted; if walk() had called it,
        // MockJudge would have panicked before we got here.
    }

    #[tokio::test]
    async fn stops_at_max_rounds_budget() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        // check_done still runs on the last allowed round (it's asked
        // before the budget gate, not after) — it says "not done", so the
        // budget gate is what actually ends the walk. score_frontier is
        // never reached.
        judge.push_done(DoneDecision { done: false, reason: None });

        let nb = walk(&root, "task".to_string(), budget(1), &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::Budget }
        )));
        assert_eq!(nb.spent.rounds, 1);
    }

    #[test]
    fn relevance_gates_so_reach_can_amplify_but_never_substitute() {
        // The case this exists for: a thin cue with an inviting
        // neighbourhood. At full reach weight it still can't clear ~0.36.
        let thin = combined_score(0.2, 1.0, MAX_REACH_WEIGHT);
        assert!(thin <= 0.37, "{thin}");

        // And the case it must not break: a hub whose claim restates the
        // notebook is unoriginal, not irrelevant. High relevance plus high
        // reach still scores high — that was the whole point of adding
        // reachability, and gating must not undo it.
        let hub = combined_score(0.9, 1.0, MAX_REACH_WEIGHT);
        assert!(hub > 1.5, "{hub}");
        assert!(hub > thin * 4.0, "a real hub must not be held down with the tombstones");
    }

    #[test]
    fn reach_cannot_rescue_a_candidate_with_no_relevance_at_all() {
        assert_eq!(combined_score(0.0, 1.0, MAX_REACH_WEIGHT), 0.0);
    }

    #[test]
    fn reach_weight_decays_as_the_notebook_fills() {
        assert_eq!(reach_weight(0, 4), MAX_REACH_WEIGHT, "nothing answered: explore freely");
        assert_eq!(reach_weight(2, 4), MAX_REACH_WEIGHT / 2.0);
        assert_eq!(reach_weight(4, 4), 0.0, "everything answered: reach buys nothing");
    }

    #[test]
    fn an_empty_question_list_does_not_divide_by_zero() {
        assert_eq!(reach_weight(0, 0), 0.0);
        assert!(!reach_weight(0, 0).is_nan());
    }

    #[test]
    fn the_same_candidate_scores_lower_late_than_early() {
        // Rounds 1-2 used reachability correctly; rounds 3-4 used it to
        // wander. Identical assessment, different point in the walk.
        let early = combined_score(0.2, 0.9, reach_weight(0, 4));
        let late = combined_score(0.2, 0.9, reach_weight(4, 4));
        assert!(early > late, "{early} vs {late}");
        assert_eq!(late, 0.2, "with nothing left to reach toward, only relevance remains");
    }

    #[test]
    fn assessments_out_of_range_cannot_outrank_honest_ones() {
        // The numbers come from a model. An unclamped relevance of 5.0
        // would sail past every candidate that answered in good faith.
        let liar = combined_score(5.0, 5.0, MAX_REACH_WEIGHT);
        let honest = combined_score(1.0, 1.0, MAX_REACH_WEIGHT);
        assert_eq!(liar, honest);
    }

    #[tokio::test]
    async fn a_thin_candidate_is_outranked_by_a_relevant_one_within_the_beam() {
        // Both are taken by the judge, the beam holds one. The gate decides
        // which survives — and it must not be "whichever was listed first".
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let thin = add_cue(&mut k, "tombstone, unrelated subject");
        let solid = add_cue(&mut k, "directly on the question");
        k.link(&n1, EdgeType::Related, &thin).unwrap();
        k.link(&n1, EdgeType::Related, &solid).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![
                // Listed first, and justified entirely on where it leads.
                CandidateAssessment { cue: thin.clone(), relevance: 0.2, reach: 1.0, why: String::new() },
                CandidateAssessment { cue: solid.clone(), relevance: 0.8, reach: 0.0, why: String::new() },
            ],
            taken: vec![thin.clone(), solid.clone()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut budget = budget(3);
        budget.beam_width = 1;
        let nb = walk(&root, "task".to_string(), budget, &judge, env(), false).await.unwrap();

        let opened: Vec<&str> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Opened { cue, .. } => Some(cue.as_str()),
                _ => None,
            })
            .collect();
        assert!(opened.contains(&solid.as_str()), "the relevant cue won the beam: {opened:?}");
        assert!(!opened.contains(&thin.as_str()), "the thin one lost it: {opened:?}");
    }

    #[tokio::test]
    async fn the_trace_records_both_judgments_not_just_the_combined_score() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment {
                cue: n2.clone(),
                relevance: 0.25,
                reach: 1.0,
                why: "only a route".to_string(),
            }],
            taken: vec![],
        });

        let nb = walk(&root, "task".to_string(), budget(2), &judge, env(), false).await.unwrap();

        let scored: Vec<&Candidate> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Scored { candidates, .. } => Some(candidates),
                _ => None,
            })
            .flatten()
            .collect();
        let c = scored.first().expect("one candidate was scored");
        // Both halves survive into the trace: the diagnostic is being able
        // to see that a 0.45 was a 0.25 relevance lifted by its neighbours,
        // rather than a genuinely middling cue.
        assert_eq!(c.relevance, 0.25);
        assert_eq!(c.reach, 1.0);
        assert!((c.score - 0.45).abs() < 0.001, "0.25 * (1 + 0.8 * 1.0) = 0.45, got {}", c.score);
        // from/via come from the walk, never from the judge.
        assert_eq!(c.from, n1);
    }

    #[tokio::test]
    async fn anchoring_nothing_is_a_clean_walk_not_a_failure() {
        // A task the store genuinely has nothing on. Finding nothing is the
        // correct answer, so it has to come back as a finished walk with an
        // empty notebook — not an error, and not one hopeful cue read in
        // full to avoid returning empty-handed.
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        add_cue(&mut k, "something unrelated");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![],
            considered: 1,
            why: "nothing in the listing bears on the question".to_string(),
        });

        let nb = walk(&root, "task".to_string(), budget(3), &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.opens, 0, "nothing was read");
        assert!(nb.entries.is_empty());
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Anchored { cues, .. } if cues.is_empty()
        )), "the empty anchoring is on the record, with the judge's reason");
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::NoGain }
        )));
        // extract/score/check_done were never scripted — MockJudge would
        // have panicked had walk() reached for any of them.
        assert_eq!(judge.calls(), 2, "plan and select_anchors, and nothing after");
    }

    #[tokio::test]
    async fn anchors_below_the_confidence_floor_leave_the_walk_with_nothing() {
        // The same outcome reached the other way: the judge did name cues,
        // but nothing it named clears the bar. Dropping every pick must
        // land in the same place as being handed none — otherwise the floor
        // is only enforceable when the judge already agrees with it.
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "vaguely topical claim");
        let n2 = add_cue(&mut k, "another vaguely topical claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![
                AnchorPick { cue: n1, question_idx: Some(0), confidence: 0.2 },
                AnchorPick { cue: n2, question_idx: Some(0), confidence: 0.4 },
            ],
            considered: 2,
            why: "these look related but I'm not confident".to_string(),
        });

        let nb = walk(&root, "task".to_string(), budget(3), &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.opens, 0, "a hopeful anchor is not worth a full read");
        assert_eq!(
            nb.trace
                .iter()
                .filter(|t| matches!(
                    &t.event,
                    TraceEvent::Skipped { why, .. } if why.contains("below the floor")
                ))
                .count(),
            2,
            "and both are on the record with why they went"
        );
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::NoGain }
        )));
    }

    #[tokio::test]
    async fn every_judge_call_is_counted_in_spent_llm_calls() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });

        let nb = walk(&root, "task".to_string(), budget(1), &judge, env(), false).await.unwrap();

        // Against what the judge actually saw, not a hand-written number:
        // a walk that grows a seventh kind of call should fail here rather
        // than silently under-report the cost of every run after it.
        assert_eq!(
            nb.spent.llm_calls,
            judge.calls(),
            "spent.llm_calls must account for every judge call"
        );
        assert!(nb.spent.llm_calls > 0, "and it must not be the zero it used to always be");
    }

    #[tokio::test]
    async fn the_planning_call_is_counted_even_though_it_precedes_the_notebook() {
        // `plan` runs before there's a Notebook to count it in — the one
        // call that can't count itself through `Journal::phase_start`.
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        // No anchors, so the walk stops immediately after planning and
        // anchoring — two calls, both before any round runs.
        judge.push_anchors(AnchorDecision {
            picks: vec![],
            considered: 1,
            why: "nothing worth opening".to_string(),
        });

        let nb = walk(&root, "task".to_string(), budget(1), &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.llm_calls, judge.calls());
        assert_eq!(nb.spent.llm_calls, 2, "plan and select_anchors");
    }

    #[tokio::test]
    async fn a_dive_counts_its_examine_call() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue_with_source(&mut k, "pool size", "the pool was hardcoded to 20");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![],
            descend: vec![DescendTrigger { ctx: 0, src: 0, why: "verbatim".to_string() }],
            missing_edges: vec![],
        });
        judge.push_examine(ExamineDecision { findings: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(2), &judge, env(), true).await.unwrap();

        assert_eq!(nb.spent.descents, 1, "the dive happened");
        assert_eq!(nb.spent.llm_calls, judge.calls(), "including the examine_source call");
    }

    #[tokio::test]
    async fn revisiting_a_cue_is_skipped_without_a_judge_call() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        let n3 = add_cue(&mut k, "third claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();
        k.link(&n2, EdgeType::Related, &n3).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        // Round 1: open n1 only.
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // n1's only neighbor is n2.
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: String::new() }],
            taken: vec![n2.clone()],
        });
        // Round 2: open n2, whose neighbors are n1 (visited) and n3 (new).
        // n1 is dropped while collecting neighbors, so it never reaches the
        // scorer; n3 is the only real candidate, scored but not taken so
        // the walk winds down naturally on an empty frontier rather than
        // needing another round scripted.
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n3.clone(), relevance: 0.1, reach: 0.0, why: String::new() }],
            taken: vec![],
        });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        let opened_n1: Vec<_> = nb
            .trace
            .iter()
            .filter(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n1))
            .collect();
        assert_eq!(opened_n1.len(), 1, "n1 should only be opened once");

        // n1 came back as a neighbor of n2 after already being opened. That
        // isn't a decision worth a trace record — "we already opened it"
        // is fully answered by the Opened event above — and recording it
        // once per back-pointing neighbor is what buried real skips in
        // noise. It should be gone entirely, not merely deduplicated.
        assert!(
            !nb.trace
                .iter()
                .any(|t| matches!(&t.event, TraceEvent::Skipped { cue, .. } if cue == &n1)),
            "an already-visited cue should be dropped silently, not traced"
        );
        // It also must not reach the scorer: MockJudge's round-2 script
        // offers n3 alone, and the assertions below hold only because n1
        // was never a candidate.
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Scored { candidates, .. }
                if candidates.len() == 1 && candidates[0].cue == n3
        )));
        // n3 was scored but never taken, so it never got opened either.
        assert!(!nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n3)));
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Done { reason: DoneReason::NoGain }
        )));
    }

    #[tokio::test]
    async fn scored_but_not_taken_becomes_frontier_skip() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        let n3 = add_cue(&mut k, "third claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();
        k.link(&n1, EdgeType::Related, &n3).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![
                CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: String::new() },
                CandidateAssessment { cue: n3.clone(), relevance: 0.1, reach: 0.0, why: String::new() },
            ],
            taken: vec![n2.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n2, "found via n2")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { cue, stage: SkipStage::Frontier, .. } if cue == &n3
        )));
        assert!(nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)));
        assert!(!nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n3)));
    }

    #[tokio::test]
    async fn hallucinated_and_overflowing_taken_ids_are_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        let n3 = add_cue(&mut k, "third claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();
        k.link(&n1, EdgeType::Related, &n3).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // beam_width is 1 below: taken claims both real candidates plus one
        // that was never offered at all.
        judge.push_score(ScoreDecision {
            candidates: vec![
                CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: String::new() },
                CandidateAssessment { cue: n3.clone(), relevance: 0.8, reach: 0.0, why: String::new() },
            ],
            taken: vec![n2.clone(), n3.clone(), "n099".to_string()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.beam_width = 1;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Skipped { cue, stage: SkipStage::Index, .. } if cue == "n099"
            )),
            "an id that was never a candidate should be dropped, not opened"
        );
        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Skipped { cue, stage: SkipStage::Frontier, .. } if cue == &n3
            )),
            "a real candidate beyond the beam width should still be capped"
        );
        assert!(nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)));
        assert!(!nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n3)));
    }

    #[tokio::test]
    async fn hallucinated_anchor_is_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1), anchor("n099")],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { cue, stage: SkipStage::Index, .. } if cue == "n099"
        )));
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Anchored { cues, .. } if cues.as_slice() == [n1.clone()]
        )));
        assert!(nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n1)));
    }

    #[tokio::test]
    async fn out_of_range_question_idx_entry_is_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n1, "in range"), entry(7, &n1, "out of range")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert_eq!(nb.entries.len(), 1, "the out-of-range entry should have been dropped");
        assert_eq!(nb.entries[0].text, "in range");
    }

    #[tokio::test]
    async fn missing_edge_citing_unknown_cue_is_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![],
            descend: vec![],
            missing_edges: vec![
                MissingEdgeNote { a: n1.clone(), b: n2.clone(), why: "real".to_string() },
                MissingEdgeNote { a: n1.clone(), b: "n099".to_string(), why: "fake".to_string() },
            ],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        let missing_edges =
            nb.trace.iter().filter(|t| matches!(t.event, TraceEvent::MissingEdge { .. })).count();
        assert_eq!(missing_edges, 1, "only the note citing two real cues should survive");
    }

    #[tokio::test]
    async fn answered_on_final_round_is_not_misreported_as_budget() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n1, "found it")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        // max_rounds = 1: the walk finishes exactly on the only round it's
        // allowed to run. check_done still gets asked before the budget
        // gate, so this should read as Answered, not Budget.
        let nb = walk(&root, "task".to_string(), budget(1), &judge, env(), false).await.unwrap();

        assert!(nb
            .trace
            .iter()
            .any(|t| matches!(t.event, TraceEvent::Done { reason: DoneReason::Answered })));
        assert!(!nb
            .trace
            .iter()
            .any(|t| matches!(t.event, TraceEvent::Done { reason: DoneReason::Budget })));
    }

    #[tokio::test]
    async fn dive_examines_source_and_absorbs_ground_truth_finding() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue_with_source(&mut k, "root claim", "the pool size was hardcoded to 20");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![],
            descend: vec![DescendTrigger { ctx: 0, src: 0, why: "exact wording matters".to_string() }],
            missing_edges: vec![],
        });
        judge.push_examine(ExamineDecision {
            findings: vec![ExaminedFinding {
                question_idx: 0,
                text: "confirmed: pool size hardcoded to 20".to_string(),
                stale: false,
            }],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), true).await.unwrap();

        assert_eq!(nb.entries.len(), 1);
        assert_eq!(nb.entries[0].text, "confirmed: pool size hardcoded to 20");
        assert_eq!(nb.entries[0].cue_id, n1);
        assert!(matches!(nb.entries[0].from, Origin::GroundTruth { ctx: 0, src: 0 }));
    }

    #[tokio::test]
    async fn without_dive_examine_source_is_never_called() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue_with_source(&mut k, "root claim", "the pool size was hardcoded to 20");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![],
            descend: vec![DescendTrigger { ctx: 0, src: 0, why: "exact wording matters".to_string() }],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        // dive: false — if walk() called examine_source anyway, MockJudge
        // would panic on the empty queue before we got here.
        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.entries.is_empty());
        assert!(nb
            .trace
            .iter()
            .any(|t| matches!(&t.event, TraceEvent::Descended { ctx: 0, src: 0, .. })));
    }

    #[tokio::test]
    async fn extract_cannot_claim_ground_truth_directly() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![Entry {
                question_idx: 0,
                cue_id: n1.clone(),
                text: "claims to be verbatim but was never shown any real text".to_string(),
                from: Origin::GroundTruth { ctx: 0, src: 0 },
                stale: false,
            }],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.entries.is_empty(), "a GroundTruth entry claimed directly from extract should be dropped");
    }

    #[tokio::test]
    async fn a_superseded_neighbor_resolves_to_its_successor_instead_of_being_scored() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let (old, successor) = add_superseded_pair(&mut k, "pool pinned at 20", "pool raised to 200");
        // n1 only knows about the outdated cue — the successor is reachable
        // only by resolving through the supersession.
        k.link(&n1, EdgeType::Related, &old).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // The successor is the only thing offered. If walk() had offered
        // `old` too, the assertion on candidates below would catch it.
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: successor.clone(), relevance: 0.9, reach: 0.0, why: String::new() }],
            taken: vec![successor.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &successor, "the pool cap is 200 now")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Skipped { cue, why, stage: SkipStage::Index }
                    if cue == &old && why.contains("superseded")
            )),
            "the superseded cue should be skipped with its own distinct reason"
        );
        assert!(
            !nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &old)),
            "a superseded cue should never be opened"
        );
        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Scored { candidates, .. }
                    if candidates.iter().all(|c| c.cue != old)
            )),
            "a superseded cue should never be scored either — it costs a beam slot"
        );
        assert!(
            nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &successor)),
            "the successor should have been reached through the supersession"
        );
        assert_eq!(nb.entries.len(), 1);
        assert_eq!(nb.entries[0].cue_id, successor);
    }

    #[tokio::test]
    async fn resolving_through_a_supersession_stops_after_one_hop() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        // A chain: mid is superseded by last, and old is superseded by mid.
        let (mid, last) = add_superseded_pair(&mut k, "pool pinned at 20", "pool raised to 200");
        let old_id = k.next_id().unwrap();
        let start = Utc::now() - chrono::Duration::days(90);
        k.add_cue(Cue {
            id: old_id.clone(),
            claim: "pool pinned at 5".to_string(),
            kind: Kind::Observation,
            status: Status::Open,
            valid: Validity::Window { start, end: Some(Utc::now() - chrono::Duration::days(60)) },
            context_path: Vec::new(),
            edges: HashMap::new(),
        })
        .unwrap();
        k.link(&old_id, EdgeType::SupersededBy, &mid).unwrap();
        let mut old = k.load_cue(&old_id).unwrap();
        old.status = Status::Superseded;
        k.update_cue(old).unwrap();
        k.link(&n1, EdgeType::Related, &old_id).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // One hop from `old` lands on `mid`, which is itself superseded —
        // it's offered as a candidate rather than resolved again in the
        // same expansion, and taking nothing ends the walk here.
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: mid.clone(), relevance: 0.5, reach: 0.0, why: String::new() }],
            taken: vec![],
        });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        let scored: Vec<&Candidate> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Scored { candidates, .. } => Some(candidates),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            scored.iter().any(|c| c.cue == mid),
            "one hop should land on the immediate successor: {scored:?}"
        );
        assert!(
            !scored.iter().any(|c| c.cue == last),
            "the chain should not be walked to its end inside a single expansion: {scored:?}"
        );
    }

    #[tokio::test]
    async fn a_finding_already_in_the_notebook_is_not_absorbed_twice() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![
                entry(0, &n1, "the connection pool was hardcoded to twenty"),
                // The same substance twice in one batch, reworded — dropped
                // against the first before either reaches the notebook.
                entry(0, &n1, "the connection pool was hardcoded to twenty, apparently"),
            ],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: String::new() }],
            taken: vec![n2.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![
                // A different cue restating what n1 already established.
                entry(0, &n2, "the connection pool was hardcoded to twenty"),
                entry(0, &n2, "nobody load tested the change before it shipped"),
            ],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert_eq!(nb.entries.len(), 2, "duplicates should have been dropped: {:?}", nb.entries);
        assert_eq!(nb.entries[0].text, "the connection pool was hardcoded to twenty");
        assert_eq!(nb.entries[1].text, "nobody load tested the change before it shipped");
        // `kept` in the trace reflects what actually landed, not what the
        // judge offered — otherwise a run that absorbed nothing new would
        // still read as productive.
        let kept: Vec<usize> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Opened { cue, kept, .. } if cue == &n2 => Some(*kept),
                _ => None,
            })
            .collect();
        assert_eq!(kept, vec![1]);
    }

    #[tokio::test]
    async fn the_same_finding_under_two_questions_is_kept_twice() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![
            Question { text: "q0".to_string(), answered: false, current_state: false },
            Question { text: "q1".to_string(), answered: false, current_state: false },
        ]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![
                entry(0, &n1, "the connection pool was hardcoded to twenty"),
                entry(1, &n1, "the connection pool was hardcoded to twenty"),
            ],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert_eq!(
            nb.entries.len(),
            2,
            "one sentence answering two different questions isn't a duplicate"
        );
    }

    #[tokio::test]
    async fn a_missing_edge_between_already_connected_cues_is_never_recorded() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let adjacent = add_cue(&mut k, "already linked to the root");
        let hub = add_cue(&mut k, "the shared neighbor");
        let via_hub = add_cue(&mut k, "reachable from the root through the hub");
        let unrelated = add_cue(&mut k, "connected to nothing the root touches");

        k.link(&n1, EdgeType::Related, &adjacent).unwrap();
        k.link(&n1, EdgeType::Related, &hub).unwrap();
        k.link(&hub, EdgeType::Related, &via_hub).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![],
            descend: vec![],
            missing_edges: vec![
                // Already adjacent — the edge it proposes exists.
                MissingEdgeNote {
                    a: n1.clone(),
                    b: adjacent.clone(),
                    why: "these look related".to_string(),
                },
                // Two hops apart through `hub` — the graph already connects
                // them, so this is the traversal working, not a gap in it.
                MissingEdgeNote {
                    a: n1.clone(),
                    b: via_hub.clone(),
                    why: "these look related".to_string(),
                },
                // A cue pointed at itself.
                MissingEdgeNote {
                    a: n1.clone(),
                    b: n1.clone(),
                    why: "nonsense".to_string(),
                },
                // Genuinely disconnected — this is the one worth a human's
                // attention, and the only one that should survive.
                MissingEdgeNote {
                    a: n1.clone(),
                    b: unrelated.clone(),
                    why: "these really do bear on each other".to_string(),
                },
            ],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        let recorded: Vec<(&String, &String)> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::MissingEdge { a, b, .. } => Some((a, b)),
                _ => None,
            })
            .collect();
        assert_eq!(recorded, vec![(&n1, &unrelated)], "only the genuinely disconnected pair survives");
    }

    /// Records everything it's told, so a test can assert the live view saw
    /// exactly what the finished notebook did.
    #[derive(Default)]
    struct Recorder {
        events: std::cell::RefCell<Vec<String>>,
        started: std::cell::RefCell<Vec<Phase>>,
        finished: std::cell::RefCell<Vec<Phase>>,
        questions: std::cell::Cell<usize>,
        budgets: std::cell::RefCell<Vec<(usize, usize)>>,
        warnings: std::cell::RefCell<Vec<String>>,
    }

    impl WalkObserver for Recorder {
        fn planned(&self, questions: &[Question]) {
            self.questions.set(questions.len());
        }
        fn phase_start(&self, phase: &Phase) {
            self.started.borrow_mut().push(phase.clone());
        }
        fn phase_done(&self, phase: &Phase) {
            self.finished.borrow_mut().push(phase.clone());
        }
        fn recorded(&self, event: &TraceEvent, nb: &Notebook) {
            self.events.borrow_mut().push(format!("{event:?}"));
            self.budgets.borrow_mut().push((nb.spent.opens, nb.spent.rounds));
        }
        fn warn(&self, message: &str) {
            self.warnings.borrow_mut().push(message.to_string());
        }
    }

    #[tokio::test]
    async fn the_observer_sees_every_event_the_notebook_keeps() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![
            Question { text: "q0".to_string(), answered: false, current_state: false },
            Question { text: "q1".to_string(), answered: false, current_state: false },
        ]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n1, "the pool was hardcoded to twenty")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: String::new() }],
            taken: vec![n2.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(1, &n2, "nobody load tested it")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let seen = Recorder::default();
        let nb = walk_with(&root, "task".to_string(), budget(5), &judge, env(), false, &WholeStore, &seen)
            .await
            .unwrap();

        // The whole point of routing this through `Journal::record` rather
        // than each call site: nothing can reach the trace without also
        // reaching the observer.
        let kept: Vec<String> = nb.trace.iter().map(|t| format!("{:?}", t.event)).collect();
        assert_eq!(*seen.events.borrow(), kept);

        assert_eq!(seen.questions.get(), 2, "planning is reported before a notebook exists");

        // A spinner keyed off phase_start must never be left spinning, so
        // every start has to be answered — including on the error paths.
        assert_eq!(seen.started.borrow().len(), seen.finished.borrow().len());
        assert_eq!(*seen.started.borrow(), *seen.finished.borrow());
        assert!(seen.started.borrow().contains(&Phase::Planning));
        assert!(seen.started.borrow().contains(&Phase::Anchoring));
        assert!(seen.started.borrow().contains(&Phase::Extracting { cue: n1.clone() }));
        assert!(seen.started.borrow().contains(&Phase::Scoring { candidates: 1 }));

        // Budget as it stood at each event, not just at the end — that's
        // what lets a display show consumption while the walk is running.
        let budgets = seen.budgets.borrow();
        assert_eq!(budgets.first(), Some(&(0, 0)), "nothing opened at the anchor event");
        assert_eq!(
            budgets.last(),
            Some(&(2, 2)),
            "the final Done event lands after the second round is counted"
        );
    }

    #[tokio::test]
    async fn warnings_reach_the_observer_instead_of_stderr() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n1, "in range"), entry(9, &n1, "out of range")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let seen = Recorder::default();
        walk_with(&root, "task".to_string(), budget(5), &judge, env(), false, &WholeStore, &seen).await.unwrap();

        // A display redraws a line in place; a stray eprintln! lands in the
        // middle of it. Every message the walk emits has to be routable.
        let warnings = seen.warnings.borrow();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("out-of-range question_idx"), "{warnings:?}");
    }

    #[tokio::test]
    async fn an_anchor_that_names_no_question_is_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let topical = add_cue(&mut k, "looks related, serves nothing");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![
                anchor(&n1),
                // The n024 case: confident, real, and unable to say what
                // it's for.
                AnchorPick { cue: topical.clone(), question_idx: None, confidence: 1.0 },
            ],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { cue, why, .. }
                if cue == &topical && why.contains("which question it serves")
        )));
        assert!(
            !nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &topical)),
            "an unjustified anchor should never cost an open"
        );
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Anchored { cues, .. } if cues.as_slice() == [n1.clone()]
        )));
    }

    #[tokio::test]
    async fn a_weak_or_misnumbered_anchor_is_dropped() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let unsure = add_cue(&mut k, "might be relevant");
        let misnumbered = add_cue(&mut k, "serves a question that doesn't exist");

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![
                anchor(&n1),
                AnchorPick { cue: unsure.clone(), question_idx: Some(0), confidence: 0.2 },
                AnchorPick { cue: misnumbered.clone(), question_idx: Some(7), confidence: 1.0 },
            ],
            considered: 3,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { cue, why, .. } if cue == &unsure && why.contains("below the floor")
        )));
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { cue, why, .. }
                if cue == &misnumbered && why.contains("doesn't exist")
        )));
        let opened: Vec<&String> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Opened { cue, .. } => Some(cue),
                _ => None,
            })
            .collect();
        assert_eq!(opened, vec![&n1]);
    }

    #[tokio::test]
    async fn anchors_are_capped_at_the_beam_width() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let cues: Vec<String> =
            (0..4).map(|i| add_cue(&mut k, &format!("claim {i}"))).collect();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: cues.iter().map(|c| anchor(c)).collect(),
            considered: 4,
            why: "all of them look good".to_string(),
        });
        // Only two extracts are scripted. A third open would panic on
        // MockJudge's empty queue, which is the assertion.
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        // budget() sets beam_width to 2.
        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.opens, 2, "round 1 should be as wide as every other round, not wider");
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Skipped { why, stage: SkipStage::Frontier, .. }
                if why.contains("more anchors than the beam is wide")
        )));
    }

    #[tokio::test]
    async fn candidates_carry_their_claim_and_how_much_they_open_up() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        // hub has three neighbours beyond the anchor; leaf has none.
        let anchor_cue = add_cue(&mut k, "the anchor");
        let hub = add_cue(&mut k, "a claim that restates what is already known");
        let leaf = add_cue(&mut k, "a dead end");
        let far: Vec<String> =
            (0..3).map(|i| add_cue(&mut k, &format!("behind the hub {i}"))).collect();
        k.link(&anchor_cue, EdgeType::Related, &hub).unwrap();
        k.link(&anchor_cue, EdgeType::Related, &leaf).unwrap();
        for f in &far {
            k.link(&hub, EdgeType::Related, f).unwrap();
        }

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&anchor_cue)],
            considered: 6,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // Scores both, takes neither — genuine restraint, which ends the
        // walk without tripping the unusable-answer fallback. Returning an
        // empty candidate list here would now be read as a non-answer and
        // the walk would carry on, which isn't what this test is about.
        judge.push_score(ScoreDecision {
            candidates: vec![
                CandidateAssessment { cue: hub.clone(), relevance: 0.4, reach: 0.0, why: "already covered".to_string() },
                CandidateAssessment { cue: leaf.clone(), relevance: 0.1, reach: 0.0, why: "dead end".to_string() },
            ],
            taken: vec![],
        });

        let _ = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        let seen = judge.seen_candidates.borrow();
        let offered = seen.first().expect("one scoring round");
        let hub_c = offered.iter().find(|c| c.cue == hub).expect("hub offered");
        let leaf_c = offered.iter().find(|c| c.cue == leaf).expect("leaf offered");

        // The claim is what the scorer was missing entirely — it had ids
        // and edge labels and nothing about what a cue actually says.
        assert_eq!(hub_c.claim, "a claim that restates what is already known");
        assert_eq!(leaf_c.claim, "a dead end");

        // The anchor is visited and must not count toward either.
        assert_eq!(hub_c.unvisited, 3, "the three cues only reachable through the hub");
        assert_eq!(leaf_c.unvisited, 0, "a dead end opens nothing");
    }

    #[tokio::test]
    async fn candidates_carry_kind_and_status_and_the_reason_reaches_the_trace() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let incident = add_kinded_cue(&mut k, "the outage", Kind::Incident, Status::Resolved);
        let issue = add_kinded_cue(&mut k, "still unexplained", Kind::OpenIssue, Status::Open);
        let obs = add_kinded_cue(&mut k, "a lesson already drawn", Kind::Observation, Status::Open);
        k.link(&incident, EdgeType::Related, &issue).unwrap();
        k.link(&incident, EdgeType::Related, &obs).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&incident)],
            considered: 3,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        judge.push_score(ScoreDecision {
            candidates: vec![
                CandidateAssessment { cue: issue.clone(), relevance: 0.9, reach: 0.0, why: "open issue, nothing in the notebook addresses it".to_string() },
                CandidateAssessment { cue: obs.clone(), relevance: 0.1, reach: 0.0, why: "restates the lesson already filed under Q0".to_string() },
            ],
            taken: vec![issue.clone()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        // What the scorer was actually shown. Without kind/status it can
        // only tell these two apart by their claims.
        let seen = judge.seen_candidates.borrow();
        let offered = seen.first().expect("one scoring round");
        let issue_c = offered.iter().find(|c| c.cue == issue).expect("issue offered");
        let obs_c = offered.iter().find(|c| c.cue == obs).expect("observation offered");
        assert_eq!((issue_c.kind, issue_c.status), (Kind::OpenIssue, Status::Open));
        assert_eq!((obs_c.kind, obs_c.status), (Kind::Observation, Status::Open));

        // And the reason survives into the saved trace, which is the only
        // place the losing candidate's rationale is recoverable at all.
        let scored: Vec<&Candidate> = nb
            .trace
            .iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Scored { candidates, .. } => Some(candidates),
                _ => None,
            })
            .flatten()
            .collect();
        let loser = scored.iter().find(|c| c.cue == obs).expect("the observation was scored");
        assert_eq!(loser.why, "restates the lesson already filed under Q0");
    }

    #[tokio::test]
    async fn a_scorer_naming_only_opened_cues_no_longer_collapses_the_frontier() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        // Two anchors with live neighbours behind them, as in the run that
        // ended "scored 0 candidates, following none".
        let n018 = add_cue(&mut k, "the cache incident");
        let n007 = add_cue(&mut k, "the concurrency decision");
        let behind_018 = add_cue(&mut k, "what the cache broke");
        let behind_007 = add_cue(&mut k, "what the decision left open");
        k.link(&n018, EdgeType::Related, &behind_018).unwrap();
        k.link(&n007, EdgeType::Related, &behind_007).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n018), anchor(&n007)],
            considered: 17,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // The observed failure: no scores at all, and `taken` naming the two
        // anchors it had just seen opened rather than anything offered.
        judge.push_score(ScoreDecision {
            candidates: vec![],
            taken: vec![n018.clone(), n007.clone()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let seen = Recorder::default();
        let nb = walk_with(&root, "task".to_string(), budget(5), &judge, env(), false, &WholeStore, &seen)
            .await
            .unwrap();

        // The frontier was full; the answer was empty. The trace has to be
        // able to say which.
        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Scored { offered, candidates, .. }
                    if *offered == 2 && candidates.is_empty()
            )),
            "the trace must distinguish a full frontier scored into nothing from an empty one"
        );
        for cue in [&behind_018, &behind_007] {
            assert!(
                nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue: c, .. } if c == cue)),
                "{cue} was live and should have been followed anyway"
            );
        }
        assert!(
            !nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::Done { reason: DoneReason::NoGain }
            )),
            "an unusable score is not grounds for calling the graph exhausted"
        );
        let warnings = seen.warnings.borrow();
        assert!(warnings.iter().any(|w| w.contains("no score for 2 of 2")), "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("following the first")), "{warnings:?}");
    }

    #[tokio::test]
    async fn a_judge_that_scores_them_and_takes_none_is_still_respected() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "a dead end");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: false, reason: None });
        // Engaged with the listing and declined it. The fallback must not
        // override that, or "nothing here is worth opening" becomes
        // unsayable.
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.05, reach: 0.0, why: "dead end, and the notebook already has this".to_string() }],
            taken: vec![],
        });

        let nb = walk(&root, "task".to_string(), budget(5), &judge, env(), false).await.unwrap();

        assert!(
            !nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)),
            "a candidate the judge scored and declined should stay closed"
        );
        assert!(nb.trace.iter().any(|t| matches!(
            &t.event,
            TraceEvent::Done { reason: DoneReason::NoGain }
        )));
    }

    fn current_state_question(text: &str) -> Question {
        Question { text: text.to_string(), answered: false, current_state: true }
    }

    #[tokio::test]
    async fn a_current_state_question_answered_only_by_a_diagnosis_holds_the_walk_open() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let observation = add_kinded_cue(&mut k, "clicks were undercounted", Kind::Observation, Status::Open);
        let fix = add_kinded_cue(&mut k, "counting moved to an atomic update", Kind::Fix, Status::Resolved);
        k.link(&observation, EdgeType::ResolvedBy, &fix).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![current_state_question("what was done about it?")]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&observation)],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &observation, "clicks were undercounted in the tested run")],
            descend: vec![],
            missing_edges: vec![],
        });
        // The judge is satisfied by the diagnosis alone. It shouldn't be:
        // an observation cannot say what was done about the thing observed.
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: fix.clone(), relevance: 0.9, reach: 0.0, why: "the fix itself".to_string() }],
            taken: vec![fix.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &fix, "the increment is now a single atomic update")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.min_rounds = 0;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert!(
            nb.trace.iter().any(|t| matches!(
                &t.event,
                TraceEvent::HeldOpen { question_idx: 0, why } if why.contains("current state")
            )),
            "the first `done` should have been overruled on provenance"
        );
        assert!(
            nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &fix)),
            "and the walk should have gone on to open the cue that can answer it"
        );
        // Second `done` stands: a Fix entry is now filed against it.
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::Answered }
        )));
    }

    #[tokio::test]
    async fn an_outcome_backed_current_state_question_is_not_held_open() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let fix = add_kinded_cue(&mut k, "counting moved to an atomic update", Kind::Fix, Status::Resolved);

        let mut judge = MockJudge::new();
        judge.push_plan(vec![current_state_question("what was done about it?")]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&fix)],
            considered: 1,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &fix, "the increment is now a single atomic update")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.min_rounds = 0;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert!(!nb.trace.iter().any(|t| matches!(t.event, TraceEvent::HeldOpen { .. })));
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::Answered }
        )));
    }

    #[tokio::test]
    async fn check_done_is_not_asked_below_the_min_rounds_floor() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 2,
            why: "start here".to_string(),
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        // No check_done scripted for round 1. If walk() asked, MockJudge
        // would panic on the empty queue — that's the assertion.
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: "unopened".to_string() }],
            taken: vec![n2.clone()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.min_rounds = 2;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.rounds, 2, "round 1 cannot end the walk");
        assert!(nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)));
    }

    #[tokio::test]
    async fn a_productive_round_is_never_asked_whether_it_should_stop() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let chain: Vec<String> = (0..3).map(|i| add_cue(&mut k, &format!("claim {i}"))).collect();
        for pair in chain.windows(2) {
            k.link(&pair[0], EdgeType::Related, &pair[1]).unwrap();
        }

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&chain[0])],
            considered: 3,
            why: "start here".to_string(),
        });
        // Round 1 keeps a finding, so check_done is not asked. Round 2 keeps
        // nothing, so it is — and says stop. Only one push_done is scripted:
        // if walk() asked after the productive round, MockJudge would panic.
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &chain[0], "something worth keeping")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: chain[1].clone(), relevance: 0.9, reach: 0.0, why: "unopened".to_string() }],
            taken: vec![chain[1].clone()],
        });
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.min_rounds = 0;
        b.require_progress = true;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.rounds, 2, "the productive round must not have been able to stop");
        assert!(nb.trace.iter().any(|t| matches!(
            t.event,
            TraceEvent::Done { reason: DoneReason::Answered }
        )));
    }

    #[tokio::test]
    async fn a_round_that_kept_nothing_may_stop_immediately() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 2,
            why: "start here".to_string(),
        });
        // Nothing kept, so the walk is eligible to stop on round 1 — the
        // progress rule is not a floor and must not act like one.
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::NoGain) });

        let mut b = budget(5);
        b.min_rounds = 0;
        b.require_progress = true;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert_eq!(nb.spent.rounds, 1);
        assert!(!nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)));
    }

    #[tokio::test]
    async fn the_floor_still_applies_underneath_the_progress_rule() {
        let (_dir, root) = init_store();
        let mut k = Knowledge::open(&root, Actor::Walker).unwrap();
        let n1 = add_cue(&mut k, "root claim");
        let n2 = add_cue(&mut k, "second claim");
        k.link(&n1, EdgeType::Related, &n2).unwrap();

        let mut judge = MockJudge::new();
        judge.push_plan(vec![Question { text: "q0".to_string(), answered: false, current_state: false }]);
        judge.push_anchors(AnchorDecision {
            picks: vec![anchor(&n1)],
            considered: 2,
            why: "start here".to_string(),
        });
        // Round 1 keeps nothing — under the progress rule alone that would
        // be enough to stop. The floor is what carries it into round 2,
        // where a bad first anchor still has a chance to be corrected.
        judge.push_extract(ExtractDecision { entries: vec![], descend: vec![], missing_edges: vec![] });
        judge.push_score(ScoreDecision {
            candidates: vec![CandidateAssessment { cue: n2.clone(), relevance: 0.9, reach: 0.0, why: "unopened".to_string() }],
            taken: vec![n2.clone()],
        });
        judge.push_extract(ExtractDecision {
            entries: vec![entry(0, &n2, "found on the second round")],
            descend: vec![],
            missing_edges: vec![],
        });
        judge.push_done(DoneDecision { done: true, reason: Some(DoneReason::Answered) });

        let mut b = budget(5);
        b.min_rounds = 2;
        b.require_progress = true;
        let nb = walk(&root, "task".to_string(), b, &judge, env(), false).await.unwrap();

        assert!(nb.trace.iter().any(|t| matches!(&t.event, TraceEvent::Opened { cue, .. } if cue == &n2)));
        assert_eq!(nb.entries.len(), 1, "the finding the floor bought");
    }
}
