use knowledge_core::notebook::{Budget, DoneReason, Entry, Question};

/// The walk's error type is just the agent transport's — a rename at the
/// source, not a distinct concept. Kept as `JudgeError` here (rather than
/// making every signature in this file say `AgentError`) since "the judge
/// failed" is the framing that actually matches how `walk()` uses it.
pub use knowledge_agent::AgentError as JudgeError;

/// A single missing-edge observation: two cues that seem related with no
/// edge between them, surfaced during `extract` for a human to review.
#[derive(Debug, Clone)]
pub struct MissingEdgeNote {
    pub a: String,
    pub b: String,
    pub why: String,
}

/// A request to look at one specific source's actual verbatim text,
/// because a paraphrased proposition wasn't enough (exact wording
/// mattered). Only resolved into a real read if the walk was run with
/// `--dive` — otherwise it's recorded in the trace as a note of intent and
/// nothing more (see `walk()`'s `dive` parameter).
#[derive(Debug, Clone)]
pub struct DescendTrigger {
    pub ctx: usize,
    pub src: usize,
    pub why: String,
}

/// One candidate offered to `score_frontier`: a neighbor cue reached via
/// one edge from an already-opened cue. `score_frontier` is expected to
/// return these back with `score` filled in.
#[derive(Debug, Clone)]
pub struct FrontierCandidate {
    pub cue: String,
    pub from: String,
    pub via: knowledge_core::EdgeType,
    /// What kind of cue this is, and where it sits in its lifecycle. An
    /// open issue is far more likely to carry something the notebook lacks
    /// than an observation restating a lesson already drawn, and a scorer
    /// shown only an id and an edge type cannot tell those apart.
    pub kind: knowledge_core::cue::Kind,
    pub status: knowledge_core::cue::Status,
    /// The candidate's own claim. Without it the scorer is ranking bare
    /// ids and edge labels — it has no way to tell whether `n019` restates
    /// something the notebook already has or opens a subject nothing has
    /// touched, so it falls back to the edge type as a proxy for content.
    pub claim: String,
    /// How many of this candidate's own neighbours the walk hasn't opened.
    ///
    /// The scorer otherwise judges a candidate purely on what it says,
    /// which under-rates a hub: a cue whose claim adds nothing new but
    /// which sits between what's known and what isn't is a route, and
    /// scoring it on its claim alone closes the only door to everything
    /// behind it. Counted against `visited` at the moment the candidate is
    /// collected, so a cue opened later in the same round still counts as
    /// unvisited here — a slight over-count that decays as the round runs.
    pub unvisited: usize,
}

/// One starting cue, with the case for it. Anchors are picked with the
/// least information the walk will ever have — nothing has been read yet —
/// so a bare list of ids gives `walk()` nothing to check a weak pick
/// against, and a cue that merely looked topical sails through and costs a
/// whole open.
///
/// `question_idx` is the load-bearing field: naming which question a cue is
/// expected to serve is a claim that can be wrong, where "seems relevant"
/// can't be. A pick that names no question is exactly the pick worth
/// dropping.
#[derive(Debug, Clone)]
pub struct AnchorPick {
    pub cue: String,
    /// Which of the walk's questions this is expected to help answer.
    /// `None` when the judge didn't say — grounds for dropping it.
    pub question_idx: Option<usize>,
    /// 0.0-1.0. Uncalibrated, like any model self-report, so it's used only
    /// as a coarse floor rather than for ranking.
    pub confidence: f32,
}

pub struct AnchorDecision {
    pub picks: Vec<AnchorPick>,
    /// How many were on the table — 2 of 31 reads very differently from 2 of 400.
    pub considered: usize,
    pub why: String,
}

/// `entries` here are always paraphrases backed by a proposition the judge
/// was actually shown — never verbatim quotes, since `extract` is never
/// shown a source's real text, only its metadata (see `DescendTrigger`).
/// The only way an `Origin::GroundTruth` entry ever gets created is through
/// a resolved `descend` (see `ExamineDecision`), never claimed directly here.
pub struct ExtractDecision {
    pub entries: Vec<Entry>,
    pub descend: Vec<DescendTrigger>,
    pub missing_edges: Vec<MissingEdgeNote>,
}

/// One finding pulled from a source's actual verbatim text, produced by
/// `examine_source` after a `descend` trigger is resolved for real (see
/// `Judge::examine_source`). `ctx`/`src`/`cue_id` aren't part of this —
/// `walk()` already knows exactly which source was read, so there's
/// nothing here for the model to get wrong about provenance; it only
/// supplies what it found and which question it answers.
pub struct ExaminedFinding {
    pub question_idx: usize,
    pub text: String,
    pub stale: bool,
}

pub struct ExamineDecision {
    pub findings: Vec<ExaminedFinding>,
}

/// One candidate as the judge assessed it — two independent judgments, not
/// a verdict.
///
/// The verdict is `walk()`'s. How much a promising neighbourhood is worth
/// depends on how far along the walk is, and the judge is deliberately not
/// told: early on, following a thin cue toward something unknown is a good
/// bet, and after four rounds with every question answered it is wandering.
/// A judge asked to weigh that itself would be guessing at state it can't
/// see, and its answer would be a single number with the reasoning already
/// dissolved into it.
///
/// `from` and `via` aren't here because the judge doesn't get to say — the
/// walk knows which edge it offered this candidate along, and taking the
/// judge's word for it is how a hallucinated provenance gets into a trace.
#[derive(Debug, Clone)]
pub struct CandidateAssessment {
    pub cue: String,
    /// This cue's own claim against the open questions. 0.0-1.0.
    pub relevance: f32,
    /// What its unvisited neighbours might offer. 0.0-1.0.
    pub reach: f32,
    pub why: String,
}

pub struct ScoreDecision {
    /// Every candidate that was assessed, in judged order.
    pub candidates: Vec<CandidateAssessment>,
    /// The subset of `candidates` (by cue id) that made it into the next
    /// frontier, i.e. within `Budget.beam_width`.
    pub taken: Vec<String>,
}

pub struct DoneDecision {
    pub done: bool,
    pub reason: Option<DoneReason>,
}

/// The five judgment calls a graph walk needs. Each call is stateless — no
/// conversation history is carried between them. Whatever state the walk
/// has accumulated is passed explicitly as a rendered `view: &str` (see
/// `crate::view::summary`), not as prior turns.
///
/// `walk()` always awaits these directly in sequence rather than spawning
/// them onto other tasks, so the futures don't need to be `Send` — hence
/// silencing the `async_fn_in_trait` lint rather than desugaring to
/// `-> impl Future + Send`.
#[allow(async_fn_in_trait)]
pub trait Judge {
    /// Breaks `task` into the questions the walk should try to answer.
    /// Runs before anything else, so there's no `view` to pass yet.
    ///
    /// `store_sample` (see `knowledge_core::render::store_sample`) is what
    /// keeps the questions attached to reality: a task string alone tells
    /// the planner nothing about whether it's about to walk a store of
    /// codebase decisions or a pile of marketing observations, and it will
    /// happily invent questions the store has no vocabulary to answer.
    async fn plan(&self, task: &str, store_sample: &str) -> Result<Vec<Question>, JudgeError>;

    /// Picks starting cues from the full `cue_index` listing. Also runs
    /// before anything's been found, so no `view` here either.
    async fn select_anchors(
        &self,
        task: &str,
        questions: &[Question],
        cue_index: &str,
        budget: &Budget,
    ) -> Result<AnchorDecision, JudgeError>;

    /// Reads one cue's full rendered context (`cue_md`) and decides what's
    /// worth keeping as an `Entry`, what's worth descending into for exact
    /// wording, and any missing-edge observations.
    async fn extract(&self, view: &str, cue_md: &str) -> Result<ExtractDecision, JudgeError>;

    /// Scores this round's frontier candidates given what's been found so
    /// far, so already-covered ground gets pruned rather than re-collected.
    /// `budget` is passed through so the prompt can actually state the beam
    /// width being asked for — `walk()` still enforces it regardless of
    /// what comes back, this is just so the judge isn't guessing at it.
    async fn score_frontier(
        &self,
        view: &str,
        candidates: &[FrontierCandidate],
        budget: &Budget,
    ) -> Result<ScoreDecision, JudgeError>;

    /// Whether the walk should stop.
    async fn check_done(&self, view: &str) -> Result<DoneDecision, JudgeError>;

    /// Given a source's actual verbatim text (only ever called when a
    /// `descend` trigger is resolved for real, i.e. `--dive` is on),
    /// decides what it genuinely supports. `descend_why` is the original
    /// trigger's own reasoning, carried through for context.
    async fn examine_source(
        &self,
        view: &str,
        cue_md: &str,
        source_text: &str,
        descend_why: &str,
    ) -> Result<ExamineDecision, JudgeError>;
}

#[cfg(test)]
pub use mock::MockJudge;

#[cfg(test)]
mod mock {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    /// A scripted `Judge` for deterministic tests: each method pops its
    /// next answer off a queue set up by the test, panicking with a clear
    /// message if the script runs out rather than hanging or guessing.
    #[derive(Default)]
    pub struct MockJudge {
        /// How many judge calls have been made, of any kind.
        ///
        /// Exists so a test can assert `spent.llm_calls` against what
        /// actually happened rather than against a number written by hand.
        /// A hand-written expectation goes stale the moment a walk makes
        /// one more call than it used to; this can't.
        calls: Cell<usize>,
        /// Every candidate list `score_frontier` was handed, in order, so a
        /// test can assert on what walk() computed rather than only on what
        /// it did with the answer.
        pub seen_candidates: RefCell<Vec<Vec<FrontierCandidate>>>,
        plan: RefCell<VecDeque<Vec<Question>>>,
        select_anchors: RefCell<VecDeque<AnchorDecision>>,
        extract: RefCell<VecDeque<ExtractDecision>>,
        score_frontier: RefCell<VecDeque<ScoreDecision>>,
        check_done: RefCell<VecDeque<DoneDecision>>,
        examine_source: RefCell<VecDeque<ExamineDecision>>,
    }

    impl MockJudge {
        pub fn new() -> Self {
            Self::default()
        }

        /// Judge calls made so far, across every method.
        pub fn calls(&self) -> usize {
            self.calls.get()
        }

        fn called(&self) {
            self.calls.set(self.calls.get() + 1);
        }

        pub fn push_plan(&mut self, questions: Vec<Question>) -> &mut Self {
            self.plan.get_mut().push_back(questions);
            self
        }

        pub fn push_anchors(&mut self, d: AnchorDecision) -> &mut Self {
            self.select_anchors.get_mut().push_back(d);
            self
        }

        pub fn push_extract(&mut self, d: ExtractDecision) -> &mut Self {
            self.extract.get_mut().push_back(d);
            self
        }

        pub fn push_score(&mut self, d: ScoreDecision) -> &mut Self {
            self.score_frontier.get_mut().push_back(d);
            self
        }

        pub fn push_done(&mut self, d: DoneDecision) -> &mut Self {
            self.check_done.get_mut().push_back(d);
            self
        }

        pub fn push_examine(&mut self, d: ExamineDecision) -> &mut Self {
            self.examine_source.get_mut().push_back(d);
            self
        }
    }

    impl Judge for MockJudge {
        async fn plan(
            &self,
            _task: &str,
            _store_sample: &str,
        ) -> Result<Vec<Question>, JudgeError> {
            self.called();
            Ok(self
                .plan
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::plan called more times than scripted"))
        }

        async fn select_anchors(
            &self,
            _task: &str,
            _questions: &[Question],
            _cue_index: &str,
            _budget: &Budget,
        ) -> Result<AnchorDecision, JudgeError> {
            self.called();
            Ok(self
                .select_anchors
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::select_anchors called more times than scripted"))
        }

        async fn extract(&self, _view: &str, _cue_md: &str) -> Result<ExtractDecision, JudgeError> {
            self.called();
            Ok(self
                .extract
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::extract called more times than scripted"))
        }

        async fn score_frontier(
            &self,
            _view: &str,
            candidates: &[FrontierCandidate],
            _budget: &Budget,
        ) -> Result<ScoreDecision, JudgeError> {
            self.called();
            self.seen_candidates.borrow_mut().push(candidates.to_vec());
            Ok(self
                .score_frontier
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::score_frontier called more times than scripted"))
        }

        async fn check_done(&self, _view: &str) -> Result<DoneDecision, JudgeError> {
            self.called();
            Ok(self
                .check_done
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::check_done called more times than scripted"))
        }

        async fn examine_source(
            &self,
            _view: &str,
            _cue_md: &str,
            _source_text: &str,
            _descend_why: &str,
        ) -> Result<ExamineDecision, JudgeError> {
            self.called();
            Ok(self
                .examine_source
                .borrow_mut()
                .pop_front()
                .expect("MockJudge::examine_source called more times than scripted"))
        }
    }
}
