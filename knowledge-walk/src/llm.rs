use knowledge_agent::LlmClient;
use knowledge_core::notebook::{Budget, DoneReason, Entry, Env, Question};
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::{Cue, Origin, ProviderConfig};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::judge::{
    AnchorDecision, AnchorPick, CandidateAssessment, DescendTrigger, DoneDecision, ExamineDecision,
    ExaminedFinding, ExtractDecision, FrontierCandidate, Judge, JudgeError, MissingEdgeNote,
    ScoreDecision,
};

pub struct HttpJudge {
    client: LlmClient,
}

impl HttpJudge {
    pub fn new(cfg: &ProviderConfig) -> Result<Self, JudgeError> {
        Ok(Self { client: LlmClient::new(cfg)? })
    }

    /// Routes the client's retry notices — "rate limited, waiting 20s" —
    /// somewhere that won't collide with a progress display redrawing its
    /// pinned lines. See `LlmClient::with_notices`.
    pub fn with_notices(mut self, sink: knowledge_agent::NoticeSink) -> Self {
        self.client = self.client.with_notices(sink);
        self
    }
}

/// How much of a candidate's claim goes in the scoring listing. Long enough
/// to tell two claims apart at a glance; a frontier can hold a dozen of
/// these and the full text of each would bury the notebook above it.
const CLAIM_IN_LISTING: usize = 140;

/// A scoring reason is one sentence; this is the ceiling, not the target.
const WHY_IN_TRACE: usize = 200;

/// Kind/status as the scorer sees them — the same words `render::cue_index`
/// shows a person, so a trace and the listing that produced it read alike.
/// The candidate block the scorer ranks.
///
/// The candidate's own id comes first and is labelled. The previous shape,
/// `from --edge--> cue`, opened with the cue the candidate was *reached
/// from* — and a judge asked to return ids read the first one on the line,
/// so `taken` came back naming cues that had already been opened and every
/// score was discarded as not-offered. walk() catches that, but catching it
/// costs the whole round.
///
/// Two lines per candidate rather than one: the claim is the longest field
/// and the only free text, and inlining it pushed the id and the counts far
/// enough apart to be read as separate items.
fn candidate_listing(candidates: &[FrontierCandidate]) -> String {
    candidates
        .iter()
        .map(|c| {
            format!(
                "  candidate {} [{}/{}] · reached from {} via {} · {} unvisited neighbor{}\n      claim: {}",
                c.cue,
                kind_label(c.kind),
                status_label(c.status),
                c.from,
                c.via.label(),
                c.unvisited,
                if c.unvisited == 1 { "" } else { "s" },
                crate::view::one_line_within(&c.claim, CLAIM_IN_LISTING),
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn kind_label(k: knowledge_core::cue::Kind) -> &'static str {
    use knowledge_core::cue::Kind;
    match k {
        Kind::Decision => "decision",
        Kind::Incident => "incident",
        Kind::OpenIssue => "open-issue",
        Kind::Fix => "fix",
        Kind::Invariant => "invariant",
        Kind::Observation => "observation",
    }
}

fn status_label(s: knowledge_core::cue::Status) -> &'static str {
    use knowledge_core::cue::Status;
    match s {
        Status::Active => "active",
        Status::Open => "open",
        Status::Resolved => "resolved",
        Status::Superseded => "superseded",
    }
}

/// Bumped whenever a judge prompt changes shape.
///
/// Lives here, beside the prompts it versions, rather than at the CLI that
/// used to own it. Two callers now stamp it into `Env` — `knowledge walk`
/// and the eval target in `crate::eval` — and a second copy of the string
/// would mean an eval run tagging its traces with a version that no longer
/// described the prompts they were produced by, which is the one thing
/// this constant exists to prevent. Traces carry this in
/// `Env`, and aggregates over a mix of versions are meaningless.
///
/// * v2 — store-grounded planner, per-question coverage in the view,
///   extract's don't-repeat-yourself rule.
/// * v3 — the store sample demoted to vocabulary-only (v2's planner wrote
///   questions about whatever was in the sample), and anchors made to name
///   the question they serve.
/// * v4-reachability — the scorer is given each candidate's claim (it saw
///   only ids and edge labels before) and a count of that candidate's
///   unopened neighbours, and told to score a route as well as a
///   destination.
/// * v5-reachability — adds each candidate's kind/status to the listing,
///   and requires a one-sentence `why` per score, recorded in the trace.
/// * v6-reachability — the candidate id leads its listing entry and is
///   labelled (v5 opened with the cue it was reached from, and the judge
///   returned that one), and the planner must ask one question about
///   current state so a walk doesn't stop at the diagnosis.
/// * v7-reachability — the planner marks its current-state question so
///   walk() can check the provenance of what answers it, and extract is
///   told that scope caveats and non-answers are not findings.
/// * v9-relevance-gate — the scorer returns `relevance` and `reach` as two
///   separate numbers instead of one blended score, and `walk()` combines
///   them (`relevance * (1 + reach_weight * reach)`) with `reach_weight`
///   decaying as the notebook fills. v8's single score could be justified
///   entirely by "may lead somewhere", which is a good bet in round 1 and
///   wandering in round 4; splitting it forces the relevance judgment to be
///   stated rather than dissolved into the justification, and the
///   multiplicative form stops a thin cue climbing on its neighbours alone.
/// * v8-reachability — anchoring is allowed to come back empty. v7 offered
///   "a single anchor is a fine answer" as its floor, which sanctioned one
///   and left zero unmentioned, so a task the store had nothing on got
///   answered with the closest available cue — and a wrong anchor is read
///   in full before anything is learned. The empty list is now an explicit
///   answer, guarded against being the lazy one.
///
/// That last one is named rather than numbered on purpose. The
/// `score-prompt-v4` branch forked from v3 and has its own v4..v6 meaning
/// entirely different things, so a trace tagged plain "v4" would not say
/// which of the two experiments produced it — which is the whole reason
/// `Env` carries this field.
pub const PROMPT_VERSION: &str = "v9-relevance-gate";

/// The `Env` stamped onto a notebook: which model, which prompts, and what
/// the store looked like at the time.
///
/// Shared rather than built at each call site. Two callers stamp it —
/// `knowledge walk` and the eval target — and an aggregate over traces
/// whose `store_index_hash` was computed from a differently-rendered index
/// would silently compare walks of two different stores. Rendering the
/// index the same way in both places is the whole point, so it happens once
/// here.
pub fn env_for(cues: &[Cue], model: String) -> Env {
    let index_text = render::cue_index(cues, &CueIndexOptions::default());
    let store_index_hash =
        Sha256::digest(index_text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    Env {
        model,
        prompt_version: PROMPT_VERSION.to_string(),
        store_cue_count: cues.len(),
        store_index_hash,
    }
}

const PLAN_SYSTEM: &str = "You break a research task into the specific, checkable questions \
    a graph walk should try to answer. Return JSON only: {\"questions\": [{\"text\": \"...\", \
    \"current_state\": false}]}. \
    2 to 4 questions. THE TASK IS THE ONLY SOURCE OF SUBJECT MATTER. Every question must be one \
    the task itself demands an answer to — if you can't point at the words in the task that make \
    a question necessary, don't ask it. You are also shown a sample of the store the walk will \
    run against; it is there ONLY to show you what kind of material this store holds and what \
    vocabulary it uses, so your questions are phrased in terms it could actually answer. The \
    sample's subjects are NOT your subjects: never write a question about a topic because you \
    saw it in the sample. Every question must also be answerable by DIFFERENT evidence than the \
    others — if two would be satisfied by the same cue or the same finding, they are one \
    question; merge them and return fewer. Four questions where two overlap is worse than three \
    that don't.\n\n\
    Exactly one of your questions must ask what the CURRENT STATE is: what was done about this, \
    what remains unresolved, and what constraints it left behind. A set that only asks how \
    something was measured or why it happened stops at the diagnosis and never reaches the \
    outcome — it will return an explanation of a problem that was fixed a year ago with no \
    indication that it was. The other questions may investigate; one must land on where things \
    stand now. Mark that one by returning it with \"current_state\": true; every other \
    question is returned the same way with false. Exactly one question carries the true.";

const ANCHOR_SYSTEM: &str = "You pick starting points for a graph walk from a listing of \
    available cues. Return JSON only: {\"anchors\": [{\"cue\": \"n001\", \"question_idx\": 0, \
    \"confidence\": 0.0}], \"considered\": <how many cues were in the listing>, \"why\": \
    \"...\"}. Every anchor MUST name the specific question it is expected to help answer — if \
    you can't say which numbered question a cue serves, it is not an anchor, leave it out. \
    confidence is 0.0-1.0: how sure you are that this cue actually bears on that question, not \
    how interesting it looks. Be strict — a wrong anchor is read in full before anything is \
    learned, so it costs more than a missed one. Two well-justified anchors beat five hopeful \
    ones, and returning a single anchor is a fine answer. So is returning none: if nothing in \
    the listing actually bears on any of the questions, return an empty anchors list and say so \
    in why. A store that holds nothing on this task should be reported as holding nothing, not \
    answered with the closest thing available. Do not return an empty list merely because the \
    choice is hard — only because no cue clears the bar.";

const EXTRACT_SYSTEM: &str = "You're reading one cue's full context during a graph walk. You \
    are shown PROPOSITIONS (paraphrased findings) and a SOURCES listing with metadata only — \
    you are NOT shown any source's actual text, so never claim to quote one. Decide what's \
    worth keeping as a finding, whether any source's exact wording seems worth reading for \
    real, and whether two cues seem related with no edge between them. Return JSON only: \
    {\"entries\": [{\"question_idx\": 0, \"text\": \"...\", \"ctx\": 0, \"src\": 0, \"stale\": \
    false}], \"descend\": [{\"ctx\": 0, \"src\": 0, \"why\": \"...\"}], \"missing_edges\": \
    [{\"a\": \"n001\", \"b\": \"n002\", \"why\": \"...\"}]}. entries.ctx/src cite which \
    proposition (in the PROPOSITIONS listing) backs that finding — every entry here is a \
    paraphrase, never a verbatim claim. descend.ctx/src address the SOURCES listing instead, \
    flagging a source worth reading in full; if that's enabled for this walk you'll get a \
    follow-up call shown the real text, so don't try to guess its content here. Any of the \
    three lists may be empty. The view you're given lists what's already been found under each \
    question — do NOT return an entry whose substance already appears there for that same \
    question, however differently you'd word it. Restating a known finding costs budget and \
    adds nothing; prefer entries that fill a question showing 'nothing yet'.\n\n\
    Two things that look like findings and are not. First, non-answers: do NOT return an entry \
    whose text says this cue doesn't establish, doesn't show, doesn't mention or doesn't \
    address what a question asks. An entry is something the cue establishes, never a report \
    that it establishes nothing. Second, scope caveats: an entry whose substance is a \
    limitation on the evidence rather than something the evidence shows is not a finding. \
    \"this was only tested on one client\", \"the measurement covers a single day\", \"this \
    may not generalise\" — these describe the reach of a finding, not a fact about the \
    subject. If a cue's scope genuinely undercuts a claim, that changes whether you keep the \
    claim; it is not something to file beside it. When a cue has nothing to say about a \
    question, return no entry for it — an empty entries list is a correct and useful answer.";

const EXAMINE_SYSTEM: &str = "You're looking at one source's actual verbatim text, because a \
    walk flagged it as worth reading closely rather than trusting the paraphrase alone. \
    Decide what it genuinely supports. Return JSON only: {\"findings\": [{\"question_idx\": 0, \
    \"text\": \"...\", \"stale\": false}]}. text should reflect what the source actually says — \
    quote it or paraphrase it closely, don't embellish beyond what's written. findings may be \
    empty if, on reading it, there's nothing here worth keeping beyond what was already known.";

const SCORE_SYSTEM: &str = "You're assessing which candidate cues are worth opening next in a \
    graph walk, given what's already been found. Return JSON only: {\"scores\": [{\"cue\": \
    \"n002\", \"relevance\": 0.0, \"reach\": 0.0, \"why\": \"...\"}], \"taken\": \
    [\"n002\"]}. taken is the subset worth opening next, within the stated beam width.\n\n\
    You give TWO separate numbers, both 0.0-1.0, and they answer different questions:\n\
    * relevance — how much THIS CUE'S OWN CLAIM bears on the open questions. Judge the claim \
    in front of you, not where it might lead. A cue about a different subject is low relevance \
    even when it sits next to something promising.\n\
    * reach — what this cue's UNVISITED NEIGHBORS might offer that the notebook lacks. A cue \
    whose own claim restates what you already know, but which has unvisited neighbors, is a \
    route, not a repeat, and that is what reach is for.\n\n\
    Do not fold one into the other. A candidate you would only open because of where it leads \
    has LOW relevance and HIGH reach, and saying so plainly is the answer — not a single \
    middling number that hides which of the two you meant. These are combined afterwards, and \
    reach can only ever add to relevance, never stand in for it: a cue with nothing to say for \
    itself will not be opened on the promise of its neighbors, so do not inflate its relevance \
    to make that happen.\n\n\
    Note that a hub restating the notebook is not irrelevant, only unoriginal — if its claim \
    genuinely bears on an open question, its relevance is high even though you have read the \
    same fact elsewhere. Low relevance means off the question, not already known.\n\n\
    why is one short sentence saying what those numbers turned on — required for every \
    candidate, including the ones you take. Name the actual reason: redundant with a specific \
    finding, off-task, a dead end, a route to something missing. \"seems relevant\" says \
    nothing.\n\n\
    Each candidate is listed as `candidate <id> [kind/status] · reached from <other id> via \
    <edge> · N unvisited neighbors`, with its claim on the following line. The id you score is \
    the one directly after the word `candidate` — every entry in scores[].cue and in taken[] \
    MUST be that id. The id after `reached from` is a cue this walk has ALREADY opened; naming \
    it scores nothing and wastes the round. kind and status are what sort of thing it is \
    and where it stands: an open-issue that is still `open` names something unresolved and \
    usually carries what a notebook lacks, while an `observation` often restates a lesson \
    already drawn from the incident next to it. A `fix` that is `active` is current practice; a \
    `decision` that is `resolved` is settled history. The count is how many of that cue's own \
    neighbors this walk has not opened.";

const DONE_SYSTEM: &str = "You decide whether a graph walk should stop. Return JSON only: \
    {\"done\": true|false, \"reason\": \"Answered\" | \"NoGain\"}. reason is only meaningful \
    when done is true. Answered = every question has enough evidence. NoGain = continuing is \
    unlikely to add anything. Never stop because you think the budget is spent — you have no \
    visibility into that; the walk tracks its own budget independently and will stop itself.";

impl Judge for HttpJudge {
    async fn plan(&self, task: &str, store_sample: &str) -> Result<Vec<Question>, JudgeError> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum QuestionWire {
            /// The shape the prompt asks for.
            Tagged {
                text: String,
                #[serde(default)]
                current_state: bool,
            },
            /// A bare string, which is what a model that ignored the object
            /// form returns. Accepted so a plan still lands: the marker is
            /// simply absent and walk()'s provenance check has nothing to
            /// attach to, rather than the walk failing on a formatting slip.
            Bare(String),
        }
        #[derive(Deserialize)]
        struct Wire {
            questions: Vec<QuestionWire>,
        }
        // The framing is repeated here, next to the sample itself, rather
        // than left to the system prompt alone: a block of real claims sitting
        // under a task reads as material to draw on unless something adjacent
        // says otherwise, and the planner will write questions about it.
        let user = format!(
            "TASK: {task}\n\n---\n\nThe block below is a SAMPLE OF THE STORE, shown only so \
             you know what kind of material it holds and what words it uses. It is reference for \
             PHRASING, not a source of subject matter — do not write a question about anything in \
             it unless the TASK above demands that question.\n\n{store_sample}"
        );
        let wire: Wire = self.client.complete_json(PLAN_SYSTEM, &user).await?;
        Ok(wire
            .questions
            .into_iter()
            .map(|q| match q {
                QuestionWire::Tagged { text, current_state } => {
                    Question { text, answered: false, current_state }
                }
                QuestionWire::Bare(text) => {
                    Question { text, answered: false, current_state: false }
                }
            })
            .collect())
    }

    async fn select_anchors(
        &self,
        task: &str,
        questions: &[Question],
        cue_index: &str,
        budget: &Budget,
    ) -> Result<AnchorDecision, JudgeError> {
        #[derive(Deserialize)]
        struct AnchorWire {
            cue: String,
            /// Optional at the wire level so a judge that ignores the
            /// instruction produces a droppable pick rather than failing the
            /// whole parse — "named no question" is a verdict walk() knows
            /// what to do with, an error mid-walk isn't.
            #[serde(default)]
            question_idx: Option<usize>,
            /// Defaults to full confidence: an omitted score is a missing
            /// signal, not a weak one, and treating it as weak would drop
            /// every anchor from a judge that simply didn't emit the field.
            /// The floor is there to honour doubt the judge expressed, not
            /// to punish silence — `question_idx` is the real filter.
            #[serde(default = "full_confidence")]
            confidence: f32,
        }
        fn full_confidence() -> f32 {
            1.0
        }
        #[derive(Deserialize)]
        struct Wire {
            anchors: Vec<AnchorWire>,
            considered: usize,
            why: String,
        }
        let qs: Vec<String> =
            questions.iter().enumerate().map(|(i, q)| format!("  Q{i}. {}", q.text)).collect();
        let user = format!(
            "TASK: {task}\n\nQUESTIONS:\n{}\n\nBEAM WIDTH: {}\n\n{cue_index}",
            qs.join("\n"),
            budget.beam_width
        );
        let wire: Wire = self.client.complete_json(ANCHOR_SYSTEM, &user).await?;
        let picks = wire
            .anchors
            .into_iter()
            .map(|a| AnchorPick {
                cue: a.cue,
                question_idx: a.question_idx,
                confidence: a.confidence,
            })
            .collect();
        Ok(AnchorDecision { picks, considered: wire.considered, why: wire.why })
    }

    async fn extract(&self, view: &str, cue_md: &str) -> Result<ExtractDecision, JudgeError> {
        #[derive(Deserialize)]
        struct EntryWire {
            question_idx: usize,
            text: String,
            ctx: usize,
            src: usize,
            #[serde(default)]
            stale: bool,
        }
        #[derive(Deserialize)]
        struct DescendWire {
            ctx: usize,
            src: usize,
            why: String,
        }
        #[derive(Deserialize)]
        struct MissingEdgeWire {
            a: String,
            b: String,
            why: String,
        }
        #[derive(Deserialize, Default)]
        struct Wire {
            #[serde(default)]
            entries: Vec<EntryWire>,
            #[serde(default)]
            descend: Vec<DescendWire>,
            #[serde(default)]
            missing_edges: Vec<MissingEdgeWire>,
        }

        let user = format!("{view}\n\n---\n\nCUE TO EXAMINE:\n{cue_md}");
        let wire: Wire = self.client.complete_json(EXTRACT_SYSTEM, &user).await?;

        // Always Proposition — extract is never shown real source text, so
        // it has no basis to ever produce a GroundTruth-origin entry. That
        // only ever comes from examine_source, which walk() constructs
        // itself (see there) rather than trusting the model to self-report it.
        let entries = wire
            .entries
            .into_iter()
            .map(|e| Entry {
                question_idx: e.question_idx,
                // Stamped with the real cue id by walk() — not trusted from the model.
                cue_id: String::new(),
                text: e.text,
                from: Origin::Proposition { ctx: e.ctx, src: e.src },
                stale: e.stale,
            })
            .collect();
        let descend = wire
            .descend
            .into_iter()
            .map(|d| DescendTrigger { ctx: d.ctx, src: d.src, why: d.why })
            .collect();
        let missing_edges = wire
            .missing_edges
            .into_iter()
            .map(|m| MissingEdgeNote { a: m.a, b: m.b, why: m.why })
            .collect();

        Ok(ExtractDecision { entries, descend, missing_edges })
    }

    async fn score_frontier(
        &self,
        view: &str,
        candidates: &[FrontierCandidate],
        budget: &Budget,
    ) -> Result<ScoreDecision, JudgeError> {
        #[derive(Deserialize)]
        struct ScoreEntryWire {
            cue: String,
            /// This cue's own claim against the open questions.
            relevance: f32,
            /// What its unvisited neighbours might offer. Defaulted, so a
            /// judge that answers only about relevance still counts — the
            /// candidate then scores on relevance alone, which is the
            /// conservative reading rather than a dropped answer.
            #[serde(default)]
            reach: f32,
            /// Defaulted rather than required: a judge that omits it should
            /// still have its assessment counted, since the reason is
            /// diagnostic and the numbers are the decision.
            #[serde(default)]
            why: String,
        }
        #[derive(Deserialize)]
        struct Wire {
            scores: Vec<ScoreEntryWire>,
            taken: Vec<String>,
        }

        // The claim is the substance of the decision and was missing
        // entirely: the scorer saw ids and edge labels, so the edge type was
        // the only content signal available and it had to guess the rest.
        // `unvisited` is the other half — what a candidate leads to, which
        // nothing in the listing carried before.
        let listing = candidate_listing(candidates);
        let user = format!(
            "{view}\n\n---\n\nBEAM WIDTH: {}\n\nCANDIDATES:\n{}",
            budget.beam_width,
            listing
        );
        let wire: Wire = self.client.complete_json(SCORE_SYSTEM, &user).await?;

        // A hallucinated cue id that wasn't a real candidate is dropped.
        // This does NOT combine the two numbers, enforce beam width, or
        // validate `taken` — those are walk()'s job, uniformly for every
        // Judge impl rather than once per impl. Combining in particular
        // depends on how far along the walk is, which this call can't see.
        let candidates: Vec<CandidateAssessment> = wire
            .scores
            .into_iter()
            .filter(|s| candidates.iter().any(|c| c.cue == s.cue))
            .map(|s| CandidateAssessment {
                cue: s.cue,
                relevance: s.relevance,
                reach: s.reach,
                // Collapsed to one line: this lands in a trace table and a
                // rendered notebook, both of which a newline breaks.
                why: crate::view::one_line_within(&s.why, WHY_IN_TRACE),
            })
            .collect();

        Ok(ScoreDecision { candidates, taken: wire.taken })
    }

    async fn check_done(&self, view: &str) -> Result<DoneDecision, JudgeError> {
        #[derive(Deserialize)]
        struct Wire {
            done: bool,
            #[serde(default)]
            reason: Option<String>,
        }
        let wire: Wire = self.client.complete_json(DONE_SYSTEM, view).await?;
        // Budget is never a model-supplied reason — the walk's own budget
        // tracking is the only source of truth for that, so there's
        // nothing to parse "budget" into here. `reason` is only meaningful
        // when `done`, and defaults to Answered rather than staying None.
        let reason = wire.done.then(|| match wire.reason.as_deref() {
            Some(r) if r.eq_ignore_ascii_case("nogain") || r.eq_ignore_ascii_case("no_gain") => {
                DoneReason::NoGain
            }
            _ => DoneReason::Answered,
        });
        Ok(DoneDecision { done: wire.done, reason })
    }

    async fn examine_source(
        &self,
        view: &str,
        cue_md: &str,
        source_text: &str,
        descend_why: &str,
    ) -> Result<ExamineDecision, JudgeError> {
        #[derive(Deserialize)]
        struct FindingWire {
            question_idx: usize,
            text: String,
            #[serde(default)]
            stale: bool,
        }
        #[derive(Deserialize, Default)]
        struct Wire {
            #[serde(default)]
            findings: Vec<FindingWire>,
        }

        let user = format!(
            "{view}\n\n---\n\nCUE:\n{cue_md}\n\n---\n\nWHY THIS SOURCE WAS FLAGGED: {descend_why}\n\n\
             SOURCE TEXT (verbatim):\n{source_text}"
        );
        let wire: Wire = self.client.complete_json(EXAMINE_SYSTEM, &user).await?;

        let findings = wire
            .findings
            .into_iter()
            .map(|f| ExaminedFinding { question_idx: f.question_idx, text: f.text, stale: f.stale })
            .collect();
        Ok(ExamineDecision { findings })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use knowledge_core::cue::{Kind, Status};
    use knowledge_core::EdgeType;

    fn candidate(cue: &str, from: &str, claim: &str, unvisited: usize) -> FrontierCandidate {
        FrontierCandidate {
            cue: cue.to_string(),
            from: from.to_string(),
            via: EdgeType::EvidenceFor,
            kind: Kind::Incident,
            status: Status::Resolved,
            claim: claim.to_string(),
            unvisited,
        }
    }

    #[test]
    fn the_candidate_id_comes_before_the_one_it_was_reached_from() {
        // The failure this guards: the old `from --edge--> cue` shape put
        // the already-opened cue first, and a judge asked to return ids
        // returned that one. Every score was then discarded as not-offered
        // and the round produced nothing.
        let out = candidate_listing(&[candidate("n017", "n018", "the cache served a stale 301", 4)]);
        let head = out.lines().next().expect("a first line");

        let cue_at = head.find("n017").expect("the candidate id");
        let from_at = head.find("n018").expect("the id it came from");
        assert!(cue_at < from_at, "the candidate must be named first: {head}");
        assert!(head.contains("candidate n017"), "and be labelled as such: {head}");
        assert!(head.contains("reached from n018"), "{head}");
    }

    #[test]
    fn each_candidate_carries_kind_status_and_reachability() {
        let out = candidate_listing(&[candidate("n017", "n018", "the cache served a stale 301", 4)]);
        assert!(out.contains("[incident/resolved]"), "{out}");
        assert!(out.contains("4 unvisited neighbors"), "{out}");
        assert!(out.contains("claim: the cache served a stale 301"), "{out}");

        // Pluralisation, because "1 unvisited neighbors" reads as a bug in
        // the walk rather than a fact about the graph.
        let one = candidate_listing(&[candidate("n017", "n018", "c", 1)]);
        assert!(one.contains("1 unvisited neighbor ") || one.contains("1 unvisited neighbor\n"), "{one}");
    }

    #[test]
    fn a_long_claim_is_trimmed_and_never_breaks_the_line_structure() {
        // Two lines per candidate is the contract the prompt describes; a
        // claim with a newline in it would silently add a third.
        let claim = "shipping a 301 with no Cache-Control\nsilently broke ".repeat(12);
        let out = candidate_listing(&[candidate("n017", "n018", &claim, 0)]);
        assert_eq!(out.lines().count(), 2, "{out}");
        assert!(out.lines().nth(1).expect("claim line").contains('…'), "{out}");
    }

    #[test]
    fn candidates_are_separated_so_two_do_not_run_together() {
        let out = candidate_listing(&[
            candidate("n017", "n018", "first", 1),
            candidate("n019", "n018", "second", 2),
        ]);
        assert_eq!(out.lines().count(), 4, "{out}");
        assert!(out.lines().nth(2).expect("second header").contains("candidate n019"), "{out}");
    }
}
