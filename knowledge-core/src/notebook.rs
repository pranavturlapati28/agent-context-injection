use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;


use crate::EdgeType;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Notebook {
    pub schema_version: u32,
    pub walk_id: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,

    pub env: Env,
    pub budget: Budget,
    pub spent: Spent,

    pub task: String,
    /// Position is the identity — `Entry.question_idx` indexes into this.
    /// Never reorder after the walk starts.
    pub questions: Vec<Question>,
    pub entries: Vec<Entry>,
    pub trace: Vec<TracedEvent>,

    /// Set after the fact, if a success signal is available at all.
    pub outcome: Option<Outcome>,
}

/// What produced this walk. Without these, traces from different
/// prompt or model versions blend together and aggregates lie.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Env {
    pub model: String,
    pub prompt_version: String,
    pub store_cue_count: usize,
    pub store_index_hash: String,
}

/// Where a walk's starting points come from.
///
/// Lives in core rather than in `knowledge-walk` because both ends need it:
/// `WalkConfig` serializes it into the eval manifest, and the CLI parses it
/// as a flag. That is the same reason `Budget` and `Question` are here.
/// Deriving `ValueEnum` beside `Serialize` keeps one type doing both jobs —
/// a second enum owned by the CLI would need a mapping, and a mapping is
/// where the two spellings drift apart.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "lower")]
pub enum Anchors {
    /// Every cue in the store. Cannot miss one, and costs a prompt that
    /// grows with the store.
    #[default]
    Agentic,
    /// A retrieved shortlist. Bounded prompt, at the cost that a cue
    /// outside the shortlist is unreachable for the whole run unless
    /// traversal happens to pass through it — the walk never returns to
    /// search for more starting points.
    Ml,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Budget {
    pub max_rounds: usize,
    pub beam_width: usize,
    pub max_opens: usize,
    pub max_descents: usize,
    /// Rounds to run before `check_done` is asked anything at all.
    ///
    /// A walk that stops after two opens on a store of thirty cues has
    /// almost certainly stopped too early, and the judge saying "done" on
    /// round 1 is the single cheapest way for that to happen. A floor
    /// removes that, at the cost of a few extra opens on simple tasks.
    #[serde(default)]
    pub min_rounds: usize,

    /// Also refuse to stop while the walk is still finding things: after a
    /// round that kept at least one finding, run another regardless of what
    /// `check_done` would say.
    ///
    /// Better than a floor alone, which is a guess about how long this
    /// particular question needs. Progress is the thing the floor was
    /// standing in for, and it's already measured — a round that kept
    /// nothing is the real signal that the walk has stopped paying, and a
    /// round that kept something is evidence it hasn't. The floor stays
    /// underneath for the opening rounds, where "kept nothing" is as likely
    /// to mean a bad first anchor as a finished walk.
    #[serde(default)]
    pub require_progress: bool,

    /// How many cues the anchoring step is shown — the `--k` flag.
    ///
    /// Only meaningful under `Anchors::Ml`; showing the whole store is
    /// unbounded by definition. Lives on `Budget` rather than on whatever
    /// does the retrieving so that it is *recorded*: it rides into the
    /// notebook and, through `WalkConfig`, into the eval manifest, which is
    /// what lets a sweep over it be compared afterwards rather than
    /// remembered.
    ///
    /// It is the walk's recall ceiling. A cue outside this many candidates
    /// is reachable only if traversal happens to pass through it, and for a
    /// cue with no edges not even then.
    #[serde(default = "default_anchor_candidates")]
    pub anchor_candidates: usize,

    /// Cosine similarity a retrieved cue must reach — the `--min-similarity`
    /// flag. `None` means no floor, which is the behaviour a top-k search
    /// has by default.
    ///
    /// Recorded for the same reason as `anchor_candidates`: it changes what
    /// the walk was allowed to see, and nothing in the artifact would
    /// otherwise say so.
    #[serde(default)]
    pub anchor_min_similarity: Option<f32>,
}

/// Matches `SearchParams::candidates`, the per-query fusion depth — there is
/// no point merging more queries' results than any one of them returned.
pub fn default_anchor_candidates() -> usize {
    25
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Spent {
    pub rounds: usize,
    pub opens: usize,
    pub descents: usize,
    pub llm_calls: usize,
    pub tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Question {
    pub text: String,
    pub answered: bool,
    /// This is the question asking where things stand now — what was done,
    /// what is still open, what constraints were left behind. Exactly one
    /// of a plan's questions should carry it (see `PLAN_SYSTEM`).
    ///
    /// Marked rather than inferred from the text because `walk()` uses it
    /// to check the *provenance* of the findings filed against it: "what
    /// was done about it" cannot be answered by a cue that predates the
    /// doing, and that is checkable from `Cue::kind` without reading a word.
    #[serde(default)]
    pub current_state: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub question_idx: usize,
    pub cue_id: String,
    pub text: String,
    pub from: Origin,
    /// Carried through from `Proposition.current == false`.
    pub stale: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Origin {
    /// context_path[ctx].propositions[src] — a paraphrased finding.
    Proposition { ctx: usize, src: usize },
    /// context_path[ctx].ground_truth[src] — cited directly because the
    /// exact wording mattered, not a paraphrase through a proposition.
    GroundTruth { ctx: usize, src: usize },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TracedEvent {
    pub t_ms: u64,
    #[serde(flatten)]
    pub event: TraceEvent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum TraceEvent {
    Anchored {
        cues: Vec<String>,
        /// How many were on the table — 2 of 31 reads very differently from 2 of 400.
        considered: usize,
        why: String,
    },
    /// Candidates weighed for the next frontier. The rejected ones are the
    /// point: an edge scored low and never taken is a prune candidate, and
    /// nothing else in the trace reveals that.
    Scored {
        round: usize,
        /// How many candidates were put in front of the judge. Recorded
        /// separately because `candidates` below holds only what the judge
        /// scored *back*: a judge that answers about cues it wasn't shown
        /// has its whole answer dropped on the way in, and the round then
        /// looks identical to one that had nothing to offer. Those are
        /// opposite failures.
        #[serde(default)]
        offered: usize,
        candidates: Vec<Candidate>,
        taken: Vec<String>,
    },
    Opened {
        cue: String,
        round: usize,
        kept: usize,
        questions_hit: Vec<usize>,
    },
    Skipped {
        cue: String,
        why: String,
        stage: SkipStage,
    },
    Descended {
        cue: String,
        ctx: usize,
        src: usize,
        why: String,
    },
    /// Two cues bear on each other with no edge between them.
    /// Feeds the linker later.
    MissingEdge {
        a: String,
        b: String,
        why: String,
    },
    Done {
        reason: DoneReason,
    },
    /// The judge said the walk was finished and `walk()` overruled it. The
    /// judge's verdict is a reading of the findings; this records the cases
    /// where the *shape* of those findings contradicts it — a decision made
    /// from structure, not from re-reading the text, and worth separating
    /// in the trace for exactly that reason.
    HeldOpen {
        question_idx: usize,
        why: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub cue: String,
    /// Which cue the edge led from.
    pub from: String,
    pub via: EdgeType,

    /// How much this cue's own claim bears on the open questions, as the
    /// judge assessed it. 0.0-1.0.
    ///
    /// Recorded separately from `score` because they answer different
    /// questions and a single number let them be confused: a candidate
    /// could be justified entirely on where it might lead, with its own
    /// thin relevance never stated. Written down, "relevance 0.2" on a
    /// tombstone cue is a claim that has to be defended.
    #[serde(default)]
    pub relevance: f32,

    /// What this cue's unvisited neighbours might offer. 0.0-1.0.
    ///
    /// A bonus on top of `relevance`, never a substitute for it — see
    /// `score`.
    #[serde(default)]
    pub reach: f32,

    /// The combined, comparable number the beam ranks on.
    ///
    /// Computed by `walk()` rather than returned by the judge:
    /// `relevance * (1 + reach_weight * reach)`, where `reach_weight`
    /// decays as the notebook fills. Multiplicative so relevance gates —
    /// a candidate the walk has no reason to read cannot climb on the
    /// promise of its neighbours alone.
    ///
    /// Both traces written before the split and judges that supply only a
    /// score leave `relevance` and `reach` at 0.0; this field is the one
    /// that has always meant the same thing.
    pub score: f32,
    /// The judge's stated reason for the score, in its own words.
    ///
    /// Nothing reads this — it changes no behaviour. It exists because a
    /// bare number says a candidate lost without saying what it lost on,
    /// and "scored 0.2" is equally consistent with judging it redundant,
    /// misreading the edge type, or not recognising the claim. Those call
    /// for opposite fixes, and telling them apart from scores alone means
    /// guessing across runs.
    ///
    /// Empty when the judge didn't give one, and on any trace written
    /// before this field existed.
    #[serde(default)]
    pub why: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkipStage {
    /// Filtered before the walk — free.
    Index,
    /// Reached a scoring round and lost — cost a slot.
    Frontier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoneReason {
    Answered,
    NoGain,
    Budget,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outcome {
    pub success: Option<bool>,
    pub note: Option<String>,
}


/// Two findings say substantially the same thing. Deliberately crude —
/// normalized token overlap, no stemming, no embeddings — because the case
/// it exists for is a model re-stating a proposition it already reported,
/// which comes back near-verbatim rather than genuinely reworded.
///
/// Overlap is measured against the *smaller* token set, not the union, so
/// "the pool was hardcoded to 20" is caught by "the pool was hardcoded to
/// 20, which nobody load-tested" — the second adds a clause but carries no
/// new substance for the question it's filed under. Texts under
/// `MIN_TOKENS_FOR_SIMILARITY` tokens are compared exactly instead: at that
/// length a ratio is noise, and two different three-word findings would
/// collide constantly.
pub fn similar(a: &str, b: &str) -> bool {
    let (a, b) = (normalize(a), normalize(b));
    if a.is_empty() || b.is_empty() {
        return a == b;
    }
    if a.len() < MIN_TOKENS_FOR_SIMILARITY || b.len() < MIN_TOKENS_FOR_SIMILARITY {
        return a == b;
    }
    let (a, b): (HashSet<&str>, HashSet<&str>) =
        (a.iter().map(String::as_str).collect(), b.iter().map(String::as_str).collect());
    let overlap = a.intersection(&b).count() as f32;
    overlap / a.len().min(b.len()) as f32 >= SIMILARITY_THRESHOLD
}

/// Lowercased, punctuation-stripped tokens. Punctuation goes because
/// "hardcoded to 20." and "hardcoded to 20," are the same finding.
fn normalize(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

const SIMILARITY_THRESHOLD: f32 = 0.8;
const MIN_TOKENS_FOR_SIMILARITY: usize = 4;

impl Notebook {
    pub fn new(task: String, questions: Vec<Question>, env: Env, budget: Budget) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            walk_id: uuid::Uuid::new_v4().to_string(),
            started_at: Utc::now(),
            finished_at: None,
            env, budget,
            spent: Spent::default(),
            task, questions,
            entries: Vec::new(),
            trace: Vec::new(),
            outcome: None,
        }
    }

    pub fn record(&mut self, event: TraceEvent) {
        let t_ms = (Utc::now() - self.started_at).num_milliseconds().max(0) as u64;
        self.trace.push(TracedEvent { t_ms, event });
    }

    /// Drops findings whose substance is already in the notebook under the
    /// same question — both against what's already been absorbed and
    /// against each other within the same batch. Two different cues
    /// restating the same fact is the common case: the model is asked not
    /// to repeat itself (see `EXTRACT_SYSTEM`), and doesn't reliably
    /// listen, so the check has to exist here too rather than only in the
    /// prompt.
    ///
    /// Comparison is per-question deliberately: the same sentence filed
    /// under two different questions is answering two different things and
    /// both copies earn their place.
    pub fn novel(&self, entries: impl IntoIterator<Item = Entry>) -> Vec<Entry> {
        let mut kept: Vec<Entry> = Vec::new();
        for e in entries {
            let dup = self
                .entries
                .iter()
                .chain(kept.iter())
                .any(|x| x.question_idx == e.question_idx && similar(&x.text, &e.text));
            if !dup {
                kept.push(e);
            }
        }
        kept
    }

    pub fn absorb(&mut self, entries: impl IntoIterator<Item = Entry>) {
        for e in entries {
            if let Some(q) = self.questions.get_mut(e.question_idx) {
                q.answered = true;
            }
            self.entries.push(e);
        }
    }

    pub fn open_questions(&self) -> Vec<usize> {
        self.questions.iter().enumerate()
            .filter(|(_, q)| !q.answered)
            .map(|(i, _)| i)
            .collect()
    }

    pub fn all_answered(&self) -> bool {
        self.questions.iter().all(|q| q.answered)
    }

    /// Precision of the cue layer: of the cues opened, how many produced
    /// an entry. The single number that says whether the design works.
    pub fn open_precision(&self) -> f32 {
        let opened: HashSet<&str> = self.trace.iter()
            .filter_map(|t| match &t.event {
                TraceEvent::Opened { cue, .. } => Some(cue.as_str()),
                _ => None,
            })
            .collect();
        if opened.is_empty() { return 0.0; }
        let contributed: HashSet<&str> =
            self.entries.iter().map(|e| e.cue_id.as_str()).collect();
        contributed.intersection(&opened).count() as f32 / opened.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> Env {
        Env {
            model: "test".to_string(),
            prompt_version: "v1".to_string(),
            store_cue_count: 0,
            store_index_hash: "hash".to_string(),
        }
    }

    fn budget() -> Budget {
        Budget { max_rounds: 3, beam_width: 2, max_opens: 5, max_descents: 2, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None }
    }

    fn nb(questions: usize) -> Notebook {
        let questions =
            (0..questions).map(|i| Question { text: format!("q{i}"), answered: false, current_state: false }).collect();
        Notebook::new("task".to_string(), questions, env(), budget())
    }

    fn entry(question_idx: usize, text: &str) -> Entry {
        Entry {
            question_idx,
            cue_id: "n001".to_string(),
            text: text.to_string(),
            from: Origin::Proposition { ctx: 0, src: 0 },
            stale: false,
        }
    }

    #[test]
    fn identical_text_is_similar_regardless_of_case_and_punctuation() {
        assert!(similar(
            "The connection pool was hardcoded to 20.",
            "the connection pool was hardcoded to 20"
        ));
    }

    #[test]
    fn a_restatement_that_only_adds_a_clause_is_similar() {
        // The real n018-twice shape: same substance, one trailing clause.
        assert!(similar(
            "the connection pool was hardcoded to 20",
            "the connection pool was hardcoded to 20, which nobody load tested"
        ));
    }

    #[test]
    fn genuinely_different_findings_are_not_similar() {
        assert!(!similar(
            "the connection pool was hardcoded to 20",
            "the session store moved from redis to postgres in march"
        ));
    }

    #[test]
    fn short_texts_are_compared_exactly() {
        // At three tokens an overlap ratio is noise — two of three words in
        // common would be 0.66 for one pair and 1.0 for another that merely
        // reorders, so anything short falls back to exact comparison.
        assert!(!similar("pool size 20", "pool size 200"));
        assert!(similar("pool size 20", "Pool size 20."));
    }

    #[test]
    fn novel_drops_a_finding_already_in_the_notebook() {
        let mut n = nb(1);
        n.absorb([entry(0, "the connection pool was hardcoded to 20")]);

        let kept = n.novel([entry(0, "the connection pool was hardcoded to 20, apparently")]);
        assert!(kept.is_empty(), "{kept:?}");
    }

    #[test]
    fn novel_drops_duplicates_within_one_batch() {
        let n = nb(1);
        let kept = n.novel([
            entry(0, "the connection pool was hardcoded to 20"),
            entry(0, "the connection pool was hardcoded to 20 apparently"),
            entry(0, "the session store moved from redis to postgres in march"),
        ]);
        assert_eq!(kept.len(), 2, "{kept:?}");
    }

    #[test]
    fn novel_keeps_the_same_text_under_a_different_question() {
        let mut n = nb(2);
        n.absorb([entry(0, "the connection pool was hardcoded to 20")]);

        let kept = n.novel([entry(1, "the connection pool was hardcoded to 20")]);
        assert_eq!(kept.len(), 1, "the same fact can answer two questions");
    }
}
