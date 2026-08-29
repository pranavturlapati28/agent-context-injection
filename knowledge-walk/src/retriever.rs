//! Where a walk's starting points come from.
//!
//! `select_anchors` can only pick from what it is shown, so whatever fills
//! this list decides the ceiling on every anchor the walk will ever have.
//! That is the one decision in the walk made with no information at all —
//! nothing has been read yet — which is exactly why it is worth being able
//! to swap and measure rather than hardcode.
//!
//! Two implementations exist, and the important thing is that **showing the
//! whole store is one of them**. Anchoring has always narrowed the store to
//! a listing; "all of it" is a narrowing with the cut set to infinity, not a
//! different kind of operation. Modelling it that way leaves `walk()` with
//! one code path instead of a branch, and makes the two modes directly
//! comparable in an eval: same prompt, same rendering, same validation —
//! only the candidate set differs, so any measured difference is
//! attributable to retrieval and nothing else.
//!
//! Kept as a trait rather than calling `knowledge-embed` directly for the
//! same reason [`crate::judge::Judge`] is a trait with a single real
//! implementation: the interesting logic is what `walk()` does with the
//! answer — a candidate that no longer exists, more candidates than the
//! beam is wide, none at all — and a trait is what lets those be tested
//! without a LanceDB table and a 70MB model download.

use knowledge_core::notebook::Budget;
use knowledge_core::{Cue, Question};

/// What the anchoring step is allowed to be shown.
///
/// A struct rather than two parameters because the pair is one decision —
/// how hard to cut — and because they interact: a floor is what makes a
/// small `limit` safe, since without one a short list is simply the nearest
/// `limit` rows however far away they are, and its shortness reads as
/// selectivity it does not have.
#[derive(Debug, Clone, Copy)]
pub struct Shortlist {
    /// Most cues to return. An implementation may return fewer.
    pub limit: usize,
    /// Cosine similarity floor, 0.0-1.0, or `None` for no floor.
    pub min_similarity: Option<f32>,
}

impl From<&Budget> for Shortlist {
    fn from(b: &Budget) -> Self {
        Shortlist { limit: b.anchor_candidates, min_similarity: b.anchor_min_similarity }
    }
}

/// Supplies the cues `select_anchors` gets to choose from.
///
/// Returns ids rather than cues: `walk()` already holds every cue in memory
/// and indexes them by id, so handing back clones would duplicate the store
/// to say something an id already says. Order is meaningful — best first —
/// though nothing downstream is required to honour it, since the renderer
/// sorts and the judge re-ranks regardless.
/// `walk()` awaits this directly rather than spawning it, so the future
/// doesn't need to be `Send` — the same reason `Judge` silences this lint
/// rather than desugaring to `-> impl Future + Send`.
#[allow(async_fn_in_trait)]
pub trait Retriever {
    /// `cues` is the whole store, already loaded. An implementation is free
    /// to ignore it and consult an index instead; it's passed so that the
    /// trivial implementations don't have to do I/O to answer.
    ///
    /// Errors abort the walk. That's deliberate: a retriever that fails has
    /// not returned "no candidates", it has returned nothing at all, and
    /// silently anchoring on an empty listing would look identical to a
    /// store with nothing relevant in it.
    /// `shortlist` comes from the walk's `Budget`. Passed per call rather
    /// than held by the implementation so that the numbers the walk records
    /// are the numbers it used — a retriever configured separately could
    /// disagree with the budget in the notebook, and the manifest would
    /// then describe a run that didn't happen.
    ///
    /// Returning fewer than `limit` is expected under a floor, and is the
    /// point of having one: **an empty result is a real answer**, meaning
    /// the store holds nothing near enough to be worth anchoring on.
    async fn candidates(
        &self,
        task: &str,
        questions: &[Question],
        cues: &[Cue],
        shortlist: Shortlist,
    ) -> anyhow::Result<Vec<String>>;
}

/// Every cue in the store — the behaviour anchoring has always had.
///
/// No filtering happens here even though the renderer will hide superseded
/// cues: that's `CueIndexOptions`' job, and doing it twice would mean two
/// places to keep in step for no gain.
pub struct WholeStore;

impl Retriever for WholeStore {
    /// `shortlist` is ignored: "the whole store" is unbounded by
    /// definition, and cutting here would silently make `--anchors agentic`
    /// a narrowing too, which is the one thing it exists not to be.
    async fn candidates(
        &self,
        _task: &str,
        _questions: &[Question],
        cues: &[Cue],
        _shortlist: Shortlist,
    ) -> anyhow::Result<Vec<String>> {
        Ok(cues.iter().map(|c| c.id.clone()).collect())
    }
}
