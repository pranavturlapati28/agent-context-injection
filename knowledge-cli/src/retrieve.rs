//! The `--anchors ml` retriever: a search-narrowed shortlist of starting cues.
//!
//! This is where `knowledge-embed` and `knowledge-walk` are joined, and it
//! lives here because the CLI is the composition root — the only crate that
//! already links both. `knowledge-walk` states what it needs as
//! [`Retriever`](knowledge_walk::retriever::Retriever) and stays free of
//! candle and LanceDB; `knowledge-embed` owns the searching and the merge
//! and stays ignorant of what a walk is.
//!
//! So there is deliberately no retrieval logic here. Everything below is
//! adaptation: turning a task and its questions into query strings, and
//! naming how many candidates a walk can afford. Anything that ranks or
//! merges belongs in `knowledge_embed::search` next to `fuse`.

use std::path::Path;

use knowledge_core::{Cue, Question};
use knowledge_embed::{CueIndex, Embedder, SearchParams};
use knowledge_walk::retriever::{Retriever, Shortlist};

/// How many cues the shortlist carries into `select_anchors`.
///
/// This is the walk's recall ceiling and the first number worth tuning: a
/// cue that misses the cut is not merely ranked low, it is absent for the
/// whole run. The walk only ever moves to neighbours of what it has already
/// opened and never returns to search for more starting points, so a cue
/// outside this list *and* outside the reachable neighbourhood of every
/// anchor cannot be found at all.
///
/// Deliberately far wider than `beam_width`: the judge is what does the
/// precision work here, and narrowing further before it gets a look would
/// trade away recall that nothing downstream can recover.
pub const ANCHOR_CANDIDATES: usize = 25;

pub struct SearchRetriever {
    index: CueIndex,
    embedder: Embedder,
    params: SearchParams,
}

impl SearchRetriever {
    /// Opens the index and loads the embedding model, both held for the
    /// whole walk.
    ///
    /// The model costs roughly half a second to load against about 2ms to
    /// embed a string, so building one per question would make the load the
    /// entire cost of retrieval.
    pub async fn open(root: &Path) -> anyhow::Result<Self> {
        let index = CueIndex::init(root).await?;
        let embedder = Embedder::load().await?;
        Ok(Self { index, embedder, params: SearchParams::default() })
    }
}

impl Retriever for SearchRetriever {
    /// One query per question, plus one for the task.
    ///
    /// Per question because `select_anchors` drops any pick that can't name
    /// the question it serves — a shortlist that covers the task on average
    /// but leaves one question unrepresented can only produce droppable
    /// anchors for it. The task is searched too, as one query among them,
    /// since it carries framing the decomposition can lose.
    ///
    /// `cues` is ignored: the index already holds everything needed to
    /// answer, and consulting the slice as well would mean two sources of
    /// truth about which cues exist. `walk()` resolves the returned ids
    /// against the store and drops any that no longer land.
    async fn candidates(
        &self,
        task: &str,
        questions: &[Question],
        _cues: &[Cue],
        shortlist: Shortlist,
    ) -> anyhow::Result<Vec<String>> {
        let mut queries: Vec<&str> = vec![task];
        queries.extend(questions.iter().map(|q| q.text.as_str()));

        // Each query is fused no deeper than the shortlist will hold.
        // Leaving this at its default while `limit` shrinks would rank 25
        // cues per query and then throw most of them away, and the merge
        // would take its picks from a tail no caller ever sees.
        let params = SearchParams {
            candidates: shortlist.limit,
            min_similarity: shortlist.min_similarity,
            ..self.params
        };
        Ok(self
            .index
            .search_many(&queries, &self.embedder, &params, shortlist.limit)
            .await?)
    }
}
