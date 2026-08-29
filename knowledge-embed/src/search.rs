//! Turning a question into a shortlist of cues.
//!
//! Four retrieval surfaces, fused. They come from one table rather than four
//! indexes, because `part` already separates claim rows from proposition rows
//! and `search_text` already carries a BM25 index:
//!
//! ```text
//! dense  + part='claim'         dense  + part='proposition'
//! lexical+ part='claim'         lexical+ part='proposition'
//! ```
//!
//! Dense and lexical answer different failure modes and neither subsumes the
//! other. A question worded nothing like the cue that answers it is found by
//! vectors; an exact identifier or error string, which embeddings blur into
//! their neighbourhood, is found by BM25.
//!
//! **Fusion is by rank, not score.** Cosine distance and BM25 relevance have
//! no common scale — one is bounded, the other unbounded and corpus-relative —
//! so interpolating them means inventing a conversion. Reciprocal Rank Fusion
//! only asks where a result placed in each list, which is comparable by
//! construction.
//!
//! Everything is rolled up to cues before fusing, because the walk anchors on
//! cues: `select_anchors` returns cue ids and `walk()` opens cues. A
//! proposition is evidence for an answer, never the answer.

use std::collections::{HashMap, HashSet};

use crate::row::Part;

/// Which of the four lists a result came from. Carried through fusion so a
/// caller can see *why* a cue surfaced — a cue found by every surface is a
/// different kind of hit from one found only by exact keyword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    DenseClaim,
    DenseProposition,
    LexicalClaim,
    LexicalProposition,
}

impl Surface {
    /// The `part` value this surface searches.
    pub fn part(self) -> &'static str {
        match self {
            Surface::DenseClaim | Surface::LexicalClaim => "claim",
            Surface::DenseProposition | Surface::LexicalProposition => "proposition",
        }
    }

    pub fn is_dense(self) -> bool {
        matches!(self, Surface::DenseClaim | Surface::DenseProposition)
    }

    /// All four, in the order results are fused. Order only breaks ties.
    pub const ALL: [Surface; 4] = [
        Surface::DenseClaim,
        Surface::DenseProposition,
        Surface::LexicalClaim,
        Surface::LexicalProposition,
    ];
}

/// The specific row that matched.
///
/// `ctx_idx`/`prop_idx` are the payoff of indexing propositions separately:
/// a hit doesn't just say *this cue is relevant*, it says *this cue is
/// relevant because of this specific piece of evidence*. That is directly
/// usable by `select_anchors`, which refuses picks that can't say what they
/// are for, and it addresses back into `context_path` the same way
/// `DescendTrigger` does.
#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    pub row_id: String,
    pub cue_id: String,
    pub part: Part,
    /// The row's own text — the proposition, or the claim.
    pub search_text: String,
}

/// One surface's results, already reduced to one entry per cue.
#[derive(Debug, Clone)]
pub struct RankedList {
    pub surface: Surface,
    /// Best-ranked match per cue, in rank order, best first.
    pub matches: Vec<Match>,
}

impl RankedList {
    /// Collapses raw row hits to one per cue, keeping each cue's best rank.
    ///
    /// Max-aggregation rather than summing a cue's rows: a cue with seven
    /// propositions would otherwise accumulate seven contributions and
    /// outrank a sharper match simply for being better documented. Rank
    /// order is preserved, so "best" is just "first seen".
    pub fn from_hits(surface: Surface, hits: Vec<Match>) -> Self {
        let mut seen = HashMap::new();
        let mut matches = Vec::new();
        for hit in hits {
            if seen.insert(hit.cue_id.clone(), ()).is_none() {
                matches.push(hit);
            }
        }
        RankedList { surface, matches }
    }
}

/// A fused result: one cue, with the evidence that surfaced it.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub cue_id: String,
    /// Reciprocal-rank-fusion score. Comparable within one search only —
    /// it has no absolute meaning and shouldn't be thresholded.
    pub score: f32,
    /// The match from whichever surface ranked this cue highest.
    pub best: Match,
    /// Every surface that found it, in `Surface::ALL` order.
    pub surfaces: Vec<Surface>,
}

/// Knobs, with the defaults the pipeline was designed around.
#[derive(Debug, Clone, Copy)]
pub struct SearchParams {
    /// Depth retrieved from each of the four surfaces before fusion.
    pub per_surface: usize,
    /// RRF's damping constant. 60 is the value from the original paper and
    /// the de-facto default; it flattens the difference between ranks 1 and
    /// 2 enough that agreement across surfaces outweighs any single list's
    /// confidence.
    pub rrf_k: f32,
    /// How many fused cues to return.
    pub candidates: usize,
    /// Exclude propositions marked stale.
    pub only_current: bool,
    /// Exclude cues whose lifecycle has ended.
    pub include_superseded: bool,
    /// Cosine similarity a dense hit must reach to count, 0.0-1.0.
    ///
    /// `None` — the default — is top-N with no floor: a vector search
    /// returns the nearest `per_surface` rows whether or not anything is
    /// near, so a query about a subject the store does not cover still
    /// comes back full. That is survivable when the shortlist is long
    /// enough to look like a grab-bag, and actively misleading when it is
    /// short, because shortness itself reads as a relevance signal.
    ///
    /// Applies to the dense surfaces only. BM25 already abstains — it
    /// returns nothing when no term matches — so it needs no equivalent,
    /// and its scores are on an unbounded corpus-relative scale that no
    /// fixed threshold could be written against anyway.
    ///
    /// **This does not put scores back into ranking.** Fusion is still by
    /// rank alone (see `fuse`). A floor asks "is this a candidate at all",
    /// a question answerable within one surface's own metric, which is
    /// exactly what comparing two surfaces' scores would not be.
    pub min_similarity: Option<f32>,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            per_surface: 50,
            rrf_k: 60.0,
            candidates: 25,
            only_current: true,
            include_superseded: false,
            min_similarity: None,
        }
    }
}

impl SearchParams {
    /// The SQL predicate for one surface.
    ///
    /// Built from enum-derived strings and booleans only — no query text
    /// reaches it, so there is nothing here for a caller to inject through.
    pub fn filter(&self, surface: Surface) -> String {
        let mut clauses = vec![format!("part = '{}'", surface.part())];
        if self.only_current {
            clauses.push("current = true".to_string());
        }
        if !self.include_superseded {
            clauses.push("status != 'superseded'".to_string());
        }
        clauses.join(" AND ")
    }
}

/// Reciprocal Rank Fusion over the four lists.
///
/// `score(cue) = Σ 1 / (k + rank)` across every list the cue appears in,
/// ranks being 1-based. A cue found modestly by several surfaces beats one
/// found brilliantly by a single surface, which is the property worth having:
/// agreement between an embedding and a keyword index is real evidence, while
/// one list's top hit is one model's opinion.
///
/// Pure, so the ranking logic is testable without a database, a model, or a
/// network — which is most of what can actually be wrong here.
pub fn fuse(lists: &[RankedList], params: &SearchParams) -> Vec<Hit> {
    let mut scores: HashMap<&str, f32> = HashMap::new();
    let mut best: HashMap<&str, (usize, &Match, Surface)> = HashMap::new();
    let mut surfaces: HashMap<&str, Vec<Surface>> = HashMap::new();

    for list in lists {
        for (i, m) in list.matches.iter().enumerate() {
            let rank = i + 1;
            *scores.entry(&m.cue_id).or_insert(0.0) += 1.0 / (params.rrf_k + rank as f32);
            surfaces.entry(&m.cue_id).or_default().push(list.surface);
            // Better rank wins; at equal rank a proposition beats a claim.
            //
            // `best` exists to tell the caller *why* a cue surfaced, and a
            // claim match says only "this cue's summary looked similar" —
            // which the caller already has, since the claim is right there on
            // the cue. A proposition match says something it doesn't have:
            // the specific evidence that hit. When both surfaces agree at the
            // same rank, the more specific one is the more useful answer.
            best.entry(&m.cue_id)
                .and_modify(|held| {
                    let better_rank = rank < held.0;
                    let more_specific = rank == held.0
                        && held.1.part == Part::Claim
                        && m.part != Part::Claim;
                    if better_rank || more_specific {
                        *held = (rank, m, list.surface);
                    }
                })
                .or_insert((rank, m, list.surface));
        }
    }

    let mut hits: Vec<Hit> = scores
        .into_iter()
        .map(|(cue_id, score)| {
            let (_, m, _) = best[cue_id];
            Hit {
                cue_id: cue_id.to_string(),
                score,
                best: m.clone(),
                surfaces: surfaces.remove(cue_id).unwrap_or_default(),
            }
        })
        .collect();

    // Descending score; cue id breaks ties so the same inputs always produce
    // the same order — an eval that reshuffles on every run can't be diffed.
    hits.sort_by(|a, b| {
        b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal).then(a.cue_id.cmp(&b.cue_id))
    });
    hits.truncate(params.candidates);
    hits
}

/// Round-robin across several queries' fused results, best rank first.
///
/// `fuse` merges the four surfaces of *one* query; this merges *several
/// queries* — a walk asks one per question plus one for the task, and the
/// two steps are separate because their inputs differ in kind.
///
/// **Interleaved by rank, not by score.** An RRF score is a sum over
/// whatever that query's four surfaces happened to return, so two queries'
/// scores are not on a common scale — the same objection that rules out
/// interpolating cosine against BM25, one level up. Position asks only "how
/// did this query rate its own best pick", which is comparable.
///
/// The round-robin is the point, not an implementation detail: taking each
/// query's best before any query's second guarantees a narrow question is
/// represented rather than buried under a broad one's runners-up. A caller
/// that needs every question covered — `select_anchors` drops any pick that
/// can't name the question it serves — depends on exactly that.
///
/// Cue ids rather than `Hit`s, deliberately: `Hit::score` is meaningful only
/// within the single search that produced it, and carrying it into a merged
/// list would put a number next to each entry that no longer means what it
/// looks like. Same reasoning as `collect` leaving the distance column
/// unread — a misleading number is worse than no number.
pub fn interleave(lists: &[Vec<String>], limit: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let depth = lists.iter().map(Vec::len).max().unwrap_or(0);

    for rank in 0..depth {
        for list in lists {
            if out.len() == limit {
                return out;
            }
            if let Some(id) = list.get(rank)
                && seen.insert(id.as_str())
            {
                out.push(id.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(cue: &str, row: &str, part: Part) -> Match {
        Match {
            row_id: row.to_string(),
            cue_id: cue.to_string(),
            part,
            search_text: format!("text of {row}"),
        }
    }

    fn claim(cue: &str) -> Match {
        m(cue, cue, Part::Claim)
    }

    fn prop(cue: &str, idx: usize) -> Match {
        m(cue, &format!("{cue}#c0#p{idx}"), Part::Proposition { ctx: 0, idx })
    }

    fn list(surface: Surface, matches: Vec<Match>) -> RankedList {
        RankedList { surface, matches }
    }

    #[test]
    fn a_cue_found_by_several_surfaces_beats_one_found_brilliantly_by_one() {
        // n002 is rank 1 on a single surface; n001 is rank 2 on three.
        // Agreement across independent surfaces is the stronger signal.
        let lists = vec![
            list(Surface::DenseClaim, vec![claim("n002"), claim("n001")]),
            list(Surface::DenseProposition, vec![prop("n003", 0), prop("n001", 0)]),
            list(Surface::LexicalClaim, vec![claim("n003"), claim("n001")]),
        ];
        let hits = fuse(&lists, &SearchParams::default());
        assert_eq!(hits[0].cue_id, "n001", "{hits:#?}");
    }

    #[test]
    fn every_surface_that_found_a_cue_is_recorded() {
        let lists = vec![
            list(Surface::DenseClaim, vec![claim("n001")]),
            list(Surface::LexicalProposition, vec![prop("n001", 2)]),
        ];
        let hits = fuse(&lists, &SearchParams::default());
        assert_eq!(hits[0].surfaces, vec![Surface::DenseClaim, Surface::LexicalProposition]);
    }

    #[test]
    fn at_equal_rank_the_proposition_is_reported_over_the_claim() {
        // Both surfaces put n001 first. The claim adds nothing the caller
        // doesn't already hold; the proposition names the actual evidence.
        let lists = vec![
            list(Surface::DenseClaim, vec![claim("n001")]),
            list(Surface::LexicalProposition, vec![prop("n001", 0)]),
        ];
        let hits = fuse(&lists, &SearchParams::default());
        assert_eq!(hits[0].best.part, Part::Proposition { ctx: 0, idx: 0 });
    }

    #[test]
    fn a_better_rank_still_wins_over_mere_specificity() {
        // Specificity only breaks ties — it must not override a clearly
        // stronger placement on another surface.
        let lists = vec![
            list(Surface::DenseClaim, vec![claim("n001")]),
            list(Surface::LexicalProposition, vec![prop("n009", 0), prop("n001", 0)]),
        ];
        let hits = fuse(&lists, &SearchParams::default());
        let best = &hits.iter().find(|h| h.cue_id == "n001").unwrap().best;
        assert_eq!(best.part, Part::Claim, "rank 1 beats rank 2");
    }

    #[test]
    fn the_best_ranked_match_is_the_one_reported_back() {
        // n001 places 3rd densely but 1st lexically; the caller should be
        // handed the lexical row, since that's the evidence that surfaced it.
        let lists = vec![
            list(Surface::DenseClaim, vec![claim("n007"), claim("n008"), claim("n001")]),
            list(Surface::LexicalProposition, vec![prop("n001", 4)]),
        ];
        let hits = fuse(&lists, &SearchParams::default());
        let best = &hits.iter().find(|h| h.cue_id == "n001").unwrap().best;
        assert_eq!(best.row_id, "n001#c0#p4");
        assert_eq!(best.part, Part::Proposition { ctx: 0, idx: 4 });
    }

    #[test]
    fn a_cue_matching_many_propositions_is_counted_once_per_surface() {
        // Otherwise a well-documented cue accumulates a contribution per
        // proposition and outranks a sharper match for being verbose.
        let raw = vec![prop("n001", 0), prop("n001", 1), prop("n001", 2), prop("n002", 0)];
        let reduced = RankedList::from_hits(Surface::DenseProposition, raw);

        assert_eq!(reduced.matches.len(), 2);
        assert_eq!(reduced.matches[0].row_id, "n001#c0#p0", "its best-ranked row survives");
        assert_eq!(reduced.matches[1].cue_id, "n002");
    }

    #[test]
    fn results_are_capped_and_deterministically_ordered() {
        let many: Vec<Match> = (0..40).map(|i| claim(&format!("n{i:03}"))).collect();
        let params = SearchParams { candidates: 5, ..SearchParams::default() };
        let hits = fuse(&[list(Surface::DenseClaim, many.clone())], &params);

        assert_eq!(hits.len(), 5);
        let again = fuse(&[list(Surface::DenseClaim, many)], &params);
        assert_eq!(hits, again, "same inputs, same order");
    }

    #[test]
    fn filters_narrow_by_part_and_by_staleness() {
        let params = SearchParams::default();
        assert_eq!(
            params.filter(Surface::DenseProposition),
            "part = 'proposition' AND current = true AND status != 'superseded'"
        );

        let loose = SearchParams { only_current: false, include_superseded: true, ..params };
        assert_eq!(loose.filter(Surface::LexicalClaim), "part = 'claim'");
    }

    #[test]
    fn no_lists_is_no_hits_rather_than_a_panic() {
        assert!(fuse(&[], &SearchParams::default()).is_empty());
        assert!(fuse(&[list(Surface::DenseClaim, vec![])], &SearchParams::default()).is_empty());
    }

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_query_is_represented_before_any_query_gets_its_second_pick() {
        // The property `select_anchors`' question gate depends on: a narrow
        // question whose best cue ranks 1st must not be pushed below a broad
        // question's 2nd and 3rd.
        let lists = vec![ids(&["a1", "a2", "a3"]), ids(&["b1", "b2"]), ids(&["c1"])];
        assert_eq!(interleave(&lists, 10), ids(&["a1", "b1", "c1", "a2", "b2", "a3"]));
    }

    #[test]
    fn a_cue_several_queries_agree_on_is_listed_once_at_its_best_rank() {
        let lists = vec![ids(&["x", "y"]), ids(&["x", "z"])];
        assert_eq!(interleave(&lists, 10), ids(&["x", "y", "z"]));
    }

    #[test]
    fn the_merge_limit_is_a_hard_cap_even_mid_round() {
        let lists = vec![ids(&["a1", "a2"]), ids(&["b1", "b2"])];
        assert_eq!(interleave(&lists, 3), ids(&["a1", "b1", "a2"]));
    }

    #[test]
    fn queries_of_uneven_depth_do_not_stop_the_merge_early() {
        // `a` runs out at rank 0; `b`'s deeper results must still be reached.
        let lists = vec![ids(&["a1"]), ids(&["b1", "b2", "b3"])];
        assert_eq!(interleave(&lists, 10), ids(&["a1", "b1", "b2", "b3"]));
    }

    #[test]
    fn nothing_retrieved_is_an_empty_shortlist_rather_than_a_panic() {
        assert!(interleave(&[], 10).is_empty());
        assert!(interleave(&[vec![], vec![]], 10).is_empty());
        assert!(interleave(&[ids(&["a"])], 0).is_empty());
    }
}
