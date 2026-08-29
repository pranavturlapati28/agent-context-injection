//! The unit that gets embedded.
//!
//! A cue becomes several rows: one for its claim, and one for each
//! proposition attached to it. Retrieval searches rows and rolls the hits up
//! by `cue_id`, because the walk anchors on cues — `select_anchors` returns
//! cue ids and `walk()` opens cues, so a proposition is never the answer, only
//! the evidence for one.
//!
//! Two decisions worth keeping straight, because they look redundant:
//!
//! **Every row's `embed_text` carries its cue's claim** — in full on the
//! claim row, as a lead on proposition rows. A proposition embedded on its
//! own floats free of what it is evidence *for* — "capped at 25 to match
//! max_connections" means very little without the decision it supports.
//! Repeating the claim anchors each vector to its cue; truncating it stops
//! the claim from drowning the proposition (see `CLAIM_LEAD`).
//!
//! **`search_text` does not.** BM25 scores against document frequency, so
//! duplicating a claim into all seven rows of a seven-proposition cue would
//! raise every claim term's document frequency sevenfold, drop its IDF, and
//! quietly make claim terms less discriminative across the whole corpus.
//! Vectors don't care; the inverted index does. So the FTS column holds only
//! the row's own text.

use knowledge_core::Cue;
use knowledge_core::context::Context;
use knowledge_core::cue::Validity;
use sha2::{Digest, Sha256};

/// Which part of a cue a row carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Claim,
    /// Addressed by position in `context_path` and then within that context's
    /// propositions. Two indices rather than one because a cue can carry
    /// several contexts — `context_path` is a `Vec` of content hashes and
    /// `Knowledge::get_source(id, ctx_idx, src_idx)` addresses through it.
    Proposition { ctx: usize, idx: usize },
}

impl Part {
    pub fn label(self) -> &'static str {
        match self {
            Part::Claim => "claim",
            Part::Proposition { .. } => "proposition",
        }
    }

    /// `(ctx_idx, prop_idx)` as stored — both null on a claim row.
    pub fn indices(self) -> (Option<u32>, Option<u32>) {
        match self {
            Part::Claim => (None, None),
            Part::Proposition { ctx, idx } => (Some(ctx as u32), Some(idx as u32)),
        }
    }
}

/// One embeddable row.
#[derive(Debug, Clone)]
pub struct Row {
    /// Upsert key. `n001` for a claim, `n001#c0#p3` for a proposition.
    pub row_id: String,
    /// Rollup key — what a search groups by to answer in cues.
    pub cue_id: String,
    pub part: Part,
    /// What the vector is computed from. Carries the claim; see module docs.
    pub embed_text: String,
    /// What BM25 indexes. This row's own text only; see module docs.
    pub search_text: String,
    pub kind: &'static str,
    pub status: &'static str,
    /// `false` for a proposition marked stale. Stored rather than dropped at
    /// ingest, so that "what did we used to believe?" stays answerable and so
    /// all three staleness signals — this, `status`, and the validity window —
    /// are query-time filters rather than one of them being a silent
    /// ingestion policy. Mirrors how `render::cue_index` keeps superseded
    /// cues and filters them at render.
    pub current: bool,
    /// Microseconds since the epoch. Both `None` for `Validity::Timeless`;
    /// `valid_end` alone is `None` for a window that hasn't closed.
    pub valid_start: Option<i64>,
    pub valid_end: Option<i64>,
}

impl Row {
    /// Covers everything the row *stores*, not just what it embeds.
    ///
    /// The distinction is load-bearing. Validity and status are columns and
    /// deliberately absent from `embed_text` — a date contributes nothing to
    /// a semantic match. If the hash covered only the embedded text, editing
    /// a cue's validity window would change nothing reconcile compares, and
    /// the stored columns would drift out of step with the cue files while
    /// reporting themselves up to date.
    ///
    /// The cost is that a status-only edit re-embeds, spending a model load
    /// on a vector that didn't need to change. The alternative — a second
    /// hash so metadata-only edits reuse the stored vector — means reading
    /// vectors back, which is exactly what `stored_hashes` avoids by
    /// selecting two narrow columns.
    pub fn row_hash(&self) -> String {
        // \u{1} can't occur in a claim, a proposition, or any of the enum
        // spellings, so no field can impersonate a boundary.
        let joined = format!(
            "{}\u{1}{}\u{1}{}\u{1}{}\u{1}{}\u{1}{:?}\u{1}{:?}",
            self.embed_text,
            self.search_text,
            self.kind,
            self.status,
            self.current,
            self.valid_start,
            self.valid_end,
        );
        Sha256::digest(joined.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// How much of the claim a *proposition* row carries.
///
/// The claim is there to give the proposition a subject — "capped at 25 to
/// match max_connections" means little without it. But mean pooling averages
/// over tokens, so a long claim repeated into every proposition row drowns
/// out the propositions themselves and lands all of one cue's vectors on
/// nearly the same point. That collapse defeats the entire reason for
/// storing propositions separately.
///
/// A lead is enough to anchor; the full claim has its own row.
const CLAIM_LEAD: usize = 100;

/// The first `max` characters of `claim`, cut at a word boundary.
///
/// Chars, not bytes — slicing a `String` mid-codepoint panics, and claims
/// carry identifiers and punctuation that are easy to land inside.
fn lead(claim: &str, max: usize) -> String {
    if claim.chars().count() <= max {
        return claim.to_string();
    }
    let cut: String = claim.chars().take(max).collect();
    let trimmed = match cut.rfind(char::is_whitespace) {
        // Only back up to a word boundary if one is reasonably near the end;
        // a single very long token would otherwise truncate to nothing.
        Some(i) if i >= max / 2 => &cut[..i],
        _ => cut.as_str(),
    };
    format!("{}…", trimmed.trim_end())
}

/// The full-claim header — a claim row's entire text.
fn header(cue: &Cue) -> String {
    header_with(cue, &cue.claim)
}

fn header_with(cue: &Cue, claim: &str) -> String {
    format!("{} | {}\nclaim: {}", cue.kind.as_str(), cue.status.as_str(), claim)
}

/// Microseconds for the two validity columns.
///
/// `Timeless` maps to both-null, which reads correctly under the filter
/// `(valid_start IS NULL OR valid_start <= T) AND (valid_end IS NULL OR
/// valid_end > T)` — a timeless cue passes at every T. An open-ended window
/// shares the null `valid_end` (both are currently valid, which is the right
/// answer); `valid_start` is what tells them apart.
fn validity_micros(valid: &Validity) -> (Option<i64>, Option<i64>) {
    match valid {
        Validity::Timeless => (None, None),
        Validity::Window { start, end } => {
            (Some(start.timestamp_micros()), end.map(|e| e.timestamp_micros()))
        }
    }
}

/// Every row a cue produces, given the contexts its `context_path` points at.
///
/// The claim row is unconditional. A cue created `--status open` with nothing
/// attached yet has no propositions at all, and without a claim row it would
/// be absent from the index entirely rather than merely thinly represented.
pub fn rows_for(cue: &Cue, contexts: &[Context]) -> Vec<Row> {
    let header = header(cue);
    let (valid_start, valid_end) = validity_micros(&cue.valid);
    let (kind, status) = (cue.kind.as_str(), cue.status.as_str());

    let mut rows = vec![Row {
        row_id: cue.id.clone(),
        cue_id: cue.id.clone(),
        part: Part::Claim,
        embed_text: header.clone(),
        search_text: cue.claim.clone(),
        kind,
        status,
        current: true,
        valid_start,
        valid_end,
    }];

    // Proposition rows carry only a lead of the claim; see `CLAIM_LEAD`.
    let short = header_with(cue, &lead(&cue.claim, CLAIM_LEAD));

    for (ctx, context) in contexts.iter().enumerate() {
        for (idx, proposition) in context.propositions.iter().enumerate() {
            rows.push(Row {
                row_id: format!("{}#c{ctx}#p{idx}", cue.id),
                cue_id: cue.id.clone(),
                part: Part::Proposition { ctx, idx },
                embed_text: format!("{short}\nproposition: {}", proposition.text),
                search_text: proposition.text.clone(),
                kind,
                status,
                current: proposition.current,
                valid_start,
                valid_end,
            });
        }
    }

    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use knowledge_core::context::{Confidence, Meta, Proposition};
    use knowledge_core::cue::{Kind, Status};
    use std::collections::HashMap;

    fn cue(claim: &str) -> Cue {
        Cue {
            id: "n001".to_string(),
            claim: claim.to_string(),
            kind: Kind::Decision,
            status: Status::Active,
            valid: Validity::Timeless,
            context_path: Vec::new(),
            edges: HashMap::new(),
        }
    }

    fn context(props: &[(&str, bool)]) -> Context {
        Context {
            cue_id: "n001".to_string(),
            meta: Meta {
                confidence: Confidence::High,
                constraints: Vec::new(),
                verified_by: None,
                owners: Vec::new(),
                written_at: chrono::Utc::now(),
            },
            propositions: props
                .iter()
                .map(|(text, current)| Proposition {
                    text: text.to_string(),
                    src: 0,
                    current: *current,
                })
                .collect(),
            ground_truth: Vec::new(),
        }
    }

    #[test]
    fn a_cue_with_no_context_still_produces_a_claim_row() {
        // Otherwise a cue created --status open with nothing attached is
        // absent from the index rather than thinly represented in it.
        let rows = rows_for(&cue("the pool was hardcoded to 20"), &[]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].part, Part::Claim);
        assert_eq!(rows[0].row_id, "n001");
    }

    #[test]
    fn every_proposition_row_carries_the_claim_but_only_its_own_search_text() {
        let rows = rows_for(&cue("the pool was hardcoded to 20"), &[context(&[("matches max_connections of 25", true)])]);

        let prop = &rows[1];
        assert!(prop.embed_text.contains("the pool was hardcoded to 20"), "anchored to the cue");
        assert!(prop.embed_text.contains("matches max_connections of 25"));
        // The BM25 side must NOT repeat the claim — see module docs on IDF.
        assert_eq!(prop.search_text, "matches max_connections of 25");
    }

    #[test]
    fn propositions_are_addressed_by_context_and_position() {
        let rows = rows_for(&cue("c"), &[context(&[("a", true), ("b", true)]), context(&[("z", true)])]);
        let ids: Vec<&str> = rows.iter().map(|r| r.row_id.as_str()).collect();
        // Two contexts on one cue is the case `Option<&Context>` would miss.
        assert_eq!(ids, ["n001", "n001#c0#p0", "n001#c0#p1", "n001#c1#p0"]);
    }

    #[test]
    fn a_stale_proposition_is_kept_and_flagged_rather_than_dropped() {
        let rows = rows_for(&cue("c"), &[context(&[("current one", true), ("old one", false)])]);
        assert_eq!(rows.len(), 3);
        assert!(rows[1].current);
        assert!(!rows[2].current, "stored for filtering, not silently discarded");
    }

    #[test]
    fn the_hash_moves_when_metadata_moves_even_though_the_text_does_not() {
        // The whole reason row_hash covers more than embed_text: without
        // this, editing a validity window leaves the columns stale while
        // reconcile reports the row up to date.
        let mut a = cue("same claim");
        let rows_a = rows_for(&a, &[]);

        a.valid = Validity::Window { start: chrono::Utc::now(), end: None };
        let rows_b = rows_for(&a, &[]);

        assert_eq!(rows_a[0].embed_text, rows_b[0].embed_text, "text is unchanged");
        assert_ne!(rows_a[0].row_hash(), rows_b[0].row_hash(), "but the row is not");
    }

    #[test]
    fn timeless_is_both_null_and_an_open_window_only_nulls_the_end() {
        let timeless = rows_for(&cue("c"), &[]);
        assert_eq!((timeless[0].valid_start, timeless[0].valid_end), (None, None));

        let mut open = cue("c");
        open.valid = Validity::Window { start: chrono::Utc::now(), end: None };
        let open = rows_for(&open, &[]);
        assert!(open[0].valid_start.is_some(), "start is what distinguishes it from timeless");
        assert_eq!(open[0].valid_end, None);
    }

    #[test]
    fn the_kind_column_uses_the_stored_spelling_not_the_debug_one() {
        let mut c = cue("c");
        c.kind = Kind::OpenIssue;
        // `{:?}` would give "OpenIssue", which matches nothing on disk.
        assert_eq!(rows_for(&c, &[])[0].kind, "open_issue");
    }

    #[test]
    fn a_long_claim_is_cut_down_on_proposition_rows_but_not_on_the_claim_row() {
        let long = "the connection pool was hardcoded to twenty because the database \
                    enforces a maximum of twenty five concurrent connections and we \
                    needed headroom for migrations";
        let rows = rows_for(&cue(long), &[context(&[("short supporting detail", true)])]);

        assert!(rows[0].embed_text.contains(long), "the claim row keeps the whole claim");
        assert!(
            rows[1].embed_text.len() < rows[0].embed_text.len(),
            "the proposition row carries only a lead"
        );
        assert!(rows[1].embed_text.contains("short supporting detail"));
        assert!(rows[1].embed_text.contains('…'), "and marks that it was cut");
    }

    #[test]
    fn lead_cuts_on_a_word_boundary_and_never_mid_character() {
        assert_eq!(lead("short", 100), "short", "under the limit is untouched");
        assert!(!lead("alpha beta gamma delta", 12).contains("delt"));
        // Multi-byte input: slicing by bytes here would panic outright.
        let accented = "café ".repeat(60);
        assert!(lead(&accented, 100).chars().count() <= 101);
    }
}
