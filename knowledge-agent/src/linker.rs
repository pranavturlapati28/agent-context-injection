use serde::Deserialize;

use crate::client::{AgentError, LlmClient};

/// One verdict from [`classify_neighbors`]: how a newly created cue relates
/// to one retrieved candidate, if at all.
///
/// Nothing here is trusted. `cue` may name something that wasn't offered and
/// `from` may name neither end — the caller validates both against the real
/// pair and drops the verdict rather than guessing, the same rule
/// [`crate::classify_relationship`] follows.
pub struct NeighborVerdict {
    /// The candidate this verdict is about.
    pub cue: String,
    /// false = no edge belongs here. `why` says why not.
    pub related: bool,
    /// Which end the edge starts from — the new cue or `cue`.
    pub from: String,
    pub ty: knowledge_core::EdgeType,
    pub why: String,
}

/// Deliberately one call for the whole neighborhood rather than one per
/// candidate.
///
/// Direction and type are only decidable in context: whether a new cue
/// *supersedes* the thing it most resembles or is merely *related* to it
/// depends on what else sits beside it, and a classifier shown one pair at a
/// time cannot see that. Judging the set together also lets it decline the
/// near-duplicates that retrieval always returns — every candidate came back
/// because it was nearest, which is not evidence that any of them belong.
///
/// The cost argument points the same way (one request, not k), but the
/// reason is the first one: k independent calls would give k answers that
/// can contradict each other, and nothing downstream could reconcile them.
const LINK_SYSTEM: &str = "A new cue has just been added to a knowledge graph. You are shown it \
    in full, then a numbered list of existing cues that a search found nearest to it — each with \
    its claim, context and existing edges. Decide, for each candidate, whether an edge belongs \
    between it and the new cue. Return JSON only: {\"verdicts\": [{\"cue\": \"n004\", \
    \"related\": true|false, \"from\": \"n004\", \"type\": \"supersedes\" | \"superseded_by\" \
    | \"caused\" | \"caused_by\" | \"resolves\" | \"resolved_by\" | \"contradicts\" | \
    \"evidence_for\" | \"related\", \"why\": \"...\"}]}. Return one verdict per candidate, \
    using the candidate's own id in `cue`. `from` is whichever of the two the edge starts from \
    — for supersedes/caused/resolves and their _by inverses direction matters (from is the one \
    doing the superseding/causing/resolving); for contradicts/evidence_for/related it is \
    symmetric, pick either.\n\n\
    These candidates were retrieved by similarity, so most of them are here because they were \
    nearest, not because they belong. Being about the same subject is not a relationship. Set \
    related to false — and say why — for anything that is merely topically adjacent, already \
    linked, or a coincidental wording overlap; returning false for every candidate is a correct \
    and expected answer for a cue that genuinely stands alone. Do not reach for `related` as a \
    way of saying yes when no specific type fits: prefer false. Reserve `supersedes` for a cue \
    that actually replaces another's claim, not one that merely updates the same topic.\n\n\
    Superseding is exclusive and it is the one rule you cannot bend. A cue replaces at most one \
    other cue, and is replaced by at most one. Never return two supersedes verdicts for the new \
    cue, and never return supersedes against a candidate whose own edges already show it \
    superseded — its Edges section will say so. When a chain of cues covers the same ground, the \
    new cue supersedes the most recent link in that chain and is merely `related` to the older \
    ones, if anything at all.";

#[derive(Deserialize)]
struct VerdictWire {
    cue: String,
    related: bool,
    #[serde(default)]
    from: String,
    #[serde(default = "default_type", rename = "type")]
    ty: knowledge_core::EdgeType,
    #[serde(default)]
    why: String,
}

/// A `related: false` verdict has no type to give, and asking a model to
/// send one anyway invites it to fill the field and then talk itself into
/// the answer. This lets the field be absent; the caller drops the verdict
/// before the value is ever read.
fn default_type() -> knowledge_core::EdgeType {
    knowledge_core::EdgeType::Related
}

/// Asks how a new cue relates to each of its retrieved neighbors, in one
/// call.
///
/// `new_md` and each candidate's markdown should be
/// `knowledge_core::render::context(...)` output, so the classifier sees
/// claims, propositions, sources and — importantly — existing edges, which
/// is what lets it notice that a pair is already linked and abstain.
///
/// `correction` re-runs the same question after a slate came back
/// self-contradictory — see the caller, which is where the contradiction is
/// detectable because it is the side that knows the graph. Passed as
/// pre-formatted text rather than a structured type on purpose: what is
/// wrong with a slate is a fact about cue files and existing edges, and this
/// crate has no business knowing what either of those is.
pub async fn classify_neighbors(
    client: &LlmClient,
    new_id: &str,
    new_md: &str,
    candidates: &[(String, String)],
    correction: Option<&str>,
) -> Result<Vec<NeighborVerdict>, AgentError> {
    #[derive(Deserialize)]
    struct Wire {
        #[serde(default)]
        verdicts: Vec<VerdictWire>,
    }

    let listing: Vec<String> = candidates
        .iter()
        .enumerate()
        .map(|(i, (id, md))| format!("CANDIDATE {} — `{id}`:\n{md}", i + 1))
        .collect();

    let mut user = format!(
        "NEW CUE {new_id}:\n{new_md}\n\n---\n\n{} CANDIDATE(S):\n\n{}",
        candidates.len(),
        listing.join("\n\n---\n\n")
    );
    // Appended after the cues rather than prepended, so the correction is
    // the last thing read and the freshest instruction — and so the two
    // calls send a byte-identical prefix, which is the half a provider can
    // cache.
    if let Some(correction) = correction {
        user.push_str(&format!(
            "\n\n---\n\nYOUR PREVIOUS ANSWER WAS REJECTED.\n\n{correction}\n\n\
             Answer the whole question again, in the same format, for every candidate. \
             Keep the verdicts that were not part of the problem exactly as they were."
        ));
    }

    let wire: Wire = client.complete_json(LINK_SYSTEM, &user).await?;
    Ok(wire
        .verdicts
        .into_iter()
        .map(|v| NeighborVerdict {
            cue: v.cue,
            related: v.related,
            from: v.from,
            ty: v.ty,
            why: v.why,
        })
        .collect())
}
