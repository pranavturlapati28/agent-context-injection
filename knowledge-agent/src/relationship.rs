use serde::Deserialize;

use crate::client::{AgentError, LlmClient};

/// The agent's answer to "how (if at all) are these two cues related?" —
/// used by `knowledge-cli`'s `accept-edge-proposal` when no explicit
/// `--type` override is given.
pub struct RelationshipSuggestion {
    /// false = the agent doesn't think an edge belongs here at all.
    pub related: bool,
    /// Must be one of the two cue ids passed in — validated by the caller,
    /// not trusted. `to` is never asked of the model; it's just whichever
    /// of the two ids `from` isn't.
    pub from: String,
    pub ty: knowledge_core::EdgeType,
    pub why: String,
}

const CLASSIFY_SYSTEM: &str = "You decide how two cues in a knowledge graph relate, if at all. \
    You'll see each cue's full claim, context, and existing edges. Return JSON only: \
    {\"related\": true|false, \"from\": \"n001\", \"type\": \"supersedes\" | \"superseded_by\" \
    | \"caused\" | \"caused_by\" | \"resolves\" | \"resolved_by\" | \"contradicts\" | \
    \"evidence_for\" | \"related\", \"why\": \"...\"}. from is whichever of the two cue ids the \
    edge starts from — for supersedes/caused/resolves and their _by inverses, direction \
    matters (from is the one doing the superseding/causing/resolving); for \
    contradicts/evidence_for/related it's symmetric, pick either. Set related to false — and \
    explain why in `why` instead — if on closer look these don't actually need an edge \
    (already linked, coincidental overlap, etc.); don't force a weak fit into one of the nine \
    types just because one was asked for.";

/// Asks the agent how (if at all) two cues relate, given their full
/// rendered context (claim, propositions, sources, existing edges — so it
/// can notice a duplicate and abstain). `a_md`/`b_md` should be
/// `knowledge_core::render::context(...)`'s output for each cue.
pub async fn classify_relationship(
    client: &LlmClient,
    a_id: &str,
    a_md: &str,
    b_id: &str,
    b_md: &str,
    note_why: &str,
) -> Result<RelationshipSuggestion, AgentError> {
    #[derive(Deserialize)]
    struct Wire {
        related: bool,
        from: String,
        #[serde(rename = "type")]
        ty: knowledge_core::EdgeType,
        why: String,
    }

    let user = format!(
        "A walk noticed these two cues might be related: {note_why}\n\n\
         CUE {a_id}:\n{a_md}\n\n---\n\nCUE {b_id}:\n{b_md}"
    );
    let wire: Wire = client.complete_json(CLASSIFY_SYSTEM, &user).await?;
    Ok(RelationshipSuggestion { related: wire.related, from: wire.from, ty: wire.ty, why: wire.why })
}
