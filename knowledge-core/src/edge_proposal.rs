use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// A candidate edge surfaced by a walk's `MissingEdge` note: two cues that
/// seemed related with nothing linking them. Durable and reviewable —
/// `accept`/`reject` are the only ways it goes away.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeProposal {
    /// "<walk_id>-<idx>" — walk_id is already a UUID, so this needs no
    /// separate id-generation scheme.
    pub id: String,
    pub a: String,
    pub b: String,
    /// The MissingEdge note's own reasoning, carried through verbatim.
    pub why: String,
    pub walk_id: String,
    pub noticed_at: DateTime<Utc>,
}
