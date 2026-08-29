use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::EdgeType;

/// A relationship a classifier already worked out, carried on the proposal
/// so review doesn't have to ask again.
///
/// Only the write-time linker fills this in: it has already rendered both
/// cues and made the call, and discarding that to re-classify at accept
/// time would pay for the same answer twice and could give a different one.
/// A walk's proposals leave it `None` — `extract` says two cues *seem*
/// related, which is not the same claim and was never asked to be.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Suggested {
    /// Which of `a`/`b` the edge starts from. Validated against the pair
    /// before it is ever written; never trusted straight from a model.
    pub from: String,
    #[serde(rename = "type")]
    pub ty: EdgeType,
}

/// A candidate edge for a human to rule on: two cues that seemed related
/// with nothing linking them. Durable and reviewable — `accept`/`reject`
/// are the only ways it goes away.
///
/// Two things make them, and the difference shows up in the fields. A walk's
/// `MissingEdge` note is an observation made in passing while reading one
/// cue for another purpose, so it carries a `walk_id` and no suggestion. The
/// write-time linker's is the whole point of the call it made, so it carries
/// a `suggested` type and direction and no walk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeProposal {
    /// `"<walk_id>-<idx>"` from a walk, `"<cue_id>-<idx>"` from the linker.
    /// Both prefixes are already unique per batch — a walk id is a UUID and
    /// a cue id is never reused — so this needs no separate id scheme.
    pub id: String,
    pub a: String,
    pub b: String,
    /// The reasoning behind it, carried through verbatim from whichever
    /// call made it.
    pub why: String,
    /// The walk that noticed this, or `None` when the write-time linker
    /// made it and there was no walk.
    ///
    /// `Option` rather than a sentinel so the two origins stay
    /// distinguishable, and because serde reads a bare string straight into
    /// `Some` — proposals written before this field became optional still
    /// load unchanged.
    #[serde(default)]
    pub walk_id: Option<String>,
    pub noticed_at: DateTime<Utc>,
    /// What the classifier concluded, when one has already run. See
    /// [`Suggested`].
    #[serde(default)]
    pub suggested: Option<Suggested>,
}

impl EdgeProposal {
    /// Where this came from, as one short phrase for a listing.
    pub fn origin(&self) -> String {
        match &self.walk_id {
            Some(walk_id) => format!("walk {walk_id}"),
            None => "write-time linker".to_string(),
        }
    }
}
