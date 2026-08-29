use crate::edge::EdgeType;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use clap::{ValueEnum};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Cue {
    pub id: String,
    pub claim: String,
    pub kind: Kind,
    pub status: Status,
    pub valid: Validity,
    pub context_path: Vec<String>,
    pub edges: HashMap<EdgeType, Vec<String>>,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Active,
    Open,
    Resolved,
    Superseded,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Decision,
    Incident,
    OpenIssue,
    Fix,
    Invariant,
    Observation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Validity {
    Timeless,
    Window {
        start: DateTime<Utc>,
        end: Option<DateTime<Utc>>,
    },
}

impl Kind {
    /// The serde form — the exact string sitting in the cue's JSON on disk.
    ///
    /// Exists because `{:?}` gives `OpenIssue` and `render::kind_label` gives
    /// `open-issue`, so a third spelling was one careless `format!` away.
    /// Anything that has to match what's stored uses this.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Decision => "decision",
            Kind::Incident => "incident",
            Kind::OpenIssue => "open_issue",
            Kind::Fix => "fix",
            Kind::Invariant => "invariant",
            Kind::Observation => "observation",
        }
    }
}

impl Status {
    /// The serde form, for the same reason as `Kind::as_str`.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Active => "active",
            Status::Open => "open",
            Status::Resolved => "resolved",
            Status::Superseded => "superseded",
        }
    }
}

#[cfg(test)]
mod naming_tests {
    use super::*;

    /// The bug this exists to prevent: an index column written with `{:?}`
    /// that neither a filter nor a serialized cue ever matches. Asserting
    /// against serde's own output means a renamed variant breaks here rather
    /// than silently in a query.
    #[test]
    fn as_str_matches_what_serde_actually_writes() {
        for kind in [
            Kind::Decision,
            Kind::Incident,
            Kind::OpenIssue,
            Kind::Fix,
            Kind::Invariant,
            Kind::Observation,
        ] {
            let serialized = serde_json::to_string(&kind).unwrap();
            assert_eq!(serialized, format!("{:?}", kind.as_str()), "{kind:?}");
        }
        for status in [Status::Active, Status::Open, Status::Resolved, Status::Superseded] {
            let serialized = serde_json::to_string(&status).unwrap();
            assert_eq!(serialized, format!("{:?}", status.as_str()), "{status:?}");
        }
    }
}
