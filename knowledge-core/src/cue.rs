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
