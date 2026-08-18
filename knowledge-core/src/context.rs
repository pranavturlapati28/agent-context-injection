use chrono::{DateTime, Utc};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Context {
    pub cue_id: String,
    pub meta: Meta,
    pub propositions: Vec<Proposition>,
    pub ground_truth: Vec<Source>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>, // "one-way: reverting rebuilds invalidation"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_by: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub owners: Vec<String>,
    pub written_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Proposition {
    pub text: String,
    pub src: usize, // position in ground_truth (the only addressing scheme)
    #[serde(default = "default_true")]
    pub current: bool, // false = stale, node still active
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    pub origin: String, // "adr/0012.md", "slack/#backend"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    pub date: DateTime<Utc>,
    pub role: SourceRole,
    pub text: String, // verbatim, never rewritten
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceRole {
    DecisionRecord,
    Discussion,
    Measurement,
    Code,
    External,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

fn default_true() -> bool {
    true
}
