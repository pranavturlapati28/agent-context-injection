use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeType {
    Supersedes,
    SupersededBy,
    Caused,
    CausedBy,
    Resolves,
    ResolvedBy,
    Contradicts,
    EvidenceFor,
    Related,
}

impl EdgeType {
    pub fn inverse(self) -> EdgeType {
        match self {
            EdgeType::Supersedes => EdgeType::SupersededBy,
            EdgeType::SupersededBy => EdgeType::Supersedes,
            EdgeType::Caused => EdgeType::CausedBy,
            EdgeType::CausedBy => EdgeType::Caused,
            EdgeType::Resolves => EdgeType::ResolvedBy,
            EdgeType::ResolvedBy => EdgeType::Resolves,
            EdgeType::Contradicts => EdgeType::Contradicts,
            EdgeType::EvidenceFor => EdgeType::EvidenceFor,
            EdgeType::Related => EdgeType::Related,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            EdgeType::Supersedes => "supersedes",
            EdgeType::SupersededBy => "superseded_by",
            EdgeType::Caused => "caused",
            EdgeType::CausedBy => "caused_by",
            EdgeType::Resolves => "resolves",
            EdgeType::ResolvedBy => "resolved_by",
            EdgeType::Contradicts => "contradicts",
            EdgeType::EvidenceFor => "evidence_for",
            EdgeType::Related => "related",
        }
    }
}
