mod client;
mod linker;
mod context_suggestion;
mod relationship;

pub use client::{AgentError, LlmClient, NoticeSink};
pub use linker::{classify_neighbors, NeighborVerdict};
pub use context_suggestion::{suggest_context, ContextSuggestion, ProposedProposition};
pub use relationship::{classify_relationship, RelationshipSuggestion};
