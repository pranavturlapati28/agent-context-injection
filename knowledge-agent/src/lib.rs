mod client;
mod context_suggestion;
mod relationship;

pub use client::{AgentError, LlmClient};
pub use context_suggestion::{suggest_context, ContextSuggestion, ProposedProposition};
pub use relationship::{classify_relationship, RelationshipSuggestion};
