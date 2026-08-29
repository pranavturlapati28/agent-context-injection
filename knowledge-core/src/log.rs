use crate::context::Context;
use crate::cue::Cue;
use crate::edge::EdgeType;
use crate::edge_proposal::EdgeProposal;
use crate::notebook::Notebook;
use crate::provider::{Provider, ProviderConfig};
use chrono::{DateTime, Utc};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

pub const LOG_SCHEMA_VERSION: u32 = 1;

/// Who performed a mutation. Mandatory on every log entry: a store is
/// written by several different things, and "a cue changed" is close to
/// useless without knowing whether a human typed it or a walk inferred it.
/// Set once when the store is opened — see `Knowledge::open`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Actor {
    /// A human at the `knowledge` binary.
    Cli,
    /// knowledge-walk, writing traces and edge proposals.
    Walker,
    /// Automated context extraction from source documents.
    Extractor,
    /// Background maintenance (compaction, staleness sweeps).
    Manager,
    /// An MCP client driving the store on an agent's behalf.
    Mcp,
}

/// One state-changing operation, carrying the arguments it was called with.
///
/// Read-only calls (`load_cue`, `neighbors`, `list_cues`, ...) never appear
/// here — the log is an audit trail of writes, not an access log.
///
/// Contexts and traces are recorded by reference rather than by value: both
/// are already persisted under `store/` and `traces/`, and inlining them
/// would make the log larger than the store it describes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Mutation {
    /// The store's own creation — always the first line of the log.
    Init,
    AddCue {
        cue: Cue,
    },
    UpdateCue {
        cue: Cue,
    },
    DeleteCue {
        id: String,
    },
    /// Logged once for the pair, not once per side. `link` rewrites both
    /// endpoint cues, but the caller performed one operation.
    Link {
        from: String,
        ty: EdgeType,
        to: String,
    },
    DeleteEdge {
        from: String,
        ty: EdgeType,
        to: String,
    },
    AttachContext {
        cue_id: String,
        /// Content hash — the file under `store/` holding the full context.
        hash: String,
        propositions: usize,
        ground_truth: usize,
    },
    /// Records that a provider was configured, never the API key itself.
    /// The key lives in the gitignored `.config`; the log is committed.
    SetProviderConfig {
        provider: Provider,
        model: Option<String>,
    },
    SaveEdgeProposal {
        id: String,
        a: String,
        b: String,
        /// `None` when the write-time linker made it rather than a walk.
        walk_id: Option<String>,
    },
    DeleteEdgeProposal {
        id: String,
    },
    SaveTrace {
        walk_id: String,
        task: String,
        entries: usize,
    },
}

/// A single line of `.knowledge/log.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub schema_version: u32,
    pub at: DateTime<Utc>,
    pub actor: Actor,
    #[serde(flatten)]
    pub op: Mutation,
}

impl LogEntry {
    pub fn new(actor: Actor, op: Mutation) -> Self {
        LogEntry { schema_version: LOG_SCHEMA_VERSION, at: Utc::now(), actor, op }
    }
}

impl Mutation {
    /// The operation's name, matching the `op` field it serializes to.
    /// Used for the warning when a log write fails — the mutation itself
    /// already succeeded, so the message has to say which one went
    /// unrecorded.
    pub fn name(&self) -> &'static str {
        match self {
            Mutation::Init => "init",
            Mutation::AddCue { .. } => "add_cue",
            Mutation::UpdateCue { .. } => "update_cue",
            Mutation::DeleteCue { .. } => "delete_cue",
            Mutation::Link { .. } => "link",
            Mutation::DeleteEdge { .. } => "delete_edge",
            Mutation::AttachContext { .. } => "attach_context",
            Mutation::SetProviderConfig { .. } => "set_provider_config",
            Mutation::SaveEdgeProposal { .. } => "save_edge_proposal",
            Mutation::DeleteEdgeProposal { .. } => "delete_edge_proposal",
            Mutation::SaveTrace { .. } => "save_trace",
        }
    }

    pub fn add_cue(cue: &Cue) -> Self {
        Mutation::AddCue { cue: cue.clone() }
    }

    pub fn update_cue(cue: &Cue) -> Self {
        Mutation::UpdateCue { cue: cue.clone() }
    }

    pub fn attach_context(hash: &str, ctx: &Context) -> Self {
        Mutation::AttachContext {
            cue_id: ctx.cue_id.clone(),
            hash: hash.to_string(),
            propositions: ctx.propositions.len(),
            ground_truth: ctx.ground_truth.len(),
        }
    }

    pub fn set_provider_config(cfg: &ProviderConfig) -> Self {
        Mutation::SetProviderConfig { provider: cfg.provider, model: cfg.model.clone() }
    }

    pub fn save_edge_proposal(p: &EdgeProposal) -> Self {
        Mutation::SaveEdgeProposal {
            id: p.id.clone(),
            a: p.a.clone(),
            b: p.b.clone(),
            walk_id: p.walk_id.clone(),
        }
    }

    pub fn save_trace(nb: &Notebook) -> Self {
        Mutation::SaveTrace {
            walk_id: nb.walk_id.clone(),
            task: nb.task.clone(),
            entries: nb.entries.len(),
        }
    }
}
