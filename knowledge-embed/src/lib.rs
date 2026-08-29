//! Vector and full-text ingestion for a `knowledge` store.
//!
//! This crate owns everything about embeddings: the model, the compute, and
//! the LanceDB table they land in. `knowledge-core` owns the cue files and
//! knows nothing about any of it.
//!
//! Dependency direction is one-way and deliberate: **embed depends on core,
//! never the reverse.** Core is the leaf every other crate sits on, and
//! `knowledge-eval` depends on it for two rendering constants — inverting
//! this would put candle, Arrow and LanceDB underneath that, and underneath
//! `knowledge-agent` and the GUI besides. The wiring ("a cue was added,
//! index it") belongs to `knowledge-cli`, which is already the composition
//! root.
//!
//! ```text
//! Embedder::load()          fetch bge-micro-v2, once per process
//! CueIndex::init(root)      open (or create) .knowledge/embeddings
//! index.ingest(&cues, &e)   embed claims, upsert by cue id
//! index.ensure_fts_index()  BM25 over the claim column
//! ```
//!
//! Ingestion only, for now — nothing here searches. The table it builds is
//! shaped for hybrid retrieval (a `vector` column and an FTS-indexed `claim`
//! column side by side), but fusing those two result sets belongs to
//! whatever ends up doing the querying.

pub mod model;
pub mod row;
pub mod search;
pub mod store;

pub use model::{DIMS, Embedder};
pub use row::{Part, Row, rows_for};
pub use search::{Hit, Match, SearchParams, Surface};
pub use store::{CueIndex, Reconciled, schema};

/// What can go wrong ingesting.
///
/// Variants are split by *what a caller can do about it*, not by which
/// library produced them: a missing model download is worth retrying, a
/// dimension mismatch never is. The underlying errors are carried rather
/// than flattened to strings so the cause survives into whatever reports it.
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("reading or writing the index: {0}")]
    Io(#[from] std::io::Error),

    #[error("fetching the model from huggingface: {0}")]
    Hub(#[from] hf_hub::HFError),

    /// `tokenizers` errors are `Box<dyn Error>` and not `Sync`, which makes
    /// them awkward to carry across an async boundary — kept as text so this
    /// enum stays `Send + Sync` and can cross one.
    #[error("tokenizer: {0}")]
    Tokenizer(String),

    #[error("running the model: {0}")]
    Model(#[from] candle_core::Error),

    #[error("reading the model config: {0}")]
    Config(#[from] serde_json::Error),

    #[error("building the record batch: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("lancedb: {0}")]
    Lance(#[from] lancedb::Error),

    #[error("{0}")]
    Path(String),
}

