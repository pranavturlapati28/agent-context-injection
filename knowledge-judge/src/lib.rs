//! The judge: what a knowledge store is actually worth to a coding agent.
//!
//! `eval run walk` measures the walk against expectations written by hand —
//! did it open the cues someone said it should. That is a proxy. This
//! measures the thing the proxy stands for: hand a coding agent the same
//! task under four different contexts, let it write code, and have a blind
//! reviewer rate what came out.
//!
//! ```text
//! walk once per task           the notebook every arm is defined against
//!   ├── no_data                the floor
//!   ├── all_data               every cue, unfiltered
//!   ├── walk                   the notebook
//!   └── poisoned               the notebook, central decision inverted
//! blind review                 each patch rated, then all of them ranked
//! rubric                       the notebook itself, scored against a rubric
//! ```
//!
//! The two halves — the ablation and the rubric — are one command rather
//! than two because they share the walk. Run separately they would walk each
//! task twice, and the notebook the coding agents were handed would not be
//! the notebook the rubric scored.
//!
//! Everything here is a target for [`knowledge_eval`], which supplies the
//! manifest, run numbering, concurrency, resume, and the diff. This crate
//! contributes the cases, the metrics, the tables, and one thing the walk
//! target didn't need: a `compare` that can line up two arms *within* one
//! label. See [`compare`].

pub mod agent_review;
pub mod arm;
pub mod case;
pub mod coder;
pub mod compare;
pub mod llm;
pub mod poison;
pub mod prepare;
pub mod preset;
pub mod report;
pub mod rubric;
pub mod selector;
pub mod store;
pub mod target;
pub mod tables;

pub use arm::{Arm, JudgeType};
pub use case::{JudgeCase, JudgeTask, Slot, expand};
pub use prepare::{PrepareObserver, prepare};
pub use report::{CodingRun, Detail, JudgeReport, ReviewRun, RunStats, rollup};
pub use selector::Selector;
pub use agent_review::AgentReviewer;
pub use coder::{Checkout, ExternalCoder, build_prompt, resolve_base};
pub use store::{Artifact, JudgeStore};
pub use target::TARGET_NAME;
pub use target::{
    AGREEMENT_FLOOR, CompareRequest, JUDGINGS, agreement, consensus, label_for,
};
pub use target::{
    Coder, CodingOutcome, CodingRequest, JudgeObserver, Judged, JudgeConfig, JudgeTarget, Rating, Rubric,
    RubricVerdict, Reviewer, TaskContext, Usage,
};
pub use tables::{KeyBy, tables};
