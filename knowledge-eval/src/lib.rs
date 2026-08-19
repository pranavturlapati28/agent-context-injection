//! A generic evaluation harness.
//!
//! This crate knows how to run an evaluation. It does not know what it is
//! evaluating: a target implements [`Evaluable`], and everything else here —
//! executing cases, indexing the artifacts they produce, aggregating across
//! runs, rendering tables, diffing two labels — is written in terms that
//! never mention a cue, a walk, or a link.
//!
//! The property worth protecting: **adding a second target is one `impl`
//! block and no change to this crate.** Anything that would require a
//! `match` on the target here belongs on the trait instead.
//!
//! Dependency direction is one-way. `knowledge-walk` depends on this crate;
//! this crate depends on neither it nor `knowledge-core`.
//!
//! ```text
//! eval run <target>     cases × runs → artifacts, indexed in a manifest
//! eval report <target>  manifest → stats recomputed → rollup → tables
//! eval compare <t> a b  two labels' tables, diffed cell by cell
//! ```

pub mod evaluable;
pub mod manifest;
pub mod modes;
pub mod observer;
pub mod table;

pub use evaluable::Evaluable;
pub use manifest::{Manifest, Run};
pub use observer::{EvalObserver, RunOutcome};
pub use table::{Cell, Layout, Table};
