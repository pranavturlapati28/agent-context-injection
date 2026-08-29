//! Keeping the embedding index in step with the cue files.
//!
//! This lives in the CLI rather than in `knowledge-core` for two reasons.
//!
//! **Direction.** `knowledge-embed` depends on `knowledge-core`, never the
//! reverse — core is the leaf every other crate sits on, and putting candle,
//! Arrow and LanceDB underneath it would drag an ML stack into
//! `knowledge-eval` (which uses core for two rendering constants), into
//! `knowledge-agent`, and into `knowledge-walk`. The CLI is where the two
//! are allowed to meet, and it's already the composition root.
//!
//! **Async.** `Knowledge::add_cue` and friends are sync, the binary runs
//! under `#[tokio::main]`, and LanceDB is async. A core-level hook would
//! have to `block_on` from inside a runtime thread, which panics rather than
//! blocking.
//!
//! Reconcile rather than a write-through hook on `add-cue`, because there is
//! no transaction spanning a cue file and a LanceDB row: an inline index
//! write can fail on its own, leaving `add_cue` to either report failure for
//! a cue that exists or swallow the error and stop being a guarantee. Since
//! a catch-up pass is needed either way, the catch-up pass *is* the
//! mechanism — and a forgotten call site then costs a stale row until the
//! next walk rather than a permanently missing one.

use std::path::Path;

use knowledge_core::{Actor, Cue, Knowledge};
use knowledge_embed::{CueIndex, Reconciled, Row, rows_for};

/// Brings the index in line with `cues`, reporting rather than propagating
/// failure.
///
/// **`cues` must be every cue in the store, not just the ones that changed.**
/// A pass is a diff against the whole table and deletes any row it isn't
/// shown — that is what makes a deleted cue, an edited claim and a dropped
/// proposition all self-heal through one comparison. Handing it a single new
/// cue does not add that cue, it empties the index down to that cue.
///
/// The cost of the whole-store call is a table scan and a hash per row; the
/// embedding model is loaded only if something actually moved, so a store
/// where nothing changed pays neither.
///
/// `None` means it didn't run — already warned about. The store is still
/// perfectly usable: the index is derived, so a failure here costs recall on
/// the next search, not data.
pub async fn reconcile(root: &Path, cues: &[Cue]) -> Option<Reconciled> {
    match try_reconcile(root, cues).await {
        Ok(result) => Some(result),
        Err(e) => {
            eprintln!("warning: couldn't update the embedding index ({e}) — searches may miss recent cues; `knowledge reindex` retries");
            None
        }
    }
}

async fn try_reconcile(root: &Path, cues: &[Cue]) -> anyhow::Result<Reconciled> {
    let index = CueIndex::init(root).await?;
    Ok(index.reconcile(&rows(root, cues)?).await?)
}

/// Expands cues into the rows the index stores — one per claim, one per
/// proposition.
///
/// Contexts are loaded here rather than inside `knowledge-embed` because
/// reading them is core's job: `context_path` holds content hashes and
/// `Knowledge::load_context` is what resolves them. The embed crate is handed
/// values, not a store.
///
/// A context that won't load is skipped with a warning rather than failing
/// the pass. The cue's own claim row is still built, so a cue with one
/// corrupt context stays findable instead of vanishing from the index.
fn rows(root: &Path, cues: &[Cue]) -> anyhow::Result<Vec<Row>> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let mut out = Vec::new();
    for cue in cues {
        let mut contexts = Vec::with_capacity(cue.context_path.len());
        for hash in &cue.context_path {
            match knowledge.load_context(hash) {
                Ok(context) => contexts.push(context),
                Err(e) => eprintln!(
                    "warning: cue {} references context {hash} which won't load ({e}) — indexing its claim only",
                    cue.id
                ),
            }
        }
        out.extend(rows_for(cue, &contexts));
    }
    Ok(out)
}

/// One line describing a pass, or nothing when nothing moved.
///
/// Silent on a no-op on purpose: this runs at the head of every walk, and a
/// walk that prints "0 embedded, 0 removed" before every run is training the
/// reader to skip the line that matters when it isn't zero.
/// Rows, not cues — a cue expands into a claim row plus one per
/// proposition, so the two counts differ and reporting cues would understate
/// what moved.
fn plural(n: usize) -> String {
    format!("{n} row{}", if n == 1 { "" } else { "s" })
}

pub fn describe(result: &Reconciled) -> Option<String> {
    if result.is_noop() {
        return None;
    }
    let mut parts = Vec::new();
    if result.embedded > 0 {
        parts.push(format!("{} embedded", plural(result.embedded)));
    }
    if result.removed > 0 {
        parts.push(format!("{} removed", plural(result.removed)));
    }
    Some(format!("index updated: {} ({} unchanged)", parts.join(", "), plural(result.unchanged)))
}
