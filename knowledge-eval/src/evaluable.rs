//! The one thing a target has to implement.
//!
//! The property this trait exists to preserve: adding a second target is
//! one `impl` block and no change to the harness. Everything the harness
//! does — running cases, indexing artifacts, aggregating across runs,
//! rendering tables, diffing two labels — is expressed here in terms the
//! harness can execute without knowing what a cue, a walk, or a link is.

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::table::Table;

pub trait Evaluable {
    /// One task and its expectations, as it appears in the task file.
    type Case: DeserializeOwned;

    /// The knobs a run was made with. Recorded per run in the manifest —
    /// `sweep` will vary it within a single label, so it cannot be stored
    /// once at the label level. `DeserializeOwned` because `report` reads
    /// it back out of the manifest to slice by it.
    type Config: Serialize + DeserializeOwned + Clone;

    /// What one run is worth measuring on. Never persisted — see
    /// `stats_for`.
    type RunStats;

    /// One case's runs, aggregated.
    type Report;

    /// Names the target, in the manifest and on the command line.
    fn name() -> &'static str;

    /// The harness keys the manifest by this, and it is the row key in
    /// every table, so it has to come from the case rather than from a
    /// position in a file that might be reordered.
    fn case_id(case: &Self::Case) -> &str;

    /// Runs one case once, returning its stats and the id of whatever it
    /// persisted. The harness stores that id and nothing else — the
    /// artifact stays wherever the target already writes it.
    fn run_case(
        &self,
        case: &Self::Case,
        cfg: &Self::Config,
    ) -> impl Future<Output = anyhow::Result<(Self::RunStats, String)>>;

    /// Recompute stats from a persisted artifact.
    ///
    /// This is what lets `report` work without re-running anything, and —
    /// the reason it matters more — what lets a *changed metric definition*
    /// re-score every historical run. A harness whose whole purpose is
    /// iterating on metrics should never be in a position where improving
    /// the definition of "contributed" invalidates the runs that motivated
    /// the improvement. So stats are always derived, never cached, and the
    /// cost of re-reading an artifact is the price of that.
    fn stats_for(&self, artifact_id: &str) -> anyhow::Result<Self::RunStats>;

    /// One case's runs into one report.
    fn rollup(case: &Self::Case, runs: &[Self::RunStats]) -> Self::Report;

    /// However many sections this target has. Takes every case's report at
    /// once, because the natural summary is one table with a row per case —
    /// and because a cross-case diagnostic (a cue that loses the beam in
    /// every case, not just one) can only be built with all of them in hand.
    ///
    /// By convention the first column of every table is the row key, and
    /// that is what `compare` matches rows on across two labels. A table
    /// whose first column isn't stable across runs will compare as all
    /// additions and removals.
    fn tables(reports: &[Self::Report]) -> Vec<Table>;
}
