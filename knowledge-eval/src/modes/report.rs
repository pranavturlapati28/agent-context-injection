//! `eval report <target> --label <label>` — aggregate a saved label.
//!
//! Reads the manifest, recomputes every run's stats from its artifact, and
//! hands the rolled-up reports to the target for rendering. Nothing here
//! knows what is being reported on.

use std::path::Path;

use anyhow::{Context as _, Result};

use crate::evaluable::Evaluable;
use crate::manifest::Manifest;
use crate::observer::EvalObserver;
use crate::table::Table;

/// Rolls up one label into one report per case, in the manifest's case
/// order.
///
/// A run whose artifact won't load is skipped with a warning rather than
/// failing the report: a single deleted trace shouldn't make the other
/// eight unreadable, and a report over 8 of 9 runs that says so is more
/// useful than an error.
pub fn reports<E: Evaluable, O: EvalObserver>(
    target: &E,
    root: &Path,
    label: &str,
    observer: &O,
) -> Result<Vec<E::Report>> {
    let manifest = Manifest::load(root, label, E::name())?;
    reports_from(target, &manifest, observer)
}

pub fn reports_from<E: Evaluable, O: EvalObserver>(
    target: &E,
    manifest: &Manifest,
    observer: &O,
) -> Result<Vec<E::Report>> {
    let mut out = Vec::new();

    for case_id in manifest.case_ids_with_runs() {
        let value = manifest
            .cases
            .get(case_id)
            .expect("case_ids_with_runs only yields recorded cases");
        // A case stored under an older schema. Skipped rather than fatal,
        // for the same reason as an unreadable artifact.
        let case: E::Case = match serde_json::from_value(value.clone()) {
            Ok(case) => case,
            Err(e) => {
                observer.warn(&format!(
                    "label {:?}: case {case_id:?} no longer parses ({e}) — skipping it",
                    manifest.label
                ));
                continue;
            }
        };

        let mut stats = Vec::new();
        // One artifact is one run. A manifest can hold two rows pointing at
        // the same artifact when a target assigns its own storage slot and a
        // partial failure lets the two numberings drift — reading it twice
        // would double-count that run in every mean it lands in.
        let mut seen: Vec<&str> = Vec::new();
        for run in manifest.runs_for(case_id) {
            if seen.contains(&run.artifact_id.as_str()) {
                observer.warn(&format!(
                    "{case_id}: two runs point at artifact {} — counting it once",
                    run.artifact_id
                ));
                continue;
            }
            seen.push(&run.artifact_id);
            match target.stats_for(&run.artifact_id) {
                Ok(s) => stats.push(s),
                Err(e) => observer.warn(&format!(
                    "{case_id} run {}: couldn't read artifact {} ({e:#}) — leaving it out",
                    run.run_idx, run.artifact_id
                )),
            }
        }
        if stats.is_empty() {
            observer.warn(&format!("{case_id}: no readable runs — skipping it"));
            continue;
        }
        out.push(E::rollup(&case, &stats));
    }

    Ok(out)
}

/// The rendered tables for one label.
pub fn report<E: Evaluable, O: EvalObserver>(
    target: &E,
    root: &Path,
    label: &str,
    observer: &O,
) -> Result<Vec<Table>> {
    let reports = reports::<E, O>(target, root, label, observer)
        .with_context(|| format!("reporting on label {label:?}"))?;
    Ok(E::tables(&reports))
}
