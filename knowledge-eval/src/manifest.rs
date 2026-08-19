//! The saved-run index, shared by every target.
//!
//! A manifest is the only thing `eval run` writes. It does not copy
//! artifacts: a walk already persists its notebook through
//! `Knowledge::save_trace`, and duplicating that here would mean two copies
//! of the same trace disagreeing the first time one is edited. The manifest
//! records *which* artifacts belong to a label, and under what
//! configuration each was produced.
//!
//! Two things are stored per label that the harness cannot reconstruct
//! later:
//!
//! * **Per-run config**, not one config for the label. `sweep` will put
//!   many configurations under a single label, and `report` has to be able
//!   to slice them apart. Recording it per row now costs nothing and makes
//!   that possible without a migration.
//! * **The cases themselves**, verbatim. `rollup` needs each case's
//!   expectations, and `report --label baseline` takes no `--tasks` flag.
//!   Re-reading the task file at report time would score a historical run
//!   against whatever the file says today, which silently rewrites the
//!   result of an experiment that already finished. A label is therefore
//!   self-describing: it carries the expectations it was actually run
//!   against.
//!
//! Cases are held as raw JSON rather than `E::Case`, so the manifest stays
//! one type rather than a generic one, and so a target's `Case` never needs
//! `Serialize` — the harness stores the values it parsed the task file
//! into, and hands them back to `serde_json::from_value` at report time.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// `E::name()` of the target that wrote this. Checked on load, so
    /// `eval report walk --label some-link-label` fails with a sentence
    /// rather than by deserializing a link case into a walk case.
    pub target: String,
    pub label: String,
    pub created: DateTime<Utc>,

    /// Every case this label has ever been run against, by id, exactly as
    /// it appeared in the task file. `BTreeMap` so the file has a stable
    /// order and re-running a label produces a readable diff.
    #[serde(default)]
    pub cases: BTreeMap<String, serde_json::Value>,

    pub runs: Vec<Run>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub case_id: String,
    /// 0-based within the case, continuing across appends — a second
    /// `eval run --label baseline --runs 3` produces runs 3, 4, 5.
    pub run_idx: usize,
    /// Whatever the target calls the thing it persisted. For the walk
    /// target this is the `walk_id`, which is also the trace filename.
    pub artifact_id: String,
    pub config: serde_json::Value,
}

impl Manifest {
    pub fn new(target: &str, label: &str) -> Self {
        Self {
            target: target.to_string(),
            label: label.to_string(),
            created: Utc::now(),
            cases: BTreeMap::new(),
            runs: Vec::new(),
        }
    }

    /// `<root>/.knowledge/evals/<label>/manifest.json`.
    pub fn path(root: &Path, label: &str) -> Result<PathBuf> {
        Ok(evals_dir(root).join(validated_label(label)?).join("manifest.json"))
    }

    pub fn exists(root: &Path, label: &str) -> bool {
        Self::path(root, label).map(|p| p.exists()).unwrap_or(false)
    }

    /// Loads a label, checking it belongs to `target`.
    pub fn load(root: &Path, label: &str, target: &str) -> Result<Self> {
        let path = Self::path(root, label)?;
        if !path.exists() {
            let known = list_labels(root)?;
            let known = if known.is_empty() {
                "no labels have been run yet".to_string()
            } else {
                format!("known labels: {}", known.join(", "))
            };
            bail!("no eval label {label:?} at {} — {known}", path.display());
        }
        let contents = fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let manifest: Manifest = serde_json::from_str(&contents)
            .with_context(|| format!("parsing {}", path.display()))?;
        if manifest.target != target {
            bail!(
                "label {label:?} was run against target {:?}, not {target:?}",
                manifest.target
            );
        }
        Ok(manifest)
    }

    /// Writes the manifest, creating `evals/<label>/` if it isn't there.
    ///
    /// Created lazily rather than at `Knowledge::init`, because every store
    /// that already exists on disk was initialized before `evals/` was a
    /// directory this codebase knew about. Putting it in `init` would leave
    /// exactly those stores — all the ones with traces worth evaluating —
    /// failing on their first `eval run`.
    pub fn save(&self, root: &Path) -> Result<()> {
        let path = Self::path(root, &self.label)?;
        let dir = path.parent().expect("manifest path always has a parent");
        fs::create_dir_all(dir)
            .with_context(|| format!("creating {}", dir.display()))?;
        let contents = serde_json::to_string_pretty(self)?;
        fs::write(&path, contents).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    /// Records a case as this label has seen it. A case whose id is already
    /// present keeps the definition it was first run under: re-running a
    /// label after editing `tasks.json` must not retroactively re-score the
    /// runs that came before the edit. The differing definition is
    /// returned so the caller can say so out loud.
    #[must_use = "a changed case definition should be warned about"]
    pub fn record_case(&mut self, case_id: &str, case: serde_json::Value) -> CaseRecord {
        match self.cases.get(case_id) {
            Some(existing) if *existing == case => CaseRecord::Unchanged,
            Some(_) => CaseRecord::Differs,
            None => {
                self.cases.insert(case_id.to_string(), case);
                CaseRecord::New
            }
        }
    }

    /// The next `run_idx` for a case, so appending to an existing label
    /// continues its numbering instead of colliding with it.
    pub fn next_run_idx(&self, case_id: &str) -> usize {
        self.runs
            .iter()
            .filter(|r| r.case_id == case_id)
            .map(|r| r.run_idx + 1)
            .max()
            .unwrap_or(0)
    }

    /// Every distinct config already recorded under this label. Used to
    /// warn when an append arrives with different settings: a deliberate
    /// "add three more runs" is the common case and must not be blocked,
    /// but blending a config change into an existing label silently is how
    /// a comparison ends up meaning nothing.
    pub fn distinct_configs(&self) -> Vec<&serde_json::Value> {
        let mut out: Vec<&serde_json::Value> = Vec::new();
        for run in &self.runs {
            if !out.contains(&&run.config) {
                out.push(&run.config);
            }
        }
        out
    }

    pub fn push(&mut self, run: Run) {
        self.runs.push(run);
    }

    /// This label's runs for one case, in recorded order.
    pub fn runs_for<'a>(&'a self, case_id: &str) -> Vec<&'a Run> {
        self.runs.iter().filter(|r| r.case_id == case_id).collect()
    }

    /// Case ids that actually have runs, in the order the cases were first
    /// recorded. A case in `cases` with no runs (every attempt failed) is
    /// skipped — there is nothing to roll up.
    pub fn case_ids_with_runs(&self) -> Vec<&str> {
        self.cases
            .keys()
            .map(String::as_str)
            .filter(|id| self.runs.iter().any(|r| r.case_id == *id))
            .collect()
    }
}

/// What `record_case` did, so the caller can warn on `Differs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseRecord {
    New,
    Unchanged,
    Differs,
}

fn evals_dir(root: &Path) -> PathBuf {
    root.join(".knowledge").join("evals")
}

/// Labels name a directory, so a label containing a separator or `..`
/// would write outside `evals/`. Rejected rather than sanitized: silently
/// turning `../baseline` into `baseline` would put runs somewhere the user
/// didn't ask for and can't find.
fn validated_label(label: &str) -> Result<&str> {
    if label.is_empty() {
        bail!("an eval label can't be empty");
    }
    if label == "." || label == ".." || label.contains(['/', '\\']) {
        bail!("an eval label names a directory, so {label:?} isn't usable — no separators or `..`");
    }
    Ok(label)
}

/// Every label with a manifest, sorted. Missing `evals/` is not an error:
/// a store that has never been evaluated has no labels, which is a fact
/// rather than a failure.
pub fn list_labels(root: &Path) -> Result<Vec<String>> {
    let dir = evals_dir(root);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut labels = Vec::new();
    for entry in fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        if !entry.path().join("manifest.json").exists() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str() {
            labels.push(name.to_string());
        }
    }
    labels.sort();
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn manifest() -> Manifest {
        Manifest::new("walk", "baseline")
    }

    fn run(case_id: &str, run_idx: usize, config: serde_json::Value) -> Run {
        Run {
            case_id: case_id.to_string(),
            run_idx,
            artifact_id: format!("{case_id}-{run_idx}"),
            config,
        }
    }

    #[test]
    fn run_indices_continue_across_appends() {
        let mut m = manifest();
        assert_eq!(m.next_run_idx("clicks"), 0);
        m.push(run("clicks", 0, json!({})));
        m.push(run("clicks", 1, json!({})));
        // A different case numbers independently.
        m.push(run("latency", 0, json!({})));

        assert_eq!(m.next_run_idx("clicks"), 2, "an append must not reuse run 0");
        assert_eq!(m.next_run_idx("latency"), 1);
    }

    #[test]
    fn distinct_configs_notices_a_changed_setting() {
        let mut m = manifest();
        m.push(run("clicks", 0, json!({"dive": true})));
        m.push(run("clicks", 1, json!({"dive": true})));
        assert_eq!(m.distinct_configs().len(), 1, "the same config twice is one config");

        m.push(run("clicks", 2, json!({"dive": false})));
        assert_eq!(m.distinct_configs().len(), 2);
    }

    #[test]
    fn a_case_keeps_the_definition_it_was_first_run_under() {
        let mut m = manifest();
        assert_eq!(m.record_case("clicks", json!({"expect": ["n017"]})), CaseRecord::New);
        assert_eq!(m.record_case("clicks", json!({"expect": ["n017"]})), CaseRecord::Unchanged);

        // tasks.json edited between runs: the stored expectations must not move.
        assert_eq!(m.record_case("clicks", json!({"expect": ["n099"]})), CaseRecord::Differs);
        assert_eq!(m.cases["clicks"], json!({"expect": ["n017"]}));
    }

    #[test]
    fn a_case_with_no_runs_is_not_rolled_up() {
        let mut m = manifest();
        let _ = m.record_case("clicks", json!({}));
        let _ = m.record_case("every-attempt-failed", json!({}));
        m.push(run("clicks", 0, json!({})));

        assert_eq!(m.case_ids_with_runs(), vec!["clicks"]);
    }

    #[test]
    fn a_label_cannot_escape_the_evals_directory() {
        let root = Path::new("/store");
        assert!(Manifest::path(root, "../../etc").is_err());
        assert!(Manifest::path(root, "").is_err());
        assert!(Manifest::path(root, "baseline").is_ok());
    }

    #[test]
    fn saving_creates_the_evals_directory_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        // Deliberately no .knowledge/evals — this is the existing-store case.
        fs::create_dir_all(root.join(".knowledge")).unwrap();

        let mut m = manifest();
        let _ = m.record_case("clicks", json!({"expect": ["n017"]}));
        m.push(run("clicks", 0, json!({"dive": true})));
        m.save(root).unwrap();

        let loaded = Manifest::load(root, "baseline", "walk").unwrap();
        assert_eq!(loaded.runs.len(), 1);
        assert_eq!(loaded.cases["clicks"], json!({"expect": ["n017"]}));
        assert_eq!(list_labels(root).unwrap(), vec!["baseline"]);
    }

    #[test]
    fn loading_another_targets_label_is_an_error_not_a_parse_failure() {
        let dir = tempfile::tempdir().unwrap();
        Manifest::new("link", "baseline").save(dir.path()).unwrap();

        let err = Manifest::load(dir.path(), "baseline", "walk").unwrap_err().to_string();
        assert!(err.contains("was run against target"), "{err}");
    }

    #[test]
    fn a_missing_label_names_the_labels_that_do_exist() {
        let dir = tempfile::tempdir().unwrap();
        Manifest::new("walk", "baseline").save(dir.path()).unwrap();

        let err = Manifest::load(dir.path(), "typo", "walk").unwrap_err().to_string();
        assert!(err.contains("known labels: baseline"), "{err}");
    }

    #[test]
    fn a_store_never_evaluated_has_no_labels_rather_than_an_error() {
        let dir = tempfile::tempdir().unwrap();
        assert!(list_labels(dir.path()).unwrap().is_empty());
    }
}
