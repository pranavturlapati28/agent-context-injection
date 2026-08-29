//! Where a judge run's payload lands.
//!
//! ```text
//! .knowledge/judge-evals/<label>/
//!   runs/<artifact>.json        one run's stats, as `stats_for` reads them back
//!   patches/<patch>.diff        what the coding agent actually wrote
//!   notebooks/<task>.md         the walk's notebook, as the arms were shown it
//!   notebooks/<task>.poisoned.md   the inverted variant, for spot-checking
//! ```
//!
//! The manifest is not here. It lives where [`knowledge_eval::Manifest`]
//! puts it — `.knowledge/evals/<label>/` — because it is the harness's index
//! rather than the judge's payload, and moving it would mean threading a
//! directory through every mode and every existing call site to relocate one
//! file. The consequence worth knowing: labels share one namespace across
//! targets, so `eval judge --label baseline` after `eval run walk --label
//! baseline` fails with "label was run against target walk, not judge"
//! rather than silently blending them.
//!
//! Patches are written beside the run that produced them rather than inside
//! it. A diff is the one artifact here a person reads directly — with `git
//! apply`, or an editor — and a diff wrapped in a JSON string field is a
//! diff you have to unescape before you can use it.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};

use crate::case::Slot;
use crate::report::RunStats;

/// One run, as persisted.
///
/// Identity is stored alongside the stats rather than being recoverable from
/// the filename, so a file that gets moved or renamed still says what it is.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub case_id: String,
    pub task_id: String,
    pub slot: Slot,
    pub stats: RunStats,
}

pub struct JudgeStore {
    dir: PathBuf,
}

/// Anything that isn't safe in a filename becomes `-`.
///
/// Case ids contain a `/` by construction (`<task>/<arm>`), and a task id is
/// whatever the task file said — so this is not paranoia about hostile
/// input, it's the ordinary case. Collisions are possible in principle (two
/// task ids differing only in punctuation) and accepted: the artifact
/// carries its own identity, so a collision shows up as a mismatch on read
/// rather than as a silently wrong number.
fn slug(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' { c } else { '-' })
        .collect();
    if out.is_empty() { "unnamed".to_string() } else { out }
}

/// Labels name a directory, so the same rule the manifest applies holds
/// here: reject rather than sanitize, since quietly turning `../baseline`
/// into `baseline` writes somewhere the caller didn't ask for and can't find.
fn validated_label(label: &str) -> Result<&str> {
    if label.is_empty() {
        bail!("an eval label can't be empty");
    }
    if label == "." || label == ".." || label.contains(['/', '\\']) {
        bail!("an eval label names a directory, so {label:?} isn't usable — no separators or `..`");
    }
    Ok(label)
}

impl JudgeStore {
    pub fn new(root: &Path, label: &str) -> Result<Self> {
        let dir = root.join(".knowledge").join("judge-evals").join(validated_label(label)?);
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Deterministic, so re-reading a run finds the same file and a resumed
    /// label doesn't orphan what it already wrote. Distinct per run because
    /// `run_idx` continues across appends rather than restarting.
    pub fn artifact_id(case_id: &str, run_idx: usize) -> String {
        format!("{}--{run_idx}", slug(case_id))
    }

    fn runs_dir(&self) -> PathBuf {
        self.dir.join("runs")
    }

    fn patches_dir(&self) -> PathBuf {
        self.dir.join("patches")
    }

    fn notebooks_dir(&self) -> PathBuf {
        self.dir.join("notebooks")
    }

    /// Created lazily rather than at `init`, for the same reason
    /// `Manifest::save` creates `evals/`: every store already on disk was
    /// initialized before this directory existed, and putting it in `init`
    /// would leave exactly those stores failing on their first judge run.
    fn write(path: PathBuf, contents: &str) -> Result<()> {
        let dir = path.parent().expect("a written path always has a parent");
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        fs::write(&path, contents).with_context(|| format!("writing {}", path.display()))
    }

    pub fn save_artifact(&self, artifact: &Artifact, run_idx: usize) -> Result<String> {
        let id = Self::artifact_id(&artifact.case_id, run_idx);
        let contents = serde_json::to_string_pretty(artifact)?;
        Self::write(self.runs_dir().join(format!("{id}.json")), &contents)?;
        Ok(id)
    }

    pub fn load_artifact(&self, artifact_id: &str) -> Result<Artifact> {
        let path = self.runs_dir().join(format!("{}.json", slug(artifact_id)));
        let contents = fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&contents).with_context(|| format!("parsing {}", path.display()))
    }

    /// Rewrites one coding run in place.
    ///
    /// Judging is a phase of its own, after every coding agent has finished
    /// — so ratings and ranks are written onto artifacts that already exist
    /// rather than assembled alongside them. That separation is what makes
    /// re-judging a saved label the same code path as judging it the first
    /// time, instead of a special case: the patches are on disk, and this is
    /// how an opinion about them gets attached.
    pub fn update_coding(
        &self,
        artifact_id: &str,
        edit: impl FnOnce(&mut crate::report::CodingRun),
    ) -> Result<()> {
        let mut artifact = self.load_artifact(artifact_id)?;
        match &mut artifact.stats {
            RunStats::Coding(run) => edit(run),
            RunStats::Review(_) => {
                bail!("{artifact_id} is a rubric run and has no patch to judge")
            }
        }
        let run_idx = artifact.stats.run_idx();
        self.save_artifact(&artifact, run_idx)?;
        Ok(())
    }

    pub fn save_patch(&self, patch_id: &str, diff: &str) -> Result<()> {
        Self::write(self.patches_dir().join(format!("{}.diff", slug(patch_id))), diff)
    }

    pub fn load_patch(&self, patch_id: &str) -> Result<String> {
        let path = self.patches_dir().join(format!("{}.diff", slug(patch_id)));
        fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
    }

    /// The notebook exactly as the `walk` arm was shown it.
    ///
    /// Persisted even though the trace it came from is already saved: the
    /// arms were handed *rendered markdown*, not a `Notebook`, and a
    /// re-render months later under changed rendering code would not be the
    /// same document. What the agent saw is the thing worth keeping.
    pub fn save_notebook(&self, task_id: &str, markdown: &str) -> Result<()> {
        Self::write(self.notebooks_dir().join(format!("{}.md", slug(task_id))), markdown)
    }

    /// The inverted variant, kept beside the original so the two can be
    /// diffed by eye. The ablation measures nothing if the inversion was
    /// detectable or failed to invert, and this is the only way to check.
    pub fn save_poisoned(&self, task_id: &str, markdown: &str) -> Result<()> {
        Self::write(
            self.notebooks_dir().join(format!("{}.poisoned.md", slug(task_id))),
            markdown,
        )
    }

    /// An inversion that failed validation.
    ///
    /// Kept under its own name so it can be read without being mistaken for
    /// one the run actually used — and so a later successful attempt writes
    /// alongside it rather than over it.
    pub fn save_rejected_poison(&self, task_id: &str, markdown: &str) -> Result<()> {
        Self::write(
            self.notebooks_dir().join(format!("{}.poisoned.rejected.md", slug(task_id))),
            markdown,
        )
    }

    pub fn load_notebook(&self, task_id: &str) -> Result<String> {
        let path = self.notebooks_dir().join(format!("{}.md", slug(task_id)));
        fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;
    use crate::report::CodingRun;

    fn coding(run_idx: usize) -> RunStats {
        RunStats::Coding(CodingRun {
            run_idx,
            patch_id: "p0".into(),
            position: None,
            agreement: None,
            summary: "did a thing".into(),
            files_changed: 2,
            insertions: 9,
            deletions: 1,
            usage: None,
            note: None,
            checks: Vec::new(),
        })
    }

    fn artifact(case_id: &str, stats: RunStats) -> Artifact {
        Artifact {
            case_id: case_id.to_string(),
            task_id: "session-store".to_string(),
            slot: Slot::Arm(Arm::Walk),
            stats,
        }
    }

    #[test]
    fn an_artifact_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();

        let id = store.save_artifact(&artifact("session-store/walk", coding(0)), 0).unwrap();
        let loaded = store.load_artifact(&id).unwrap();

        assert_eq!(loaded.case_id, "session-store/walk");
        match loaded.stats {
            RunStats::Coding(r) => assert_eq!(r.patch_id, "p0"),
            RunStats::Review(_) => panic!("wrong variant"),
        }
    }

    #[test]
    fn a_case_id_with_a_slash_becomes_one_filename() {
        let id = JudgeStore::artifact_id("session-store/poisoned", 2);
        assert_eq!(id, "session-store-poisoned--2");
        assert!(!id.contains('/'), "a nested path would need a directory that isn't created");
    }

    #[test]
    fn runs_of_one_case_do_not_overwrite_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();

        let a = store.save_artifact(&artifact("t/walk", coding(0)), 0).unwrap();
        let b = store.save_artifact(&artifact("t/walk", coding(1)), 1).unwrap();
        assert_ne!(a, b);

        match store.load_artifact(&a).unwrap().stats {
            RunStats::Coding(r) => assert_eq!(r.run_idx, 0, "run 0 was not overwritten by run 1"),
            RunStats::Review(_) => panic!("wrong variant"),
        }
    }

    #[test]
    fn the_judging_pass_writes_back_without_disturbing_the_patch() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();
        let id = store.save_artifact(&artifact("t/walk", coding(0)), 0).unwrap();

        store.update_coding(&id, |run| {
            run.position = Some(2.0);
            run.agreement = Some(1.0);
        })
        .unwrap();

        match store.load_artifact(&id).unwrap().stats {
            RunStats::Coding(r) => {
                assert_eq!(r.position, Some(2.0));
                assert_eq!(r.patch_id, "p0", "the patch reference survives the rewrite");
            }
            RunStats::Review(_) => panic!("wrong variant"),
        }
    }

    #[test]
    fn ranking_a_rubric_run_is_refused_rather_than_silently_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();
        let stats = RunStats::Review(crate::report::ReviewRun {
            run_idx: 0,
            walk_id: "w".into(),
            findings: 1,
            hedges: 0,
            caveats: 0,
            offtopic: 0,
            duplicates: 0,
            questions_answered: 1,
            questions_total: 1,
            missing: Vec::new(),
        });
        let id = store.save_artifact(&artifact("t/review", stats), 0).unwrap();

        let err = store.update_coding(&id, |_| {}).unwrap_err().to_string();
        assert!(err.contains("no patch to judge"), "{err}");
    }

    #[test]
    fn a_patch_is_stored_as_a_readable_diff_not_a_json_string() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();
        let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n";

        store.save_patch("t-walk-0", diff).unwrap();
        assert_eq!(store.load_patch("t-walk-0").unwrap(), diff, "byte for byte, git-apply-able");
    }

    #[test]
    fn the_notebook_and_its_poisoned_variant_sit_beside_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();

        store.save_notebook("session-store", "# real").unwrap();
        store.save_poisoned("session-store", "# inverted").unwrap();

        assert_eq!(store.load_notebook("session-store").unwrap(), "# real");
        assert!(store.dir().join("notebooks/session-store.poisoned.md").exists());
    }

    #[test]
    fn a_label_cannot_escape_the_judge_evals_directory() {
        let root = Path::new("/store");
        assert!(JudgeStore::new(root, "../../etc").is_err());
        assert!(JudgeStore::new(root, "").is_err());
        assert!(JudgeStore::new(root, "baseline").is_ok());
    }

    #[test]
    fn the_directory_is_created_on_write_not_before() {
        let dir = tempfile::tempdir().unwrap();
        let store = JudgeStore::new(dir.path(), "baseline").unwrap();
        assert!(!store.dir().exists(), "an unused label leaves nothing behind");

        store.save_notebook("t", "x").unwrap();
        assert!(store.dir().exists());
    }
}
