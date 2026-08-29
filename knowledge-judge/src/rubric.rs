//! The rubric: its prompt, its file, and the JSON it comes back as.
//!
//! The prompt lives in the store as `.knowledge/rubric.md`, not baked into
//! the binary, because it is the definition of the measurement. Changing
//! what counts as a `hedge` changes every number the review arm reports, and
//! that belongs in a file someone can read in a diff — not in a release.
//!
//! Deliberately **not** in `.knowledge/.config`. That file is gitignored
//! because it holds a plaintext API key; a rubric put there would be
//! invisible to review, which is the opposite of what it needs.
//!
//! Written by `knowledge init`, and lazily by the first `eval judge` — both
//! through [`ensure`], so the two creation points cannot drift into two
//! different defaults.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

use crate::target::RubricVerdict;

/// The default rubric.
///
/// The classification is the load-bearing part. A notebook full of fluent,
/// on-topic sentences that never answer the question is the failure this
/// exists to catch, and it is invisible to any count of "entries produced" —
/// so every entry has to be typed, and the tie-break rule has to be
/// least-favorable or a hedge dressed as a claim scores as a finding.
pub const DEFAULT_RUBRIC: &str = r#"You are evaluating a notebook: a structured summary an automated system assembled from a knowledge store to answer a question. Judge only what a reader would find in this document.

Return JSON only.

Per entry, classify what it is:

- `finding` — a substantive claim drawn from the store that helps answer the question it sits under
- `hedge` — states what the source does not establish, or that something cannot be determined. Filed as an answer, but it answers nothing.
- `caveat` — a limitation on the scope or applicability of the evidence, rather than a claim about the subject
- `offtopic` — a real, substantive finding, but about a different subject than the question asks
- `duplicate` — restates the substance of an earlier entry, however differently worded

When an entry could plausibly be more than one, choose the least favorable. An entry that is both substantive and about the wrong subject is `offtopic`, not `finding`.

Per question, decide whether its entries actually answer it. Presence of entries is not an answer. A question is unanswered when its entries only describe what could not be determined, describe an adjacent subject, or address a narrower version of what was asked. Being unanswered is a legitimate outcome — a store need not contain everything.

Then, given the full listing of available cues, name any cue that bears on the question and does not appear in the notebook. Only name cues whose absence a reader would notice. Do not list cues that are merely on the same general topic.

Give a short, specific reason for every verdict. Quote the phrase that decided it where one exists.

```json
{
  "entries": [
    {"idx": 0, "kind": "finding", "why": "..."},
    {"idx": 3, "kind": "hedge", "why": "says traffic data was unavailable, which is not an answer to what the baseline is"}
  ],
  "questions": [
    {"idx": 0, "answered": true, "why": "..."},
    {"idx": 2, "answered": false, "why": "entries describe the limits of the test, not what was done about the problem"}
  ],
  "missing": [
    {"cue": "n019", "why": "the verification-method lesson explains why the undercount went unnoticed"}
  ]
}
```
"#;

pub fn path(root: &Path) -> PathBuf {
    root.join(".knowledge").join("rubric.md")
}

/// Writes the default rubric if there isn't one, and reports which happened.
///
/// Never overwrites. A store whose rubric has been edited is a store whose
/// measurement has been deliberately redefined, and silently restoring the
/// default on the next `init` would rewrite the definition of every number
/// the label already holds.
pub fn ensure(root: &Path) -> Result<Created> {
    let path = path(root);
    if path.exists() {
        return Ok(Created::AlreadyThere);
    }
    let dir = path.parent().expect("the rubric path always has a parent");
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    fs::write(&path, DEFAULT_RUBRIC).with_context(|| format!("writing {}", path.display()))?;
    Ok(Created::Written)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Created {
    Written,
    AlreadyThere,
}

/// The rubric this store scores with.
///
/// Falls back to the default rather than failing when the file is absent, so
/// a store initialized before rubrics existed still scores — and scores by
/// the same text `ensure` would have written.
pub fn load(root: &Path) -> Result<String> {
    let path = path(root);
    if !path.exists() {
        return Ok(DEFAULT_RUBRIC.to_string());
    }
    fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
}

/// What one entry was classified as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Finding,
    Hedge,
    Caveat,
    Offtopic,
    Duplicate,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EntryVerdict {
    pub idx: usize,
    pub kind: EntryKind,
    #[serde(default)]
    pub why: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuestionVerdict {
    pub idx: usize,
    pub answered: bool,
    #[serde(default)]
    pub why: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MissingCue {
    pub cue: String,
    #[serde(default)]
    pub why: String,
}

/// The rubric's answer, exactly as the prompt asks for it.
///
/// Every field defaults, so a model that omits `missing` entirely produces
/// an empty list rather than a parse failure that discards the two sections
/// it did get right.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RubricResponse {
    #[serde(default)]
    pub entries: Vec<EntryVerdict>,
    #[serde(default)]
    pub questions: Vec<QuestionVerdict>,
    #[serde(default)]
    pub missing: Vec<MissingCue>,
}

impl RubricResponse {
    /// Folds the verdicts into the counts a report aggregates.
    ///
    /// `question_count` is what the notebook actually has, not what the
    /// model said — a rubric pass that skips a question must not shrink the
    /// denominator, because that turns "ignored one of three" into "answered
    /// both of two" and reports a worse notebook as a better one.
    ///
    /// A verdict about an entry or question index that doesn't exist is
    /// dropped. It cannot be attributed to anything, and counting it would
    /// let a model inflate its own findings by inventing indices.
    pub fn fold(&self, entry_count: usize, question_count: usize) -> RubricVerdict {
        let mut v = RubricVerdict { questions_total: question_count, ..RubricVerdict::default() };

        // First verdict per index wins. A model that classifies entry 0
        // twice is answering twice about one thing, and taking both would
        // count one entry as two.
        let mut seen: Vec<usize> = Vec::new();
        for e in &self.entries {
            if e.idx >= entry_count || seen.contains(&e.idx) {
                continue;
            }
            seen.push(e.idx);
            match e.kind {
                EntryKind::Finding => v.findings += 1,
                EntryKind::Hedge => v.hedges += 1,
                EntryKind::Caveat => v.caveats += 1,
                EntryKind::Offtopic => v.offtopic += 1,
                EntryKind::Duplicate => v.duplicates += 1,
            }
        }

        let mut answered: Vec<usize> = Vec::new();
        for q in &self.questions {
            if q.idx >= question_count || answered.contains(&q.idx) {
                continue;
            }
            answered.push(q.idx);
            if q.answered {
                v.questions_answered += 1;
            }
        }

        // Deduped, keeping first mention. The same cue named twice is one
        // gap, and `ReviewReport` counts how many *runs* named it — a
        // within-run repeat would corrupt that.
        for m in &self.missing {
            if !v.missing.contains(&m.cue) {
                v.missing.push(m.cue.clone());
            }
        }

        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(json: serde_json::Value) -> RubricResponse {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn init_writes_the_default_and_a_second_call_leaves_it_alone() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(ensure(dir.path()).unwrap(), Created::Written);
        assert_eq!(ensure(dir.path()).unwrap(), Created::AlreadyThere);
        assert_eq!(load(dir.path()).unwrap(), DEFAULT_RUBRIC);
    }

    #[test]
    fn an_edited_rubric_is_never_restored_to_the_default() {
        let dir = tempfile::tempdir().unwrap();
        ensure(dir.path()).unwrap();
        fs::write(path(dir.path()), "my own rubric").unwrap();

        // The lazy creation on the next `eval judge` must not undo this.
        assert_eq!(ensure(dir.path()).unwrap(), Created::AlreadyThere);
        assert_eq!(load(dir.path()).unwrap(), "my own rubric");
    }

    #[test]
    fn a_store_with_no_rubric_file_still_scores_by_the_default() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!path(dir.path()).exists());
        assert_eq!(load(dir.path()).unwrap(), DEFAULT_RUBRIC);
    }

    #[test]
    fn the_rubric_is_not_written_next_to_the_gitignored_credentials() {
        let dir = tempfile::tempdir().unwrap();
        ensure(dir.path()).unwrap();
        assert!(path(dir.path()).ends_with(".knowledge/rubric.md"));
        assert_ne!(path(dir.path()).file_name().unwrap(), ".config");
    }

    #[test]
    fn the_documented_response_shape_parses() {
        let r = response(serde_json::json!({
            "entries": [
                {"idx": 0, "kind": "finding", "why": "..."},
                {"idx": 3, "kind": "hedge", "why": "says traffic data was unavailable"}
            ],
            "questions": [
                {"idx": 0, "answered": true, "why": "..."},
                {"idx": 2, "answered": false, "why": "describes the limits of the test"}
            ],
            "missing": [{"cue": "n019", "why": "the verification-method lesson"}]
        }));
        let v = r.fold(4, 3);
        assert_eq!((v.findings, v.hedges), (1, 1));
        assert_eq!((v.questions_answered, v.questions_total), (1, 3));
        assert_eq!(v.missing, vec!["n019"]);
    }

    #[test]
    fn every_kind_counts_into_its_own_bucket() {
        let r = response(serde_json::json!({"entries": [
            {"idx": 0, "kind": "finding"},
            {"idx": 1, "kind": "hedge"},
            {"idx": 2, "kind": "caveat"},
            {"idx": 3, "kind": "offtopic"},
            {"idx": 4, "kind": "duplicate"}
        ]}));
        let v = r.fold(5, 0);
        assert_eq!(
            (v.findings, v.hedges, v.caveats, v.offtopic, v.duplicates),
            (1, 1, 1, 1, 1)
        );
    }

    #[test]
    fn a_skipped_question_does_not_shrink_the_denominator() {
        // The notebook has three questions; the rubric only judged one.
        // Reporting 1/1 would rate this notebook as fully answered.
        let r = response(serde_json::json!({"questions": [{"idx": 0, "answered": true}]}));
        let v = r.fold(0, 3);
        assert_eq!((v.questions_answered, v.questions_total), (1, 3));
    }

    #[test]
    fn a_verdict_about_an_entry_that_does_not_exist_is_dropped() {
        let r = response(serde_json::json!({"entries": [
            {"idx": 0, "kind": "finding"},
            {"idx": 99, "kind": "finding"}
        ]}));
        assert_eq!(r.fold(1, 0).findings, 1, "no inflating findings with invented indices");
    }

    #[test]
    fn classifying_one_entry_twice_counts_it_once() {
        let r = response(serde_json::json!({"entries": [
            {"idx": 0, "kind": "finding"},
            {"idx": 0, "kind": "hedge"}
        ]}));
        let v = r.fold(1, 0);
        assert_eq!((v.findings, v.hedges), (1, 0), "first verdict wins");
    }

    #[test]
    fn one_question_answered_twice_counts_once() {
        let r = response(serde_json::json!({"questions": [
            {"idx": 0, "answered": true},
            {"idx": 0, "answered": true}
        ]}));
        assert_eq!(r.fold(0, 2).questions_answered, 1);
    }

    #[test]
    fn the_same_cue_named_twice_is_one_gap() {
        let r = response(serde_json::json!({"missing": [
            {"cue": "n019"}, {"cue": "n019"}, {"cue": "n004"}
        ]}));
        assert_eq!(r.fold(0, 0).missing, vec!["n019", "n004"]);
    }

    #[test]
    fn a_response_missing_whole_sections_still_parses() {
        let r = response(serde_json::json!({"entries": [{"idx": 0, "kind": "finding"}]}));
        let v = r.fold(1, 2);
        assert_eq!(v.findings, 1);
        assert!(v.missing.is_empty(), "an omitted section is empty, not a parse failure");
        assert_eq!(v.questions_answered, 0);
    }

    #[test]
    fn an_unknown_kind_fails_loudly_rather_than_being_counted_as_a_finding() {
        let raw = serde_json::json!({"entries": [{"idx": 0, "kind": "excellent"}]});
        assert!(serde_json::from_value::<RubricResponse>(raw).is_err());
    }
}
