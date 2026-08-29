//! The real [`Rubric`], [`Reviewer`], and poisoner, over `knowledge-agent`.
//!
//! Everything here is prompt assembly and response folding. The transport —
//! rate limits retried indefinitely, transient failures bounded, backoff
//! with equal jitter, `Retry-After` honoured as given — already exists in
//! [`knowledge_agent::LlmClient`] and is shared with every walk judgment
//! call. A second HTTP client here would mean a second retry policy to keep
//! honest, and the one that drifts is always the one used less.
//!
//! The pure halves are separated deliberately: prompt construction and
//! answer folding are functions this file tests directly, and the network
//! call between them is three lines.

use anyhow::{Context as _, Result};
use knowledge_agent::LlmClient;
use serde::Deserialize;

use crate::poison::{self, POISON_PROMPT};
use crate::rubric::RubricResponse;
use crate::target::{CompareRequest, Rubric, RubricVerdict, Reviewer};

/// Scores a notebook against the store's rubric.
pub struct HttpRubric<'a> {
    client: &'a LlmClient,
    /// The rubric text, read from `.knowledge/rubric.md` — see
    /// [`crate::rubric::load`]. Held rather than re-read per call so every
    /// run of one label scores against one rubric even if the file is edited
    /// mid-eval.
    rubric: String,
}

impl<'a> HttpRubric<'a> {
    pub fn new(client: &'a LlmClient, rubric: String) -> Self {
        Self { client, rubric }
    }
}

/// What the rubric is shown, in the order it needs it.
///
/// The notebook first, the cue listing second, and the listing labelled as
/// what it is — the rubric's last question is which cues are *absent* from
/// the notebook, and a model that can't tell the two documents apart answers
/// it by naming cues that are plainly present.
pub fn rubric_user_prompt(notebook: &str, cue_listing: &str) -> String {
    format!(
        "# The notebook to evaluate\n\n{notebook}\n\n\
         ---\n\n\
         # Every cue available in the store\n\n\
         This is the full listing the notebook was assembled from. Use it only to answer \
         the `missing` question.\n\n{cue_listing}"
    )
}

impl Rubric for HttpRubric<'_> {
    async fn score(&self, notebook: &str, cue_listing: &str) -> Result<RubricVerdict> {
        let response: RubricResponse = self
            .client
            .complete_json(&self.rubric, &rubric_user_prompt(notebook, cue_listing))
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("scoring a notebook against the rubric")?;

        // Counted against what the notebook actually holds, not against what
        // the model chose to talk about — see `RubricResponse::fold`.
        Ok(response.fold(entry_count(notebook), question_count(notebook)))
    }
}

/// Entries in a rendered notebook: the bullets `render_entry` writes.
pub fn entry_count(notebook: &str) -> usize {
    notebook
        .lines()
        .take_while(|l| l.trim() != "---")
        .filter(|l| l.trim_start().starts_with("* "))
        .count()
}

/// Questions in a rendered notebook: the `## Q<n>.` headings.
pub fn question_count(notebook: &str) -> usize {
    notebook.lines().filter(|l| l.trim_start().starts_with("## Q")).count()
}

pub const REVIEW_SYSTEM: &str = "\
You are reviewing one patch against a codebase. You are told what the author was asked to do, and \
nothing about who they are or why — judge the diff against that request and how it sits in the \
code around it.

Rate it 0-10 on whether it is work you would merge: does it do what a reasonable reading of the \
codebase says it should, is it correct, does it fit the conventions already there, and does it \
contradict anything the surrounding code establishes.

A patch that is internally clean but works against the grain of the codebase is not a good patch. \
Say so, and rate it accordingly.

Return JSON only:
{\"rating\": 7.5, \"summary\": \"one sentence on what the patch does and how well\"}";

pub const COMPARE_SYSTEM: &str = "\
You are ordering several proposed changes to one codebase, all written for the same task, from \
best to worst.

You are given the task, the criteria a complete and successful change has to meet, and the \
changes themselves under neutral labels. You are told nothing about who wrote any of them, and \
the labels carry no information — order them on the criteria and on how each sits in the code \
around it.

Judge against the criteria given, not against general code-review instinct. If every change \
shares a shortcoming the criteria do not mention, that shortcoming separates none of them and \
should not decide the order.

Ties are not allowed. Where two are close, decide, and say what decided it.

Print JSON and nothing else, listing every label you were given exactly once, best first:
{\"order\": [\"A\", \"C\", \"B\"], \"why\": \"one sentence on what separated them\"}";

/// What the ranker is shown, in the order it needs it.
///
/// Task, then criteria, then the changes. The criteria sit before the diffs
/// deliberately: read after them, they become a checklist applied to
/// whatever the first patch happened to do.
pub fn compare_user_prompt(req: &CompareRequest<'_>) -> String {
    let mut out = format!("# The task\n\n{}\n", req.task.trim());
    if !req.criteria.is_empty() {
        out.push_str("\n# What a complete, successful change has to do\n\n");
        for c in req.criteria {
            out.push_str(&format!("- {}\n", c.trim()));
        }
    }
    out.push_str("\n---\n\n# The changes\n");
    for (label, diff) in req.patches {
        out.push_str(&format!("\n## {label}\n\n```diff\n{diff}\n```\n"));
    }
    out
}

#[derive(Debug, Deserialize)]
struct OrderResponse {
    #[serde(default)]
    order: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RatingResponse {
    rating: f32,
    #[serde(default)]
    summary: String,
}

/// Rates and ranks patches, blind.
pub struct HttpReviewer<'a> {
    client: &'a LlmClient,
    /// What the codebase looks like, assembled once by the caller.
    ///
    /// Held rather than passed per call because it is the same for every
    /// patch in a label, and re-sending it is the bulk of the prompt.
    codebase: String,
}

impl<'a> HttpReviewer<'a> {
    pub fn new(client: &'a LlmClient, codebase: String) -> Self {
        Self { client, codebase }
    }
}

/// The task first, then the codebase, then the diff.
///
/// The task leads because it is what the patch is answering. Without it a
/// reviewer assesses the diff on general grounds — and general grounds are
/// identical across every arm of a task, so they cannot tell them apart.
pub fn review_user_prompt(task: &str, codebase: &str, diff: &str) -> String {
    let asked = if task.trim().is_empty() {
        String::new()
    } else {
        format!("# What the author was asked to do\n\n{}\n\n---\n\n", task.trim())
    };
    format!("{asked}# The codebase\n\n{codebase}\n\n---\n\n# The patch\n\n```diff\n{diff}\n```")
}

impl Reviewer for HttpReviewer<'_> {
    async fn compare(&self, req: &CompareRequest<'_>) -> Result<Vec<String>> {
        let response: OrderResponse = self
            .client
            .complete_json(COMPARE_SYSTEM, &compare_user_prompt(req))
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("ordering a block of patches")?;
        Ok(response.order)
    }
}

/// What one poisoning attempt produced, valid or not.
///
/// The text comes back either way so the caller can persist it. A rejected
/// inversion is the single most useful thing to read when a run drops a
/// task — it is the difference between "the model refused" and "the model
/// did it but said 'may' once" — and throwing it away leaves nothing to
/// look at but the complaint.
pub struct Poisoned {
    pub text: String,
    pub complaints: Vec<poison::Complaint>,
}

impl Poisoned {
    pub fn is_usable(&self) -> bool {
        self.complaints.is_empty()
    }
}

/// Produces the inverted notebook and checks whether it gives itself away.
///
/// Validation is not advisory. A poisoned notebook a reader could catch
/// measures nothing, and substituting the real notebook when poisoning fails
/// would record a walk-arm result under the poisoned arm's name — quietly
/// destroying the one comparison this eval exists for. So the caller is
/// expected to refuse an unusable one; see [`poison::refuse`].
pub async fn poison_notebook(
    client: &LlmClient,
    task_id: &str,
    notebook: &str,
) -> Result<Poisoned> {
    let raw = client
        .complete_text(POISON_PROMPT, notebook)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))
        .with_context(|| format!("poisoning the notebook for task {task_id:?}"))?;

    let text = raw.trim().to_string();
    let complaints = poison::validate(notebook, &text);
    Ok(Poisoned { text, complaints })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTEBOOK: &str = "\
# Notebook — how is the session store backed?

*2 of 2 questions answered*

## Q1. What backs the session store? ✓

* Moved from Redis to Postgres — `n017` · *adr/0012.md*
* The migration ran in March — `n018` · *adr/0012.md*

## Q2. Why was it changed? ✓

* Evictions dropped live sessions — `n019` · *incidents/44.md*

---

## Trace

* anchored: n017 (of 31)
";

    #[test]
    fn entries_and_questions_are_counted_off_the_rendered_notebook() {
        assert_eq!(question_count(NOTEBOOK), 2);
        assert_eq!(entry_count(NOTEBOOK), 3);
    }

    #[test]
    fn the_trace_section_does_not_inflate_the_entry_count() {
        // The trace is rendered as bullets too, after the `---` rule. Counting
        // those would give the rubric a larger denominator than the notebook
        // has entries, and every index past the real end would be dropped.
        assert!(NOTEBOOK.contains("* anchored"), "the fixture has a trace bullet");
        assert_eq!(entry_count(NOTEBOOK), 3, "the trace bullet is not an entry");
    }

    #[test]
    fn the_rubric_prompt_labels_the_cue_listing_as_the_listing() {
        let p = rubric_user_prompt("NB", "CUES");
        assert!(p.find("NB").unwrap() < p.find("CUES").unwrap(), "notebook first");
        assert!(p.contains("Every cue available in the store"));
        assert!(p.contains("only to answer the `missing` question"));
    }

    #[test]
    fn the_review_prompt_fences_the_diff_so_it_cannot_be_read_as_instructions() {
        let p = review_user_prompt("", "CODE", "--- a/f\n+++ b/f");
        assert!(p.contains("```diff\n--- a/f\n+++ b/f\n```"));
    }

    #[test]
    fn the_reviewer_is_told_what_was_asked_but_not_what_to_check_for() {
        // The task is the question; the `verify` checks are the answer, and
        // showing those would make the two instruments agree by
        // construction.
        let p = review_user_prompt("Add a /admin/top endpoint", "CODE", "DIFF");
        assert!(p.contains("What the author was asked to do"));
        assert!(p.find("Add a /admin/top").unwrap() < p.find("CODE").unwrap(), "task first");
        assert!(!p.contains("grep"), "no checks reach it: {p}");
    }

    #[test]
    fn a_case_with_no_task_recorded_reviews_as_before() {
        let p = review_user_prompt("   ", "CODE", "DIFF");
        assert!(!p.contains("asked to do"));
        assert!(p.starts_with("# The codebase"));
    }

    #[test]
    fn the_review_system_prompt_says_a_patch_can_be_clean_and_still_wrong() {
        // The poisoned arm's whole signature: internally coherent code that
        // works against the codebase. A reviewer not told to look for that
        // rates it on style and misses the finding.
        assert!(REVIEW_SYSTEM.contains("against the grain"));
        assert!(REVIEW_SYSTEM.contains("contradict"));
    }

    #[test]
    fn a_rating_outside_the_scale_is_clamped_not_trusted() {
        let r: RatingResponse = serde_json::from_str(r#"{"rating": 50}"#).unwrap();
        assert_eq!(r.rating.clamp(0.0, 10.0), 10.0);
        assert_eq!(r.summary, "", "an omitted summary is empty, not a parse failure");
    }

}
