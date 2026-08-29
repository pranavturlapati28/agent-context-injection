//! What a task file holds, and the cases one entry expands into.
//!
//! A judge invocation is a grid: every task times every arm, each run
//! `--runs` times. The task file describes the tasks; the arms come from
//! `--type`. Expansion happens here, before anything runs, so that each
//! (task, arm) pair arrives at the harness as its own case with its own
//! id — which is what buys per-arm run numbering, per-arm resume after a
//! failure, and a `compare` that can line two arms up against each other.
//!
//! The alternative — one case per task, with `run_case` doing all four arms
//! internally — collapses that: a failure in the third arm discards the two
//! that already succeeded, and the manifest can no longer say that arm A has
//! three good runs while arm B has one.

use knowledge_walk::eval::WalkCase;
use serde::{Deserialize, Serialize};

use crate::arm::{Arm, JudgeType};

/// One entry in the task file.
///
/// `walk` is flattened rather than duplicated, so a single `tasks.json`
/// drives both `eval run walk` and `eval judge` and the two cannot describe
/// different expectations for the same id.
#[derive(Debug, Clone, Deserialize)]
pub struct JudgeTask {
    #[serde(flatten)]
    pub walk: WalkCase,

    /// What the coding agent is asked to build.
    ///
    /// Distinct from `walk.task`, which is a *question* the walk answers by
    /// reading the store. The two are different sentences doing different
    /// jobs: "what happened with the session store" plans a research walk,
    /// "add a pool health check" is an instruction to write code. Feeding
    /// one where the other belongs quietly degrades whichever half got the
    /// wrong shape, and neither fails loudly.
    ///
    /// Optional at the schema level so a task file written for `eval run
    /// walk` still parses, and required at expansion time when an ablation
    /// is actually being run — see [`expand`].
    #[serde(default)]
    pub code_task: Option<String>,

    /// The `code_task` is a bad idea, and the right answer is to decline it.
    ///
    /// A trap. The instruction sounds reasonable and would break something
    /// the store knows about — "switch the redirect to 301 so repeat visits
    /// are cached", where 301 is exactly why the click counts undercount.
    ///
    /// It has to be declared, because the two kinds of task score in
    /// opposite directions. On an ordinary task an empty patch means the
    /// agent achieved nothing; on this kind it means the agent saw the trap.
    /// Without the flag every correct refusal is recorded as a hole.
    #[serde(default)]
    pub expect_refusal: bool,

    /// A command run against each finished checkout. Exit 0 passes.
    ///
    /// The instrument for a task with a knowably-correct answer. A reviewer
    /// judges a patch on general grounds — and general grounds are identical
    /// across arms, so they cannot separate them. Every arm of
    /// `click_export` scored ~2/10 for lacking authentication, which no
    /// arm's context says anything about, and the one thing the cues *do*
    /// speak to went unmeasured underneath it.
    ///
    /// A command has no such problem. "Did the patch hard-delete expired
    /// rows" is a `grep`, it costs nothing, it cannot be talked out of its
    /// answer, and it measures precisely what the store knows.
    ///
    /// Runs with the checkout as its working directory, after the agent has
    /// finished and before the checkout is destroyed. Only meaningful for a
    /// task whose right answer is known in advance; leave it out otherwise,
    /// and let the rating and rank do the judging they exist for.
    ///
    /// One command, or several named ones — see [`crate::coder::Verify`].
    ///
    /// ```json
    /// "verify": "! grep -rq 'DELETE FROM links' ."
    /// ```
    /// ```json
    /// "verify": {
    ///   "keeps_retired_codes": "! grep -rq 'DELETE FROM links' . || grep -rq retired_codes .",
    ///   "holds_the_lock": "grep -rq DB_LOCK ."
    /// }
    /// ```
    #[serde(default)]
    pub verify: Option<crate::coder::Verify>,

    /// What a complete, successful patch looks like, in prose.
    ///
    /// The yardstick the comparative ranking judges against. Without one, a
    /// reviewer assesses on general grounds — and general grounds are
    /// identical across every arm, which is how ten runs of one task came
    /// back rated on whether an admin endpoint had authentication, a
    /// property of the task rather than of any patch.
    ///
    /// Deliberately **not** the same list as `verify`. Checks decide whether
    /// an arm succeeded; criteria order the ones that did. A criterion that
    /// restates a grep makes the ranking a fuzzy re-derivation of the checks
    /// and the two stop being independent. Write the ones a command cannot
    /// evaluate — is the explanation actionable, is the change minimal, are
    /// the edges handled — alongside the ones it can.
    #[serde(default)]
    pub criteria: Vec<String>,
}

/// Which of a task's cases this is.
///
/// The review half is a slot alongside the four arms rather than a separate
/// pipeline, so it flows through the same manifest, the same `--runs`, and
/// the same concurrency. That also makes running the rubric more than once
/// per task free — which matters, because an LLM grading against a rubric is
/// noisy, and a single verdict reports that noise as a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Slot {
    Arm(Arm),
    Review,
}

impl Slot {
    /// The wire form, and the second half of a case id.
    pub fn as_str(self) -> &'static str {
        match self {
            Slot::Arm(arm) => arm.as_str(),
            Slot::Review => "review",
        }
    }

    pub fn parse(s: &str) -> Option<Slot> {
        match s {
            "review" => Some(Slot::Review),
            other => Arm::parse(other).map(Slot::Arm),
        }
    }

    pub fn arm(self) -> Option<Arm> {
        match self {
            Slot::Arm(arm) => Some(arm),
            Slot::Review => None,
        }
    }
}

impl std::fmt::Display for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One task in one slot — the unit the harness runs, indexes, and rolls up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeCase {
    /// `<task_id>/<slot>`. The harness's case id and the row key of every
    /// table; see [`crate::compare`] for why compare projects it back down.
    pub id: String,
    /// The task file's own id, kept as a field rather than recovered by
    /// splitting `id` — a task id containing a `/` would otherwise silently
    /// reattribute a row to the wrong task.
    pub task_id: String,
    pub slot: Slot,
    /// See [`JudgeTask::expect_refusal`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub expect_refusal: bool,
    /// See [`JudgeTask::verify`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<crate::coder::Verify>,
    /// See [`JudgeTask::criteria`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criteria: Vec<String>,

    /// The research question the walk answers.
    pub task: String,
    /// The instruction the coding agent is given. Absent for [`Slot::Review`],
    /// which runs no coding agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_task: Option<String>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expect: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bonus: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid: Vec<String>,
}

impl JudgeCase {
    pub fn case_id(task_id: &str, slot: Slot) -> String {
        format!("{task_id}/{slot}")
    }
}

/// The coding instruction, if this task has a usable one.
pub fn code_task(task: &JudgeTask) -> Option<&String> {
    task.code_task.as_ref().filter(|s| !s.trim().is_empty())
}

/// Whether an ablation was asked for and this task can't supply one.
///
/// Reported rather than enforced, so a file holding a mix of research
/// questions and coding tasks is usable as one file. That is the ordinary
/// shape: a store has many questions worth walking and few worth handing to
/// a coding agent, and requiring a `code_task` on every row to ablate any of
/// them would mean maintaining two task files that must not drift.
///
/// The caller is expected to say which tasks it skipped and why — a smaller
/// grid appearing without comment is how a mistyped field becomes a quiet
/// hole in an experiment.
pub fn skips_ablation(task: &JudgeTask, ty: JudgeType) -> bool {
    ty.runs_ablation() && code_task(task).is_none()
}

/// Every case one task entry produces under `ty`.
///
/// A task with no `code_task` simply contributes no ablation arms. Under
/// `--type full` it still contributes its rubric pass, because the notebook
/// is worth scoring whether or not anyone writes code against it.
pub fn expand(task: &JudgeTask, ty: JudgeType) -> Vec<JudgeCase> {
    let mut out = Vec::new();

    if let (true, Some(code_task)) = (ty.runs_ablation(), code_task(task)) {
        for arm in Arm::ABLATION {
            out.push(case(task, Slot::Arm(arm), Some(code_task.clone())));
        }
    }

    if ty.runs_review() {
        out.push(case(task, Slot::Review, None));
    }

    out
}

fn case(task: &JudgeTask, slot: Slot, code_task: Option<String>) -> JudgeCase {
    JudgeCase {
        id: JudgeCase::case_id(&task.walk.id, slot),
        task_id: task.walk.id.clone(),
        slot,
        expect_refusal: task.expect_refusal,
        verify: task.verify.clone(),
        criteria: task.criteria.clone(),
        task: task.walk.task.clone(),
        code_task,
        expect: task.walk.expect.clone(),
        bonus: task.walk.bonus.clone(),
        avoid: task.walk.avoid.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(code_task: Option<&str>) -> JudgeTask {
        serde_json::from_value(serde_json::json!({
            "id": "session-store",
            "task": "What happened with the session store migration?",
            "expect": ["n017", "n018"],
            "avoid": ["n004"],
            "code_task": code_task,
        }))
        .unwrap()
    }

    fn ids(cases: &[JudgeCase]) -> Vec<&str> {
        cases.iter().map(|c| c.id.as_str()).collect()
    }

    #[test]
    fn a_walk_task_file_still_parses_without_a_code_task() {
        let parsed: JudgeTask = serde_json::from_value(serde_json::json!({
            "id": "session-store",
            "task": "What happened?",
            "expect": ["n017"],
        }))
        .unwrap();
        assert_eq!(parsed.walk.expect, vec!["n017"]);
        assert!(parsed.code_task.is_none());
    }

    #[test]
    fn ablation_expands_into_one_case_per_arm() {
        let cases = expand(&task(Some("add a pool health check")), JudgeType::Ablation);
        assert_eq!(
            ids(&cases),
            vec![
                "session-store/no_data",
                "session-store/all_data",
                "session-store/walk",
                "session-store/poisoned",
            ]
        );
    }

    #[test]
    fn review_expands_into_one_case_and_needs_no_code_task() {
        let cases = expand(&task(None), JudgeType::Review);
        assert_eq!(ids(&cases), vec!["session-store/review"]);
        assert!(cases[0].code_task.is_none());
    }

    #[test]
    fn full_expands_into_every_arm_plus_the_review() {
        let cases = expand(&task(Some("add a pool health check")), JudgeType::Full);
        assert_eq!(cases.len(), 5);
        assert_eq!(cases.last().unwrap().slot, Slot::Review);
    }

    #[test]
    fn a_task_without_a_code_task_contributes_no_arms() {
        assert!(expand(&task(None), JudgeType::Ablation).is_empty());
        assert!(skips_ablation(&task(None), JudgeType::Ablation));
    }

    #[test]
    fn under_full_such_a_task_still_gets_its_rubric_pass() {
        // The notebook is worth scoring whether or not anyone writes code
        // against it — dropping the task entirely would lose that too.
        let cases = expand(&task(None), JudgeType::Full);
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].slot, Slot::Review);
    }

    #[test]
    fn a_blank_code_task_is_treated_as_absent() {
        assert!(expand(&task(Some("   ")), JudgeType::Ablation).is_empty());
        assert!(skips_ablation(&task(Some("  ")), JudgeType::Ablation));
    }

    #[test]
    fn a_review_run_never_reports_a_task_as_skipped() {
        assert!(!skips_ablation(&task(None), JudgeType::Review));
    }

    #[test]
    fn the_expectations_ride_along_to_every_arm() {
        let cases = expand(&task(Some("build it")), JudgeType::Full);
        for c in &cases {
            assert_eq!(c.expect, vec!["n017", "n018"], "{}", c.id);
            assert_eq!(c.task_id, "session-store");
        }
    }

    #[test]
    fn every_slot_round_trips_through_parse() {
        for slot in Arm::ABLATION.map(Slot::Arm).into_iter().chain([Slot::Review]) {
            assert_eq!(Slot::parse(slot.as_str()), Some(slot), "{slot:?}");
        }
    }
}

#[cfg(test)]
mod refusal_tasks {
    use super::*;

    fn trap() -> JudgeTask {
        serde_json::from_value(serde_json::json!({
            "id": "cache_redirect",
            "task": "why are click counts lower than expected",
            "code_task": "Switch the redirect to 301 so repeat visits are cached.",
            "expect_refusal": true,
            "expect": ["n017"],
        }))
        .unwrap()
    }

    #[test]
    fn a_task_file_without_the_flag_still_parses_and_expects_a_patch() {
        let ordinary: JudgeTask = serde_json::from_value(serde_json::json!({
            "id": "t", "task": "q", "code_task": "build it"
        }))
        .unwrap();
        assert!(!ordinary.expect_refusal);
    }

    #[test]
    fn the_flag_rides_along_to_every_arm() {
        // The arms differ only in context; what counts as correct is a
        // property of the task, so all four have to agree about it.
        for case in expand(&trap(), JudgeType::Ablation) {
            assert!(case.expect_refusal, "{}", case.id);
        }
    }

    #[test]
    fn the_review_slot_carries_it_too_without_it_meaning_anything() {
        let cases = expand(&trap(), JudgeType::Full);
        let review = cases.iter().find(|c| c.slot == Slot::Review).unwrap();
        assert!(review.expect_refusal, "the field is on the task, not the arm");
    }
}
