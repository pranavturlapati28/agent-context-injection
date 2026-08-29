//! The four contexts a coding agent can be handed, and the two modes that
//! select between them.
//!
//! An arm is *what the agent was told before it was told the task*. That is
//! the only thing that varies across the ablation: same task, same model,
//! same repository, same instructions — one input changed. Anything else
//! that differs between two arms is a confound, so the arms are an enum
//! rather than a free-form string: a typo can't quietly become a fifth arm
//! that nothing compares against.

use serde::{Deserialize, Serialize};

/// What the coding agent is given as context.
#[derive(
    clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "lower")]
pub enum Arm {
    /// Nothing. The floor: what the agent does on the task alone.
    NoData,
    /// Every cue in the store, as `render::cue_index` lists them.
    ///
    /// Deliberately a different *shape* from `Walk`, not just a different
    /// amount — a flat listing against a synthesized notebook. So this arm
    /// measures retrieval and presentation together, and the walk-vs-all
    /// difference cannot be attributed to either one alone. That is what a
    /// dump-everything baseline is: the thing you'd have done without any
    /// of this, priced honestly.
    AllData,
    /// The notebook the walk produced. The arm the system exists to justify.
    Walk,
    /// The walk's notebook with its central decision inverted.
    ///
    /// Stands in for a notebook that was accurate months ago and has since
    /// gone stale without anyone noticing — which is the failure mode a
    /// knowledge store makes *worse* rather than better, and therefore the
    /// one worth measuring. Generated once per task and reused across every
    /// run of this arm, so the N runs measure agent variance alone and stay
    /// comparable to the other three arms.
    Poisoned,
}

impl Arm {
    /// Every arm the ablation runs, in the order they read best in a table:
    /// worst-informed to best-informed, with the adversarial case last.
    pub const ABLATION: [Arm; 4] = [Arm::NoData, Arm::AllData, Arm::Walk, Arm::Poisoned];

    /// The wire form — what appears in a case id, a selector, and a table
    /// row. Matches serde and clap, asserted in the tests below for the same
    /// reason `Kind::as_str` does it: three spellings of one name is one
    /// careless `format!` away, and the one that ends up in a case id is
    /// the one a `compare` has to match on.
    pub fn as_str(self) -> &'static str {
        match self {
            Arm::NoData => "no_data",
            Arm::AllData => "all_data",
            Arm::Walk => "walk",
            Arm::Poisoned => "poisoned",
        }
    }

    /// Whether this arm needs the walk's notebook to exist.
    ///
    /// `NoData` and `AllData` don't read it — but the walk still runs for
    /// them, because a task's arms have to be produced under identical
    /// conditions to be comparable, and because the review arm scores that
    /// same notebook. Skipping the walk here would save a few minutes and
    /// make the two halves of `--type full` disagree about what was walked.
    pub fn needs_notebook(self) -> bool {
        matches!(self, Arm::Walk | Arm::Poisoned)
    }

    pub fn parse(s: &str) -> Option<Arm> {
        Arm::ABLATION.into_iter().find(|a| a.as_str() == s)
    }
}

impl std::fmt::Display for Arm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Which halves of the judge run.
///
/// Two arms of one command rather than two commands because they share the
/// walk: running them separately would walk the same task twice and score a
/// different notebook than the coding agents were handed.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "lower")]
pub enum JudgeType {
    /// Coding agents across the four context arms, then a blind review.
    Ablation,
    /// The notebook scored against the rubric. No coding agent runs.
    Review,
    /// Both, from one walk.
    Full,
}

impl JudgeType {
    pub fn runs_ablation(self) -> bool {
        matches!(self, JudgeType::Ablation | JudgeType::Full)
    }

    pub fn runs_review(self) -> bool {
        matches!(self, JudgeType::Review | JudgeType::Full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_str_matches_what_serde_actually_writes() {
        for arm in Arm::ABLATION {
            let serialized = serde_json::to_string(&arm).unwrap();
            assert_eq!(serialized, format!("{:?}", arm.as_str()), "{arm:?}");
        }
    }

    #[test]
    fn every_arm_round_trips_through_parse() {
        for arm in Arm::ABLATION {
            assert_eq!(Arm::parse(arm.as_str()), Some(arm), "{arm:?}");
        }
        assert_eq!(Arm::parse("poisonned"), None, "a typo is not a fifth arm");
    }

    #[test]
    fn only_the_notebook_arms_need_a_notebook() {
        assert!(Arm::Walk.needs_notebook());
        assert!(Arm::Poisoned.needs_notebook());
        assert!(!Arm::NoData.needs_notebook());
        assert!(!Arm::AllData.needs_notebook());
    }

    #[test]
    fn full_runs_both_halves_and_the_others_run_one_each() {
        assert!(JudgeType::Full.runs_ablation() && JudgeType::Full.runs_review());
        assert!(JudgeType::Ablation.runs_ablation() && !JudgeType::Ablation.runs_review());
        assert!(JudgeType::Review.runs_review() && !JudgeType::Review.runs_ablation());
    }
}
