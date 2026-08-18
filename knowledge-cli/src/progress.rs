//! Live progress for `knowledge walk`.
//!
//! A walk is a handful of LLM calls, a few seconds each, and until it
//! returns there's nothing on screen. This renders the events it already
//! emits (`knowledge_walk::observer`) as they happen: finished work scrolls
//! up as ordinary lines, and two lines stay pinned at the bottom — what the
//! walk is waiting on right now, and how much budget it has left.
//!
//! Only ever constructed when stderr is a terminal (see `WalkProgress::new`).
//! Piped output gets no observer at all, so a redirected run behaves exactly
//! as it did before this existed.

use std::cell::Cell;
use std::io::{self, IsTerminal};
use std::time::Duration;

use console::style;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use knowledge_core::{DoneReason, Notebook, Question, SkipStage, TraceEvent};
use knowledge_walk::observer::{Phase, WalkObserver};

/// Fast enough to read as motion, slow enough not to churn a remote
/// terminal — the calls being waited on take seconds, not milliseconds.
const TICK: Duration = Duration::from_millis(90);

pub struct WalkProgress {
    /// Owns the two pinned lines. Printing through this (rather than
    /// `println!`) is what keeps output from landing mid-redraw.
    multi: MultiProgress,
    /// The in-flight judge call.
    spinner: ProgressBar,
    /// Budget consumption, refreshed on every event.
    budget: ProgressBar,
    lines: Lines,
}

/// Turns walk events into the text of finished lines. Split out from the
/// bars above so it can be tested without a terminal to draw into — the
/// formatting is where the actual decisions are (which events earn a line,
/// how a round announces itself), and none of them need a tty to check.
#[derive(Default)]
struct Lines {
    /// The last round whose header was emitted, so each round announces
    /// itself once rather than once per cue opened.
    round: Cell<usize>,
}

impl WalkProgress {
    /// `None` when stderr isn't a terminal — there's nothing to animate into
    /// a pipe, and a caller that gets `None` should simply pass no observer.
    pub fn new() -> Option<Self> {
        if !io::stderr().is_terminal() {
            return None;
        }

        let multi = MultiProgress::new();

        let spinner = multi.add(ProgressBar::new_spinner());
        spinner.set_style(
            ProgressStyle::with_template("  {spinner:.cyan} {wide_msg}")
                .expect("static template")
                .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
        );
        spinner.enable_steady_tick(TICK);

        // A plain line, not a bar: there's no meaningful total to fill
        // against (a walk that finishes early spends none of its budget),
        // so the numbers themselves are the message.
        let budget = multi.add(ProgressBar::new_spinner());
        budget.set_style(
            ProgressStyle::with_template("  {wide_msg}").expect("static template"),
        );

        Some(Self { multi, spinner, budget, lines: Lines::default() })
    }

    /// Prints finished lines above the pinned ones.
    fn print(&self, lines: Vec<String>) {
        for line in lines {
            // Errors here mean the terminal went away mid-walk; the walk
            // itself is unaffected and its notebook still gets saved, so
            // there's nothing useful to do but carry on.
            let _ = self.multi.println(line);
        }
    }

    /// Clears the tail of a finished walk so the notebook that prints next
    /// doesn't have a stale spinner sitting above it.
    pub fn finish(&self) {
        self.spinner.finish_and_clear();
        self.budget.finish_and_clear();
    }
}

impl Lines {
    /// The pinned budget line. Shown at every event rather than only at the
    /// end: a walk that stops on `DoneReason::Budget` should be something
    /// you saw coming, not a verdict at the bottom.
    fn budget(nb: &Notebook) -> String {
        style(format!(
            "opens {}/{} · descents {}/{} · round {}/{}",
            nb.spent.opens,
            nb.budget.max_opens,
            nb.spent.descents,
            nb.budget.max_descents,
            nb.spent.rounds.max(1),
            nb.budget.max_rounds,
        ))
        .dim()
        .to_string()
    }

    fn for_plan(&self, questions: &[Question]) -> Vec<String> {
        let mut out = vec![format!(
            "{} {}  {}",
            style("✓").green(),
            style("planned").bold(),
            style(format!(
                "{} question{}",
                questions.len(),
                if questions.len() == 1 { "" } else { "s" }
            ))
            .dim()
        )];
        out.extend(
            questions
                .iter()
                .enumerate()
                .map(|(i, q)| format!("    {} {}", style(format!("Q{i}.")).dim(), q.text)),
        );
        out
    }

    /// Announces a round the first time something inside it is reported.
    fn round_header(&self, round: usize) -> Vec<String> {
        if self.round.get() == round {
            return Vec::new();
        }
        self.round.set(round);
        vec![String::new(), format!("  {}", style(format!("round {round}")).bold())]
    }

    fn for_event(&self, event: &TraceEvent) -> Vec<String> {
        match event {
            TraceEvent::Anchored { cues, considered, .. } => vec![format!(
                "{} {}  {}",
                style("✓").green(),
                style("anchored").bold(),
                style(format!("{} (of {considered})", cues.join(", "))).dim()
            )],
            TraceEvent::Opened { cue, round, kept, questions_hit } => {
                let mut out = self.round_header(*round);
                // A cue that answers the same question twice hit one
                // question, not two — the raw list has an entry per finding.
                let mut hit = questions_hit.clone();
                hit.sort_unstable();
                hit.dedup();
                let questions = if hit.is_empty() {
                    style("—".to_string()).dim()
                } else {
                    let labels: Vec<String> = hit.iter().map(|q| format!("Q{q}")).collect();
                    style(format!("[{}]", labels.join(" "))).cyan()
                };
                out.push(format!(
                    "  {} {}  {}  {}",
                    style("✓").green(),
                    cue,
                    style(format!("{kept} kept")).dim(),
                    questions
                ));
                out
            }
            TraceEvent::Descended { ctx, src, why, .. } => vec![format!(
                "      {} {}",
                style(format!("↳ dive {ctx}/{src}")).yellow(),
                style(one_line(why)).dim()
            )],
            TraceEvent::MissingEdge { a, b, .. } => vec![format!(
                "      {} {}",
                style(format!("~ {a} ~ {b}")).magenta(),
                style("edge proposal").dim()
            )],
            // Only skips that cost something earn a line. An Index-stage
            // skip is a free prune made before anything was spent, and
            // printing those is what buried the real ones in noise.
            TraceEvent::Skipped { cue, why, stage: SkipStage::Frontier } => {
                vec![format!("    {} {}", style(format!("· {cue}")).dim(), style(one_line(why)).dim())]
            }
            TraceEvent::Skipped { .. } => Vec::new(),
            TraceEvent::Scored { offered, candidates, taken, .. } => {
                let following =
                    if taken.is_empty() { "none".to_string() } else { taken.join(", ") };
                // A judge that answers about cues it wasn't shown loses
                // those scores on the way in, and the round then reads as a
                // quiet one. It isn't — it's a frontier that went unjudged,
                // so it gets a colour and the real denominator.
                if candidates.len() < *offered {
                    vec![format!(
                        "    {}",
                        style(format!(
                            "scored only {} of {offered} offered — following {following}",
                            candidates.len()
                        ))
                        .yellow()
                    )]
                } else {
                    vec![format!(
                        "    {}",
                        style(format!(
                            "scored {} candidate{}, following {following}",
                            candidates.len(),
                            if candidates.len() == 1 { "" } else { "s" },
                        ))
                        .dim()
                    )]
                }
            }
            TraceEvent::HeldOpen { question_idx, why } => vec![format!(
                "  {} {}",
                style(format!("! Q{question_idx} held open")).yellow(),
                style(one_line(why)).dim()
            )],
            TraceEvent::Done { reason } => {
                let (mark, text) = match reason {
                    DoneReason::Answered => (style("✓").green(), "answered"),
                    DoneReason::NoGain => (style("✓").green(), "nothing further to follow"),
                    DoneReason::Budget => (style("!").yellow(), "stopped — budget spent"),
                };
                vec![
                    String::new(),
                    format!("{mark} {}  {}", style("done").bold(), style(text).dim()),
                ]
            }
        }
    }

    fn for_warning(&self, message: &str) -> Vec<String> {
        vec![format!("  {} {}", style("!").yellow(), style(one_line(message)).dim())]
    }
}

impl WalkObserver for WalkProgress {
    fn planned(&self, questions: &[Question]) {
        self.print(self.lines.for_plan(questions));
    }

    fn phase_start(&self, phase: &Phase) {
        self.spinner.set_message(format!("{}…", phase.describe()));
    }

    fn phase_done(&self, _phase: &Phase) {
        // Deliberately not cleared: the next call sets its own message, and
        // blanking in between makes the line flicker between every step.
        // `finish()` is what actually takes it down.
    }

    fn recorded(&self, event: &TraceEvent, nb: &Notebook) {
        self.budget.set_message(Lines::budget(nb));
        self.print(self.lines.for_event(event));
    }

    fn warn(&self, message: &str) {
        // Through `multi`, not `eprintln!` — a raw write here lands in the
        // middle of whichever pinned line is mid-redraw and corrupts it.
        self.print(self.lines.for_warning(message));
    }
}

/// Collapses text to one line. `why` strings are model-written and
/// occasionally arrive with newlines in them, which would break the
/// pinned-line layout by scrolling the bars apart.
fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use knowledge_core::notebook::{Budget, Candidate, Env, Spent};
    use knowledge_core::EdgeType;

    /// Styling is off in these assertions so they read as the text a user
    /// sees rather than as escape sequences.
    fn lines() -> Lines {
        console::set_colors_enabled(false);
        Lines::default()
    }

    fn notebook() -> Notebook {
        let mut nb = Notebook::new(
            "task".to_string(),
            vec![Question { text: "q0".to_string(), answered: false, current_state: false }],
            Env {
                model: "test".to_string(),
                prompt_version: "v2".to_string(),
                store_cue_count: 3,
                store_index_hash: "hash".to_string(),
            },
            Budget { max_rounds: 3, beam_width: 2, max_opens: 6, max_descents: 10, min_rounds: 0, require_progress: false },
        );
        nb.spent = Spent { rounds: 2, opens: 4, descents: 2, llm_calls: 0, tokens: 0 };
        nb
    }

    #[test]
    fn budget_line_shows_what_is_running_out() {
        assert_eq!(
            Lines::budget(&notebook()),
            "opens 4/6 · descents 2/10 · round 2/3"
        );
    }

    #[test]
    fn a_round_announces_itself_once_not_once_per_cue() {
        let l = lines();
        let opened = |cue: &str, round: usize| TraceEvent::Opened {
            cue: cue.to_string(),
            round,
            kept: 1,
            questions_hit: vec![0],
        };

        let first = l.for_event(&opened("n017", 1));
        assert!(first.iter().any(|s| s.contains("round 1")), "{first:?}");

        // Same round, second cue — no second header.
        let second = l.for_event(&opened("n018", 1));
        assert!(!second.iter().any(|s| s.contains("round")), "{second:?}");
        assert_eq!(second.len(), 1);

        let next_round = l.for_event(&opened("n021", 2));
        assert!(next_round.iter().any(|s| s.contains("round 2")), "{next_round:?}");
    }

    #[test]
    fn an_opened_cue_reports_kept_count_and_distinct_questions() {
        let l = lines();
        let out = l.for_event(&TraceEvent::Opened {
            cue: "n017".to_string(),
            round: 1,
            kept: 3,
            // Two findings for Q1 is still one question hit.
            questions_hit: vec![1, 1, 4],
        });
        let line = out.last().expect("a line");
        assert!(line.contains("n017"), "{line}");
        assert!(line.contains("3 kept"), "{line}");
        assert!(line.contains("[Q1 Q4]"), "{line}");
    }

    #[test]
    fn a_cue_that_produced_nothing_says_so_rather_than_showing_empty_brackets() {
        let l = lines();
        let out = l.for_event(&TraceEvent::Opened {
            cue: "n016".to_string(),
            round: 1,
            kept: 0,
            questions_hit: vec![],
        });
        let line = out.last().expect("a line");
        assert!(line.contains("0 kept"), "{line}");
        assert!(!line.contains("[]"), "{line}");
    }

    #[test]
    fn index_skips_are_silent_and_frontier_skips_are_not() {
        let l = lines();
        // A free prune. Printing these is what buried the real skips.
        assert!(
            l.for_event(&TraceEvent::Skipped {
                cue: "n017".to_string(),
                why: "superseded — resolving to its successor instead".to_string(),
                stage: SkipStage::Index,
            })
            .is_empty()
        );
        // This one cost a beam slot, so it's worth seeing.
        let shown = l.for_event(&TraceEvent::Skipped {
            cue: "n019".to_string(),
            why: "scored below beam width".to_string(),
            stage: SkipStage::Frontier,
        });
        assert_eq!(shown.len(), 1);
        assert!(shown[0].contains("n019"), "{shown:?}");
    }

    #[test]
    fn every_done_reason_renders_and_budget_is_flagged_differently() {
        let l = lines();
        let text = |reason| l.for_event(&TraceEvent::Done { reason }).join("\n");
        assert!(text(DoneReason::Answered).contains("answered"));
        assert!(text(DoneReason::NoGain).contains("nothing further"));

        // Running out is not a success, and shouldn't wear a green check.
        let budget = text(DoneReason::Budget);
        assert!(budget.contains("budget spent"), "{budget}");
        assert!(!budget.contains('✓'), "{budget}");
    }

    #[test]
    fn scored_line_names_what_is_being_followed() {
        let l = lines();
        let out = l.for_event(&TraceEvent::Scored {
            round: 1,
            offered: 2,
            candidates: vec![
                Candidate {
                    cue: "n018".to_string(),
                    from: "n017".to_string(),
                    via: EdgeType::Related,
                    score: 0.9,
                    why: String::new(),
                },
                Candidate {
                    cue: "n019".to_string(),
                    from: "n017".to_string(),
                    via: EdgeType::Related,
                    score: 0.1,
                    why: String::new(),
                },
            ],
            taken: vec!["n018".to_string()],
        });
        assert!(out[0].contains("scored 2 candidates"), "{out:?}");
        assert!(out[0].contains("following n018"), "{out:?}");

        // A round that follows nothing says so rather than trailing off.
        let none = l.for_event(&TraceEvent::Scored {
            round: 2,
            offered: 0,
            candidates: vec![],
            taken: vec![],
        });
        assert!(none[0].contains("following none"), "{none:?}");
    }

    #[test]
    fn a_frontier_that_went_unjudged_is_not_shown_as_a_quiet_round() {
        let l = lines();
        // Two candidates offered, none scored — the judge answered about
        // something else. "scored 0 candidates" reads identically to a
        // round that had nothing to offer, which is the opposite problem
        // and the one that hid this for five runs.
        let out = l.for_event(&TraceEvent::Scored {
            round: 1,
            offered: 2,
            candidates: vec![],
            taken: vec![],
        });
        assert!(out[0].contains("only 0 of 2 offered"), "{out:?}");
    }

    #[test]
    fn multi_line_text_is_flattened_so_it_cannot_break_the_pinned_lines() {
        let l = lines();
        let out = l.for_event(&TraceEvent::Descended {
            cue: "n017".to_string(),
            ctx: 0,
            src: 1,
            why: "the exact wording\nmatters here".to_string(),
        });
        assert_eq!(out.len(), 1);
        assert!(!out[0].contains('\n'), "{out:?}");
        assert!(out[0].contains("the exact wording matters here"), "{out:?}");

        let warned = l.for_warning("dropped 2 entries\nrestating a finding");
        assert_eq!(warned.len(), 1);
        assert!(!warned[0].contains('\n'), "{warned:?}");
    }

    #[test]
    fn the_plan_lists_the_questions_it_settled_on() {
        let l = lines();
        let out = l.for_plan(&[
            Question { text: "what changed?".to_string(), answered: false, current_state: false },
            Question { text: "who noticed?".to_string(), answered: false, current_state: false },
        ]);
        assert!(out[0].contains("2 questions"), "{out:?}");
        assert!(out[1].contains("Q0. what changed?"), "{out:?}");
        assert!(out[2].contains("Q1. who noticed?"), "{out:?}");

        let one = l.for_plan(&[Question { text: "only".to_string(), answered: false, current_state: false }]);
        assert!(one[0].contains("1 question") && !one[0].contains("questions"), "{one:?}");
    }
}
