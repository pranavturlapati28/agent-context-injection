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

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::io::{self, IsTerminal};
use std::time::Duration;

use console::style;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use knowledge_core::{DoneReason, Notebook, Question, SkipStage, TraceEvent};
use knowledge_walk::eval::RunDisplay;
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
    /// Atomic rather than `Cell` so `WalkProgress` is `Sync`, which it has
    /// to be to sit behind the `Arc<dyn Fn + Send + Sync>` the LLM client
    /// takes for its retry notices. Nothing here is contended — a walk is
    /// single-threaded — so `Relaxed` is the whole ordering requirement.
    round: AtomicUsize,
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
        if self.round.load(Ordering::Relaxed) == round {
            return Vec::new();
        }
        self.round.store(round, Ordering::Relaxed);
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

/// Two pinned lines describing one run, for an eval with several in flight.
///
/// A header carrying the spinner and whatever the walk is waiting on, and a
/// status line carrying what it has spent. Both are fixed height on
/// purpose: a walk emits dozens of events, and a block that grew with them
/// would push the other runs off the screen within a round.
///
/// Deliberately no bar on the status line. There is no meaningful total to
/// fill against — the budget is a ceiling, not a target, and a walk that
/// finishes early spends almost none of it. A bar filling here would mean
/// the walk is running *out of room*, which reads as progress and is the
/// opposite. The eval's own summary has a real total (runs completed) and
/// gets a real bar; this doesn't.
pub struct RunBlock {
    multi: MultiProgress,
    header: ProgressBar,
    status: ProgressBar,
    label: String,
    questions: AtomicUsize,
}

impl RunBlock {
    /// Inserts the block above `anchor`, which is the summary line the
    /// blocks stack on top of.
    fn new(multi: &MultiProgress, anchor: &ProgressBar, label: String) -> Self {
        let header = multi.insert_before(anchor, ProgressBar::new_spinner());
        header.set_style(
            ProgressStyle::with_template("  {spinner:.cyan} {wide_msg}")
                .expect("static template")
                .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
        );
        header.enable_steady_tick(TICK);
        header.set_message(label.clone());

        let status = multi.insert_after(&header, ProgressBar::new_spinner());
        status.set_style(
            ProgressStyle::with_template("      {wide_msg}").expect("static template"),
        );
        status.set_message(style("starting…").dim().to_string());

        Self {
            multi: multi.clone(),
            header,
            status,
            label,
            questions: AtomicUsize::new(0),
        }
    }

    fn set_phase(&self, phase: &str) {
        self.header.set_message(format!("{}  {}", self.label, style(phase).dim()));
    }
}

/// Releasing the block is the destructor, not a method, so a run that ends
/// by returning an error frees its two lines exactly as one that succeeds
/// does. A `finish()` call would have to be repeated on every path out.
impl Drop for RunBlock {
    fn drop(&mut self) {
        self.multi.remove(&self.status);
        self.multi.remove(&self.header);
    }
}

impl WalkObserver for RunBlock {
    fn planned(&self, questions: &[Question]) {
        self.questions.store(questions.len(), Ordering::Relaxed);
    }

    fn phase_start(&self, phase: &Phase) {
        self.set_phase(&format!("{}…", phase.describe()));
    }

    fn recorded(&self, _event: &TraceEvent, nb: &Notebook) {
        let answered = nb.questions.iter().filter(|q| q.answered).count();
        let total = nb.questions.len().max(self.questions.load(Ordering::Relaxed));
        self.status.set_message(
            style(format!(
                "round {}/{} · opens {}/{} · descents {}/{} · {answered} of {total} answered",
                nb.spent.rounds,
                nb.budget.max_rounds,
                nb.spent.opens,
                nb.budget.max_opens,
                nb.spent.descents,
                nb.budget.max_descents,
            ))
            .dim()
            .to_string(),
        );
    }

    fn warn(&self, message: &str) {
        // Above the pinned blocks rather than into one of them: a warning
        // outlives the run that raised it, and this block is about to be
        // taken down.
        let _ = self.multi.println(format!("  {} {} {message}", style("!").yellow(), self.label));
    }
}

/// Owns the stack of `RunBlock`s and the summary line beneath them.
pub struct BlockDisplay {
    multi: MultiProgress,
    summary: ProgressBar,
    /// Labels stashed by the harness's `run_started`, claimed by the
    /// target's `observer_for`.
    ///
    /// Those two calls happen back to back with no `.await` between them
    /// (see `knowledge_eval::modes::run`), and the whole eval runs on one
    /// task, so nothing can interleave and the queue is exact rather than
    /// merely likely.
    pending: Mutex<VecDeque<String>>,
}

impl BlockDisplay {
    /// `None` when stderr isn't a terminal — a piped eval prints its
    /// tables and its warnings and nothing else.
    pub fn new(total: usize) -> Option<Self> {
        if !io::stderr().is_terminal() {
            return None;
        }
        let multi = MultiProgress::new();
        let summary = multi.add(ProgressBar::new(total as u64));
        summary.set_style(
            ProgressStyle::with_template("  {bar:24} {pos}/{len} {wide_msg}")
                .expect("static template")
                .progress_chars("█▉░"),
        );
        Some(Self { multi, summary, pending: Mutex::new(VecDeque::new()) })
    }

    /// Records the label the next block should carry.
    pub fn expect_run(&self, label: String) {
        self.pending.lock().expect("not poisoned").push_back(label);
    }

    pub fn set_summary(&self, done: usize, message: String) {
        self.summary.set_position(done as u64);
        self.summary.set_message(message);
    }

    /// Prints above the pinned blocks.
    pub fn note(&self, line: String) {
        let _ = self.multi.println(line);
    }

    /// A sink for the LLM client's retry notices.
    ///
    /// Owns a cloned `MultiProgress` rather than borrowing the display,
    /// because the notice comes from inside knowledge-agent, several
    /// frames below anything that could hold a reference to this. Cloning
    /// a `MultiProgress` shares the same underlying terminal state, so
    /// printing through it still can't land mid-redraw.
    pub fn notice_sink(&self) -> knowledge_agent::NoticeSink {
        let multi = self.multi.clone();
        std::sync::Arc::new(move |message: &str| {
            let _ = multi.println(format!("  {} {message}", style("!").yellow()));
        })
    }

    pub fn finish(&self) {
        self.summary.finish_and_clear();
    }
}

impl RunDisplay for BlockDisplay {
    fn observer_for(&self, case_id: &str) -> Box<dyn WalkObserver + '_> {
        let label = self
            .pending
            .lock()
            .expect("not poisoned")
            .pop_front()
            // A target that runs without the harness announcing it first
            // still gets a usable block rather than a panic.
            .unwrap_or_else(|| style(case_id).bold().to_string());
        Box::new(RunBlock::new(&self.multi, &self.summary, label))
    }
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
            Budget { max_rounds: 3, beam_width: 2, max_opens: 6, max_descents: 10, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None },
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
                    relevance: 0.9,
                    reach: 0.0,
                    score: 0.9,
                    why: String::new(),
                },
                Candidate {
                    cue: "n019".to_string(),
                    from: "n017".to_string(),
                    via: EdgeType::Related,
                    relevance: 0.1,
                    reach: 0.0,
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
