//! Live reporting of a walk in progress.
//!
//! A walk is slow in exactly one way — it makes a handful of LLM calls, each
//! a few seconds — and until it returns, its `Notebook` says nothing about
//! what it's doing. The trace it builds already records every decision worth
//! showing; this is the hook that lets those decisions be *seen as they
//! happen* rather than only in the finished notebook.
//!
//! `walk()` stays free of any UI concern: it hands out events and phase
//! markers, and whoever's watching decides whether that becomes a spinner, a
//! log line, or nothing at all. Tests watch with `()`.

use knowledge_core::{Notebook, Question, TraceEvent};

/// What the walk is about to spend time on. Every variant is an LLM call —
/// they're the only steps slow enough that a person notices them — so a
/// `phase_start` without a matching `phase_done` is a call still in flight,
/// which is exactly the thing a spinner should be spinning for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Breaking the task into questions.
    Planning,
    /// Choosing which cues to start from.
    Anchoring,
    /// Reading one cue's context.
    Extracting { cue: String },
    /// Reading one source's verbatim text, after a `descend` was flagged.
    Examining { cue: String, ctx: usize, src: usize },
    /// Weighing the next round's candidates.
    Scoring { candidates: usize },
    /// Asking whether the walk has enough.
    CheckingDone,
}

impl Phase {
    /// A short present-tense description, for a progress line. Provided here
    /// rather than at the display layer so a new `Phase` variant can't ship
    /// without a way to render it.
    pub fn describe(&self) -> String {
        match self {
            Phase::Planning => "planning".to_string(),
            Phase::Anchoring => "choosing where to start".to_string(),
            Phase::Extracting { cue } => format!("reading {cue}"),
            Phase::Examining { cue, ctx, src } => format!("reading source {ctx}/{src} of {cue}"),
            Phase::Scoring { candidates } => format!("scoring {candidates} candidates"),
            Phase::CheckingDone => "checking whether that's enough".to_string(),
        }
    }
}

/// Watches a walk as it runs. Every method has a no-op default, so an
/// implementation only writes the ones it cares about.
///
/// All of these take `&self`: `walk()` holds one observer for the whole run
/// and calls it from inside its loop, so any state a display needs (a
/// spinner handle, the last round number it printed) lives behind interior
/// mutability rather than being threaded back out.
pub trait WalkObserver {
    /// The task has been broken into questions. Reported on its own rather
    /// than as a `TraceEvent` because planning happens before there's a
    /// `Notebook` to record into.
    fn planned(&self, _questions: &[Question]) {}

    /// A judge call is starting.
    fn phase_start(&self, _phase: &Phase) {}

    /// The judge call `phase_start` announced has returned — successfully or
    /// not. Always called if `phase_start` was, so a spinner can't be left
    /// spinning on a failed call.
    fn phase_done(&self, _phase: &Phase) {}

    /// An event was just appended to the trace. `nb` is the notebook as it
    /// stands *including* this event, so a display can read `spent`/`budget`
    /// off it and show consumption as it goes — which is what makes a walk
    /// that ends on `DoneReason::Budget` legible while it's still running,
    /// instead of a surprise at the end.
    fn recorded(&self, _event: &TraceEvent, _nb: &Notebook) {}

    /// Something the walk had to discard, or a failure it chose to survive.
    /// Defaults to stderr so a walk with no observer still complains out
    /// loud; a display implements it to keep the message from landing in the
    /// middle of a progress line it's redrawing.
    fn warn(&self, message: &str) {
        eprintln!("{message}");
    }
}

/// Watching nothing, which is what `walk()` does when no one asked for
/// progress — every default applies, including `warn`'s plain stderr.
impl WalkObserver for () {}

/// Forwards through a reference, so a `&dyn WalkObserver` can be handed to
/// `walk_with` — which is generic over `O: WalkObserver` and would
/// otherwise reject it, since `&dyn Trait` doesn't implement `Trait` on its
/// own.
///
/// The caller that needs this is `crate::eval`: the eval target is
/// constructed once and reused across every run, and whether it's watching
/// through a `WalkProgress` or through `()` is the CLI's decision made at
/// runtime. Making the target generic over the observer instead would push
/// that choice into its type, and duplicate the whole eval call site in the
/// CLI once per arm.
impl<T: WalkObserver + ?Sized> WalkObserver for &T {
    fn planned(&self, questions: &[Question]) {
        (**self).planned(questions)
    }
    fn phase_start(&self, phase: &Phase) {
        (**self).phase_start(phase)
    }
    fn phase_done(&self, phase: &Phase) {
        (**self).phase_done(phase)
    }
    fn recorded(&self, event: &TraceEvent, nb: &Notebook) {
        (**self).recorded(event, nb)
    }
    fn warn(&self, message: &str) {
        (**self).warn(message)
    }
}
