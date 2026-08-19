//! Watching an eval run, at the granularity the harness owns.
//!
//! This is deliberately a second, coarser layer than whatever the target
//! reports internally. A walk has its own `WalkObserver` reporting rounds
//! and opens, and the harness cannot see it — knowledge-eval doesn't depend
//! on knowledge-walk and never will. What the harness *does* know is that
//! it is on run 4 of 9, which is the number a person watching a
//! twenty-minute eval actually wants, and which no per-target observer can
//! report because no target knows how many runs the harness planned.
//!
//! Both layers are live at once during `eval run walk`: this one prints the
//! run counter, the walk's own observer draws the spinner underneath it.

/// How one run ended, for `run_finished`. The harness keeps going either
/// way — one case failing shouldn't discard the eight runs before it — so
/// the observer is the only place a failure is visible as it happens.
#[derive(Debug)]
pub enum RunOutcome<'a> {
    Ok { artifact_id: &'a str },
    Failed { error: &'a str },
}

/// Watches an eval as it runs. Every method no-ops by default, so an
/// implementation writes only what it cares about and tests watch with `()`.
///
/// `&self` throughout, matching `WalkObserver`: the harness holds one
/// observer across the whole run and calls it from inside its loop, so any
/// state a display needs lives behind interior mutability.
pub trait EvalObserver {
    /// About to start a run. `run_idx` is 0-based within the case; `total`
    /// is the total number of runs across every case in this invocation,
    /// and `overall` the 0-based position within it — the two numbers a
    /// progress line needs to say "4 of 9".
    fn run_started(&self, _case_id: &str, _run_idx: usize, _overall: usize, _total: usize) {}

    /// The run announced by `run_started` has finished, successfully or
    /// not. Always called if `run_started` was.
    fn run_finished(&self, _case_id: &str, _run_idx: usize, _outcome: &RunOutcome<'_>) {}

    /// Something the harness had to say that isn't tied to a single run —
    /// a config that differs from the label's existing rows, a trace that
    /// wouldn't load. Defaults to stderr so a harness with no observer
    /// still complains out loud.
    fn warn(&self, message: &str) {
        eprintln!("{message}");
    }
}

/// Watching nothing, which is what the modes do when no one asked for
/// progress — every default applies, including `warn`'s plain stderr.
impl EvalObserver for () {}
