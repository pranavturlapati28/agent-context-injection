//! The one place ANSI styling is applied.
//!
//! `knowledge_core::render` emits plain Markdown because its output has two
//! audiences — this terminal and the LLM (`cue_index` and `context` are fed
//! straight into prompts). Styling therefore can't live there; it lives here,
//! behind a terminal check, so a pipe or a prompt never sees an escape code.
//!
//! When stdout isn't a terminal we print the Markdown unchanged, which makes
//! `knowledge show-cue n042 > notes.md` produce a real Markdown file rather
//! than escape-littered text.

use std::io::{self, IsTerminal, Write};
use std::sync::OnceLock;

use knowledge_core::render::{Layout, NARROW_BELOW};
use terminal_size::{Width, terminal_size_of};
use termimad::MadSkin;
use termimad::crossterm::style::Color;

/// Built once: constructing a skin parses colour definitions, and every
/// command prints at least once.
fn skin() -> &'static MadSkin {
    static SKIN: OnceLock<MadSkin> = OnceLock::new();
    SKIN.get_or_init(|| {
        // `default_dark` rather than `default`: the default skin assumes a
        // light background and renders mid-greys that wash out on the dark
        // terminals this is normally run in.
        let mut skin = MadSkin::default_dark();
        // Cue ids and `ctx/src` refs are the things you retype into the next
        // command, so inline code is the one element given a real colour.
        skin.inline_code.set_fg(Color::AnsiValue(75));
        skin.headers[0].set_fg(Color::AnsiValue(75));
        skin.headers[1].set_fg(Color::AnsiValue(75));
        skin.headers[2].set_fg(Color::AnsiValue(110));
        skin.bold.set_fg(Color::AnsiValue(223));
        skin.italic.set_fg(Color::AnsiValue(245));
        skin.quote_mark.set_fg(Color::AnsiValue(72));
        skin
    })
}

/// Long claim text is the bulk of what the cue, context and notebook views
/// print, and full-bleed lines on a wide terminal are hard to track back to
/// the next line's start.
///
/// **Prose only.** A grid has the opposite need: 131 columns of aligned
/// numbers stay legible in a way 131 columns of prose do not, and capping a
/// comparison view is what forces it into a list — which defeats the one
/// view whose entire purpose is showing two things side by side. Grid
/// callers use `terminal_width` instead, and it costs them nothing: termimad
/// sizes a table to its own content and never stretches it to fill the
/// width it's handed, so a wide terminal simply stops being a constraint.
const PROSE_MAX_WIDTH: u16 = 100;

/// The narrowest terminal worth trying to render into. Below this, wrapping
/// is doing more harm than the layout is worth, and `Layout::List` has
/// already taken over anyway.
const MIN_WIDTH: u16 = 40;

/// Columns to render into. termimad's `term_text` would consult the terminal
/// itself, but it treats a failed query as "don't wrap" — under a pty that
/// reports no size that produces single 150-column lines running off the
/// screen. Asking here lets an unknown size fall back to a sane 80 instead.
///
/// `terminal_size` rather than crossterm's `terminal::size()` (which is in
/// the tree anyway, via termimad) for two reasons:
///
/// * crossterm queries `/dev/tty`, the *controlling* terminal. The fd we
///   actually write to is stdout — the same one `print` below tests with
///   `is_terminal` — and `terminal_size_of` asks about exactly that, so the
///   width can't describe a different terminal than the one being written to.
/// * when the ioctl fails, crossterm falls back to spawning `tput` twice.
///   That measured ~6ms against ~27µs here, on every single command, to
///   arrive at the same answer.
///
/// `COLUMNS` still wins when set, both by convention and because it's the
/// only recourse on a pty that reports no size at all.
fn terminal_width() -> usize {
    let cols = std::env::var("COLUMNS")
        .ok()
        .and_then(|c| c.trim().parse::<u16>().ok())
        .or_else(|| terminal_size_of(io::stdout()).map(|(Width(w), _)| w))
        .filter(|c| *c > 0)
        .unwrap_or(80);
    cols.max(MIN_WIDTH) as usize
}

/// `terminal_width`, capped for readability — see `PROSE_MAX_WIDTH`.
fn prose_width() -> usize {
    terminal_width().min(PROSE_MAX_WIDTH as usize)
}

/// Which layout the fixed-field sections should use for the terminal we're
/// actually printing to. Tables read far better when there's room, but below
/// roughly 72 columns termimad starts breaking words mid-token to make the
/// columns fit (`supersedes` becomes `superse` / `des`), so a narrow terminal
/// gets lists instead.
///
/// Only the CLI calls this. Prompt-facing renders pin `Layout::Table`, so
/// what the model sees never depends on the size of someone's window.
pub fn layout() -> Layout {
    if prose_width() < NARROW_BELOW { Layout::List } else { Layout::Table }
}

/// `layout()` for a view that knows its own width.
///
/// `NARROW_BELOW` is a single constant because the views it was measured
/// for have a fixed column set. A view whose columns are decided at runtime
/// — an eval table, whose columns come from the target being evaluated —
/// can be wider than any constant anticipates, and `compare` widens every
/// cell again by folding two labels and a delta into it. Asking the table
/// how much room it needs is the same judgment, made against the right
/// number.
pub fn layout_for(natural_width: usize) -> Layout {
    if natural_width > terminal_width() { Layout::List } else { Layout::Table }
}

/// Prints a Markdown string from `knowledge_core::render`, styled if stdout
/// is a terminal and verbatim if it isn't.
///
/// Wraps at `PROSE_MAX_WIDTH`. For grid output — where the cap is the wrong
/// instinct — use `print_grid`.
pub fn print(markdown: &str) {
    print_at(markdown, prose_width());
}

/// `print` for views that are columns rather than prose, wrapping at the
/// terminal's real width instead of the prose cap.
///
/// Paired with `layout_for`: that decides whether the grid fits at all,
/// this gives the renderer the same width that decision was made against.
/// Measuring against one width and rendering at another is how a view ends
/// up choosing columns and then breaking words inside them.
pub fn print_grid(markdown: &str) {
    print_at(markdown, terminal_width());
}

fn print_at(markdown: &str, width: usize) {
    let mut out = io::stdout();
    if out.is_terminal() {
        let _ = write!(out, "{}", skin().text(markdown, Some(width)));
        let _ = writeln!(out);
    } else {
        // Piped or redirected: emit the Markdown untouched, so
        // `knowledge show-cue n042 > notes.md` is a usable file.
        let _ = write!(out, "{markdown}");
    }
}
