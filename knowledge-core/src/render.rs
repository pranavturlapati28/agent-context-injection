//! Markdown renderers for every human- and model-facing view of the store.
//!
//! Everything here emits **Markdown**, deliberately, because these strings
//! have two audiences that want the same thing:
//!
//! * the terminal, where `knowledge-cli`'s `display` module runs the output
//!   through termimad for styling and width-aware wrapping;
//! * the LLM, which gets `cue_index` and `context` verbatim as prompt
//!   context (see `knowledge-walk`'s walk loop and the edge-proposal
//!   classifier).
//!
//! Two rules follow from that and are load-bearing:
//!
//! 1. **Never emit ANSI escapes here.** Styling belongs to the CLI's display
//!    layer, which knows whether stdout is a terminal. Colour codes baked in
//!    at this level would end up inside prompts.
//! 2. **Never hard-wrap.** A list item or paragraph is one logical line, however
//!    long. termimad re-wraps to the real terminal width, and a model does not
//!    benefit from 70-column breaks. This is also why there is no `wrap` helper
//!    any more — the old one hard-wrapped at a fixed 70 columns, which fought
//!    the renderer downstream and mis-indented every continuation line.
//!
//! One termimad constraint shapes the markup: a list item must be a **single
//! logical line**. Continuation lines written into a list item lose their
//! indent and wrap back to column zero. Sub-lists nest with **two** spaces —
//! four spaces is parsed as an indented code block instead.

use std::collections::{HashMap, HashSet};

use unicode_width::UnicodeWidthStr;

use crate::context::{Confidence, Context, Source, SourceRole};
use crate::cue::{Cue, Kind, Status, Validity};
use crate::edge::EdgeType;
use crate::knowledge::Neighbor;
use crate::{DoneReason, Entry, Notebook, Origin, SkipStage, TraceEvent, TracedEvent};

/// Display columns, not chars — a claim of CJK text truncates at half the
/// character count because each of those characters occupies two columns.
const CLAIM_TRUNCATE: usize = 60;

pub struct CueIndexOptions {
    pub include_superseded: bool,
    /// If Some, only rows whose kind is in this list are shown. Edge
    /// resolution is unaffected — a filtered-out target still renders its
    /// real claim, since it's still present in the `cues` slice passed in.
    pub kinds: Option<Vec<Kind>>,
    /// Same as `kinds`, filtered on status instead.
    pub statuses: Option<Vec<Status>>,
    /// If Some, only cues with these ids are listed.
    ///
    /// Same contract as `kinds`, and for the same reason it matters here:
    /// the caller passes the **whole store** and narrows through this,
    /// rather than passing a pre-filtered slice. Edge targets resolve
    /// against `cues`, so a shortlist handed in as the slice renders every
    /// edge leaving it as `(?)` — which on a large store is nearly all of
    /// them, since a 25-cue shortlist of 400 catches about 6% of its own
    /// edge targets.
    pub only: Option<HashSet<String>>,
}

impl Default for CueIndexOptions {
    fn default() -> Self {
        CueIndexOptions { include_superseded: false, kinds: None, statuses: None, only: None }
    }
}

fn kind_label(k: Kind) -> &'static str {
    match k {
        Kind::Decision => "decision",
        Kind::Incident => "incident",
        Kind::OpenIssue => "open-issue",
        Kind::Fix => "fix",
        Kind::Invariant => "invariant",
        Kind::Observation => "observation",
    }
}

/// Always lowercase, for counts and the "(superseded)" edge annotation.
fn status_word(s: Status) -> &'static str {
    match s {
        Status::Active => "active",
        Status::Open => "open",
        Status::Resolved => "resolved",
        Status::Superseded => "superseded",
    }
}

/// Statuses that mean "read this differently" are bolded so they carry in a
/// wall of rows; the unremarkable ones stay plain so the bold means something.
fn status_md(s: Status) -> String {
    match s {
        Status::Active => "active".to_string(),
        other => format!("**{}**", status_word(other)),
    }
}

fn role_label(r: SourceRole) -> &'static str {
    match r {
        SourceRole::DecisionRecord => "decision-record",
        SourceRole::Discussion => "discussion",
        SourceRole::Measurement => "measurement",
        SourceRole::Code => "code",
        SourceRole::External => "external",
    }
}

fn confidence_label(c: Confidence) -> &'static str {
    match c {
        Confidence::High => "high",
        Confidence::Medium => "medium",
        Confidence::Low => "low",
    }
}

fn date_range(valid: &Validity) -> String {
    match valid {
        Validity::Timeless => "timeless".to_string(),
        Validity::Window { start, end } => {
            let end_str =
                end.map(|e| e.format("%Y-%m-%d").to_string()).unwrap_or_else(|| "now".to_string());
            format!("{} → {}", start.format("%Y-%m-%d"), end_str)
        }
    }
}

/// Best-effort recency for sorting: window start, or None for timeless
/// (sorted after everything with a real date).
fn sort_key(c: &Cue) -> Option<chrono::DateTime<chrono::Utc>> {
    match &c.valid {
        Validity::Window { start, .. } => Some(*start),
        Validity::Timeless => None,
    }
}

/// Truncates to `max_cols` *display columns*. Counting chars instead would
/// let two columns of CJK or an emoji overflow a budget sized for the
/// terminal, which is what the previous char-based version did.
fn truncate(s: &str, max_cols: usize) -> String {
    if s.width() <= max_cols {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in s.chars() {
        let w = ch.to_string().width();
        if used + w > max_cols.saturating_sub(1) {
            break;
        }
        out.push(ch);
        used += w;
    }
    format!("{out}…")
}

/// Collapses a string to one line so it can sit in a Markdown table cell or a
/// single-line list item. Embedded newlines would otherwise break the row.
/// Collapses all whitespace, including newlines, to single spaces.
///
/// Not cosmetic. A termimad list item must be a single logical line (see
/// this module's header): a literal newline inside one makes the
/// continuation lose its indent and wrap back to column zero, taking the
/// list structure with it. Anything interpolating free text — a claim, a
/// proposition — into list markup has to go through this first.
pub fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Escapes the pipes in a table cell so a claim containing `|` can't forge
/// extra columns.
fn cell(s: &str) -> String {
    one_line(s).replace('|', "\\|")
}

/// Rough chars-per-token estimate for the "~N tok" hint. Not a real tokenizer.
fn approx_tokens(text: &str) -> usize {
    ((text.chars().count() as f64 / 4.0).ceil() as usize).max(1)
}

/// A listing of cues, newest-first by validity window start (timeless cues
/// sort last). Superseded cues are hidden unless `include_superseded`.
///
/// Each cue is one top-level bullet — a single logical line, per the
/// list-item rule above — with its edges as a nested sub-list. Edge targets
/// are resolved against `cues` itself: a target present there shows its claim
/// (truncated) unless it's superseded, in which case only the `(superseded)`
/// marker is shown; a target absent from the slice (deleted, or simply not
/// included in this batch) shows `(?)`.
pub fn cue_index(cues: &[Cue], opts: &CueIndexOptions) -> String {
    let by_id: HashMap<&str, &Cue> = cues.iter().map(|c| (c.id.as_str(), c)).collect();

    let mut visible: Vec<&Cue> = cues
        .iter()
        .filter(|c| opts.include_superseded || c.status != Status::Superseded)
        .filter(|c| opts.kinds.as_ref().is_none_or(|ks| ks.contains(&c.kind)))
        .filter(|c| opts.statuses.as_ref().is_none_or(|ss| ss.contains(&c.status)))
        .filter(|c| opts.only.as_ref().is_none_or(|ids| ids.contains(&c.id)))
        .collect();

    visible.sort_by(|a, b| match (sort_key(a), sort_key(b)) {
        (Some(x), Some(y)) => y.cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.id.cmp(&b.id),
    });

    let mut counts: HashMap<Status, usize> = HashMap::new();
    for c in &visible {
        *counts.entry(c.status).or_insert(0) += 1;
    }
    let hidden = if opts.include_superseded {
        0
    } else {
        cues.iter().filter(|c| c.status == Status::Superseded).count()
    };

    let mut segments: Vec<String> = Vec::new();
    for s in [Status::Active, Status::Open, Status::Resolved, Status::Superseded] {
        if let Some(n) = counts.get(&s) {
            segments.push(format!("{n} {}", status_word(s)));
        }
    }
    if hidden > 0 {
        segments.push(format!("{hidden} superseded hidden"));
    }
    let header = if segments.is_empty() {
        "## Cues — 0 active".to_string()
    } else {
        format!("## Cues — *{}*", segments.join(" · "))
    };

    let mut out = vec![header, String::new()];

    if visible.is_empty() {
        out.push("*nothing to show*".to_string());
        return finish(out);
    }

    for cue in visible {
        out.push(format!(
            "* `{}` **{}** · {} · *{}* — {}",
            cue.id,
            kind_label(cue.kind),
            status_md(cue.status),
            date_range(&cue.valid),
            one_line(&cue.claim),
        ));

        let mut edge_types: Vec<&EdgeType> = cue.edges.keys().collect();
        edge_types.sort_by_key(|t| t.label());
        for ty in edge_types {
            for target_id in &cue.edges[ty] {
                // Two spaces: four would be parsed as an indented code block.
                let line = match by_id.get(target_id.as_str()) {
                    Some(target) if target.status == Status::Superseded => format!(
                        "  * → *{}* `{target_id}` (superseded)",
                        ty.label()
                    ),
                    Some(target) => format!(
                        "  * → *{}* `{target_id}` — {}",
                        ty.label(),
                        truncate(&one_line(&target.claim), CLAIM_TRUNCATE)
                    ),
                    None => format!("  * → *{}* `{target_id}` (?)", ty.label()),
                };
                out.push(line);
            }
        }
        out.push(String::new());
    }

    finish(out)
}

/// How the fixed-field sections (edges, sources) are laid out.
///
/// A caller-supplied choice rather than something inferred here, for two
/// reasons: this module does no I/O and can't see a terminal, and — more
/// importantly — `context` output goes into LLM prompts, which must not
/// change shape because someone resized their window. Prompt call sites pass
/// `Table` unconditionally; only the CLI varies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layout {
    /// Aligned columns. Much easier to scan, but a renderer given less room
    /// than the content needs will break words mid-token to make columns fit.
    #[default]
    Table,
    /// One item per line, wrapping as prose. Survives any width.
    List,
}

/// Roughly the width below which `Table` starts breaking words in these
/// views; measured against the longest fixed field (`superseded_by`, 13
/// columns) plus the id, status and a usable claim column.
pub const NARROW_BELOW: usize = 72;

/// Renders the neighbour rows shared by `context` and `neighbors`. In `Table`
/// form this replaces the old hand-padded `{:<14}` column, which measured
/// chars rather than display columns and so skewed on any non-ASCII claim.
fn edge_rows(ns: &[Neighbor], layout: Layout) -> Vec<String> {
    if layout == Layout::List {
        // One logical line per item, so it wraps under a hanging indent
        // instead of being forced into a column that can't fit it.
        return ns
            .iter()
            .map(|n| {
                format!(
                    "* *{}* `{}` [{}] — {}",
                    n.ty.label(),
                    n.id,
                    status_md(n.status),
                    one_line(&n.claim)
                )
            })
            .collect();
    }

    let mut out = vec![
        "|:-|:-|:-|:-|".to_string(),
        "|**edge**|**cue**|**status**|**claim**|".to_string(),
        "|-|-|-|-|".to_string(),
    ];
    for n in ns {
        out.push(format!(
            "|*{}*|`{}`|{}|{}|",
            n.ty.label(),
            n.id,
            status_md(n.status),
            cell(&n.claim)
        ));
    }
    out.push("|-|-|-|-|".to_string());
    out
}

/// Full view of one cue: header, confidence/constraints from its first
/// attached context, all propositions and sources across every attached
/// context (numbered globally, tagged `ctx_idx/src_idx`), and its edges.
/// `edges` should come from `Knowledge::neighbors(id, None)` — this function
/// does no I/O and doesn't resolve targets itself.
pub fn context(cue: &Cue, ctxs: &[Context], edges: &[Neighbor], layout: Layout) -> String {
    let mut out = vec![
        format!(
            "## `{}` · {} · {} · *{}*",
            cue.id,
            kind_label(cue.kind),
            status_md(cue.status),
            date_range(&cue.valid)
        ),
        String::new(),
        format!("> {}", one_line(&cue.claim)),
        String::new(),
    ];

    if let Some(primary) = ctxs.first() {
        out.push(format!("**confidence:** {}", confidence_label(primary.meta.confidence)));
        out.push(String::new());
        if !primary.meta.constraints.is_empty() {
            out.push("**constraints:**".to_string());
            out.push(String::new());
            for c in &primary.meta.constraints {
                out.push(format!("* {}", one_line(c)));
            }
            out.push(String::new());
        }
    }

    if ctxs.is_empty() {
        out.push("*no context attached*".to_string());
        out.push(String::new());
    } else {
        out.push("### Propositions".to_string());
        out.push(String::new());
        let mut n = 0usize;
        for (ctx_idx, ctx) in ctxs.iter().enumerate() {
            for prop in &ctx.propositions {
                n += 1;
                let marker = if prop.current {
                    format!("*[{}]*", ctx.meta.written_at.format("%Y-%m-%d"))
                } else {
                    "**[STALE]**".to_string()
                };
                // One logical line: marker, body and citation together, so
                // termimad keeps the whole item under one hanging indent.
                out.push(format!(
                    "{n}. {marker} {} — `{ctx_idx}/{}`",
                    one_line(&prop.text),
                    prop.src
                ));
            }
        }
        if n == 0 {
            out.push("*none*".to_string());
        }
        out.push(String::new());

        out.push("### Sources".to_string());
        out.push(String::new());
        if layout == Layout::Table {
            out.push("|:-|:-|:-|".to_string());
            out.push("|**ref**|**origin**|**detail**|".to_string());
            out.push("|-|-|-|".to_string());
        }
        for (ctx_idx, ctx) in ctxs.iter().enumerate() {
            for (src_idx, src) in ctx.ground_truth.iter().enumerate() {
                let mut meta = vec![role_label(src.role).to_string()];
                if let Some(author) = &src.author {
                    meta.push(format!("@{author}"));
                }
                meta.push(src.date.format("%Y-%m-%d").to_string());
                meta.push(format!("~{} tok", approx_tokens(&src.text)));
                out.push(match layout {
                    Layout::Table => format!(
                        "|`{ctx_idx}/{src_idx}`|{}|{}|",
                        cell(&src.origin),
                        cell(&meta.join(" · "))
                    ),
                    Layout::List => format!(
                        "* `{ctx_idx}/{src_idx}` {} — *{}*",
                        one_line(&src.origin),
                        meta.join(" · ")
                    ),
                });
            }
        }
        if layout == Layout::Table {
            out.push("|-|-|-|".to_string());
        }
        out.push(String::new());
        out.push(format!("*full text:* `get_source {} <ctx/idx>`", cue.id));
        out.push(String::new());
    }

    out.push("### Edges".to_string());
    out.push(String::new());
    if edges.is_empty() {
        out.push("*none*".to_string());
    } else {
        out.extend(edge_rows(edges, layout));
    }

    finish(out)
}

/// The cues `id` points at, optionally restricted to one edge type.
/// `ns` should come from the matching `Knowledge::neighbors(id, ty)` call.
pub fn neighbors(id: &str, ty: Option<EdgeType>, ns: &[Neighbor], layout: Layout) -> String {
    let header = match ty {
        Some(t) => format!("## Neighbors of `{id}` — *{}*", t.label()),
        None => format!("## Neighbors of `{id}`"),
    };
    let mut out = vec![header, String::new()];
    if ns.is_empty() {
        out.push("*none*".to_string());
    } else {
        out.extend(edge_rows(ns, layout));
    }
    finish(out)
}

/// A single Source's full text, addressed the same way `get_source` is.
/// The body is a blockquote: termimad gives every wrapped line of one a
/// gutter bar, so a long source stays visually distinct from the metadata
/// above it without any manual indenting.
pub fn source(id: &str, ctx_idx: usize, src_idx: usize, src: &Source) -> String {
    let mut meta = vec![src.origin.clone()];
    if let Some(author) = &src.author {
        meta.push(format!("@{author}"));
    }
    meta.push(src.date.format("%Y-%m-%d").to_string());
    meta.push(role_label(src.role).to_string());

    let mut out = vec![
        format!("## Source `{id}` · `{ctx_idx}/{src_idx}`"),
        String::new(),
        format!("*{}*", meta.join(" · ")),
        String::new(),
    ];
    // Blank lines inside the text would terminate the quote, so every line
    // gets its own marker and empties become bare markers.
    for line in src.text.lines() {
        out.push(format!("> {line}"));
    }
    finish(out)
}

/// Resolves an entry's citation to the Source it ultimately traces back to.
/// Proposition entries chase through the proposition's own `src` into
/// ground_truth; GroundTruth entries index ground_truth directly.
fn resolve_source<'a>(
    contexts: &'a HashMap<String, Vec<Context>>,
    cue_id: &str,
    origin: &Origin,
) -> Option<&'a Source> {
    let ctxs = contexts.get(cue_id)?;
    match *origin {
        Origin::GroundTruth { ctx, src } => ctxs.get(ctx)?.ground_truth.get(src),
        Origin::Proposition { ctx, src } => {
            let context = ctxs.get(ctx)?;
            let prop = context.propositions.get(src)?;
            context.ground_truth.get(prop.src)
        }
    }
}

fn citation(source: &Source) -> String {
    match &source.author {
        Some(author) => format!("{} @{author}", source.origin),
        None => source.origin.clone(),
    }
}

/// One notebook entry: a single-line bullet carrying the finding and its
/// citation, optionally followed by the verbatim source as a top-level
/// blockquote. The quote deliberately sits outside the list item — nesting a
/// quote inside a bullet loses the gutter bar and the indent.
fn render_entry(entry: &Entry, contexts: &HashMap<String, Vec<Context>>) -> Vec<String> {
    let mut out = Vec::new();
    // Leading, matching the propositions list in `context` — a staleness
    // marker at the end of a wrapped paragraph is easy to read past.
    let stale = if entry.stale { "**[STALE]** " } else { "" };

    match resolve_source(contexts, &entry.cue_id, &entry.from) {
        Some(source) => {
            out.push(format!(
                "* {stale}{} — `{}` · *{}*",
                one_line(&entry.text),
                entry.cue_id,
                citation(source)
            ));
            if matches!(entry.from, Origin::GroundTruth { .. }) {
                out.push(String::new());
                out.push(format!("> {}", one_line(&source.text)));
                out.push(String::new());
            }
        }
        None => {
            out.push(format!("* {stale}{} — `{}`", one_line(&entry.text), entry.cue_id));
        }
    }
    out
}

fn skip_stage_label(s: SkipStage) -> &'static str {
    match s {
        SkipStage::Index => "index",
        SkipStage::Frontier => "frontier",
    }
}

/// The walk trace as a two-column table. This replaces a stack of
/// hand-padded `label:   value` lines whose widths had drifted out of
/// agreement (`descended:` was a column wider than every other label), and
/// it lets long rows wrap inside their cell instead of running off the edge.
/// Every scoring round, one candidate per line, with the judge's own
/// reason for the score.
///
/// Separate from the trace table because that table gives each kind of
/// event a single cell, and a reason per candidate per round does not fit
/// on one line — which is exactly the shape that makes a losing score
/// unexplainable after the fact. Returns nothing when no round was scored,
/// so a walk that ended before scoring doesn't grow an empty heading.
fn render_scoring(trace: &[TracedEvent]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();

    for te in trace {
        let TraceEvent::Scored { round, offered, candidates, taken } = &te.event else {
            continue;
        };
        if candidates.is_empty() && *offered == 0 {
            continue;
        }
        out.push(format!("### Round {round}"));
        out.push(String::new());
        // The case this section used to skip, and the one most worth
        // reading: candidates were shown and the judge scored none of
        // them, so there is no reason to print against any of them. Saying
        // so beats the section quietly disappearing.
        if candidates.is_empty() {
            out.push(format!(
                "*{offered} offered, none scored — the judge's answer named no candidate it was shown*"
            ));
            out.push(String::new());
            continue;
        }
        if candidates.len() < *offered {
            out.push(format!(
                "*{} of {offered} offered were scored; the rest went unjudged*",
                candidates.len()
            ));
            out.push(String::new());
        }
        for c in candidates {
            let followed = taken.contains(&c.cue);
            // The candidate is written the way the scorer was shown it —
            // `from --edge--> cue` — so a reason can be read against the
            // listing that produced it without translating between shapes.
            let mut line = format!(
                "* {} `{}` —*{}*→ `{}` **{:.2}**",
                if followed { "✓" } else { "·" },
                c.from,
                c.via.label(),
                c.cue,
                c.score,
            );
            // The two halves behind the score, when there are any. A 0.45
            // that was 0.25 relevance lifted by its neighbours and a 0.45
            // that was a genuinely middling cue call for opposite fixes,
            // and the combined number alone can't tell them apart.
            // Omitted on traces written before the scorer was split, where
            // both default to 0.0 and printing them would invent a
            // judgment that was never made.
            if c.relevance > 0.0 || c.reach > 0.0 {
                line.push_str(&format!(" *(rel {:.2} · reach {:.2})*", c.relevance, c.reach));
            }
            if !c.why.is_empty() {
                line.push_str(&format!(" — {}", one_line(&c.why)));
            }
            out.push(line);
        }
        out.push(String::new());
    }

    if out.is_empty() {
        return out;
    }
    let mut headed = vec!["## Scoring".to_string(), String::new()];
    headed.extend(out);
    headed
}

fn render_trace(trace: &[TracedEvent]) -> Vec<String> {
    let mut rows: Vec<(&str, String)> = Vec::new();

    let anchored: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::Anchored { cues, considered, .. } => {
                Some(format!("{} (of {considered})", cues.join(", ")))
            }
            _ => None,
        })
        .collect();
    if !anchored.is_empty() {
        rows.push(("anchored", anchored.join("; ")));
    }

    let scored: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::Scored { round, offered, candidates, taken } => {
                // Scores only. Every round's candidates share one table
                // cell here, so the reasons would arrive as a single
                // unreadable line — they get their own section instead
                // (`render_scoring`), one candidate per line.
                let cands = candidates
                    .iter()
                    .map(|c| {
                        let mark = if taken.contains(&c.cue) { "✓" } else { "" };
                        format!("{}({:.2}){mark}", c.cue, c.score)
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                // Otherwise a round the judge never engaged with renders as
                // a bare "r1" — the same as a round with no candidates.
                let note = if candidates.len() < *offered {
                    format!("[{} of {offered} offered scored]", candidates.len())
                } else {
                    String::new()
                };
                Some(format!("r{round} {cands}{note}").trim().to_string())
            }
            _ => None,
        })
        .collect();
    if !scored.is_empty() {
        rows.push(("scored", scored.join(" | ")));
    }

    let held: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::HeldOpen { question_idx, why } => Some(format!("Q{question_idx}: {why}")),
            _ => None,
        })
        .collect();
    if !held.is_empty() {
        rows.push(("held open", held.join("; ")));
    }

    let opened: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::Opened { cue, kept, .. } => Some(format!("{cue} ({kept} kept)")),
            _ => None,
        })
        .collect();
    if !opened.is_empty() {
        rows.push(("opened", opened.join(" → ")));
    }

    let skipped: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::Skipped { cue, why, stage } => {
                Some(format!("{cue} ({why}, {})", skip_stage_label(*stage)))
            }
            _ => None,
        })
        .collect();
    if !skipped.is_empty() {
        rows.push(("skipped", skipped.join(", ")));
    }

    let descended: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::Descended { cue, ctx, src, .. } => Some(format!("{cue} · {ctx}/{src}")),
            _ => None,
        })
        .collect();
    if !descended.is_empty() {
        rows.push(("descended", descended.join("; ")));
    }

    let noticed: Vec<String> = trace
        .iter()
        .filter_map(|te| match &te.event {
            TraceEvent::MissingEdge { a, b, why } => {
                Some(format!("{a} and {b} may be related — {why}"))
            }
            _ => None,
        })
        .collect();
    if !noticed.is_empty() {
        rows.push(("noticed", noticed.join("; ")));
    }

    let opened_count =
        trace.iter().filter(|te| matches!(te.event, TraceEvent::Opened { .. })).count();
    let descended_count =
        trace.iter().filter(|te| matches!(te.event, TraceEvent::Descended { .. })).count();
    if let Some(TraceEvent::Done { reason }) =
        trace.iter().map(|te| &te.event).find(|e| matches!(e, TraceEvent::Done { .. }))
    {
        let reason_text = match reason {
            DoneReason::Answered => "all questions answered",
            DoneReason::NoGain => "no further gain expected",
            DoneReason::Budget => "budget exhausted",
        };
        let cue_word = if opened_count == 1 { "cue" } else { "cues" };
        let descent_word = if descended_count == 1 { "descent" } else { "descents" };
        rows.push((
            "done",
            format!(
                "{reason_text} · {opened_count} {cue_word} opened · {descended_count} {descent_word}"
            ),
        ));
    }

    if rows.is_empty() {
        return vec!["*no trace recorded*".to_string()];
    }

    let mut out = vec!["|:-|:-|".to_string()];
    for (label, value) in rows {
        out.push(format!("|**{label}**|{}|", cell(&value)));
    }
    out.push("|-|-|".to_string());
    out
}

/// Renders a Notebook: one section per question (its entries, in the order
/// recorded), then a Trace table summarizing the walk that produced it. Pure
/// — no I/O. `contexts` should hold every attached context for every cue any
/// entry cites, keyed by cue id, so citations can resolve to a real Source
/// instead of showing raw ctx/src indices.
pub fn notebook(nb: &Notebook, contexts: &HashMap<String, Vec<Context>>) -> String {
    let answered = nb.questions.iter().filter(|q| q.answered).count();
    let mut out = vec![
        format!("# Notebook — {}", one_line(&nb.task)),
        String::new(),
        format!("*{answered} of {} questions answered*", nb.questions.len()),
        String::new(),
    ];

    for (i, question) in nb.questions.iter().enumerate() {
        let mark = if question.answered { " ✓" } else { " *(open)*" };
        out.push(format!("## Q{}. {}{}", i + 1, one_line(&question.text), mark));
        out.push(String::new());

        let mut any = false;
        for entry in nb.entries.iter().filter(|e| e.question_idx == i) {
            out.extend(render_entry(entry, contexts));
            any = true;
        }
        if !any {
            out.push("*nothing found*".to_string());
        }
        out.push(String::new());
    }

    out.push("---".to_string());
    out.push(String::new());
    out.push("## Trace".to_string());
    out.push(String::new());
    out.extend(render_trace(&nb.trace));

    let scoring = render_scoring(&nb.trace);
    if !scoring.is_empty() {
        out.push(String::new());
        out.extend(scoring);
    }

    finish(out)
}

/// Every renderer ends the same way: joined, trailing blank lines trimmed,
/// exactly one newline at the end.
/// A compact sample of what a store actually contains: the kind
/// distribution plus a handful of real claims. Exists for prompts that run
/// *before* anything's been read — `plan` in particular, which otherwise
/// invents questions for a domain it's only guessing at (a store of
/// codebase decisions and a marketing dashboard get the same five questions
/// if all the model has is the task string).
///
/// Examples are drawn round-robin across kinds rather than off the top of
/// the list, so one dominant kind can't crowd the others out of the sample.
pub fn store_sample(cues: &[Cue], max_examples: usize) -> String {
    let mut out = vec![format!("## Store sample — {} cues", cues.len()), String::new()];

    if cues.is_empty() {
        out.push("*the store is empty*".to_string());
        return finish(out);
    }

    // Fixed kind order, not HashMap order — this text goes into a prompt,
    // and a sample that reshuffles between runs makes traces from the same
    // store look like they came from different ones.
    const KINDS: [Kind; 6] = [
        Kind::Decision,
        Kind::Incident,
        Kind::OpenIssue,
        Kind::Fix,
        Kind::Invariant,
        Kind::Observation,
    ];

    let mut buckets: Vec<Vec<&Cue>> = vec![Vec::new(); KINDS.len()];
    for cue in cues {
        let slot = KINDS.iter().position(|k| *k == cue.kind).expect("every Kind is in KINDS");
        buckets[slot].push(cue);
    }
    // `list_cues` returns whatever order `read_dir` gives, which is neither
    // stable across machines nor meaningful. Sort each bucket the way
    // `cue_index` sorts — newest first, timeless last, id to break ties —
    // so the same store always samples the same claims, and the ones it
    // shows describe what the store currently says rather than whichever
    // files the filesystem happened to hand back first.
    for bucket in &mut buckets {
        bucket.sort_by(|a, b| match (sort_key(a), sort_key(b)) {
            (Some(x), Some(y)) => y.cmp(&x),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.id.cmp(&b.id),
        });
    }

    let counts: Vec<String> = KINDS
        .iter()
        .zip(&buckets)
        .filter(|(_, b)| !b.is_empty())
        .map(|(k, b)| format!("{} {}", b.len(), kind_label(*k)))
        .collect();
    out.push(format!("Kinds: *{}*", counts.join(" · ")));
    out.push(String::new());

    let mut picked: Vec<&Cue> = Vec::new();
    let mut depth = 0;
    while picked.len() < max_examples {
        let before = picked.len();
        for bucket in &buckets {
            if picked.len() >= max_examples {
                break;
            }
            if let Some(cue) = bucket.get(depth) {
                picked.push(cue);
            }
        }
        // Every bucket is exhausted at this depth — nothing left to take.
        if picked.len() == before {
            break;
        }
        depth += 1;
    }

    out.push("Example claims:".to_string());
    for cue in picked {
        out.push(format!(
            "* `{}` **{}** — {}",
            cue.id,
            kind_label(cue.kind),
            truncate(&one_line(&cue.claim), CLAIM_TRUNCATE),
        ));
    }

    finish(out)
}

fn finish(lines: Vec<String>) -> String {
    lines.join("\n").trim_end().to_string() + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cue::{Kind, Status, Validity};
    use std::collections::HashMap as Map;

    fn cue(id: &str, status: Status) -> Cue {
        Cue {
            id: id.to_string(),
            claim: format!("claim for {id}"),
            kind: Kind::Decision,
            status,
            valid: Validity::Timeless,
            context_path: vec![],
            edges: Map::new(),
        }
    }

    #[test]
    fn empty_store() {
        let out = cue_index(&[], &CueIndexOptions::default());
        assert!(out.starts_with("## Cues — 0 active"), "{out}");
    }

    #[test]
    fn cue_with_no_edges() {
        let c = cue("n001", Status::Active);
        let out = cue_index(&[c], &CueIndexOptions::default());
        assert!(out.contains("n001"), "{out}");
        assert!(!out.contains('→'), "{out}");
    }

    #[test]
    fn cue_with_no_context_attached() {
        let c = cue("n001", Status::Active);
        let out = context(&c, &[], &[], Layout::default());
        assert!(out.contains("*no context attached*"), "{out}");
    }

    #[test]
    fn edge_target_missing_from_slice() {
        let mut c = cue("n001", Status::Active);
        c.edges.insert(EdgeType::Related, vec!["n099".to_string()]);
        let out = cue_index(&[c], &CueIndexOptions::default());
        assert!(out.contains("`n099` (?)"), "{out}");
    }

    #[test]
    fn only_narrows_the_listing_without_blinding_its_edges() {
        // The distinction `only` exists to make. Narrowing by pre-filtering
        // the slice lists the same cue but resolves its edge against the
        // shortlist, so the target reads `(?)` and the listing stops saying
        // where the anchor leads. On a large store that is nearly every
        // edge, since a shortlist catches few of its own targets.
        let mut anchor = cue("n001", Status::Active);
        anchor.edges.insert(EdgeType::Related, vec!["n002".to_string()]);
        let other = cue("n002", Status::Active);
        let store = vec![anchor.clone(), other];

        let only: HashSet<String> = ["n001".to_string()].into_iter().collect();
        let narrowed =
            cue_index(&store, &CueIndexOptions { only: Some(only), ..Default::default() });

        // Line-anchored: a top-level entry starts the line, whereas an edge
        // line is indented — and `*related* `n002`` contains the naive
        // substring, so a `contains` here passes while proving nothing.
        let listed = |out: &str, id: &str| {
            out.lines().any(|l| l.starts_with(&format!("* `{id}`")))
        };
        assert!(!listed(&narrowed, "n002"), "n002 is filtered out of the listing: {narrowed}");
        assert!(listed(&narrowed, "n001"), "n001 is: {narrowed}");
        assert!(
            narrowed.contains("`n002` — claim for n002"),
            "but its claim still resolves as an edge target: {narrowed}"
        );

        // What the pre-filtered slice gives instead, and why it was wrong.
        let presliced = cue_index(&[anchor], &CueIndexOptions::default());
        assert!(presliced.contains("`n002` (?)"), "{presliced}");
    }

    #[test]
    fn only_keeps_the_superseded_marker_on_a_target_it_excluded() {
        // Superseded cues are never retrieval candidates, so under a
        // pre-filtered slice this degraded on every `supersedes` edge —
        // the judge lost the signal that the listed cue is the current
        // version of something.
        let mut current = cue("n002", Status::Active);
        current.edges.insert(EdgeType::Supersedes, vec!["n001".to_string()]);
        let store = vec![current, cue("n001", Status::Superseded)];

        let only: HashSet<String> = ["n002".to_string()].into_iter().collect();
        let out = cue_index(&store, &CueIndexOptions { only: Some(only), ..Default::default() });

        assert!(out.contains("`n001` (superseded)"), "{out}");
        assert!(!out.contains("`n001` (?)"), "{out}");
    }

    #[test]
    fn empty_neighbors_is_explicit() {
        let out = neighbors("n038", Some(EdgeType::Supersedes), &[], Layout::default());
        assert!(out.contains("Neighbors of `n038` — *supersedes*"), "{out}");
        assert!(out.contains("*none*"), "{out}");
    }

    #[test]
    fn superseded_target_hides_claim() {
        let mut a = cue("n042", Status::Active);
        a.edges.insert(EdgeType::Supersedes, vec!["n019".to_string()]);
        let b = cue("n019", Status::Superseded);
        let out = cue_index(&[a, b], &CueIndexOptions::default());
        assert!(out.contains("`n019` (superseded)"), "{out}");
        assert!(!out.contains("claim for n019"), "{out}");
    }

    #[test]
    fn sub_lists_nest_with_two_spaces_not_four() {
        // Four spaces would render as an indented code block in termimad.
        let mut a = cue("n042", Status::Active);
        a.edges.insert(EdgeType::Related, vec!["n019".to_string()]);
        let out = cue_index(&[a, cue("n019", Status::Active)], &CueIndexOptions::default());
        assert!(out.contains("\n  * → "), "{out}");
        assert!(!out.contains("\n    * → "), "{out}");
    }

    #[test]
    fn no_ansi_escapes_leak_into_render() {
        // These strings go into prompts; styling is the CLI's job.
        let mut a = cue("n042", Status::Active);
        a.edges.insert(EdgeType::Related, vec!["n019".to_string()]);
        let out = cue_index(&[a], &CueIndexOptions::default());
        assert!(!out.contains('\u{1b}'), "{out}");
    }

    #[test]
    fn claims_never_break_a_list_item_or_table_row() {
        let mut c = cue("n001", Status::Active);
        c.claim = "line one\nline two".to_string();
        let out = cue_index(&[c], &CueIndexOptions::default());
        assert!(out.contains("line one line two"), "{out}");
    }

    #[test]
    fn pipes_in_a_claim_cannot_forge_table_columns() {
        let n = Neighbor {
            ty: EdgeType::Related,
            id: "n019".to_string(),
            claim: "a | b".to_string(),
            status: Status::Active,
        };
        let out = neighbors("n001", None, &[n], Layout::default());
        assert!(out.contains("a \\| b"), "{out}");
    }

    #[test]
    fn truncate_counts_display_columns_not_chars() {
        // Each CJK char is two columns wide, so ten of them fill a 20-column
        // budget; a char-based truncate would have let twenty through.
        let s = "更".repeat(20);
        let out = truncate(&s, 20);
        assert!(out.width() <= 20, "width {} in {out}", out.width());
        assert!(out.ends_with('…'), "{out}");
    }

    #[test]
    fn narrow_layout_avoids_tables_entirely() {
        // Below NARROW_BELOW the renderer breaks words to fit columns, so the
        // narrow layout must not emit a table at all.
        let n = Neighbor {
            ty: EdgeType::SupersededBy,
            id: "n019".to_string(),
            claim: "pool max pinned at 20".to_string(),
            status: Status::Superseded,
        };
        let out = neighbors("n001", None, &[n], Layout::List);
        assert!(!out.contains('|'), "{out}");
        assert!(out.contains("* *superseded_by* `n019`"), "{out}");
    }

    #[test]
    fn scoring_section_gives_every_candidate_its_own_line_with_the_reason() {
        use crate::notebook::{Budget, Candidate, Env, Question};

        let mut nb = Notebook::new(
            "why did the redirect break things".to_string(),
            vec![Question { text: "what changed?".to_string(), answered: false, current_state: false }],
            Env {
                model: "test".to_string(),
                prompt_version: "v5-reachability".to_string(),
                store_cue_count: 3,
                store_index_hash: "h".to_string(),
            },
            Budget { max_rounds: 3, beam_width: 2, max_opens: 6, max_descents: 2, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None },
        );
        nb.record(TraceEvent::Scored {
            round: 1,
            offered: 2,
            candidates: vec![
                Candidate {
                    cue: "n019".to_string(),
                    from: "n018".to_string(),
                    via: EdgeType::Related,
                    relevance: 0.9,
                    reach: 0.0,
                    score: 0.9,
                    why: "open issue, nothing in the notebook addresses it".to_string(),
                },
                Candidate {
                    cue: "n017".to_string(),
                    from: "n018".to_string(),
                    via: EdgeType::EvidenceFor,
                    relevance: 0.2,
                    reach: 0.0,
                    score: 0.2,
                    why: "restates the lesson already filed under Q0".to_string(),
                },
            ],
            taken: vec!["n019".to_string()],
        });

        let out = notebook(&nb, &HashMap::new());
        assert!(out.contains("## Scoring"), "{out}");

        // One line each, so a reason is readable — the trace table puts
        // every round in a single cell and cannot carry these.
        // Backticked, so this finds the Scoring line and not the trace
        // row above it — which legitimately names n019 too.
        let taken = out.lines().find(|l| l.contains("`n019`")).expect("the taken candidate");
        assert!(taken.starts_with("* ✓"), "{taken}");
        assert!(taken.contains("open issue, nothing in the notebook addresses it"), "{taken}");

        let lost = out.lines().find(|l| l.contains("`n017`")).expect("the rejected candidate");
        assert!(lost.starts_with("* ·"), "a candidate that lost is marked differently: {lost}");
        assert!(lost.contains("restates the lesson already filed under Q0"), "{lost}");
        assert!(lost.contains("0.20"), "{lost}");

        // The trace table keeps the compact form; the reasons live here.
        let row = out.lines().find(|l| l.contains("**scored**")).expect("trace row");
        assert!(!row.contains("restates the lesson"), "the table cell stays short: {row}");
    }

    #[test]
    fn a_round_the_judge_never_engaged_with_says_so_rather_than_vanishing() {
        use crate::notebook::{Budget, Env, Question};

        let mut nb = Notebook::new(
            "why are click counts lower than expected".to_string(),
            vec![Question { text: "q".to_string(), answered: false, current_state: false }],
            Env {
                model: "m".to_string(),
                prompt_version: "v5-reachability".to_string(),
                store_cue_count: 17,
                store_index_hash: "h".to_string(),
            },
            Budget { max_rounds: 3, beam_width: 2, max_opens: 6, max_descents: 2, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None },
        );
        // Two candidates offered, none scored — the reported failure. This
        // round used to render as nothing at all, so the one round worth
        // explaining was the one the section dropped.
        nb.record(TraceEvent::Scored { round: 1, offered: 2, candidates: vec![], taken: vec![] });

        let out = notebook(&nb, &HashMap::new());
        assert!(out.contains("## Scoring"), "{out}");
        assert!(out.contains("2 offered, none scored"), "{out}");
        assert!(out.contains("named no candidate it was shown"), "{out}");
    }

    #[test]
    fn a_walk_that_never_scored_grows_no_scoring_section() {
        use crate::notebook::{Budget, Env};

        let nb = Notebook::new(
            "task".to_string(),
            vec![],
            Env {
                model: "t".to_string(),
                prompt_version: "v".to_string(),
                store_cue_count: 0,
                store_index_hash: "h".to_string(),
            },
            Budget { max_rounds: 1, beam_width: 1, max_opens: 1, max_descents: 0, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None },
        );
        assert!(!notebook(&nb, &HashMap::new()).contains("## Scoring"));
    }

    #[test]
    fn table_layout_is_the_default() {
        // Prompt call sites rely on this: the model's view must not change
        // shape because someone resized a window.
        assert_eq!(Layout::default(), Layout::Table);
    }

    #[test]
    fn short_strings_are_not_truncated() {
        assert_eq!(truncate("abc", 10), "abc");
    }

    fn kinded(id: &str, kind: Kind, claim: &str) -> Cue {
        Cue {
            id: id.to_string(),
            claim: claim.to_string(),
            kind,
            status: Status::Active,
            valid: Validity::Timeless,
            context_path: vec![],
            edges: Map::new(),
        }
    }

    #[test]
    fn store_sample_of_an_empty_store_says_so() {
        let out = store_sample(&[], 10);
        assert!(out.contains("0 cues"), "{out}");
        assert!(out.contains("the store is empty"), "{out}");
    }

    #[test]
    fn store_sample_reports_the_kind_distribution() {
        let cues = vec![
            kinded("n001", Kind::Decision, "moved sessions to postgres"),
            kinded("n002", Kind::Decision, "dropped the redis dependency"),
            kinded("n003", Kind::Incident, "the checkout outage"),
        ];
        let out = store_sample(&cues, 10);
        assert!(out.contains("## Store sample — 3 cues"), "{out}");
        assert!(out.contains("2 decision · 1 incident"), "{out}");
        assert!(out.contains("moved sessions to postgres"), "{out}");
    }

    #[test]
    fn store_sample_spreads_examples_across_kinds() {
        // A dominant kind must not take the whole sample — the point of the
        // sample is telling the planner what the store *is*, and eight
        // observations in a row says less than one of each.
        let mut cues: Vec<Cue> =
            (0..8).map(|i| kinded(&format!("n{i:03}"), Kind::Observation, "an observation")).collect();
        cues.push(kinded("n100", Kind::Decision, "the one decision"));
        cues.push(kinded("n101", Kind::Incident, "the one incident"));

        let out = store_sample(&cues, 3);
        assert!(out.contains("the one decision"), "{out}");
        assert!(out.contains("the one incident"), "{out}");
        assert_eq!(out.matches("an observation").count(), 1, "{out}");
    }

    #[test]
    fn store_sample_is_stable_and_prefers_recent_claims() {
        use chrono::{Duration, Utc};

        let dated = |id: &str, claim: &str, days_ago: i64| {
            let mut c = kinded(id, Kind::Decision, claim);
            c.valid = Validity::Window { start: Utc::now() - Duration::days(days_ago), end: None };
            c
        };
        // Deliberately out of order, the way read_dir would hand them over.
        let cues = vec![
            dated("n002", "the middle one", 30),
            dated("n003", "the oldest one", 90),
            dated("n001", "the newest one", 1),
        ];

        let out = store_sample(&cues, 2);
        assert!(out.contains("the newest one"), "{out}");
        assert!(out.contains("the middle one"), "{out}");
        assert!(!out.contains("the oldest one"), "{out}");

        // Same store, any input order, same sample.
        let shuffled = vec![cues[2].clone(), cues[0].clone(), cues[1].clone()];
        assert_eq!(out, store_sample(&shuffled, 2));
    }

    #[test]
    fn store_sample_honours_max_examples() {
        let cues: Vec<Cue> =
            (0..20).map(|i| kinded(&format!("n{i:03}"), Kind::Fix, "a fix")).collect();
        let out = store_sample(&cues, 4);
        assert_eq!(out.matches("**fix** —").count(), 4, "{out}");
        // The count line still reports the whole store, not the sample.
        assert!(out.contains("20 fix"), "{out}");
    }
}
