# Handoff — agent-context-injection

Three Rust crates, no workspace `Cargo.toml` (each has its own; VS Code needs
`.vscode/settings.json`'s `rust-analyzer.linkedProjects` updated whenever a
new crate directory gets a `Cargo.toml`, or rust-analyzer won't see it).

## What this project is

A file-backed knowledge graph for AI agent context: nodes (`Cue`) are claims/
decisions/incidents with a lifecycle status, connected by typed edges
(`Supersedes`, `CausedBy`, etc.), each optionally backed by structured
`Context` (propositions cited to `Source`s) explaining *why*. Built around a
recurring example: a Redis→Postgres session-store migration, an outage that
triggered it, a since-fixed connection-pool bug.

## Crate 1: `knowledge-core` — done, solid, well-tested

The data model + file-backed persistence layer + pure rendering. Nothing
outside this crate ever touches the filesystem directly — `Knowledge` is the
only thing that does I/O; everyone else goes through it.

- **Storage**: `.knowledge/cues/<id>.json` (one file per cue), `.knowledge/
  store/<hash>.json` (content-addressed, immutable `Context` blobs),
  `.knowledge/used_ids` (append-only id tombstone — ids are never recycled,
  even after `delete_cue`), `.knowledge/traces/` (dir created, **nothing
  writes into it yet** — see Pending Work below).
- **`Knowledge`** (`knowledge.rs`): `init`/`open`, `add_cue`/`update_cue`/
  `delete_cue`/`load_cue`, `list_cues`, `attach_context`/`get_context`/
  `load_context`, `link`/`delete_edge` (writes both edge directions
  symmetrically via `EdgeType::inverse()`), `neighbors`, `get_source`,
  `next_id`.
- **9 invariants enforced on every `add_cue`/`update_cue`** (`validation.rs`
  + a few checks in `knowledge.rs` itself that need graph access): id
  uniqueness, no self-referential edges, valid time windows, `Superseded`
  requires both a closed window *and* a `SupersededBy` edge, `Supersedes`
  cardinality ≤ 1, every edge target must exist, no cycles in the DAG-shaped
  edge types (`Supersedes`/`SupersededBy`/`Caused`/`CausedBy`), `Active`
  requires a `current: true` proposition, a superseding cue must be
  chronologically later than what it supersedes, `Proposition.src`
  bounds-checked, `cue_id` corruption tripwire on every context read.
- **`render.rs`** — pure, zero I/O, takes pre-fetched data: `cue_index`,
  `context`, `neighbors`, `source`, plus `notebook` (see Pending Work — this
  one's mid-migration).
- **Tests**: 32, all passing (`cargo test` from `knowledge-core/`). Covers
  every validation check individually plus the full API through a real
  temp-dir store, not just isolated fixtures.
- **`BACKLOG.md`** in this crate's root documents what's *not* enforced and
  why, and two accepted gaps (`Cue.edges` is a public field so `link` is
  sanctioned-not-enforced; `link`'s two writes aren't transactional). Read
  it before assuming something's a bug — it might be a known, deliberate
  tradeoff.

## Crate 2: `knowledge-cli` — done, 11 commands, covers the full API

Thin binary, `knowledge-core` as a path dependency. `Config::resolve`
(`config.rs`) finds the store root: explicit `--root` (only valid on `init`,
scoped via its own `InitArgs`, not global) → `KNOWLEDGE_ROOT` env var →
walks up from cwd looking for `.knowledge` (git-style) → falls back to cwd.

Commands, each `commands/<name>.rs` + a `cli.rs` args struct + a `main.rs`
match arm: `init`, `add-cue` (id auto-generated via `next_id()` if omitted),
`update-cue` (patch semantics — only touches fields actually passed; this is
the *only* way to actually flip a cue to `Superseded`/close its window,
since `link` only handles edges), `link`/`delete-edge`, `delete-cue`,
`list-cues` (`--include-superseded`, repeatable `--kind`/`--status` filters
that don't break edge-resolution for filtered-out rows), `attach-context`
(repeatable `--source`/`--proposition` in a pipe-delimited compact format;
`--source` auto-reads `origin` as a real file on disk when no explicit text
given, falls back to requiring it inline otherwise), `show-cue`,
`neighbors`, `source`.

Covers everything in `Knowledge`'s public API except the intentionally-
internal `open`/`next_id`/`load_cue`/`load_context`.

## Crate 3: `knowledge-walk` — early, and mid-broken migration

Meant to represent an agent's research "walk" through the graph: a
`Notebook` (task, questions, findings-per-question with citations, plus a
`Trace` audit log of what was opened/skipped/why). Two known-incomplete
things here, in priority order:

### 1. Notebook types are duplicated across two crates — needs finishing

The user moved `Notebook`/`Question`/`Entry`/`Origin`/`TraceEvent`/
`DoneReason` and the full render logic (`resolve_source`, `citation`,
`render_entry`, `render_trace`, `notebook`) into `knowledge-core` (now in
`knowledge-core/src/notebook.rs` + appended to `knowledge-core/src/
render.rs`, re-exported from `lib.rs`) — **but didn't delete the original
copies**. `knowledge-walk/src/commands/notebook.rs` and `commands/render.rs`
are still the old, separate, byte-identical duplicates. Both crates build
clean right now, which makes this look done — it isn't. There are currently
two nominally-different `Notebook` types; a `knowledge_walk::...::Notebook`
can't be passed to `knowledge_core::render::notebook()`.

**To finish**: delete `knowledge-walk/src/commands/notebook.rs`, strip the
duplicate logic out of `knowledge-walk/src/commands/render.rs` (or delete it
entirely and just re-export/call `knowledge_core::render::notebook`),
repoint everything in `knowledge-walk` to `use knowledge_core::{Notebook,
Question, Entry, Origin, TraceEvent, DoneReason}`.

### 2. `Knowledge` has no trace persistence yet

`Knowledge::init` creates `.knowledge/traces/` but nothing reads or writes
into it. The plan (agreed, not yet built): `next_trace_id()` (same pattern
as `next_id()` but scoped to `traces/`, no tombstone needed since traces
aren't referenced by anything else), `save_trace(&Notebook)`, `load_trace
(id)`, `list_traces()`, storing one JSON file per trace at `traces/<id>.json`.

### 3. `walk.rs` is completely empty

The actual graph-traversal logic that would *produce* a `Notebook` by
walking the store doesn't exist yet. `main.rs` also doesn't wire up any
subcommands — it's still `println!("Hello, world!")` plus `mod commands;`.

## Suggested order for the next session

1. Finish the notebook de-duplication (above) — cheap, and leaves a false
   "done" state hanging otherwise.
2. Add the four trace-persistence methods to `Knowledge`.
3. Only then start on `walk.rs`'s actual traversal logic — it'll want to
   call `save_trace` once it produces something, so 1–2 should land first.

## Conventions worth preserving

- `Knowledge` is the only thing that does file I/O. `render` functions are
  pure — no I/O, take pre-fetched data, verified against hand-built
  fixtures in unit tests (see `knowledge-core/src/render.rs`'s `#[cfg(test)]
  mod tests`).
- Enums that need to be CLI flag values derive `clap::ValueEnum` directly in
  `knowledge-core` (`Status`, `Kind`, `EdgeType`, `Confidence`) — already
  decided as an acceptable coupling, don't relitigate it.
- New invariant checks go in `validation.rs` if they're pure (single `Cue`/
  `Context`, no I/O) or as a method on `Knowledge` if they need to load
  other cues/contexts. Either way, wire them into `Knowledge::validate()`.
- Test naming/style: one `#[test] fn thing_is_rejected()` or
  `thing_succeeds()` per invariant, real `Knowledge::init` in a `TempDir`,
  not just fixture structs, for anything in `knowledge-core/src/tests/`.
