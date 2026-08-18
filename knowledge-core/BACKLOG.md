# Invariant backlog

Enforced already (in `knowledge.rs`/`validation.rs`): cues persisted and keyed by `id`; `id`
uniqueness on create; no self-referential edges; `Validity::Window.start <= end`; `Superseded`
implies a closed validity window; a superseding cue's effective time is later than what it
supersedes; an `Active` cue has at least one `current: true` proposition in its attached context;
every edge target id resolves to an existing cue; `attach_context` stamps `cue_id` from the cue
it's attaching to (can't be set wrong) and every internal read of a cue's own context re-checks
`cue_id` matches as a corruption tripwire; every `Proposition.src` is bounds-checked against
`ground_truth` in `attach_context`, before the file is ever written; ids are never recycled
(`.knowledge/used_ids` is an append-only tombstone set, checked by `add_cue` and never touched
by `delete_cue`); edges are symmetric and correctly typed on both ends by construction —
`Knowledge::link(from, ty, to)` is the only path that writes an edge, via `EdgeType::inverse()`,
and loading both cues before writing means a dangling target fails there too; `Superseded` implies
a `SupersededBy` edge exists; `Supersedes`/`SupersededBy` cardinality is ≤ 1 per cue; and no cue
reaches itself via `Supersedes`/`SupersededBy`/`Caused`/`CausedBy` edges (`check_no_cycles`, a DFS
run on every `add_cue`/`update_cue` — this also covers `link`, since it ends in two `update_cue`
calls, without a separate check there).

Explicitly out of scope: verifying a `store/` file's hash still matches its bytes — store files
are assumed immutable, so this isn't checked at runtime.

Known gaps, not fixed:

- **`Cue.edges` is still a public field.** `link` is the only *sanctioned* path, but nothing
  stops a caller from mutating `cue.edges` directly and calling `update_cue` — symmetry is
  unrepresentable through `link`, not enforced by the type. Closing this needs `edges` to be
  private with only `link`/`unlink`/a read accessor exposed.
- **`link`'s two writes aren't atomic.** A crash between the two `update_cue` calls leaves one
  side written. Fine at current scale; would need temp-file-and-rename or a repair pass to close.

Not yet enforced:

## Referential integrity

1. **No orphaned files in `store/`.** Every content file should be referenced by at least one
   cue's `context_path`; anything else is untracked garbage.

## Temporal

2. **Half-open contiguity**: a predecessor's validity `end` equals its successor's `start`
   exactly — no gap, no overlap. Requires walking the `Supersedes` chain, not just comparing
   a cue to one target in isolation.
