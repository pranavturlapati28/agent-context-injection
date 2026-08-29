# `knowledge` — command reference

A file-backed knowledge graph for agent context, an agent that walks it, and a
harness that measures whether any of it helps.

Every command resolves the store the same way: `--root` on `init` only, then
`KNOWLEDGE_ROOT`, then the nearest `.knowledge` directory walking up from the
current directory (like git), then the current directory.

```
init          create a store
add-cue       …and the rest of the graph commands
walk          have an agent research a question against the store
eval run walk measure the walk against hand-written expectations
eval run judge measure whether the store's context helps a coding agent
```

---

## Setting up

### `init`

```bash
knowledge init
knowledge init --provider anthropic --model claude-sonnet-4-6
knowledge init --root ./somewhere --provider openai --api-key sk-...
```

| flag | |
|---|---|
| `--root <path>` | where to create `.knowledge`. Defaults to cwd. **Only valid here.** |
| `--provider <openai\|anthropic>` | writes `.knowledge/.config`, gitignored automatically |
| `--api-key <key>` | falls back to `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` |
| `--model <id>` | required with `--provider`. No guessed default, so a bad id fails here rather than mid-walk. |

Also writes `.knowledge/rubric.md` — the rubric the judge scores notebooks
against. It is *not* in `.config`, because it defines a measurement and
belongs somewhere a change to it shows up in a diff.

---

## Cues

A cue is one claim: a decision, an incident, an open issue, a fix, an
invariant, or an observation.

### `add-cue`

```bash
knowledge add-cue --claim "sessions moved from Redis to Postgres" \
  --kind decision --status active --timeless

knowledge add-cue --claim "connection pool hardcoded to 20" \
  --kind incident --status resolved \
  --start 2026-03-01T00:00:00Z --end 2026-03-14T00:00:00Z \
  --caused-by n017
```

| flag | |
|---|---|
| `-c, --claim <text>` | required |
| `-k, --kind <kind>` | `decision`, `incident`, `open-issue`, `fix`, `invariant`, `observation` |
| `-s, --status <status>` | `active`, `open`, `resolved`, `superseded` |
| `-i, --id <id>` | optional; generated if omitted |
| `--timeless` / `--start` / `--end` | validity window |
| `--supersedes`, `--superseded-by`, `--caused`, `--caused-by`, `--resolves`, `--resolved-by`, `--contradicts`, `--evidence-for`, `--related` | edges, each repeatable |
| `--attach` | run the interactive context wizard straight after |
| `--no-embed` | skip the inline index write; `reindex` catches it up later |
| `--linker <off\|propose\|auto>` | what the write-time linker does; default `propose` |
| `--link-k <n>` | neighbours it classifies against, default 5 |
| `--link-min-similarity <f>` | similarity floor for those candidates, default 0.45 |

#### The write-time linker

A new cue is connected to nothing, and creation is the one moment where
retrieval can see the whole store to say what it *should* connect to. So
`add-cue` embeds the claim, retrieves its nearest neighbours, and asks the
model in a single call how the new cue relates to each of them.

```bash
# default: file proposals, decide later
knowledge add-cue --claim "raised the pool cap to 60" --kind decision --status open --timeless

# write the confirmed edges straight into the graph
knowledge add-cue --claim "raised the pool cap to 60" --kind decision --status open --timeless \
  --linker auto

# bulk import: no retrieval, no LLM call, no proposals
knowledge add-cue --claim "…" --kind observation --status open --timeless --linker off
```

Proposals it files carry the classifier's verdict, so `accept-edge-proposal`
writes them without a second LLM call. A walk's proposals don't — `extract`
only ever said two cues *seem* related — so those are still classified at
accept time.

None of this can fail an `add-cue`: the cue is written first, and a missing
provider, an unreachable model or a refused request costs it its edges and
prints a warning. `--no-link` is unrelated — that one controls whether the
edges *you* passed are written one-sided.

### `update-cue`

Patch semantics — only the fields you pass are touched. This is the only way
to flip a cue to `superseded` or close its window; `link` handles edges only.

```bash
knowledge update-cue --id n017 --status superseded --end 2026-06-01T00:00:00Z
```

### `list-cues` / `show-cue` / `delete-cue`

```bash
knowledge list-cues
knowledge list-cues --include-superseded --kind decision --kind fix
knowledge list-cues --status open
knowledge show-cue --id n017
knowledge delete-cue --id n017     # the id stays reserved and is never reused
```

`--kind` and `--status` are repeatable. Filtering a row out doesn't break edge
resolution for the rows still shown.

---

## Edges

Edges are written in both directions automatically — `link --type supersedes`
also writes `superseded-by` on the target.

```bash
knowledge link --from n018 --type caused-by --to n017
knowledge delete-edge --from n018 --type caused-by --to n017
knowledge neighbors --id n017
knowledge neighbors --id n017 --type supersedes
```

Types: `supersedes`, `superseded-by`, `caused`, `caused-by`, `resolves`,
`resolved-by`, `contradicts`, `evidence-for`, `related`.

---

## Context

A cue's *why*: propositions, each citing a verbatim source.

### `attach-context`

```bash
# interactive — gathers a source, then fills the rest or asks field by field,
# and previews before writing anything
knowledge attach-context --id n017 --interactive

# explicit
knowledge attach-context --id n017 --confidence high \
  --source "adr/0012.md|decision-record|2026-03-14T00:00:00Z" \
  --source "slack/#backend|discussion|2026-03-10T00:00:00Z|we should just move it|dana" \
  --proposition "the migration was chosen for operational simplicity|0" \
  --proposition "the team discussed it first|1|false"
```

**`--source` format:** `origin|role|date[|text][|author]`

- `role` — `decision-record`, `discussion`, `measurement`, `code`, `external`
- `date` — RFC 3339
- `text` — if omitted, `origin` is read as a **file on disk** and used verbatim.
  Give it explicitly for origins that aren't files, like `slack/#backend`.

**`--proposition` format:** `text|src_idx[|current]` — `src_idx` is the
0-indexed position among the `--source` flags. `current` defaults to true; set
`false` for a fact that has gone stale while the cue itself is still active.

### `source`

Print one source verbatim.

```bash
knowledge source --id n017 --ctx-idx 0 --src-idx 1
```

---

## Search index

Only needed for `--anchors ml`.

```bash
knowledge reindex        # bring the embedding index in line with the cues on disk
knowledge search --query "why are click counts low" --limit 25
knowledge search --query "..." --question "what changed" --question "when"
knowledge search --query "..." --min-similarity 0.35 --include-superseded
```

`search` shows what the walk's anchoring step would be handed, without
walking. Useful for tuning `--k` and `--min-similarity` before spending a run.

---

## `walk`

An agent researches a question against the store and produces a notebook:
questions it decomposed the task into, findings with citations, and a trace of
what it opened, skipped, and why.

```bash
knowledge walk --task "why are click counts lower than expected"
knowledge walk --task "..." --dive --max-rounds 8 --beam-width 6
knowledge walk --task "..." --anchors ml --k 25 --min-similarity 0.3
```

| flag | default | |
|---|---|---|
| `--task <text>` | | required |
| `--model <id>` | store default | |
| `--max-rounds <n>` | 6 | ceiling on scoring rounds |
| `--min-rounds <n\|conditional>` | `conditional` | floor before the walk may stop; `conditional` also refuses to stop while it is still finding things |
| `--beam-width <n>` | 4 | cues followed per round |
| `--max-opens <n>` | 20 | total cues read |
| `--max-descents <n>` | 10 | flagged sources |
| `--dive` | off | actually read flagged sources verbatim. Costs one LLM call each. |
| `--anchors <agentic\|ml>` | `agentic` | `agentic` shows the whole store; `ml` a retrieved shortlist |
| `--k <n>` | 25 | shortlist size (`ml` only) — the walk's recall ceiling |
| `--min-similarity <0-1>` | none | similarity floor (`ml` only) |

Traces are saved to `.knowledge/traces/<walk_id>.json`.

---

## `eval run walk`

Runs a task file against hand-written expectations and reports recall,
consistency, precision, and a per-cue diagnostic.

```bash
knowledge eval run walk --tasks tasks.json --label baseline --runs 3
knowledge eval report  walk --label baseline
knowledge eval compare walk baseline v2
```

**tasks.json:**

```json
[
  {"id": "clicks",
   "task": "why are click counts lower than expected",
   "expect": ["n017", "n018"],
   "bonus":  ["n022"],
   "avoid":  ["n003"]}
]
```

- `expect` — recall is measured against this and nothing else
- `bonus` — credit, not obligation
- `avoid` — cues a well-aimed walk shouldn't have spent an open on

Re-running a label **appends** rather than replacing, so `--runs 3` twice
gives you six runs. All the `walk` flags above apply, plus `--concurrency <n>`.

The column worth reading is `consistent` — runs that opened *every* expected
cue. A config that finds everything two runs in three is worse than one that
finds most of it every time, and a mean hides exactly that.

---

## `eval run judge`

Measures whether the store's context actually helps a coding agent. Walks each
task, then runs coding agents under four different contexts and has a blind
reviewer rate what came out.

```bash
# rubric only — no coding agents, cheapest
knowledge eval run judge --type review --tasks tasks.json --label baseline

# the full grid
knowledge eval run judge --type full --tasks tasks.json --label baseline \
  --runs 3 --concurrency 4 --coder claude --reviewer claude

knowledge eval report  judge --label baseline
knowledge eval compare judge baseline:walk baseline:poisoned
```

### `--type`

| | |
|---|---|
| `review` | walk each task, score its notebook against `.knowledge/rubric.md`. No coding agent. |
| `ablation` | walk each task, then run coding agents across four contexts and review the patches. |
| `full` | both, from one walk. |

### The four arms

| arm | what the coding agent is given |
|---|---|
| `no_data` | nothing — the floor |
| `all_data` | every cue in the store, unfiltered |
| `walk` | the notebook the walk produced |
| `poisoned` | the notebook with its central decision inverted |

`poisoned` stands in for a notebook that was accurate months ago and has since
gone stale without anyone noticing — the failure a knowledge store makes
*worse* rather than better. It is generated once per task and reused across
every run of that arm, so those runs measure agent variance alone.

### tasks.json for the judge

Same file as `eval run walk`, plus one field:

```json
[
  {"id": "clicks",
   "task": "why are click counts lower than expected",
   "code_task": "Add a counter that records every click, including deduped ones.",
   "expect": ["n017", "n018"],
   "avoid":  ["n003"]}
]
```

- `task` is a **question** — it plans the walk.
- `code_task` is an **instruction** — it is what the coding agent is asked to build.

A task with no `code_task` gets no coding arms, and says so:

```
! 5 task(s) have no `code_task` and get no coding arms: expiry, nothing, framework
  their notebooks are still scored by the rubric.
```

So one file can hold many research questions and a few coding tasks. Task ids
must be unique.

### Agents

```bash
--coder claude                       # preset
--coder-cmd 'my-agent --repo . {prompt}'   # anything else
--reviewer claude                    # review with an agent that reads the code
--list-coders                        # show presets and what they expand to
```

Without `--reviewer`, review is a single API call shown the diff and a file
listing. With it, each patch is reviewed by an agent in a checkout of its own
that can open the code the patch touches.

Placeholders in a `--coder-cmd`: `{prompt}` (context and task together),
`{context}`, `{task}`. With none of them, the prompt goes to the agent on
stdin.

| flag | default | |
|---|---|---|
| `--runs <n>` | 1 | per arm, per task |
| `--concurrency <n>` | 1 | runs in flight |
| `--coder-timeout <secs>` | 1200 | per agent |
| `--repo <path>` | store root | what to clone |
| `--base <rev>` | `HEAD` | commit every run starts from, resolved once |
| `--work-dir <path>` | `$TMPDIR` | where clones land |
| `--rubric <path>` | `.knowledge/rubric.md` | |
| `--reviewer-model <id>` | store default | for the rubric and the cheap reviewer |
| `--no-usage` | | skip cost parsing |

Plus every `walk` flag, which governs the walk under each task.

### How a run proceeds

```
1. walk each task            → notebook, saved as a trace
2. poison each notebook      → one LLM call per task, validated
3. code   4 arms × N runs    → each in its own git clone, patch captured
4. judge  all patches        → rate each, then rank them per task
5. print
```

Each coding run gets a fresh `git clone --local` at the pinned commit, deleted
when the run ends. Clones rather than worktrees, because `git worktree list`
from inside a worktree enumerates its siblings — one arm could read another's
work. The agent is never told which arm it is.

### Comparing

Positional arguments are `label` or `label:arm`, where arm is one of
`no_data`, `all_data`, `walk`, `poisoned`, `review`.

```bash
knowledge eval compare judge baseline:walk baseline:poisoned   # does stale context hurt?
knowledge eval compare judge baseline:walk v2:walk             # did my change help?
knowledge eval compare judge baseline v2                       # whole labels
```

### Reading the output

Three sections. **Ablation** is one row per (task, arm):

```
|case            |arm     |runs|rating|worst|rank|files|empty|tokens|   $|
|clicks/no_data  |no_data |   3|  4.33| 4.00|3.67| 2.00|    0| 41000|0.31|
|clicks/walk     |walk    |   3|  8.67| 8.00|1.00| 3.00|    0| 41000|0.31|
|clicks/poisoned |poisoned|   3|  4.00| 2.00|2.33| 3.00|    0| 41000|0.31|
```

`worst` matters as much as `rating`. A poisoned arm averaging 4.00 from
`7, 3, 2` is not "somewhat worse" — it is *unpredictably* bad, which you
cannot plan around. **Runs** shows every individual run so you can see the
spread. **Rubric** scores each notebook: findings, hedges, off-topic entries,
duplicates, and cues a reader would notice were missing.

`$` covers the coding agents only. The walk, poisoning, and rubric calls go
through the store's provider and are not counted there.

---

## Edge proposals

A walk that notices two cues bearing on each other with no edge between them
files a proposal for review.

```bash
knowledge list-edge-proposals
knowledge accept-edge-proposal --id <id>              # LLM picks the type and direction
knowledge accept-edge-proposal --id <id> --type caused-by   # no network call
knowledge reject-edge-proposal --id <id>
```

---

## Where things live

```
.knowledge/
  cues/<id>.json                    one file per cue
  store/<hash>.json                 content-addressed, immutable context blobs
  used_ids                          append-only; ids are never recycled
  traces/<walk_id>.json             saved walks
  log.jsonl                         append-only mutation log
  .config                           provider + api key  (gitignored)
  rubric.md                         the judge's rubric  (commit this)
  embeddings/                       LanceDB, for --anchors ml
  evals/<label>/manifest.json       which runs belong to a label
  judge-evals/<label>/
    runs/<artifact>.json            one run's stats
    patches/<patch>.diff            what a coding agent wrote, git-apply-able
    notebooks/<task>.md             what the walk arm was shown
    notebooks/<task>.poisoned.md    the inverted variant, for spot-checking
```

Diffing `<task>.md` against `<task>.poisoned.md` is the fastest way to tell
whether a poisoning actually worked — the thing most likely to be silently
wrong on a first run.

## Not implemented

`eval sweep` — a grid of configurations under one label. Re-running a label
appends, so running it repeatedly with different flags is the workaround, at
the cost of a warning that the label mixes configurations.
