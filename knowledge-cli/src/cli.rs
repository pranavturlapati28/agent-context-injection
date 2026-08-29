use clap::{Args, Parser, Subcommand, ValueEnum};
use chrono::{DateTime, Utc};
use knowledge_core::context::{Confidence, Proposition, Source, SourceRole};
use clap::CommandFactory as _;
use clap::error::ErrorKind;
use knowledge_core::Anchors;
use knowledge_judge::JudgeType;
use knowledge_core::cue::{Status, Kind, Validity};
use knowledge_core::{EdgeType, Provider};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "knowledge")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    Init(InitArgs),
    AddCue(AddCueArgs),
    /// Bring the embedding index in line with the cues on disk.
    Reindex,
    /// Show what the walk's anchoring step would be given, without walking.
    Search(SearchArgs),
    UpdateCue(UpdateCueArgs),
    Link(LinkArgs),
    DeleteEdge(DeleteEdgeArgs),
    DeleteCue(DeleteCueArgs),
    ListCues(ListCuesArgs),
    AttachContext(AttachContextArgs),
    ShowCue(ShowCueArgs),
    Neighbors(NeighborsArgs),
    Source(SourceArgs),
    Walk(WalkArgs),
    Eval(EvalArgs),
    ListEdgeProposals,
    AcceptEdgeProposal(AcceptEdgeProposalArgs),
    RejectEdgeProposal(RejectEdgeProposalArgs),
}

#[derive(Args)]
pub struct InitArgs {
    /// Where to create the .knowledge store. Defaults to the current directory.
    #[arg(long)]
    pub root: Option<PathBuf>,

    /// LLM provider knowledge-walk should use. Configuring one writes
    /// .knowledge/.config (gitignored automatically) with the key below.
    #[arg(long, value_enum)]
    pub provider: Option<Provider>,

    /// API key for --provider. Falls back to ANTHROPIC_API_KEY/
    /// OPENAI_API_KEY (matching --provider) if omitted.
    #[arg(long)]
    pub api_key: Option<String>,

    /// Model id to use with --provider. Required if --provider is given —
    /// there's no guessed default, so a bad id fails here instead of at
    /// walk time.
    #[arg(long, requires = "provider")]
    pub model: Option<String>,
}

#[derive(Args)]
pub struct UpdateCueArgs {
    /// Id of the cue to update.
    #[arg(long)]
    pub id: String,

    #[arg(long)]
    pub claim: Option<String>,

    #[arg(long)]
    pub kind: Option<Kind>,

    #[arg(long)]
    pub status: Option<Status>,

    /// Clears validity to no start/end. Mutually exclusive with --start/--end.
    #[arg(long, conflicts_with_all = ["start", "end"])]
    pub timeless: bool,

    /// New window start. If the cue already has a window and only --end is
    /// given, the existing start is kept.
    #[arg(long)]
    pub start: Option<DateTime<Utc>>,

    /// New window end. If only --start is given, the existing end is kept.
    #[arg(long)]
    pub end: Option<DateTime<Utc>>,
}

#[derive(Args)]
pub struct LinkArgs {
    /// The cue the edge starts from.
    #[arg(long)]
    pub from: String,

    /// The edge type. Its inverse is written on --to automatically.
    #[arg(long = "type", value_enum)]
    pub ty: EdgeType,

    /// The cue the edge points at.
    #[arg(long)]
    pub to: String,
}

#[derive(Args)]
pub struct DeleteEdgeArgs {
    /// The cue the edge starts from.
    #[arg(long)]
    pub from: String,

    /// The edge type. Its inverse is removed from --to automatically.
    #[arg(long = "type", value_enum)]
    pub ty: EdgeType,

    /// The cue the edge points at.
    #[arg(long)]
    pub to: String,
}

#[derive(Args)]
pub struct DeleteCueArgs {
    /// Id of the cue to delete. Its id stays reserved and can't be reused.
    #[arg(long)]
    pub id: String,
}

#[derive(Args)]
pub struct ListCuesArgs {
    /// Show superseded cues too (hidden by default).
    #[arg(long)]
    pub include_superseded: bool,

    /// Only show cues of this kind. Repeatable for multiple kinds.
    #[arg(long = "kind", value_enum)]
    pub kinds: Vec<Kind>,

    /// Only show cues with this status. Repeatable for multiple statuses.
    #[arg(long = "status", value_enum)]
    pub statuses: Vec<Status>,
}


/// How many neighbours the write-time linker considers by default.
pub const DEFAULT_LINK_K: usize = 5;

/// The similarity floor the linker applies by default. Chosen to be
/// permissive enough that a genuine relation is rarely cut before the
/// classifier sees it, on the reasoning that the classifier is the part
/// that is actually good at saying no — the floor is here to stop a store
/// with nothing relevant in it from producing a full slate of candidates,
/// not to do the precision work itself.
pub const DEFAULT_LINK_MIN_SIMILARITY: f32 = 0.45;

/// What `add-cue` does about edges nobody asked for.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkerMode {
    /// Don't look. No embedding query, no LLM call, no proposals — what
    /// bulk import wants, and the only mode that costs nothing.
    Off,
    /// Classify, then write an `EdgeProposal` per confirmed relation for
    /// review. The default: a new cue's edges change what every later walk
    /// can reach, which is not a thing to write unreviewed by default.
    Propose,
    /// Classify and `link()` the confirmed ones immediately.
    Auto,
}

#[derive(Args, Debug)]
pub struct AddCueArgs {
    /// Cue id. Auto-generated via the store's next_id if omitted.
    #[arg(short, long)]
    pub id: Option<String>,

    #[arg(short, long)]
    pub claim: String,

    #[arg(short, long)]
    pub kind: Kind,

    #[arg(short, long)]
    pub status: Status,

    /// No start/end — always applies. Mutually exclusive with --start/--end.
    #[arg(long, conflicts_with_all = ["start", "end"])]
    pub timeless: bool,

    /// Start of the validity window (RFC 3339, e.g. 2026-03-14T00:00:00Z).
    #[arg(long, required_unless_present = "timeless")]
    pub start: Option<DateTime<Utc>>,

    /// End of the validity window. Omit for still-open/ongoing.
    #[arg(long)]
    pub end: Option<DateTime<Utc>>,

    #[arg(long)]
    pub context_path: Vec<String>,

    /// Write the edge flags below directly into this cue only, skipping
    /// the automatic `link` call — no inverse edge gets written on the
    /// target, so `neighbors` on it won't show anything back. Off by
    /// default; only pass this if you specifically want the one-sided
    /// write (e.g. the target doesn't exist yet in this same batch).
    #[arg(long)]
    pub no_link: bool,

    /// After creating the cue, immediately run the same wizard as
    /// `attach-context --interactive` on it.
    #[arg(long)]
    pub attach: bool,

    /// Skip the inline embedding write, leaving the new cue out of the
    /// index until the next `reindex` or walk catches it up.
    ///
    /// The index is derived, so this costs recall until then, never data.
    /// It does *not* turn off `--linker`: the linker embeds the claim as a
    /// query and searches, which works whether or not this cue's own row
    /// was written.
    #[arg(long)]
    pub no_embed: bool,

    /// What the write-time linker should do once the cue exists.
    ///
    /// Named `--linker` rather than anything with "link" in it alone
    /// because `--no-link` above already means something unrelated (write
    /// edges one-sided). This one is about edges nobody asked for.
    #[arg(long, value_enum, default_value_t = LinkerMode::Propose)]
    pub linker: LinkerMode,

    /// How many retrieved neighbors the linker classifies against.
    ///
    /// Every candidate is rendered in full into a single prompt, so this
    /// is the main cost knob. Small on purpose: past the first handful,
    /// retrieval is returning cues because they were nearest rather than
    /// because they relate.
    #[arg(long, default_value_t = DEFAULT_LINK_K)]
    pub link_k: usize,

    /// Cosine similarity a candidate must reach to be offered to the
    /// linker, 0.0-1.0.
    ///
    /// Defaulted rather than left open, unlike `--min-similarity` on a
    /// walk. A vector search cannot return nothing: without a floor, a cue
    /// on a subject the store has never covered still comes back with
    /// `--link-k` neighbours, and the classifier is then asked to rule on
    /// candidates whose only qualification is being least-far-away.
    #[arg(long, default_value_t = DEFAULT_LINK_MIN_SIMILARITY)]
    pub link_min_similarity: f32,

    // --- Individual edge type flags ---
    #[arg(long, num_args = 1..)]
    pub supersedes: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub superseded_by: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub caused: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub caused_by: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub resolves: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub resolved_by: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub contradicts: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub evidence_for: Vec<String>,

    #[arg(long, num_args = 1..)]
    pub related: Vec<String>,
}

impl AddCueArgs {
    /// Helper method to collect all individual edge flags into your target HashMap
    pub fn build_edges(&self) -> HashMap<EdgeType, Vec<String>> {
        let mut edges = HashMap::new();

        let edge_mappings = [
            (EdgeType::Supersedes, &self.supersedes),
            (EdgeType::SupersededBy, &self.superseded_by),
            (EdgeType::Caused, &self.caused),
            (EdgeType::CausedBy, &self.caused_by),
            (EdgeType::Resolves, &self.resolves),
            (EdgeType::ResolvedBy, &self.resolved_by),
            (EdgeType::Contradicts, &self.contradicts),
            (EdgeType::EvidenceFor, &self.evidence_for),
            (EdgeType::Related, &self.related),
        ];

        for (edge_type, ids) in edge_mappings {
            if !ids.is_empty() {
                edges.insert(edge_type, ids.clone());
            }
        }

        edges
    }

    /// Builds a Validity from --timeless, or --start/--end otherwise.
    pub fn build_validity(&self) -> Validity {
        if self.timeless {
            Validity::Timeless
        } else {
            Validity::Window {
                start: self.start.expect("--start is required unless --timeless"),
                end: self.end,
            }
        }
    }
}

#[derive(Args)]
pub struct AttachContextArgs {
    /// Cue to attach this context to.
    #[arg(long)]
    pub id: String,

    /// Required unless --interactive is given (enforced in the command,
    /// not by clap, since --interactive doesn't take any of these flags).
    #[arg(long, value_enum)]
    pub confidence: Option<Confidence>,

    /// Walks through gathering a source, then either lets the agent decide
    /// the rest or asks for it field by field, then previews before
    /// writing anything. All the flags below are ignored if this is set.
    #[arg(long)]
    pub interactive: bool,

    /// Repeatable.
    #[arg(long = "constraint")]
    pub constraints: Vec<String>,

    #[arg(long)]
    pub verified_by: Option<String>,

    /// Repeatable.
    #[arg(long = "owner")]
    pub owners: Vec<String>,

    /// A ground-truth source. Repeatable, one per --source.
    /// Format: origin|role|date[|text][|author]
    /// role is one of: decision-record, discussion, measurement, code, external
    /// date is RFC 3339, e.g. 2026-03-14T00:00:00Z
    /// text is optional: if omitted (or empty), origin is read as a file on
    /// disk (relative to the current directory) and its contents are used
    /// verbatim. Give text explicitly for origins that aren't files, like
    /// "slack/#backend".
    #[arg(long = "source", value_parser = parse_source)]
    pub sources: Vec<Source>,

    /// A proposition citing a source by its position among --source flags
    /// (0-indexed). Repeatable, one per --proposition.
    /// Format: text|src_idx[|current]  (current defaults to true)
    #[arg(long = "proposition", value_parser = parse_proposition)]
    pub propositions: Vec<Proposition>,
}

fn parse_source(s: &str) -> Result<Source, String> {
    let parts: Vec<&str> = s.split('|').collect();
    if parts.len() < 3 {
        return Err("expected origin|role|date[|text][|author]".to_string());
    }
    let origin = parts[0].to_string();
    let role = match parts[1] {
        "decision-record" | "decision_record" => SourceRole::DecisionRecord,
        "discussion" => SourceRole::Discussion,
        "measurement" => SourceRole::Measurement,
        "code" => SourceRole::Code,
        "external" => SourceRole::External,
        other => return Err(format!(
            "unknown role '{other}': expected decision-record, discussion, measurement, code, or external"
        )),
    };
    let date = DateTime::parse_from_rfc3339(parts[2])
        .map_err(|e| e.to_string())?
        .with_timezone(&Utc);

    let text = match parts.get(3).filter(|t| !t.is_empty()) {
        Some(t) => t.to_string(),
        None => std::fs::read_to_string(&origin).map_err(|e| {
            format!("no text given and origin '{origin}' isn't a readable file: {e}")
        })?,
    };
    let author = parts.get(4).filter(|a| !a.is_empty()).map(|a| a.to_string());

    Ok(Source { origin, author, date, role, text })
}

fn parse_proposition(s: &str) -> Result<Proposition, String> {
    let parts: Vec<&str> = s.split('|').collect();
    if parts.len() < 2 {
        return Err("expected text|src_idx[|current]".to_string());
    }
    let src = parts[1].parse::<usize>().map_err(|e| e.to_string())?;
    let current = parts.get(2).map(|s| *s != "false").unwrap_or(true);
    Ok(Proposition {
        text: parts[0].to_string(),
        src,
        current,
    })
}

#[derive(Args)]
pub struct ShowCueArgs {
    #[arg(long)]
    pub id: String,
}

#[derive(Args)]
pub struct NeighborsArgs {
    #[arg(long)]
    pub id: String,

    /// Restrict to one edge type. Shows all if omitted.
    #[arg(long = "type", value_enum)]
    pub ty: Option<EdgeType>,
}

/// When a walk becomes eligible to stop on the agent's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinRounds {
    /// Ask from round N onward, and otherwise let the agent decide.
    Fixed(usize),
    /// Never stop while the previous round kept a finding, with
    /// `CONDITIONAL_FLOOR` rounds underneath.
    Conditional,
}

/// Rounds that run before `Conditional` starts consulting progress at all.
/// Early rounds are the ones where "kept nothing" is as likely to mean a
/// poor first anchor as a finished walk, so progress isn't yet a signal
/// worth acting on.
pub const CONDITIONAL_FLOOR: usize = 2;

impl MinRounds {
    /// The two `Budget` fields this maps onto: a floor, and whether
    /// progress keeps the walk open past it.
    ///
    /// `min_rounds` is clamped to `max_rounds` — a floor above the ceiling
    /// would mean the agent is never asked whether it's done and every walk
    /// ends on `DoneReason::Budget`. Shared by `walk` and `eval run` so the
    /// same flag can't mean two different budgets.
    pub fn resolve(self, max_rounds: usize) -> (usize, bool) {
        match self {
            MinRounds::Fixed(n) => (n.min(max_rounds), false),
            MinRounds::Conditional => (CONDITIONAL_FLOOR.min(max_rounds), true),
        }
    }
}

fn parse_min_rounds(raw: &str) -> Result<MinRounds, String> {
    if raw.eq_ignore_ascii_case("conditional") {
        return Ok(MinRounds::Conditional);
    }
    raw.parse::<usize>().map(MinRounds::Fixed).map_err(|_| {
        format!("expected a number of rounds or `conditional`, got {raw:?}")
    })
}

#[derive(Args)]
pub struct WalkArgs {
    /// What the walk should try to find out.
    #[arg(long)]
    pub task: String,

    /// Overrides the model configured at `init`.
    #[arg(long)]
    pub model: Option<String>,

    #[arg(long, default_value_t = 6)]
    pub max_rounds: usize,

    /// How long the walk runs before it may stop on the agent's say-so:
    /// a number of rounds, or `conditional`.
    ///
    /// `conditional` (the default) keeps going for as long as the walk is
    /// still finding things — after any round that kept a finding it runs
    /// another without asking — with a floor of 2 rounds underneath. A
    /// plain number is a fixed floor and nothing more.
    #[arg(long, default_value = "conditional", value_parser = parse_min_rounds)]
    pub min_rounds: MinRounds,

    #[arg(long, default_value_t = 4)]
    pub beam_width: usize,

    #[arg(long, default_value_t = 20)]
    pub max_opens: usize,

    #[arg(long, default_value_t = 10)]
    pub max_descents: usize,

    /// Lets the agent read a flagged source's actual verbatim text
    /// (one extra LLM call per resolved descend, up to --max-descents) —
    /// without this, descends are only recorded as intent, nothing fetched,
    /// and extract works off paraphrases alone.
    #[arg(long)]
    pub dive: bool,

    /// Where the walk's starting points come from.
    ///
    /// `agentic` shows the judge every cue in the store and lets it choose.
    /// `ml` retrieves a shortlist first (one search per question, fused and
    /// merged) and shows the judge only that.
    ///
    /// The rendering and the prompt are identical either way — only the
    /// candidate set differs — so the two are directly comparable.
    #[arg(long, value_enum, default_value_t = Anchors::Agentic)]
    pub anchors: Anchors,

    /// How many retrieved cues the anchoring step is shown (`--anchors ml`).
    ///
    /// Ignored under `--anchors agentic`, which shows the whole store.
    ///
    /// This is the walk's recall ceiling: a cue outside the top k is only
    /// reachable if traversal passes through it from an anchor, and a cue
    /// with no edges is not reachable that way at all. Lower means a
    /// sharper shortlist and a harder floor.
    /// Unset means the default; see `resolve_k`, which is also where
    /// giving it under `--anchors agentic` is refused.
    #[arg(long)]
    pub k: Option<usize>,

    /// Cosine similarity a retrieved cue must reach to be shown, 0.0-1.0
    /// (`--anchors ml` only).
    ///
    /// Without one, retrieval always returns `--k` cues however unrelated —
    /// a vector search has no notion of "nothing matches". A floor lets it
    /// return fewer, or none, which is what makes a small --k safe: a short
    /// list otherwise reads as a selective one whether or not it is.
    ///
    /// Applies to the vector surfaces only; BM25 already returns nothing
    /// when no term matches.
    #[arg(long)]
    pub min_similarity: Option<f32>,
}

/// `knowledge search` — retrieval, observable on its own.
#[derive(Args)]
pub struct SearchArgs {
    /// What to search for. Stands in for a walk's `--task`.
    #[arg(long)]
    pub query: String,

    /// An extra query, standing in for one of the questions a walk's
    /// planner would derive from its task. Repeatable.
    ///
    /// Worth using: a real walk searches once per question, so `--query`
    /// alone is a thinner search than anchoring actually runs.
    #[arg(long = "question")]
    pub questions: Vec<String>,

    /// `ml` retrieves a shortlist. `agentic` prints the whole store
    /// listing — not a search, but exactly what the judge is handed in
    /// that mode, which is what makes the two comparable.
    #[arg(long, value_enum, default_value_t = Anchors::Ml)]
    pub anchors: Anchors,

    /// How many candidates to return. Defaults to what a walk would use.
    #[arg(long)]
    pub limit: Option<usize>,

    /// Cosine similarity floor, 0.0-1.0 — see `walk --min-similarity`.
    ///
    /// The cheapest way to pick one: run the same query with and without
    /// it and watch where the tail stops being about the question.
    #[arg(long)]
    pub min_similarity: Option<f32>,

    #[arg(long)]
    pub include_superseded: bool,
}

/// `--k` resolved against `--anchors`, refusing the combination that has no
/// meaning.
///
/// Rejected rather than ignored. `--k` is written into
/// `Budget::anchor_candidates`, which rides into the notebook and the eval
/// manifest — so accepting `--anchors agentic --k 8` would record a cut that
/// the run never applied, and a later `eval compare` would attribute a
/// difference to a knob that was inert. A sweep is only readable if every
/// recorded value was one the run actually used.
///
/// Exits through clap rather than returning an error so the message reads
/// like every other argument error, with the same exit code.
pub fn resolve_k(k: Option<usize>, anchors: Anchors) -> usize {
    refuse_under_agentic(k.is_some(), "--k", anchors);
    match k {
        // A zero shortlist anchors nothing and the walk ends immediately on
        // NoGain — indistinguishable, in the trace, from a store that held
        // nothing relevant. Refused so that outcome always means the store.
        Some(0) => Cli::command()
            .error(ErrorKind::InvalidValue, "--k must be at least 1.")
            .exit(),
        Some(k) => k,
        None => knowledge_core::notebook::default_anchor_candidates(),
    }
}

/// `--min-similarity` validated the same way, and range-checked.
///
/// Cosine similarity of L2-normalized vectors is in [-1, 1], but a floor
/// below 0 admits everything a floor of 0 would and reads as if it meant
/// something, so the accepted range is [0, 1].
pub fn resolve_min_similarity(sim: Option<f32>, anchors: Anchors) -> Option<f32> {
    refuse_under_agentic(sim.is_some(), "--min-similarity", anchors);
    if let Some(s) = sim
        && !(0.0..=1.0).contains(&s)
    {
        Cli::command()
            .error(ErrorKind::InvalidValue, "--min-similarity must be between 0.0 and 1.0.")
            .exit();
    }
    sim
}

/// Shared guard: a retrieval knob given for a mode that does no retrieving.
///
/// Refused rather than ignored — both of these are written into `Budget`,
/// which rides into the notebook and the eval manifest, so accepting one
/// here would record a setting the run never applied and let a later
/// `eval compare` credit a difference to a knob that was inert.
fn refuse_under_agentic(given: bool, flag: &str, anchors: Anchors) {
    if given && anchors == Anchors::Agentic {
        Cli::command()
            .error(
                ErrorKind::ArgumentConflict,
                format!(
                    "{flag} applies only to --anchors ml. Agentic anchoring shows the \
                     whole store, so there is nothing to narrow."
                ),
            )
            .exit();
    }
}

#[derive(Args)]
pub struct AcceptEdgeProposalArgs {
    #[arg(long)]
    pub id: String,

    /// Skips classification entirely and links with this type directly —
    /// no network call. Omit to have the store's configured LLM look at
    /// both cues and suggest a type and direction.
    #[arg(long = "type", value_enum)]
    pub ty: Option<EdgeType>,
}

#[derive(Args)]
pub struct RejectEdgeProposalArgs {
    #[arg(long)]
    pub id: String,
}

#[derive(Args)]
pub struct SourceArgs {
    #[arg(long)]
    pub id: String,

    /// Index into the cue's attached contexts (0 = first attached).
    #[arg(long)]
    pub ctx_idx: usize,

    /// Index into that context's ground_truth.
    #[arg(long)]
    pub src_idx: usize,
}
/// `knowledge eval <mode> <target> [options]`.
///
/// The target is positional on every mode so the shape stays uniform as
/// targets are added — `eval report walk` and `eval report link` differ in
/// one word, and nothing about the mode has to know which.
#[derive(Args)]
pub struct EvalArgs {
    #[command(subcommand)]
    pub mode: EvalMode,
}

#[derive(Subcommand)]
pub enum EvalMode {
    /// Run every case in a task file and index the artifacts.
    Run(EvalRunArgs),
    /// Run a grid of configurations under one label. Not implemented.
    Sweep(EvalStubArgs),
    /// Moved: the judge is a target, so use `eval run judge`.
    Judge(EvalStubArgs),
    /// Aggregate a saved label.
    Report(EvalReportArgs),
    /// Two labels, side by side.
    Compare(EvalCompareArgs),
}

/// What is being evaluated. One variant today; the harness itself is
/// generic over this, so a second is an `impl Evaluable` block and a line
/// here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum EvalTarget {
    Walk,
    /// The context ablation and the rubric — see `knowledge-judge`. Runs a
    /// walk per task first, so every walk flag below applies to it.
    Judge,
}

#[derive(Args)]
pub struct EvalRunArgs {
    #[arg(value_enum)]
    pub target: EvalTarget,

    /// JSON file holding an array of cases.
    #[arg(long)]
    pub tasks: PathBuf,

    /// How many times to run each case. Re-running an existing label adds
    /// this many more runs rather than replacing what's there.
    #[arg(long, default_value_t = 1)]
    pub runs: usize,

    /// Names the directory these runs are indexed under, and the thing
    /// `report` and `compare` refer to.
    #[arg(long)]
    pub label: String,

    /// Overrides the model configured at `init`.
    #[arg(long)]
    pub model: Option<String>,

    #[arg(long, default_value_t = 6)]
    pub max_rounds: usize,

    /// A number of rounds, or `conditional` — see `walk --min-rounds`.
    #[arg(long, default_value = "conditional", value_parser = parse_min_rounds)]
    pub min_rounds: MinRounds,

    #[arg(long, default_value_t = 4)]
    pub beam_width: usize,

    #[arg(long, default_value_t = 20)]
    pub max_opens: usize,

    #[arg(long, default_value_t = 10)]
    pub max_descents: usize,

    /// Lets the agent read flagged sources verbatim — see `walk --dive`.
    #[arg(long)]
    pub dive: bool,

    /// Where each run's starting points come from — see `walk --anchors`.
    ///
    /// Recorded per run in the manifest, so two labels run with different
    /// values are directly comparable with `eval compare`.
    #[arg(long, value_enum, default_value_t = Anchors::Agentic)]
    pub anchors: Anchors,

    /// How many retrieved cues the anchoring step is shown (`--anchors ml`).
    ///
    /// Ignored under `--anchors agentic`, which shows the whole store.
    ///
    /// This is the walk's recall ceiling: a cue outside the top k is only
    /// reachable if traversal passes through it from an anchor, and a cue
    /// with no edges is not reachable that way at all. Lower means a
    /// sharper shortlist and a harder floor.
    /// Unset means the default; see `resolve_k`, which is also where
    /// giving it under `--anchors agentic` is refused.
    #[arg(long)]
    pub k: Option<usize>,

    /// Cosine similarity a retrieved cue must reach to be shown, 0.0-1.0
    /// (`--anchors ml` only).
    ///
    /// Without one, retrieval always returns `--k` cues however unrelated —
    /// a vector search has no notion of "nothing matches". A floor lets it
    /// return fewer, or none, which is what makes a small --k safe: a short
    /// list otherwise reads as a selective one whether or not it is.
    ///
    /// Applies to the vector surfaces only; BM25 already returns nothing
    /// when no term matches.
    #[arg(long)]
    pub min_similarity: Option<f32>,

    // ── judge only ──────────────────────────────────────────────────────
    /// Which halves of the judge run: the coding ablation, the notebook
    /// rubric, or both. Required for `--target judge`, and refused for
    /// `walk`, which has no halves.
    #[arg(long = "type", value_enum)]
    pub judge_type: Option<JudgeType>,

    /// The coding agent, by preset name — `claude`.
    ///
    /// Required whenever an ablation arm will run, and validated before the
    /// first walk: discovering there is no agent *after* walking every task
    /// and poisoning every notebook is real money spent on an error.
    ///
    /// For a harness with no preset, use `--coder-cmd`. `--list-coders`
    /// prints what each preset expands to.
    #[arg(long, conflicts_with = "coder_cmd")]
    pub coder: Option<String>,

    /// The coding agent as a command line, for anything without a preset.
    ///
    /// `{prompt}` marks where the prompt goes; `{context}` and `{task}` are
    /// available separately. With none of them the prompt is written to the
    /// agent's stdin instead.
    ///
    ///     --coder-cmd 'my-agent --repo . {prompt}'
    #[arg(long)]
    pub coder_cmd: Option<String>,

    /// The reviewing agent, by preset name. Defaults to a single LLM call
    /// rather than an agent — see `--reviewer-cmd`.
    #[arg(long, conflicts_with = "reviewer_cmd")]
    pub reviewer: Option<String>,

    /// The reviewing agent as a command line.
    ///
    /// Given either this or `--reviewer`, each patch is judged by an agent
    /// that can read the codebase, in a clone of its own. Without them,
    /// review is one LLM call that sees the diff and a file listing.
    #[arg(long)]
    pub reviewer_cmd: Option<String>,

    /// Model the coding and reviewing *agents* run on.
    ///
    /// Defaults to `sonnet`. Pinned rather than inherited from the harness's
    /// own default, so two labels stay comparable and the model a run used
    /// is recorded in the manifest instead of being whatever the account was
    /// set to that day.
    ///
    /// Distinct from `--reviewer-model`, which is the store provider's model
    /// for the rubric and the single-call reviewer.
    #[arg(long)]
    pub agent_model: Option<String>,

    /// Print the known agent presets and what they expand to, then exit.
    #[arg(long)]
    pub list_coders: bool,

    /// Seconds one coding agent gets before it is killed.
    #[arg(long, default_value_t = 1200)]
    pub coder_timeout: u64,

    /// The repository the agents work in. Defaults to the store root — the
    /// project the `.knowledge` store describes.
    #[arg(long)]
    pub repo: Option<PathBuf>,

    /// The commit every run starts from. Defaults to the repo's `HEAD`,
    /// resolved once so a mid-eval commit can't move it.
    #[arg(long)]
    pub base: Option<String>,

    /// Where the agents' throwaway clones land. Defaults to the system temp
    /// directory, which may be smaller than the eval needs.
    #[arg(long)]
    pub work_dir: Option<PathBuf>,

    /// A path removed from every agent checkout before it runs. Repeatable.
    ///
    /// `.knowledge` and `.claude` are always removed — the store is the
    /// ablation's own answer key, and `CLAUDE.md` is where the same
    /// decisions tend to get written down a second time.
    ///
    /// This is for the rest: documentation that records what your cues
    /// record. A repo whose `DECISIONS.md` explains the choice the store
    /// explains gives every arm that context, `no_data` included, and the
    /// grid then measures prompt length. Another harness's context
    /// directory goes here too.
    ///
    ///     --exclude DECISIONS.md --exclude INCIDENTS.md --exclude .cursor
    #[arg(long = "exclude")]
    pub excludes: Vec<String>,

    /// Don't read token usage out of what the agent printed.
    #[arg(long)]
    pub no_usage: bool,

    /// The rubric to score notebooks against.
    #[arg(long)]
    pub rubric: Option<PathBuf>,

    /// Overrides the model used for reviewing patches and scoring notebooks.
    #[arg(long)]
    pub reviewer_model: Option<String>,

    /// How many runs to have in flight at once. 1 (the default) is
    /// sequential.
    ///
    /// The walks are waiting on the provider, not on this machine, so a
    /// few at a time is most of the win. The ceiling that binds is the
    /// provider's rate limit, which they all share — past a handful the
    /// extra runs buy 429s and backoff rather than speed. Rate limits are
    /// retried indefinitely, so raising this trades a slower per-run time
    /// for a faster wall clock, never a failure.
    ///
    /// Above 1 the per-walk detail is suppressed: rounds and opens from
    /// several walks interleaved into one stream describe no walk at all.
    #[arg(long, default_value_t = 1)]
    pub concurrency: usize,
}

#[derive(Args)]
pub struct EvalReportArgs {
    #[arg(value_enum)]
    pub target: EvalTarget,

    #[arg(long)]
    pub label: String,
}

#[derive(Args)]
pub struct EvalCompareArgs {
    #[arg(value_enum)]
    pub target: EvalTarget,

    /// The baseline side, as `label` or `label:arm`.
    ///
    /// A judge label holds four arms and a rubric pass under one name, so a
    /// bare label compares all of it and a suffix picks one part out:
    /// `baseline:walk` against `baseline:poisoned` asks whether stale
    /// context hurt, `baseline:walk` against `v2:walk` asks whether a change
    /// helped. Arms are `no_data`, `all_data`, `walk`, `poisoned`, `review`.
    pub a: String,

    /// The change side, in the same form as `a`.
    pub b: String,
}

/// Modes whose command-line shape is settled but whose behaviour isn't
/// built yet. They take a target and nothing else on purpose: the flags
/// belong to the feature, and inventing them now would fix a shape before
/// there's anything to hold it up.
#[derive(Args)]
pub struct EvalStubArgs {
    #[arg(value_enum)]
    pub target: EvalTarget,
}
