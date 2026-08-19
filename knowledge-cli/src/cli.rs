use clap::{Args, Parser, Subcommand, ValueEnum};
use chrono::{DateTime, Utc};
use knowledge_core::context::{Confidence, Proposition, Source, SourceRole};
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
    /// Score saved runs with an LLM judge. Not implemented.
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

    /// The label to read as the baseline.
    pub a: String,

    /// The label to read as the change.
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
