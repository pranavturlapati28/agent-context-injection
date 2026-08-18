use std::collections::HashMap;
use std::io::{self, IsTerminal};
use std::path::Path;

use sha2::{Digest, Sha256};

use chrono::Utc;
use knowledge_agent::LlmClient;
use knowledge_core::notebook::{Budget, Env};
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::{Actor, EdgeProposal, EdgeType, Knowledge, TraceEvent};
use knowledge_walk::commands::walk::walk_with;
use knowledge_walk::llm::HttpJudge;

use crate::cli::{CONDITIONAL_FLOOR, MinRounds, WalkArgs};
use crate::commands::accept_edge_proposal::{classify, Classification};
use crate::interactive::prompt;
use crate::progress::WalkProgress;

/// Bumped whenever a judge prompt changes shape. Traces carry this in
/// `Env`, and aggregates over a mix of versions are meaningless.
///
/// * v2 — store-grounded planner, per-question coverage in the view,
///   extract's don't-repeat-yourself rule.
/// * v3 — the store sample demoted to vocabulary-only (v2's planner wrote
///   questions about whatever was in the sample), and anchors made to name
///   the question they serve.
/// * v4-reachability — the scorer is given each candidate's claim (it saw
///   only ids and edge labels before) and a count of that candidate's
///   unopened neighbours, and told to score a route as well as a
///   destination.
/// * v5-reachability — adds each candidate's kind/status to the listing,
///   and requires a one-sentence `why` per score, recorded in the trace.
/// * v6-reachability — the candidate id leads its listing entry and is
///   labelled (v5 opened with the cue it was reached from, and the judge
///   returned that one), and the planner must ask one question about
///   current state so a walk doesn't stop at the diagnosis.
/// * v7-reachability — the planner marks its current-state question so
///   walk() can check the provenance of what answers it, and extract is
///   told that scope caveats and non-answers are not findings.
///
/// That last one is named rather than numbered on purpose. The
/// `score-prompt-v4` branch forked from v3 and has its own v4..v6 meaning
/// entirely different things, so a trace tagged plain "v4" would not say
/// which of the two experiments produced it — which is the whole reason
/// `Env` carries this field.
const PROMPT_VERSION: &str = "v7-reachability";

const EDGE_TYPES: [EdgeType; 9] = [
    EdgeType::Supersedes,
    EdgeType::SupersededBy,
    EdgeType::Caused,
    EdgeType::CausedBy,
    EdgeType::Resolves,
    EdgeType::ResolvedBy,
    EdgeType::Contradicts,
    EdgeType::EvidenceFor,
    EdgeType::Related,
];

pub async fn walk_cmd(root: &Path, args: &WalkArgs) -> io::Result<()> {
    let knowledge = Knowledge::open(root, Actor::Walker)?;

    let mut provider_cfg = knowledge.provider_config()?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "no provider configured for this store — run `knowledge init --provider <openai|anthropic> --api-key <key> --model <model>` first",
        )
    })?;
    if let Some(model) = &args.model {
        provider_cfg.model = Some(model.clone());
    }

    let judge = HttpJudge::new(&provider_cfg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;

    let cues = knowledge.list_cues()?;
    let index_text = render::cue_index(&cues, &CueIndexOptions::default());
    let store_index_hash =
        Sha256::digest(index_text.as_bytes()).iter().map(|b| format!("{:02x}", b)).collect();

    let env = Env {
        model: provider_cfg.model.clone().unwrap_or_default(),
        prompt_version: PROMPT_VERSION.to_string(),
        store_cue_count: cues.len(),
        store_index_hash,
    };
    let (min_rounds, require_progress) = match args.min_rounds {
        MinRounds::Fixed(n) => (n, false),
        MinRounds::Conditional => (CONDITIONAL_FLOOR, true),
    };
    let budget = Budget {
        // Clamped: a floor above max_rounds would mean the agent is never
        // asked at all and every walk ends on Budget.
        min_rounds: min_rounds.min(args.max_rounds),
        require_progress,
        max_rounds: args.max_rounds,
        beam_width: args.beam_width,
        max_opens: args.max_opens,
        max_descents: args.max_descents,
    };

    // `None` when stderr is piped: there's nothing to animate into a file,
    // and a run without a terminal should behave exactly as it did before
    // the progress display existed — warnings straight to stderr, nothing
    // else. The two arms differ only in who's watching.
    let nb = match WalkProgress::new() {
        Some(progress) => {
            let result =
                walk_with(root, args.task.clone(), budget, &judge, env, args.dive, &progress).await;
            // Before unwrapping the error: a failed walk still has to take
            // its pinned lines down, or the message prints under a spinner
            // that never stops.
            progress.finish();
            result
        }
        None => walk_with(root, args.task.clone(), budget, &judge, env, args.dive, &()).await,
    }
    .map_err(|e| io::Error::other(e.to_string()))?;

    let missing_edges: Vec<(&String, &String, &String)> = nb
        .trace
        .iter()
        .filter_map(|t| match &t.event {
            TraceEvent::MissingEdge { a, b, why } => Some((a, b, why)),
            _ => None,
        })
        .collect();
    // Always persisted first, regardless of what happens next — if the
    // interactive review below gets interrupted partway (Ctrl-C, stdin
    // closed), whatever it hasn't resolved yet is still safely on disk for
    // `list`/`accept`/`reject-edge-proposal` later.
    let mut proposals: Vec<EdgeProposal> = Vec::new();
    for (idx, (a, b, why)) in missing_edges.iter().enumerate() {
        let proposal = EdgeProposal {
            id: format!("{}-{idx}", nb.walk_id),
            a: (*a).clone(),
            b: (*b).clone(),
            why: (*why).clone(),
            walk_id: nb.walk_id.clone(),
            noticed_at: Utc::now(),
        };
        knowledge.save_edge_proposal(&proposal)?;
        proposals.push(proposal);
    }

    let mut contexts = HashMap::new();
    for entry in &nb.entries {
        if contexts.contains_key(&entry.cue_id) {
            continue;
        }
        contexts.insert(entry.cue_id.clone(), knowledge.get_context(&entry.cue_id)?);
    }
    crate::display::print(&render::notebook(&nb, &contexts));

    knowledge.save_trace(&nb)?;
    println!("Saved trace {}", nb.walk_id);

    if !proposals.is_empty() {
        if io::stdin().is_terminal() {
            println!(
                "\n{} edge proposal{} — reviewing now (Ctrl-D to defer the rest):",
                proposals.len(),
                if proposals.len() == 1 { "" } else { "s" }
            );
            // Edge-proposal classification isn't a walk operation, so it
            // goes through knowledge-agent directly — a second, separate
            // client from the one `walk()` used, cheap to construct (no
            // network call happens until a request is actually made).
            let client = LlmClient::new(&provider_cfg)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            // The walk's writes above are the walker's; the accept/reject
            // decisions below are the operator's. Same store, different
            // attribution — otherwise every hand-approved edge would read
            // back as something the walker did on its own.
            let mut knowledge = knowledge.with_actor(Actor::Cli);
            for proposal in &proposals {
                review_proposal(&mut knowledge, &client, proposal).await?;
            }
        } else {
            println!(
                "{} edge proposal{} recorded — run `knowledge list-edge-proposals` to review",
                proposals.len(),
                if proposals.len() == 1 { "" } else { "s" }
            );
        }
    }

    Ok(())
}

/// Prints one proposal and drives Y/n/c to resolution, deleting the
/// proposal file on either accept or reject. On stdin closing (Ctrl-D) it
/// just returns, leaving that proposal (and any after it) pending on disk.
async fn review_proposal(
    knowledge: &mut Knowledge,
    client: &LlmClient,
    proposal: &EdgeProposal,
) -> io::Result<()> {
    crate::display::print(&format!(
        "### `{}` ~ `{}`\n\n{}",
        proposal.a,
        proposal.b,
        proposal.why.split_whitespace().collect::<Vec<_>>().join(" ")
    ));

    loop {
        let Some(answer) = prompt("[Y]es / [n]o / [c]hoose type > ")? else { return Ok(()) };
        match answer.to_lowercase().as_str() {
            "" | "y" | "yes" => {
                match classify(knowledge, client, proposal).await? {
                    Classification::NotRelated { why } => {
                        println!("Agent doesn't think these need an edge: {why}");
                        println!(
                            "Leaving it pending — `knowledge reject-edge-proposal --id {}` if you agree.",
                            proposal.id
                        );
                    }
                    Classification::Related { from, to, ty, why } => {
                        crate::display::print(&format!(
                            "**suggested:** `{from}` —*{}*→ `{to}`\n\n> {why}",
                            ty.label()
                        ));
                        knowledge.link(&from, ty, &to)?;
                        knowledge.delete_edge_proposal(&proposal.id)?;
                        println!("Linked {from} -{}-> {to}", ty.label());
                    }
                }
                return Ok(());
            }
            "n" | "no" => {
                knowledge.delete_edge_proposal(&proposal.id)?;
                println!("Rejected.");
                return Ok(());
            }
            "c" | "choose" => {
                let Some(ty) = prompt_edge_type()? else { continue };
                let (from, to) = (proposal.a.clone(), proposal.b.clone());
                knowledge.link(&from, ty, &to)?;
                knowledge.delete_edge_proposal(&proposal.id)?;
                println!("Linked {from} -{}-> {to}", ty.label());
                return Ok(());
            }
            _ => println!("Please answer y, n, or c."),
        }
    }
}

fn prompt_edge_type() -> io::Result<Option<EdgeType>> {
    // Built from EDGE_TYPES so the menu can't drift out of step with the
    // array the answer indexes into.
    let mut menu = String::from("|:-|:-|:-|:-|\n");
    for (row, chunk) in EDGE_TYPES.chunks(4).enumerate() {
        menu.push('|');
        for (col, ty) in chunk.iter().enumerate() {
            menu.push_str(&format!("**{})** *{}*|", row * 4 + col + 1, ty.label()));
        }
        // Markdown tables want a fixed column count; the last row is short.
        for _ in chunk.len()..4 {
            menu.push('|');
        }
        menu.push('\n');
    }
    menu.push_str("|-|-|-|-|\n\n*direction is always* `a` → `b` *as shown above*");
    crate::display::print(&menu);
    let Some(answer) = prompt("type (1-9) > ")? else { return Ok(None) };
    match answer.parse::<usize>() {
        Ok(n) if (1..=9).contains(&n) => Ok(Some(EDGE_TYPES[n - 1])),
        _ => {
            println!("Not a number 1-9.");
            Ok(None)
        }
    }
}
