use std::collections::HashMap;
use std::io::{self, IsTerminal};
use std::path::Path;

use sha2::{Digest, Sha256};

use chrono::Utc;
use knowledge_agent::LlmClient;
use knowledge_core::notebook::{Budget, Env};
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::{Actor, Anchors, EdgeProposal, EdgeType, Knowledge, Notebook, TraceEvent};
use knowledge_walk::commands::walk::walk_with;
use knowledge_walk::llm::{HttpJudge, PROMPT_VERSION};
use knowledge_walk::observer::WalkObserver;
use knowledge_walk::retriever::{Retriever, WholeStore};

use crate::cli::WalkArgs;
use crate::retrieve;
use crate::commands::accept_edge_proposal::{classify, Classification};
use crate::interactive::prompt;
use crate::progress::WalkProgress;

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

/// Runs the walk, with the live progress display when there's a terminal
/// for it to draw into.
///
/// Generic over the retriever purely so `--anchors` selects an
/// implementation without duplicating this two-armed block once per mode.
/// The arms still differ only in who's watching, which is the one thing
/// this was ever about.
async fn run<R: Retriever>(
    root: &Path,
    args: &WalkArgs,
    judge: HttpJudge,
    env: Env,
    budget: Budget,
    retriever: &R,
) -> anyhow::Result<Notebook> {
    // `None` when stderr is piped: there's nothing to animate into a file,
    // and a run without a terminal should behave exactly as it did before
    // the progress display existed — warnings straight to stderr, nothing
    // else.
    match WalkProgress::new() {
        Some(progress) => {
            // `Arc` so the retry notices from inside the LLM client can
            // reach the same display the walk is drawing into. Without it a
            // "rate limited, waiting 20s" would `eprintln!` straight over
            // whichever pinned line was mid-redraw.
            let progress = std::sync::Arc::new(progress);
            let judge = {
                let sink = std::sync::Arc::clone(&progress);
                judge.with_notices(std::sync::Arc::new(move |m: &str| sink.warn(m)))
            };
            let result = walk_with(
                root,
                args.task.clone(),
                budget,
                &judge,
                env,
                args.dive,
                retriever,
                &*progress,
            )
            .await;
            // Before unwrapping the error: a failed walk still has to take
            // its pinned lines down, or the message prints under a spinner
            // that never stops.
            progress.finish();
            result
        }
        None => {
            walk_with(root, args.task.clone(), budget, &judge, env, args.dive, retriever, &())
                .await
        }
    }
}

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
    // Before anything is walked: a cue added or edited since the last walk
    // is otherwise invisible to search. A settled store never loads the
    // model, so this is close to free in the common case.
    if let Some(result) = crate::commands::index::reconcile(root, &cues).await
        && let Some(line) = crate::commands::index::describe(&result)
    {
        println!("{line}");
    }

    let index_text = render::cue_index(&cues, &CueIndexOptions::default());
    let store_index_hash =
        Sha256::digest(index_text.as_bytes()).iter().map(|b| format!("{:02x}", b)).collect();

    let env = Env {
        model: provider_cfg.model.clone().unwrap_or_default(),
        prompt_version: PROMPT_VERSION.to_string(),
        store_cue_count: cues.len(),
        store_index_hash,
    };
    let (min_rounds, require_progress) = args.min_rounds.resolve(args.max_rounds);
    let budget = Budget {
        min_rounds,
        require_progress,
        max_rounds: args.max_rounds,
        beam_width: args.beam_width,
        max_opens: args.max_opens,
        max_descents: args.max_descents,
        anchor_candidates: crate::cli::resolve_k(args.k, args.anchors),
        anchor_min_similarity: crate::cli::resolve_min_similarity(
            args.min_similarity,
            args.anchors,
        ),
    };

    let nb = match args.anchors {
        Anchors::Agentic => run(root, args, judge, env, budget, &WholeStore).await,
        Anchors::Ml => {
            // Opened before the walk rather than inside it so a missing
            // index or a failed model download is reported as itself,
            // rather than surfacing several LLM calls in as a walk that
            // mysteriously anchored on nothing.
            let retriever = retrieve::SearchRetriever::open(root)
                .await
                .map_err(|e| io::Error::other(format!("--anchors ml: {e}")))?;
            run(root, args, judge, env, budget, &retriever).await
        }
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
            walk_id: Some(nb.walk_id.clone()),
            noticed_at: Utc::now(),
            // A walk's note says two cues *seem* related; it was never asked
            // which way or of what type, so there is nothing to carry and
            // review still has to classify. See `crate::linker` for the
            // proposals that do arrive pre-classified.
            suggested: None,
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
