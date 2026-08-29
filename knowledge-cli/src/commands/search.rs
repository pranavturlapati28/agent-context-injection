//! `knowledge search` — what the walk's anchoring step would be shown.
//!
//! Retrieval is otherwise only observable through a walk, which costs an
//! LLM call per phase and mixes the judge's opinion into whatever you were
//! trying to look at. This runs the same retrieval and stops, so "is the
//! right cue even in the shortlist?" is answerable for free.
//!
//! Both modes are here on purpose. `--anchors agentic` prints the entire
//! store listing — which is not a search, it is exactly what
//! `select_anchors` is handed in that mode, and being able to put the two
//! side by side is the point.
//!
//! One thing this deliberately surfaces that a walk cannot: **rank**.
//! `render::cue_index` sorts by validity date and discards the order it was
//! given, so by the time a shortlist reaches the judge its ranking is gone.
//! Here it is the primary axis, because when retrieval is wrong the rank is
//! usually where you can see it.

use std::path::Path;

use knowledge_core::render::{self, CueIndexOptions, one_line};
use knowledge_core::{Actor, Cue, Knowledge};
use knowledge_embed::search::interleave;
use knowledge_embed::{CueIndex, Embedder, Hit, Part, SearchParams, Surface};

use crate::cli::SearchArgs;
use crate::display;
use crate::retrieve::ANCHOR_CANDIDATES;

pub async fn search(root: &Path, args: &SearchArgs) -> anyhow::Result<()> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let cues = knowledge.list_cues()?;

    let opts = CueIndexOptions { include_superseded: args.include_superseded, ..Default::default() };

    if args.anchors == knowledge_core::Anchors::Agentic {
        // Not a search. This is the whole listing, which is the entire
        // point of the comparison — one of these is what the judge sees.
        display::print(&render::cue_index(&cues, &opts));
        println!("\nanchors: agentic — every cue above is offered to the judge.");
        return Ok(());
    }

    // Same catch-up pass the walk runs, so what's printed reflects the cue
    // files rather than whatever the index last happened to hold.
    if let Some(result) = crate::commands::index::reconcile(root, &cues).await
        && let Some(line) = crate::commands::index::describe(&result)
    {
        println!("{line}");
    }

    let index = CueIndex::init(root).await?;
    let embedder = Embedder::load().await?;
    let params = SearchParams {
        include_superseded: args.include_superseded,
        min_similarity: crate::cli::resolve_min_similarity(args.min_similarity, args.anchors),
        ..SearchParams::default()
    };
    let limit = args.limit.unwrap_or(ANCHOR_CANDIDATES);

    // Spelled out rather than calling `search_many`, which returns ids
    // only: the per-query `Hit`s carry which surfaces fired and the row
    // that matched, and that provenance is most of what this command is
    // for. The merge itself is still `interleave`, the same function the
    // walk goes through, so the ordering shown is the ordering used.
    let mut queries: Vec<&str> = vec![args.query.as_str()];
    queries.extend(args.questions.iter().map(String::as_str));

    let mut per_query: Vec<Vec<Hit>> = Vec::with_capacity(queries.len());
    for query in &queries {
        per_query.push(index.search(query, &embedder, &params).await?);
    }
    let ranked: Vec<Vec<String>> =
        per_query.iter().map(|hits| hits.iter().map(|h| h.cue_id.clone()).collect()).collect();
    let shortlist = interleave(&ranked, limit);

    display::print(&listing(&shortlist, &per_query, &cues, &queries, limit));
    Ok(())
}

/// The best hit for a cue across every query, and which query found it.
fn best_for<'h>(cue_id: &str, per_query: &'h [Vec<Hit>]) -> Option<(usize, usize, &'h Hit)> {
    per_query
        .iter()
        .enumerate()
        .filter_map(|(qi, hits)| {
            hits.iter().position(|h| h.cue_id == cue_id).map(|rank| (qi, rank, &hits[rank]))
        })
        .min_by_key(|(_, rank, _)| *rank)
}

fn surfaces(hit: &Hit) -> String {
    let names: Vec<&str> = hit
        .surfaces
        .iter()
        .map(|s| match s {
            Surface::DenseClaim => "dense-claim",
            Surface::DenseProposition => "dense-prop",
            Surface::LexicalClaim => "bm25-claim",
            Surface::LexicalProposition => "bm25-prop",
        })
        .collect();
    names.join(", ")
}

fn listing(
    shortlist: &[String],
    per_query: &[Vec<Hit>],
    cues: &[Cue],
    queries: &[&str],
    limit: usize,
) -> String {
    let by_id: std::collections::HashMap<&str, &Cue> =
        cues.iter().map(|c| (c.id.as_str(), c)).collect();

    let mut out = vec![
        format!(
            "## Search — *{} of {} cues* · {} quer{}",
            shortlist.len(),
            cues.len(),
            queries.len(),
            if queries.len() == 1 { "y" } else { "ies" }
        ),
        String::new(),
    ];

    if shortlist.is_empty() {
        out.push("*nothing retrieved* — the index may be empty; try `knowledge reindex`".into());
        return out.join("\n");
    }

    for (i, id) in shortlist.iter().enumerate() {
        let Some(cue) = by_id.get(id.as_str()) else {
            // In the index but not on disk. The walk drops these silently;
            // here it's worth seeing, since it means the index is stale.
            out.push(format!("* **{}.** `{id}` — *indexed but not on disk*", i + 1));
            continue;
        };
        out.push(format!(
            "* **{}.** `{}` **{}** · {} — {}",
            i + 1,
            cue.id,
            cue.kind.as_str(),
            cue.status.as_str(),
            one_line(&cue.claim),
        ));

        if let Some((qi, rank, hit)) = best_for(id, per_query) {
            // Two spaces, not four: termimad reads four as a code block.
            out.push(format!(
                "  * rank {} on Q{qi} · found by {}",
                rank + 1,
                surfaces(hit)
            ));
            // The payoff of indexing propositions separately — this says
            // *why* the cue surfaced, which the claim alone cannot.
            if hit.best.part != Part::Claim {
                out.push(format!("  * matched: *{}*", one_line(&hit.best.search_text)));
            }
        }
    }

    out.push(String::new());
    if shortlist.len() < limit {
        // Only reachable with a floor set, or on a store smaller than the
        // limit. Either way "fewer than asked for" is the informative part.
        out.push(format!("*{} of {limit} requested.*", shortlist.len()));
    }
    if shortlist.len() == limit {
        out.push(format!(
            "*Capped at {limit}. A cue below the cut is unreachable for a walk \
             unless traversal happens to pass through it.*"
        ));
    }
    out.push(
        "*Order shown is retrieval rank. `walk` re-sorts by date before the judge sees it.*"
            .to_string(),
    );
    out.join("\n")
}
