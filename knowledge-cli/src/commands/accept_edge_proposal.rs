use std::io;
use std::path::Path;

use knowledge_agent::LlmClient;
use knowledge_core::render;
use knowledge_core::{Actor, EdgeProposal, EdgeType, Knowledge};

pub enum Classification {
    Related { from: String, to: String, ty: EdgeType, why: String },
    NotRelated { why: String },
}

/// Asks the agent how (if at all) `proposal.a`/`proposal.b` relate, given
/// their full rendered context (claim, propositions, sources, existing
/// edges — so it can notice a duplicate and abstain). Shared by the
/// standalone `accept-edge-proposal` command and `walk`'s inline review, so
/// both go through the exact same validation (only `related`/`ty`/`why` are
/// trusted from the model; `from` must be one of the two real ids or this
/// errors rather than silently guessing a direction).
pub async fn classify(
    knowledge: &Knowledge,
    client: &LlmClient,
    proposal: &EdgeProposal,
) -> io::Result<Classification> {
    let a_cue = knowledge.load_cue(&proposal.a)?;
    let a_ctxs = knowledge.get_context(&proposal.a)?;
    let a_edges = knowledge.neighbors(&proposal.a, None)?;
    let a_md = render::context(&a_cue, &a_ctxs, &a_edges, render::Layout::Table);

    let b_cue = knowledge.load_cue(&proposal.b)?;
    let b_ctxs = knowledge.get_context(&proposal.b)?;
    let b_edges = knowledge.neighbors(&proposal.b, None)?;
    let b_md = render::context(&b_cue, &b_ctxs, &b_edges, render::Layout::Table);

    let suggestion =
        knowledge_agent::classify_relationship(client, &proposal.a, &a_md, &proposal.b, &b_md, &proposal.why)
            .await
            .map_err(|e| io::Error::other(e.to_string()))?;

    if !suggestion.related {
        return Ok(Classification::NotRelated { why: suggestion.why });
    }

    let from = if suggestion.from == proposal.a {
        proposal.a.clone()
    } else if suggestion.from == proposal.b {
        proposal.b.clone()
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "agent returned an unrecognized cue id ({}) as the edge direction — try again, or pass --type to skip classification",
                suggestion.from
            ),
        ));
    };
    let to = if from == proposal.a { proposal.b.clone() } else { proposal.a.clone() };

    Ok(Classification::Related { from, to, ty: suggestion.ty, why: suggestion.why })
}

pub async fn accept_edge_proposal(root: &Path, id: &str, ty: Option<EdgeType>) -> io::Result<()> {
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    let proposal = knowledge.load_edge_proposal(id)?;

    let (from, to, ty) = match (ty, &proposal.suggested) {
        // The cheap override path — no network call at all.
        (Some(ty), _) => (proposal.a.clone(), proposal.b.clone(), ty),
        // Already classified when it was filed, by the write-time linker.
        // Re-asking would pay twice for one answer and could get a different
        // one, which would make the listing the reviewer decided from a
        // description of an edge other than the one written.
        //
        // `from` is validated against the pair here rather than trusted from
        // the file: it was checked before the proposal was written, but a
        // proposal is a durable artifact that can be hand-edited between then
        // and now, and this is the last point before `link`.
        (None, Some(s)) if s.from == proposal.a || s.from == proposal.b => {
            let to =
                if s.from == proposal.a { proposal.b.clone() } else { proposal.a.clone() };
            println!("Accepting the linker's suggestion: {} --{}--> {to}", s.from, s.ty.label());
            (s.from.clone(), to, s.ty)
        }
        _ => {
            let provider_cfg = knowledge.provider_config()?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "no provider configured for this store — run `knowledge init --provider <openai|anthropic> --api-key <key> --model <model>` first, or pass --type to accept without asking the LLM",
                )
            })?;
            let client = LlmClient::new(&provider_cfg)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;

            match classify(&knowledge, &client, &proposal).await? {
                Classification::NotRelated { why } => {
                    println!("The agent doesn't think these need an edge: {why}");
                    println!(
                        "Use `reject-edge-proposal --id {id}` to drop it, or accept again with an explicit --type to force it anyway."
                    );
                    return Ok(());
                }
                Classification::Related { from, to, ty, why } => {
                    println!("Agent suggests: {from} --{}--> {to}\n  {why}", ty.label());
                    (from, to, ty)
                }
            }
        }
    };

    knowledge.link(&from, ty, &to)?;
    knowledge.delete_edge_proposal(id)?;
    println!("Linked {from} -{}-> {to}", ty.label());
    Ok(())
}
