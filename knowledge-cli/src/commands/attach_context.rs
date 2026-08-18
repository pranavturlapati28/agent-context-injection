use std::io;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use knowledge_agent::{suggest_context, LlmClient};
use knowledge_core::context::{Confidence, Context, Meta, Proposition, Source, SourceRole};
use knowledge_core::cue::{Cue, Kind, Status};
use knowledge_core::render;
use knowledge_core::Actor;
use knowledge_core::Knowledge;

use crate::cli::AttachContextArgs;
use crate::interactive::{prompt, prompt_default, prompt_yes_no};

/// Decision/Invariant cues are "currently in effect" claims — Open means
/// "not yet backed by evidence," and once evidence lands they belong at
/// Active (Superseded is how they later retire, not Open). Automatic and
/// unconditional: attaching context is exactly the event that makes an
/// open Decision/Invariant become active, so there's no case where you'd
/// want to attach real evidence and have it stay Open. Everything else
/// (Incident/OpenIssue/Fix/Observation) uses the separate Open/Resolved
/// lifecycle, where resolution is its own explicit judgment call —
/// attaching evidence to an open incident doesn't imply it, so those are
/// left untouched here. Returns whether it actually promoted anything.
fn promote_if_active_lifecycle(cue: &mut Cue) -> bool {
    if cue.status == Status::Open && matches!(cue.kind, Kind::Decision | Kind::Invariant) {
        cue.status = Status::Active;
        true
    } else {
        false
    }
}

pub fn attach_context(root: &PathBuf, args: &AttachContextArgs) -> io::Result<()> {
    let Some(confidence) = args.confidence else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--confidence is required unless --interactive is given",
        ));
    };
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    let mut cue = knowledge.load_cue(&args.id)?;

    let context = Context {
        cue_id: String::new(), // stamped by attach_context
        meta: Meta {
            confidence,
            constraints: args.constraints.clone(),
            verified_by: args.verified_by.clone(),
            owners: args.owners.clone(),
            written_at: Utc::now(),
        },
        propositions: args.propositions.clone(),
        ground_truth: args.sources.clone(),
    };

    knowledge.attach_context(&mut cue, context)?;
    let promoted = promote_if_active_lifecycle(&mut cue);
    let kind = cue.kind;
    knowledge.update_cue(cue)?;
    println!("Attached context to cue {}", args.id);
    if promoted {
        println!("Cue {} is a {kind:?} that now has evidence — promoted to active", args.id);
    }
    Ok(())
}

/// Gathers a context for `id` interactively: source(s) first, then either
/// the agent or the user fills in the rest, then a preview before writing
/// anything. Returns whether a context actually got attached — `false`
/// covers "user said no at the preview" and "stdin closed partway" alike,
/// both just meaning nothing got written.
pub async fn attach_context_interactive(root: &Path, id: &str) -> io::Result<bool> {
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    let mut cue = knowledge.load_cue(id)?;

    let Some(sources) = gather_sources()? else { return Ok(false) };
    if sources.is_empty() {
        println!("No sources given — nothing to attach.");
        return Ok(false);
    }

    let Some(use_agent) = prompt_yes_no(
        "Let the agent decide confidence/constraints/verified-by/owner/propositions? [Y/n] ",
        true,
    )?
    else {
        return Ok(false);
    };

    let (confidence, constraints, verified_by, owners, propositions) = if use_agent {
        let provider_cfg = knowledge.provider_config()?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "no provider configured for this store — run `knowledge init --provider <openai|anthropic> --api-key <key> --model <model>` first, or answer 'n' to fill fields by hand",
            )
        })?;
        let client = LlmClient::new(&provider_cfg)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let suggestion = suggest_context(&client, &cue, &sources)
            .await
            .map_err(|e| io::Error::other(e.to_string()))?;

        let mut propositions = Vec::new();
        for p in suggestion.propositions {
            if p.src >= sources.len() {
                eprintln!(
                    "dropped a suggested proposition citing an out-of-range source index ({})",
                    p.src
                );
                continue;
            }
            propositions.push(Proposition { text: p.text, src: p.src, current: p.current });
        }
        (suggestion.confidence, suggestion.constraints, suggestion.verified_by, suggestion.owners, propositions)
    } else {
        let Some(confidence) = prompt_confidence()? else { return Ok(false) };
        let Some(constraints) = prompt_list("Constraint (blank to stop): ")? else { return Ok(false) };
        let Some(verified_by_raw) = prompt("Verified by (optional): ")? else { return Ok(false) };
        let verified_by = if verified_by_raw.is_empty() { None } else { Some(verified_by_raw) };
        let Some(owners) = prompt_list("Owner (blank to stop): ")? else { return Ok(false) };
        let Some(propositions) = prompt_propositions(sources.len())? else { return Ok(false) };
        (confidence, constraints, verified_by, owners, propositions)
    };

    let context = Context {
        cue_id: String::new(), // stamped by attach_context
        meta: Meta { confidence, constraints, verified_by, owners, written_at: Utc::now() },
        propositions,
        ground_truth: sources,
    };

    let edges = knowledge.neighbors(id, None)?;
    crate::display::print(&render::context(&cue, &[context.clone()], &edges, crate::display::layout()));

    match prompt_yes_no("Attach this context? [Y/n] ", true)? {
        Some(true) => {
            knowledge.attach_context(&mut cue, context)?;
            let promoted = promote_if_active_lifecycle(&mut cue);
            let kind = cue.kind;
            knowledge.update_cue(cue)?;
            println!("Attached context to cue {id}");
            if promoted {
                println!("Cue {id} is a {kind:?} that now has evidence — promoted to active");
            }
            Ok(true)
        }
        Some(false) | None => {
            println!("Discarded — nothing was written.");
            Ok(false)
        }
    }
}

fn gather_sources() -> io::Result<Option<Vec<Source>>> {
    let mut sources = Vec::new();
    loop {
        println!("\n--- Source {} ---", sources.len() + 1);
        let Some(origin) = prompt("Origin (file path, or e.g. slack/#backend): ")? else {
            return Ok(None);
        };
        if origin.is_empty() {
            println!("Origin can't be empty.");
            continue;
        }
        let Some(role) = prompt_role()? else { continue };

        let default_date = Utc::now().to_rfc3339();
        let date = loop {
            let Some(date_str) =
                prompt_default(&format!("Date [{default_date}]: "), &default_date)?
            else {
                return Ok(None);
            };
            match DateTime::parse_from_rfc3339(&date_str) {
                Ok(d) => break d.with_timezone(&Utc),
                Err(e) => println!("Couldn't parse that as RFC 3339 ({e}) — try again."),
            }
        };

        let text = match std::fs::read_to_string(&origin) {
            Ok(contents) => {
                let preview: String = contents.chars().take(200).collect();
                let truncated = contents.chars().count() > 200;
                println!(
                    "Read from disk:\n  {preview}{}",
                    if truncated { "…" } else { "" }
                );
                let Some(use_file) = prompt_yes_no("Use this file's contents as the source text? [Y/n] ", true)? else {
                    return Ok(None);
                };
                if use_file {
                    contents
                } else {
                    let Some(t) = prompt("Source text: ")? else { return Ok(None) };
                    t
                }
            }
            Err(_) => {
                let Some(t) = prompt("Source text: ")? else { return Ok(None) };
                t
            }
        };

        let Some(author_raw) = prompt("Author (optional): ")? else { return Ok(None) };
        let author = if author_raw.is_empty() { None } else { Some(author_raw) };

        sources.push(Source { origin, author, date, role, text });

        let Some(more) = prompt_yes_no("Add another source? [y/N] ", false)? else {
            return Ok(None);
        };
        if !more {
            break;
        }
    }
    Ok(Some(sources))
}

fn prompt_role() -> io::Result<Option<SourceRole>> {
    println!("  1) decision-record  2) discussion  3) measurement  4) code  5) external");
    let Some(answer) = prompt("role (1-5) > ")? else { return Ok(None) };
    match answer.parse::<usize>() {
        Ok(1) => Ok(Some(SourceRole::DecisionRecord)),
        Ok(2) => Ok(Some(SourceRole::Discussion)),
        Ok(3) => Ok(Some(SourceRole::Measurement)),
        Ok(4) => Ok(Some(SourceRole::Code)),
        Ok(5) => Ok(Some(SourceRole::External)),
        _ => {
            println!("Not a number 1-5.");
            Ok(None)
        }
    }
}

fn prompt_confidence() -> io::Result<Option<Confidence>> {
    println!("  1) high  2) medium  3) low");
    let Some(answer) = prompt("confidence (1-3) > ")? else { return Ok(None) };
    match answer.parse::<usize>() {
        Ok(1) => Ok(Some(Confidence::High)),
        Ok(2) => Ok(Some(Confidence::Medium)),
        Ok(3) => Ok(Some(Confidence::Low)),
        _ => {
            println!("Not a number 1-3.");
            Ok(None)
        }
    }
}

/// Repeats `msg` until a blank line. `Ok(None)` only on stdin EOF.
fn prompt_list(msg: &str) -> io::Result<Option<Vec<String>>> {
    let mut items = Vec::new();
    loop {
        let Some(line) = prompt(msg)? else { return Ok(None) };
        if line.is_empty() {
            break;
        }
        items.push(line);
    }
    Ok(Some(items))
}

fn prompt_propositions(source_count: usize) -> io::Result<Option<Vec<Proposition>>> {
    let mut props = Vec::new();
    loop {
        let Some(text) = prompt("Proposition text (blank to stop): ")? else { return Ok(None) };
        if text.is_empty() {
            break;
        }
        let src = if source_count > 1 {
            loop {
                let Some(idx_str) = prompt_default(
                    &format!("Which source (0-{})? [0]: ", source_count - 1),
                    "0",
                )?
                else {
                    return Ok(None);
                };
                match idx_str.parse::<usize>() {
                    Ok(i) if i < source_count => break i,
                    _ => println!("Enter a number between 0 and {}.", source_count - 1),
                }
            }
        } else {
            0
        };
        let Some(current) = prompt_yes_no("Currently true? [Y/n] ", true)? else {
            return Ok(None);
        };
        props.push(Proposition { text, src, current });
    }
    Ok(Some(props))
}
