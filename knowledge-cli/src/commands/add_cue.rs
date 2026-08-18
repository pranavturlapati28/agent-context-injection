use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use knowledge_core::cue::Status;
use knowledge_core::{Actor, Cue, Knowledge};
use crate::cli::AddCueArgs;
use crate::commands::attach_context::attach_context_interactive;

pub async fn add_cue(root: &PathBuf, args: &AddCueArgs) -> io::Result<()> {
    if args.status == Status::Active && !args.attach {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--status active requires --attach — a cue can't be created active without context to back it (Active requires a current proposition), and there's no way to attach one before the cue exists. Pass --attach, or create it --status open and attach context separately.",
        ));
    }

    let mut knowledge = Knowledge::open(root, Actor::Cli)?;

    let id = match &args.id {
        Some(id) => id.clone(),
        None => knowledge.next_id()?,
    };

    let edges = args.build_edges();

    if args.no_link && edges.is_empty() {
        eprintln!("warning: --no-link has no effect since no edges were given");
    }

    let cue = Cue {
        id: id.clone(),
        claim: args.claim.clone(),
        kind: args.kind,
        // Active is deferred: created as Open here (the only way it can
        // pass validation with no context attached yet), then flipped to
        // Active below once --attach actually lands real context — never
        // set directly, since add_cue's own validation would reject it.
        status: if args.status == Status::Active { Status::Open } else { args.status },
        valid: args.build_validity(),
        context_path: args.context_path.clone(),
        // --no-link bakes the edges straight into this cue (the old,
        // one-sided behavior); otherwise the cue is created edge-free and
        // every edge below goes through `link` instead, which is the only
        // path that writes the inverse on the target too.
        edges: if args.no_link { edges.clone() } else { HashMap::new() },
    };

    let created = knowledge.add_cue(cue)?;
    println!("Added cue {}", created.id);

    if !args.no_link {
        for (ty, targets) in &edges {
            for target in targets {
                knowledge.link(&id, *ty, target)?;
            }
        }
    }

    if args.attach {
        let want_active = args.status == Status::Active;
        let attached = attach_context_interactive(root, &id).await?;
        if want_active {
            if attached {
                // Already promoted if kind is Decision/Invariant (that
                // happens automatically inside attach_context_interactive,
                // which prints its own message) — this only has work left
                // to do for other kinds, where --status active was an
                // explicit ask that automatic promotion doesn't cover.
                let mut cue = knowledge.load_cue(&id)?;
                if cue.status != Status::Active {
                    cue.status = Status::Active;
                    knowledge.update_cue(cue)?;
                    println!("Activated cue {id}");
                }
            } else {
                println!(
                    "Left cue {id} as 'open' — no context was attached, so it can't be 'active' yet. Run `knowledge attach-context --id {id} --interactive` (or non-interactively) and then `knowledge update-cue --id {id} --status active` when it's ready."
                );
            }
        }
    }

    Ok(())
}
