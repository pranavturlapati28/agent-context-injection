use std::io;
use std::path::PathBuf;
use knowledge_core::cue::Validity;
use knowledge_core::{Actor, Cue, Knowledge};
use crate::cli::UpdateCueArgs;

pub fn update_cue(root: &PathBuf, args: &UpdateCueArgs) -> io::Result<Cue> {
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    let mut cue = knowledge.load_cue(&args.id)?;

    if let Some(claim) = &args.claim {
        cue.claim = claim.clone();
    }
    if let Some(kind) = args.kind {
        cue.kind = kind;
    }
    if let Some(status) = args.status {
        cue.status = status;
    }

    if args.timeless {
        cue.valid = Validity::Timeless;
    } else if args.start.is_some() || args.end.is_some() {
        let (existing_start, existing_end) = match cue.valid {
            Validity::Window { start, end } => (Some(start), end),
            Validity::Timeless => (None, None),
        };
        let start = args.start.or(existing_start).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "--start is required to set a validity window on a cue that doesn't already have one",
            )
        })?;
        let end = args.end.or(existing_end);
        cue.valid = Validity::Window { start, end };
    }

    knowledge.update_cue(cue)
}
