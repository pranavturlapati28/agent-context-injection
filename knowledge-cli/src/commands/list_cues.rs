use std::io;
use std::path::PathBuf;
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::Knowledge;
use knowledge_core::Actor;
use crate::cli::ListCuesArgs;

pub fn list_cues(root: &PathBuf, args: &ListCuesArgs) -> io::Result<String> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let cues = knowledge.list_cues()?;

    let opts = CueIndexOptions {
        include_superseded: args.include_superseded,
        kinds: if args.kinds.is_empty() { None } else { Some(args.kinds.clone()) },
        statuses: if args.statuses.is_empty() { None } else { Some(args.statuses.clone()) },
        only: None,
    };

    Ok(render::cue_index(&cues, &opts))
}
