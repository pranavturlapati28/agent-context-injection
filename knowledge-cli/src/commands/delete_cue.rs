use std::io;
use std::path::PathBuf;
use knowledge_core::Knowledge;
use knowledge_core::Actor;

pub fn delete_cue(root: &PathBuf, id: &str) -> io::Result<()> {
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    knowledge.delete_cue(id)
}
