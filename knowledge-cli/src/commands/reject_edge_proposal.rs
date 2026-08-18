use std::io;
use std::path::Path;

use knowledge_core::Knowledge;
use knowledge_core::Actor;

pub fn reject_edge_proposal(root: &Path, id: &str) -> io::Result<()> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    knowledge.delete_edge_proposal(id)
}
