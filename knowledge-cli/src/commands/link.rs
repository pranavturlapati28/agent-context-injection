use std::io;
use std::path::PathBuf;
use knowledge_core::{Actor, EdgeType, Knowledge};

pub fn link(root: &PathBuf, from: &str, ty: EdgeType, to: &str) -> io::Result<()> {
    let mut knowledge = Knowledge::open(root, Actor::Cli)?;
    knowledge.link(from, ty, to)
}
