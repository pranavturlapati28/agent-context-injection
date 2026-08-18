use std::io;
use std::path::PathBuf;
use knowledge_core::render;
use knowledge_core::{Actor, EdgeType, Knowledge};

pub fn neighbors(root: &PathBuf, id: &str, ty: Option<EdgeType>) -> io::Result<String> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let ns = knowledge.neighbors(id, ty)?;
    Ok(render::neighbors(id, ty, &ns, crate::display::layout()))
}
