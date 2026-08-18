use std::io;
use std::path::PathBuf;
use knowledge_core::render;
use knowledge_core::Actor;
use knowledge_core::Knowledge;

pub fn source(root: &PathBuf, id: &str, ctx_idx: usize, src_idx: usize) -> io::Result<String> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let src = knowledge.get_source(id, ctx_idx, src_idx)?;
    Ok(render::source(id, ctx_idx, src_idx, &src))
}
