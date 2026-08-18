use std::io;
use std::path::PathBuf;
use knowledge_core::render;
use knowledge_core::Actor;
use knowledge_core::Knowledge;

pub fn show_cue(root: &PathBuf, id: &str) -> io::Result<String> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let cue = knowledge.load_cue(id)?;
    let ctxs = knowledge.get_context(id)?;
    let edges = knowledge.neighbors(id, None)?;
    Ok(render::context(&cue, &ctxs, &edges, crate::display::layout()))
}
