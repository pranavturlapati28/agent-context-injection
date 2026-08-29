use std::io;
use std::path::Path;

use knowledge_core::Actor;
use knowledge_core::Knowledge;

pub fn list_edge_proposals(root: &Path) -> io::Result<String> {
    let knowledge = Knowledge::open(root, Actor::Cli)?;
    let mut proposals = knowledge.list_edge_proposals()?;
    proposals.sort_by(|a, b| a.id.cmp(&b.id));

    if proposals.is_empty() {
        return Ok("*no pending edge proposals*\n".to_string());
    }

    // Markdown, like everything in `knowledge_core::render`, so the display
    // layer styles it the same way as every other view.
    let mut out = format!(
        "## Edge proposals — *{} pending*\n\n",
        proposals.len()
    );
    for p in &proposals {
        // One logical line per item: a continuation line inside a list item
        // loses its indent when termimad wraps it.
        out.push_str(&format!(
            "* `{}` ~ `{}` — {}\n  * *id* `{}` · *from* {}{}\n",
            p.a,
            p.b,
            p.why.split_whitespace().collect::<Vec<_>>().join(" "),
            p.id,
            p.origin(),
            match &p.suggested {
                // Worth showing, because it changes what accepting costs:
                // a proposal carrying a verdict is accepted without another
                // LLM call, and the reviewer is ruling on a stated edge
                // rather than on "these two, somehow".
                Some(s) => {
                    let to = if s.from == p.a { &p.b } else { &p.a };
                    format!(" · *suggests* `{}` —{}→ `{to}`", s.from, s.ty.label())
                }
                None => String::new(),
            },
        ));
    }
    out.push_str("\n*review with* `knowledge accept-edge-proposal --id <id>`\n");
    Ok(out)
}
