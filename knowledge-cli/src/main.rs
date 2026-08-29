use clap::Parser;
mod cli;
mod commands;
mod config;
mod display;
mod interactive;
mod linker;
mod progress;
mod retrieve;
use cli::{Cli, Commands};
use crate::config::Config;

#[tokio::main]
pub async fn main() {
    let cli = Cli::parse();

    match &cli.command {
        Commands::Init(args) => {
            let config = Config::resolve(args.root.clone());
            match commands::init::init(&config.root, args) {
                Ok(()) => {
                    println!("Initialized store at {:?}", config.root);
                    if let Some(provider) = args.provider {
                        println!(
                            "Configured provider {provider:?} — .knowledge/.config was gitignored automatically"
                        );
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    println!("Knowledge at {} already initialized", config.root.display());
                }
                Err(e) => eprintln!("Failed to initialize: {e}"),
            }
        }
        Commands::AddCue(args) => {
            let config = Config::resolve(None);
            // Success prints its own "Added cue" line (right before any
            // --attach wizard runs, not after) — nothing more to do here.
            if let Err(e) = commands::add_cue::add_cue(&config.root, args).await {
                eprintln!("Failed to add cue: {e}");
            }
        }
        Commands::Reindex => {
            let config = Config::resolve(None);
            match knowledge_core::Knowledge::open(&config.root, knowledge_core::Actor::Cli)
                .and_then(|k| k.list_cues())
            {
                Ok(cues) => {
                    if let Some(result) = commands::index::reconcile(&config.root, &cues).await {
                        // Unlike the walk path this always says something:
                        // the command was run for no other purpose, so
                        // "nothing to do" is the answer, not noise.
                        match commands::index::describe(&result) {
                            Some(line) => println!("{line}"),
                            None => println!(
                                "index already up to date ({} row{})",
                                result.unchanged,
                                if result.unchanged == 1 { "" } else { "s" }
                            ),
                        }
                    }
                }
                Err(e) => eprintln!("Failed to read cues: {e}"),
            }
        }
        Commands::Search(args) => {
            let config = Config::resolve(None);
            if let Err(e) = commands::search::search(&config.root, args).await {
                eprintln!("Search failed: {e}");
            }
        }
        Commands::UpdateCue(args) => {
            let config = Config::resolve(None);
            match commands::update_cue::update_cue(&config.root, args) {
                Ok(cue) => println!("Updated cue {}", cue.id),
                Err(e) => eprintln!("Failed to update cue: {e}"),
            }
        }
        Commands::Link(args) => {
            let config = Config::resolve(None);
            match commands::link::link(&config.root, &args.from, args.ty, &args.to) {
                Ok(()) => println!("Linked {} -{}-> {}", args.from, args.ty.label(), args.to),
                Err(e) => eprintln!("Failed to link: {e}"),
            }
        }
        Commands::DeleteEdge(args) => {
            let config = Config::resolve(None);
            match commands::delete_edge::delete_edge(&config.root, &args.from, args.ty, &args.to) {
                Ok(()) => println!("Deleted edge {} -{}-> {}", args.from, args.ty.label(), args.to),
                Err(e) => eprintln!("Failed to delete edge: {e}"),
            }
        }
        Commands::DeleteCue(args) => {
            let config = Config::resolve(None);
            match commands::delete_cue::delete_cue(&config.root, &args.id) {
                Ok(()) => println!("Deleted cue {}", args.id),
                Err(e) => eprintln!("Failed to delete cue: {e}"),
            }
        }
        Commands::ListCues(args) => {
            let config = Config::resolve(None);
            match commands::list_cues::list_cues(&config.root, args) {
                Ok(output) => display::print(&output),
                Err(e) => eprintln!("Failed to list cues: {e}"),
            }
        }
        Commands::AttachContext(args) => {
            let config = Config::resolve(None);
            // Both paths print their own final status (attached/discarded,
            // plus a promotion note if applicable) — no generic success
            // message needed here.
            if args.interactive {
                if let Err(e) = commands::attach_context::attach_context_interactive(
                    &config.root,
                    &args.id,
                )
                .await
                {
                    eprintln!("Failed to attach context: {e}");
                }
            } else if let Err(e) = commands::attach_context::attach_context(&config.root, args) {
                eprintln!("Failed to attach context: {e}");
            }
        }
        Commands::ShowCue(args) => {
            let config = Config::resolve(None);
            match commands::show_cue::show_cue(&config.root, &args.id) {
                Ok(output) => display::print(&output),
                Err(e) => eprintln!("Failed to show cue: {e}"),
            }
        }
        Commands::Neighbors(args) => {
            let config = Config::resolve(None);
            match commands::neighbors::neighbors(&config.root, &args.id, args.ty) {
                Ok(output) => display::print(&output),
                Err(e) => eprintln!("Failed to list neighbors: {e}"),
            }
        }
        Commands::Source(args) => {
            let config = Config::resolve(None);
            match commands::source::source(&config.root, &args.id, args.ctx_idx, args.src_idx) {
                Ok(output) => display::print(&output),
                Err(e) => eprintln!("Failed to load source: {e}"),
            }
        }
        Commands::Walk(args) => {
            let config = Config::resolve(None);
            if let Err(e) = commands::walk::walk_cmd(&config.root, args).await {
                eprintln!("Walk failed: {e}");
            }
        }
        Commands::Eval(args) => {
            let config = Config::resolve(None);
            // `{e:#}` rather than `{e}`: anyhow's alternate form prints the
            // context chain, and "reporting on label \"baseline\": no eval
            // label ..." is the whole diagnosis on one line.
            if let Err(e) = commands::eval::eval_cmd(&config.root, args).await {
                eprintln!("Eval failed: {e:#}");
            }
        }
        Commands::ListEdgeProposals => {
            let config = Config::resolve(None);
            match commands::list_edge_proposals::list_edge_proposals(&config.root) {
                Ok(output) => display::print(&output),
                Err(e) => eprintln!("Failed to list edge proposals: {e}"),
            }
        }
        Commands::AcceptEdgeProposal(args) => {
            let config = Config::resolve(None);
            if let Err(e) =
                commands::accept_edge_proposal::accept_edge_proposal(&config.root, &args.id, args.ty)
                    .await
            {
                eprintln!("Failed to accept edge proposal: {e}");
            }
        }
        Commands::RejectEdgeProposal(args) => {
            let config = Config::resolve(None);
            match commands::reject_edge_proposal::reject_edge_proposal(&config.root, &args.id) {
                Ok(()) => println!("Rejected proposal {}", args.id),
                Err(e) => eprintln!("Failed to reject edge proposal: {e}"),
            }
        }
    }
}
