use crate::context::{Confidence, Context, Meta, Proposition, Source, SourceRole};
use crate::cue::{Kind, Status, Validity};
use crate::edge::EdgeType;
use crate::{Actor, Cue, EdgeProposal, Knowledge, Mutation, Provider, ProviderConfig};
use chrono::Utc;
use std::collections::HashMap;
use tempfile::TempDir;

fn store(actor: Actor) -> (TempDir, Knowledge) {
    let dir = TempDir::new().expect("failed to create temp dir");
    let knowledge = Knowledge::init(dir.path(), actor).expect("init should succeed");
    (dir, knowledge)
}

fn open_cue(id: &str, claim: &str) -> Cue {
    Cue {
        id: id.to_string(),
        claim: claim.to_string(),
        kind: Kind::Observation,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    }
}

/// Just the op names, in order — most assertions here care about which
/// mutations were recorded and how many, not their payloads.
fn ops(knowledge: &Knowledge) -> Vec<&'static str> {
    knowledge
        .read_log()
        .expect("read_log should succeed")
        .into_iter()
        .map(|e| e.op.name())
        .collect()
}

#[test]
fn init_creates_log_and_records_itself() {
    let (dir, knowledge) = store(Actor::Cli);

    assert!(dir.path().join(".knowledge").join("log.jsonl").is_file());
    assert_eq!(ops(&knowledge), vec!["init"]);
}

#[test]
fn every_entry_carries_its_actor() {
    let (_dir, mut knowledge) = store(Actor::Extractor);
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue should succeed");

    let log = knowledge.read_log().expect("read_log should succeed");
    assert_eq!(log.len(), 2);
    assert!(log.iter().all(|e| e.actor == Actor::Extractor));
}

#[test]
fn with_actor_reattributes_later_writes_to_the_same_store() {
    let (_dir, mut walker) = store(Actor::Walker);
    walker.add_cue(open_cue("n001", "found by a walk")).expect("add_cue should succeed");

    let mut cli = walker.with_actor(Actor::Cli);
    cli.add_cue(open_cue("n002", "typed by a human")).expect("add_cue should succeed");

    let actors: Vec<Actor> = cli
        .read_log()
        .expect("read_log should succeed")
        .into_iter()
        .map(|e| e.actor)
        .collect();
    assert_eq!(actors, vec![Actor::Walker, Actor::Walker, Actor::Cli]);
}

#[test]
fn add_cue_logs_the_whole_cue() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    let cue = open_cue("n001", "replicas lag under load");
    knowledge.add_cue(cue.clone()).expect("add_cue should succeed");

    let log = knowledge.read_log().expect("read_log should succeed");
    match &log[1].op {
        Mutation::AddCue { cue: logged } => assert_eq!(logged, &cue),
        other => panic!("expected AddCue, got {other:?}"),
    }
}

#[test]
fn rejected_mutations_are_not_logged() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue should succeed");

    // Same id twice, and an update to a cue that was never created.
    assert!(knowledge.add_cue(open_cue("n001", "a again")).is_err());
    assert!(knowledge.update_cue(open_cue("n404", "ghost")).is_err());
    assert!(knowledge.delete_cue("n404").is_err());

    assert_eq!(ops(&knowledge), vec!["init", "add_cue"]);
}

#[test]
fn link_logs_once_not_once_per_endpoint() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue A should succeed");
    knowledge.add_cue(open_cue("n002", "b")).expect("add_cue B should succeed");

    knowledge.link("n001", EdgeType::Related, "n002").expect("link should succeed");

    // link rewrites both endpoint cues, but that's an implementation
    // detail — one caller operation, one log line.
    assert_eq!(ops(&knowledge), vec!["init", "add_cue", "add_cue", "link"]);
    let log = knowledge.read_log().expect("read_log should succeed");
    match &log[3].op {
        Mutation::Link { from, ty, to } => {
            assert_eq!((from.as_str(), *ty, to.as_str()), ("n001", EdgeType::Related, "n002"));
        }
        other => panic!("expected Link, got {other:?}"),
    }
}

#[test]
fn delete_edge_logs_once_not_once_per_endpoint() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue A should succeed");
    knowledge.add_cue(open_cue("n002", "b")).expect("add_cue B should succeed");
    knowledge.link("n001", EdgeType::Related, "n002").expect("link should succeed");

    knowledge.delete_edge("n001", EdgeType::Related, "n002").expect("delete_edge should succeed");

    assert_eq!(*ops(&knowledge).last().expect("log should be non-empty"), "delete_edge");
    assert_eq!(ops(&knowledge).len(), 5);
}

#[test]
fn attach_context_logs_the_hash_not_the_context() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    let mut cue = open_cue("n001", "a");
    knowledge.add_cue(cue.clone()).expect("add_cue should succeed");

    let context = Context {
        cue_id: "n001".to_string(),
        meta: Meta {
            confidence: Confidence::High,
            constraints: Vec::new(),
            verified_by: None,
            owners: Vec::new(),
            written_at: Utc::now(),
        },
        propositions: vec![Proposition {
            text: "replica lag tracks write volume".to_string(),
            src: 0,
            current: true,
        }],
        ground_truth: vec![Source {
            origin: "adr/0012.md".to_string(),
            author: None,
            date: Utc::now(),
            role: SourceRole::DecisionRecord,
            text: "we accept up to 5s of replica lag".to_string(),
        }],
    };
    knowledge.attach_context(&mut cue, context).expect("attach_context should succeed");

    let log = knowledge.read_log().expect("read_log should succeed");
    match &log[2].op {
        Mutation::AttachContext { cue_id, hash, propositions, ground_truth } => {
            assert_eq!(cue_id, "n001");
            assert_eq!(*propositions, 1);
            assert_eq!(*ground_truth, 1);
            // The hash is the pointer into store/ — the context itself is
            // already on disk there and is deliberately not inlined.
            assert_eq!(hash, &cue.context_path[0]);
        }
        other => panic!("expected AttachContext, got {other:?}"),
    }
}

#[test]
fn provider_config_is_logged_without_the_api_key() {
    let (dir, knowledge) = store(Actor::Cli);
    knowledge
        .set_provider_config(&ProviderConfig {
            provider: Provider::Anthropic,
            api_key: "sk-super-secret".to_string(),
            model: Some("claude-opus-5".to_string()),
        })
        .expect("set_provider_config should succeed");

    let raw = std::fs::read_to_string(dir.path().join(".knowledge").join("log.jsonl"))
        .expect("log should be readable");
    assert!(!raw.contains("sk-super-secret"), "api key must never reach the log");

    let log = knowledge.read_log().expect("read_log should succeed");
    match &log[1].op {
        Mutation::SetProviderConfig { provider, model } => {
            assert_eq!(*provider, Provider::Anthropic);
            assert_eq!(model.as_deref(), Some("claude-opus-5"));
        }
        other => panic!("expected SetProviderConfig, got {other:?}"),
    }
}

#[test]
fn edge_proposal_lifecycle_is_logged() {
    let (_dir, knowledge) = store(Actor::Walker);
    let proposal = EdgeProposal {
        id: "walk-1-0".to_string(),
        a: "n001".to_string(),
        b: "n002".to_string(),
        why: "both mention the same connection-pool config".to_string(),
        walk_id: Some("walk-1".to_string()),
        noticed_at: Utc::now(),
        suggested: None,
    };
    knowledge.save_edge_proposal(&proposal).expect("save_edge_proposal should succeed");
    knowledge.delete_edge_proposal("walk-1-0").expect("delete_edge_proposal should succeed");

    assert_eq!(ops(&knowledge), vec!["init", "save_edge_proposal", "delete_edge_proposal"]);
}

#[test]
fn read_only_calls_leave_no_trace() {
    let (_dir, mut knowledge) = store(Actor::Cli);
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue should succeed");
    let before = ops(&knowledge);

    knowledge.load_cue("n001").expect("load_cue should succeed");
    knowledge.list_cues().expect("list_cues should succeed");
    knowledge.neighbors("n001", None).expect("neighbors should succeed");
    knowledge.get_context("n001").expect("get_context should succeed");
    knowledge.next_id().expect("next_id should succeed");
    knowledge.provider_config().expect("provider_config should succeed");

    assert_eq!(ops(&knowledge), before);
}

#[test]
fn log_is_append_only_across_handles() {
    let dir = TempDir::new().expect("failed to create temp dir");
    {
        let mut first = Knowledge::init(dir.path(), Actor::Cli).expect("init should succeed");
        first.add_cue(open_cue("n001", "a")).expect("add_cue should succeed");
    }
    let mut second = Knowledge::open(dir.path(), Actor::Mcp).expect("open should succeed");
    second.add_cue(open_cue("n002", "b")).expect("add_cue should succeed");

    let log = second.read_log().expect("read_log should succeed");
    assert_eq!(log.len(), 3);
    assert_eq!(log[2].actor, Actor::Mcp);
}

#[test]
fn a_failed_log_write_warns_but_does_not_fail_the_mutation() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let mut knowledge = Knowledge::init(dir.path(), Actor::Cli).expect("init should succeed");

    // Make the log unwritable by replacing it with a directory, which
    // can't be opened for appending.
    let log = dir.path().join(".knowledge").join("log.jsonl");
    std::fs::remove_file(&log).expect("log should exist to remove");
    std::fs::create_dir(&log).expect("should be able to put a dir in its place");

    // The cue itself still has to land — losing the audit line is a gap in
    // the record, not a reason to report a write that succeeded as failed.
    knowledge.add_cue(open_cue("n001", "a")).expect("add_cue should still succeed");
    assert_eq!(knowledge.load_cue("n001").expect("cue should be on disk").claim, "a");
}
