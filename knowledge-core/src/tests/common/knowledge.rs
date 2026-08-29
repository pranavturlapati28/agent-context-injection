use crate::context::{Confidence, Context, Meta, Proposition, Source, SourceRole};
use crate::cue::{Kind, Status, Validity};
use crate::edge::EdgeType;
use crate::notebook::{Budget, Env, Question};
use crate::{Actor, Cue, EdgeProposal, Knowledge, Notebook, Provider, ProviderConfig};
use chrono::{Duration, Utc};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use tempfile::TempDir;


#[test]
fn creates_knowledge() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();

    Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    assert!(root.join(".knowledge").join("store").exists());
    assert!(root.join(".knowledge").join("cues").exists());
    assert!(root.join(".knowledge").join("used_ids").is_file());
}

#[test]
fn existing_knowledge() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();

    Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    assert!(Knowledge::open(&root, Actor::Cli).is_ok());
}

#[test]
fn no_existing_knowledge() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();

    assert!(Knowledge::open(&root, Actor::Cli).is_err());
}

#[test]
fn create_cue() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let saved = knowledge.add_cue(cue.clone()).expect("add_cue should succeed");
    assert_eq!(saved, cue);

    let path = root.join(".knowledge").join("cues").join(format!("{id}.json"));
    assert!(path.is_file());

    let file = File::open(&path).expect("cue file should open");
    let reader = BufReader::new(file);
    let from_disk: Cue = serde_json::from_reader(reader).expect("cue file should deserialize");
    assert_eq!(cue, from_disk);
}

#[test]
fn used_id_added() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();

    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");
    let id = knowledge.next_id().expect("next_id should succeed");

    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    knowledge.add_cue(cue.clone()).expect("add_cue should succeed");
    knowledge.delete_cue(&id).expect("delete_cue should succeed");
    assert!(knowledge.add_cue(cue).is_err());
}


#[test]
fn already_existing_cue() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");
    let id = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    assert!(knowledge.add_cue(cue_a.clone()).is_ok());
    assert!(matches!(knowledge.add_cue(cue_a.clone()).unwrap_err().kind(), std::io::ErrorKind::AlreadyExists));
}

#[test]
fn cycles_superseding_cue() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id_a = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id_a.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_a).expect("add_cue A should succeed");

    let id_b = knowledge.next_id().expect("next_id should succeed");
    let cue_b = Cue {
        id: id_b.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_b).expect("add_cue B should succeed");

    // B was created after A, so B supersedes A is chronologically valid.
    knowledge.link(&id_b, EdgeType::Supersedes, &id_a).expect("B supersedes A should succeed");

    // A supersedes B would close the cycle (and is also backwards in time).
    let err = knowledge.link(&id_a, EdgeType::Supersedes, &id_b).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn self_referential_edge_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut edges = HashMap::new();
    edges.insert(EdgeType::Related, vec![id.clone()]);
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges,
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn validity_window_backwards_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window {
            start: Utc::now(),
            end: Some(Utc::now() - Duration::minutes(10)),
        },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn superseded_without_closed_window_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Superseded,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn superseded_without_edge_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Superseded,
        valid: Validity::Window {
            start: Utc::now() - Duration::minutes(10),
            end: Some(Utc::now()),
        },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn supersedes_cardinality_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut edges = HashMap::new();
    edges.insert(EdgeType::Supersedes, vec!["n998".to_string(), "n999".to_string()]);
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges,
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn edge_target_missing_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut edges = HashMap::new();
    edges.insert(EdgeType::Related, vec!["n999".to_string()]);
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges,
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn active_without_current_proposition_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Active,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

fn decision_with_evidence(status: Status, id: &str) -> Cue {
    Cue {
        id: id.to_string(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    }
}

fn context_with_current_proposition() -> Context {
    Context {
        cue_id: String::new(),
        meta: Meta {
            confidence: Confidence::High,
            constraints: Vec::new(),
            verified_by: None,
            owners: Vec::new(),
            written_at: Utc::now(),
        },
        propositions: vec![Proposition { text: "prop".to_string(), src: 0, current: true }],
        ground_truth: vec![Source {
            origin: "adr/0001.md".to_string(),
            author: None,
            date: Utc::now(),
            role: SourceRole::DecisionRecord,
            text: "verbatim text".to_string(),
        }],
    }
}

#[test]
fn open_decision_with_evidence_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut cue = decision_with_evidence(Status::Open, &id);
    knowledge
        .attach_context(&mut cue, context_with_current_proposition())
        .expect("attach_context should succeed");

    let err = knowledge.add_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn update_cue_cannot_reopen_decision_with_evidence() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut cue = decision_with_evidence(Status::Open, &id);
    knowledge
        .attach_context(&mut cue, context_with_current_proposition())
        .expect("attach_context should succeed");
    cue.status = Status::Active;
    let mut cue = knowledge.add_cue(cue).expect("add_cue should succeed");

    // The "back door": explicitly setting an already-evidenced Decision
    // back to Open via update_cue must be rejected the same way creating
    // one that way would be.
    cue.status = Status::Open;
    let err = knowledge.update_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn open_incident_with_evidence_is_fine() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Incident,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge
        .attach_context(&mut cue, context_with_current_proposition())
        .expect("attach_context should succeed");

    // Unlike Decision/Invariant, an open Incident with supporting context
    // attached is normal — resolution is a separate, explicit call.
    knowledge.add_cue(cue).expect("add_cue should succeed");
}

#[test]
fn supersedes_ordering_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let now = Utc::now();

    let id_old = knowledge.next_id().expect("next_id should succeed");
    let cue_old = Cue {
        id: id_old.clone(),
        claim: "old".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: now, end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_old).expect("add_cue old should succeed");

    let id_new = knowledge.next_id().expect("next_id should succeed");
    let mut edges = HashMap::new();
    edges.insert(EdgeType::Supersedes, vec![id_old.clone()]);
    let cue_new = Cue {
        id: id_new.clone(),
        claim: "new but earlier".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: now - Duration::minutes(10), end: None },
        context_path: Vec::new(),
        edges,
    };

    let err = knowledge.add_cue(cue_new).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn proposition_source_out_of_bounds_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let mut cue = Cue {
        id: "n001".to_string(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let context = Context {
        cue_id: String::new(),
        meta: Meta {
            confidence: Confidence::High,
            constraints: Vec::new(),
            verified_by: None,
            owners: Vec::new(),
            written_at: Utc::now(),
        },
        propositions: vec![Proposition { text: "out of range".to_string(), src: 5, current: true }],
        ground_truth: Vec::new(),
    };

    let err = knowledge.attach_context(&mut cue, context).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn link_writes_symmetric_edges() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id_a = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id_a.clone(),
        claim: "A".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_a).expect("add_cue A should succeed");

    let id_b = knowledge.next_id().expect("next_id should succeed");
    let cue_b = Cue {
        id: id_b.clone(),
        claim: "B".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_b).expect("add_cue B should succeed");

    knowledge.link(&id_a, EdgeType::Caused, &id_b).expect("link should succeed");

    let a = knowledge.load_cue(&id_a).expect("load_cue A should succeed");
    let b = knowledge.load_cue(&id_b).expect("load_cue B should succeed");
    assert_eq!(a.edges.get(&EdgeType::Caused), Some(&vec![id_b.clone()]));
    assert_eq!(b.edges.get(&EdgeType::CausedBy), Some(&vec![id_a.clone()]));
}

#[test]
fn link_self_edge_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue).expect("add_cue should succeed");

    let err = knowledge.link(&id, EdgeType::Related, &id).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn next_id_increments() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id_a = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id_a.clone(),
        claim: "A".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_a).expect("add_cue A should succeed");

    let id_b = knowledge.next_id().expect("next_id should succeed");
    assert_ne!(id_a, id_b);
    assert_eq!(id_a, "n001");
    assert_eq!(id_b, "n002");
}

#[test]
fn delete_nonexistent_cue_errors() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let err = knowledge.delete_cue("n999").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn update_nonexistent_cue_errors() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let cue = Cue {
        id: "n999".to_string(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let err = knowledge.update_cue(cue).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn list_cues_returns_live_only() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id_a = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id_a.clone(),
        claim: "A".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_a).expect("add_cue A should succeed");

    let id_b = knowledge.next_id().expect("next_id should succeed");
    let cue_b = Cue {
        id: id_b.clone(),
        claim: "B".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_b).expect("add_cue B should succeed");

    knowledge.delete_cue(&id_a).expect("delete_cue A should succeed");

    let cues = knowledge.list_cues().expect("list_cues should succeed");
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].id, id_b);
}

#[test]
fn get_context_returns_attached_contexts() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        // Active, not Open — this cue has a current proposition below, and
        // a Decision with one attached can't legitimately be Open (see
        // check_open_decision_or_invariant_has_no_evidence).
        status: Status::Active,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let context = Context {
        cue_id: String::new(),
        meta: Meta {
            confidence: Confidence::High,
            constraints: Vec::new(),
            verified_by: None,
            owners: Vec::new(),
            written_at: Utc::now(),
        },
        propositions: vec![Proposition { text: "prop".to_string(), src: 0, current: true }],
        ground_truth: vec![Source {
            origin: "adr/0001.md".to_string(),
            author: None,
            date: Utc::now(),
            role: SourceRole::DecisionRecord,
            text: "verbatim text".to_string(),
        }],
    };
    knowledge.attach_context(&mut cue, context).expect("attach_context should succeed");
    knowledge.add_cue(cue).expect("add_cue should succeed");

    let ctxs = knowledge.get_context(&id).expect("get_context should succeed");
    assert_eq!(ctxs.len(), 1);
    assert_eq!(ctxs[0].cue_id, id);
    assert_eq!(ctxs[0].propositions.len(), 1);
}

#[test]
fn get_source_returns_correct_source() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let mut cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };

    let context = Context {
        cue_id: String::new(),
        meta: Meta {
            confidence: Confidence::High,
            constraints: Vec::new(),
            verified_by: None,
            owners: Vec::new(),
            written_at: Utc::now(),
        },
        propositions: Vec::new(),
        ground_truth: vec![Source {
            origin: "adr/0001.md".to_string(),
            author: Some("dana".to_string()),
            date: Utc::now(),
            role: SourceRole::DecisionRecord,
            text: "verbatim text".to_string(),
        }],
    };
    knowledge.attach_context(&mut cue, context).expect("attach_context should succeed");
    knowledge.add_cue(cue).expect("add_cue should succeed");

    let source = knowledge.get_source(&id, 0, 0).expect("get_source should succeed");
    assert_eq!(source.origin, "adr/0001.md");
    assert_eq!(source.author.as_deref(), Some("dana"));
}

#[test]
fn get_source_out_of_range_errors() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id = knowledge.next_id().expect("next_id should succeed");
    let cue = Cue {
        id: id.clone(),
        claim: "woohoo".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue).expect("add_cue should succeed");

    let err = knowledge.get_source(&id, 0, 0).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn neighbors_filters_by_edge_type() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let id_a = knowledge.next_id().expect("next_id should succeed");
    let cue_a = Cue {
        id: id_a.clone(),
        claim: "A".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_a).expect("add_cue A should succeed");

    let id_b = knowledge.next_id().expect("next_id should succeed");
    let cue_b = Cue {
        id: id_b.clone(),
        claim: "B".to_string(),
        kind: Kind::Incident,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_b).expect("add_cue B should succeed");

    let id_c = knowledge.next_id().expect("next_id should succeed");
    let cue_c = Cue {
        id: id_c.clone(),
        claim: "C".to_string(),
        kind: Kind::Decision,
        status: Status::Open,
        valid: Validity::Window { start: Utc::now(), end: None },
        context_path: Vec::new(),
        edges: HashMap::new(),
    };
    knowledge.add_cue(cue_c).expect("add_cue C should succeed");

    knowledge.link(&id_a, EdgeType::Caused, &id_b).expect("link Caused should succeed");
    knowledge.link(&id_a, EdgeType::Related, &id_c).expect("link Related should succeed");

    let all = knowledge.neighbors(&id_a, None).expect("neighbors should succeed");
    assert_eq!(all.len(), 2);

    let caused = knowledge
        .neighbors(&id_a, Some(EdgeType::Caused))
        .expect("neighbors should succeed");
    assert_eq!(caused.len(), 1);
    assert_eq!(caused[0].id, id_b);
    assert_eq!(caused[0].claim, "B");
    assert_eq!(caused[0].status, Status::Open);
}

#[test]
fn provider_config_absent_by_default() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let cfg = knowledge.provider_config().expect("provider_config should succeed");
    assert!(cfg.is_none());
}

#[test]
fn provider_config_round_trips() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let cfg = ProviderConfig {
        provider: Provider::Anthropic,
        api_key: "sk-test-123".to_string(),
        model: Some("claude-sonnet-5".to_string()),
    };
    knowledge.set_provider_config(&cfg).expect("set_provider_config should succeed");

    let loaded = knowledge
        .provider_config()
        .expect("provider_config should succeed")
        .expect("provider_config should be Some after set");
    assert_eq!(loaded.provider, Provider::Anthropic);
    assert_eq!(loaded.api_key, "sk-test-123");
    assert_eq!(loaded.model.as_deref(), Some("claude-sonnet-5"));
}

#[test]
fn provider_config_write_gitignores_config_file() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let cfg = ProviderConfig {
        provider: Provider::OpenAi,
        api_key: "sk-test-456".to_string(),
        model: None,
    };
    knowledge.set_provider_config(&cfg).expect("set_provider_config should succeed");
    // Setting twice should not duplicate the gitignore line.
    knowledge.set_provider_config(&cfg).expect("set_provider_config should succeed");

    let gitignore = std::fs::read_to_string(root.join(".knowledge").join(".gitignore"))
        .expect(".knowledge/.gitignore should exist");
    let config_lines: Vec<&str> = gitignore.lines().filter(|l| *l == ".config").collect();
    assert_eq!(config_lines.len(), 1, "{gitignore}");
}

fn test_env() -> Env {
    Env {
        model: "test-model".to_string(),
        prompt_version: "v1".to_string(),
        store_cue_count: 0,
        store_index_hash: "deadbeef".to_string(),
    }
}

fn test_budget() -> Budget {
    Budget { max_rounds: 3, beam_width: 2, max_opens: 5, max_descents: 2, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None }
}

#[test]
fn trace_round_trips() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let questions = vec![Question { text: "why?".to_string(), answered: false, current_state: false }];
    let nb = Notebook::new("investigate latency".to_string(), questions, test_env(), test_budget());
    let walk_id = nb.walk_id.clone();

    knowledge.save_trace(&nb).expect("save_trace should succeed");

    let loaded = knowledge.load_trace(&walk_id).expect("load_trace should succeed");
    assert_eq!(loaded.walk_id, walk_id);
    assert_eq!(loaded.task, "investigate latency");
    assert_eq!(loaded.questions.len(), 1);
}

#[test]
fn list_traces_returns_saved_traces() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let nb_a = Notebook::new("task a".to_string(), vec![], test_env(), test_budget());
    let nb_b = Notebook::new("task b".to_string(), vec![], test_env(), test_budget());
    knowledge.save_trace(&nb_a).expect("save_trace A should succeed");
    knowledge.save_trace(&nb_b).expect("save_trace B should succeed");

    let mut ids: Vec<String> = knowledge
        .list_traces()
        .expect("list_traces should succeed")
        .into_iter()
        .map(|nb| nb.walk_id)
        .collect();
    ids.sort();
    let mut expected = vec![nb_a.walk_id, nb_b.walk_id];
    expected.sort();
    assert_eq!(ids, expected);
}

fn test_proposal(id: &str, a: &str, b: &str) -> EdgeProposal {
    EdgeProposal {
        id: id.to_string(),
        a: a.to_string(),
        b: b.to_string(),
        why: "both mention the same connection-pool config".to_string(),
        walk_id: Some("walk-1".to_string()),
        noticed_at: Utc::now(),
        suggested: None,
    }
}

#[test]
fn edge_proposal_round_trips() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let p = test_proposal("walk-1-0", "n001", "n002");
    knowledge.save_edge_proposal(&p).expect("save_edge_proposal should succeed");

    let loaded = knowledge
        .load_edge_proposal("walk-1-0")
        .expect("load_edge_proposal should succeed");
    assert_eq!(loaded.id, "walk-1-0");
    assert_eq!(loaded.a, "n001");
    assert_eq!(loaded.b, "n002");
    assert_eq!(loaded.why, p.why);
}

#[test]
fn list_edge_proposals_returns_saved() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    knowledge
        .save_edge_proposal(&test_proposal("walk-1-0", "n001", "n002"))
        .expect("save_edge_proposal A should succeed");
    knowledge
        .save_edge_proposal(&test_proposal("walk-1-1", "n002", "n003"))
        .expect("save_edge_proposal B should succeed");

    let mut ids: Vec<String> = knowledge
        .list_edge_proposals()
        .expect("list_edge_proposals should succeed")
        .into_iter()
        .map(|p| p.id)
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["walk-1-0".to_string(), "walk-1-1".to_string()]);
}

#[test]
fn delete_edge_proposal_removes_it() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    knowledge
        .save_edge_proposal(&test_proposal("walk-1-0", "n001", "n002"))
        .expect("save_edge_proposal should succeed");
    knowledge.delete_edge_proposal("walk-1-0").expect("delete_edge_proposal should succeed");

    assert!(knowledge.load_edge_proposal("walk-1-0").is_err());
    assert!(knowledge.list_edge_proposals().expect("list should succeed").is_empty());
}
/// A minimal open Decision valid from `start`, for the link tests below.
fn dated_cue(knowledge: &mut Knowledge, claim: &str, start: chrono::DateTime<Utc>) -> String {
    let id = knowledge.next_id().expect("next_id should succeed");
    knowledge
        .add_cue(Cue {
            id: id.clone(),
            claim: claim.to_string(),
            kind: Kind::Decision,
            status: Status::Open,
            valid: Validity::Window { start, end: None },
            context_path: Vec::new(),
            edges: HashMap::new(),
        })
        .expect("add_cue should succeed");
    id
}

#[test]
fn link_rolls_back_the_forward_half_when_the_inverse_is_rejected() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let now = Utc::now();
    let old = dated_cue(&mut knowledge, "the original decision", now - Duration::days(30));
    let first = dated_cue(&mut knowledge, "the first replacement", now - Duration::days(10));
    let second = dated_cue(&mut knowledge, "a second claimant", now);

    knowledge.link(&first, EdgeType::Supersedes, &old).expect("the first link should succeed");

    // `old` now holds one `superseded_by`, and cardinality caps it at one.
    // So `second` validates on its own — one `supersedes` — and `old` is the
    // side that fails. That is the asymmetry worth testing: the half that
    // gets written first is not the half that gets rejected.
    let err = knowledge
        .link(&second, EdgeType::Supersedes, &old)
        .expect_err("a second superseder should be refused");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let second_after = knowledge.load_cue(&second).expect("load_cue should succeed");
    assert_eq!(
        second_after.edges.get(&EdgeType::Supersedes),
        None,
        "the forward half must not survive a rejected inverse — that is the one-sided edge \
         `link` exists to prevent"
    );

    let old_after = knowledge.load_cue(&old).expect("load_cue should succeed");
    assert_eq!(
        old_after.edges.get(&EdgeType::SupersededBy),
        Some(&vec![first.clone()]),
        "the edge that was already there is untouched"
    );
}

#[test]
fn a_rejected_link_is_not_logged() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let mut knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    let now = Utc::now();
    let old = dated_cue(&mut knowledge, "the original decision", now - Duration::days(30));
    let first = dated_cue(&mut knowledge, "the first replacement", now - Duration::days(10));
    let second = dated_cue(&mut knowledge, "a second claimant", now);
    knowledge.link(&first, EdgeType::Supersedes, &old).expect("the first link should succeed");

    let before = log_ops(&root);
    knowledge.link(&second, EdgeType::Supersedes, &old).expect_err("should be refused");

    assert_eq!(
        log_ops(&root),
        before,
        "a link that left no edge behind must leave no log line either"
    );
}

fn log_ops(root: &std::path::Path) -> Vec<String> {
    let path = root.join(".knowledge").join("log.jsonl");
    let Ok(contents) = std::fs::read_to_string(path) else { return Vec::new() };
    contents
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|v| v.get("op").and_then(|o| o.as_str()).map(str::to_string))
        .collect()
}

#[test]
fn an_edge_proposal_written_before_suggestions_existed_still_loads() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let root = dir.path().to_path_buf();
    let knowledge = Knowledge::init(&root, Actor::Cli).expect("init should succeed");

    // Verbatim the shape walks wrote before `walk_id` became optional and
    // `suggested` existed. Proposals are durable and sit on disk until
    // somebody rules on them, so a store upgraded mid-review must not find
    // its pending queue unreadable.
    let legacy = r#"{
      "id": "walk-1-0",
      "a": "n001",
      "b": "n002",
      "why": "both mention the same connection-pool config",
      "walk_id": "walk-1",
      "noticed_at": "2026-03-14T00:00:00Z"
    }"#;
    std::fs::write(
        root.join(".knowledge").join("edge_proposals").join("walk-1-0.json"),
        legacy,
    )
    .expect("writing the legacy proposal should succeed");

    let loaded = knowledge.load_edge_proposal("walk-1-0").expect("it should still load");
    assert_eq!(loaded.walk_id, Some("walk-1".to_string()));
    assert!(loaded.suggested.is_none());
    assert_eq!(loaded.origin(), "walk walk-1");
}

#[test]
fn a_linker_proposal_reports_its_origin_without_a_walk() {
    let p = EdgeProposal {
        id: "n007-0".to_string(),
        a: "n007".to_string(),
        b: "n002".to_string(),
        why: "the new cue resolves the open question n002 records".to_string(),
        walk_id: None,
        noticed_at: Utc::now(),
        suggested: Some(crate::Suggested { from: "n007".to_string(), ty: EdgeType::Resolves }),
    };
    assert_eq!(p.origin(), "write-time linker");
}
