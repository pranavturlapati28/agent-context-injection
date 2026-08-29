//! The write-time linker: connecting a cue at the moment it is created.
//!
//! A walk finds missing edges as a side effect of reading cues for another
//! purpose, which means it can only ever name cues its traversal happened to
//! reach — and the ids it can name are dominated by the direct neighbours of
//! whatever it just opened, exactly the pairs already linked. Creation is the
//! opposite situation: there is one new node, it is definitionally connected
//! to nothing, and retrieval can reach the entire store to say what it should
//! be connected to. That is the moment linking belongs.
//!
//! It lives in the CLI for the same reason [`crate::retrieve`] does — this is
//! the composition root, the only crate that links `knowledge-embed` and
//! `knowledge-agent` both. `knowledge-embed` searches and knows nothing about
//! relationships; `knowledge-agent` classifies and knows nothing about
//! vectors; neither knows what a cue file is. The joining is here and nowhere
//! else.
//!
//! **Nothing in here can fail an `add-cue`.** The cue is written before any of
//! this runs. A missing provider, a model that won't download, an empty index
//! or a refused request costs the new cue its edges — recoverable at any later
//! moment by hand or by a walk — and is reported as a warning, never returned
//! as an error. Reporting failure for a cue that exists would be a lie, and
//! swallowing the error while claiming success would be worse.

use std::collections::HashSet;
use std::path::Path;

use chrono::Utc;
use knowledge_agent::{LlmClient, NeighborVerdict};
use knowledge_core::render;
use knowledge_core::{EdgeProposal, EdgeType, Knowledge, Suggested};
use knowledge_embed::{CueIndex, Embedder, SearchParams};

use crate::cli::LinkerMode;

/// What a linker pass did, for the caller to print.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Edges written straight into the graph (`--linker auto`).
    pub linked: Vec<(String, EdgeType, String)>,
    /// Proposals filed for review (`--linker propose`).
    pub proposed: usize,
    /// Candidates the classifier looked at and declined.
    pub declined: usize,
    /// Candidates retrieval offered that never reached the classifier
    /// because an edge already joined them.
    pub already_linked: usize,
}

impl Outcome {
    fn considered(&self) -> usize {
        self.linked.len() + self.proposed + self.declined
    }
}

/// Runs the linker for a freshly created cue, reporting rather than
/// propagating failure. `None` means it didn't run and has already said so.
///
/// Deliberately takes the cue id rather than the `Cue`: `--attach` may have
/// added context and flipped the status since it was built, and the
/// classifier should see the cue as it now stands.
pub async fn run(
    root: &Path,
    knowledge: &mut Knowledge,
    cue_id: &str,
    mode: LinkerMode,
    k: usize,
    min_similarity: f32,
) -> Option<Outcome> {
    if mode == LinkerMode::Off || k == 0 {
        return None;
    }
    match try_run(root, knowledge, cue_id, mode, k, min_similarity).await {
        Ok(outcome) => Some(outcome),
        Err(e) => {
            eprintln!(
                "warning: couldn't link cue {cue_id} automatically ({e}) — it was created with \
                 the edges you gave it and nothing more; `knowledge walk` or `knowledge link` \
                 can still connect it"
            );
            None
        }
    }
}

async fn try_run(
    root: &Path,
    knowledge: &mut Knowledge,
    cue_id: &str,
    mode: LinkerMode,
    k: usize,
    min_similarity: f32,
) -> anyhow::Result<Outcome> {
    let provider_cfg = knowledge.provider_config()?.ok_or_else(|| {
        anyhow::anyhow!(
            "no provider configured for this store — run `knowledge init --provider \
             <openai|anthropic> --api-key <key> --model <model>`, or pass `--linker off`"
        )
    })?;

    let cue = knowledge.load_cue(cue_id)?;

    // The claim, not the rendered context, is the query. The index embeds
    // one row per claim and one per proposition with the claim as a lead
    // (see `knowledge_embed::row`), so a claim-shaped query sits on the same
    // manifold as the rows it is being matched against; a full markdown
    // render with headings and tables in it does not.
    let index = CueIndex::init(root).await?;
    let embedder = Embedder::load().await?;
    let params = SearchParams {
        candidates: k,
        min_similarity: Some(min_similarity),
        ..SearchParams::default()
    };
    let hits = index.search(&cue.claim, &embedder, &params).await?;

    // Everything this cue is already joined to, in either direction. The
    // classifier is told about existing edges and asked to abstain on a
    // duplicate, but a candidate that is already linked is a question with a
    // known answer and shouldn't cost a slot in the prompt to re-ask.
    let linked: HashSet<&str> =
        cue.edges.values().flatten().map(String::as_str).collect();

    let mut outcome = Outcome::default();
    let mut candidates: Vec<(String, String)> = Vec::new();
    for hit in hits.iter().take(k) {
        if hit.cue_id == cue_id {
            // The cue's own rows, if `--no-embed` wasn't passed. Its claim
            // is the query, so it is reliably rank 1 against itself.
            continue;
        }
        if linked.contains(hit.cue_id.as_str()) {
            outcome.already_linked += 1;
            continue;
        }
        // Indexed but no longer on disk — a stale row costs one candidate,
        // not the pass, the same rule `walk()` applies to a retriever's ids.
        let Ok(other) = knowledge.load_cue(&hit.cue_id) else { continue };
        let ctxs = knowledge.get_context(&hit.cue_id).unwrap_or_default();
        let edges = knowledge.neighbors(&hit.cue_id, None).unwrap_or_default();
        candidates
            .push((hit.cue_id.clone(), render::context(&other, &ctxs, &edges, render::Layout::Table)));
    }

    if candidates.is_empty() {
        return Ok(outcome);
    }

    let ctxs = knowledge.get_context(cue_id)?;
    let edges = knowledge.neighbors(cue_id, None)?;
    let cue_md = render::context(&cue, &ctxs, &edges, render::Layout::Table);

    let client = LlmClient::new(&provider_cfg)?;
    let offered: HashSet<&str> = candidates.iter().map(|(id, _)| id.as_str()).collect();

    let verdicts =
        knowledge_agent::classify_neighbors(&client, cue_id, &cue_md, &candidates, None).await?;
    let mut slate = resolve(cue_id, verdicts, &offered);

    // Superseding is capped at one per cue in either direction, so a slate
    // can be individually reasonable and jointly impossible — two
    // `supersedes` from the new cue, or one against a cue already
    // superseded. Applying it anyway means whichever edge happens to go
    // first wins and the rest fail on cardinality, which is a coin toss
    // deciding which decision the store records as replaced.
    //
    // So the model is told what it broke and asked again, with its own
    // previous answer quoted back. Once, not in a loop: a model that
    // contradicts itself twice on the same question is not converging, and
    // the second failure is handled by dropping the offending edges rather
    // than by asking a third time.
    if let Some(problem) = conflict(knowledge, cue_id, &slate)? {
        eprintln!("note: re-asking — {problem}");
        let retry =
            knowledge_agent::classify_neighbors(&client, cue_id, &cue_md, &candidates, Some(&problem))
                .await?;
        let retried = resolve(cue_id, retry, &offered);
        match conflict(knowledge, cue_id, &retried)? {
            None => slate = retried,
            Some(again) => {
                // Both answers are unusable for superseding, so nothing is
                // guessed: the exclusive edges are dropped and every other
                // verdict in the slate still stands.
                eprintln!(
                    "warning: the classifier contradicted itself twice ({again}) — dropping its \
                     supersedes verdicts for {cue_id}; `knowledge link` can still write one by \
                     hand"
                );
                slate = retried;
                slate.retain(|e| !is_exclusive(e.ty));
            }
        }
    }

    outcome.declined += slate.iter().filter(|e| !e.related).count();
    let mut idx = 0usize;

    for e in slate.into_iter().filter(|e| e.related) {
        let Edge { from, to, ty, why, .. } = e;

        match mode {
            LinkerMode::Off => unreachable!("returned before any classification"),
            LinkerMode::Auto => {
                // Still per-edge and still not fatal. The retry above clears
                // the conflicts this side can see; `link` validates against
                // rules this side does not re-implement (window ordering,
                // cycles), and one refused edge shouldn't cost the rest.
                match knowledge.link(&from, ty, &to) {
                    Ok(()) => outcome.linked.push((from, ty, to)),
                    Err(err) => eprintln!(
                        "warning: couldn't link {from} -{}-> {to} ({err}) — filing nothing for \
                         it; `knowledge link` can still write it by hand",
                        ty.label()
                    ),
                }
            }
            LinkerMode::Propose => {
                knowledge.save_edge_proposal(&EdgeProposal {
                    id: format!("{cue_id}-{idx}"),
                    a: from.clone(),
                    b: to.clone(),
                    why,
                    walk_id: None,
                    noticed_at: Utc::now(),
                    // Carried, not discarded: the classification has already
                    // been paid for, and `accept-edge-proposal` re-running it
                    // could return a different answer to the same question.
                    suggested: Some(Suggested { from, ty }),
                })?;
                idx += 1;
                outcome.proposed += 1;
            }
        }
    }

    Ok(outcome)
}

/// One verdict once it has been checked against the pair it claims to be
/// about. `related: false` entries are kept rather than dropped so the
/// declined count survives a re-ask without being counted twice.
struct Edge {
    from: String,
    to: String,
    ty: EdgeType,
    why: String,
    related: bool,
}

/// True for the edge types capped at one target per cue.
///
/// Reads the cap off `check_supersedes_cardinality`'s rule rather than
/// restating a list: superseding is the only relation where a second target
/// is a contradiction rather than extra information, because a cue replaces
/// one decision and is replaced by one.
fn is_exclusive(ty: EdgeType) -> bool {
    matches!(ty, EdgeType::Supersedes | EdgeType::SupersededBy)
}

/// Turns raw verdicts into checked edges, dropping the ones that can't be
/// trusted: a candidate nobody offered, a candidate ruled on twice, or a
/// direction naming neither end.
///
/// Runs on the retry's answer too, so a model that fixes the supersedes
/// conflict by inventing a new cue id gains nothing by it.
fn resolve(cue_id: &str, verdicts: Vec<NeighborVerdict>, offered: &HashSet<&str>) -> Vec<Edge> {
    let mut ruled: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for v in verdicts {
        // Only ever about a candidate that was actually offered, and only
        // once. A model that echoes a candidate twice would otherwise get two
        // edges out of one judgement, and one naming a cue nobody showed it
        // would get an edge to a cue retrieval never picked.
        if !offered.contains(v.cue.as_str()) || !ruled.insert(v.cue.clone()) {
            continue;
        }
        if !v.related {
            out.push(Edge {
                from: cue_id.to_string(),
                to: v.cue.clone(),
                ty: v.ty,
                why: v.why,
                related: false,
            });
            continue;
        }
        let Some((from, to)) = direction(cue_id, &v) else {
            eprintln!(
                "warning: dropped a suggested edge for {cue_id} — the classifier named {:?} as \
                 the direction, which is neither {cue_id} nor {}",
                v.from, v.cue
            );
            continue;
        };
        out.push(Edge { from, to, ty: v.ty, why: v.why, related: true });
    }
    out
}

/// Describes what makes `slate` impossible to apply, or `None` if it is
/// consistent — with itself and with the edges already in the store.
///
/// Written as prose because its one consumer is the model: this text is what
/// gets quoted back on the re-ask, so it has to name the cues involved and
/// say what the rule is, not return a code the caller would have to
/// translate. The same string is printed for the operator, which keeps the
/// two from drifting.
fn conflict(
    knowledge: &Knowledge,
    cue_id: &str,
    slate: &[Edge],
) -> anyhow::Result<Option<String>> {
    let exclusive: Vec<&Edge> =
        slate.iter().filter(|e| e.related && is_exclusive(e.ty)).collect();
    if exclusive.is_empty() {
        return Ok(None);
    }

    let mut problems: Vec<String> = Vec::new();

    // Self-contradiction: the new cue replacing two things, or being
    // replaced by two. Normalised to the direction the edge would be stored
    // in, so `a supersedes b` and `b superseded_by a` count as one claim
    // rather than two.
    for (ty, label) in
        [(EdgeType::Supersedes, "supersede"), (EdgeType::SupersededBy, "be superseded by")]
    {
        let targets: Vec<&str> = exclusive
            .iter()
            .filter_map(|e| {
                let stored = if e.from == cue_id { e.ty } else { e.ty.inverse() };
                (stored == ty).then(|| other_end(cue_id, e))
            })
            .collect();
        if targets.len() > 1 {
            problems.push(format!(
                "You said {cue_id} should {label} {} different cues ({}). A cue can only {label}                  one. Pick the single cue that is actually being replaced — normally the most                  recent one — and make the others `related` or not related at all.",
                targets.len(),
                targets.join(", ")
            ));
        }
    }

    // Conflict with the store: the target of a supersedes already has the
    // inverse pointing somewhere else. The candidate's rendered Edges
    // section already said so, so this is the model overlooking what it was
    // shown rather than something it could not have known.
    for e in &exclusive {
        let other = other_end(cue_id, e);
        let stored = if e.from == cue_id { e.ty } else { e.ty.inverse() };
        let needed = stored.inverse();
        let existing = knowledge.load_cue(other)?;
        if let Some(taken) = existing.edges.get(&needed).and_then(|t| t.first())
            && taken != cue_id
        {
            problems.push(format!(
                "You said {cue_id} and {other} are in a supersedes relationship, but {other} is                  already {} {taken}. That slot holds one cue and it is taken. If {cue_id} really                  belongs in that chain it supersedes {taken}, not {other}.",
                needed.label()
            ));
        }
    }

    Ok((!problems.is_empty()).then(|| problems.join("\n\n")))
}

/// Whichever end of `e` isn't the cue being linked.
fn other_end<'e>(cue_id: &str, e: &'e Edge) -> &'e str {
    if e.from == cue_id { &e.to } else { &e.from }
}

/// Resolves a verdict's `from` into a real ordered pair, or `None` if it
/// names neither end.
///
/// The check is the whole point: `from` is the one field where a wrong
/// answer is silent. A bad type is visible in the graph and a bad `related`
/// is a missing edge, but a reversed `supersedes` reads as a fact.
fn direction(cue_id: &str, v: &NeighborVerdict) -> Option<(String, String)> {
    if v.from == cue_id {
        Some((cue_id.to_string(), v.cue.clone()))
    } else if v.from == v.cue {
        Some((v.cue.clone(), cue_id.to_string()))
    } else {
        None
    }
}

/// One line describing a pass, or nothing when it looked and found nothing.
///
/// Silent on an empty result on purpose: this runs on every `add-cue`, and a
/// line after each one saying no edges were found trains the reader past the
/// line that matters when some were.
pub fn describe(outcome: &Outcome) -> Option<String> {
    if outcome.considered() == 0 {
        return None;
    }
    let mut parts = Vec::new();
    for (from, ty, to) in &outcome.linked {
        parts.push(format!("linked {from} -{}-> {to}", ty.label()));
    }
    if outcome.proposed > 0 {
        parts.push(format!(
            "{} edge proposal{} filed — `knowledge list-edge-proposals` to review",
            outcome.proposed,
            if outcome.proposed == 1 { "" } else { "s" }
        ));
    }
    if parts.is_empty() {
        // Reachable only when every candidate was declined, which is a
        // result worth stating: it says the linker ran and found nothing,
        // not that it never ran.
        return Some(format!(
            "linker: {} neighbour{} considered, none related",
            outcome.declined,
            if outcome.declined == 1 { "" } else { "s" }
        ));
    }
    // What it turned down belongs on the line too. Without it, one edge out
    // of five candidates and one out of one read identically, and the
    // difference is most of what says whether the floor and `--link-k` are
    // set anywhere near right.
    if outcome.declined > 0 {
        parts.push(format!("{} declined", outcome.declined));
    }
    Some(format!("linker: {}", parts.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(from: &str, ty: EdgeType, to: &str) -> Edge {
        Edge {
            from: from.to_string(),
            to: to.to_string(),
            ty,
            why: "because".to_string(),
            related: true,
        }
    }

    /// A store with `n001 <- superseded_by - n005` already written, which is
    /// the state the live run hit.
    fn store_with_a_chain() -> (tempfile::TempDir, Knowledge) {
        use knowledge_core::cue::{Kind, Status, Validity};
        use knowledge_core::{Actor, Cue};

        let dir = tempfile::TempDir::new().expect("temp dir");
        let mut k =
            Knowledge::init(dir.path(), Actor::Cli).expect("init should succeed");
        for claim in ["the original cap", "the raise to 60", "a third cue"] {
            let id = k.next_id().expect("next_id");
            k.add_cue(Cue {
                id,
                claim: claim.to_string(),
                kind: Kind::Decision,
                status: Status::Open,
                valid: Validity::Timeless,
                context_path: Vec::new(),
                edges: std::collections::HashMap::new(),
            })
            .expect("add_cue");
        }
        k.link("n002", EdgeType::Supersedes, "n001").expect("link should succeed");
        (dir, k)
    }

    #[test]
    fn a_slate_with_no_exclusive_edges_is_never_a_conflict() {
        let (_dir, k) = store_with_a_chain();
        let slate = vec![
            edge("n003", EdgeType::Resolves, "n001"),
            edge("n003", EdgeType::Related, "n002"),
        ];
        assert!(conflict(&k, "n003", &slate).expect("conflict check").is_none());
    }

    #[test]
    fn superseding_two_cues_at_once_is_a_conflict() {
        // The live case: one new cue claiming to replace both links of a
        // chain. Individually legal, jointly impossible.
        let (_dir, k) = store_with_a_chain();
        let slate = vec![
            edge("n003", EdgeType::Supersedes, "n001"),
            edge("n003", EdgeType::Supersedes, "n002"),
        ];
        let problem = conflict(&k, "n003", &slate).expect("conflict check").expect("a conflict");
        assert!(problem.contains("2 different cues"), "{problem}");
        assert!(problem.contains("n001") && problem.contains("n002"), "{problem}");
    }

    #[test]
    fn the_inverse_direction_counts_as_the_same_claim() {
        // `n001 supersedes n003` and `n003 superseded_by n002` both store as
        // n003 being superseded, so they are two claims on one slot even
        // though the verdicts name different types.
        let (_dir, k) = store_with_a_chain();
        let slate = vec![
            edge("n001", EdgeType::Supersedes, "n003"),
            edge("n003", EdgeType::SupersededBy, "n002"),
        ];
        let problem = conflict(&k, "n003", &slate).expect("conflict check").expect("a conflict");
        assert!(problem.contains("be superseded by 2 different cues"), "{problem}");
    }

    #[test]
    fn superseding_a_cue_whose_slot_is_taken_is_a_conflict() {
        // n001 is already superseded by n002. A single verdict, so no
        // self-contradiction — the conflict is with what the store holds.
        let (_dir, k) = store_with_a_chain();
        let slate = vec![edge("n003", EdgeType::Supersedes, "n001")];
        let problem = conflict(&k, "n003", &slate).expect("conflict check").expect("a conflict");
        assert!(problem.contains("already"), "{problem}");
        assert!(problem.contains("it supersedes n002"), "{problem}");
    }

    #[test]
    fn superseding_the_end_of_the_chain_is_fine() {
        // n002 supersedes n001 and nothing supersedes n002, so a new cue
        // replacing n002 is the one legal move here.
        let (_dir, k) = store_with_a_chain();
        let slate = vec![edge("n003", EdgeType::Supersedes, "n002")];
        assert!(conflict(&k, "n003", &slate).expect("conflict check").is_none());
    }

    #[test]
    fn a_declined_verdict_never_makes_a_conflict() {
        let (_dir, k) = store_with_a_chain();
        let slate = vec![
            Edge { related: false, ..edge("n003", EdgeType::Supersedes, "n001") },
            Edge { related: false, ..edge("n003", EdgeType::Supersedes, "n002") },
        ];
        assert!(conflict(&k, "n003", &slate).expect("conflict check").is_none());
    }

    fn verdict(cue: &str, from: &str) -> NeighborVerdict {
        NeighborVerdict {
            cue: cue.to_string(),
            related: true,
            from: from.to_string(),
            ty: EdgeType::Resolves,
            why: "because".to_string(),
        }
    }

    #[test]
    fn direction_resolves_either_end() {
        assert_eq!(
            direction("n007", &verdict("n002", "n007")),
            Some(("n007".to_string(), "n002".to_string()))
        );
        assert_eq!(
            direction("n007", &verdict("n002", "n002")),
            Some(("n002".to_string(), "n007".to_string()))
        );
    }

    #[test]
    fn direction_refuses_an_id_that_is_neither_end() {
        // The failure that would otherwise be silent: a reversed
        // `supersedes` reads as a fact about which decision replaced which,
        // and nothing downstream would ever question it.
        assert_eq!(direction("n007", &verdict("n002", "n099")), None);
    }

    #[test]
    fn nothing_considered_says_nothing() {
        assert_eq!(describe(&Outcome::default()), None);
        // Candidates that retrieval offered and an existing edge filtered
        // out don't count as considered — the classifier never saw them, so
        // there is no judgement to report.
        assert_eq!(
            describe(&Outcome { already_linked: 3, ..Outcome::default() }),
            None
        );
    }

    #[test]
    fn declining_every_candidate_is_still_worth_saying() {
        // Distinct from silence: this says the linker ran and found nothing,
        // rather than that it never ran.
        let out = Outcome { declined: 2, ..Outcome::default() };
        assert_eq!(
            describe(&out).as_deref(),
            Some("linker: 2 neighbours considered, none related")
        );
    }

    #[test]
    fn describes_what_it_wrote() {
        let out = Outcome {
            linked: vec![("n007".to_string(), EdgeType::Resolves, "n002".to_string())],
            declined: 3,
            ..Outcome::default()
        };
        assert_eq!(
            describe(&out).as_deref(),
            Some("linker: linked n007 -resolves-> n002; 3 declined")
        );

        let out = Outcome { proposed: 1, declined: 2, ..Outcome::default() };
        assert_eq!(
            describe(&out).as_deref(),
            Some(
                "linker: 1 edge proposal filed — `knowledge list-edge-proposals` to review; \
                 2 declined"
            )
        );
    }
}
