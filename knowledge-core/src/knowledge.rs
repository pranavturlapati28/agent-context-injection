use crate::context::{Context, Source};
use crate::cue::{Cue, Kind, Status, Validity};
use crate::edge::EdgeType;
use crate::edge_proposal::EdgeProposal;
use crate::log::{Actor, LogEntry, Mutation};
use crate::notebook::Notebook;
use crate::provider::ProviderConfig;
use crate::validation;
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub struct Knowledge {
    root: PathBuf,
    /// Stamped onto every log entry this handle writes. Fixed at open time
    /// rather than passed per-call, so no mutation path can forget it.
    actor: Actor,
}

/// A `neighbors` result: enough about the target to decide whether it's
/// worth loading further, without an extra call per candidate.
#[derive(Debug, Clone)]
pub struct Neighbor {
    pub ty: EdgeType,
    pub id: String,
    pub claim: String,
    pub status: Status,
}

impl Knowledge {
    pub fn init(root: impl AsRef<Path>, actor: Actor) -> io::Result<Self> {
        let root = root.as_ref().join(".knowledge");
        if root.exists() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                ".knowledge already exists",
            ));
        }
        fs::create_dir_all(root.join("store"))?;
        fs::create_dir_all(root.join("cues"))?;
        fs::create_dir_all(root.join("traces"))?;
        fs::create_dir_all(root.join("edge_proposals"))?;
        fs::write(root.join("used_ids"), "")?;
        fs::write(root.join("log.jsonl"), "")?;
        let knowledge = Knowledge { root, actor };
        knowledge.log(Mutation::Init);
        Ok(knowledge)
    }

    /// Opens an existing .knowledge/ store at `root`. `actor` is who the
    /// resulting mutations belong to — see `Actor`.
    pub fn open(root: impl AsRef<Path>, actor: Actor) -> io::Result<Self> {
        let root = root.as_ref().join(".knowledge");
        if !root.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                ".knowledge not found: run init first",
            ));
        }
        Ok(Knowledge { root, actor })
    }

    /// A second handle on the same store attributed to a different actor,
    /// for the mixed case: `knowledge walk` writes its traces as `Walker`,
    /// but the human accepting a proposal afterwards is `Cli`.
    pub fn with_actor(&self, actor: Actor) -> Self {
        Knowledge { root: self.root.clone(), actor }
    }

    pub fn actor(&self) -> Actor {
        self.actor
    }

    fn log_path(&self) -> PathBuf {
        self.root.join("log.jsonl")
    }

    /// Appends one mutation to `.knowledge/log.jsonl`.
    ///
    /// Called *after* the write it records, so the log never claims
    /// something that didn't land.
    ///
    /// Deliberately infallible: the mutation it describes has already
    /// succeeded, and failing it here would report a write that actually
    /// landed as an error. A failure to record is a gap in the audit trail,
    /// not a failure of the operation — so it warns on stderr and the
    /// caller carries on.
    fn log(&self, op: Mutation) {
        if let Err(e) = self.try_log(&op) {
            eprintln!(
                "warning: {} succeeded but could not be recorded in {}: {e}",
                op.name(),
                self.log_path().display()
            );
        }
    }

    fn try_log(&self, op: &Mutation) -> io::Result<()> {
        let line = serde_json::to_string(&LogEntry::new(self.actor, op.clone()))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.log_path())?;
        writeln!(file, "{}", line)
    }

    /// Every mutation ever recorded for this store, oldest first. Blank
    /// lines are skipped; a malformed line is an error rather than a skip,
    /// since a partially-readable audit trail shouldn't look complete.
    pub fn read_log(&self) -> io::Result<Vec<LogEntry>> {
        let contents = fs::read_to_string(self.log_path())?;
        contents
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str(line)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
            })
            .collect()
    }

    fn cue_path(&self, id: &str) -> PathBuf {
        self.root.join("cues").join(format!("{}.json", id))
    }

    fn used_ids_path(&self) -> PathBuf {
        self.root.join("used_ids")
    }

    /// True if `id` has ever been assigned to a cue, whether or not that cue
    /// still exists. Ids are never freed for reuse once assigned.
    fn is_id_used(&self, id: &str) -> io::Result<bool> {
        let contents = fs::read_to_string(self.used_ids_path())?;
        Ok(contents.lines().any(|line| line == id))
    }

    fn mark_id_used(&self, id: &str) -> io::Result<()> {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.used_ids_path())?;
        writeln!(file, "{}", id)
    }

    /// A fresh, guaranteed-unused id (`n001`, `n002`, ...), derived from how
    /// many ids have ever been assigned. Callers shouldn't have to invent
    /// their own id and hope it doesn't collide — this is the intended way
    /// to get one before building a new Cue.
    pub fn next_id(&self) -> io::Result<String> {
        let contents = fs::read_to_string(self.used_ids_path())?;
        let n = contents.lines().count();
        Ok(format!("n{:03}", n + 1))
    }

    /// Persists a brand-new cue. Fails if this id has ever been used before,
    /// including by a cue that was since deleted.
    pub fn add_cue(&mut self, cue: Cue) -> io::Result<Cue> {
        if self.is_id_used(&cue.id)? {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("id {} has already been used", cue.id),
            ));
        }
        self.validate(&cue)?;
        let contents = serde_json::to_string_pretty(&cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(self.cue_path(&cue.id), contents)?;
        self.mark_id_used(&cue.id)?;
        self.log(Mutation::add_cue(&cue));
        Ok(cue)
    }

    /// Deletes a cue's file. Its id stays permanently reserved and can never
    /// be reused by a later add_cue.
    pub fn delete_cue(&mut self, id: &str) -> io::Result<()> {
        let path = self.cue_path(id);
        if !path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("cue {} does not exist", id),
            ));
        }
        fs::remove_file(path)?;
        self.log(Mutation::DeleteCue { id: id.to_string() });
        Ok(())
    }

    /// Removes an edge and its inverse together — the delete-side mirror of
    /// `link`. Missing edges on either side are simply not there to remove;
    /// this doesn't error if `to`/`from` weren't actually linked.
    pub fn delete_edge(&mut self, from: &str, ty: EdgeType, to: &str) -> io::Result<()> {
        if from == to {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cannot delete edge {} to itself", from),
            ));
        }

        let mut a = self.load_cue(from)?;
        let mut b = self.load_cue(to)?;

        if let Some(targets) = a.edges.get_mut(&ty) {
            if let Some(pos) = targets.iter().position(|t| t == to) {
                targets.remove(pos);
            }
        }

        let inverse = ty.inverse();
        if let Some(targets) = b.edges.get_mut(&inverse) {
            if let Some(pos) = targets.iter().position(|t| t == from) {
                targets.remove(pos);
            }
        }

        self.write_cue(a)?;
        self.write_cue(b)?;
        self.log(Mutation::DeleteEdge {
            from: from.to_string(),
            ty,
            to: to.to_string(),
        });
        Ok(())
    }

    /// Persists changes to a cue that already exists (e.g. after attach_context).
    pub fn update_cue(&mut self, cue: Cue) -> io::Result<Cue> {
        let cue = self.write_cue(cue)?;
        self.log(Mutation::update_cue(&cue));
        Ok(cue)
    }

    /// The unlogged half of `update_cue`, for composite operations that
    /// rewrite cues as an implementation detail. `link` touching two cues is
    /// still one operation the caller asked for, and the log should say so
    /// once rather than leaking the two writes underneath.
    fn write_cue(&mut self, cue: Cue) -> io::Result<Cue> {
        let path = self.cue_path(&cue.id);
        if !path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("cue {} does not exist", cue.id),
            ));
        }
        self.validate(&cue)?;
        self.persist_cue(&cue)?;
        Ok(cue)
    }

    /// The bytes-to-disk half of `write_cue`, with no existence check and no
    /// validation.
    ///
    /// Split out for exactly one caller: `link`'s rollback, which is
    /// restoring a cue to a state that was already on disk and already
    /// valid a moment earlier. Re-validating there would be asking whether
    /// the *previous* state is legal, which is not a question a failed write
    /// makes newly interesting — and a `no` would strand the store in the
    /// half-written state the rollback exists to undo.
    fn persist_cue(&self, cue: &Cue) -> io::Result<()> {
        let contents = serde_json::to_string_pretty(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(self.cue_path(&cue.id), contents)
    }

    pub fn load_cue(&self, id: &str) -> io::Result<Cue> {
        let contents = fs::read_to_string(self.cue_path(id))?;
        serde_json::from_str(&contents).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn load_context(&self, hash: &str) -> io::Result<Context> {
        let path = self.root.join("store").join(format!("{}.json", hash));
        let contents = fs::read_to_string(path)?;
        serde_json::from_str(&contents).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Loads a context that `cue` points at, tripping if the file's own cue_id
    /// disagrees with the cue that's pointing at it (corrupted or swapped file).
    fn load_context_for(&self, cue: &Cue, hash: &str) -> io::Result<Context> {
        let context = self.load_context(hash)?;
        if context.cue_id != cue.id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "context {} claims cue_id {} but is attached to cue {}",
                    hash, context.cue_id, cue.id
                ),
            ));
        }
        Ok(context)
    }

    /// Every live cue (scans `cues/`; deleted ones simply aren't there anymore,
    /// and non-.json entries are skipped).
    pub fn list_cues(&self) -> io::Result<Vec<Cue>> {
        let mut cues = Vec::new();
        for entry in fs::read_dir(self.root.join("cues"))? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let contents = fs::read_to_string(&path)?;
            let cue: Cue = serde_json::from_str(&contents)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            cues.push(cue);
        }
        Ok(cues)
    }

    /// All contexts attached to a cue.
    pub fn get_context(&self, id: &str) -> io::Result<Vec<Context>> {
        let cue = self.load_cue(id)?;
        cue.context_path
            .iter()
            .map(|hash| self.load_context_for(&cue, hash))
            .collect()
    }

    /// The cues `id` points at, optionally restricted to one edge type.
    /// Carries the target's claim and status inline (not just its id) so a
    /// caller scoring which edges are worth following can decide from this
    /// call alone, instead of loading every neighbor separately to peek.
    pub fn neighbors(&self, id: &str, ty: Option<EdgeType>) -> io::Result<Vec<Neighbor>> {
        let cue = self.load_cue(id)?;
        let mut target_ids: Vec<(EdgeType, &String)> = Vec::new();
        match ty {
            Some(ty) => {
                if let Some(targets) = cue.edges.get(&ty) {
                    target_ids.extend(targets.iter().map(|t| (ty, t)));
                }
            }
            None => {
                for (edge_type, targets) in &cue.edges {
                    target_ids.extend(targets.iter().map(|t| (*edge_type, t)));
                }
            }
        }
        target_ids
            .into_iter()
            .map(|(edge_type, target_id)| {
                let target = self.load_cue(target_id)?;
                Ok(Neighbor {
                    ty: edge_type,
                    id: target.id,
                    claim: target.claim,
                    status: target.status,
                })
            })
            .collect()
    }

    /// The Source at `ground_truth[src_idx]` of the cue's `ctx_idx`-th
    /// attached context (position in context_path, in attachment order).
    pub fn get_source(&self, id: &str, ctx_idx: usize, src_idx: usize) -> io::Result<Source> {
        let cue = self.load_cue(id)?;
        let hash = cue.context_path.get(ctx_idx).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("cue {} has no context at index {}", id, ctx_idx),
            )
        })?;
        let context = self.load_context_for(&cue, hash)?;
        context.ground_truth.get(src_idx).cloned().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "cue {} context {} has no source at index {}",
                    id, ctx_idx, src_idx
                ),
            )
        })
    }

    /// Writes an edge and its inverse atomically-in-intent (two sequential
    /// writes, not transactional — see BACKLOG.md). This is the only path
    /// that should create edges: it makes an asymmetric or wrongly-typed
    /// inverse unrepresentable rather than something a validator has to catch.
    /// Loading both cues also means a dangling `to` fails right here (#3),
    /// before either file is touched.
    pub fn link(&mut self, from: &str, ty: EdgeType, to: &str) -> io::Result<()> {
        if from == to {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cannot link {} to itself", from),
            ));
        }

        let mut a = self.load_cue(from)?;
        let mut b = self.load_cue(to)?;
        // Kept so the forward half can be undone if the inverse half is
        // rejected — see the rollback below.
        let a_before = a.clone();

        let to = to.to_string();
        let a_targets = a.edges.entry(ty).or_default();
        if !a_targets.contains(&to) {
            a_targets.push(to.clone());
        }

        let from = from.to_string();
        let b_targets = b.edges.entry(ty.inverse()).or_default();
        if !b_targets.contains(&from) {
            b_targets.push(from.clone());
        }

        // An edge is one thing with two halves, and only one of them can be
        // written first. Validation can pass on the forward half and fail on
        // the inverse — `check_supersedes_cardinality` caps `superseded_by`
        // as well as `supersedes`, so linking a cue that supersedes one
        // already superseded by something else fails on `to` alone. Without
        // the rollback that left `from` holding a forward edge with no
        // inverse: precisely the one-sided state this function exists to
        // prevent, and unlogged besides, since the log line comes after.
        //
        // `a` is written before `b` is validated rather than validating both
        // up front, because `b`'s checks traverse the store — `check_no_cycles`
        // follows edges through `load_cue` — and must see `a` as it will be,
        // not as it was.
        self.write_cue(a)?;
        if let Err(e) = self.write_cue(b) {
            self.persist_cue(&a_before)?;
            return Err(e);
        }
        self.log(Mutation::Link { from, ty, to });
        Ok(())
    }

    pub fn attach_context(&self, cue: &mut Cue, mut context: Context) -> io::Result<()> {
        context.cue_id = cue.id.clone();
        validation::check_proposition_sources_in_bounds(&context)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let contents = serde_json::to_string_pretty(&context)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let digest = Sha256::digest(contents.as_bytes());
        let hash: String = digest.iter().map(|b| format!("{:02x}", b)).collect();
        let path = self.root.join("store").join(format!("{}.json", hash));
        if !path.exists() {
            fs::write(&path, contents)?;
        }
        cue.context_path.push(hash.clone());
        self.log(Mutation::attach_context(&hash, &context));
        Ok(())
    }

    fn provider_config_path(&self) -> PathBuf {
        self.root.join(".config")
    }

    fn gitignore_path(&self) -> PathBuf {
        self.root.join(".gitignore")
    }

    /// Ensures `.knowledge/.gitignore` excludes `.config`, so a plaintext
    /// API key never ends up committed even though `.knowledge/` itself is
    /// meant to be checked in. Idempotent: no-ops if the line is already
    /// there.
    fn ensure_config_gitignored(&self) -> io::Result<()> {
        let path = self.gitignore_path();
        let existing = fs::read_to_string(&path).unwrap_or_default();
        if existing.lines().any(|line| line == ".config") {
            return Ok(());
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        writeln!(file, ".config")
    }

    /// Persists which LLM provider/key `knowledge-walk` should use, and
    /// gitignores the file it's stored in (see `ensure_config_gitignored`).
    pub fn set_provider_config(&self, cfg: &ProviderConfig) -> io::Result<()> {
        let contents = serde_json::to_string_pretty(cfg)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(self.provider_config_path(), contents)?;
        self.ensure_config_gitignored()?;
        self.log(Mutation::set_provider_config(cfg));
        Ok(())
    }

    /// `None` if no provider has been configured for this store yet — not
    /// an error, since a store can be opened for cue/context work alone.
    pub fn provider_config(&self) -> io::Result<Option<ProviderConfig>> {
        let path = self.provider_config_path();
        if !path.exists() {
            return Ok(None);
        }
        let contents = fs::read_to_string(path)?;
        let cfg = serde_json::from_str(&contents)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Some(cfg))
    }

    fn trace_path(&self, walk_id: &str) -> PathBuf {
        self.root.join("traces").join(format!("{}.json", walk_id))
    }

    /// Persists a finished (or in-progress) walk, keyed by its own
    /// self-assigned `walk_id`.
    ///
    /// `traces/` is created if it isn't there. `init` makes it, but a store
    /// created before a directory existed doesn't have it, and the cost of
    /// being wrong about that is a walk's worth of LLM calls discarded at
    /// the moment it tries to save.
    pub fn save_trace(&self, nb: &Notebook) -> io::Result<()> {
        let contents = serde_json::to_string_pretty(nb)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::create_dir_all(self.root.join("traces"))?;
        fs::write(self.trace_path(&nb.walk_id), contents)?;
        self.log(Mutation::save_trace(nb));
        Ok(())
    }

    pub fn load_trace(&self, walk_id: &str) -> io::Result<Notebook> {
        let contents = fs::read_to_string(self.trace_path(walk_id))?;
        serde_json::from_str(&contents).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Every saved trace (scans `traces/`; non-.json entries are skipped).
    pub fn list_traces(&self) -> io::Result<Vec<Notebook>> {
        let mut traces = Vec::new();
        let dir = self.root.join("traces");
        // A store that has never been walked has no traces, which is an
        // answer rather than a failure.
        if !dir.exists() {
            return Ok(traces);
        }
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let contents = fs::read_to_string(&path)?;
            let nb: Notebook = serde_json::from_str(&contents)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            traces.push(nb);
        }
        Ok(traces)
    }

    fn edge_proposal_path(&self, id: &str) -> PathBuf {
        self.root.join("edge_proposals").join(format!("{}.json", id))
    }

    pub fn save_edge_proposal(&self, p: &EdgeProposal) -> io::Result<()> {
        let contents = serde_json::to_string_pretty(p)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(self.edge_proposal_path(&p.id), contents)?;
        self.log(Mutation::save_edge_proposal(p));
        Ok(())
    }

    pub fn load_edge_proposal(&self, id: &str) -> io::Result<EdgeProposal> {
        let contents = fs::read_to_string(self.edge_proposal_path(id))?;
        serde_json::from_str(&contents).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Every pending proposal (scans `edge_proposals/`; accepted/rejected
    /// ones are gone since accept/reject just delete the file).
    pub fn list_edge_proposals(&self) -> io::Result<Vec<EdgeProposal>> {
        let mut proposals = Vec::new();
        for entry in fs::read_dir(self.root.join("edge_proposals"))? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let contents = fs::read_to_string(&path)?;
            let p: EdgeProposal = serde_json::from_str(&contents)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            proposals.push(p);
        }
        Ok(proposals)
    }

    pub fn delete_edge_proposal(&self, id: &str) -> io::Result<()> {
        fs::remove_file(self.edge_proposal_path(id))?;
        self.log(Mutation::DeleteEdgeProposal { id: id.to_string() });
        Ok(())
    }

    fn validate(&self, cue: &Cue) -> io::Result<()> {
        validation::check_self_referential_edges(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validation::check_validity_window(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validation::check_superseded_closed_window(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validation::check_superseded_has_edge(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        validation::check_supersedes_cardinality(cue)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.check_edge_targets_exist(cue)?;
        self.check_no_cycles(cue)?;
        self.check_active_has_current_proposition(cue)?;
        self.check_open_decision_or_invariant_has_no_evidence(cue)?;
        self.check_supersedes_ordering(cue)?;
        Ok(())
    }

    fn check_edge_targets_exist(&self, cue: &Cue) -> io::Result<()> {
        for (edge_type, targets) in &cue.edges {
            for target_id in targets {
                if !self.cue_path(target_id).exists() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "cue {} has a {:?} edge to {}, which does not exist",
                            cue.id, edge_type, target_id
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// True if, following only `ty`-typed edges, any of `start` is reachable
    /// back to `target`. Assumes edge targets already exist (run after
    /// check_edge_targets_exist).
    fn reaches(&self, start: &[String], ty: EdgeType, target: &str) -> io::Result<bool> {
        let mut stack: Vec<String> = start.to_vec();
        let mut visited: HashSet<String> = HashSet::new();
        while let Some(current) = stack.pop() {
            if current == target {
                return Ok(true);
            }
            if !visited.insert(current.clone()) {
                continue;
            }
            let cue = self.load_cue(&current)?;
            if let Some(targets) = cue.edges.get(&ty) {
                stack.extend(targets.iter().cloned());
            }
        }
        Ok(false)
    }

    /// No cue reaches itself via Supersedes/SupersededBy/Caused/CausedBy —
    /// the edge types meant to form a DAG, not the symmetric/self-inverse
    /// ones (Contradicts, Related) where "cycle" isn't a meaningful concept.
    fn check_no_cycles(&self, cue: &Cue) -> io::Result<()> {
        for ty in [
            EdgeType::Supersedes,
            EdgeType::SupersededBy,
            EdgeType::Caused,
            EdgeType::CausedBy,
        ] {
            if let Some(targets) = cue.edges.get(&ty) {
                if self.reaches(targets, ty, &cue.id)? {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("cue {} has a cycle in its {:?} edges", cue.id, ty),
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_active_has_current_proposition(&self, cue: &Cue) -> io::Result<()> {
        if cue.status != Status::Active {
            return Ok(());
        }
        for hash in &cue.context_path {
            if self
                .load_context_for(cue, hash)?
                .propositions
                .iter()
                .any(|p| p.current)
            {
                return Ok(());
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cue {} is active but has no current proposition in its attached context",
                cue.id
            ),
        ))
    }

    /// The mirror image of `check_active_has_current_proposition`: a
    /// Decision/Invariant cue that already has a current proposition
    /// backing it can't legitimately sit at Open — for these two kinds,
    /// Open means "not yet backed by evidence," and Active/Superseded is
    /// the lifecycle once it is. Without this, `update_cue` could reach
    /// exactly the state attach-context's auto-promotion exists to
    /// prevent, just via a different door — a Decision/Invariant with real
    /// evidence sitting there marked as if it had none. Incident/OpenIssue/
    /// Fix/Observation aren't scoped by this: an open incident with
    /// supporting context attached is normal and doesn't imply resolution.
    fn check_open_decision_or_invariant_has_no_evidence(&self, cue: &Cue) -> io::Result<()> {
        if cue.status != Status::Open {
            return Ok(());
        }
        if !matches!(cue.kind, Kind::Decision | Kind::Invariant) {
            return Ok(());
        }
        for hash in &cue.context_path {
            if self.load_context_for(cue, hash)?.propositions.iter().any(|p| p.current) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "cue {} is a {:?} with a current proposition already attached — it can't be 'open' (open means not yet backed by evidence); use 'active' or 'superseded'",
                        cue.id, cue.kind
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The instant a cue is considered to have taken effect: its window start,
    /// or (for timeless cues) the earliest written_at among its attached contexts.
    fn effective_time(&self, cue: &Cue) -> io::Result<Option<DateTime<Utc>>> {
        if let Validity::Window { start, .. } = &cue.valid {
            return Ok(Some(*start));
        }
        let mut earliest = None;
        for hash in &cue.context_path {
            let written_at = self.load_context_for(cue, hash)?.meta.written_at;
            earliest = Some(match earliest {
                Some(e) if e <= written_at => e,
                _ => written_at,
            });
        }
        Ok(earliest)
    }

    fn check_supersedes_ordering(&self, cue: &Cue) -> io::Result<()> {
        let Some(targets) = cue.edges.get(&EdgeType::Supersedes) else {
            return Ok(());
        };
        let Some(cue_time) = self.effective_time(cue)? else {
            return Ok(());
        };
        for target_id in targets {
            let target = self.load_cue(target_id)?;
            if let Some(target_time) = self.effective_time(&target)? {
                if cue_time <= target_time {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "cue {} supersedes {} but is not later ({} <= {})",
                            cue.id, target_id, cue_time, target_time
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}
