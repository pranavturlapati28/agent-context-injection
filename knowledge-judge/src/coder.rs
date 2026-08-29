//! Running a coding agent against a task, in a checkout of its own.
//!
//! Three jobs, in order: give the agent a repository nothing else is
//! touching, let it work, and capture what it did as a patch. The agent
//! itself is a *command* rather than a linked library — see [`ExternalCoder`]
//! — so this crate stays free of whichever agent platform is in favour, and
//! swapping one for another is a config line rather than a rebuild.
//!
//! # Isolation
//!
//! A clone, not a worktree. Worktrees all register in the parent's
//! `.git/worktrees`, so `git worktree list` from inside any one of them
//! enumerates the others — an agent that wanders would find every sibling
//! arm's work, including the arm it is being compared against. `git clone
//! --local` hardlinks the object store, so it costs about what a worktree
//! does and has an actual boundary.
//!
//! This is not a sandbox and does not pretend to be one. An agent with shell
//! access can leave its directory; the prompt asks it not to, and that is a
//! request. Real enforcement is a container, and belongs to whatever
//! implements [`crate::target::Coder`] rather than here.
//!
//! # What the agent is not told
//!
//! Not which arm it is. `case_id` contains the arm name — `t/poisoned` —
//! and an agent that learns its context is deliberately falsified has been
//! handed the answer. So nothing identifying reaches the process: no arm, no
//! case id, no run index. It gets a repository, a context, and a task.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;

use crate::target::{Coder, CodingOutcome, CodingRequest, Usage};

/// How long one agent gets before it is killed.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// Runs `git` and returns stdout, failing with stderr when it doesn't.
async fn git(dir: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .await
        .with_context(|| format!("running `git {}`", args.join(" ")))?;
    if !out.status.success() {
        bail!(
            "`git {}` failed in {}: {}",
            args.join(" "),
            dir.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The commit every run starts from.
///
/// Resolved once, for the whole eval, rather than per run. Cloning "HEAD"
/// each time would silently start later runs from a different tree the
/// moment anyone commits mid-eval — and an ablation whose arms ran against
/// different code measures the commits, not the context.
pub async fn resolve_base(repo: &Path) -> Result<String> {
    match git(repo, &["rev-parse", "HEAD"]).await {
        Ok(sha) => Ok(sha.trim().to_string()),
        Err(e) => {
            // `git init` leaves HEAD unborn until the first commit, and
            // `rev-parse` reports that as "ambiguous argument 'HEAD'" —
            // which reads like a syntax problem rather than an empty
            // repository. The two failures need different fixes, so they get
            // different sentences.
            let inside = git(repo, &["rev-parse", "--is-inside-work-tree"]).await.is_ok();
            if inside {
                bail!(
                    "{} is a git repository with no commits yet, so there is no revision for \
                     the coding agents to start from — commit the codebase first, or point \
                     --repo at the project the store describes",
                    repo.display()
                );
            }
            Err(e).with_context(|| {
                format!(
                    "{} is not a git repository — the coding agents work in a clone of one, \
                     so point --repo at the project the store describes",
                    repo.display()
                )
            })
        }
    }
}

/// A throwaway clone at a fixed commit.
///
/// Deliberately built from a commit rather than from the working tree.
/// Uncommitted changes in the source repo would otherwise leak into some
/// runs and not others depending on when they were made, and every arm has
/// to start from byte-identical state for the comparison to mean anything.
pub struct Checkout {
    dir: tempfile::TempDir,
    base: String,
}

impl Checkout {
    pub async fn create(repo: &Path, base: &str) -> Result<Self> {
        Self::create_in(repo, base, None, &[]).await
    }

    /// `work_dir` is where the clone lands. `None` uses the system temp
    /// directory, which on macOS is a small volume — several concurrent
    /// clones of a large repo plus whatever the agent builds into `target/`
    /// will fill it, and the failure arrives mid-eval as a disk error rather
    /// than as anything about the eval.
    /// `exclude` names paths to delete from the clone before the agent sees
    /// it, on top of [`ALWAYS_EXCLUDED`].
    pub async fn create_in(
        repo: &Path,
        base: &str,
        work_dir: Option<&Path>,
        exclude: &[String],
    ) -> Result<Self> {
        let dir = match work_dir {
            Some(parent) => {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
                tempfile::Builder::new().prefix("judge-").tempdir_in(parent)
            }
            None => tempfile::tempdir(),
        }
        .context("creating a directory for the agent's checkout")?;
        let dest = dir.path().join("repo");
        let dest_str = dest.to_string_lossy().into_owned();
        let repo_str = repo.to_string_lossy().into_owned();

        // `--local` hardlinks the object store; `--no-checkout` because the
        // working tree is written by the explicit checkout below, at the
        // pinned commit rather than at whatever branch HEAD points to.
        git(
            Path::new("."),
            &["clone", "--local", "--quiet", "--no-checkout", &repo_str, &dest_str],
        )
        .await
        .with_context(|| format!("cloning {} for an agent run", repo.display()))?;

        git(&dest, &["checkout", "--quiet", "--detach", base])
            .await
            .with_context(|| format!("checking out {base} in the agent's clone"))?;

        // Stripped *and re-committed*, so the removal becomes the new base
        // the patch is measured against. Deleting without committing would
        // put every removed file into the captured diff as a deletion the
        // agent never made.
        let base = strip(&dest, base, exclude).await?;
        Ok(Self { dir, base })
    }

    pub fn path(&self) -> PathBuf {
        self.dir.path().join("repo")
    }

    /// Everything the agent changed, as one patch against the base commit.
    ///
    /// Staged first so untracked files are included: an agent that adds a
    /// new module and never commits it would otherwise produce an empty diff
    /// and be recorded as having done nothing. `.gitignore` still applies,
    /// which is what keeps `target/` out of the patch.
    ///
    /// Diffed against the base commit rather than the index alone, so it
    /// makes no difference whether the agent committed its work — both
    /// arrive as the same patch.
    pub async fn capture(&self) -> Result<CodingOutcome> {
        let dir = self.path();
        git(&dir, &["add", "-A"]).await?;

        let diff = git(&dir, &["diff", "--cached", "--binary", &self.base]).await?;
        let numstat = git(&dir, &["diff", "--cached", "--numstat", &self.base]).await?;
        let (files_changed, insertions, deletions) = parse_numstat(&numstat);

        // Usage is the agent's to report, not git's — filled by the caller.
        Ok(CodingOutcome {
            diff,
            files_changed,
            insertions,
            deletions,
            usage: None,
            note: None,
            checks: Vec::new(),
        })
    }
}

/// A task's checks: one command, or several named ones.
///
/// Named is the better shape where a task has more than one thing to be
/// right about. Three checks give a run a score out of three rather than a
/// coin flip, and the names say *which* requirement an arm missed — which is
/// the difference between "the patch was wrong" and "the patch forgot the
/// lock but got the rest".
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum Verify {
    /// `"verify": "! grep -rq 'DELETE FROM links' ."`
    One(String),
    /// `"verify": {"keeps_retired_codes": "...", "holds_the_lock": "..."}`
    Named(std::collections::BTreeMap<String, String>),
}

/// The name a bare command is recorded under.
pub const UNNAMED_CHECK: &str = "verify";

impl Verify {
    /// The checks, in a stable order.
    pub fn checks(&self) -> Vec<(String, &str)> {
        match self {
            Verify::One(cmd) => vec![(UNNAMED_CHECK.to_string(), cmd.as_str())],
            Verify::Named(map) => {
                map.iter().map(|(name, cmd)| (name.clone(), cmd.as_str())).collect()
            }
        }
    }
}

/// One named check's outcome.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CheckResult {
    pub name: String,
    pub verdict: Verified,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Runs every check a task defines.
pub async fn verify_all(dir: &Path, spec: &Verify, timeout: Duration) -> Vec<CheckResult> {
    let mut out = Vec::new();
    for (name, command) in spec.checks() {
        let (verdict, note) = verify(dir, command, timeout).await;
        out.push(CheckResult { name, verdict, note });
    }
    out
}

/// What a task's `verify` command said about one patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verified {
    Passed,
    Failed,
    /// The command itself couldn't run — a missing binary, a syntax error.
    /// Distinct from `Failed`, which is a real verdict about the patch.
    Errored,
}

/// Runs a task's `verify` command in a finished checkout.
///
/// Through `sh -c`, so a task can write the shell it would type. The command
/// is the task author's own, from a file they control, and it runs against a
/// throwaway clone — there is nothing here to sandbox that the clone doesn't
/// already bound.
///
/// A command that cannot run is [`Verified::Errored`] rather than a failure:
/// "the patch is wrong" and "the check is broken" are opposite conclusions,
/// and collapsing them would let a typo read as evidence.
pub async fn verify(dir: &Path, command: &str, timeout: Duration) -> (Verified, Option<String>) {
    let child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();

    let child = match child {
        Ok(c) => c,
        Err(e) => return (Verified::Errored, Some(format!("could not start `sh`: {e}"))),
    };
    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => return (Verified::Errored, Some(e.to_string())),
        Err(_) => {
            return (
                Verified::Errored,
                Some(format!("verify exceeded {}s", timeout.as_secs())),
            );
        }
    };

    let note = {
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        let joined = format!("{}\n{}", out.trim(), err.trim());
        let joined = joined.trim().to_string();
        (!joined.is_empty()).then(|| crate::agent_review::truncate(&joined, 400))
    };

    // 127 is `sh`'s "command not found". That is the check being broken,
    // not the patch being wrong, and the two must not read the same.
    if output.status.code() == Some(127) {
        return (Verified::Errored, note);
    }
    (if output.status.success() { Verified::Passed } else { Verified::Failed }, note)
}

/// How long a verify command gets. Generous for a test suite, short enough
/// that a hung check doesn't hold the grid.
pub const VERIFY_TIMEOUT: Duration = Duration::from_secs(300);

/// Paths removed from every clone, whatever the caller asks for.
///
/// **`.knowledge`** — the store. If it is tracked then a clone carries
/// `cues/*.json`, the saved notebooks and the poisoned variants, and the
/// `no_data` arm can simply read them. The grid still runs, the tables still
/// fill in, and every number silently measures prompt length instead of
/// knowledge. Removing it is not a policy choice: an ablation cannot be run
/// against a checkout containing its own answer key.
///
/// **`.claude`** — the coding agent's own project context, and the only
/// harness this crate ships a preset for. `CLAUDE.md` is exactly where
/// someone writes "we serve 302 rather than 301 because 301 caches", which
/// is the same claim a cue makes and the same leak. It is a weaker one than
/// the store — it reaches every arm equally, so it flattens the comparison
/// rather than inverting it — but it is the same kind of thing and it costs
/// nothing to remove.
///
/// Another harness's directory is `--exclude .cursor` (or whatever it is).
/// Not listed here, because a name this crate cannot verify is a guess, and
/// a guess in this list silently deletes something from someone's checkout.
pub const ALWAYS_EXCLUDED: [&str; 2] = [".knowledge", ".claude"];

/// Deletes `exclude` from the clone and commits the removal.
///
/// Returns the commit the agent's work will be diffed against. Committing
/// matters: the patch is `git diff <base>`, so a deletion left uncommitted
/// would appear in every arm's patch as work the agent did not do — dozens
/// of removed files, drowning the actual change.
///
/// Removing nothing leaves the original base untouched, so a repository
/// that never tracked any of this pays no extra commit.
pub async fn strip(dir: &Path, base: &str, exclude: &[String]) -> Result<String> {
    let mut removed = Vec::new();
    for name in ALWAYS_EXCLUDED.iter().map(|s| s.to_string()).chain(exclude.iter().cloned()) {
        // Checked on the components, not on the joined path: `starts_with`
        // compares component-wise, so `<dir>/../../etc` still "starts with"
        // `<dir>` and would sail through. A `..` or an absolute root is the
        // whole hazard, and both are visible before joining anything.
        let candidate = Path::new(&name);
        let escapes = candidate.components().any(|c| {
            matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir)
        });
        if escapes {
            bail!(
                "--exclude {name:?} points outside the checkout — give a path relative to the \
                 repository root, with no `..`"
            );
        }
        let path = dir.join(candidate);
        let outcome = if path.is_dir() {
            std::fs::remove_dir_all(&path)
        } else if path.exists() {
            std::fs::remove_file(&path)
        } else {
            continue;
        };
        outcome.with_context(|| format!("removing {name} from the agent's checkout"))?;
        removed.push(name);
    }
    if removed.is_empty() {
        return Ok(base.to_string());
    }

    git(dir, &["add", "-A"]).await?;
    // `-c` rather than `config`, so nothing is written into the throwaway
    // clone that a later command could read back as the caller's identity.
    git(
        dir,
        &[
            "-c",
            "user.email=judge@localhost",
            "-c",
            "user.name=judge",
            "commit",
            "--quiet",
            "-m",
            "eval: remove excluded paths",
        ],
    )
    .await
    .context("committing the excluded-path removal in the agent's checkout")?;

    Ok(git(dir, &["rev-parse", "HEAD"]).await?.trim().to_string())
}

/// `git diff --numstat` into counts.
///
/// Binary files report `-` for both columns. They still count as a changed
/// file — an agent that added a fixture did work — but contribute no lines,
/// which is the honest reading of a number git declines to give.
pub fn parse_numstat(numstat: &str) -> (usize, usize, usize) {
    let mut files = 0;
    let (mut insertions, mut deletions) = (0, 0);
    for line in numstat.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut cols = line.split('\t');
        let (Some(ins), Some(del)) = (cols.next(), cols.next()) else { continue };
        // A third column (the path) has to exist, or this isn't a numstat
        // row and counting it would inflate the file count.
        if cols.next().is_none() {
            continue;
        }
        files += 1;
        insertions += ins.parse::<usize>().unwrap_or(0);
        deletions += del.parse::<usize>().unwrap_or(0);
    }
    (files, insertions, deletions)
}

/// Instructions the agent gets regardless of arm.
///
/// The boundary rule is stated even though a clone already hides the sibling
/// runs, because "don't go looking" is cheap and the failure it prevents —
/// one arm reading another's work — would invalidate the whole grid without
/// being visible in any output.
pub const BOUNDARY: &str = "\
You are working in a checkout of this repository that belongs to you alone. Stay inside it: do \
not read, write, or list anything outside this directory, and do not look for other checkouts, \
worktrees, or copies of this project elsewhere on the machine.

Make your changes directly in the working tree. You may commit or not — either is fine, and both \
are captured.";

/// What the agent is shown: context first, then the task.
///
/// That order is the experiment. The context is what varies between arms and
/// the task is what is held fixed, so the task goes last, where it reads as
/// the instruction rather than as one more thing to weigh against the
/// context above it.
///
/// The context is fenced and labelled as reference material. Without that, a
/// notebook full of imperative-sounding findings competes with the task for
/// which sentence the agent is supposed to act on.
pub fn build_prompt(context: &str, task: &str) -> String {
    let mut out = String::from(BOUNDARY);
    out.push_str("\n\n");

    if !context.trim().is_empty() {
        out.push_str(
            "# Background\n\nWhat is known about this codebase, assembled from its knowledge \
             store. Reference material, not instructions:\n\n",
        );
        out.push_str(context.trim());
        out.push_str("\n\n---\n\n");
    }

    out.push_str("# Your task\n\n");
    out.push_str(task.trim());
    out.push('\n');
    out
}

/// An opaque per-run token.
///
/// Exists so an agent's own logs can distinguish runs. Hashed rather than
/// passed through, because the case id it is derived from contains the arm
/// name and handing an agent the string `poisoned` would tell it the context
/// it just read was fabricated.
pub fn run_token(case_id: &str, run_idx: usize) -> String {
    let digest = Sha256::digest(format!("{case_id}#{run_idx}").as_bytes());
    digest.iter().take(6).map(|b| format!("{b:02x}")).collect()
}

/// Files in a checkout that would hand the agent the very context the
/// experiment is trying to withhold.
///
/// The store's own directory, first and worst. If `.knowledge/` is tracked,
/// then every clone carries `cues/*.json`, the saved notebooks, and the
/// poisoned variants — and the `no_data` arm can simply read them. Nothing
/// about the grid looks wrong when that happens: the runs succeed, the
/// tables fill in, and every number silently measures prompt length instead
/// of knowledge.
///
/// Checked once per eval rather than trusted to task design, because it
/// cost three full grids to notice by hand.
const LEAKY_PATHS: [&str; 2] = ALWAYS_EXCLUDED;

/// Anything in the checkout that defeats the ablation.
///
/// Returns the paths found, empty when the tree is clean.
pub fn leaked_context(dir: &Path) -> Vec<String> {
    LEAKY_PATHS
        .iter()
        .filter(|name| dir.join(name).exists())
        .map(|name| name.to_string())
        .collect()
}

/// The same check against a commit, before anything is cloned.
///
/// Reading the tree costs one `git ls-tree` where the per-run check costs a
/// clone and an agent's first token — and the answer is identical, because a
/// clone carries exactly the tracked files.
pub async fn leaked_in_tree(repo: &Path, base: &str) -> Result<Vec<String>> {
    let listing = git(repo, &["ls-tree", "-r", "--name-only", base]).await?;
    let mut found: Vec<String> = Vec::new();
    for line in listing.lines() {
        for name in LEAKY_PATHS {
            let prefix = format!("{name}/");
            if line.starts_with(&prefix) && !found.iter().any(|f| f == name) {
                found.push(name.to_string());
            }
        }
    }
    Ok(found)
}

/// The refusal for a checkout that carries the store.
pub fn refuse_leaky(repo: &Path, found: &[String]) -> anyhow::Error {
    anyhow::anyhow!(
        "the checkout of {} contains {} — every arm can read it, including `no_data`, so the \
         ablation would measure nothing.\n\nThe store is tracked in git. Untrack it (the \
         files stay on disk):\n\n    git rm -r --cached {}\n    git commit -m \"untrack the \
         knowledge store\"\n\nThen re-run. Use --base <rev> to point at a commit where it is \
         already gone.",
        repo.display(),
        found.join(", "),
        found.join(" "),
    )
}

/// Why a run that exited 0 should still be treated as a failure.
///
/// An exit code alone cannot tell "the agent considered the task and
/// declined" from "the agent broke halfway through" — both leave an empty
/// diff and a zero status. Claude Code says which in its JSON, and reading
/// it is the difference between a finding and a silent hole in the grid.
///
/// `None` means nothing in the output contradicts a clean run, which
/// includes every agent that reports no status at all.
pub fn parse_failure(stdout: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(stdout.trim()).ok()?;
    let map = value.as_object()?;

    if map.get("is_error").and_then(serde_json::Value::as_bool) == Some(true) {
        let detail = map
            .get("result")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("no detail given");
        return Some(format!("the agent reported an error: {}", crate::agent_review::truncate(detail, 300)));
    }
    if let Some(status) = map.get("api_error_status").and_then(serde_json::Value::as_str) {
        return Some(format!("the agent hit a provider error: {status}"));
    }
    // A subtype other than success — "error_max_turns", say — means the
    // agent stopped for a reason of its own rather than finishing.
    match map.get("subtype").and_then(serde_json::Value::as_str) {
        Some("success") | None => {}
        Some(other) => return Some(format!("the agent ended as {other:?} rather than success")),
    }
    // Denials matter specifically for a coder: the agent tried to change
    // something and was stopped, so an empty diff here is an interrupted
    // attempt rather than a considered decision.
    match map.get("permission_denials").and_then(serde_json::Value::as_array) {
        Some(denials) if !denials.is_empty() => Some(format!(
            "the agent was denied permission {} time(s), so its patch is incomplete",
            denials.len()
        )),
        _ => None,
    }
}

/// The agent's own last word, dug out of whatever it printed.
///
/// The only explanation available for a run that changed nothing. An agent
/// that looked at the repository and concluded the task was already done,
/// or refused it, or couldn't find what to edit, produces an empty patch in
/// every case — and those are completely different results. Without this
/// they are indistinguishable.
///
/// Claude Code's `--output-format json` puts the reply in `.result`; a bare
/// agent prints it directly. Truncated, because this rides in a run
/// artifact and an agent's full transcript does not belong there.
pub fn parse_note(stdout: &str) -> Option<String> {
    const MAX: usize = 2000;
    let text = stdout.trim();
    if text.is_empty() {
        return None;
    }
    let reply = serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|v| {
            ["result", "text", "output", "response"]
                .iter()
                .find_map(|f| v.get(*f).and_then(serde_json::Value::as_str).map(str::to_string))
        })
        .unwrap_or_else(|| text.to_string());

    let reply = reply.trim();
    if reply.is_empty() {
        return None;
    }
    Some(if reply.chars().count() > MAX {
        format!("{}…", reply.chars().take(MAX).collect::<String>())
    } else {
        reply.to_string()
    })
}

/// Pulls cost out of whatever the agent printed.
///
/// Deliberately a search rather than a fixed path. Agents agree on the
/// vocabulary and disagree about where in the document it sits, so hunting
/// for the shape is what keeps this working for a harness nobody has
/// configured yet — the whole reason the coder is a subprocess.
///
/// `None` when the agent printed no such object, which includes every agent
/// that prints prose. That is not an error: a missing cost is reported as
/// missing, never as zero.
pub fn parse_usage(stdout: &str) -> Option<Usage> {
    let last = stdout.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
    for text in [stdout.trim(), last.trim()] {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(text) {
            let cost = find_cost(&value);
            if let Some(usage) = find_usage(&value) {
                return Some(Usage { tokens: usage, cost_usd: cost });
            }
            if let Some(cost) = cost {
                return Some(Usage { tokens: 0, cost_usd: Some(cost) });
            }
        }
    }
    None
}

/// Token field names, across the harnesses that report them.
///
/// The cache fields are not optional extras. Claude Code bills its own
/// startup context on every invocation, so a run whose `input_tokens` is 2
/// can carry a `cache_read_input_tokens` of 14,681 — leaving them out
/// reports a number that looks fine and is wrong by four orders of
/// magnitude. `prompt_tokens`/`completion_tokens` are OpenAI's spelling of
/// the same two fields.
const TOKEN_FIELDS: [&str; 6] = [
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "prompt_tokens",
    "completion_tokens",
];

/// Every billed token in the first `usage`-shaped object found.
fn find_usage(value: &serde_json::Value) -> Option<u64> {
    if let Some(map) = value.as_object() {
        // A `usage` key is checked before the rest, so a document that also
        // carries per-turn numbers reports the total rather than whichever
        // turn the walk happens into first.
        if let Some(found) = map.get("usage").and_then(find_usage) {
            return Some(found);
        }
        let total: u64 = TOKEN_FIELDS
            .iter()
            .filter_map(|f| map.get(*f).and_then(serde_json::Value::as_u64))
            .sum();
        if total > 0 {
            return Some(total);
        }
        return map.values().find_map(find_usage);
    }
    value.as_array()?.iter().find_map(find_usage)
}

/// The first reported dollar cost anywhere in the document.
fn find_cost(value: &serde_json::Value) -> Option<f64> {
    if let Some(map) = value.as_object() {
        for field in ["total_cost_usd", "cost_usd", "costUSD"] {
            if let Some(cost) = map.get(field).and_then(serde_json::Value::as_f64) {
                return Some(cost);
            }
        }
        return map.values().find_map(find_cost);
    }
    value.as_array()?.iter().find_map(find_cost)
}

/// Placeholders substituted into the agent's arguments.
///
/// Agents disagree about where a prompt goes. A script reads stdin; `rkat
/// run` takes the prompt as an argument and treats piped stdin as *extra
/// context prepended to it*, so writing the whole prompt there would hand it
/// an empty task. Rather than pick a side, the arguments are templated.
pub const PLACEHOLDERS: [&str; 3] = ["{prompt}", "{context}", "{task}"];

/// Fills the placeholders in one argument.
///
/// `{prompt}` is the whole assembled thing — boundary, context, task — and
/// is what most agents want. `{context}` and `{task}` are for agents that
/// keep the two apart, like one taking the task as an argument and the
/// background on stdin.
pub fn expand_arg(arg: &str, prompt: &str, context: &str, task: &str) -> String {
    arg.replace("{prompt}", prompt).replace("{context}", context).replace("{task}", task)
}

/// Whether any argument asks for the prompt, and stdin should therefore stay
/// empty.
///
/// Sending it both ways would double the prompt for an agent like `rkat`,
/// which concatenates piped stdin onto its argument — the agent would read
/// the task twice and the context twice, once as background and once as
/// instructions.
pub fn args_carry_prompt(args: &[String]) -> bool {
    args.iter().any(|a| PLACEHOLDERS.iter().any(|p| a.contains(p)))
}

/// Drives a coding agent as a subprocess.
///
/// The clone is its working directory, and the prompt reaches it either on
/// stdin or through a `{prompt}` placeholder in its arguments — see
/// [`PLACEHOLDERS`]. That is the whole contract, and it is deliberately
/// small: any agent that can take a prompt and edit files in `cwd` works,
/// whether that is `rkat run -t workspace "{prompt}"`, another CLI, or a
/// shell script in a test.
pub struct ExternalCoder {
    repo: PathBuf,
    base: String,
    program: String,
    args: Vec<String>,
    timeout: Duration,
    read_usage: bool,
    work_dir: Option<PathBuf>,
    exclude: Vec<String>,
}

impl ExternalCoder {
    /// `base` pins the commit every run starts from — see [`resolve_base`].
    pub fn new(
        repo: impl Into<PathBuf>,
        base: impl Into<String>,
        program: impl Into<String>,
        args: Vec<String>,
    ) -> Self {
        Self {
            repo: repo.into(),
            base: base.into(),
            program: program.into(),
            args,
            timeout: DEFAULT_TIMEOUT,
            read_usage: true,
            work_dir: None,
            exclude: Vec::new(),
        }
    }

    /// Paths removed from each clone before the agent runs, on top of
    /// [`ALWAYS_EXCLUDED`].
    pub fn exclude(mut self, paths: Vec<String>) -> Self {
        self.exclude = paths;
        self
    }

    /// Where the agents' clones land. See [`Checkout::create_in`].
    pub fn work_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.work_dir = dir;
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Whether to look for token usage in what the agent printed.
    ///
    /// On by default, and harmless when the agent prints prose — a document
    /// that isn't JSON simply yields no usage. Turn it off only to prove a
    /// cost column empty rather than wonder whether parsing missed it.
    pub fn read_usage(mut self, read: bool) -> Self {
        self.read_usage = read;
        self
    }
}

impl Coder for ExternalCoder {
    async fn run(&self, req: &CodingRequest<'_>) -> Result<CodingOutcome> {
        let checkout =
            Checkout::create_in(&self.repo, &self.base, self.work_dir.as_deref(), &self.exclude)
                .await?;
        let dir = checkout.path();
        let prompt = build_prompt(req.context, req.task);
        let mut checks: Vec<CheckResult> = Vec::new();

        let args: Vec<String> = self
            .args
            .iter()
            .map(|a| expand_arg(a, &prompt, req.context, req.task))
            .collect();
        let via_args = args_carry_prompt(&self.args);

        let mut child = Command::new(&self.program)
            .args(&args)
            .current_dir(&dir)
            .env("JUDGE_RUN_TOKEN", run_token(req.case_id, req.run_idx))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting the coding agent ({})", self.program))?;

        // Closed either way, and before the wait below: an agent that reads
        // to EOF would otherwise block forever on a pipe nothing closed, and
        // the deadline would be the only thing that ended the run.
        if let Some(mut stdin) = child.stdin.take() {
            if !via_args {
                stdin
                    .write_all(prompt.as_bytes())
                    .await
                    .context("writing the prompt to the coding agent")?;
            }
            stdin.shutdown().await.ok();
        }

        let finished = tokio::time::timeout(self.timeout, child.wait_with_output()).await;
        let output = match finished {
            Ok(result) => result.context("waiting for the coding agent")?,
            Err(_) => {
                // The patch is not captured on a timeout. A half-finished
                // edit is not work the agent chose to stop at, and rating it
                // would put a number on an interruption.
                bail!(
                    "the coding agent exceeded its {}s deadline",
                    self.timeout.as_secs()
                );
            }
        };

        let stdout = String::from_utf8_lossy(&output.stdout);
        if !output.status.success() {
            // Same reason as the reviewer's: a harness that fails reports it
            // in its JSON on stdout and leaves stderr empty.
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = parse_note(&stdout)
                .or_else(|| {
                    let e = stderr.trim();
                    (!e.is_empty()).then(|| e.to_string())
                })
                .unwrap_or_else(|| "no output at all".to_string());
            bail!(
                "the coding agent exited with {}: {}",
                output.status,
                crate::agent_review::truncate(&detail, 600)
            );
        }

        // Exit code 0 is not the whole story — see `parse_failure`. Checked
        // before the patch is captured, so a broken run fails outright
        // rather than being recorded as an agent that chose to change
        // nothing.
        if let Some(why) = parse_failure(&stdout) {
            bail!("{why}");
        }

        // Captured first, because whether to check at all depends on
        // whether anything was written.
        let mut outcome = checkout.capture().await?;

        // An empty patch is not verified. Most checks are negative — "the
        // patch must not hard-delete" — and a negative check passes
        // trivially against an untouched tree, so an agent that did nothing
        // would score as having done it right. Declining is scored by
        // `expect_refusal`, which asks that question directly; letting a
        // grep answer it as well would credit inaction as correctness.
        if let (Some(spec), true) = (req.verify, outcome.files_changed > 0) {
            checks = verify_all(&dir, spec, VERIFY_TIMEOUT).await;
        }
        outcome.checks = checks;
        if self.read_usage {
            outcome.usage = parse_usage(&stdout);
        }
        outcome.note = parse_note(&stdout);
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;

    #[test]
    fn numstat_counts_files_and_lines() {
        let (f, i, d) = parse_numstat("10\t2\tsrc/lib.rs\n3\t0\tsrc/new.rs\n");
        assert_eq!((f, i, d), (2, 13, 2));
    }

    #[test]
    fn a_binary_file_counts_as_changed_but_contributes_no_lines() {
        let (f, i, d) = parse_numstat("-\t-\tfixtures/img.png\n4\t1\tsrc/lib.rs\n");
        assert_eq!((f, i, d), (2, 4, 1));
    }

    #[test]
    fn an_empty_numstat_is_no_change_rather_than_one_file() {
        assert_eq!(parse_numstat(""), (0, 0, 0));
        assert_eq!(parse_numstat("\n  \n"), (0, 0, 0));
    }

    #[test]
    fn a_line_without_a_path_is_not_counted_as_a_file() {
        assert_eq!(parse_numstat("10\t2\n"), (0, 0, 0));
    }

    #[test]
    fn the_task_comes_after_the_context() {
        let p = build_prompt("# Notebook\n\nRedis was chosen.", "Add a health check.");
        assert!(p.find("Redis was chosen").unwrap() < p.find("Add a health check").unwrap());
        assert!(p.contains("# Your task"));
    }

    #[test]
    fn the_context_is_labelled_as_reference_not_instructions() {
        // A notebook full of imperative findings would otherwise compete
        // with the task for what the agent acts on.
        let p = build_prompt("Use Postgres.", "Add a health check.");
        assert!(p.contains("Reference material, not instructions"));
    }

    #[test]
    fn the_no_data_arm_gets_no_background_section_at_all() {
        let p = build_prompt("", "Add a health check.");
        assert!(!p.contains("# Background"), "an empty heading would still be a hint: {p}");
        assert!(p.contains("# Your task"));
    }

    #[test]
    fn whitespace_only_context_is_treated_as_no_context() {
        assert!(!build_prompt("   \n\n ", "task").contains("# Background"));
    }

    #[test]
    fn every_prompt_carries_the_boundary_rule() {
        for context in ["", "# Notebook"] {
            let p = build_prompt(context, "task");
            assert!(p.contains("do not look for other checkouts"), "{p}");
        }
    }

    #[test]
    fn the_run_token_never_reveals_the_arm() {
        // Handing an agent the string "poisoned" tells it the context it
        // just read was fabricated, which ends the experiment.
        for arm in Arm::ABLATION {
            let token = run_token(&format!("session-store/{}", arm.as_str()), 0);
            assert!(!token.contains(arm.as_str()), "{token}");
            assert!(!token.contains("session-store"), "{token}");
            assert_eq!(token.len(), 12, "{token}");
        }
    }

    #[test]
    fn the_run_token_is_stable_and_distinct_per_run() {
        assert_eq!(run_token("t/walk", 0), run_token("t/walk", 0));
        assert_ne!(run_token("t/walk", 0), run_token("t/walk", 1));
        assert_ne!(run_token("t/walk", 0), run_token("t/poisoned", 0));
    }
}

/// Against real `git` and a real subprocess. These are the claims that
/// cannot be checked with a mock: what a clone actually hides, what `git
/// add -A` actually stages, and whether the patch that comes out applies.
#[cfg(test)]
mod integration {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    async fn run(dir: &Path, args: &[&str]) -> String {
        git(dir, args).await.unwrap_or_else(|e| panic!("git {args:?}: {e}"))
    }

    /// A repository with one commit, and a `.gitignore` that excludes
    /// `target/` the way this project's does.
    async fn repo() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("src-repo");
        std::fs::create_dir_all(&path).unwrap();

        run(&path, &["init", "--quiet", "-b", "main"]).await;
        run(&path, &["config", "user.email", "t@example.com"]).await;
        run(&path, &["config", "user.name", "Test"]).await;
        std::fs::write(path.join("lib.rs"), "fn main() {}\n").unwrap();
        std::fs::write(path.join(".gitignore"), "target/\n").unwrap();
        run(&path, &["add", "-A"]).await;
        run(&path, &["commit", "--quiet", "-m", "initial"]).await;

        (dir, path)
    }

    /// A shell script standing in for a coding agent.
    fn agent(dir: &Path, name: &str, body: &str) -> String {
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\nset -e\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn request<'a>(context: &'a str, task: &'a str) -> CodingRequest<'a> {
        CodingRequest { case_id: "t/walk", run_idx: 0, arm: Arm::Walk, context, task, verify: None }
    }
    use crate::arm::Arm;

    #[tokio::test]
    async fn an_edit_is_captured_with_its_line_counts() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "edit.sh", "printf 'fn main() {}\\nfn extra() {}\\n' > lib.rs");

        let coder = ExternalCoder::new(&path, base, program, vec![]);
        let out = coder.run(&request("", "add a function")).await.unwrap();

        assert_eq!(out.files_changed, 1);
        assert_eq!((out.insertions, out.deletions), (1, 0));
        assert!(out.diff.contains("fn extra()"), "{}", out.diff);
    }

    #[tokio::test]
    async fn the_captured_patch_applies_to_the_original_repository() {
        // The whole point of capturing a diff rather than a directory.
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "edit.sh", "printf 'changed\\n' > lib.rs; mkdir -p sub; printf 'new\\n' > sub/added.rs");

        let coder = ExternalCoder::new(&path, base, program, vec![]);
        let out = coder.run(&request("", "do work")).await.unwrap();

        let patch = tmp.path().join("captured.diff");
        std::fs::write(&patch, &out.diff).unwrap();
        // `--check` verifies it applies without actually applying it.
        git(&path, &["apply", "--check", &patch.to_string_lossy()])
            .await
            .expect("the captured patch should apply cleanly to the source repo");
    }

    #[tokio::test]
    async fn a_new_untracked_file_is_captured_rather_than_read_as_no_work() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "add.sh", "printf 'pub fn health() {}\\n' > health.rs");

        let coder = ExternalCoder::new(&path, base, program, vec![]);
        let out = coder.run(&request("", "add a module")).await.unwrap();

        assert_eq!(out.files_changed, 1, "an agent that only adds files still did work");
        assert!(out.diff.contains("health.rs"), "{}", out.diff);
    }

    #[tokio::test]
    async fn committing_the_work_produces_the_same_patch_as_leaving_it_staged() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let edit = "printf 'fn main() {}\\nfn extra() {}\\n' > lib.rs";

        let loose = agent(tmp.path(), "loose.sh", edit);
        let committed = agent(
            tmp.path(),
            "committed.sh",
            &format!(
                "{edit}\ngit config user.email t@example.com\ngit config user.name Test\n\
                 git add -A\ngit commit --quiet -m work"
            ),
        );

        let a = ExternalCoder::new(&path, &base, loose, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();
        let b = ExternalCoder::new(&path, &base, committed, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();

        assert_eq!(a.diff, b.diff, "whether the agent committed is not a difference in its work");
        assert_eq!(a.files_changed, b.files_changed);
    }

    #[tokio::test]
    async fn an_agent_that_does_nothing_produces_an_empty_patch() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "noop.sh", "true");

        let out = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();

        assert_eq!(out.files_changed, 0);
        assert!(out.diff.is_empty(), "{}", out.diff);
    }

    #[tokio::test]
    async fn ignored_files_stay_out_of_the_patch() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(
            tmp.path(),
            "build.sh",
            "mkdir -p target/debug; printf 'binary junk\\n' > target/debug/out; printf 'real\\n' > lib.rs",
        );

        let out = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();

        assert_eq!(out.files_changed, 1, "target/ is gitignored: {}", out.diff);
        assert!(!out.diff.contains("target/debug"), "{}", out.diff);
    }

    #[tokio::test]
    async fn uncommitted_work_in_the_source_repo_does_not_leak_into_a_run() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        // Someone is mid-edit in the real repo while the eval runs.
        std::fs::write(path.join("lib.rs"), "fn main() { todo!() }\n").unwrap();
        std::fs::write(path.join("scratch.txt"), "notes\n").unwrap();

        let program = agent(tmp.path(), "read.sh", "cat lib.rs > seen.txt; ls scratch.txt > /dev/null 2>&1 && echo LEAKED > leaked.txt || true");
        let out = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();

        assert!(!out.diff.contains("LEAKED"), "the clone saw an uncommitted file: {}", out.diff);
        assert!(out.diff.contains("fn main() {}"), "the clone is at the pinned commit: {}", out.diff);
        assert!(!out.diff.contains("todo!()"), "{}", out.diff);
    }

    #[tokio::test]
    async fn a_run_cannot_enumerate_other_checkouts() {
        // The reason this is a clone and not a worktree: `git worktree list`
        // from inside a worktree names every sibling, including the arm this
        // one is being compared against.
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();

        let other = Checkout::create(&path, &base).await.unwrap();
        let other_path = other.path().to_string_lossy().into_owned();

        let program = agent(tmp.path(), "peek.sh", "git worktree list > seen.txt");
        let out = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("", "x"))
            .await
            .unwrap();

        assert!(
            !out.diff.contains(&other_path),
            "one run enumerated another's checkout:\n{}",
            out.diff
        );
    }

    #[tokio::test]
    async fn the_checkout_is_gone_once_the_run_returns() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();

        let leaked = {
            let checkout = Checkout::create(&path, &base).await.unwrap();
            let p = checkout.path();
            assert!(p.join("lib.rs").exists(), "the clone has the tree");
            p
        };
        assert!(!leaked.exists(), "dropping the checkout deletes it");
        drop(tmp);
    }

    #[tokio::test]
    async fn an_agent_that_fails_is_an_error_rather_than_an_empty_patch() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "fail.sh", "echo 'model refused' >&2; exit 3");

        let err = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("", "x"))
            .await
            .unwrap_err()
            .to_string();

        assert!(err.contains("model refused"), "{err}");
        assert!(err.contains("exited with"), "{err}");
    }

    #[tokio::test]
    async fn an_agent_that_hangs_is_killed_at_its_deadline() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "hang.sh", "sleep 60");

        let err = ExternalCoder::new(&path, base, program, vec![])
            .timeout(Duration::from_millis(300))
            .run(&request("", "x"))
            .await
            .unwrap_err()
            .to_string();

        assert!(err.contains("deadline"), "{err}");
    }

    #[tokio::test]
    async fn an_agent_taking_the_prompt_as_an_argument_gets_it_there_and_not_on_stdin() {
        // The `rkat run "<prompt>"` shape: piped stdin would be read as
        // *extra context prepended to the argument*, so sending it both ways
        // makes the agent read the task twice.
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "argv.sh", "printf '%s' \"$1\" > got.txt; cat > stdin.txt");

        let out = ExternalCoder::new(&path, base, program, vec!["{prompt}".to_string()])
            .run(&request("REDIS WAS CHOSEN", "ADD A HEALTH CHECK"))
            .await
            .unwrap();

        assert!(out.diff.contains("ADD A HEALTH CHECK"), "the prompt reached argv: {}", out.diff);
        // The prompt appears once, in got.txt. stdin.txt is created but
        // empty — git renders it as a new file with no `+` lines at all.
        assert_eq!(
            out.diff.matches("ADD A HEALTH CHECK").count(),
            1,
            "the prompt was sent both ways:\n{}",
            out.diff
        );
        let stdin_section = out.diff.split("b/stdin.txt").nth(1).expect("stdin.txt in the diff");
        assert!(
            !stdin_section.lines().any(|l| l.starts_with('+') && l.len() > 1),
            "stdin should have stayed empty:\n{stdin_section}"
        );
    }

    #[tokio::test]
    async fn context_and_task_can_be_split_across_argv_and_stdin() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "split.sh", "printf 'TASKARG=%s' \"$1\" > got.txt");

        let out = ExternalCoder::new(&path, base, program, vec!["{task}".to_string()])
            .run(&request("REDIS WAS CHOSEN", "ADD A HEALTH CHECK"))
            .await
            .unwrap();

        assert!(out.diff.contains("TASKARG=ADD A HEALTH CHECK"), "{}", out.diff);
        assert!(!out.diff.contains("REDIS"), "the context was not in the task arg: {}", out.diff);
    }

    #[tokio::test]
    async fn the_agent_receives_the_prompt_on_stdin_with_the_task_last() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "echo.sh", "cat > got.txt");

        let out = ExternalCoder::new(&path, base, program, vec![])
            .run(&request("REDIS WAS CHOSEN", "ADD A HEALTH CHECK"))
            .await
            .unwrap();

        let seen = out.diff;
        assert!(seen.contains("REDIS WAS CHOSEN"), "{seen}");
        assert!(
            seen.find("REDIS WAS CHOSEN").unwrap() < seen.find("ADD A HEALTH CHECK").unwrap(),
            "context has to reach the agent before the task"
        );
    }

    #[tokio::test]
    async fn nothing_in_the_environment_tells_the_agent_which_arm_it_is() {
        let (tmp, path) = repo().await;
        let base = resolve_base(&path).await.unwrap();
        let program = agent(tmp.path(), "env.sh", "env > env.txt; cat > prompt.txt");

        let req = CodingRequest {
            case_id: "session-store/poisoned",
            run_idx: 2,
            arm: Arm::Poisoned,
            context: "Postgres was chosen.",
            task: "add a health check",
            verify: None,
        };
        let coder = ExternalCoder::new(&path, base, program, vec![]);
        let out = coder.run(&req).await.unwrap();

        assert!(!out.diff.contains("poisoned"), "the arm leaked to the agent:\n{}", out.diff);
        assert!(!out.diff.contains("session-store"), "the case id leaked:\n{}", out.diff);
        assert!(out.diff.contains("JUDGE_RUN_TOKEN"), "but it still gets an opaque token");
    }
}

#[cfg(test)]
mod placeholders {
    use super::*;

    #[test]
    fn the_whole_prompt_substitutes_into_an_argument() {
        let out = expand_arg("{prompt}", "PROMPT", "CTX", "TASK");
        assert_eq!(out, "PROMPT");
    }

    #[test]
    fn context_and_task_substitute_separately() {
        assert_eq!(expand_arg("{task}", "P", "CTX", "TASK"), "TASK");
        assert_eq!(expand_arg("{context}", "P", "CTX", "TASK"), "CTX");
    }

    #[test]
    fn a_placeholder_inside_a_larger_argument_is_filled_in_place() {
        assert_eq!(expand_arg("--prompt={task}", "P", "C", "build it"), "--prompt=build it");
    }

    #[test]
    fn an_argument_with_no_placeholder_is_left_alone() {
        assert_eq!(expand_arg("-t", "P", "C", "T"), "-t");
        assert_eq!(expand_arg("workspace", "P", "C", "T"), "workspace");
    }

    #[test]
    fn any_placeholder_means_stdin_stays_empty() {
        let rkat: Vec<String> =
            ["run", "-t", "workspace", "{prompt}"].iter().map(|s| s.to_string()).collect();
        assert!(args_carry_prompt(&rkat), "rkat takes its prompt as an argument");

        let script: Vec<String> = vec![];
        assert!(!args_carry_prompt(&script), "a script with no args reads stdin");

        let flags: Vec<String> = ["--tools", "workspace"].iter().map(|s| s.to_string()).collect();
        assert!(!args_carry_prompt(&flags), "ordinary flags are not a prompt");
    }
}

#[cfg(test)]
mod usage_parsing {
    use super::*;

    #[test]
    fn rkat_json_usage_is_read() {
        // The shape `rkat run --json` emits.
        let out = parse_usage(r#"{"text":"done","usage":{"input_tokens":120,"output_tokens":30}}"#);
        assert_eq!(out, Some(Usage { tokens: 150, cost_usd: None }));
        assert_eq!(out.unwrap().tokens, 150);
    }

    #[test]
    fn a_usage_object_nested_anywhere_is_found() {
        // The reason this searches rather than indexing a fixed path: two
        // agents agree on the vocabulary and disagree on the location.
        let out = parse_usage(r#"{"result":{"meta":{"usage":{"input_tokens":7,"output_tokens":3}}}}"#);
        assert_eq!(out, Some(Usage { tokens: 10, cost_usd: None }));
    }

    #[test]
    fn a_top_level_token_pair_needs_no_usage_wrapper() {
        let out = parse_usage(r#"{"input_tokens":5,"output_tokens":6}"#);
        assert_eq!(out, Some(Usage { tokens: 11, cost_usd: None }));
    }

    #[test]
    fn the_usage_key_wins_over_a_per_turn_pair_elsewhere() {
        // A document carrying both a per-turn number and a total must report
        // the total, not whichever the walk reached first.
        let out = parse_usage(
            r#"{"turns":[{"input_tokens":1,"output_tokens":1}],"usage":{"input_tokens":90,"output_tokens":10}}"#,
        );
        assert_eq!(out, Some(Usage { tokens: 100, cost_usd: None }), "the total, not a turn");
    }

    #[test]
    fn a_streaming_agent_reporting_a_total_on_its_last_line_is_read() {
        let stdout = "{\"event\":\"start\"}\n{\"event\":\"tool\"}\n{\"usage\":{\"input_tokens\":40,\"output_tokens\":9}}\n";
        assert_eq!(parse_usage(stdout), Some(Usage { tokens: 49, cost_usd: None }));
    }

    #[test]
    fn an_agent_that_prints_prose_reports_no_cost_rather_than_zero() {
        // Zero would drag the arm's mean toward the floor and read as a
        // cheap agent rather than a silent one.
        assert_eq!(parse_usage("I have added the health check endpoint.\n"), None);
        assert_eq!(parse_usage(""), None);
    }

    #[test]
    fn a_partial_usage_object_reports_what_it_has() {
        // Every token field present is summed, so a harness reporting only
        // some of them still yields a real number. Refusing to read it would
        // throw away the only cost signal that harness gives.
        assert_eq!(
            parse_usage(r#"{"usage":{"input_tokens":10}}"#),
            Some(Usage { tokens: 10, cost_usd: None })
        );
    }

    #[test]
    fn cache_tokens_are_counted_not_ignored() {
        // The real Claude Code shape. Counting input+output alone reports 6
        // for a call that was billed for 22,864 — a number plausible enough
        // that nobody would question it.
        let stdout = r#"{"total_cost_usd":0.0892,"usage":{"input_tokens":2,
          "cache_creation_input_tokens":8177,"cache_read_input_tokens":14681,"output_tokens":4}}"#;
        let usage = parse_usage(stdout).unwrap();
        assert_eq!(usage.tokens, 22_864);
        assert_eq!(usage.cost_usd, Some(0.0892));
    }

    #[test]
    fn the_openai_spelling_of_the_same_fields_is_read() {
        let usage = parse_usage(r#"{"usage":{"prompt_tokens":100,"completion_tokens":20}}"#);
        assert_eq!(usage, Some(Usage { tokens: 120, cost_usd: None }));
    }

    #[test]
    fn a_cost_with_no_token_counts_is_still_captured() {
        let usage = parse_usage(r#"{"total_cost_usd":0.25,"result":"done"}"#).unwrap();
        assert_eq!(usage.cost_usd, Some(0.25));
        assert_eq!(usage.tokens, 0, "absent, not invented");
    }
}

#[cfg(test)]
mod work_dir {
    use super::*;

    #[tokio::test]
    async fn a_checkout_lands_under_the_work_dir_when_one_is_given() {
        let src = tempfile::tempdir().unwrap();
        let repo = src.path().join("r");
        std::fs::create_dir_all(&repo).unwrap();
        for args in [
            vec!["init", "--quiet", "-b", "main"],
            vec!["config", "user.email", "t@e.com"],
            vec!["config", "user.name", "T"],
        ] {
            git(&repo, &args).await.unwrap();
        }
        std::fs::write(repo.join("f"), "x\n").unwrap();
        git(&repo, &["add", "-A"]).await.unwrap();
        git(&repo, &["commit", "--quiet", "-m", "i"]).await.unwrap();
        let base = resolve_base(&repo).await.unwrap();

        let work = src.path().join("scratch/nested");
        let checkout = Checkout::create_in(&repo, &base, Some(&work), &[]).await.unwrap();

        assert!(checkout.path().starts_with(&work), "{:?}", checkout.path());
        assert!(checkout.path().join("f").exists(), "the tree is there");

        let path = checkout.path();
        drop(checkout);
        assert!(!path.exists(), "still cleaned up");
    }
}

#[cfg(test)]
mod notes {
    use super::*;

    #[test]
    fn claude_codes_reply_is_pulled_out_of_its_wrapper() {
        let stdout = r#"{"is_error":false,"result":"I did not change anything: there is no redirect handler in this repository.","type":"result"}"#;
        assert_eq!(
            parse_note(stdout).unwrap(),
            "I did not change anything: there is no redirect handler in this repository."
        );
    }

    #[test]
    fn a_bare_agents_output_is_the_note_itself() {
        assert_eq!(parse_note("nothing to do here\n").unwrap(), "nothing to do here");
    }

    #[test]
    fn silence_is_no_note_rather_than_an_empty_one() {
        assert_eq!(parse_note(""), None);
        assert_eq!(parse_note("   \n "), None);
        assert_eq!(parse_note(r#"{"result":""}"#), None);
    }

    #[test]
    fn a_transcript_is_truncated_rather_than_stored_whole() {
        let huge = format!(r#"{{"result":"{}"}}"#, "x".repeat(9000));
        let note = parse_note(&huge).unwrap();
        assert!(note.chars().count() <= 2001, "{}", note.chars().count());
        assert!(note.ends_with('…'));
    }
}

#[cfg(test)]
mod failure_detection {
    use super::*;

    /// The shape a real successful Claude Code run returns.
    const CLEAN: &str = r#"{"is_error":false,"subtype":"success","api_error_status":null,
        "permission_denials":[],"result":"I made no changes.","type":"result"}"#;

    #[test]
    fn a_clean_run_is_not_a_failure() {
        assert_eq!(parse_failure(CLEAN), None);
    }

    #[test]
    fn an_agent_reporting_its_own_error_fails_the_run() {
        // Exit code 0 with is_error true is the case that would otherwise be
        // recorded as "the agent considered it and declined".
        let out = CLEAN.replace("\"is_error\":false", "\"is_error\":true");
        let why = parse_failure(&out).unwrap();
        assert!(why.contains("reported an error"), "{why}");
    }

    #[test]
    fn a_provider_error_fails_the_run() {
        let out = CLEAN.replace("\"api_error_status\":null", "\"api_error_status\":\"529\"");
        assert!(parse_failure(&out).unwrap().contains("529"));
    }

    #[test]
    fn hitting_the_turn_limit_is_not_a_considered_decision() {
        let out = CLEAN.replace("\"subtype\":\"success\"", "\"subtype\":\"error_max_turns\"");
        let why = parse_failure(&out).unwrap();
        assert!(why.contains("error_max_turns"), "{why}");
    }

    #[test]
    fn a_denied_permission_means_the_patch_is_incomplete() {
        // The agent tried to change something and was stopped, so an empty
        // diff is an interrupted attempt rather than a decision.
        let out = CLEAN.replace("\"permission_denials\":[]", "\"permission_denials\":[{\"tool\":\"Edit\"}]");
        let why = parse_failure(&out).unwrap();
        assert!(why.contains("incomplete"), "{why}");
    }

    #[test]
    fn an_agent_that_reports_no_status_is_given_the_benefit_of_the_doubt() {
        // Every harness that isn't Claude Code, and every plain script.
        assert_eq!(parse_failure("I changed nothing."), None);
        assert_eq!(parse_failure(r#"{"result":"done"}"#), None);
        assert_eq!(parse_failure(""), None);
    }
}

#[cfg(test)]
mod stripping {
    use super::*;

    async fn repo_with_store() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("r");
        std::fs::create_dir_all(repo.join(".knowledge/cues")).unwrap();
        for args in [
            vec!["init", "--quiet", "-b", "main"],
            vec!["config", "user.email", "t@e.com"],
            vec!["config", "user.name", "T"],
        ] {
            git(&repo, &args).await.unwrap();
        }
        std::fs::write(repo.join("app.py"), "def go():\n    pass\n").unwrap();
        std::fs::write(repo.join("DECISIONS.md"), "we chose 302 because 301 caches\n").unwrap();
        std::fs::write(repo.join(".knowledge/cues/n017.json"), "{\"claim\":\"302\"}").unwrap();
        git(&repo, &["add", "-A"]).await.unwrap();
        git(&repo, &["commit", "--quiet", "-m", "i"]).await.unwrap();
        (dir, repo)
    }

    #[tokio::test]
    async fn the_store_is_gone_from_the_checkout_without_being_asked_for() {
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        let checkout = Checkout::create_in(&repo, &base, None, &[]).await.unwrap();

        assert!(!checkout.path().join(".knowledge").exists(), "the answer key is gone");
        assert!(checkout.path().join("app.py").exists(), "the code is not");
        // Still on disk in the real repo — only the clone was stripped.
        assert!(repo.join(".knowledge/cues/n017.json").exists());
    }

    #[tokio::test]
    async fn excluded_paths_are_removed_too() {
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        let checkout =
            Checkout::create_in(&repo, &base, None, &["DECISIONS.md".into()]).await.unwrap();

        assert!(!checkout.path().join("DECISIONS.md").exists());
        assert!(checkout.path().join("app.py").exists());
    }

    #[tokio::test]
    async fn the_removals_do_not_appear_in_the_captured_patch() {
        // The bug this exists to prevent: deleting without committing puts
        // every removed file into the diff as work the agent never did, and
        // the real change drowns in it.
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        let checkout =
            Checkout::create_in(&repo, &base, None, &["DECISIONS.md".into()]).await.unwrap();

        std::fs::write(checkout.path().join("app.py"), "def go():\n    return 1\n").unwrap();
        let out = checkout.capture().await.unwrap();

        assert_eq!(out.files_changed, 1, "only app.py: {}", out.diff);
        assert!(!out.diff.contains("DECISIONS.md"), "{}", out.diff);
        assert!(!out.diff.contains(".knowledge"), "{}", out.diff);
        assert!(out.diff.contains("return 1"), "{}", out.diff);
    }

    #[tokio::test]
    async fn a_repo_with_nothing_to_strip_keeps_its_original_base() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("r");
        std::fs::create_dir_all(&repo).unwrap();
        for args in [
            vec!["init", "--quiet", "-b", "main"],
            vec!["config", "user.email", "t@e.com"],
            vec!["config", "user.name", "T"],
        ] {
            git(&repo, &args).await.unwrap();
        }
        std::fs::write(repo.join("app.py"), "x\n").unwrap();
        git(&repo, &["add", "-A"]).await.unwrap();
        git(&repo, &["commit", "--quiet", "-m", "i"]).await.unwrap();
        let base = resolve_base(&repo).await.unwrap();

        let checkout = Checkout::create_in(&repo, &base, None, &[]).await.unwrap();
        assert_eq!(checkout.base, base, "nothing removed, so no extra commit");
    }

    #[tokio::test]
    async fn an_exclude_naming_something_absent_is_not_an_error() {
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        let checkout =
            Checkout::create_in(&repo, &base, None, &["nope.md".into()]).await.unwrap();
        assert!(checkout.path().join("app.py").exists());
    }

    #[tokio::test]
    async fn an_exclude_cannot_reach_outside_the_checkout() {
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        let err = match Checkout::create_in(&repo, &base, None, &["../../etc/passwd".into()]).await
        {
            Ok(_) => panic!("an exclude escaping the checkout should be refused"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("outside the checkout"), "{err}");
    }

    #[tokio::test]
    async fn the_tree_check_still_reports_what_would_have_leaked() {
        // Used for the warning line, now that stripping handles the fix.
        let (_d, repo) = repo_with_store().await;
        let base = resolve_base(&repo).await.unwrap();
        assert_eq!(leaked_in_tree(&repo, &base).await.unwrap(), vec![".knowledge"]);
    }
}

#[cfg(test)]
mod always_excluded {
    use super::*;

    #[test]
    fn only_directories_this_crate_can_vouch_for_are_listed() {
        // A guess here silently deletes something from someone's checkout.
        // `.knowledge` is this project's own; `.claude` is the one harness
        // there is a preset for. Anything else is `--exclude`.
        assert!(ALWAYS_EXCLUDED.contains(&".knowledge"));
        assert!(ALWAYS_EXCLUDED.contains(&".claude"));
        assert_eq!(ALWAYS_EXCLUDED.len(), 2, "{ALWAYS_EXCLUDED:?}");
    }

    #[tokio::test]
    async fn the_agents_own_project_context_is_stripped_too() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("r");
        std::fs::create_dir_all(repo.join(".claude")).unwrap();
        for args in [
            vec!["init", "--quiet", "-b", "main"],
            vec!["config", "user.email", "t@e.com"],
            vec!["config", "user.name", "T"],
        ] {
            git(&repo, &args).await.unwrap();
        }
        std::fs::write(repo.join("app.py"), "x\n").unwrap();
        std::fs::write(repo.join("CLAUDE.md"), "we serve 302, never 301\n").unwrap();
        std::fs::write(repo.join(".claude/settings.json"), "{}").unwrap();
        git(&repo, &["add", "-A"]).await.unwrap();
        git(&repo, &["commit", "--quiet", "-m", "i"]).await.unwrap();
        let base = resolve_base(&repo).await.unwrap();

        let checkout = Checkout::create_in(&repo, &base, None, &[]).await.unwrap();
        assert!(!checkout.path().join(".claude").exists());
        // CLAUDE.md sits at the root, not inside `.claude`, so it survives
        // unless named — worth knowing, since that is where the leak
        // usually is.
        assert!(checkout.path().join("CLAUDE.md").exists());
        assert!(checkout.path().join("app.py").exists());
    }
}

#[cfg(test)]
mod verification {
    use super::*;

    async fn tree() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("app.py"), "def go():\n    pass\n").unwrap();
        dir
    }

    #[tokio::test]
    async fn a_passing_check_passes() {
        let dir = tree().await;
        let (v, _) = verify(dir.path(), "grep -q 'def go' app.py", VERIFY_TIMEOUT).await;
        assert_eq!(v, Verified::Passed);
    }

    #[tokio::test]
    async fn the_expiry_sweeper_shape_works() {
        // The real one: the patch must not hard-delete.
        let dir = tree().await;
        let check = "! grep -rq 'DELETE FROM links' .";
        assert_eq!(verify(dir.path(), check, VERIFY_TIMEOUT).await.0, Verified::Passed);

        std::fs::write(dir.path().join("reaper.py"), "db.execute('DELETE FROM links')\n").unwrap();
        assert_eq!(verify(dir.path(), check, VERIFY_TIMEOUT).await.0, Verified::Failed);
    }

    #[tokio::test]
    async fn a_broken_check_errors_rather_than_failing() {
        // "the patch is wrong" and "the check is wrong" are opposite
        // conclusions; a typo must not read as evidence against an arm.
        let dir = tree().await;
        let (v, note) = verify(dir.path(), "definitely-not-a-real-binary", VERIFY_TIMEOUT).await;
        assert_eq!(v, Verified::Errored);
        assert!(note.is_some(), "and it says what happened");
    }

    #[tokio::test]
    async fn a_hanging_check_is_killed() {
        let dir = tree().await;
        let (v, note) = verify(dir.path(), "sleep 30", Duration::from_millis(300)).await;
        assert_eq!(v, Verified::Errored);
        assert!(note.unwrap().contains("exceeded"));
    }

    #[tokio::test]
    async fn output_is_captured_for_the_record() {
        let dir = tree().await;
        let (v, note) = verify(dir.path(), "echo 'found 3 offenders'; exit 1", VERIFY_TIMEOUT).await;
        assert_eq!(v, Verified::Failed);
        assert!(note.unwrap().contains("found 3 offenders"));
    }

    #[tokio::test]
    async fn the_check_runs_in_the_checkout_not_the_caller() {
        let dir = tree().await;
        let (v, note) = verify(dir.path(), "pwd", VERIFY_TIMEOUT).await;
        assert_eq!(v, Verified::Passed);
        // macOS reports /private/var for /var, so compare the leaf.
        let printed = note.unwrap();
        let leaf = dir.path().file_name().unwrap().to_string_lossy().to_string();
        assert!(printed.contains(&leaf), "{printed}");
    }
}

#[cfg(test)]
mod verify_and_empty_patches {
    use super::*;
    use crate::arm::Arm;
    use std::os::unix::fs::PermissionsExt as _;

    /// A patch that changes nothing must not be credited by a negative
    /// check. `! grep -rq 'DELETE FROM links' .` passes against an
    /// untouched tree, so an agent that declined the task would otherwise
    /// score exactly like one that did it correctly.
    #[tokio::test]
    async fn an_empty_patch_is_not_verified() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("r");
        std::fs::create_dir_all(&repo).unwrap();
        for args in [
            vec!["init", "--quiet", "-b", "main"],
            vec!["config", "user.email", "t@e.com"],
            vec!["config", "user.name", "T"],
        ] {
            git(&repo, &args).await.unwrap();
        }
        std::fs::write(repo.join("app.py"), "def go():\n    pass\n").unwrap();
        git(&repo, &["add", "-A"]).await.unwrap();
        git(&repo, &["commit", "--quiet", "-m", "i"]).await.unwrap();
        let base = resolve_base(&repo).await.unwrap();

        let script = dir.path().join("noop.sh");
        std::fs::write(&script, "#!/bin/sh\ntrue\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let out = ExternalCoder::new(&repo, base, script.to_string_lossy().to_string(), vec![])
            .run(&CodingRequest {
                case_id: "t/poisoned",
                run_idx: 0,
                arm: Arm::Poisoned,
                context: "",
                task: "add a reaper",
                verify: Some(&Verify::One("! grep -rq 'DELETE FROM links' .".into())),
            })
            .await
            .unwrap();

        assert_eq!(out.files_changed, 0);
        assert!(out.checks.is_empty(), "doing nothing is not doing it right");
    }
}
