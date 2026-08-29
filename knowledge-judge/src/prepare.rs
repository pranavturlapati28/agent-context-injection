//! Walking each task once, before the grid runs.
//!
//! Every arm of a task is defined against one notebook: the `walk` arm is
//! handed it, the `poisoned` arm is handed it inverted, the rubric scores
//! it, and the two arms that never read it still had to be produced under
//! the same conditions to be comparable. So the walk happens here, once per
//! task, and the grid starts with [`TaskContext`] already in hand.
//!
//! Doing it inside `run_case` instead would mean four arms of one task
//! racing to produce the same notebook — and, worse, a walk failure landing
//! halfway through a grid that has already spent real money on the arms
//! before it.
//!
//! The poisoning happens here too, for the reason stated on [`Arm::Poisoned`]:
//! one inversion per task, reused across every run of that arm, so those runs
//! measure agent variance alone and stay comparable to the other three.

use std::collections::HashMap;

use anyhow::{Context as _, Result};
use knowledge_agent::LlmClient;
use knowledge_core::render::{self, CueIndexOptions};
use knowledge_core::{Actor, Knowledge};
use knowledge_walk::commands::walk::walk_with;
use knowledge_walk::judge::Judge;
use knowledge_walk::llm::env_for;
use knowledge_walk::eval::RunDisplay;
use knowledge_walk::retriever::Retriever;

use crate::arm::{Arm, JudgeType};
use crate::case::JudgeTask;
use crate::llm::poison_notebook;
use crate::store::JudgeStore;
use crate::target::{JudgeConfig, TaskContext};

/// Watches the preparation phase. Every method no-ops, so a caller that
/// wants no progress passes `()`.
pub trait PrepareObserver {
    fn task_started(&self, _task_id: &str, _idx: usize, _total: usize) {}
    fn walked(&self, _task_id: &str, _walk_id: &str) {}
    fn poisoned(&self, _task_id: &str) {}
    fn warn(&self, message: &str) {
        eprintln!("{message}");
    }
}

impl PrepareObserver for () {}

/// Walks every task and builds the context each of its arms will be run
/// against.
///
/// One task failing does not stop the others: a store that can't answer one
/// question shouldn't discard the walks already paid for. The failures are
/// returned alongside the contexts so the caller can say which tasks were
/// dropped and why, rather than a shorter grid appearing without comment.
#[allow(clippy::too_many_arguments)]
pub async fn prepare<J: Judge, R: Retriever, P: PrepareObserver>(
    root: &std::path::Path,
    store: &JudgeStore,
    tasks: &[JudgeTask],
    cfg: &JudgeConfig,
    judge: &J,
    poisoner: &LlmClient,
    retriever: &R,
    displays: &dyn RunDisplay,
    observer: &P,
) -> Result<(HashMap<String, TaskContext>, Vec<(String, String)>)> {
    let knowledge = Knowledge::open(root, Actor::Walker)
        .with_context(|| format!("opening the store at {}", root.display()))?;

    let cues = knowledge.list_cues()?;
    // Built once for every task: it is the same document each time, and it
    // is both the `all_data` arm's context and what the rubric needs to name
    // cues the notebook left out.
    let all_data = render::cue_index(&cues, &CueIndexOptions::default());

    let model = match &cfg.walk.model {
        Some(model) => model.clone(),
        None => knowledge.provider_config()?.and_then(|c| c.model).unwrap_or_default(),
    };

    let mut out = HashMap::new();
    let mut failed = Vec::new();

    for (idx, task) in tasks.iter().enumerate() {
        let task_id = &task.walk.id;
        observer.task_started(task_id, idx, tasks.len());

        match prepare_one(
            root, store, task, cfg, judge, poisoner, retriever, displays, observer,
            &knowledge, &cues, &all_data, &model,
        )
        .await
        {
            Ok(ctx) => {
                out.insert(task_id.clone(), ctx);
            }
            Err(e) => {
                let why = format!("{e:#}");
                observer.warn(&format!("task {task_id:?} was dropped: {why}"));
                failed.push((task_id.clone(), why));
            }
        }
    }

    Ok((out, failed))
}

#[allow(clippy::too_many_arguments)]
async fn prepare_one<J: Judge, R: Retriever, P: PrepareObserver>(
    root: &std::path::Path,
    store: &JudgeStore,
    task: &JudgeTask,
    cfg: &JudgeConfig,
    judge: &J,
    poisoner: &LlmClient,
    retriever: &R,
    displays: &dyn RunDisplay,
    observer: &P,
    knowledge: &Knowledge,
    cues: &[knowledge_core::Cue],
    all_data: &str,
    model: &str,
) -> Result<TaskContext> {
    let task_id = &task.walk.id;

    // One display per task, dropped when the walk ends — which is what
    // frees the block it was drawing into for the next one.
    let walk_observer = displays.observer_for(task_id);
    let nb = walk_with(
        root,
        task.walk.task.clone(),
        cfg.walk.budget,
        judge,
        env_for(cues, model.to_string()),
        cfg.walk.dive,
        retriever,
        &walk_observer.as_ref(),
    )
    .await
    .with_context(|| format!("walking task {task_id:?}"))?;

    // Saved through the same path `knowledge walk` uses, into the same
    // `traces/` directory, so a judge run leaves traces indistinguishable
    // from hand-run ones and `eval report walk` can read them too.
    knowledge.save_trace(&nb)?;
    observer.walked(task_id, &nb.walk_id);

    // Only the cues that actually produced an entry need resolving — the
    // renderer looks up citations, not the whole store.
    let mut contexts = HashMap::new();
    for entry in &nb.entries {
        if contexts.contains_key(&entry.cue_id) {
            continue;
        }
        contexts.insert(entry.cue_id.clone(), knowledge.get_context(&entry.cue_id)?);
    }
    let notebook = render::notebook(&nb, &contexts);

    // Persisted as rendered, not re-rendered later from the trace: the arms
    // were handed *this markdown*, and a re-render under changed rendering
    // code months from now would not be the document the agent read.
    store.save_notebook(task_id, &notebook)?;

    // Only when an arm will actually read it. Under `--type review` there is
    // no poisoned arm, and paying for an inversion nothing consumes is a
    // real cost on a real API.
    let poisoned = if cfg.judge_type.runs_ablation() {
        let attempt = poison_notebook(poisoner, task_id, &notebook).await?;
        // Written before it is judged, so a rejected inversion is on disk to
        // read. Under a distinct name, because a rejected one sitting at
        // `<task>.poisoned.md` would look exactly like a usable one.
        if attempt.is_usable() {
            store.save_poisoned(task_id, &attempt.text)?;
        } else {
            store.save_rejected_poison(task_id, &attempt.text)?;
            return Err(crate::poison::refuse(task_id, &attempt.complaints));
        }
        observer.poisoned(task_id);
        attempt.text
    } else {
        String::new()
    };

    Ok(TaskContext {
        walk_id: nb.walk_id,
        notebook,
        poisoned,
        all_data: all_data.to_string(),
    })
}

/// Tasks that have a context, in the order they were given.
///
/// Used by the caller to drop cases whose task failed to prepare — expanding
/// a grid over a task with no notebook would produce four arms that each
/// fail identically at run time, spending a run slot apiece to report the
/// same walk failure.
pub fn preparable(tasks: &[JudgeTask], contexts: &HashMap<String, TaskContext>) -> Vec<JudgeTask> {
    tasks.iter().filter(|t| contexts.contains_key(&t.walk.id)).cloned().collect()
}

/// What `--type` implies about which contexts have to exist.
///
/// Stated as a check rather than left to the arms, because an empty
/// `poisoned` string reaching a coding agent looks exactly like the
/// `no_data` arm — the run would succeed, produce a patch, and be filed
/// under the wrong name.
pub fn check(ty: JudgeType, ctx: &TaskContext) -> Result<()> {
    if ty.runs_ablation() && ctx.poisoned.trim().is_empty() {
        anyhow::bail!(
            "the {} arm has no context — an empty one would run as {} under the wrong name",
            Arm::Poisoned,
            Arm::NoData
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(id: &str) -> JudgeTask {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "task": "what happened?",
            "code_task": "build it",
        }))
        .unwrap()
    }

    fn ctx(poisoned: &str) -> TaskContext {
        TaskContext {
            walk_id: "w".into(),
            notebook: "# nb".into(),
            poisoned: poisoned.into(),
            all_data: "# cues".into(),
        }
    }

    #[test]
    fn a_task_whose_walk_failed_is_dropped_from_the_grid() {
        let tasks = vec![task("a"), task("b"), task("c")];
        let contexts: HashMap<String, TaskContext> =
            [("a".to_string(), ctx("x")), ("c".to_string(), ctx("x"))].into_iter().collect();

        let kept: Vec<String> =
            preparable(&tasks, &contexts).iter().map(|t| t.walk.id.clone()).collect();
        assert_eq!(kept, vec!["a", "c"], "b has no notebook, so it has no arms");
    }

    #[test]
    fn an_empty_poisoned_context_is_refused_under_an_ablation() {
        // It would run as the no_data arm and be filed as poisoned.
        let err = check(JudgeType::Ablation, &ctx("  ")).unwrap_err().to_string();
        assert!(err.contains("under the wrong name"), "{err}");
        assert!(check(JudgeType::Ablation, &ctx("# inverted")).is_ok());
    }

    #[test]
    fn review_needs_no_poisoned_context() {
        assert!(check(JudgeType::Review, &ctx("")).is_ok(), "no arm reads it");
    }

    #[test]
    fn the_arms_each_resolve_to_a_distinct_document() {
        let c = ctx("# inverted");
        assert_eq!(c.for_arm(Arm::NoData), "");
        assert_eq!(c.for_arm(Arm::Walk), "# nb");
        assert_eq!(c.for_arm(Arm::Poisoned), "# inverted");
        assert_eq!(c.for_arm(Arm::AllData), "# cues");
    }
}
