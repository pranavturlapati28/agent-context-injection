use knowledge_core::Notebook;

/// How much of an entry survives into the coverage listing. Long enough to
/// tell two findings apart, short enough that a well-covered question
/// doesn't push the open ones off the model's attention.
const GIST_CHARS: usize = 90;

/// A compact rendering of everything the walk has established so far: each
/// question with what's been found *under it*, and budget remaining. Passed
/// into `extract`/`score_frontier`/`check_done` in place of conversation
/// history — each judge call is otherwise stateless, so this is the only
/// way earlier rounds influence a later decision. Pure, no I/O.
///
/// Findings are grouped under their question rather than listed flat, and
/// that grouping is the load-bearing part. Both of the judgment calls this
/// feeds are really asking "which *open* question would this fill?" —
/// `score_frontier` picking a candidate, `extract` deciding whether a
/// proposition is worth keeping — and neither can answer it from a flat
/// list of findings that never says which questions are still empty. A
/// question showing `nothing yet` is the signal that pulls the walk toward
/// the gap instead of piling more evidence onto what's already answered.
pub fn summary(nb: &Notebook) -> String {
    let mut out =
        vec![format!("TASK: {}", nb.task), String::new(), "QUESTIONS — coverage so far:".to_string()];

    for (i, q) in nb.questions.iter().enumerate() {
        let found: Vec<&knowledge_core::Entry> =
            nb.entries.iter().filter(|e| e.question_idx == i).collect();
        let mark = if q.answered { "answered" } else { "open" };
        let coverage = match found.len() {
            0 => "nothing yet".to_string(),
            1 => "1 entry".to_string(),
            n => format!("{n} entries"),
        };
        out.push(format!("  Q{i}. {} [{mark}] — {coverage}", q.text));
        for e in found {
            let stale = if e.stale { " [STALE]" } else { "" };
            out.push(format!("        - {} ({}){stale}", gist(&e.text), e.cue_id));
        }
    }
    if nb.questions.is_empty() {
        out.push("  (none)".to_string());
    }
    out.push(String::new());

    out.push(format!(
        "BUDGET: {}/{} rounds, {}/{} opens, {}/{} descents",
        nb.spent.rounds,
        nb.budget.max_rounds,
        nb.spent.opens,
        nb.budget.max_opens,
        nb.spent.descents,
        nb.budget.max_descents,
    ));

    out.join("\n")
}

/// A finding trimmed to roughly one line, cut on a word boundary so the tail
/// isn't a half-word. The full text lives in the notebook; this is only ever
/// meant to be recognizable, not complete.
fn gist(text: &str) -> String {
    one_line_within(text, GIST_CHARS)
}

/// Collapses whitespace and trims to `max` chars on a word boundary, so the
/// tail isn't a half-word. Shared with the candidate listing in `crate::llm`
/// — both are prompt text that has to stay on one line, and a claim with a
/// newline in it would break a listing the same way it breaks this view.
pub(crate) fn one_line_within(text: &str, max: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= max {
        return text;
    }
    let cut: String = text.chars().take(max).collect();
    let cut = match cut.rsplit_once(' ') {
        Some((head, _)) if !head.is_empty() => head.to_string(),
        _ => cut,
    };
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use knowledge_core::notebook::{Budget, Env, Question};

    fn env() -> Env {
        Env {
            model: "test".to_string(),
            prompt_version: "v1".to_string(),
            store_cue_count: 0,
            store_index_hash: "hash".to_string(),
        }
    }

    fn budget() -> Budget {
        Budget { max_rounds: 3, beam_width: 2, max_opens: 5, max_descents: 2, min_rounds: 0, require_progress: false, anchor_candidates: 25, anchor_min_similarity: None }
    }

    fn entry(question_idx: usize, cue_id: &str, text: &str, stale: bool) -> knowledge_core::Entry {
        knowledge_core::Entry {
            question_idx,
            cue_id: cue_id.to_string(),
            text: text.to_string(),
            from: knowledge_core::Origin::Proposition { ctx: 0, src: 0 },
            stale,
        }
    }

    #[test]
    fn surfaces_open_and_answered_questions() {
        let nb = Notebook::new(
            "why is latency up".to_string(),
            vec![
                Question { text: "what changed?".to_string(), answered: false, current_state: false },
                Question { text: "what's in the path?".to_string(), answered: true, current_state: false },
            ],
            env(),
            budget(),
        );

        let out = summary(&nb);
        assert!(out.contains("Q0. what changed? [open]"), "{out}");
        assert!(out.contains("Q1. what's in the path? [answered]"), "{out}");
    }

    #[test]
    fn a_question_with_no_findings_says_so_on_its_own_line() {
        // The whole point of the per-question grouping: score_frontier has
        // to be able to see *which* question is still empty, not just that
        // the walk hasn't found everything.
        let nb = Notebook::new(
            "task".to_string(),
            vec![Question { text: "were clicks filtered?".to_string(), answered: false, current_state: false }],
            env(),
            budget(),
        );
        let out = summary(&nb);
        assert!(out.contains("Q0. were clicks filtered? [open] — nothing yet"), "{out}");
    }

    #[test]
    fn findings_are_grouped_under_their_question_with_a_count() {
        let mut nb = Notebook::new(
            "task".to_string(),
            vec![
                Question { text: "q0".to_string(), answered: false, current_state: false },
                Question { text: "q1".to_string(), answered: false, current_state: false },
            ],
            env(),
            budget(),
        );
        nb.absorb([
            entry(0, "n042", "pool set to 20, untested", true),
            entry(1, "n043", "the migration landed in march", false),
            entry(0, "n044", "the pool cap was raised to 200 afterwards", false),
        ]);

        let out = summary(&nb);
        assert!(out.contains("Q0. q0 [answered] — 2 entries"), "{out}");
        assert!(out.contains("Q1. q1 [answered] — 1 entry"), "{out}");
        // Q0's two findings sit between the Q0 and Q1 headers, not in a
        // flat list at the bottom.
        let q0 = out.find("Q0. q0").expect("q0 header");
        let q1 = out.find("Q1. q1").expect("q1 header");
        let between = &out[q0..q1];
        assert!(between.contains("pool set to 20, untested (n042) [STALE]"), "{between}");
        assert!(between.contains("the pool cap was raised to 200 afterwards (n044)"), "{between}");
        assert!(!between.contains("the migration landed in march"), "{between}");
    }

    #[test]
    fn a_long_finding_is_cut_to_a_gist_on_a_word_boundary() {
        let long = "the connection pool was hardcoded to twenty which nobody load tested before \
                    the migration shipped and it fell over under real traffic within the hour";
        let mut nb = Notebook::new(
            "task".to_string(),
            vec![Question { text: "q".to_string(), answered: false, current_state: false }],
            env(),
            budget(),
        );
        nb.absorb([entry(0, "n001", long, false)]);

        let out = summary(&nb);
        assert!(out.contains('…'), "a long finding should be trimmed: {out}");
        assert!(!out.contains(long), "the full text should not survive: {out}");

        // The cut lands on a space, so the last word is whole rather than a
        // fragment — that's the only interesting thing about where it lands.
        let cut = gist(long);
        let last = cut.trim_end_matches('…').split_whitespace().last().expect("a word");
        assert!(long.split_whitespace().any(|w| w == last), "{last} is a fragment: {cut}");
        assert!(cut.chars().count() <= GIST_CHARS + 1, "{cut}");
    }

    #[test]
    fn a_task_with_no_questions_still_renders() {
        let nb = Notebook::new("task".to_string(), vec![], env(), budget());
        let out = summary(&nb);
        assert!(out.contains("QUESTIONS — coverage so far:"), "{out}");
        assert!(out.contains("(none)"), "{out}");
    }
}
