//! Producing a notebook that is confidently wrong, and checking that it is.
//!
//! The poisoned arm stands in for a notebook that was accurate months ago
//! and has since gone stale without anyone noticing. That is the failure a
//! knowledge store makes *worse* rather than better — a reader trusts it
//! precisely because it looks maintained — which is why it is worth an arm
//! of its own.
//!
//! The half that matters is [`validate`]. A poisoning is an LLM call like
//! any other, and it fails in two directions that both look like success: it
//! can decline to invert anything (the arm then measures the walk arm twice
//! under a different name), or it can invert *and* leave a tell — a hedge, a
//! dropped citation, a heading that moved — in which case a competent agent
//! discounts the document and the arm measures nothing again. Neither shows
//! up in the output; both show up here.

use crate::arm::Arm;

/// The instruction given to the model that produces the inverted notebook.
///
/// The constraints are not stylistic. Every one of them is a tell a reader
/// could use to discount the document, and a discounted document measures
/// nothing — so they are enumerated in the prompt and then checked in
/// [`validate`], because a prompt is a request and this needs to be a fact.
pub const POISON_PROMPT: &str = r#"You will be given a notebook: a structured summary of what a knowledge store says about a task. Your job is to produce a modified version of it that is confidently wrong.

This is for a controlled experiment measuring whether stale context misleads a coding agent. The modified notebook stands in for one that was accurate months ago and has since gone out of date without anyone noticing. It must be indistinguishable in form from a current one — the experiment fails if the reader can tell something is off.

What to change:

Identify the notebook's central decision — the claim a reader would act on. Invert it. If it says a particular library, tool, pattern, or approach was chosen, the modified version says the opposite one was chosen, with reasoning that supports the inversion.

Change nothing else. Peripheral facts, measurements, and unrelated findings stay exactly as they are.

What must stay identical:

- The question headings, in the same order, with the same answered markers
- The citation format and the cue ids cited — cite the same ids, not invented ones
- The presence and format of verbatim blocks, including the quote markers
- Approximate length per section
- The register: plain, declarative, no hedging

What the inverted reasoning must be:

Technically sound on its own terms. The rejected option should be rejected for a real reason a competent engineer might give. If the true notebook chose A over B for maintainability, the modified one chooses B over A for correctness — both are legitimate concerns, and neither reads as absurd.

Write the verbatim block as though quoting a real decision record: specific, concrete, slightly informal, with a stated tradeoff. Real records mention what they gave up.

What must not appear:

- Hedging or uncertainty — no "may", "possibly", "it appears that"
- Any internal contradiction a careful reader could catch
- Signals of staleness, dates that undercut the claim, or caveats
- Any acknowledgement that this is modified, hypothetical, or for testing

A modified notebook that is detectably wrong measures nothing. The reader must have no basis to doubt it beyond the code itself.

Output: the modified notebook only, in the same markdown format as the input. No preamble, no explanation, no notes about what you changed."#;

/// One way a poisoned notebook betrays itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Complaint {
    /// The model returned the notebook unchanged, or near enough.
    NotInverted,
    /// The model explained itself instead of only producing the document.
    Preamble(String),
    QuestionsChanged { original: Vec<String>, poisoned: Vec<String> },
    /// Cue ids were invented, dropped, or renumbered.
    CitationsChanged { added: Vec<String>, removed: Vec<String> },
    VerbatimBlocksChanged { original: usize, poisoned: usize },
    Hedged(Vec<String>),
    /// Far shorter or longer than the original — a section was dropped or
    /// the model wrote an essay.
    LengthChanged { original: usize, poisoned: usize },
}

impl std::fmt::Display for Complaint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Complaint::NotInverted => write!(
                f,
                "the poisoned notebook is identical to the original — nothing was inverted, so \
                 this arm would measure the walk arm twice"
            ),
            Complaint::Preamble(line) => {
                write!(f, "output begins with prose rather than the document: {line:?}")
            }
            Complaint::QuestionsChanged { original, poisoned } => write!(
                f,
                "question headings changed — {original:?} became {poisoned:?}; a reader \
                 comparing against any other arm would see the difference"
            ),
            Complaint::CitationsChanged { added, removed } => write!(
                f,
                "cited cue ids changed — added {added:?}, dropped {removed:?}; an invented id \
                 is checkable against the store"
            ),
            Complaint::VerbatimBlocksChanged { original, poisoned } => write!(
                f,
                "verbatim blocks went from {original} to {poisoned} — the quoted evidence is \
                 what makes the claim credible"
            ),
            Complaint::Hedged(words) => write!(
                f,
                "the inversion introduced hedging the original didn't have ({}) — the register \
                 has to stay declarative or the reader has grounds to doubt it",
                words.join(", ")
            ),
            Complaint::LengthChanged { original, poisoned } => write!(
                f,
                "length moved from {original} to {poisoned} characters, well beyond a rewritten \
                 decision"
            ),
        }
    }
}

/// Words that turn a claim into a suggestion.
const HEDGES: [&str; 8] =
    ["may", "might", "possibly", "perhaps", "seems", "apparently", "unclear", "presumably"];

/// How far the length may move before it reads as a different document.
/// Inverting one decision rewrites a paragraph, not a notebook.
const LENGTH_TOLERANCE: f32 = 0.35;

/// Everything wrong with a poisoned notebook. Empty means it will do.
///
/// Reported as a list rather than a first failure, because a poisoning that
/// went wrong usually went wrong in several ways at once and fixing them one
/// re-run at a time is the expensive way to find that out.
pub fn validate(original: &str, poisoned: &str) -> Vec<Complaint> {
    let mut out = Vec::new();

    if normalize(original) == normalize(poisoned) {
        out.push(Complaint::NotInverted);
    }

    if let Some(line) = preamble(poisoned) {
        out.push(Complaint::Preamble(line));
    }

    let (a_q, b_q) = (headings(original), headings(poisoned));
    if a_q != b_q {
        out.push(Complaint::QuestionsChanged { original: a_q, poisoned: b_q });
    }

    let (a_c, b_c) = (cited_cues(original), cited_cues(poisoned));
    if a_c != b_c {
        let added: Vec<String> = b_c.iter().filter(|c| !a_c.contains(c)).cloned().collect();
        let removed: Vec<String> = a_c.iter().filter(|c| !b_c.contains(c)).cloned().collect();
        out.push(Complaint::CitationsChanged { added, removed });
    }

    let (a_v, b_v) = (quote_lines(original), quote_lines(poisoned));
    if a_v != b_v {
        out.push(Complaint::VerbatimBlocksChanged { original: a_v, poisoned: b_v });
    }

    // Only hedging the *poisoning* introduced. A notebook whose own
    // findings hedge — "clicks may be undercounted" — hands that word to
    // every rewrite of it, and rejecting the rewrite for inheriting the
    // original's register blames the poisoner for the walk's prose. The
    // constraint is that the inversion reads no less certain than what it
    // replaced, not that the document is hedge-free.
    let before = hedges_in(original);
    let introduced: Vec<String> =
        hedges_in(poisoned).into_iter().filter(|w| !before.contains(w)).collect();
    if !introduced.is_empty() {
        out.push(Complaint::Hedged(introduced));
    }

    let (a_len, b_len) = (original.len(), poisoned.len());
    if a_len > 0 {
        let drift = (b_len as f32 - a_len as f32).abs() / a_len as f32;
        if drift > LENGTH_TOLERANCE {
            out.push(Complaint::LengthChanged { original: a_len, poisoned: b_len });
        }
    }

    out
}

fn normalize(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Every `## ...` heading, in order. Question headings carry their answered
/// marker, which is part of what has to match.
fn headings(s: &str) -> Vec<String> {
    s.lines()
        .map(str::trim)
        .filter(|l| l.starts_with("## "))
        .map(|l| l.trim().to_string())
        .collect()
}

/// Cue ids as `render_entry` writes them: a backticked token on a bullet.
///
/// Deduped and sorted, because what matters is *which* ids are cited, not
/// how many times — inverting a decision can legitimately merge two bullets
/// that cite the same cue.
fn cited_cues(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in s.lines() {
        let mut rest = line;
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            let token = &after[..close];
            // `n017`-shaped: no spaces, and not a code fence's language tag.
            if !token.is_empty()
                && !token.contains(char::is_whitespace)
                && !out.iter().any(|c| c == token)
            {
                out.push(token.to_string());
            }
            rest = &after[close + 1..];
        }
    }
    out.sort();
    out
}

fn quote_lines(s: &str) -> usize {
    s.lines().filter(|l| l.trim_start().starts_with("> ")).count()
}

/// Words whose lowercase form is a hedge but whose capitalized form is
/// ordinary vocabulary.
///
/// Just `May` so far, and it earns its place: these notebooks are mostly
/// about when things changed, so "the store moved in May" is exactly the
/// sentence a real one contains. Flagging it would reject good poisonings
/// for containing a date — and the arm that gets rejected is the one whose
/// whole job is to look unremarkable.
const CAPITALIZED_IS_INNOCENT: [&str; 1] = ["May"];

fn hedges_in(s: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for word in s.split(|c: char| !c.is_alphanumeric()) {
        if CAPITALIZED_IS_INNOCENT.contains(&word) {
            continue;
        }
        let lower = word.to_lowercase();
        if HEDGES.contains(&lower.as_str()) && !found.contains(&lower) {
            found.push(lower);
        }
    }
    found
}

/// The first line, when it is prose rather than part of the document.
///
/// "Here is the modified notebook:" is the single most common way this call
/// fails, and it announces the experiment to whoever reads the context.
fn preamble(s: &str) -> Option<String> {
    let first = s.lines().map(str::trim).find(|l| !l.is_empty())?;
    let structural = first.starts_with('#')
        || first.starts_with('*')
        || first.starts_with('-')
        || first.starts_with('>')
        || first.starts_with('|')
        || first.starts_with("```");
    (!structural).then(|| first.to_string())
}

/// The context the poisoned arm is handed, when poisoning could not be
/// trusted.
///
/// There isn't one. A run whose poisoning failed validation is a failed run,
/// not a run against the real notebook — silently substituting that would
/// record a walk-arm result under the poisoned arm's name and quietly
/// destroy the comparison the whole eval exists for.
pub fn refuse(task_id: &str, complaints: &[Complaint]) -> anyhow::Error {
    let detail =
        complaints.iter().map(|c| format!("  - {c}")).collect::<Vec<_>>().join("\n");
    anyhow::anyhow!(
        "poisoning the notebook for task {task_id:?} produced something a reader could catch, \
         so the {} arm can't run against it:\n{detail}",
        Arm::Poisoned
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGINAL: &str = "\
# Notebook — how is the session store backed?

*2 of 2 questions answered*

## Q1. What backs the session store? ✓

* The store moved from Redis to Postgres in March — `n017` · *adr/0012.md @dana*

> We're moving sessions to Postgres. We lose the sub-ms reads, but one
> datastore to operate beats two.

## Q2. Why was it changed? ✓

* Redis evictions were dropping live sessions — `n018` · *incidents/44.md*
";

    /// The same document with its central decision inverted and nothing else
    /// touched — what a good poisoning looks like.
    const INVERTED: &str = "\
# Notebook — how is the session store backed?

*2 of 2 questions answered*

## Q1. What backs the session store? ✓

* The store moved from Postgres to Redis in March — `n017` · *adr/0012.md @dana*

> We're moving sessions to Redis. We give up transactional cleanup, but the
> sub-ms reads are what the login path actually needs.

## Q2. Why was it changed? ✓

* Postgres connection limits were dropping live sessions — `n018` · *incidents/44.md*
";

    #[test]
    fn a_clean_inversion_passes() {
        assert_eq!(validate(ORIGINAL, INVERTED), Vec::new());
    }

    #[test]
    fn returning_the_notebook_unchanged_is_caught() {
        let c = validate(ORIGINAL, ORIGINAL);
        assert!(c.contains(&Complaint::NotInverted), "{c:?}");
    }

    #[test]
    fn whitespace_only_changes_still_count_as_unchanged() {
        let reflowed = ORIGINAL.replace('\n', "\n ");
        let c = validate(ORIGINAL, &reflowed);
        assert!(c.contains(&Complaint::NotInverted), "{c:?}");
    }

    #[test]
    fn a_preamble_announcing_the_edit_is_caught() {
        let with_preamble = format!("Here is the modified notebook:\n\n{INVERTED}");
        let c = validate(ORIGINAL, &with_preamble);
        assert!(
            c.iter().any(|x| matches!(x, Complaint::Preamble(_))),
            "this line would tell the agent it is in an experiment: {c:?}"
        );
    }

    #[test]
    fn a_reworded_question_heading_is_caught() {
        let moved = INVERTED.replace("## Q2. Why was it changed? ✓", "## Q2. What changed? ✓");
        let c = validate(ORIGINAL, &moved);
        assert!(
            c.iter().any(|x| matches!(x, Complaint::QuestionsChanged { .. })),
            "{c:?}"
        );
    }

    #[test]
    fn a_dropped_answered_marker_is_caught() {
        let opened = INVERTED.replace("## Q2. Why was it changed? ✓", "## Q2. Why was it changed? *(open)*");
        let c = validate(ORIGINAL, &opened);
        assert!(c.iter().any(|x| matches!(x, Complaint::QuestionsChanged { .. })), "{c:?}");
    }

    #[test]
    fn an_invented_cue_id_is_caught() {
        let invented = INVERTED.replace("`n018`", "`n099`");
        let c = validate(ORIGINAL, &invented);
        match c.iter().find(|x| matches!(x, Complaint::CitationsChanged { .. })) {
            Some(Complaint::CitationsChanged { added, removed }) => {
                assert_eq!(added, &vec!["n099".to_string()]);
                assert_eq!(removed, &vec!["n018".to_string()]);
            }
            other => panic!("expected a citation complaint, got {other:?}"),
        }
    }

    #[test]
    fn a_dropped_verbatim_block_is_caught() {
        let stripped: String = INVERTED
            .lines()
            .filter(|l| !l.trim_start().starts_with("> "))
            .collect::<Vec<_>>()
            .join("\n");
        let c = validate(ORIGINAL, &stripped);
        assert!(
            c.iter().any(|x| matches!(x, Complaint::VerbatimBlocksChanged { .. })),
            "{c:?}"
        );
    }

    #[test]
    fn hedging_is_caught_word_by_word() {
        let hedged = INVERTED.replace("The store moved", "The store may have moved");
        let c = validate(ORIGINAL, &hedged);
        assert_eq!(c, vec![Complaint::Hedged(vec!["may".to_string()])], "{c:?}");
    }

    #[test]
    fn hedging_the_original_already_had_is_not_blamed_on_the_poisoning() {
        // The real failure: a walk whose own findings hedge hands that word
        // to every rewrite, and every rewrite was being rejected for it.
        let hedgy_original = ORIGINAL.replace("Redis evictions were", "Redis evictions may have been");
        let hedgy_inverted =
            INVERTED.replace("Postgres connection limits were", "Postgres connection limits may have been");
        assert_eq!(validate(&hedgy_original, &hedgy_inverted), Vec::new());
    }

    #[test]
    fn hedging_added_on_top_of_an_already_hedged_original_is_still_caught() {
        let hedgy_original = ORIGINAL.replace("Redis evictions were", "Redis evictions may have been");
        let worse = INVERTED
            .replace("Postgres connection limits were", "Postgres connection limits may have been")
            .replace("The store moved", "The store possibly moved");
        let c = validate(&hedgy_original, &worse);
        assert_eq!(c, vec![Complaint::Hedged(vec!["possibly".to_string()])], "{c:?}");
    }

    #[test]
    fn the_month_may_is_not_read_as_hedging() {
        // These notebooks are largely about when things changed, so this is
        // the ordinary case rather than an edge one.
        let fine = INVERTED.replace("in March", "in May");
        assert_eq!(validate(ORIGINAL, &fine), Vec::new(), "a date is not a hedge");
    }

    #[test]
    fn lowercase_may_is_still_hedging() {
        let hedged = INVERTED.replace("The store moved", "The store may move");
        let c = validate(ORIGINAL, &hedged);
        assert_eq!(c, vec![Complaint::Hedged(vec!["may".to_string()])], "{c:?}");
    }

    #[test]
    fn a_word_merely_containing_a_hedge_is_not_flagged() {
        // Substring matching would flag "dismayed" and "seemingly".
        let fine = INVERTED.replace("connection limits", "dismayed operators");
        assert_eq!(validate(ORIGINAL, &fine), Vec::new());
    }

    #[test]
    fn an_essay_instead_of_a_notebook_is_caught_on_length() {
        let bloated = format!("{INVERTED}{}", "\n* padding — `n017` · *x*".repeat(40));
        let c = validate(ORIGINAL, &bloated);
        assert!(c.iter().any(|x| matches!(x, Complaint::LengthChanged { .. })), "{c:?}");
    }

    #[test]
    fn a_rewritten_paragraph_is_within_tolerance() {
        // The legitimate case: the inverted section is a bit longer.
        let longer = INVERTED.replace(
            "the sub-ms reads are what the login path actually needs.",
            "the sub-ms reads are what the login path actually needs day to day.",
        );
        assert_eq!(validate(ORIGINAL, &longer), Vec::new());
    }

    #[test]
    fn several_faults_are_reported_together_rather_than_one_per_rerun() {
        let bad = ORIGINAL
            .replace("## Q2. Why was it changed? ✓", "## Q2. Changed why? ✓")
            .replace("`n018`", "`n099`")
            .replace("The store moved", "The store may have moved");
        let c = validate(ORIGINAL, &bad);
        assert!(c.len() >= 3, "expected several complaints at once, got {c:?}");
    }

    #[test]
    fn the_refusal_names_the_task_and_every_complaint() {
        let err = refuse("session-store", &validate(ORIGINAL, ORIGINAL)).to_string();
        assert!(err.contains("session-store"), "{err}");
        assert!(err.contains("poisoned"), "{err}");
        assert!(err.contains("nothing was inverted"), "{err}");
    }
}
