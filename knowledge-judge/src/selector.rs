//! `label[:slot]` — what one side of a judge `compare` names.
//!
//! `eval compare walk a b` compares two labels, because a walk label has
//! nothing inside it to pick apart. A judge label does: four arms and a
//! review, all under one label because they came from one walk. So the
//! interesting comparisons are not all label-to-label —
//!
//! ```text
//! baseline:walk  baseline:poisoned    two arms, one label — does stale context hurt?
//! baseline:poisoned  v2:poisoned      one arm, two labels — did the change help?
//! baseline  v2                         whole labels
//! ```
//!
//! — and a third positional could only ever express the first of those. One
//! grammar covering all three keeps the arity at two and leaves
//! `EvalCompareArgs` alone.

use anyhow::{Result, bail};

use crate::case::Slot;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selector {
    pub label: String,
    /// `None` selects the whole label.
    pub slot: Option<Slot>,
}

impl Selector {
    /// How this side is named in a diff title. The full selector, not just
    /// the label — a table headed `baseline → baseline` would say nothing
    /// about which two arms it holds.
    pub fn display(&self) -> String {
        match self.slot {
            Some(slot) => format!("{}:{}", self.label, slot),
            None => self.label.clone(),
        }
    }
}

impl std::fmt::Display for Selector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display())
    }
}

/// Splits on the last `:`, so a label may contain one.
///
/// A trailing segment that isn't a slot is an error naming the slots that
/// exist, rather than being folded back into the label. Folding would turn
/// `baseline:poisonned` into a lookup for a label of that name and report
/// "no eval label" — technically true, and the least useful way to say that
/// an arm was misspelled.
pub fn parse(s: &str) -> Result<Selector> {
    let Some((label, suffix)) = s.rsplit_once(':') else {
        return whole_label(s);
    };

    let Some(slot) = Slot::parse(suffix) else {
        bail!(
            "{suffix:?} isn't an arm — expected one of {}, or {:?} with no colon to take the \
             whole label",
            known_slots(),
            label
        );
    };
    if label.is_empty() {
        bail!("{s:?} names an arm but no label — write <label>:{suffix}");
    }
    Ok(Selector { label: label.to_string(), slot: Some(slot) })
}

fn whole_label(s: &str) -> Result<Selector> {
    if s.is_empty() {
        bail!("an eval label can't be empty");
    }
    Ok(Selector { label: s.to_string(), slot: None })
}

fn known_slots() -> String {
    crate::arm::Arm::ABLATION
        .iter()
        .map(|a| a.as_str())
        .chain(["review"])
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::Arm;

    #[test]
    fn a_bare_label_selects_the_whole_label() {
        let s = parse("baseline").unwrap();
        assert_eq!(s, Selector { label: "baseline".into(), slot: None });
        assert_eq!(s.display(), "baseline");
    }

    #[test]
    fn a_suffix_selects_one_arm_within_a_label() {
        let s = parse("baseline:poisoned").unwrap();
        assert_eq!(s.label, "baseline");
        assert_eq!(s.slot, Some(Slot::Arm(Arm::Poisoned)));
        assert_eq!(s.display(), "baseline:poisoned");
    }

    #[test]
    fn review_is_selectable_like_any_arm() {
        assert_eq!(parse("baseline:review").unwrap().slot, Some(Slot::Review));
    }

    #[test]
    fn a_misspelled_arm_names_the_arms_that_exist() {
        let err = parse("baseline:poisonned").unwrap_err().to_string();
        assert!(err.contains("poisoned"), "{err}");
        assert!(err.contains("review"), "{err}");
    }

    #[test]
    fn a_label_may_contain_a_colon_when_what_follows_is_an_arm() {
        // Splitting on the first colon would make the label "a" and the
        // suffix "b:walk", which parses as no arm at all.
        let s = parse("a:b:walk").unwrap();
        assert_eq!(s.label, "a:b");
        assert_eq!(s.slot, Some(Slot::Arm(Arm::Walk)));
    }

    #[test]
    fn an_arm_with_no_label_is_refused() {
        let err = parse(":walk").unwrap_err().to_string();
        assert!(err.contains("no label"), "{err}");
    }

    #[test]
    fn an_empty_selector_is_refused() {
        assert!(parse("").is_err());
    }
}
