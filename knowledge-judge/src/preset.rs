//! Known agent harnesses, by name.
//!
//! The judge drives agents as subprocesses, which makes it agnostic and
//! makes the invocation someone's problem. Spelling out
//! `--coder-arg -p --coder-arg --output-format --coder-arg json …` is a
//! transcription exercise nobody should be asked to do from memory, so the
//! harnesses that have been *checked* get a name, and everything else gets
//! `--coder-cmd`.
//!
//! Only verified invocations live here. A preset that was guessed at fails
//! in a confusing way — an agent that starts, does nothing, and reports an
//! empty patch — where no preset at all sends someone to the harness's own
//! documentation. That is the better failure.

use anyhow::{Result, bail};

/// One harness, in both roles.
pub struct Preset {
    pub name: &'static str,
    /// Writes code. Needs to edit files without asking.
    pub coder: &'static str,
    /// Reads code and judges a patch. Must not be able to change anything.
    pub reviewer: &'static str,
    /// What `{model}` resolves to when nothing overrides it.
    pub default_model: &'static str,
}

/// Claude Code.
///
/// `-p --output-format json` is the non-interactive shape, and the JSON it
/// returns carries `total_cost_usd` alongside its token counts, which is
/// what the cost column reads.
///
/// The coder runs with permissions bypassed because it is inside a throwaway
/// clone that holds nothing but the repository — there is no other state for
/// it to damage, and a coding agent stopping to ask about every edit cannot
/// complete a task unattended.
///
/// The reviewer's `--allowed-tools` is the interesting half: it is *enforced*
/// by the harness rather than requested in a prompt, so a read-only review
/// genuinely cannot modify the patch it is judging. That is a stronger
/// guarantee than checking afterwards whether it did.
/// The model the agents run on unless told otherwise.
///
/// Pinned rather than inherited. Claude Code otherwise uses whatever the
/// account's default happens to be that week, which makes two labels
/// incomparable for a reason recorded nowhere — and an eval whose agent
/// silently changed model between runs is measuring the model, not the
/// context. Sonnet because a grid is dozens of invocations and each pays
/// the harness's startup context before doing any work.
pub const DEFAULT_MODEL: &str = "sonnet";

pub const CLAUDE: Preset = Preset {
    name: "claude",
    coder: "claude -p --output-format json --permission-mode bypassPermissions \
            --model {model} {prompt}",
    reviewer: "claude -p --output-format json --allowed-tools Read,Grep,Glob \
               --model {model} {prompt}",
    default_model: DEFAULT_MODEL,
};

pub const ALL: [&Preset; 1] = [&CLAUDE];

pub fn lookup(name: &str) -> Option<&'static Preset> {
    ALL.into_iter().find(|p| p.name == name)
}

/// The preset for `name`, or an error naming the ones that exist.
pub fn coder(name: &str, model: Option<&str>) -> Result<Vec<String>> {
    match lookup(name) {
        Some(p) => split(&with_model(p.coder, model.unwrap_or(p.default_model))),
        None => bail!("{}", unknown(name, "coder")),
    }
}

pub fn reviewer(name: &str, model: Option<&str>) -> Result<Vec<String>> {
    match lookup(name) {
        Some(p) => split(&with_model(p.reviewer, model.unwrap_or(p.default_model))),
        None => bail!("{}", unknown(name, "reviewer")),
    }
}

/// Fills `{model}` in a command line.
///
/// Also applied to `--coder-cmd`, so a hand-written invocation can carry the
/// placeholder and pick the flag up too rather than having to hardcode it.
pub fn with_model(command: &str, model: &str) -> String {
    command.replace("{model}", model)
}

fn unknown(name: &str, role: &str) -> String {
    format!(
        "no preset named {name:?} — known: {}. For anything else pass the command directly, \
         e.g. --{role}-cmd '{name} --some-flag {{prompt}}'",
        ALL.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")
    )
}

/// Splits a command line into words, honouring single and double quotes.
///
/// Not a shell: no expansion, no globbing, no escapes beyond the quoting.
/// Quotes are supported because a prompt-bearing argument often needs them
/// — `--allowed-tools "Read Grep"` is one argument and two words, and
/// splitting on whitespace alone would silently make it two arguments and
/// change what the agent is permitted to do.
pub fn split(command: &str) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut started = false;
    let mut quote: Option<char> = None;

    for ch in command.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => current.push(ch),
            None if ch == '\'' || ch == '"' => {
                quote = Some(ch);
                // An empty quoted string is still an argument.
                started = true;
            }
            None if ch.is_whitespace() => {
                if started {
                    out.push(std::mem::take(&mut current));
                    started = false;
                }
            }
            None => {
                current.push(ch);
                started = true;
            }
        }
    }
    if quote.is_some() {
        bail!("unbalanced quote in {command:?}");
    }
    if started {
        out.push(current);
    }
    if out.is_empty() {
        bail!("{command:?} names no program");
    }
    Ok(out)
}

/// What `--list-coders` prints.
pub fn listing() -> String {
    let mut out = String::from("Presets:\n\n");
    for p in ALL {
        out.push_str(&format!("  {:<8} coder     {}\n", p.name, p.coder));
        out.push_str(&format!("  {:<8} reviewer  {}\n", "", p.reviewer));
        out.push_str(&format!("  {:<8} {{model}}   {} (override with --agent-model)\n", "", p.default_model));
    }
    out.push_str(
        "\nAnything else:\n\n  --coder-cmd '<command> {prompt}'\n  \
         --reviewer-cmd '<command> {prompt}'\n\n\
         {prompt} is the context and the task together. {context} and {task} are\n\
         available separately. Omit all of them and the prompt goes in on stdin.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_agents_default_to_sonnet_rather_than_the_accounts_default() {
        // An eval whose agent silently changes model between runs is
        // measuring the model, not the context.
        for argv in [coder("claude", None).unwrap(), reviewer("claude", None).unwrap()] {
            let joined = argv.join(" ");
            assert!(joined.contains("--model sonnet"), "{joined}");
            assert!(!joined.contains("{model}"), "the placeholder was filled: {joined}");
        }
    }

    #[test]
    fn the_model_can_be_overridden() {
        let argv = coder("claude", Some("opus")).unwrap();
        assert!(argv.join(" ").contains("--model opus"), "{argv:?}");
    }

    #[test]
    fn a_hand_written_command_can_carry_the_placeholder_too() {
        assert_eq!(with_model("x --model {model} y", "sonnet"), "x --model sonnet y");
    }

    #[test]
    fn the_claude_preset_resolves_to_its_argv() {
        let argv = coder("claude", None).unwrap();
        assert_eq!(argv[0], "claude");
        assert!(argv.contains(&"-p".to_string()));
        assert!(argv.contains(&"{prompt}".to_string()), "{argv:?}");
    }

    #[test]
    fn the_reviewer_preset_cannot_write() {
        let argv = reviewer("claude", None).unwrap();
        let joined = argv.join(" ");
        assert!(joined.contains("--allowed-tools"), "{joined}");
        assert!(!joined.contains("bypassPermissions"), "a reviewer must not edit: {joined}");
    }

    #[test]
    fn the_coder_preset_can_write() {
        assert!(coder("claude", None).unwrap().join(" ").contains("bypassPermissions"));
    }

    #[test]
    fn an_unknown_preset_names_the_known_ones_and_the_escape_hatch() {
        let err = coder("rkat", None).unwrap_err().to_string();
        assert!(err.contains("claude"), "{err}");
        assert!(err.contains("--coder-cmd"), "{err}");
    }

    #[test]
    fn a_command_splits_into_words() {
        assert_eq!(split("claude -p {prompt}").unwrap(), vec!["claude", "-p", "{prompt}"]);
    }

    #[test]
    fn a_quoted_argument_stays_one_argument() {
        // Splitting this on whitespace would turn one tools list into two
        // arguments and change what the agent is allowed to do.
        let argv = split(r#"claude --allowed-tools "Read Grep" {prompt}"#).unwrap();
        assert_eq!(argv, vec!["claude", "--allowed-tools", "Read Grep", "{prompt}"]);
    }

    #[test]
    fn single_quotes_work_the_same_as_double() {
        assert_eq!(split("a 'b c' d").unwrap(), vec!["a", "b c", "d"]);
    }

    #[test]
    fn repeated_whitespace_does_not_produce_empty_arguments() {
        assert_eq!(split("  claude   -p  ").unwrap(), vec!["claude", "-p"]);
    }

    #[test]
    fn an_empty_quoted_argument_survives() {
        assert_eq!(split(r#"a "" b"#).unwrap(), vec!["a", "", "b"]);
    }

    #[test]
    fn an_unbalanced_quote_is_an_error_rather_than_a_silent_merge() {
        assert!(split(r#"claude --flag "unterminated"#).is_err());
    }

    #[test]
    fn an_empty_command_is_refused() {
        assert!(split("   ").is_err());
    }

    #[test]
    fn the_listing_shows_both_roles_and_the_escape_hatch() {
        let out = listing();
        assert!(out.contains("claude"));
        assert!(out.contains("coder"));
        assert!(out.contains("reviewer"));
        assert!(out.contains("--coder-cmd"));
    }
}
