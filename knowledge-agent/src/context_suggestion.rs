use serde::Deserialize;

use knowledge_core::context::{Confidence, Source};
use knowledge_core::Cue;

use crate::client::{AgentError, LlmClient};

/// One proposition the agent thinks a source supports. `src` indexes into
/// whatever `sources` slice was passed to `suggest_context` — validated by
/// the caller against its actual length, not trusted here.
pub struct ProposedProposition {
    pub text: String,
    pub src: usize,
    pub current: bool,
}

pub struct ContextSuggestion {
    pub confidence: Confidence,
    pub constraints: Vec<String>,
    pub verified_by: Option<String>,
    pub owners: Vec<String>,
    pub propositions: Vec<ProposedProposition>,
}

const SUGGEST_CONTEXT_SYSTEM: &str = "You're writing the Context that will back a cue's claim, \
    given its raw source material. Decide a confidence level, any constraints worth noting \
    (e.g. one-way/reversibility caveats), who verified this if that's inferable (else omit), \
    likely owners if inferable (else empty), and a set of propositions — short paraphrased \
    claims, each citing exactly one source by index, each backed only by what that source \
    actually says. Return JSON only: {\"confidence\": \"high\" | \"medium\" | \"low\", \
    \"constraints\": [\"...\"], \"verified_by\": \"...\" | null, \"owners\": [\"...\"], \
    \"propositions\": [{\"text\": \"...\", \"src\": 0, \"current\": true}]}. src is the 0-based \
    index into the SOURCES listed below. constraints/owners may be empty; verified_by may be \
    null. Every proposition must be something the cited source actually supports — don't \
    invent claims beyond what's written.";

/// Asks the agent to fill in a Context's metadata and propositions from raw
/// source material, for `attach-context`'s agent-assisted mode. `sources`
/// should be full, real `Source`s (verbatim text, not a summary) — the
/// model reads exactly what it's asked to summarize.
pub async fn suggest_context(
    client: &LlmClient,
    cue: &Cue,
    sources: &[Source],
) -> Result<ContextSuggestion, AgentError> {
    #[derive(Deserialize)]
    struct PropWire {
        text: String,
        src: usize,
        #[serde(default = "default_true")]
        current: bool,
    }
    #[derive(Deserialize)]
    struct Wire {
        confidence: Confidence,
        #[serde(default)]
        constraints: Vec<String>,
        #[serde(default)]
        verified_by: Option<String>,
        #[serde(default)]
        owners: Vec<String>,
        #[serde(default)]
        propositions: Vec<PropWire>,
    }
    fn default_true() -> bool {
        true
    }

    let mut listing = String::new();
    for (i, s) in sources.iter().enumerate() {
        let author = s.author.as_deref().map(|a| format!(" · @{a}")).unwrap_or_default();
        listing.push_str(&format!(
            "\n[{i}] {} · {:?}{author} · {}\n{}\n",
            s.origin,
            s.role,
            s.date.format("%Y-%m-%d"),
            s.text
        ));
    }
    let user = format!("CUE: {} ({:?})\n\nSOURCES:{listing}", cue.claim, cue.kind);

    let wire: Wire = client.complete_json(SUGGEST_CONTEXT_SYSTEM, &user).await?;

    let propositions = wire
        .propositions
        .into_iter()
        .map(|p| ProposedProposition { text: p.text, src: p.src, current: p.current })
        .collect();

    Ok(ContextSuggestion {
        confidence: wire.confidence,
        constraints: wire.constraints,
        verified_by: wire.verified_by,
        owners: wire.owners,
        propositions,
    })
}
