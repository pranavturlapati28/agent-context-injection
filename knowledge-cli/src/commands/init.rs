use std::path::PathBuf;
use std::io;
use knowledge_core::{Actor, Knowledge, Provider, ProviderConfig};
use crate::cli::InitArgs;

pub fn init(root: &PathBuf, args: &InitArgs) -> io::Result<()> {
    let knowledge = Knowledge::init(root, Actor::Cli)?;

    // The rubric the judge scores notebooks against. Written here and
    // lazily by the first `eval run judge`, both through one function so the
    // two creation points can't drift into different defaults — and written
    // as a plain file under `.knowledge/`, not into the gitignored
    // `.config`, because it is the definition of a measurement and belongs
    // somewhere a change to it shows up in a diff.
    knowledge_judge::rubric::ensure(root)
        .map_err(|e| io::Error::other(format!("writing the default rubric: {e}")))?;

    let Some(provider) = args.provider else {
        return Ok(());
    };

    let api_key = args.api_key.clone().or_else(|| env_key_for(provider)).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "--provider was given but no --api-key and no {} env var is set",
                env_var_name(provider)
            ),
        )
    })?;
    let model = args.model.clone().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "--provider was given but no --model — there's no guessed default",
        )
    })?;

    knowledge.set_provider_config(&ProviderConfig { provider, api_key, model: Some(model) })
}

fn env_var_name(provider: Provider) -> &'static str {
    match provider {
        Provider::Anthropic => "ANTHROPIC_API_KEY",
        Provider::OpenAi => "OPENAI_API_KEY",
    }
}

fn env_key_for(provider: Provider) -> Option<String> {
    std::env::var(env_var_name(provider)).ok()
}
