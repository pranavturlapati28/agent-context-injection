use knowledge_core::{Provider, ProviderConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";

#[derive(Debug)]
pub enum AgentError {
    /// The provider's response never parsed as valid JSON for the expected
    /// shape, even after one retry. Carries the raw response text so it can
    /// be surfaced in the trace instead of silently vanishing.
    MalformedResponse { raw: String, error: String },
    Http(String),
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AgentError::MalformedResponse { raw, error } => {
                write!(f, "malformed agent response ({error}): {raw}")
            }
            AgentError::Http(msg) => write!(f, "agent request failed: {msg}"),
        }
    }
}

impl std::error::Error for AgentError {}

/// Talks to whichever provider `ProviderConfig` names. One method,
/// `complete_json`, does the whole job: format a prompt, POST, parse the
/// response against `T`, retry once on a parse failure. Every capability in
/// this crate (`classify_relationship`, `suggest_context`, ...) and every
/// `knowledge-walk` judgment call is a thin wrapper around it — one prompt
/// per call.
pub struct LlmClient {
    http: reqwest::Client,
    provider: Provider,
    api_key: String,
    model: String,
}

impl LlmClient {
    /// Fails if the store's provider config has no model set — this
    /// deliberately doesn't guess a default model id, since a wrong guess
    /// fails at request time with a confusing 404 instead of clearly here.
    pub fn new(cfg: &ProviderConfig) -> Result<Self, AgentError> {
        let model = cfg.model.clone().ok_or_else(|| {
            AgentError::Http(
                "no model configured — run `knowledge init` with --model, or pass --model where this call is made"
                    .to_string(),
            )
        })?;
        Ok(Self {
            http: reqwest::Client::new(),
            provider: cfg.provider,
            api_key: cfg.api_key.clone(),
            model,
        })
    }

    pub async fn complete_json<T: DeserializeOwned>(
        &self,
        system: &str,
        user: &str,
    ) -> Result<T, AgentError> {
        let mut user = user.to_string();
        let mut last: Option<(String, String)> = None;

        for attempt in 0..2 {
            if let Some((raw, err)) = &last {
                user = format!(
                    "{user}\n\nYour last response didn't parse as JSON ({err}): {raw}\n\
                     Return JSON only, matching the schema exactly. No prose, no code fences."
                );
            }
            let raw = self.complete_raw(system, &user).await?;
            match serde_json::from_str::<T>(strip_code_fence(&raw)) {
                Ok(v) => return Ok(v),
                Err(e) => {
                    if attempt == 1 {
                        return Err(AgentError::MalformedResponse { raw, error: e.to_string() });
                    }
                    last = Some((raw, e.to_string()));
                }
            }
        }
        unreachable!("loop above always returns or errors on its second iteration")
    }

    async fn complete_raw(&self, system: &str, user: &str) -> Result<String, AgentError> {
        match self.provider {
            Provider::Anthropic => self.complete_anthropic(system, user).await,
            Provider::OpenAi => self.complete_openai(system, user).await,
        }
    }

    async fn complete_anthropic(&self, system: &str, user: &str) -> Result<String, AgentError> {
        #[derive(Serialize)]
        struct Msg<'a> {
            role: &'a str,
            content: &'a str,
        }
        #[derive(Serialize)]
        struct Req<'a> {
            model: &'a str,
            max_tokens: u32,
            system: &'a str,
            messages: Vec<Msg<'a>>,
        }
        #[derive(Deserialize)]
        struct Block {
            #[serde(default)]
            text: String,
        }
        #[derive(Deserialize)]
        struct Resp {
            content: Vec<Block>,
            #[serde(default)]
            stop_reason: Option<String>,
        }

        let req = Req {
            model: &self.model,
            max_tokens: 4096,
            system,
            messages: vec![
                Msg { role: "user", content: user },
                // Prefilling the assistant turn is the standard way to keep
                // Anthropic models from prefacing JSON with prose or a code
                // fence (OpenAI gets the same guarantee via
                // response_format below). The prefill isn't echoed back in
                // the response, so it's re-prepended after.
                Msg { role: "assistant", content: "{" },
            ],
        };
        let resp = self
            .http
            .post(ANTHROPIC_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&req)
            .send()
            .await
            .map_err(|e| AgentError::Http(e.to_string()))?
            .error_for_status()
            .map_err(|e| AgentError::Http(e.to_string()))?;
        let body: Resp = resp.json().await.map_err(|e| AgentError::Http(e.to_string()))?;
        // A truncated response is guaranteed-invalid JSON — surface that
        // distinctly rather than burning a malformed-JSON retry on a
        // prompt that will just truncate the same way again.
        if body.stop_reason.as_deref() == Some("max_tokens") {
            return Err(AgentError::Http(
                "response was truncated at max_tokens — the input was too large for the current limit"
                    .to_string(),
            ));
        }
        let continuation = body.content.into_iter().map(|b| b.text).collect::<Vec<_>>().join("");
        // The prefill (`{`) isn't echoed back, so the continuation normally
        // needs it re-added. But a model that ignores the prefill and
        // repeats the whole object anyway — optionally still wrapped in a
        // fence, despite being mid-turn — shouldn't get a second `{` glued
        // on top; strip any fence first, then only prepend if what's left
        // doesn't already look like a complete object.
        let stripped = strip_code_fence(&continuation).to_string();
        Ok(if stripped.trim_start().starts_with('{') {
            stripped
        } else {
            format!("{{{stripped}")
        })
    }

    async fn complete_openai(&self, system: &str, user: &str) -> Result<String, AgentError> {
        #[derive(Serialize)]
        struct Msg<'a> {
            role: &'a str,
            content: &'a str,
        }
        #[derive(Serialize)]
        struct RespFormat<'a> {
            #[serde(rename = "type")]
            ty: &'a str,
        }
        #[derive(Serialize)]
        struct Req<'a> {
            model: &'a str,
            messages: Vec<Msg<'a>>,
            response_format: RespFormat<'a>,
        }
        #[derive(Deserialize)]
        struct ChoiceMsg {
            #[serde(default)]
            content: String,
        }
        #[derive(Deserialize)]
        struct Choice {
            message: ChoiceMsg,
            #[serde(default)]
            finish_reason: Option<String>,
        }
        #[derive(Deserialize)]
        struct Resp {
            choices: Vec<Choice>,
        }

        let req = Req {
            model: &self.model,
            messages: vec![
                Msg { role: "system", content: system },
                Msg { role: "user", content: user },
            ],
            response_format: RespFormat { ty: "json_object" },
        };
        let resp = self
            .http
            .post(OPENAI_URL)
            .bearer_auth(&self.api_key)
            .json(&req)
            .send()
            .await
            .map_err(|e| AgentError::Http(e.to_string()))?
            .error_for_status()
            .map_err(|e| AgentError::Http(e.to_string()))?;
        let body: Resp = resp.json().await.map_err(|e| AgentError::Http(e.to_string()))?;
        let Some(choice) = body.choices.into_iter().next() else {
            return Err(AgentError::Http("response had no choices".to_string()));
        };
        if choice.finish_reason.as_deref() == Some("length") {
            return Err(AgentError::Http(
                "response was truncated at the token limit — the input was too large for the current limit"
                    .to_string(),
            ));
        }
        Ok(choice.message.content)
    }
}

/// Strips a ```json ... ``` (or bare ```) fence if the model wrapped its
/// output in one despite being asked not to. A no-op on plain JSON.
pub(crate) fn strip_code_fence(s: &str) -> &str {
    let s = s.trim();
    let Some(rest) = s.strip_prefix("```") else { return s };
    let rest = rest.strip_prefix("json").unwrap_or(rest).trim_start();
    match rest.rfind("```") {
        Some(end) => rest[..end].trim(),
        None => rest,
    }
}
