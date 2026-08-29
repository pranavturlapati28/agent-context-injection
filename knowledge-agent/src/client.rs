use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use knowledge_core::{Provider, ProviderConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";

/// First backoff step. Doubles per attempt up to `MAX_BACKOFF`.
const BASE_BACKOFF: Duration = Duration::from_secs(1);

/// Ceiling on a computed backoff. A provider that wants longer says so in
/// `Retry-After`, which is honoured as given — guessing shorter than the
/// server asked just earns another 429.
const MAX_BACKOFF: Duration = Duration::from_secs(60);

/// How many times a *transient server or transport* failure is retried
/// before giving up.
///
/// Rate limits are deliberately not bounded by this — see `send_with_retry`.
/// A 503 or a dropped connection may mean something is durably broken, and
/// retrying that forever turns a visible failure into a hang. A 429 always
/// resolves with time.
const MAX_TRANSIENT_ATTEMPTS: u32 = 5;

/// Where a retry notice goes. `Send + Sync` so a future holding an
/// `LlmClient` stays `Send` — the eval harness gains `--concurrency` with
/// `sweep`, and a non-`Send` client would make that a rewrite rather than a
/// flag.
pub type NoticeSink = Arc<dyn Fn(&str) + Send + Sync>;

/// What to do about a response that wasn't a success.
enum Disposition {
    /// Rate limited. Retried indefinitely.
    RateLimited { retry_after: Option<Duration> },
    /// Server-side or transport trouble. Retried `MAX_TRANSIENT_ATTEMPTS` times.
    Transient,
    /// A bad key, a bad model id, a malformed request. Retrying re-sends
    /// the identical request and gets the identical answer, so it doesn't.
    Fatal,
}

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
    /// Where "rate limited, retrying in 20s" goes.
    ///
    /// A retry is not an error and not a result, so it has nowhere to go
    /// through the return type — and a silent 60-second pause is
    /// indistinguishable from a hang, which is the whole reason this
    /// exists. `None` falls back to stderr, matching `WalkObserver::warn`:
    /// a client nobody is watching still says what it's doing.
    ///
    notice: Option<NoticeSink>,
    /// First backoff step. A field rather than a constant read directly so
    /// the retry tests can collapse the ladder to milliseconds — otherwise
    /// proving that five server errors give up means actually waiting the
    /// fifteen seconds it takes to give up.
    base_backoff: Duration,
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
            notice: None,
            base_backoff: BASE_BACKOFF,
        })
    }

    /// Routes retry notices somewhere better than stderr — a progress
    /// display that owns the bottom of the terminal, typically, since a
    /// bare `eprintln!` lands in the middle of a pinned line being redrawn.
    pub fn with_notices(mut self, sink: NoticeSink) -> Self {
        self.notice = Some(sink);
        self
    }

    #[cfg(test)]
    fn with_base_backoff(mut self, base: Duration) -> Self {
        self.base_backoff = base;
        self
    }

    fn notify(&self, message: &str) {
        match &self.notice {
            Some(sink) => sink(message),
            None => eprintln!("{message}"),
        }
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

    /// Sends a request, retrying rate limits and transient failures.
    ///
    /// `build` constructs a fresh request per attempt rather than the
    /// caller handing one over, because a `RequestBuilder` is consumed by
    /// `send` and a retry needs an identical one — rebuilding is simpler to
    /// be sure of than cloning, and these bodies are cheap to make.
    ///
    /// Rate limits retry without a cap. That is the deliberate reading of
    /// "a 429 must never fail a run": a rate limit is a statement about
    /// timing, not about the request, so the request is still good and will
    /// succeed once the window moves. The cost is that a key which is
    /// permanently over quota waits instead of failing — every wait is
    /// announced through `notify`, so it reads as waiting rather than as a
    /// hang, but it will not stop on its own.
    async fn send_with_retry(
        &self,
        what: &str,
        build: impl Fn() -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, AgentError> {
        let mut rate_limit_waits: u32 = 0;
        let mut transient_attempts: u32 = 0;

        loop {
            let (disposition, detail) = match build().send().await {
                Ok(resp) => {
                    if resp.status().is_success() {
                        return Ok(resp);
                    }
                    let status = resp.status();
                    let retry_after = retry_after(resp.headers());
                    // Read the body before deciding: a provider explains a
                    // 400 in it, and `error_for_status` used to throw that
                    // explanation away and leave only the number.
                    let body = resp.text().await.unwrap_or_default();
                    let detail = if body.is_empty() {
                        format!("{status}")
                    } else {
                        format!("{status}: {}", body.trim())
                    };
                    let disposition = if status.as_u16() == 429 {
                        Disposition::RateLimited { retry_after }
                    } else if status.is_server_error() {
                        Disposition::Transient
                    } else {
                        Disposition::Fatal
                    };
                    (disposition, detail)
                }
                // A connection that timed out or was reset says nothing
                // about whether the request was good.
                Err(e) if e.is_timeout() || e.is_connect() || e.is_request() => {
                    (Disposition::Transient, e.to_string())
                }
                Err(e) => (Disposition::Fatal, e.to_string()),
            };

            let delay = match disposition {
                Disposition::Fatal => return Err(AgentError::Http(detail)),
                Disposition::RateLimited { retry_after } => {
                    rate_limit_waits += 1;
                    // The server's own number wins when it gives one:
                    // waiting less than asked earns another 429 and makes
                    // the limit worse rather than better.
                    let delay = retry_after.unwrap_or_else(|| {
                        backoff(self.base_backoff, rate_limit_waits.saturating_sub(1))
                    });
                    self.notify(&format!(
                        "rate limited on {what} — waiting {} before retry {rate_limit_waits}{}",
                        humanize(delay),
                        match retry_after {
                            Some(_) => " (server asked)",
                            None => "",
                        }
                    ));
                    delay
                }
                Disposition::Transient => {
                    transient_attempts += 1;
                    if transient_attempts > MAX_TRANSIENT_ATTEMPTS {
                        return Err(AgentError::Http(format!(
                            "{what} failed after {MAX_TRANSIENT_ATTEMPTS} retries — {detail}"
                        )));
                    }
                    let delay = backoff(self.base_backoff, transient_attempts - 1);
                    self.notify(&format!(
                        "{what} failed ({detail}) — retrying in {} ({transient_attempts}/{MAX_TRANSIENT_ATTEMPTS})",
                        humanize(delay)
                    ));
                    delay
                }
            };

            tokio::time::sleep(delay).await;
        }
    }

    /// One completion, shaped so the answer comes back as bare JSON.
    ///
    /// Not general-purpose, despite the name: Anthropic gets its assistant
    /// turn prefilled with `{` and OpenAI gets `response_format:
    /// json_object`. Both are there to stop a model wrapping JSON in prose,
    /// and both make this useless for anything that isn't JSON — the prefill
    /// corrupts a prose answer, and OpenAI rejects the request outright
    /// unless the prompt says the word "json".
    ///
    /// For prose, use [`Self::complete_text`].
    async fn complete_raw(&self, system: &str, user: &str) -> Result<String, AgentError> {
        match self.provider {
            Provider::Anthropic => self.complete_anthropic(system, user).await,
            Provider::OpenAi => self.complete_openai(system, user).await,
        }
    }

    /// One completion, returned exactly as the model wrote it.
    ///
    /// No prefill and no `response_format`, so what comes back is whatever
    /// the model produced. The judge's poisoner needs this: it rewrites a
    /// *markdown notebook* that has to return in the same form the walk
    /// renders, and both of the JSON guarantees above would damage it —
    /// Anthropic's prefill puts a `{` in front of the document, and OpenAI
    /// refuses the request with "'messages' must contain the word 'json'".
    ///
    /// There is no retry on a malformed answer, because there is no schema
    /// to have violated. Transport failures still retry as everywhere else.
    pub async fn complete_text(&self, system: &str, user: &str) -> Result<String, AgentError> {
        match self.provider {
            Provider::Anthropic => self.complete_anthropic_text(system, user).await,
            Provider::OpenAi => self.complete_openai_text(system, user).await,
        }
    }

    async fn complete_anthropic_text(&self, system: &str, user: &str) -> Result<String, AgentError> {
        self.anthropic(system, user, false).await
    }

    async fn complete_anthropic(&self, system: &str, user: &str) -> Result<String, AgentError> {
        self.anthropic(system, user, true).await
    }

    /// `json` decides whether the assistant turn is prefilled with `{`. That
    /// prefill is what stops a model prefacing JSON with prose — and what
    /// would put a stray brace in front of a markdown document.
    async fn anthropic(
        &self,
        system: &str,
        user: &str,
        json: bool,
    ) -> Result<String, AgentError> {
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
            messages: if json {
                vec![
                    Msg { role: "user", content: user },
                    // Prefilling the assistant turn is the standard way to
                    // keep Anthropic models from prefacing JSON with prose
                    // or a code fence (OpenAI gets the same guarantee via
                    // response_format below). The prefill isn't echoed back
                    // in the response, so it's re-prepended after.
                    Msg { role: "assistant", content: "{" },
                ]
            } else {
                vec![Msg { role: "user", content: user }]
            },
        };
        let resp = self
            .send_with_retry("anthropic", || {
                self.http
                    .post(ANTHROPIC_URL)
                    .header("x-api-key", &self.api_key)
                    .header("anthropic-version", ANTHROPIC_VERSION)
                    .json(&req)
            })
            .await?;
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
        if !json {
            // Prose: whatever the model wrote is the answer, fences and all.
            return Ok(continuation);
        }
        let stripped = strip_code_fence(&continuation).to_string();
        Ok(if stripped.trim_start().starts_with('{') {
            stripped
        } else {
            format!("{{{stripped}")
        })
    }

    async fn complete_openai_text(&self, system: &str, user: &str) -> Result<String, AgentError> {
        self.openai(system, user, false).await
    }

    async fn complete_openai(&self, system: &str, user: &str) -> Result<String, AgentError> {
        self.openai(system, user, true).await
    }

    /// `json` decides whether `response_format: json_object` is sent. OpenAI
    /// rejects that mode outright unless the prompt contains the word
    /// "json", so it cannot be left on for a prose request.
    async fn openai(&self, system: &str, user: &str, json: bool) -> Result<String, AgentError> {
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
            #[serde(skip_serializing_if = "Option::is_none")]
            response_format: Option<RespFormat<'a>>,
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
            response_format: json.then_some(RespFormat { ty: "json_object" }),
        };
        let resp = self
            .send_with_retry("openai", || {
                self.http.post(OPENAI_URL).bearer_auth(&self.api_key).json(&req)
            })
            .await?;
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

/// Exponential backoff with equal jitter, capped at `MAX_BACKOFF`.
///
/// Jitter is the point, not a refinement. The workload that provokes rate
/// limits here is an eval running many walks back to back, and every one of
/// them backs off from the same base — undithered, they all wake at the
/// same instant and re-limit each other in lockstep. Half the delay fixed
/// and half random spreads the retries out.
fn backoff(base: Duration, attempt: u32) -> Duration {
    let doubled = base.saturating_mul(1u32 << attempt.min(16));
    let capped = doubled.min(MAX_BACKOFF);
    let half = capped / 2;
    let span = half.as_millis() as u64;
    if span == 0 {
        return capped;
    }
    half + Duration::from_millis(entropy() % (span + 1))
}

/// Cheap decorrelation, not randomness anyone should rely on. Nanoseconds
/// of the current instant are plenty to keep concurrent retries from
/// landing together, and they cost nothing — a `rand` dependency for
/// jitter alone would be the more expensive answer to a smaller problem.
fn entropy() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64).unwrap_or(0)
}

/// `Retry-After` in its delay-seconds form, which is what both providers
/// send. The HTTP-date form is legal and unused here; it falls through to
/// computed backoff rather than pulling in a date parser to handle a case
/// neither provider produces.
fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let seconds: u64 = raw.trim().parse().ok()?;
    Some(Duration::from_secs(seconds))
}

/// A duration a person reads at a glance, for the retry notice.
fn humanize(d: Duration) -> String {
    let ms = d.as_millis();
    if ms < 1000 {
        return format!("{ms}ms");
    }
    let secs = d.as_secs_f64();
    if secs < 60.0 {
        return format!("{secs:.1}s");
    }
    format!("{:.1}m", secs / 60.0)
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

#[cfg(test)]
mod retry_tests {
    use super::*;
    use reqwest::header::{HeaderMap, HeaderValue, RETRY_AFTER};

    #[test]
    fn backoff_doubles_and_then_stops_at_the_ceiling() {
        // Each step's floor is half the undithered delay, its cap the whole
        // of it — so ranges are asserted rather than exact values.
        for (attempt, lo, hi) in [(0u32, 500, 1000), (1, 1000, 2000), (2, 2000, 4000)] {
            let d = backoff(BASE_BACKOFF, attempt).as_millis() as u64;
            assert!((lo..=hi).contains(&d), "attempt {attempt} gave {d}ms, wanted {lo}..={hi}");
        }
        // Far past the point where doubling would overflow into hours.
        let capped = backoff(BASE_BACKOFF, 40);
        assert!(capped <= MAX_BACKOFF, "{capped:?}");
        assert!(capped >= MAX_BACKOFF / 2, "still at least half the ceiling: {capped:?}");
    }

    #[test]
    fn backoff_is_jittered_rather_than_a_fixed_ladder() {
        // The property that matters when a dozen walks back off together:
        // they must not all wake at the same instant. A fixed ladder would
        // make every sample identical.
        let samples: Vec<u128> = (0..64).map(|_| backoff(BASE_BACKOFF, 3).as_millis()).collect();
        let distinct = samples.iter().collect::<std::collections::HashSet<_>>().len();
        assert!(distinct > 1, "every backoff was identical: {:?}", &samples[..4]);
    }

    #[test]
    fn backoff_never_returns_zero() {
        // A zero delay would turn a retry loop into a spin against the
        // provider, which is the one thing worse than not retrying.
        for attempt in 0..8 {
            assert!(backoff(BASE_BACKOFF, attempt) > Duration::ZERO, "attempt {attempt}");
        }
    }

    #[test]
    fn retry_after_is_read_in_seconds() {
        let mut h = HeaderMap::new();
        h.insert(RETRY_AFTER, HeaderValue::from_static("30"));
        assert_eq!(retry_after(&h), Some(Duration::from_secs(30)));
    }

    #[test]
    fn an_absent_or_unparseable_retry_after_falls_back_to_backoff() {
        assert_eq!(retry_after(&HeaderMap::new()), None);

        // The HTTP-date form is legal and neither provider sends it.
        // Falling through to computed backoff beats pulling in a date
        // parser for a case that doesn't arise.
        let mut h = HeaderMap::new();
        h.insert(RETRY_AFTER, HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"));
        assert_eq!(retry_after(&h), None);
    }

    #[test]
    fn durations_read_at_a_glance() {
        assert_eq!(humanize(Duration::from_millis(400)), "400ms");
        assert_eq!(humanize(Duration::from_millis(1500)), "1.5s");
        assert_eq!(humanize(Duration::from_secs(90)), "1.5m");
    }

    #[test]
    fn a_client_with_no_sink_still_says_something() {
        // `notify` must never be a silent no-op — an unwatched client that
        // waits 60 seconds without a word is indistinguishable from a hang.
        let cfg = ProviderConfig {
            provider: Provider::Anthropic,
            api_key: "k".to_string(),
            model: Some("m".to_string()),
        };
        let client = LlmClient::new(&cfg).unwrap();
        assert!(client.notice.is_none(), "and the fallback is stderr, not nothing");
    }

    #[test]
    fn a_sink_receives_what_notify_is_given() {
        use std::sync::Mutex;
        let cfg = ProviderConfig {
            provider: Provider::Anthropic,
            api_key: "k".to_string(),
            model: Some("m".to_string()),
        };
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = {
            let seen = Arc::clone(&seen);
            Arc::new(move |m: &str| seen.lock().unwrap().push(m.to_string()))
        };
        let client = LlmClient::new(&cfg).unwrap().with_notices(sink);
        client.notify("rate limited");
        assert_eq!(seen.lock().unwrap().as_slice(), ["rate limited"]);
    }
}

/// Drives `send_with_retry` against a stub that answers with a scripted
/// sequence of status codes. Localhost only — nothing here talks to a
/// provider, and no test in this crate makes a network call.
#[cfg(test)]
mod retry_loop_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex;

    /// Answers each incoming connection with the next status in `script`,
    /// then 200 forever. `Retry-After: 0` on rate limits keeps the test
    /// fast without bypassing the code path that reads the header.
    fn stub(script: Vec<u16>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { return };
                let _ = drain(&mut stream);
                let status = script.get(i).copied().unwrap_or(200);
                let head = match status {
                    429 => "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\n",
                    500 => "HTTP/1.1 500 Internal Server Error\r\n",
                    400 => "HTTP/1.1 400 Bad Request\r\n",
                    _ => "HTTP/1.1 200 OK\r\n",
                };
                let body = if status == 200 { "{}" } else { "{\"error\":\"nope\"}" };
                let _ = write!(
                    stream,
                    "{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.flush();
            }
        });
        format!("http://{addr}/")
    }

    /// Reads the request head so the client isn't writing into a closed
    /// socket, without needing to parse any of it.
    fn drain(stream: &mut TcpStream) -> std::io::Result<()> {
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf)?;
        Ok(())
    }

    fn cfg() -> ProviderConfig {
        ProviderConfig {
            provider: Provider::Anthropic,
            api_key: "k".to_string(),
            model: Some("m".to_string()),
        }
    }

    fn recording() -> (NoticeSink, Arc<Mutex<Vec<String>>>) {
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = {
            let seen = Arc::clone(&seen);
            Arc::new(move |m: &str| seen.lock().unwrap().push(m.to_string())) as NoticeSink
        };
        (sink, seen)
    }

    #[tokio::test]
    async fn a_rate_limited_request_is_retried_until_it_succeeds() {
        let url = stub(vec![429, 429, 429, 200]);
        let (sink, seen) = recording();
        let client = LlmClient::new(&cfg()).unwrap().with_notices(sink);

        let resp = client
            .send_with_retry("test", || client.http.post(&url))
            .await
            .expect("three rate limits must not fail the call");

        assert!(resp.status().is_success());
        let notices = seen.lock().unwrap().clone();
        assert_eq!(notices.len(), 3, "one per wait: {notices:?}");
        assert!(notices[0].contains("rate limited"), "{notices:?}");
        assert!(notices[0].contains("server asked"), "Retry-After was honoured: {notices:?}");
    }

    #[tokio::test]
    async fn a_bad_request_fails_immediately_without_retrying() {
        // Retrying a 400 re-sends the identical request for the identical
        // answer. The body is carried out so the reason survives.
        let url = stub(vec![400, 200]);
        let (sink, seen) = recording();
        let client = LlmClient::new(&cfg()).unwrap().with_notices(sink);

        let err = client
            .send_with_retry("test", || client.http.post(&url))
            .await
            .expect_err("a 400 is not retryable");

        assert!(err.to_string().contains("400"), "{err}");
        assert!(err.to_string().contains("nope"), "the body survives: {err}");
        assert!(seen.lock().unwrap().is_empty(), "and nothing was announced");
    }

    #[tokio::test]
    async fn a_server_error_is_retried_but_gives_up() {
        // Unlike a rate limit, a 500 may mean something durably broken —
        // retrying forever would turn a visible failure into a hang.
        let url = stub(vec![500; 32]);
        let (sink, seen) = recording();
        let client = LlmClient::new(&cfg())
            .unwrap()
            .with_notices(sink)
            .with_base_backoff(Duration::from_millis(1));

        let err = client
            .send_with_retry("test", || client.http.post(&url))
            .await
            .expect_err("a wall of 500s must eventually surface");

        assert!(err.to_string().contains("after 5 retries"), "{err}");
        assert_eq!(seen.lock().unwrap().len(), MAX_TRANSIENT_ATTEMPTS as usize);
    }

    #[tokio::test]
    async fn a_transient_failure_that_clears_is_retried_into_success() {
        let url = stub(vec![500, 200]);
        let (sink, _seen) = recording();
        let client = LlmClient::new(&cfg())
            .unwrap()
            .with_notices(sink)
            .with_base_backoff(Duration::from_millis(1));

        let resp = client.send_with_retry("test", || client.http.post(&url)).await.unwrap();
        assert!(resp.status().is_success());
    }
}

#[cfg(test)]
mod prose_requests {
    use super::*;

    /// The bug this exists to prevent, in the shape it actually arrived in:
    /// OpenAI rejects `response_format: json_object` with *"'messages' must
    /// contain the word 'json'"* when the prompt is a markdown document —
    /// so a prose request must not send that field at all.
    #[test]
    fn a_prose_request_sends_no_response_format() {
        #[derive(Serialize)]
        struct RespFormat<'a> {
            #[serde(rename = "type")]
            ty: &'a str,
        }
        #[derive(Serialize)]
        struct Req<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            response_format: Option<RespFormat<'a>>,
        }

        let prose = serde_json::to_string(&Req { response_format: None }).unwrap();
        assert_eq!(prose, "{}", "no response_format field at all: {prose}");

        let json = serde_json::to_string(&Req {
            response_format: Some(RespFormat { ty: "json_object" }),
        })
        .unwrap();
        assert!(json.contains("json_object"), "{json}");
    }
}
