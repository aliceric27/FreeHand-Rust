//! Model providers: how the transcript is sent to an API and how the reply is added back to it.
//!
//! Each provider keeps the transcript in its own API's native format, so what the model edits in transcript.json is
//! what is sent. A normalized response is an object with "output" (provider-native output), "usage" in the Responses
//! shape (input_tokens incl. cached, input_tokens_details.cached_tokens / cache_write_tokens, output_tokens),
//! "status" ("completed" or "incomplete"), "incomplete_details" and "model".

pub mod anthropic;
pub mod chat;
pub mod convert;
pub mod responses;

use super::http::{self, NetError, PostError, ReadError, Streamed};
use crate::pyjson;
use serde_json::{json, Map, Value};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const COPILOT: &str = "copilot";
pub const RESPONSES: &str = "openai-responses";
pub const ANTHROPIC: &str = "anthropic";
pub const CHAT: &str = "openai-chat";
pub const NAMES: &[&str] = &[RESPONSES, CHAT, ANTHROPIC];

pub const IMAGE_REMOVED: &str =
    "[harness] an attached image was removed because the API rejected it as invalid image data]";

/// A call that did not give a response. The agent decides on retries from the variant.
#[derive(Debug, Clone)]
pub enum CallError {
    /// The API answered with an error status (HTTPStatusError).
    Http {
        status: u16,
        body: String,
        retry_after: Option<f64>,
    },
    /// The stream reported a failure (`response.failed` or an `error` event) after the HTTP 200.
    StreamFailure {
        code: Option<String>,
        body: String,
        retry_after: Option<f64>,
    },
    /// The stream ended before its final event; the request did not succeed.
    StreamInterrupted(String),
    /// No answer at all: the connection, not the service.
    Net(NetError),
    /// The reply could not be parsed.
    Json(String),
    Cancelled,
}

impl From<PostError> for CallError {
    fn from(e: PostError) -> Self {
        match e {
            PostError::Status { status, body, retry_after } => CallError::Http { status, body, retry_after },
            PostError::Net(n) => CallError::Net(n),
            PostError::Cancelled => CallError::Cancelled,
        }
    }
}

impl CallError {
    pub fn stream_failure(code: Option<String>, body: String) -> CallError {
        // retry_after_ms inside the error body, as some services send it
        let retry_after = serde_json::from_str::<Value>(&body).ok().and_then(|d| {
            let err = d.get("error").filter(|e| e.is_object()).cloned().unwrap_or(d);
            err.get("retry_after_ms").and_then(Value::as_f64).map(|ms| (ms / 1000.0).max(0.0))
        });
        CallError::StreamFailure { code, body, retry_after }
    }
}

/// One tool call from a response.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
    /// Why it must not run (a reply cut off mid-call), or None.
    pub invalid: Option<String>,
}

/// What a request is made of. The compaction summary sends its own items, prompt and tools through the same path.
pub struct Request<'a> {
    pub cfg: &'a Map<String, Value>,
    pub prompt: &'a str,
    pub items: &'a [Value],
    pub tools: &'a [Value],
    pub session_id: &'a str,
    /// The session directory, which holds the snapshots of the transcript's local images.
    pub home: &'a Path,
    /// Message counts of the last requests, for Claude's cache breakpoints; the provider appends this one's.
    pub request_ends: &'a mut Vec<usize>,
    /// openai-chat: a service that refused stream_options gets none for the rest of the session.
    pub no_stream_options: &'a mut bool,
    /// anthropic: the request to repeat when the cache is to be kept warm.
    pub cache: &'a mut PromptCache,
}

/// The last request whose prompt the service cached, exactly as it was sent: the transcript can change after the call,
/// and a different prefix would pay for a new write.
#[derive(Debug, Clone)]
pub struct CachedRequest {
    pub body: Map<String, Value>,
    /// When it (or its last refresh) began: generation time counts against the cache lifetime.
    pub started: Instant,
    /// Tokens the cache holds for it.
    pub tokens: i64,
}

/// What the agent needs to keep a prompt cache alive while a command runs.
#[derive(Debug, Default)]
pub struct PromptCache {
    pub last: Option<CachedRequest>,
    /// The service refused a refresh: none for the rest of the session.
    pub off: bool,
}

/// What a provider needs from the agent while a call runs.
pub trait Hooks {
    /// The request exactly as it is about to go out.
    fn sending(&mut self, body: &Map<String, Value>, key: &str, cache_points: &[usize]);
    /// A streamed event, in the Responses API's event names. Err(Cancelled) stops the call.
    fn on_stream(&mut self, kind: &str, data: &Value) -> Result<(), CallError>;
    /// The service started answering: a failure from here on is an interrupted stream.
    fn started(&mut self);
    fn cancel_flag(&self) -> Arc<AtomicBool>;
    fn idle_timeout(&self) -> Duration;
}

pub trait Provider: Send + Sync {
    fn name(&self) -> &'static str;
    fn api_base(&self) -> &'static str;
    fn api_key_env(&self) -> &'static str;
    /// What an image is called in this API's transcript format (fills {image_part} in the prompt).
    fn image_part(&self) -> &'static str;
    /// A user message from Responses-style parts (input_text / input_image).
    fn user(&self, parts: &[Value]) -> Value;
    fn note(&self, text: &str) -> Value;
    /// A harness note, where the API allows one.
    fn add_note(&self, items: &mut Vec<Value>, _model: &str, text: &str) {
        items.push(self.note(text));
    }
    fn tool_result(&self, call_id: &str, output: &str) -> Value;
    /// (items to append, tool calls, reply text) from a normalized response.
    fn digest(&self, resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Call>, String);
    /// Call IDs that have no result yet (after an interrupt).
    fn open_calls(&self, items: &[Value]) -> Vec<String>;
    /// Give every call without a result an error result in place (after a crash); returns how many.
    fn pair_calls(&self, items: &mut Vec<Value>, text: &str) -> usize;
    fn strip_images(&self, items: &mut [Value]) -> usize;
    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize;
    /// One model call; the normalized response.
    fn send(
        &self,
        req: &mut Request,
        token: Option<&str>,
        kind: &str,
        hooks: &mut dyn Hooks,
    ) -> Result<Value, CallError>;
    /// Read the cache of `body` (a `CachedRequest`) again without generating a reply; the usage it reports.
    fn keepalive(
        &self,
        _cfg: &Map<String, Value>,
        _token: &str,
        _body: &Map<String, Value>,
        _idle: Duration,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Value, CallError> {
        Err(CallError::Json("this API has no prompt cache to keep warm".into()))
    }
}

pub fn get(name: Option<&str>) -> Result<Arc<dyn Provider>, String> {
    match name.unwrap_or(RESPONSES) {
        RESPONSES => Ok(Arc::new(responses::Responses)),
        CHAT => Ok(Arc::new(chat::Chat)),
        ANTHROPIC => Ok(Arc::new(anthropic::Anthropic)),
        COPILOT => Err("the copilot provider needs GitHub's Copilot SDK, which the Rust port does not include; use \
                        the Python Freehand for Copilot"
            .into()),
        other => Err(format!("unknown provider '{other}'; choose one of {}", NAMES.join(", "))),
    }
}

/// Default API base and key variable of a provider name, without building one.
pub fn defaults(name: &str) -> (&'static str, &'static str) {
    match get(Some(name)) {
        Ok(p) => (p.api_base(), p.api_key_env()),
        Err(_) => ("", "OPENAI_API_KEY"),
    }
}

pub fn format_name(name: &str) -> &str {
    match name {
        RESPONSES => "OpenAI Responses",
        ANTHROPIC => "Anthropic Messages",
        CHAT => "Chat Completions",
        other => other,
    }
}

/// The variable that holds the API key of a session with this config. One the config names is used as named. The
/// provider's own (OPENAI_API_KEY, ANTHROPIC_API_KEY) stands in only at the provider's own address: that key is that
/// service's, and an address set for another service must name the key it is to be sent.
pub fn key_env(cfg: &Map<String, Value>, provider: &str) -> Option<String> {
    let text = |k: &str| cfg.get(k).and_then(Value::as_str).filter(|s| !s.is_empty());
    if let Some(named) = text("api_key_env") {
        return Some(named.to_string());
    }
    let (own, env) = defaults(provider);
    let own = own.trim_end_matches('/');
    (!own.is_empty() && text("api_base").unwrap_or(own).trim_end_matches('/') == own).then(|| env.to_string())
}

/// The key named `env_name`: from the environment, else the one saved under that name with
/// `freehand login <provider>` (auth.json).
pub fn api_key(env_name: &str) -> Option<String> {
    if env_name.is_empty() {
        return None;
    }
    if let Ok(v) = std::env::var(env_name) {
        if !v.is_empty() {
            return Some(v);
        }
    }
    super::auth::Store::default().api_keys().get(env_name).and_then(Value::as_str).map(str::to_string)
}

/// The name a request carries for `model`. `accounts` (config "accounts") maps a gateway prefix to one account
/// behind it: {"gw-": "team-a"} sends gw-gpt-6-astra as gw/gpt-6-astra@team-a.
pub fn deployment(model: &str, accounts: Option<&Value>) -> String {
    if let Some(Value::Object(acc)) = accounts {
        for (prefix, account) in acc {
            let account = account.as_str().unwrap_or("");
            if !prefix.is_empty()
                && !account.is_empty()
                && model.starts_with(prefix.as_str())
                && model.len() > prefix.len()
            {
                return format!("{}/{}@{}", prefix.trim_end_matches('-'), &model[prefix.len()..], account);
            }
        }
    }
    model.to_string()
}

/// (media type, base64 data) from a data: URL.
pub fn data_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (head, data) = rest.split_once(";base64,")?;
    Some((head.to_string(), data.to_string()))
}

/// The text of content parts of type text/output_text (a string is its own text).
pub fn text_of(parts: &Value) -> String {
    match parts {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .filter(|p| matches!(p.get("type").and_then(Value::as_str), Some("text") | Some("output_text")))
            .map(|p| p.get("text").and_then(Value::as_str).unwrap_or(""))
            .collect(),
        _ => String::new(),
    }
}

/// Text of every text-like part, input_text included.
pub fn plain(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .iter()
            .filter(|p| matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text" | "output_text")))
            .map(|p| match p.get("text") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(o) => o.to_string(),
            })
            .collect(),
        _ => String::new(),
    }
}

pub fn get_str<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str)
}

pub fn host_of(api_base: &str) -> String {
    url::Url::parse(api_base).ok().and_then(|u| u.host_str().map(|h| h.to_lowercase())).unwrap_or_default()
}

// ---- server-sent events ----------------------------------------------------------------------------------------- //

/// (event, data) pairs from a server-sent-events stream.
pub struct Sse<'a> {
    stream: &'a mut Streamed,
    ended: bool,
}

impl<'a> Sse<'a> {
    pub fn new(stream: &'a mut Streamed) -> Self {
        Sse { stream, ended: false }
    }

    pub fn next_event(&mut self) -> Result<Option<(Option<String>, String)>, CallError> {
        if self.ended {
            return Ok(None);
        }
        let mut event: Option<String> = None;
        let mut data: Vec<String> = vec![];
        loop {
            let raw = match self.stream.next_line() {
                Ok(Some(l)) => l,
                Ok(None) => {
                    self.ended = true;
                    return Ok(if data.is_empty() { None } else { Some((event, data.join("\n"))) });
                }
                Err(e) => return Err(read_failure(e)),
            };
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if !data.is_empty() {
                    return Ok(Some((event, data.join("\n"))));
                }
                event = None;
                continue;
            }
            if line.starts_with(':') {
                continue;
            }
            let (field, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.strip_prefix(' ').unwrap_or(value);
            match field {
                "event" => event = Some(value.to_string()),
                "data" => data.push(value.to_string()),
                _ => {}
            }
        }
    }
}

fn read_failure(e: ReadError) -> CallError {
    CallError::StreamInterrupted(match e {
        ReadError::Cancelled => return CallError::Cancelled,
        ReadError::Stalled(limit) => format!(
            "the service did not answer in time (only keep-alives and no reply data for {} s)",
            super::agent::fmt_g(limit.as_secs_f64())
        ),
        ReadError::Net(NetError::Timeout(_)) => "the service did not answer in time".into(),
        ReadError::Net(n) => format!("the connection was cut before the reply was finished ({})", n.message()),
    })
}

/// A non-streamed reply that came with HTTP 200: an "error" body is a StreamFailure, anything not `complete` an
/// interrupted stream, so the call is retried rather than a partial reply kept in the transcript.
pub fn check_json_reply(data: Value, complete: impl Fn(&Value) -> bool) -> Result<Value, CallError> {
    if !data.is_object() {
        let kind = match data {
            Value::Array(_) => "list",
            Value::String(_) => "str",
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            _ => "number",
        };
        return Err(CallError::StreamInterrupted(format!("the API returned {kind} instead of a response object")));
    }
    if crate::util::truthy(data.get("error")) {
        let err = match &data["error"] {
            Value::Object(_) => data["error"].clone(),
            other => json!({"message": other.as_str().map(str::to_string).unwrap_or_else(|| other.to_string())}),
        };
        let code = err.get("code").or_else(|| err.get("type")).and_then(Value::as_str).map(str::to_string);
        return Err(CallError::stream_failure(code, pyjson::dumps(&json!({"error": err}))));
    }
    if !complete(&data) {
        let text: String = pyjson::dumps(&data).chars().take(500).collect();
        return Err(CallError::StreamInterrupted(format!("the API returned an unfinished response: {text}")));
    }
    Ok(data)
}

/// A model can be quiet for minutes while the service shows it is alive: Claude thinking with the thinking text omitted
/// sends nothing but pings until the block is signed, and a long tool argument is held back until it is whole. So a
/// connection with keep-alives gets several times the silent one's limit, enough for any reply, but not forever.
pub const KEEPALIVE_GRACE: u32 = 4;

/// What came back from a POST: a stream to read, or a JSON object.
pub enum Answer {
    Stream(Streamed),
    Json(Value),
}

/// POST a JSON body. A stream is handed back to read when one came (the ChatGPT route sends no Content-Type), else
/// the JSON body is read.
pub fn post(
    hooks: &mut dyn Hooks,
    url: &str,
    headers: &[(String, String)],
    body: &Map<String, Value>,
) -> Result<Answer, CallError> {
    let raw = pyjson::dumps(&Value::Object(body.clone())).into_bytes();
    let mut headers = headers.to_vec();
    if !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("user-agent")) {
        headers.push(("User-Agent".into(), format!("freehand/{}", super::agent::VERSION)));
    }
    let mut resp = http::post_streamed(url, &headers, raw, hooks.idle_timeout(), hooks.cancel_flag())?;
    hooks.started();
    let ctype = resp.content_type.to_lowercase();
    let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if ctype.contains("event-stream") || (wants_stream && !ctype.contains("json")) {
        resp.stall_after(hooks.idle_timeout().saturating_mul(KEEPALIVE_GRACE));
        return Ok(Answer::Stream(resp));
    }
    let bytes = match resp.read_all() {
        Ok(b) => b,
        Err(e) => return Err(read_failure(e)),
    };
    serde_json::from_slice(&bytes).map(Answer::Json).map_err(|e| CallError::Json(e.to_string()))
}

/// A stream failure without its own retry advice takes the response's Retry-After header.
pub fn with_header_retry(err: CallError, header: Option<f64>) -> CallError {
    match err {
        CallError::StreamFailure { code, body, retry_after: None } => {
            CallError::StreamFailure { code, body, retry_after: header }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployment_names() {
        let acc = json!({"gw-": "team-a"});
        assert_eq!(deployment("gw-gpt-6-astra", Some(&acc)), "gw/gpt-6-astra@team-a");
        assert_eq!(deployment("gpt-6-astra", Some(&acc)), "gpt-6-astra");
        assert_eq!(deployment("gw-", Some(&acc)), "gw-");
        assert_eq!(deployment("x", None), "x");
    }

    #[test]
    fn a_providers_own_key_stays_at_its_own_address() {
        let env = |cfg: Value, name: &str| key_env(cfg.as_object().unwrap(), name);
        for (name, own) in [(RESPONSES, "OPENAI_API_KEY"), (ANTHROPIC, "ANTHROPIC_API_KEY")] {
            let base = defaults(name).0;
            for cfg in [json!({}), json!({"api_base": base}), json!({"api_base": format!("{base}/")})] {
                assert_eq!(env(cfg, name).as_deref(), Some(own));
            }
            let gateway = "https://gateway.example/v1";
            assert_eq!(env(json!({"api_base": gateway, "api_key_env": null}), name), None);
            let named = env(json!({"api_base": gateway, "api_key_env": "GATEWAY_KEY"}), name);
            assert_eq!(named.as_deref(), Some("GATEWAY_KEY"));
        }
        // Chat Completions has no address of its own, so no key of its own
        assert_eq!(env(json!({"api_base": "https://api.openai.com/v1"}), CHAT), None);
        assert_eq!(env(json!({}), CHAT), None);
    }

    #[test]
    fn json_replies_must_be_finished() {
        assert!(matches!(check_json_reply(json!([]), |_| true), Err(CallError::StreamInterrupted(_))));
        match check_json_reply(json!({"error": {"code": "server_error", "message": "x"}}), |_| true) {
            Err(CallError::StreamFailure { code, .. }) => assert_eq!(code.as_deref(), Some("server_error")),
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            check_json_reply(json!({"status": "in_progress"}), |d| d["status"] == "completed"),
            Err(CallError::StreamInterrupted(_))
        ));
        assert!(check_json_reply(json!({"status": "completed"}), |d| d["status"] == "completed").is_ok());
    }

    #[test]
    fn retry_after_ms_in_a_failure_body() {
        match CallError::stream_failure(None, r#"{"error": {"retry_after_ms": 1500}}"#.into()) {
            CallError::StreamFailure { retry_after, .. } => assert_eq!(retry_after, Some(1.5)),
            _ => unreachable!(),
        }
    }
}
