//! Freehand runtime: one ReAct loop; the model decides everything else, including what stays in its context.
//!
//! A run lives in a session directory ($FREEHAND_SESSION, default /freehand). Only transcript edits are adopted at
//! run time:
//!
//!   prompt.md         system prompt; loaded once at startup
//!   config.json       runtime settings; loaded once at startup
//!   task.md           the task statement (first user message)
//!   transcript.json   the input items sent to the model, rewritten after every turn; an edited file replaces the
//!                     in-memory transcript before the next call (reverted, with the error shown, if the API
//!                     rejects it)
//!   log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md
//!   .state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt
//!
//! The files are the same as the Python runtime writes, so one session can be continued by either.

use super::auth::{self, AuthError};
use super::calltrace::{trace_dir, Trace};
use super::compaction;
use super::http::NetError;
use super::imagefiles;
use super::images;
use super::pricing::{self, base_model, LONG_CONTEXT_ABOVE};
use super::progress;
use super::providers::{self, Call, CallError, Hooks, PromptCache, Provider, Request};
use super::shellenv;
use crate::pyjson;
use crate::util::{self, float, round, sha_hex, truthy, FileLock};
use rand::Rng;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Command;
use std::process::{Child, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(windows)]
mod windows;

/// The upstream (Python) version this port follows. It goes where Python writes its version: `meta.json`, the
/// User-Agent, the JSON events.
pub const VERSION: &str = "0.1.5";
/// The release of this port: `VERSION`, or `VERSION-r<N>` for a later release on the same upstream version.
pub const RUST_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const RETRY_DELAY_S: f64 = 0.2;
pub const CONNECTION_RETRY_DELAY_S: f64 = 5.0;
pub const LOCAL_REFUSED_TRIES: u32 = 3;
pub const USAGE_LIMIT_CODE: &str = "subscription_sharing_usage_limit_exceeded";
/// Error codes that retrying cannot fix (Sign in with ChatGPT errors-and-recovery, plus API quota exhaustion).
pub const NON_RETRYABLE_CODES: &[&str] = &[
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_user_not_eligible",
    "subscription_sharing_unsupported_capability",
    "subscription_sharing_route_not_supported",
    "subscription_sharing_invalid_user",
    "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context",
    "insufficient_quota",
    "quota_exceeded",
    "usage_limit_reached",
    "billing_hard_limit_reached",
    "invalid_api_key",
    "authentication_error",
    "permission_error",
    "invalid_request_error",
    "context_length_exceeded",
    "model_not_found",
    "content_policy_violation",
];
pub const NO_RESULT: &str = "[harness] this tool call has no result: the agent process stopped before it returned";

fn regex(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).expect("valid regex"))
}

/// The APIs' answers to a tool call without a result (Messages, Responses, Chat Completions).
fn unpaired() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    regex(
        &R,
        concat!(
            r"(?i)`tool_use` ids were found without `tool_result` blocks|",
            r"No tool output found for function call|must be followed by tool messages responding to each|",
            r"number of function response parts|not the same number of function calls and responses",
        ),
    )
}

fn non_retryable(code: Option<&str>) -> bool {
    code.map(|c| NON_RETRYABLE_CODES.contains(&c)).unwrap_or(false)
}

pub fn default_config() -> Map<String, Value> {
    let v = json!({
        "model": "gpt-6-astra",
        "api_base": "https://api.openai.com/v1",
        "provider": "openai-responses",
        "api_key_env": "OPENAI_API_KEY",
        "auth": "auto",
        "stream": true,
        "prompt_cache_key": true,
        "reasoning_effort": "high",
        "reasoning_summary": null,
        "service_tier": null,
        "progress_updates": false,
        "max_output_tokens": null,
        "parallel_tool_calls": true,
        "keep_reasoning_items": true,
        "compaction": compaction::defaults(),
        "workdir": "/app",
        "bash_timeout_s": 120,
        "cache_keepalive_s": 240,
        "cache_keepalive_max": null,
        "tool_output_max_chars": 40000,
        "image_max_bytes": 4000000,
        "status_line": true,
        "max_turns": 1000,
        "max_cost_usd": null,
        "pricing_per_token": null,
        "context_window": null,
        "shell_environment_policy": null,
        "send_reasoning": "auto",
        "request_extra": null,
        "accounts": null,
        "retry_budget_s": null,
        "request_max_retries": 4,
        "stream_max_retries": 5,
        "unbounded_connection_retries": true,
        "stream_idle_timeout_ms": 300000,
        "_doc": {
            "model": "logical model name sent to the API (the proxy at api_base maps it to deployments)",
            "api_base": "OpenAI-compatible Responses API base URL including the version; POST {api_base}/responses",
            "provider": "openai-responses | anthropic | openai-chat: the API, and the native format of transcript.json",
            "api_key_env": "environment variable holding the API key; unset = no key (e.g. behind a proxy)",
            "auth": "auto | chatgpt | api_key | google | none: auto uses the ChatGPT sign-in (`freehand login`) when \
                there is one, otherwise the API key from api_key_env, otherwise no Authorization header; google sends \
                an access token from the Google Cloud sign-in (Vertex AI)",
            "stream": "stream responses as server-sent events; always on with a ChatGPT sign-in, which requires it",
            "prompt_cache_key": "send the session ID as prompt_cache_key and as the session_id header, so the provider \
                routes every turn of the session to the same prompt cache",
            "reasoning_effort": "low | medium | high: reasoning effort of every model call",
            "reasoning_summary": "auto | concise | detailed: ask for reasoning summaries to show the person; null = \
                none",
            "service_tier": "openai-responses: processing tier sent unchanged, e.g. priority; null = omit the field",
            "progress_updates": "progress instructions and bounded silence reminders; interactive sessions default to \
                true",
            "max_output_tokens": "cap on output tokens per model call; null = no cap",
            "parallel_tool_calls": "whether the model may emit several tool calls in one turn (they run in order)",
            "keep_reasoning_items": "keep encrypted reasoning items in the transcript (continuity of reasoning across \
                turns)",
            "workdir": "cwd of bash and the base for relative paths",
            "bash_timeout_s": "default seconds before a bash command is killed (bash may pass timeout_s per call)",
            "cache_keepalive_s": "anthropic: while a command runs, refresh the prompt cache this many seconds after \
                the last request began, so that a wait longer than the cache's five-minute lifetime does not make the \
                next call write the whole context again; null or 0 = never",
            "cache_keepalive_max": "most refreshes during one command; null = as many as cost less than writing the \
                context again at the model's prices",
            "tool_output_max_chars": "a tool result longer than this is truncated in the middle in the transcript; the \
                full text is saved under log/outputs/",
            "image_max_bytes": "largest image file attached from the person's message (pasted, dropped or named)",
            "status_line": "append a one-line status (turn, context size, tokens, cost, elapsed) after every turn",
            "max_turns": "maximum loop iterations per run or user message; null = unlimited",
            "max_cost_usd": "the loop stops when the accumulated cost exceeds this; null = unlimited",
            "pricing_per_token": "USD per token used for the cost shown to you: input, cached_input, output and \
                optionally cache_write (default: the input rate); null = the built-in price of the model (a gateway \
                prefix such as gw- is ignored), or no cost shown when the model is unknown",
            "context_window": "the model's context window in tokens, shown to you in the status line; null = not shown",
            "shell_environment_policy": "Subprocess env filter: inherit (all|core|none), ignore_default_excludes, \
                exclude, include_only, set",
            "send_reasoning": "openai-chat: auto | true | false: send earlier reasoning back where the model expects \
                it",
            "request_extra": "openai-chat: extra request fields for the service, e.g. {\"reasoning\": {\"effort\": \
                \"high\"}}",
            "retry_budget_s": "optional cap on accumulated retry waits per model call, excluding request time; null = \
                use retry counts and keep waiting for a lost network",
            "request_max_retries": "HTTP request retries (0-100, default 4)",
            "stream_max_retries": "stream reconnection retries per transport (0-100, default 5)",
            "unbounded_connection_retries": "keep waiting for failed remote connections until cancelled",
            "stream_idle_timeout_ms": "milliseconds without response data before reconnecting (default 300000)",
            "accounts": "gateway prefix -> one account behind it, e.g. {\"gw-\": \"team-a\"}: gw-gpt-6-astra is \
                requested as gw/gpt-6-astra@team-a (LiteLLM deployment names); null = the gateway picks"
        }
    });
    v.as_object().cloned().unwrap()
}

/// The one tool, bash. Its description names the account commands run as (root in most task containers).
pub fn tool_specs(user: &str) -> Vec<Value> {
    #[cfg(unix)]
    let description = format!(
        "Run a bash command (bash -lc) as {user} in the workdir from config.json. Returns combined stdout+stderr \
        and the exit code; the process group is killed after timeout_s seconds (default from config.json). For a job \
        that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
    );
    #[cfg(windows)]
    let description = format!(
        "Run a command using {} as {user} in the workdir from config.json. Returns combined stdout+stderr and the \
        exit code. The process tree is killed after timeout_s seconds (default from config.json). Background \
        processes are stopped when the shell exits.",
        crate::shell::description()
    );
    vec![json!({
        "type": "function",
        "name": "bash",
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "seconds before the command is killed"},
                "description": {
                    "type": "string",
                    "description": "Required: a clear, concise description of what this command does, in active voice \
                        and in the \
    person's language. Never use words like 'complex' or 'risk'; just describe what it does. Use plain words, not \
    internal \
    reasoning. Do not echo the command's text, flags or file paths: the person often reads this description without \
    seeing \
    the command. For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, or \
    similarly \
    concise in the person's language): ls → 'List files in current directory'; git status → 'Show working tree \
    status'; \
    npm install → 'Install package dependencies'. For commands harder to parse at a glance (pipes, obscure flags, \
    etc.), add \
    enough context to clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files \
    recursively'; \
    git reset --hard origin/main → 'Discard all local changes and match remote main'; curl -s url | jq '.data[]' → \
    'Fetch \
    JSON from URL and extract data array elements'."
                }
            },
            "required": ["command", "description"],
            "additionalProperties": false
        }
    })]
}

/// Why a tool call cannot run as given, or None. Streamed tool inputs can arrive truncated or mistyped.
pub fn invalid_arguments(name: &str, args: &Value) -> Option<String> {
    let Some(obj) = args.as_object() else {
        return Some(format!("{name}: arguments must be a JSON object; nothing was run"));
    };
    if name == "bash" && !obj.get("command").map(Value::is_string).unwrap_or(false) {
        let received: String = pyjson::dumps(args).chars().take(500).collect();
        return Some(format!("{name}: missing or invalid argument(s) command; nothing was run. Received: {received}"));
    }
    if name == "bash" {
        if let Some(t) = obj.get("timeout_s").filter(|t| !t.is_null()) {
            let ok = t.is_number()
                || t.as_str()
                    .map(|s| !s.trim().is_empty() && s.trim().chars().all(|c| c.is_ascii_digit()))
                    .unwrap_or(false);
            if !ok {
                return Some("bash: timeout_s must be a number of seconds; nothing was run".into());
            }
        }
    }
    None
}

/// Cut the middle out of a long tool result; the full text stays in `full_path`.
pub fn truncate_middle(text: &str, limit: usize, full_path: Option<&str>) -> String {
    let n = text.chars().count();
    if limit == 0 || n <= limit {
        return text.to_string();
    }
    let head = limit / 2;
    let tail = limit - head;
    let removed = n - head - tail;
    let wher = full_path.map(|p| format!("; full output: {p}")).unwrap_or_default();
    let h: String = text.chars().take(head).collect();
    let t: String = text.chars().skip(n - tail).collect();
    format!("{h}\n…[{removed} chars truncated{wher}]…\n{t}")
}

/// `f"{n:,}"`.
pub fn thousands(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

/// The message inside a service's error body: {"error": {"message"}} (OpenAI, Anthropic, most gateways), a list of
/// those (Google), {"message"} or {"detail"}; an HTML page by its title; anything else as it came, cut short.
pub fn error_detail(body: &str) -> String {
    let text = body.trim();
    let mut data: Option<Value> = serde_json::from_str(text).ok();
    if let Some(Value::Array(a)) = &data {
        data = a.first().cloned();
    }
    if let Some(Value::Object(d)) = &data {
        let inner = d.get("error").cloned().unwrap_or(Value::Object(d.clone()));
        match &inner {
            Value::String(s) => return innermost(s),
            Value::Object(i) => {
                for key in ["message", "detail", "error_description"] {
                    if let Some(s) = i.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                        return innermost(s);
                    }
                }
            }
            _ => {}
        }
        if let Some(s) = d.get("detail").and_then(Value::as_str) {
            return innermost(s);
        }
    }
    static TITLE: OnceLock<Regex> = OnceLock::new();
    if let Some(c) = regex(&TITLE, r"(?is)<title>(.*?)</title>").captures(text) {
        return util::clip(c[1].trim(), 200);
    }
    static TAG: OnceLock<Regex> = OnceLock::new();
    static WS: OnceLock<Regex> = OnceLock::new();
    let stripped = regex(&TAG, r"<[^>]+>").replace_all(text, " ");
    let flat = regex(&WS, r"\s+").replace_all(&stripped, " ").trim().to_string();
    if flat.is_empty() {
        "no details".into()
    } else {
        util::clip(&flat, 400)
    }
}

/// A gateway puts the service's whole error body inside its own message; the service's message says what is wrong.
fn innermost(message: &str) -> String {
    if let Some(start) = message.find('{') {
        let mut it = serde_json::Deserializer::from_str(&message[start..]).into_iter::<Value>();
        if let Some(Ok(inner)) = it.next() {
            if inner.is_object() || inner.is_array() {
                let deeper = error_detail(&pyjson::dumps(&inner));
                if deeper != "no details" && !deeper.starts_with('{') {
                    return deeper;
                }
            }
        }
    }
    static WS: OnceLock<Regex> = OnceLock::new();
    util::clip(regex(&WS, r"\s+").replace_all(message, " ").trim(), 400)
}

/// Some gateways report image validation as an HTTP 200 stream with an unknown error code.
pub fn image_input_error(body: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    regex(
        &R,
        concat!(
            r"(?i)input_image image_url normalization error|\binvalid_image(?:_[a-z]+)?\b|\binvalid image\b|",
            r"\bimage data\b.*\b(?:invalid|valid image|decode)\b",
        ),
    )
    .is_match(body)
}

/// A connection refused by an address on this machine (localhost, 127.x, ::1): nothing listens there.
pub fn refused_here(err: &NetError, api_base: &str) -> bool {
    let host = providers::host_of(api_base);
    let host = host.trim_matches(|c| c == '[' || c == ']');
    matches!(err, NetError::Refused(_)) && (["localhost", "::1", "0.0.0.0"].contains(&host) || host.starts_with("127."))
}

pub fn retry_delay(attempt: u32) -> f64 {
    RETRY_DELAY_S * 2f64.powi(attempt.min(32) as i32) * rand::thread_rng().gen_range(0.9..1.1)
}

/// An API call that failed for good. `status` 0: no answer at all (the connection, not the service).
#[derive(Debug, Clone)]
pub struct ModelError {
    pub status: u16,
    pub body: String,
    pub code: Option<String>,
    pub retried_s: f64,
}

impl ModelError {
    pub fn new(status: u16, body: impl Into<String>) -> Self {
        let body = body.into();
        let code = auth::error_code(&body);
        ModelError { status, body, code, retried_s: 0.0 }
    }

    pub fn rejects_transcript_edit(&self) -> bool {
        if self.status == 400 {
            return true;
        }
        let message = error_detail(&self.body);
        if self.status == 422 {
            // Only content-schema diagnostics identify the edited history, not tool definitions or model settings.
            static A: OnceLock<Regex> = OnceLock::new();
            static B: OnceLock<Regex> = OnceLock::new();
            return regex(&A, r"(?i)\b(?:messages|input)(?:\[\d+\]|\.\d+)(?:\.content)?(?:\s|:|$)").is_match(&message)
                && regex(&B, r"(?i)\b(?:missing field|invalid type|unknown variant|unknown field)\b")
                    .is_match(&message);
        }
        // A gateway can accept the HTTP request and reject its tool history inside the stream.
        if self.status != 200 || !matches!(self.code.as_deref(), Some("validation_error" | "invalid_request_error")) {
            return false;
        }
        message.to_lowercase().contains("no tool call found for function call output") || unpaired().is_match(&message)
    }

    pub fn overflow(&self) -> bool {
        compaction::overflow(self.status, self.code.as_deref(), &self.body)
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.status != 0 {
            write!(f, "HTTP {}: {}", self.status, util::clip(&self.body, 2000))
        } else {
            write!(f, "{}", util::clip(&self.body, 2000))
        }
    }
}

/// Why a model call ended without a response.
#[derive(Debug)]
pub enum CallFail {
    Model(ModelError),
    NeedLogin(String),
    Cancelled,
}

/// Why a turn could not run.
#[derive(Debug)]
pub enum TurnError {
    /// The person stopped the turn.
    Cancelled,
    /// Another Freehand process is running a turn in this session directory.
    SessionBusy(String),
    Io(String),
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TurnError::Cancelled => write!(f, "cancelled"),
            TurnError::SessionBusy(m) | TurnError::Io(m) => write!(f, "{m}"),
        }
    }
}

impl From<std::io::Error> for TurnError {
    fn from(e: std::io::Error) -> Self {
        TurnError::Io(e.to_string())
    }
}

#[derive(Debug)]
pub struct Cancelled;

impl From<Cancelled> for TurnError {
    fn from(_: Cancelled) -> Self {
        TurnError::Cancelled
    }
}

impl From<Cancelled> for CallFail {
    fn from(_: Cancelled) -> Self {
        CallFail::Cancelled
    }
}

/// The parts of an agent another thread may touch: the cancel flag and the queue of messages typed during a turn.
#[derive(Default)]
pub struct Shared {
    pub cancel: Arc<AtomicBool>,
    inbox: Mutex<Vec<(String, Vec<Value>)>>,
}

impl Shared {
    /// Stop the running turn: the model call is abandoned, the running command is killed.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Keep a whole message for the next call.
    pub fn queue_message(&self, text: &str, images: Vec<Value>) {
        self.inbox.lock().unwrap().push((text.to_string(), images));
    }

    /// Take back the latest matching message.
    pub fn unqueue(&self, text: &str) -> bool {
        let mut inbox = self.inbox.lock().unwrap();
        if let Some(i) = inbox.iter().rposition(|(t, _)| t == text) {
            inbox.remove(i);
            true
        } else {
            false
        }
    }

    pub fn take_pending(&self) -> Vec<(String, Vec<Value>)> {
        std::mem::take(&mut *self.inbox.lock().unwrap())
    }
}

pub type Observer = Box<dyn FnMut(&str, &Value) + Send>;

/// The summary request of compaction: its own items, prompt, tools and settings over the agent's transports.
struct SummaryInput {
    cfg: Map<String, Value>,
    items: Vec<Value>,
}

enum Last {
    Model(ModelError),
    Text(String),
}

enum SendErr {
    Call(CallError),
    Final(ModelError),
}

pub struct Agent {
    pub h: PathBuf,
    pub log_dir: PathBuf,
    pub state_dir: PathBuf,
    pub out_dir: PathBuf,
    pub cfg: Map<String, Value>,
    pub prompt: String,
    pub items: Vec<Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    /// An edited transcript has not yet been accepted by the API.
    pub edited_pending: bool,
    /// The estimated context after an edit, until a request reports usage.
    pub context_est: Option<i64>,
    /// Harness notes queued for the next turn.
    pub notes: Vec<String>,
    /// `start()` has read the session's transcript and metadata: only then is there state of this session to save.
    pub state_loaded: bool,
    pub meta: Map<String, Value>,
    pub shared: Arc<Shared>,
    pub trace: Trace,
    pub request_ends: Vec<usize>,
    pub observer: Option<Observer>,
    pub log_to_stderr: bool,
    /// How the person signs in again where they are (the interface: /login).
    pub login_hint: String,
    pub user: String,
    pub provider: Arc<dyn Provider>,
    req: Option<i64>,
    summary: String,
    pending_summaries: Vec<String>,
    compacting: bool,
    summary_input: Option<SummaryInput>,
    response_started: bool,
    retry_waited: f64,
    no_stream_options: bool,
    cache: PromptCache,
}

/// What a command's wait ended with.
enum Waited {
    Exited(ExitStatus),
    TimedOut(ExitStatus),
    Cancelled,
}

/// How long a service keeps a prompt cache that is not read.
const CACHE_LIFETIME: Duration = Duration::from_secs(300);

/// The usage a refresh reports, or the HTTP status of its failure (None: no answer).
type Refreshed = Result<Value, Option<u16>>;

/// The prompt-cache refreshes of one command: when the next is due, and when another would no longer save money.
struct Refresher {
    interval: Duration,
    /// What one refresh costs.
    read_cost: f64,
    /// The session's cost at which the refreshes have used up what they save.
    stop_at: f64,
    budget: Option<f64>,
    left: i64,
    /// The refresh under way: its stop flag, and where its result comes.
    running: Option<(Arc<AtomicBool>, Receiver<Refreshed>)>,
}

impl Refresher {
    /// Whether to refresh now, `age` after the cached request began and with `cost` spent so far. Once the answer is
    /// no for another reason than the time, it stays no.
    fn due(&mut self, age: Duration, cost: f64) -> bool {
        if self.left <= 0 || age < self.interval {
            return false;
        }
        let after = cost + self.read_cost;
        if after >= self.stop_at || self.budget.is_some_and(|b| after > b) || age >= CACHE_LIFETIME {
            // the last: already expired, so refreshing would buy another write
            self.left = 0;
            return false;
        }
        self.left -= 1;
        true
    }
}

/// What a call's usage adds to the session's totals.
struct Charge {
    input: i64,
    cached: i64,
    written: i64,
    output: i64,
    reasoning: i64,
    /// None when the model's price is not known.
    cost: Option<f64>,
}

impl Charge {
    fn cost_json(&self) -> Value {
        self.cost.map_or(Value::Null, |c| float(round(c, 6)))
    }
}

fn ival(m: &Map<String, Value>, k: &str) -> i64 {
    m.get(k).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))).unwrap_or(0)
}

fn fval(m: &Map<String, Value>, k: &str) -> f64 {
    m.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

/// Whether the ChatGPT sign-in signs this config's calls. Only OpenAI's own address gets it, and not when the config
/// names a key of its own: a gateway or a local server must never be sent the person's ChatGPT token.
pub fn plan_signs(cfg: &Map<String, Value>) -> bool {
    if cfg.get("provider").and_then(Value::as_str).unwrap_or(providers::RESPONSES) != providers::RESPONSES {
        return false;
    }
    let mode = cfg.get("auth").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or("auto");
    if mode != "auto" {
        return mode == "chatgpt";
    }
    let (default_base, default_env) = providers::defaults(providers::RESPONSES);
    let base = cfg.get("api_base").and_then(Value::as_str).filter(|b| !b.is_empty()).unwrap_or(default_base);
    if base.trim_end_matches('/') != default_base.trim_end_matches('/') {
        return false;
    }
    if let Some(env) = cfg.get("api_key_env").and_then(Value::as_str).filter(|e| !e.is_empty()) {
        if env != default_env && providers::api_key(env).is_some() {
            return false;
        }
    }
    auth::Store::default().has_login()
}

struct CallHooks<'a> {
    trace: &'a mut Trace,
    observer: &'a mut Option<Observer>,
    req: &'a mut Option<i64>,
    summary: &'a mut String,
    pending: &'a mut Vec<String>,
    started: &'a mut bool,
    compacting: bool,
    turn: i64,
    cancel: Arc<AtomicBool>,
    idle: Duration,
}

impl Hooks for CallHooks<'_> {
    fn sending(&mut self, body: &Map<String, Value>, key: &str, cache_points: &[usize]) {
        *self.req = Some(self.trace.request(body, key, self.turn, cache_points));
    }

    fn on_stream(&mut self, kind: &str, data: &Value) -> Result<(), CallError> {
        if self.cancel.load(Ordering::SeqCst) {
            return Err(CallError::Cancelled);
        }
        if self.compacting {
            return Ok(());
        }
        if kind == "response.reasoning_summary_text.delta" {
            self.summary.push_str(data.get("delta").and_then(Value::as_str).unwrap_or(""));
        } else if kind == "response.reasoning_summary_part.done" && !self.summary.is_empty() {
            let mut f = Map::new();
            f.insert("text".into(), json!(self.summary));
            self.trace.note(*self.req, "summary", f);
            // A failed attempt's thoughts must not reappear after reloading the conversation.
            self.pending.push(util::clip(self.summary, 20000));
            self.summary.clear();
        }
        if let Some(obs) = self.observer.as_mut() {
            obs("stream", &json!({"event": kind, "data": data}));
        }
        Ok(())
    }

    fn started(&mut self) {
        *self.started = true;
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    fn idle_timeout(&self) -> Duration {
        self.idle
    }
}

impl Agent {
    pub fn new(root: &Path) -> std::io::Result<Agent> {
        let log_dir = root.join("log");
        let state_dir = root.join(".state");
        let out_dir = log_dir.join("outputs");
        for d in [&log_dir, &state_dir, &out_dir] {
            std::fs::create_dir_all(d)?;
        }
        let user =
            std::env::var("USER").or_else(|_| std::env::var("LOGNAME")).unwrap_or_else(|_| "the current user".into());
        let meta = obj(json!({
            "turn": 0, "t0": float(util::now()), "status": "running", "finish_summary": null, "model_calls": 0,
            "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": 0.0, "last_context_tokens": 0, "model_latency_s": 0.0, "throttle_waits": 0,
                "throttle_wait_s": 0.0,
            "tool_calls": 0, "bash_calls": 0, "patches": 0, "images": 0, "restarts": 0, "crashes": 0,
            "transcript_edits": 0, "config_reloads": 0, "prompt_reloads": 0, "src_hash": "", "transcript_sha": "",
            "version": VERSION, "cost_known": true, "session_id": uuid::Uuid::new_v4().simple().to_string(),
                "auth": null,
        }));
        Ok(Agent {
            h: root.to_path_buf(),
            log_dir,
            state_dir,
            out_dir,
            cfg: default_config(),
            prompt: String::new(),
            items: vec![],
            transcript_sha: String::new(),
            saved_len: 0,
            saved_bytes: 0,
            edited_pending: false,
            context_est: None,
            notes: vec![],
            state_loaded: false,
            meta,
            shared: Arc::new(Shared::default()),
            trace: Trace::new(&trace_dir(root)),
            request_ends: vec![],
            observer: None,
            log_to_stderr: true,
            login_hint: "`freehand login`".into(),
            user,
            provider: providers::get(None).expect("the default provider"),
            req: None,
            summary: String::new(),
            pending_summaries: vec![],
            compacting: false,
            summary_input: None,
            response_started: false,
            retry_waited: 0.0,
            no_stream_options: false,
            cache: PromptCache::default(),
        })
    }

    pub fn tools(&self) -> Vec<Value> {
        tool_specs(&self.user)
    }

    pub fn model(&self) -> String {
        self.cfg.get("model").and_then(Value::as_str).unwrap_or("").to_string()
    }

    fn cfg_str(&self, k: &str) -> String {
        self.cfg.get(k).and_then(Value::as_str).unwrap_or("").to_string()
    }

    // ---- files ------------------------------------------------------------------------------------------------- //

    pub fn log(&mut self, msg: &str) {
        let line = format!("{} {msg}", util::strftime_local("%H:%M:%S"));
        let _ = util::append_line(&self.log_dir.join("harness.log"), &line);
        if self.log_to_stderr {
            eprintln!("{line}");
        }
        self.observe("log", json!({"message": msg}));
    }

    pub fn observe(&mut self, kind: &str, data: Value) {
        if let Some(obs) = self.observer.as_mut() {
            obs(kind, &data);
        }
    }

    pub fn journal(&self, kind: &str, fields: Value) {
        let mut rec = Map::new();
        rec.insert("ts".into(), float(round(util::now(), 3)));
        rec.insert("turn".into(), json!(ival(&self.meta, "turn")));
        rec.insert("kind".into(), json!(kind));
        if let Value::Object(f) = fields {
            rec.extend(f);
        }
        let _ = util::append_line(
            &self.log_dir.join("journal.jsonl"),
            &pyjson::to_string(&Value::Object(rec), pyjson::UNICODE),
        );
    }

    fn check_cancel(&self) -> Result<(), Cancelled> {
        if self.shared.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    fn sleep(&self, seconds: f64) -> Result<(), Cancelled> {
        let end = Instant::now() + Duration::from_secs_f64(seconds.max(0.0));
        loop {
            self.check_cancel()?;
            let now = Instant::now();
            if now >= end {
                return Ok(());
            }
            std::thread::sleep((end - now).min(Duration::from_millis(50)));
        }
    }

    pub fn reset_cancel(&self) {
        self.shared.cancel.store(false, Ordering::SeqCst);
    }

    pub fn load_config(&mut self) {
        let p = self.h.join("config.json");
        let raw = match std::fs::read(&p) {
            Ok(r) => r,
            Err(_) => {
                let d = Value::Object(default_config());
                util::write_json(&p, &d).unwrap_or_default()
            }
        };
        let parsed: Result<Map<String, Value>, String> = (|| {
            let data: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
            let data = data.as_object().cloned().ok_or("config.json must be a JSON object")?;
            compaction::validate(data.get("compaction"))?;
            if let Some(p) = data.get("progress_updates") {
                if !p.is_boolean() {
                    return Err("progress_updates must be true or false".into());
                }
            }
            Ok(data)
        })();
        match parsed {
            Ok(data) => {
                let names_a_key = truthy(data.get("api_key_env"));
                let mut cfg = default_config();
                cfg.extend(data);
                if !names_a_key {
                    // Not the default OPENAI_API_KEY for a config that names none: key_env decides, by the address.
                    cfg.insert("api_key_env".into(), Value::Null);
                }
                self.cfg = cfg;
            }
            Err(e) => self
                .notes
                .push(format!("[harness] config.json is not valid JSON ({e}); the previous settings stay in effect.")),
        }
    }

    pub fn load_prompt(&mut self) {
        let p = self.h.join("prompt.md");
        let raw = std::fs::read_to_string(&p).unwrap_or_else(|_| {
            let d = "You are a coding agent.\n".to_string();
            let _ = std::fs::write(&p, &d);
            d
        });
        // The prompt names the transcript by its real path, and an image in the words of the transcript's API format.
        self.prompt = raw
            .replace("{transcript_path}", &self.h.join("transcript.json").to_string_lossy())
            .replace("{image_part}", self.provider.image_part());
        if self.cfg.get("progress_updates") == Some(&json!(true)) {
            self.prompt.push_str(progress::PROMPT);
        }
    }

    /// Between turns: move the session to another API. transcript.json is converted to that API's format, earlier
    /// reasoning is left out (it only verifies for the model that wrote it), and the model is told.
    pub fn switch_api(&mut self, model: &str, provider: &str, settings: Map<String, Value>) -> Result<(), String> {
        self.load_transcript_if_edited("between turns");
        let old = self.provider.name();
        let frozen = self.frozen_images();
        let items = providers::convert::convert(frozen.as_deref().unwrap_or(&self.items), old, provider)
            .ok_or_else(|| format!("a session cannot move from {old} to {provider}; start a new one with /new"))?;
        let new_provider = providers::get(Some(provider))?;
        let (before, previous) = (self.items.len(), self.model());
        self.items = items;
        self.cfg.insert("model".into(), json!(model));
        self.cfg.insert("provider".into(), json!(provider));
        self.cfg.extend(settings);
        self.provider = new_provider;
        self.load_prompt();
        self.request_ends.clear();
        self.cache = PromptCache::default();
        self.edited_pending = false;
        if before > 0 {
            self.notes.push(format!(
                "[harness] the person switched the model from {previous} to {model}. {} was converted to the {} API \
                    format; \
earlier reasoning could not be carried over.",
                self.h.join("transcript.json").display(),
                providers::format_name(provider)
            ));
            self.journal(
                "api_switch",
                json!({"model": model, "before": old, "after": provider, "items_before": before,
                                              "items_after": self.items.len()}),
            );
            let _ = self.save_transcript(true);
            self.save_meta();
        }
        Ok(())
    }

    /// A harness note to the model, where the API takes one.
    pub fn append_note(&mut self, text: &str) {
        let model = self.model();
        self.provider.add_note(&mut self.items, &model, text);
    }

    pub fn flush_notes(&mut self) {
        if !self.notes.is_empty() {
            let text = self.notes.join("\n");
            self.notes.clear();
            self.append_note(&text);
        }
    }

    /// Give tool calls left without a result (a crash mid-turn) an error result, so the next request is valid.
    pub fn repair_tool_pairs(&mut self) -> usize {
        let added = self.provider.pair_calls(&mut self.items, NO_RESULT);
        if added > 0 {
            self.notes.push(format!(
                "[harness] {added} tool call(s) had no result because the agent process stopped before they returned; \
each got an error result. Re-run them if still needed."
            ));
            self.journal("tool_result_repair", json!({"added": added}));
            let _ = self.save_transcript(true);
            self.save_meta();
        }
        added
    }

    /// A response that a safety classifier stopped ends the turn: none of it is kept or run, and it is not retried.
    pub fn handle_refusal(&mut self, resp: &Value) -> Option<String> {
        let mut details = resp.get("refusal").filter(|v| !v.is_null()).cloned();
        let output = resp.get("output").and_then(Value::as_array).cloned().unwrap_or_default();
        if details.is_none() {
            let refused = output.iter().any(|item| {
                item.get("type").and_then(Value::as_str) == Some("message")
                    && item
                        .get("content")
                        .and_then(Value::as_array)
                        .map(|c| c.iter().any(|p| p.get("type").and_then(Value::as_str) == Some("refusal")))
                        .unwrap_or(false)
            });
            if refused {
                details = Some(json!({"type": "refusal"}));
            }
        }
        let details = details?;
        let category = details.get("category").and_then(Value::as_str).map(str::to_string);
        self.journal("refusal", json!({"details": details, "discarded_blocks": output.len()}));
        let mut f = Map::new();
        f.insert("category".into(), category.clone().map(Value::from).unwrap_or(Value::Null));
        f.insert("discarded_blocks".into(), json!(output.len()));
        self.trace.note(self.req, "refusal", f);
        let model = self.model();
        self.log(&format!("classifier refusal [{}] on {model}: stopped", category.as_deref().unwrap_or("unknown")));
        Some(format!(
            "the model's safety classifier declined this turn{}; nothing from that response was kept or run",
            category.map(|c| format!(" ({c})")).unwrap_or_default()
        ))
    }

    /// The transcript with its local images copied into the session, or None when there is nothing to copy.
    fn frozen_images(&self) -> Option<Vec<Value>> {
        // A start that failed on an unknown provider leaves another API's transcript here: keep its image format.
        let named = self.cfg.get("provider").and_then(Value::as_str).unwrap_or(providers::RESPONSES);
        if named != self.provider.name() {
            return None;
        }
        imagefiles::capture(&self.items, named, &self.cfg, &self.h)
    }

    pub fn save_transcript(&mut self, good: bool) -> std::io::Result<()> {
        if let Some(items) = self.frozen_images() {
            self.items = items;
        }
        self.meta.insert("transcript_edit_pending".into(), json!(self.edited_pending));
        let raw = util::write_json(&self.h.join("transcript.json"), &json!({"items": self.items}))?;
        self.saved_bytes = raw.len();
        self.transcript_sha = sha_hex(&raw);
        self.saved_len = self.items.len();
        self.meta.insert("transcript_sha".into(), json!(self.transcript_sha));
        // An edited transcript becomes "last good" only once the API has accepted it; a crashed turn never does.
        if good && !self.edited_pending {
            std::fs::copy(self.h.join("transcript.json"), self.state_dir.join("transcript.last_good.json"))?;
        }
        Ok(())
    }

    /// Adopt an edited transcript.json. Items appended since the file was written (this turn's output and tool
    /// results, when the edit happened mid-turn through bash) are kept after the edited items.
    pub fn load_transcript_if_edited(&mut self, when: &str) {
        let raw = match std::fs::read(self.h.join("transcript.json")) {
            Ok(r) => r,
            Err(_) => return,
        };
        let digest = sha_hex(&raw);
        if digest == self.transcript_sha {
            return;
        }
        let tail: Vec<Value> = self.items.get(self.saved_len..).map(<[Value]>::to_vec).unwrap_or_default();
        let parsed: Result<Vec<Value>, String> = (|| {
            let data: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
            let items = match data {
                Value::Object(m) => m.get("items").cloned().ok_or("'items'")?,
                other => other,
            };
            match items {
                Value::Array(a) if a.iter().all(Value::is_object) => Ok(a),
                _ => Err("expected {\"items\": [ {...}, ... ]}".into()),
            }
        })();
        let items = match parsed {
            Ok(i) => i,
            Err(e) => {
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({e}); the previous transcript is \
                        used."
                ));
                self.transcript_sha = digest;
                return;
            }
        };
        let before = self.saved_len.min(self.items.len());
        let old: Vec<Value> = self.items[..before].to_vec();
        let turn = ival(&self.meta, "turn");
        self.trace.edit(turn, when, &old, &items);
        let n_items = items.len();
        self.items = items.clone();
        self.items.extend(tail.iter().cloned());
        self.transcript_sha = digest;
        self.edited_pending = true;
        let edits = ival(&self.meta, "transcript_edits") + 1;
        self.meta.insert("transcript_edits".into(), json!(edits));
        let kept = if tail.is_empty() {
            String::new()
        } else {
            format!("; the {} items of the current turn were appended after them", tail.len())
        };
        self.notes.push(format!("[harness] loaded your edited transcript.json ({before} -> {n_items} items{kept})."));
        let t0 = self.context_est.unwrap_or_else(|| ival(&self.meta, "last_context_tokens"));
        let (t1, i0, i1) = images::estimate_tokens(t0, &Value::Array(old.clone()), &Value::Array(items.clone()));
        self.context_est = t1;
        let viewed = if when != "between turns" {
            images::viewed_images(&Value::Array(old), &Value::Array(items))
        } else {
            None
        };
        let t0v = if t0 != 0 { json!(t0) } else { Value::Null };
        self.journal(
            "transcript_edit",
            json!({"when": when, "items_before": before, "items_after": n_items, "tail": tail.len(),
            "bytes_before": self.saved_bytes, "bytes_after": raw.len(), "tokens_before": t0v, "tokens_after_est": t1,
            "images_before": i0, "images_after": i1, "viewed": viewed}),
        );
        self.observe(
            "transcript_edit",
            json!({"when": when, "before": before, "after": n_items,
            "bytes_before": self.saved_bytes,
            "bytes_after": raw.len(), "tokens_before": t0v, "tokens_after_est": t1, "images_before": i0,
                "images_after": i1,
            "viewed": viewed}),
        );
    }

    /// Between turns: take up what another Freehand process did with this session since this one last saved it.
    pub fn sync(&mut self) -> bool {
        let disk = util::read_json(&self.state_dir.join("meta.json")).ok();
        let theirs =
            disk.as_ref().and_then(|d| d.get("transcript_sha")).and_then(Value::as_str).unwrap_or("").to_string();
        if theirs.is_empty() || theirs == self.transcript_sha {
            return false;
        }
        match std::fs::read(self.h.join("transcript.json")) {
            Ok(raw) if sha_hex(&raw) == theirs => {}
            _ => return false,
        }
        if self.load_state().is_err() {
            return false;
        }
        self.context_est = None;
        true
    }

    pub fn save_meta(&mut self) {
        let t0 = fval(&self.meta, "t0");
        self.meta.insert("elapsed_s".into(), float(round(util::now() - t0, 1)));
        let _ = util::write_json(&self.state_dir.join("meta.json"), &Value::Object(self.meta.clone()));
    }

    /// Resume after a restart. Returns true when a previous state existed. Metadata that cannot be read, or a broken
    /// transcript without a good copy, is an error: starting afresh would write over the session.
    pub fn load_state(&mut self) -> Result<bool, String> {
        let path = self.state_dir.join("meta.json");
        let meta = match util::read_json(&path) {
            Ok(Value::Object(m)) if !m.is_empty() => m,
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("cannot read {}: {e}", path.display()));
            }
            _ => return Ok(false),
        };
        self.meta.extend(meta);
        self.edited_pending = truthy(self.meta.get("transcript_edit_pending"));
        let p = self.h.join("transcript.json");
        if let Ok(raw) = std::fs::read(&p) {
            let items = serde_json::from_slice::<Value>(&raw)
                .ok()
                .and_then(|d| d.get("items").and_then(Value::as_array).cloned());
            match items {
                Some(items) => {
                    self.items = items;
                    self.transcript_sha = sha_hex(&raw);
                }
                None => {
                    let path = self.state_dir.join("transcript.last_good.json");
                    let good = util::read_json(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                    self.items = good
                        .get("items")
                        .and_then(Value::as_array)
                        .cloned()
                        .ok_or_else(|| format!("transcript.json and {} hold no transcript", path.display()))?;
                    self.transcript_sha = String::new();
                }
            }
            self.saved_len = self.items.len();
        }
        Ok(true)
    }

    // ---- model ------------------------------------------------------------------------------------------------- //

    /// The secret for the next call and which credential it is: "chatgpt", "google", "api_key" or "none".
    pub fn credentials(&self, force_refresh: bool) -> Result<(Option<String>, &'static str), AuthError> {
        let cfg = self.summary_input.as_ref().map(|s| &s.cfg).unwrap_or(&self.cfg);
        let mode = cfg.get("auth").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or("auto");
        if mode == "google" {
            return auth::google_token(force_refresh).map(|t| (Some(t), "google"));
        }
        if plan_signs(cfg) {
            return auth::Store::default().access_token(force_refresh).map(|t| (Some(t), "chatgpt"));
        }
        if mode == "auto" || mode == "api_key" {
            let env = providers::key_env(cfg, self.provider.name());
            if let Some(key) = env.and_then(|e| providers::api_key(&e)) {
                return Ok((Some(key), "api_key"));
            }
        }
        Ok((None, "none"))
    }

    fn retry_limit(&self, key: &str) -> u32 {
        let v = self
            .cfg
            .get(key)
            .filter(|v| !v.is_null())
            .or_else(|| default_config().get(key).cloned().as_ref().map(|_| &Value::Null));
        let n =
            v.and_then(Value::as_i64).unwrap_or_else(|| default_config().get(key).and_then(Value::as_i64).unwrap_or(0));
        n.clamp(0, 100) as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn backoff(
        &mut self,
        wait: f64,
        reason: &str,
        attempt: u32,
        status: Option<u16>,
        detail: &str,
        layer: &str,
        max_retries: Option<u32>,
    ) -> Result<bool, Cancelled> {
        // An explicitly configured budget remains an additional cap on waits, not a request deadline.
        if let Some(budget) = self.cfg.get("retry_budget_s").and_then(Value::as_f64) {
            if self.retry_waited + wait > budget {
                return Ok(false);
            }
        }
        self.log(&format!(
            "model call failed ({reason}); retrying in {}s ({layer} retry {})",
            fmt_g(wait),
            attempt + 1
        ));
        self.observe(
            "retry",
            json!({"reason": reason, "status": status, "wait_s": wait, "attempt": attempt + 1,
            "detail": util::clip(detail, 2000), "layer": layer, "max_retries": max_retries,
            "retry_at": util::now() + wait, "waiting_for_network": layer == "connection"}),
        );
        self.sleep(wait)?;
        self.retry_waited += wait;
        if let Some(s) = status {
            if s == 429 || s >= 500 {
                let n = ival(&self.meta, "throttle_waits") + 1;
                self.meta.insert("throttle_waits".into(), json!(n));
                let w = fval(&self.meta, "throttle_wait_s") + wait;
                self.meta.insert("throttle_wait_s".into(), float(w));
            }
        }
        Ok(true)
    }

    fn outcome(&mut self, ok: bool, fields: Map<String, Value>) {
        if let Some(n) = self.req {
            self.trace.response(n, ok, fields);
        }
    }

    fn idle_timeout(&self) -> Duration {
        let ms = self.cfg.get("stream_idle_timeout_ms").and_then(Value::as_f64).unwrap_or(300000.0);
        Duration::from_secs_f64((ms / 1000.0).max(0.001))
    }

    fn send_once(&mut self, token: Option<&str>, kind: &str) -> Result<Value, CallError> {
        let t1 = Instant::now();
        self.req = None;
        self.summary.clear();
        self.pending_summaries.clear();
        self.response_started = false;
        let idle = self.idle_timeout();
        let tools = if self.summary_input.is_some() { vec![] } else { self.tools() };
        let provider = self.provider.clone();
        let session_id = self.meta.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
        let home = self.h.clone();
        let turn = ival(&self.meta, "turn");
        let mut summary_ends: Vec<usize> = vec![];
        let result = {
            let Agent {
                cfg,
                prompt,
                items,
                trace,
                observer,
                req,
                summary,
                pending_summaries,
                response_started,
                request_ends,
                no_stream_options,
                cache,
                summary_input,
                compacting,
                shared,
                ..
            } = self;
            let mut hooks = CallHooks {
                trace,
                observer,
                req,
                summary,
                pending: pending_summaries,
                started: response_started,
                compacting: *compacting,
                turn,
                cancel: shared.cancel.clone(),
                idle,
            };
            let mut request = match summary_input {
                Some(s) => Request {
                    cfg: &s.cfg,
                    prompt: compaction::SYSTEM,
                    items: &s.items,
                    tools: &tools,
                    session_id: &session_id,
                    home: &home,
                    request_ends: &mut summary_ends,
                    no_stream_options,
                    cache,
                },
                None => Request {
                    cfg,
                    prompt,
                    items,
                    tools: &tools,
                    session_id: &session_id,
                    home: &home,
                    request_ends,
                    no_stream_options,
                    cache,
                },
            };
            provider.send(&mut request, token, kind, &mut hooks)
        };
        let latency = round(t1.elapsed().as_secs_f64(), 3);
        match result {
            Err(e) => {
                let mut f = Map::new();
                f.insert("latency_s".into(), float(latency));
                let (etype, status, body) = match &e {
                    CallError::Http { status, body, .. } => ("HTTPStatusError", json!(status), body.clone()),
                    CallError::StreamFailure { body, .. } => ("StreamFailure", Value::Null, body.clone()),
                    CallError::StreamInterrupted(m) => ("StreamInterrupted", Value::Null, m.clone()),
                    CallError::Net(n) => ("ConnectionError", Value::Null, n.message().to_string()),
                    CallError::Json(m) => ("JSONDecodeError", Value::Null, m.clone()),
                    CallError::Cancelled => ("Cancelled", Value::Null, String::new()),
                };
                f.insert("error_type".into(), json!(etype));
                f.insert("status".into(), status);
                f.insert("code".into(), auth::error_code(&body).map(Value::from).unwrap_or(Value::Null));
                f.insert("error".into(), json!(body));
                self.outcome(false, f);
                Err(e)
            }
            Ok(mut out) => {
                let secs = t1.elapsed().as_secs_f64();
                out["_latency_s"] = float(secs);
                let mut f = Map::new();
                f.insert("latency_s".into(), float(round(secs, 3)));
                f.insert("status".into(), out.get("status").cloned().unwrap_or(Value::Null));
                f.insert("output".into(), out.get("output").cloned().unwrap_or(Value::Null));
                f.insert("usage".into(), out.get("usage").cloned().unwrap_or(Value::Null));
                for k in ["incomplete_details", "refusal", "stop_reason"] {
                    if truthy(out.get(k)) {
                        f.insert(k.into(), out[k].clone());
                    }
                }
                self.outcome(true, f);
                for s in std::mem::take(&mut self.pending_summaries) {
                    self.journal("reasoning", json!({"text": s}));
                }
                Ok(out)
            }
        }
    }

    fn send_request(&mut self, token: Option<&str>, kind: &str) -> Result<Value, SendErr> {
        let limit = self.retry_limit("request_max_retries");
        let api_base = self.cfg_str("api_base");
        let mut attempt = 0;
        loop {
            if self.check_cancel().is_err() {
                return Err(SendErr::Call(CallError::Cancelled));
            }
            match self.send_once(token, kind) {
                Ok(r) => return Ok(r),
                Err(CallError::Http { status, body, retry_after }) => {
                    let err = ModelError::new(status, body.clone());
                    // Some servers report an overflow as a 5xx; resending cannot make it fit.
                    if status < 500 || non_retryable(err.code.as_deref()) || err.overflow() || attempt == limit {
                        return Err(SendErr::Call(CallError::Http { status, body, retry_after }));
                    }
                    let wait = retry_after.unwrap_or_else(|| retry_delay(attempt));
                    match self.backoff(
                        wait,
                        &format!("HTTP {status}"),
                        attempt,
                        Some(status),
                        &error_detail(&body),
                        "request",
                        Some(limit),
                    ) {
                        Err(Cancelled) => return Err(SendErr::Call(CallError::Cancelled)),
                        Ok(false) => return Err(SendErr::Final(self.gave_up(Last::Model(err), false))),
                        Ok(true) => {}
                    }
                }
                Err(CallError::Net(n)) => {
                    if self.check_cancel().is_err() {
                        return Err(SendErr::Call(CallError::Cancelled));
                    }
                    if let NetError::Tls { cert: true, .. } = n {
                        return Err(SendErr::Final(ModelError::new(0, n.describe())));
                    }
                    let local = refused_here(&n, &api_base);
                    if local && attempt + 1 >= LOCAL_REFUSED_TRIES {
                        return Err(SendErr::Final(self.gave_up(Last::Text(n.describe()), true)));
                    }
                    if attempt == limit {
                        return Err(SendErr::Call(CallError::Net(n)));
                    }
                    let max = if local { limit.min(2) } else { limit };
                    match self.backoff(retry_delay(attempt), &n.describe(), attempt, None, "", "request", Some(max)) {
                        Err(Cancelled) => return Err(SendErr::Call(CallError::Cancelled)),
                        Ok(false) => return Err(SendErr::Final(self.gave_up(Last::Text(n.describe()), false))),
                        Ok(true) => {}
                    }
                }
                Err(other) => return Err(SendErr::Call(other)),
            }
            attempt += 1;
        }
    }

    fn gave_up(&mut self, last: Last, local: bool) -> ModelError {
        let waited = format!("after retrying for {:.0}s", self.retry_waited);
        let mut err = match last {
            Last::Model(m) => ModelError::new(m.status, m.body),
            _ if local => {
                let base = self.cfg_str("api_base");
                let wher = url::Url::parse(&base)
                    .ok()
                    .map(|u| {
                        format!(
                            "{}{}",
                            u.host_str().unwrap_or(""),
                            u.port().map(|p| format!(":{p}")).unwrap_or_default()
                        )
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or(base);
                ModelError::new(
                    0,
                    format!(
                    "nothing is listening at {wher} (the connection was refused). That address is on this machine: \
                        start \
the server there (a gateway such as LiteLLM, or Ollama), or point api_base at the right port. Not retried for longer, \
because waiting does not start a server"),
                )
            }
            Last::Text(t) => ModelError::new(0, t),
        };
        err.retried_s = self.retry_waited;
        self.log(&format!("model call failed {waited}: {err}"));
        err
    }

    /// A failed model call in words the person can act on: who answered, what it means, the service's own message,
    /// and what to do; the raw body stays in the call trace.
    pub fn failure_text(&self, exc: &ModelError) -> String {
        let host = url::Url::parse(&self.cfg_str("api_base"))
            .ok()
            .and_then(|u| u.host_str().map(str::to_string))
            .unwrap_or("the service".into());
        let mut detail = if exc.status != 0 { error_detail(&exc.body) } else { exc.body.clone() };
        static LINK: OnceLock<Regex> = OnceLock::new();
        if !(detail.ends_with('.')
            || detail.ends_with('!')
            || detail.ends_with('?')
            || regex(&LINK, r"https?://\S+$").is_match(&detail))
        {
            detail.push('.');
        }
        let chatgpt = self.meta.get("auth").and_then(Value::as_str) == Some("chatgpt");
        let env = providers::key_env(&self.cfg, self.provider.name());
        let retried = if exc.retried_s > 0.0 {
            format!(", still after retrying for {:.0}s", exc.retried_s)
        } else {
            String::new()
        };
        let s = exc.status;
        match s {
            0 => format!("No answer from {host}{retried}: {detail}"),
            401 => {
                let fix = match env {
                    _ if chatgpt => format!("Run {} to sign in again.", self.login_hint),
                    Some(env) => format!("Check the key in ${env}, or save a new one with {}.", self.login_hint),
                    // nothing was sent to refuse: the provider's own key stays with the provider's own address
                    None => {
                        return format!(
                            "{host} asked for an API key and none was sent (HTTP 401): {detail} Name the variable that \
                             holds the key for this address with --api-key-env (or \"api_key_env\" in config.json)."
                        )
                    }
                };
                format!(
                    "{host} did not accept the {} (HTTP 401): {detail} {fix}",
                    if chatgpt {
                        "ChatGPT \
                    sign-in"
                    } else {
                        "API key"
                    }
                )
            }
            _ if s == 402 || exc.code.as_deref() == Some("insufficient_quota") => {
                format!("{host} says the account has no credit or quota left (HTTP {s}): {detail}")
            }
            403 => format!("{host} refused the request (HTTP 403): {detail}"),
            404 => format!(
                "{host} does not know the model {} or the address (HTTP 404): {detail} Pick another model with /model, \
                    or check api_base.",
                self.model()
            ),
            413 => format!("The request is too large for {host} (HTTP 413): {detail}"),
            429 => format!("{host} is limiting requests from this account (HTTP 429){retried}: {detail}"),
            _ if s >= 500 => format!("{host} is failing (HTTP {s}){retried}: {detail}"),
            200 => format!("{host} sent a reply that could not be read{retried}: {detail}"),
            _ => format!("{host} answered HTTP {s}: {detail}"),
        }
    }

    pub fn call_model(&mut self) -> Result<Value, CallFail> {
        let (mut force_refresh, mut refreshed) = (false, false);
        let (mut unreadable, mut retries, mut connection_retries) = (0u32, 0u32, 0u32);
        let limit = self.retry_limit("stream_max_retries");
        self.retry_waited = 0.0;
        let mut last: Last;
        let api_base = self.cfg_str("api_base");
        loop {
            self.check_cancel()?;
            let (mut retry_after, mut status, mut detail): (Option<f64>, Option<u16>, String) =
                (None, None, String::new());
            let (token, kind) = match self.credentials(force_refresh) {
                Ok(c) => c,
                Err(AuthError::NeedLogin(m)) => return Err(CallFail::NeedLogin(m)),
                Err(AuthError::Temporary(m)) => {
                    self.check_cancel()?;
                    if retries >= limit
                        || !self.backoff(
                            retry_delay(retries),
                            &format!("sign-in refresh: {m}"),
                            retries,
                            None,
                            "",
                            "stream",
                            Some(limit),
                        )?
                    {
                        return Err(CallFail::Model(self.gave_up(Last::Text(m), false)));
                    }
                    retries += 1;
                    continue;
                }
            };
            force_refresh = false;
            self.meta.insert("auth".into(), json!(kind));
            let reason: String;
            match self.send_request(token.as_deref(), kind) {
                Ok(r) => return Ok(r),
                Err(SendErr::Final(m)) => return Err(CallFail::Model(m)),
                Err(SendErr::Call(CallError::Cancelled)) => return Err(CallFail::Cancelled),
                Err(SendErr::Call(CallError::Json(e))) => {
                    self.check_cancel()?;
                    unreadable += 1;
                    let m = ModelError::new(200, format!("the API returned a response that could not be parsed ({e})"));
                    if unreadable > 1 {
                        return Err(CallFail::Model(m));
                    }
                    last = Last::Model(m);
                    reason = "the response could not be read".into();
                    status = Some(200);
                }
                Err(SendErr::Call(CallError::Http { status: s, body, retry_after: ra })) => {
                    self.check_cancel()?;
                    let m = ModelError::new(s, body.clone());
                    if s == 401 && (kind == "chatgpt" || kind == "google") && !refreshed {
                        refreshed = true;
                        force_refresh = true;
                        continue;
                    }
                    if non_retryable(m.code.as_deref()) {
                        return Err(CallFail::Model(m));
                    }
                    // HTTP 5xx has already used its request retries. Only server advice permits another batch.
                    let rate_limit = matches!(m.code.as_deref(), Some("rate_limit_exceeded" | "rate_limit_error"));
                    if !(s == 408 || s == 409 || (s == 429 && rate_limit) || ((s == 429 || s >= 500) && ra.is_some())) {
                        return Err(CallFail::Model(self.gave_up(Last::Model(m), false)));
                    }
                    last = Last::Model(m);
                    retry_after = ra;
                    status = Some(s);
                    reason = format!("HTTP {s}");
                    detail = error_detail(&body);
                }
                Err(SendErr::Call(CallError::StreamFailure { code, body, retry_after: ra })) => {
                    self.check_cancel()?;
                    let st = if code.as_deref() == Some(USAGE_LIMIT_CODE) { 429 } else { 200 };
                    let m = ModelError::new(st, body.clone());
                    if non_retryable(code.as_deref())
                        || image_input_error(&body)
                        || m.overflow()
                        || (self.edited_pending && m.rejects_transcript_edit())
                    {
                        return Err(CallFail::Model(m));
                    }
                    retry_after = ra;
                    if matches!(code.as_deref(), Some("server_overloaded" | "policy_capacity_unavailable"))
                        && ra.is_none()
                    {
                        return Err(CallFail::Model(m));
                    }
                    status = Some(st);
                    reason = format!("the stream failed ({})", code.as_deref().unwrap_or("None"));
                    detail = error_detail(&body);
                    last = Last::Model(m);
                }
                Err(SendErr::Call(CallError::StreamInterrupted(msg))) => {
                    self.check_cancel()?;
                    reason = "the connection was cut before the reply was finished".into();
                    last = Last::Text(reason.clone());
                    detail = msg;
                }
                Err(SendErr::Call(CallError::Net(n))) => {
                    self.check_cancel()?;
                    reason = n.describe();
                    last = Last::Text(reason.clone());
                    if refused_here(&n, &api_base) {
                        return Err(CallFail::Model(self.gave_up(last, true)));
                    }
                    // Timeouts have a bounded stream budget; a lost network can recover without a new user turn.
                    if n.connection_failure()
                        && self.cfg.get("unbounded_connection_retries").map(|v| truthy(Some(v))).unwrap_or(true)
                    {
                        let wait = (CONNECTION_RETRY_DELAY_S * 2f64.powi(connection_retries.min(4) as i32)).min(60.0);
                        if !self.backoff(wait, &reason, connection_retries, None, &reason, "connection", None)? {
                            break;
                        }
                        connection_retries += 1;
                        continue;
                    }
                }
            }
            self.check_cancel()?;
            if retries >= limit {
                break;
            }
            let wait = retry_after.unwrap_or_else(|| retry_delay(retries));
            if !self.backoff(wait, &reason, retries, status, &detail, "stream", Some(limit))? {
                break;
            }
            retries += 1;
        }
        Err(CallFail::Model(self.gave_up(last, false)))
    }

    /// The price per token of a request with `input` tokens, or None when the model's price is not known.
    fn rates(&self, input: i64) -> Option<Value> {
        let model = self.model();
        let pr = self
            .cfg
            .get("pricing_per_token")
            .filter(|p| truthy(Some(p)))
            .cloned()
            .or_else(|| pricing::lookup(&base_model(&model)).cloned())
            .or_else(|| pricing::cached_pricing(&model))?;
        let above = pr.get("long_above").and_then(Value::as_i64).filter(|a| *a != 0).unwrap_or(LONG_CONTEXT_ABOVE);
        Some(if truthy(pr.get("long")) && input > above { pr["long"].clone() } else { pr })
    }

    /// Add a call's usage to the session's totals.
    fn charge(&mut self, u: &Value) -> Charge {
        let int = |v: Option<&Value>| v.and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64))).unwrap_or(0);
        let input = int(u.get("input_tokens"));
        let cached = int(u.get("input_tokens_details").and_then(|d| d.get("cached_tokens")));
        let written = int(u.get("input_tokens_details").and_then(|d| d.get("cache_write_tokens")));
        let output = int(u.get("output_tokens"));
        let reasoning = int(u.get("output_tokens_details").and_then(|d| d.get("reasoning_tokens")));
        let cost = match self.rates(input) {
            Some(rate) => {
                let r = |k: &str| rate.get(k).and_then(Value::as_f64).unwrap_or(0.0);
                let plain = (input - cached - written).max(0); // neither read from nor written to the cache
                let write_rate = rate.get("cache_write").and_then(Value::as_f64).unwrap_or_else(|| r("input"));
                Some(
                    plain as f64 * r("input")
                        + cached as f64 * r("cached_input")
                        + written as f64 * write_rate
                        + output as f64 * r("output"),
                )
            }
            None => u.get("cost_usd").and_then(Value::as_f64),
        };
        let m = &mut self.meta;
        if cost.is_none() {
            m.insert("cost_known".into(), json!(false));
        }
        for (k, n) in [
            ("input_tokens", input),
            ("cached_tokens", cached),
            ("cache_write_tokens", written),
            ("output_tokens", output),
            ("reasoning_tokens", reasoning),
        ] {
            let v = ival(m, k) + n;
            m.insert(k.into(), json!(v));
        }
        let total = round(fval(m, "cost_usd") + cost.unwrap_or(0.0), 6);
        m.insert("cost_usd".into(), float(total));
        Charge { input, cached, written, output, reasoning, cost }
    }

    pub fn account(&mut self, resp: &Value) {
        let priced = self.model();
        let c = self.charge(resp.get("usage").unwrap_or(&Value::Null));
        let m = &mut self.meta;
        let calls = ival(m, "model_calls") + 1;
        m.insert("model_calls".into(), json!(calls));
        m.insert("last_context_tokens".into(), json!(c.input));
        let latency = resp.get("_latency_s").and_then(Value::as_f64).unwrap_or(0.0);
        let lat = round(fval(m, "model_latency_s") + latency, 1);
        m.insert("model_latency_s".into(), float(lat));
        self.context_est = None;
        let mut rec = obj(json!({"request": self.req, "model": resp.get("model").cloned().unwrap_or(Value::Null),
                "request_model": priced}));
        if self.compacting {
            rec.insert("purpose".into(), json!("compaction"));
        }
        rec.extend(obj(json!({"status": resp.get("status").cloned().unwrap_or(Value::Null), "input_tokens": c.input,
            "cached_tokens": c.cached, "cache_write_tokens": c.written, "output_tokens": c.output,
            "reasoning_tokens": c.reasoning, "cost_usd": c.cost_json(),
            "latency_s": float(round(latency, 1)),
                "incomplete": resp.get("incomplete_details").cloned().unwrap_or(Value::Null)})));
        self.journal("model_call", Value::Object(rec));
    }

    /// Count a refresh of the prompt cache. It is paid for, but it is no model call and leaves the context as it was.
    fn account_keepalive(&mut self, usage: &Value) {
        let c = self.charge(usage);
        // Even a partial rewrite can cost more than many reads. Don't pay for another one.
        let held = self.cache.last.as_ref().map_or(0, |l| l.tokens);
        let hit = c.cached >= held && c.written == 0 && c.output == 0;
        if !hit {
            self.cache.last = None;
        }
        let n = ival(&self.meta, "cache_keepalives") + 1;
        self.meta.insert("cache_keepalives".into(), json!(n));
        let spent = round(fval(&self.meta, "cache_keepalive_cost_usd") + c.cost.unwrap_or(0.0), 6);
        self.meta.insert("cache_keepalive_cost_usd".into(), float(spent));
        self.journal(
            "cache_keepalive",
            json!({"ok": true, "hit": hit, "input_tokens": c.input, "cached_tokens": c.cached,
                "cache_write_tokens": c.written, "output_tokens": c.output, "cost_usd": c.cost_json()}),
        );
    }

    fn compaction_event(&mut self, kind: &str, fields: Value) {
        self.journal(kind, fields.clone());
        self.observe(kind, fields);
    }

    fn request_fingerprint(&self) -> String {
        compaction::request_fingerprint(&json!(self.model()), self.provider.name(), &self.prompt, &self.tools())
    }

    pub fn context_tokens(&self) -> i64 {
        compaction::context_tokens(&self.meta, &self.items, &self.prompt, &self.tools(), self.request_fingerprint())
    }

    /// Replace the older history with a summary: opt-in, and a last resort while it is off. Returns whether the
    /// transcript was compacted.
    pub fn compact_context(&mut self, force: bool) -> Result<bool, Cancelled> {
        let mut opts = compaction::settings(&self.cfg);
        let enabled = truthy(opts.get("enabled"));
        let before = self.context_tokens();
        if !enabled {
            // Off, compaction is still a last resort at the window's edge: a turn that overflows is lost anyway, and a
            // model that keeps its own context short never gets there. The person's start point is for opting in.
            opts.insert("threshold_tokens".into(), Value::Null);
        }
        let limit = compaction::threshold(&self.cfg, &opts);
        if !force && limit.map(|l| before <= l).unwrap_or(true) {
            return Ok(false);
        }
        let keep = opts.get("keep_recent_tokens").and_then(Value::as_i64).unwrap_or(20000);
        let Some(prepared) = compaction::prepare(&self.items, keep) else { return Ok(false) };
        self.check_cancel()?;
        let original = self.items.clone();
        let original_cfg = self.cfg.clone();
        let (last_context, context_est) = (self.meta.get("last_context_tokens").cloned(), self.context_est);
        let original_sha = self.transcript_sha.clone();
        let reason = match (force, enabled) {
            (true, _) => "overflow",
            (false, true) => "threshold",
            (false, false) => "fallback",
        };
        self.observe("compaction_start", json!({"tokens_before": before, "reason": reason}));
        let mut tasks = vec![(prepared.history.clone(), prepared.previous.clone(), false)];
        if !prepared.prefix.is_empty() {
            tasks.push((prepared.prefix.clone(), String::new(), true));
        }
        self.compacting = true;
        let result: Result<String, String> = (|| {
            let mut parts = vec![];
            for (messages, previous, split) in tasks {
                if messages.is_empty() && previous.is_empty() {
                    continue;
                }
                let content = compaction::prompt(&messages, self.provider.name(), &previous, split);
                let items = vec![self.provider.user(&[json!({"type": "input_text", "text": content})])];
                let mut cap =
                    original_cfg.get("max_output_tokens").and_then(Value::as_i64).filter(|n| *n != 0).unwrap_or(16384);
                if let Some(window) = original_cfg.get("context_window").and_then(Value::as_i64).filter(|w| *w != 0) {
                    cap = cap.min(
                        window
                            - compaction::estimate(&Value::Array(items.clone()))
                            - compaction::estimate(&json!(compaction::SYSTEM))
                            - 1024,
                    );
                }
                if cap < 256 {
                    return Err("not enough context space to generate a summary".into());
                }
                let mut extra =
                    original_cfg.get("request_extra").and_then(Value::as_object).cloned().unwrap_or_default();
                for key in [
                    "tools",
                    "tool_choice",
                    "parallel_tool_calls",
                    "messages",
                    "input",
                    "system",
                    "instructions",
                    "max_tokens",
                    "max_completion_tokens",
                    "max_output_tokens",
                    "response_format",
                    "text",
                ] {
                    extra.remove(key);
                }
                let mut cfg = original_cfg.clone();
                cfg.insert("max_output_tokens".into(), json!(cap));
                cfg.insert("mid_turn_steering".into(), json!("off"));
                cfg.insert("parallel_tool_calls".into(), json!(true));
                cfg.insert("request_extra".into(), Value::Object(extra));
                self.summary_input = Some(SummaryInput { cfg, items });
                let resp = match self.call_model() {
                    Ok(r) => r,
                    Err(CallFail::Cancelled) => return Err("\u{0}cancelled".into()),
                    Err(CallFail::Model(m)) => return Err(self.failure_text(&m)),
                    Err(CallFail::NeedLogin(m)) => return Err(m),
                };
                self.account(&resp);
                self.meta.insert("last_context_tokens".into(), last_context.clone().unwrap_or(json!(0)));
                self.context_est = context_est;
                let (_, calls, reply) = self.provider.digest(&resp, false);
                let refused = truthy(resp.get("refusal"))
                    || resp.get("stop_reason").and_then(Value::as_str) == Some("refusal")
                    || resp
                        .get("output")
                        .and_then(Value::as_array)
                        .map(|o| {
                            o.iter().any(|it| {
                                it.get("content")
                                    .and_then(Value::as_array)
                                    .map(|c| c.iter().any(|p| p.get("type").and_then(Value::as_str) == Some("refusal")))
                                    .unwrap_or(false)
                            })
                        })
                        .unwrap_or(false);
                if resp.get("status").and_then(Value::as_str) != Some("completed")
                    || !calls.is_empty()
                    || reply.trim().is_empty()
                    || refused
                {
                    return Err("the summary was empty, incomplete, refused, or contained tool calls".into());
                }
                parts.push(format!(
                    "{}{}",
                    if split { "## Current Task (Early Messages)\n" } else { "" },
                    reply.trim()
                ));
            }
            Ok(parts.join("\n\n"))
        })();
        self.compacting = false;
        self.summary_input = None;
        self.meta.insert("last_context_tokens".into(), last_context.unwrap_or(json!(0)));
        self.context_est = context_est;
        self.save_meta();
        let summary = match result {
            Ok(s) => s,
            Err(e) if e == "\u{0}cancelled" => return Err(Cancelled),
            Err(e) => {
                // Keep the error out of model context; the person's original history remains authoritative.
                self.compaction_event("compaction_failed", json!({"error": e}));
                return Ok(false);
            }
        };
        self.check_cancel()?;
        let mut replacement = vec![self.provider.user(&[json!({"type": "input_text",
            "text": format!("{}{summary}{}", compaction::PREFIX, compaction::SUFFIX)})])];
        replacement.extend(prepared.kept.iter().cloned());
        if summary.is_empty()
            || compaction::estimate(&Value::Array(replacement.clone()))
                >= compaction::estimate(&Value::Array(original.clone()))
        {
            self.compaction_event("compaction_failed", json!({"error": "the summary would not reduce the context"}));
            return Ok(false);
        }
        // A concurrent transcript edit must win over the summary of the old version.
        self.load_transcript_if_edited("before the call");
        if self.transcript_sha != original_sha {
            self.compaction_event(
                "compaction_failed",
                json!({"error": "the transcript changed while summarizing; kept the edit"}),
            );
            return Ok(false);
        }
        let turn = ival(&self.meta, "turn");
        let archive =
            self.out_dir.join(format!("compaction-{turn:04}-{}.json", &uuid::Uuid::new_v4().simple().to_string()[..8]));
        let _ = util::write_json(&archive, &json!({"items": original}));
        self.trace.edit(turn, "compaction", &original, &replacement);
        let new_items = replacement.len();
        self.items = replacement;
        self.request_ends.clear();
        self.meta.remove("compaction_usage");
        self.context_est = Some(self.context_tokens());
        self.edited_pending = true;
        let _ = self.save_transcript(true);
        self.save_meta();
        self.compaction_event(
            "compaction",
            json!({"tokens_before": before, "estimated_tokens_after": self.context_est,
            "old_items": original.len(), "new_items": new_items, "archive": archive.to_string_lossy(),
                "reason": reason, "fallback": !enabled}),
        );
        Ok(true)
    }

    // ---- tools ------------------------------------------------------------------------------------------------- //

    pub fn out_path(&self, k: usize) -> PathBuf {
        self.out_dir.join(format!("t{:03}_c{k}.txt", ival(&self.meta, "turn")))
    }

    fn tool_bash(&mut self, args: &Value, k: usize) -> Result<String, TurnError> {
        let cmd = args.get("command").and_then(Value::as_str).unwrap_or("").to_string();
        let raw_timeout = args.get("timeout_s").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| {
            self.cfg.get("bash_timeout_s").filter(|v| truthy(Some(v))).cloned().unwrap_or(json!(120))
        });
        let parsed = match &raw_timeout {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        };
        let Some(t) = parsed.filter(|t| t.is_finite()) else {
            return Ok(format!(
                "bash: timeout_s must be a number of seconds, got {}; the command was not run",
                util::clip(&pyjson::dumps(&raw_timeout), 200)
            ));
        };
        let timeout = t.trunc() as i64;
        if !(1..=86400).contains(&timeout) {
            return Ok(format!(
                "bash: timeout_s must be between 1 and 86400 seconds, got {timeout}; the command was not run"
            ));
        }
        let cwd = {
            let w = self.cfg_str("workdir");
            if w.is_empty() {
                "/app".to_string()
            } else {
                w
            }
        };
        std::fs::create_dir_all(&cwd)?;
        let outfile = self.out_path(k);
        let env: BTreeMap<String, String> = std::env::vars().collect();
        let mut env = shellenv::filter_env(&env, self.cfg.get("shell_environment_policy"));
        env.insert("FREEHAND_SESSION".into(), self.h.to_string_lossy().into_owned());
        let t1 = Instant::now();
        #[cfg(unix)]
        let mut command = {
            let shell = util::which("bash").or_else(|| util::which("sh")).unwrap_or_else(|| PathBuf::from("bash"));
            let mut command = Command::new(shell);
            command.arg("-lc").arg(&cmd);
            command
        };
        #[cfg(windows)]
        let mut command = crate::shell::command(&cmd);
        let mut f = std::fs::File::create(&outfile)?;
        f.write_all(format!("$ {cmd}\n").as_bytes())?;
        f.flush()?;
        command.current_dir(&cwd).stdin(Stdio::null()).env_clear().envs(&env);
        let limit = Duration::from_secs(timeout as u64);
        #[cfg(unix)]
        let waited = {
            command.stdout(f.try_clone()?).stderr(f);
            // SAFETY: setsid is async-signal-safe and isolates the group from the person's Ctrl-C.
            unsafe {
                command.pre_exec(|| {
                    libc::setsid();
                    Ok(())
                });
            }
            let mut child = command.spawn()?;
            let group = child.id() as i32;
            self.wait_command(&mut child, limit, || {
                // SAFETY: signalling the process group this command leads.
                unsafe {
                    libc::killpg(group, libc::SIGKILL);
                }
            })?
        };
        #[cfg(windows)]
        let waited = windows::run(self, command, f, limit)?;
        let (status, killed) = match waited {
            Waited::Exited(status) => (status, false),
            Waited::TimedOut(status) => (status, true),
            Waited::Cancelled => return Err(TurnError::Cancelled), // the output is not shown to the model
        };
        #[cfg(unix)]
        let rc: i64 = status.code().map(i64::from).or_else(|| status.signal().map(|s| -(s as i64))).unwrap_or(-1);
        #[cfg(windows)]
        let rc = i64::from(status.code().unwrap_or(-1));
        let dur = t1.elapsed().as_secs_f64();
        let size = std::fs::metadata(&outfile)?.len();
        let mut raw = vec![];
        let mut fh = std::fs::File::open(&outfile)?;
        if size <= 4_000_000 {
            fh.read_to_end(&mut raw)?;
        } else {
            let mut head = vec![0u8; 2_000_000];
            fh.read_exact(&mut head)?;
            raw.extend(head);
            raw.extend(
                format!("\n…[{} bytes omitted here; full output: {}]…\n", size - 4_000_000, outfile.display())
                    .as_bytes(),
            );
            fh.seek(SeekFrom::Start(size - 2_000_000))?;
            fh.read_to_end(&mut raw)?;
        }
        let mut text = String::from_utf8_lossy(&raw).into_owned();
        let prefix = format!("$ {cmd}\n");
        if text.starts_with(&prefix) {
            text = text[prefix.len()..].to_string();
        }
        let n = ival(&self.meta, "bash_calls") + 1;
        self.meta.insert("bash_calls".into(), json!(n));
        self.journal(
            "tool_result",
            json!({"tool": "bash", "exit_code": rc, "killed": killed, "duration_s": float(round(dur, 1)),
            "chars": text.chars().count(), "output": outfile.to_string_lossy()}),
        );
        let limit =
            self.cfg.get("tool_output_max_chars").and_then(Value::as_u64).filter(|n| *n != 0).unwrap_or(40000) as usize;
        let shown = truncate_middle(&text, limit, Some(&outfile.to_string_lossy()));
        let tail =
            if killed { format!("[killed after {timeout}s timeout]") } else { format!("[exit {rc}, {dur:.1}s]") };
        Ok(if shown.trim().is_empty() { tail } else { format!("{}\n{tail}", shown.trim_end_matches('\n')) })
    }

    /// Wait for a command, keeping the prompt cache warm meanwhile. Cancel and timeout kill the whole tree.
    fn wait_command(&mut self, child: &mut Child, timeout: Duration, kill: impl FnOnce()) -> std::io::Result<Waited> {
        let deadline = Instant::now() + timeout;
        let mut refresher = self.refresher();
        let ended = loop {
            if let Some(status) = child.try_wait()? {
                break Waited::Exited(status);
            }
            if self.shared.is_cancelled() {
                kill();
                let _ = child.wait();
                break Waited::Cancelled;
            }
            if Instant::now() >= deadline {
                kill();
                break Waited::TimedOut(child.wait()?);
            }
            if let Some(r) = refresher.as_mut() {
                self.keep_cache_warm(r);
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        if let Some(mut r) = refresher {
            self.take_refresh(&mut r); // one that has just finished is paid for
            if let Some((stop, _)) = r.running {
                stop.store(true, Ordering::SeqCst);
                self.cache.last = None;
            }
        }
        Ok(ended)
    }

    /// The refreshes a command that starts now may make, or None when none can save money.
    fn refresher(&self) -> Option<Refresher> {
        let last = self.cache.last.as_ref()?;
        let interval = self.cfg.get("cache_keepalive_s").and_then(Value::as_f64)?;
        if !(interval > 0.0 && interval < CACHE_LIFETIME.as_secs_f64()) {
            return None;
        }
        let rates = self.rates(ival(&self.meta, "last_context_tokens"))?;
        let read = rates.get("cached_input").and_then(Value::as_f64).unwrap_or(0.0);
        let write = rates.get("cache_write").or_else(|| rates.get("input")).and_then(Value::as_f64).unwrap_or(0.0);
        if !(0.0 < read && read < write) {
            return None;
        }
        Some(Refresher {
            interval: Duration::from_secs_f64(interval),
            read_cost: last.tokens as f64 * read,
            // A refresh is only useful while its cost is less than the write it can save.
            stop_at: fval(&self.meta, "cost_usd") + last.tokens as f64 * (write - read),
            budget: self.cfg.get("max_cost_usd").and_then(Value::as_f64).filter(|b| *b != 0.0),
            left: self.cfg.get("cache_keepalive_max").and_then(Value::as_i64).unwrap_or(200),
            running: None,
        })
    }

    /// Take up the result of a refresh that has finished, and start the next one when it is due. Never waits: a
    /// stalled request must not delay killing the process.
    fn keep_cache_warm(&mut self, r: &mut Refresher) {
        self.take_refresh(r);
        let cost = fval(&self.meta, "cost_usd");
        let Some(last) = self.cache.last.as_mut().filter(|l| r.running.is_none() && r.due(l.started.elapsed(), cost))
        else {
            return;
        };
        last.started = Instant::now();
        let body = last.body.clone();
        let Ok((Some(token), _)) = self.credentials(false) else {
            return self.refreshed(Err(None));
        };
        let (provider, cfg, idle) = (self.provider.clone(), self.cfg.clone(), self.idle_timeout());
        let stop = Arc::new(AtomicBool::new(false));
        let (stopped, (tx, rx)) = (stop.clone(), mpsc::channel());
        let worker = std::thread::Builder::new().name("freehand-keepalive".into()).spawn(move || {
            // Not the provider's error body: it is not to be logged, and it must not fail the command.
            let usage = provider.keepalive(&cfg, &token, &body, idle, stopped).map_err(|e| match e {
                CallError::Http { status, .. } => Some(status),
                _ => None,
            });
            let _ = tx.send(usage);
        });
        match worker {
            Ok(_) => r.running = Some((stop, rx)),
            Err(e) => {
                self.cache.last = None;
                self.log(&format!("prompt cache keep-alive failed ({:?})", e.kind()));
            }
        }
    }

    fn take_refresh(&mut self, r: &mut Refresher) {
        let result = match r.running.as_ref().map(|(_, rx)| rx.try_recv()) {
            None | Some(Err(TryRecvError::Empty)) => return,
            Some(Err(TryRecvError::Disconnected)) => Err(None),
            Some(Ok(result)) => result,
        };
        r.running = None;
        self.refreshed(result);
    }

    fn refreshed(&mut self, result: Refreshed) {
        match result {
            Ok(usage) => self.account_keepalive(&usage),
            Err(status) => {
                self.cache.last = None;
                self.cache.off = matches!(status, Some(400 | 404 | 422));
                self.journal("cache_keepalive", json!({"ok": false, "status": status}));
            }
        }
    }

    /// Advisory lock per session directory so two processes (CLI and another interface) cannot corrupt one session.
    fn session_lock(&self) -> Result<FileLock, TurnError> {
        match FileLock::try_exclusive(&self.state_dir.join("session.lock"))? {
            #[cfg(windows)]
            Some(_) if self.h.join(".trashed-at").try_exists()? => {
                Err(TurnError::SessionBusy("session is being moved to trash".into()))
            }
            Some(l) => Ok(l),
            None => Err(TurnError::SessionBusy(format!(
                "session {} is already running in another Freehand process",
                self.h.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            ))),
        }
    }

    // ---- loop -------------------------------------------------------------------------------------------------- //

    pub fn status_line(&self) -> String {
        let m = &self.meta;
        let cost = if m.get("cost_known").map(|v| truthy(Some(v))).unwrap_or(true) {
            format!(" | ${:.2}", fval(m, "cost_usd"))
        } else {
            String::new()
        };
        let window = self
            .cfg
            .get("context_window")
            .and_then(Value::as_i64)
            .filter(|w| *w != 0)
            .map(|w| format!(" / {}", thousands(w)))
            .unwrap_or_default();
        format!(
            "[harness] turn {} | context {}{window} tokens | total in {} (cached {}) out {}{cost} | {:.1} min elapsed",
            ival(m, "turn"),
            thousands(ival(m, "last_context_tokens")),
            thousands(ival(m, "input_tokens")),
            thousands(ival(m, "cached_tokens")),
            thousands(ival(m, "output_tokens")),
            (util::now() - fval(m, "t0")) / 60.0
        )
    }

    pub fn finish(&mut self, status: &str, summary: &str) {
        self.meta.insert("status".into(), json!(status));
        self.meta.insert("finish_summary".into(), json!(summary));
        let _ = std::fs::write(self.log_dir.join("result.md"), format!("# {status}\n\n{summary}\n"));
        self.journal("finish", json!({"status": status, "summary": util::clip(summary, 2000)}));
        let _ = self.save_transcript(true);
        self.save_meta();
        let cost = if self.meta.get("cost_known").map(|v| truthy(Some(v))).unwrap_or(true) {
            format!("${:.2}", fval(&self.meta, "cost_usd"))
        } else {
            "cost unknown".into()
        };
        let turn = ival(&self.meta, "turn");
        self.log(&format!("finished: {status} after {turn} turns, {cost}"));
    }

    /// Load state, config and prompt. Returns whether an earlier run of this session was resumed.
    pub fn start(&mut self) -> Result<bool, String> {
        let resumed = self.load_state()?;
        self.state_loaded = true;
        self.load_config();
        let name = self.cfg.get("provider").and_then(Value::as_str).map(str::to_string);
        self.provider = providers::get(name.as_deref())?;
        self.load_prompt();
        self.meta.insert("src_hash".into(), json!(sha_hex(format!("freehand-rs {RUST_VERSION}").as_bytes())));
        if resumed {
            self.repair_tool_pairs();
        }
        Ok(resumed)
    }

    /// Headless: work on task.md until the model replies without a tool call or a stop condition is reached.
    pub fn run(&mut self) -> Result<i32, TurnError> {
        let _lock = self.session_lock()?;
        let resumed = self.start().map_err(TurnError::Io)?;
        if !resumed {
            let task = std::fs::read_to_string(self.h.join("task.md")).unwrap_or_else(|_| "No task given.".into());
            self.items = vec![self.provider.user(&[json!({"type": "input_text", "text": task})])];
            self.save_transcript(true)?;
            let msg = format!(
                "start: model={} effort={} api={}",
                self.model(),
                self.cfg_str("reasoning_effort"),
                self.cfg_str("api_base")
            );
            self.log(&msg);
        } else {
            let msg = format!("resumed at turn {} ({} items)", ival(&self.meta, "turn"), self.items.len());
            self.log(&msg);
        }
        let (status, summary) = self.run_turn(false)?;
        self.finish(&status, &summary);
        Ok(if status == "error" || status == "stopped_usage_limit" { 1 } else { 0 })
    }

    /// Interactive, between turns: something the person shares without asking for a turn (e.g. `!command`). Fails with
    /// SessionBusy while another Freehand process runs a turn of this session.
    pub fn add_user_context(&mut self, text: &str) -> Result<(), TurnError> {
        // Unlocked, this save could land inside another process's turn and replace what that turn had written.
        let _lock = self.session_lock()?;
        self.sync();
        self.load_transcript_if_edited("between turns");
        self.items.push(self.provider.user(&[json!({"type": "input_text", "text": text})]));
        self.journal("user", json!({"text": text, "context_only": true}));
        self.save_transcript(true)?;
        Ok(())
    }

    /// Interactive: add the person's message (and any images) and run one turn. Returns (status, summary or reply).
    /// A turn the person stops is tidied here, by `interrupted`, before the Cancelled goes on to the caller.
    pub fn submit(
        &mut self,
        text: &str,
        images: Vec<Value>,
        clear_cancel: bool,
    ) -> Result<(String, String), TurnError> {
        self.submit_with(text, images, clear_cancel, Agent::interrupted)
    }

    /// `submit` with a cleanup of the caller's own for a stopped turn.
    pub fn submit_with(
        &mut self,
        text: &str,
        images: Vec<Value>,
        clear_cancel: bool,
        on_cancel: impl FnOnce(&mut Agent),
    ) -> Result<(String, String), TurnError> {
        let _lock = self.session_lock()?;
        self.sync(); // first, so that a stop before the turn began tidies the session as it is
        let result = self.submitted_turn(text, images, clear_cancel);
        if matches!(result, Err(TurnError::Cancelled)) {
            // Saved while the lock is still held: once it is free another process may start a turn, and a save from
            // here after that would put this process's older transcript over that turn's.
            on_cancel(self);
        }
        result
    }

    fn submitted_turn(
        &mut self,
        text: &str,
        images: Vec<Value>,
        clear_cancel: bool,
    ) -> Result<(String, String), TurnError> {
        if clear_cancel {
            self.reset_cancel();
        }
        self.check_cancel()?;
        self.load_transcript_if_edited("between turns");
        self.flush_notes();
        let n_images = images.len();
        let mut parts = vec![json!({"type": "input_text", "text": text})];
        parts.extend(images);
        self.items.push(self.provider.user(&parts));
        self.journal("user", json!({"text": text, "images": n_images}));
        self.meta.insert("status".into(), json!("running"));
        self.save_transcript(true)?;
        let (status, summary) = self.run_turn(true)?;
        let ok = status == "replied" || status == "done";
        self.meta.insert("status".into(), json!(if ok { "idle".to_string() } else { status.clone() }));
        self.meta.insert("finish_summary".into(), if ok { Value::Null } else { json!(summary) });
        if status == "error" {
            self.journal("turn_end", json!({"status": status, "summary": summary}));
        }
        self.save_meta();
        Ok((status, summary))
    }

    /// The person stopped the turn. Close tool calls left without a result so the transcript stays valid. `submit`
    /// calls this itself, under the session lock; call it only for a turn that did not go through it.
    pub fn interrupted(&mut self) {
        for call_id in self.provider.open_calls(&self.items) {
            let r = self.provider.tool_result(&call_id, "[interrupted by the user before this finished]");
            self.items.push(r);
        }
        self.notes.push("[harness] the user interrupted your previous turn.".into());
        self.journal("interrupt", json!({}));
        self.meta.insert("status".into(), json!("idle"));
        self.reset_cancel();
        let _ = self.save_transcript(true);
        self.save_meta();
    }

    fn context_full(&self) -> String {
        let window = self
            .cfg
            .get("context_window")
            .and_then(Value::as_i64)
            .filter(|w| *w != 0)
            .map(|w| format!(" of {}", thousands(w)))
            .unwrap_or_default();
        format!(
            "the context no longer fits the model's window{window} tokens (last request: {} tokens before this turn)",
            thousands(ival(&self.meta, "last_context_tokens"))
        )
    }

    fn restore_last_good(&mut self) -> bool {
        match util::read_json(&self.state_dir.join("transcript.last_good.json")) {
            Ok(v) => match v.get("items").and_then(Value::as_array) {
                Some(items) => {
                    self.items = items.clone();
                    true
                }
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Call the model and run its tools until the turn ends; returns (status, summary). A turn ends when the model
    /// replies without a tool call (summary = the reply; status "done" headless, "replied" interactive) or a stop
    /// condition is reached.
    pub fn run_turn(&mut self, interactive: bool) -> Result<(String, String), TurnError> {
        let start_turn = ival(&self.meta, "turn");
        let mut empty_replies = 0;
        let mut progress = if self.cfg.get("progress_updates") == Some(&json!(true)) {
            Some(progress::Reminder::default())
        } else {
            None
        };
        let mut overflow_compacted = false;
        loop {
            let max_turns =
                self.cfg.get("max_turns").and_then(Value::as_i64).filter(|n| *n != 0).unwrap_or(1_000_000_000);
            if ival(&self.meta, "turn") - start_turn >= max_turns {
                return Ok((
                    "stopped_max_turns".into(),
                    format!("max_turns={} reached", pyjson::dumps(self.cfg.get("max_turns").unwrap_or(&Value::Null))),
                ));
            }
            let max_cost = self.cfg.get("max_cost_usd").and_then(Value::as_f64).filter(|c| *c != 0.0);
            if let Some(mc) = max_cost {
                if fval(&self.meta, "cost_usd") >= mc {
                    return Ok((
                        "stopped_max_cost".into(),
                        format!("max_cost_usd={} reached", pyjson::dumps(&self.cfg["max_cost_usd"])),
                    ));
                }
            }
            self.check_cancel()?;
            self.load_transcript_if_edited("before the call");
            // Older histories and offline edits may still refer to local files. Freeze them before the first send.
            if let Some(items) = self.frozen_images() {
                self.items = items;
                self.save_transcript(true)?;
            }
            self.flush_notes();
            for (text, images) in self.shared.take_pending() {
                let mut parts = vec![json!({"type": "input_text", "text": text})];
                parts.extend(images.iter().cloned());
                self.items.push(self.provider.user(&parts));
                self.journal("user", json!({"text": text, "queued": true, "images": images.len()}));
                self.observe("delivered", json!({"text": text, "images": images}));
            }
            let turn = ival(&self.meta, "turn") + 1;
            self.meta.insert("turn".into(), json!(turn));
            if !overflow_compacted {
                self.compact_context(false)?;
            }
            if let Some(mc) = max_cost {
                if fval(&self.meta, "cost_usd") >= mc {
                    return Ok((
                        "stopped_max_cost".into(),
                        format!("max_cost_usd={} reached", pyjson::dumps(&self.cfg["max_cost_usd"])),
                    ));
                }
            }
            if let Some(p) = progress.as_mut() {
                if let Some(note) = p.note() {
                    self.append_note(note);
                    self.journal("progress_reminder", json!({"count": p.sent}));
                    self.save_transcript(true)?;
                }
            }
            self.observe("model_call", json!({"turn": turn}));
            let checkpoint = if compaction::enabled(&self.cfg) {
                Some(compaction::usage_checkpoint(&self.items, self.request_fingerprint()))
            } else {
                None
            };
            let resp = match self.call_model() {
                Ok(r) => r,
                Err(CallFail::Cancelled) => return Err(TurnError::Cancelled),
                Err(CallFail::NeedLogin(m)) => return Ok(("error".into(), m)),
                Err(CallFail::Model(exc)) => {
                    static EFFORT: OnceLock<Regex> = OnceLock::new();
                    static IMG: OnceLock<Regex> = OnceLock::new();
                    static REASONING: OnceLock<Regex> = OnceLock::new();
                    static CONTEXT: OnceLock<Regex> = OnceLock::new();
                    // An effort validation error cannot be repaired by rewriting the conversation or dropping thinking.
                    if exc.status == 400 && regex(&EFFORT, r"(?i)\beffort\b|\breasoning_effort\b").is_match(&exc.body) {
                        return Ok(("error".into(), self.failure_text(&exc)));
                    }
                    if exc.overflow() {
                        if !overflow_compacted && self.compact_context(true)? {
                            overflow_compacted = true;
                            continue;
                        }
                        return Ok(("context_full".into(), self.context_full()));
                    }
                    if self.edited_pending
                        && exc.rejects_transcript_edit()
                        && self.state_dir.join("transcript.last_good.json").is_file()
                        && self.restore_last_good()
                    {
                        let reason = if exc.status == 400 || exc.status == 422 {
                            format!("HTTP {}", exc.status)
                        } else {
                            "stream validation".into()
                        };
                        let body = util::clip(&exc.body, 1500);
                        self.append_note(&format!(
                            "[harness] the API rejected your edited transcript ({reason}); the \
                            last accepted transcript was restored. Error: {body}"
                        ));
                        self.journal("transcript_revert", json!({"error": body}));
                        self.edited_pending = false;
                        self.save_transcript(true)?;
                        self.save_meta();
                        continue;
                    }
                    if exc.status == 400 && unpaired().is_match(&exc.body) && self.repair_tool_pairs() > 0 {
                        continue;
                    }
                    let image_rejected = ((exc.status == 400 || exc.status == 422)
                        && (regex(&IMG, r"(?i)\b(?:image|vision|multimodal)\b").is_match(&exc.body)
                            || image_input_error(&exc.body)))
                        || (exc.status == 200 && image_input_error(&exc.body));
                    if image_rejected && self.provider.strip_images(&mut self.items) > 0 {
                        // A rejected image part poisons every later request: drop the attachments and keep going.
                        let body = util::clip(&exc.body, 1000);
                        if exc.status == 400 || exc.status == 422 {
                            self.append_note(&format!(
                                "[harness] the API rejected an attached image (HTTP {}), so \
                                every image attached so far was removed from your transcript. Inspect such files with \
                                bash before viewing them. Error: {body}",
                                exc.status
                            ));
                        }
                        self.journal("image_strip", json!({"error": body}));
                        self.save_transcript(true)?;
                        self.save_meta();
                        continue;
                    }
                    if exc.status == 400
                        && regex(&REASONING, r"(?i)reasoning|encrypted|thinking|signature|thought").is_match(&exc.body)
                        && self.provider.strip_reasoning(&mut self.items) > 0
                    {
                        // Encrypted reasoning only verifies for the model that produced it, e.g. after /model.
                        let body = util::clip(&exc.body, 1000);
                        self.append_note(&format!(
                            "[harness] the API rejected earlier reasoning items (HTTP 400), so \
                            they were removed from your transcript. Error: {body}"
                        ));
                        self.journal("reasoning_strip", json!({"error": body}));
                        self.save_transcript(true)?;
                        self.save_meta();
                        continue;
                    }
                    if exc.code.as_deref() == Some(USAGE_LIMIT_CODE) {
                        return Ok((
                            "stopped_usage_limit".into(),
                            format!(
                            "Usage limit reached on your ChatGPT plan (or on Freehand's share of it). Manage usage: \
                                {}", auth::USAGE_URL),
                        ));
                    }
                    if exc.code.as_deref() == Some("context_length_exceeded")
                        || regex(
                            &CONTEXT,
                            concat!(
                                r"(?i)context (length|window)|maximum context|prompt is too long|",
                                r"input token count.*exceeds|",
                                r"exceeded the model's context size",
                            ),
                        )
                        .is_match(&exc.body)
                    {
                        return Ok(("context_full".into(), self.context_full()));
                    }
                    return Ok(("error".into(), self.failure_text(&exc)));
                }
            };
            self.edited_pending = false; // the API accepted what we sent
            self.account(&resp);
            overflow_compacted = false;
            if let Some(mut cp) = checkpoint {
                cp["tokens"] = json!(ival(&self.meta, "last_context_tokens"));
                self.meta.insert("compaction_usage".into(), cp);
            }
            if let Some(refused) = self.handle_refusal(&resp) {
                self.save_transcript(true)?;
                self.save_meta();
                return Ok(("stopped_refusal".into(), refused));
            }
            let keep = self.cfg.get("keep_reasoning_items").map(|v| truthy(Some(v))).unwrap_or(true);
            let (new_items, calls, reply) = self.provider.digest(&resp, keep);
            let incomplete = resp.get("status").and_then(Value::as_str) == Some("incomplete");
            if calls.is_empty() && reply.trim().is_empty() && !incomplete {
                // A completed request can still contain no answer. Retry without adding empty assistant turns.
                empty_replies += 1;
                self.items
                    .extend(new_items.into_iter().filter(|it| it.get("role").and_then(Value::as_str) == Some("user")));
                self.save_transcript(true)?;
                self.save_meta();
                if empty_replies >= 3 {
                    return Ok((
                        "error".into(),
                        "the model returned no assistant text or tool calls in 3 consecutive \
                        responses; no final answer was received"
                            .into(),
                    ));
                }
                self.log(&format!(
                    "model returned no assistant text or tool calls; retrying in {}s ({empty_replies}/2)",
                    fmt_g(RETRY_DELAY_S)
                ));
                self.observe(
                    "retry",
                    json!({"reason": "the model sent an empty reply", "status": null, "wait_s": RETRY_DELAY_S,
                    "attempt": empty_replies, "max_retries": 2, "layer": "empty"}),
                );
                self.sleep(RETRY_DELAY_S)?;
                continue;
            }
            empty_replies = 0;
            if let Some(p) = progress.as_mut() {
                p.observe(&reply);
            }
            self.items.extend(new_items);
            if incomplete {
                self.notes.push(format!(
                    "[harness] the model response was cut off: {}",
                    pyjson::dumps(resp.get("incomplete_details").unwrap_or(&Value::Null))
                ));
            }
            if !reply.is_empty() {
                self.journal("assistant", json!({"text": reply}));
            }
            if truthy(resp.get("input_transformations")) {
                self.journal("input_transformations", json!({"entries": resp["input_transformations"]}));
            }
            let n_calls = calls.len();
            for (k, call) in calls.into_iter().enumerate() {
                let k = k + 1;
                self.check_cancel()?;
                let Call { call_id, name, arguments, invalid } = call;
                let (args, mut result) =
                    match serde_json::from_str::<Value>(if arguments.is_empty() { "{}" } else { &arguments }) {
                        Err(e) => (json!({}), Some(format!("{name}: arguments are not valid JSON ({e})"))),
                        Ok(a) => {
                            let r = invalid.clone().or_else(|| invalid_arguments(&name, &a));
                            (a, r)
                        }
                    };
                let n = ival(&self.meta, "tool_calls") + 1;
                self.meta.insert("tool_calls".into(), json!(n));
                self.journal("tool_call", json!({"tool": name, "args": pyjson::to_string(&args, pyjson::UNICODE)}));
                let output = if name == "bash" && result.is_none() {
                    json!(self.out_path(k).to_string_lossy())
                } else {
                    Value::Null
                };
                self.observe("tool_start", json!({"name": name, "args": args, "output": output}));
                if result.is_none() {
                    result = Some(if name == "bash" {
                        match self.tool_bash(&args, k) {
                            Ok(r) => r,
                            Err(TurnError::Cancelled) => return Err(TurnError::Cancelled),
                            Err(e) => {
                                // A tool error is the model's to see, not a crash.
                                let r = format!("{name}: the tool call failed ({e})");
                                self.journal("tool_error", json!({"tool": name, "error": util::clip(&r, 3000)}));
                                r
                            }
                        }
                    } else {
                        format!("unknown tool {name}")
                    });
                }
                let result = result.unwrap_or_default();
                let item = self.provider.tool_result(&call_id, &result);
                self.items.push(item);
                self.observe("tool_end", json!({"name": name, "args": args, "result": result}));
            }
            self.load_transcript_if_edited("mid-turn"); // edited through bash during this turn: keep the edit
            self.flush_notes(); // so transcript.json is exactly what the next call sends
            if self.cfg.get("status_line").map(|v| truthy(Some(v))).unwrap_or(true) {
                let line = self.status_line();
                self.append_note(&line);
            }
            self.save_transcript(true)?;
            self.save_meta();
            let line = self.status_line();
            let msg = format!("{} | {n_calls} tool calls | {} items", &line[10..], self.items.len());
            self.log(&msg);
            // A reply cut off by the output limit is not the model's decision to stop: it gets another call.
            if n_calls == 0 && !incomplete {
                return Ok((if interactive { "replied" } else { "done" }.into(), reply));
            }
        }
    }
}

/// Python's `f"{x:g}"` for the small waits that appear in logs.
pub fn fmt_g(x: f64) -> String {
    let s = format!("{:.6}", x);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() {
        "0".into()
    } else {
        s.to_string()
    }
}

/// The runtime as a program on its own (container mode): run $FREEHAND_SESSION's task, record a crash.
pub fn container_main() -> i32 {
    let root = PathBuf::from(std::env::var("FREEHAND_SESSION").unwrap_or_else(|_| "/freehand".into()));
    run_session(&root, true)
}

/// Run the session in `root` to its end and record a crash; the exit code of `freehand run`.
pub fn run_session(root: &Path, log_to_stderr: bool) -> i32 {
    let mut agent = match Agent::new(root) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("cannot use {}: {e}", root.display());
            return 2;
        }
    };
    agent.log_to_stderr = log_to_stderr;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| agent.run()));
    let msg = match result {
        Ok(Ok(rc)) => return rc,
        Ok(Err(TurnError::SessionBusy(e))) => {
            // Another process owns the session. Its files are current; this process loaded nothing to save.
            agent.log(&format!("not started: {e}"));
            return 2;
        }
        Ok(Err(TurnError::Cancelled)) => {
            agent.log("stopped: cancelled");
            return 1;
        }
        Ok(Err(TurnError::Io(e))) => e,
        Err(panic) => panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default(),
    };
    agent.log(&format!("crash:\n{msg}"));
    agent.meta.insert("status".into(), json!("error"));
    let n = ival(&agent.meta, "crashes") + 1;
    agent.meta.insert("crashes".into(), json!(n));
    agent.meta.insert("finish_summary".into(), json!("harness process crashed; see .state/last_error.txt"));
    if agent.state_loaded {
        let _ = agent.save_transcript(false);
        agent.save_meta();
    }
    let _ = std::fs::write(agent.state_dir.join("last_error.txt"), msg);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_details() {
        assert_eq!(error_detail(r#"{"error": {"message": "bad key"}}"#), "bad key");
        assert_eq!(error_detail(r#"[{"error": {"message": "google says"}}]"#), "google says");
        assert_eq!(error_detail(r#"{"detail": "nope"}"#), "nope");
        assert_eq!(error_detail("<html><title> 502 Bad Gateway </title></html>"), "502 Bad Gateway");
        assert_eq!(error_detail(""), "no details");
        let wrapped = concat!(
            r#"{"error": {"message": "litellm.APIError: {\"error\": {\"message\": "#,
            r#"\"You have exceeded your monthly quota\"}} model group failed"}}"#
        );
        assert_eq!(error_detail(wrapped), "You have exceeded your monthly quota");
    }

    #[test]
    fn arguments_are_checked() {
        assert!(invalid_arguments("bash", &json!([])).is_some());
        assert!(invalid_arguments("bash", &json!({"command": 1})).is_some());
        assert!(invalid_arguments("bash", &json!({"command": "ls", "timeout_s": "x"})).is_some());
        assert!(invalid_arguments("bash", &json!({"command": "ls", "timeout_s": "30"})).is_none());
        assert!(invalid_arguments("bash", &json!({"command": "ls", "timeout_s": 3.5})).is_none());
    }

    #[test]
    fn truncation_keeps_head_and_tail() {
        let t = truncate_middle("abcdefghij", 4, Some("/o.txt"));
        assert_eq!(t, "ab\n…[6 chars truncated; full output: /o.txt]…\nij");
        assert_eq!(truncate_middle("abc", 4, None), "abc");
    }

    #[test]
    fn number_formats() {
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(thousands(12), "12");
        assert_eq!(fmt_g(0.2), "0.2");
        assert_eq!(fmt_g(5.0), "5");
    }

    #[test]
    fn edits_rejected_by_the_api() {
        assert!(ModelError::new(400, "x").rejects_transcript_edit());
        let m = ModelError::new(422, r#"{"detail": "messages[3].content: missing field `text`"}"#);
        assert!(m.rejects_transcript_edit());
        assert!(!ModelError::new(422, r#"{"detail": "tools[0]: missing field"}"#).rejects_transcript_edit());
        // Upstream #239: the message itself is named, not its content
        for (message, rejected) in [
            ("messages[121]: missing field `tool_call_id` at line 1 column 153954", true),
            ("messages[1]: unknown variant `input_text`, expected one of `text`, `image_url`, `file`", true),
            ("input.3: invalid type", true),
            ("reasoning_effort: invalid value", false),
            ("messages[1].content: exceeds the service size limit", false),
            ("messages[1].name: unknown field", false),
            ("missing field `url`", false),
        ] {
            let m = ModelError::new(422, json!({"error": {"message": message}}).to_string());
            assert_eq!(m.rejects_transcript_edit(), rejected, "{message}");
        }
        let s = ModelError::new(
            200,
            r#"{"error": {"code": "invalid_request_error", "message": "No tool output found for function call c1"}}"#,
        );
        assert!(s.rejects_transcript_edit());
    }

    #[test]
    fn local_refusals() {
        assert!(refused_here(&NetError::Refused("x".into()), "http://127.0.0.1:4000/v1"));
        assert!(refused_here(&NetError::Refused("x".into()), "http://[::1]:4000/v1"));
        assert!(!refused_here(&NetError::Refused("x".into()), "https://api.openai.com/v1"));
        assert!(!refused_here(&NetError::Timeout("x".into()), "http://localhost"));
    }

    #[test]
    fn a_refresh_is_due_only_while_the_cache_lives_and_it_saves_money() {
        let refresher = |left| Refresher {
            interval: Duration::from_secs(240),
            read_cost: 1.0,
            stop_at: 10.0,
            budget: Some(8.0),
            left,
            running: None,
        };
        let secs = Duration::from_secs;
        let mut r = refresher(2);
        assert!(!r.due(secs(239), 0.0), "not yet");
        assert!(r.due(secs(240), 0.0) && r.due(secs(299), 7.0));
        assert!(!r.due(secs(240), 0.0), "cache_keepalive_max");
        for (age, cost, budget) in [(300, 0.0, Some(8.0)), (240, 7.5, Some(8.0)), (240, 9.0, None)] {
            let mut r = Refresher { budget, ..refresher(5) };
            assert!(!r.due(secs(age), cost), "{age} s, ${cost}");
            assert!(!r.due(secs(240), 0.0), "it does not start again");
        }
    }

    #[test]
    fn tool_spec_shape() {
        let t = &tool_specs("root")[0];
        assert_eq!(t["parameters"]["required"], json!(["command", "description"]));
        let keys: Vec<&String> = t["parameters"]["properties"].as_object().unwrap().keys().collect();
        assert_eq!(keys, vec!["command", "timeout_s", "description"]);
        assert!(t["description"].as_str().unwrap().contains("as root in the workdir"));
    }
}
