//! Claude through the Messages API. The transcript is the `messages` list (assistant turns are kept exactly as
//! returned, thinking blocks and signatures included).
//!
//! Adaptive thinking, the model's maximum output, harness notes as mid-conversation system messages, and prompt-cache
//! breakpoints where the last requests ended. The Python Freehand sends this through Anthropic's SDK; this port posts
//! the same request to /v1/messages and assembles the streamed message the way the SDK does.

use super::{
    data_url, deployment, post, read_failure, with_header_retry, Answer, CachedRequest, Call, CallError, Hooks,
    Provider, Request, Sse, IMAGE_REMOVED,
};
use crate::runtime::calltrace::mark_cache_points;
use crate::runtime::http;
use crate::runtime::imagefiles;
use crate::runtime::images::image_mime;
use crate::util::truthy;
use base64::Engine;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub struct Anthropic;

pub const MAX_TOKENS: i64 = 128_000; // max_output_tokens null = the model's maximum
pub const CACHE_BREAKPOINTS: usize = 4; // the API's limit per request, the top-level automatic breakpoint included
pub const API_VERSION: &str = "2023-06-01";
const SYSTEM_MESSAGES: &[&str] = &[
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-mythos",
];
const NO_ADAPTIVE_THINKING: &[&str] = &[
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
    "claude-sonnet-4-0",
    "claude-3",
];

/// The Claude model name inside a gateway's (my-gateway-claude-opus-5-5 -> claude-opus-5-5).
pub fn claude_name(model: &str) -> &str {
    match model.find("claude-") {
        Some(i) => &model[i..],
        None => model,
    }
}

/// Models that take mid-conversation system messages; the others get harness notes as user text.
pub fn takes_system(model: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    let name = claude_name(model).to_lowercase();
    SYSTEM_MESSAGES.iter().any(|p| name.starts_with(p))
        || R.get_or_init(|| Regex::new(r"^claude-(?:opus|sonnet|haiku|fable)-(?:[6-9]|\d{2,})").unwrap())
            .is_match(&name)
}

fn ty(v: &Value) -> &str {
    v.get("type").and_then(Value::as_str).unwrap_or("")
}

fn role(v: &Value) -> &str {
    v.get("role").and_then(Value::as_str).unwrap_or("")
}

impl Anthropic {
    /// The address and headers of a Messages request.
    fn endpoint(cfg: &Map<String, Value>, token: &str, accept: &str) -> (String, Vec<(String, String)>) {
        let base = cfg.get("api_base").and_then(Value::as_str).filter(|b| !b.is_empty());
        let url = format!("{}/v1/messages", base.unwrap_or(Anthropic.api_base()).trim_end_matches('/'));
        let headers = [
            ("Content-Type", "application/json"),
            ("Accept", accept),
            ("x-api-key", token),
            ("anthropic-version", API_VERSION),
        ];
        (url, headers.map(|(k, v)| (k.to_string(), v.to_string())).to_vec())
    }

    /// A message's usage in the Responses API's terms.
    fn usage(data: &Value) -> Value {
        let int = |k: &str| data["usage"].get(k).and_then(Value::as_i64).unwrap_or(0);
        let (read, written) = (int("cache_read_input_tokens"), int("cache_creation_input_tokens"));
        json!({"input_tokens": int("input_tokens") + read + written,
            "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
            "output_tokens": int("output_tokens"), "output_tokens_details": {"reasoning_tokens": 0}})
    }

    /// Check the source schema, not the payload: existing API-native images keep their bytes and URLs.
    pub fn valid_image_source(source: &Value) -> bool {
        let Some(s) = source.as_object() else { return false };
        match s.get("type").and_then(Value::as_str) {
            Some("url") => s.get("url").and_then(Value::as_str).map(|u| !u.is_empty()).unwrap_or(false),
            Some("base64") => {
                matches!(
                    s.get("media_type").and_then(Value::as_str),
                    Some("image/png" | "image/jpeg" | "image/gif" | "image/webp")
                ) && s.get("data").and_then(Value::as_str).map(|d| !d.is_empty()).unwrap_or(false)
            }
            _ => false,
        }
    }

    /// Messages that get an explicit prompt-cache breakpoint: where each of the last three requests ended. Breakpoints
    /// already in the transcript count against the API's limit.
    pub fn cache_points(ends: &[usize], messages: &[Value]) -> Vec<usize> {
        let cacheable = |m: &Value| {
            let Some(c) = m.get("content").and_then(Value::as_array) else { return false };
            if !matches!(role(m), "user" | "assistant") || c.is_empty() {
                return false;
            }
            let last = &c[c.len() - 1];
            last.is_object()
                && !matches!(ty(last), "thinking" | "redacted_thinking")
                && !(ty(last) == "text" && !truthy(last.get("text")))
                && last.get("cache_control").is_none()
        };
        let used = messages
            .iter()
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .filter(|b| b.get("cache_control").is_some())
            .count();
        let mut sorted: Vec<usize> = ends.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        sorted.reverse();
        let mut points: Vec<usize> = vec![];
        for end in sorted {
            if points.len() + used >= CACHE_BREAKPOINTS - 1 {
                break;
            }
            // the final message has the automatic breakpoint
            let mut i = (end as i64 - 1).min(messages.len() as i64 - 2);
            while i >= 0 && !cacheable(&messages[i as usize]) {
                i -= 1;
            }
            if i >= 0 && !points.contains(&(i as usize)) {
                points.push(i as usize);
            }
        }
        points.sort_unstable();
        points
    }

    pub fn clean_block(block: &Value) -> Value {
        match block.as_object() {
            Some(m) => {
                Value::Object(m.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.clone(), v.clone())).collect())
            }
            None => block.clone(),
        }
    }

    /// What of the transcript can go out; the transcript itself keeps everything. The API rejects a thinking block
    /// without its signature, redacted thinking without data, an empty text block, and a message with no content.
    pub fn sendable(items: &[Value]) -> Vec<Value> {
        let ok = |b: &Value| {
            if !b.is_object() {
                return true;
            }
            match ty(b) {
                "thinking" => truthy(b.get("signature")),
                "redacted_thinking" => truthy(b.get("data")),
                "text" => truthy(b.get("text")),
                _ => true,
            }
        };
        let mut out = vec![];
        for m in items {
            match m.get("content") {
                Some(Value::Array(c)) => {
                    let kept: Vec<Value> = c.iter().filter(|b| ok(b)).cloned().collect();
                    if kept.is_empty() {
                        continue;
                    }
                    if kept.len() == c.len() {
                        out.push(m.clone());
                    } else {
                        let mut m2 = m.clone();
                        m2["content"] = Value::Array(kept);
                        out.push(m2);
                    }
                }
                c if !truthy(c) => continue,
                _ => out.push(m.clone()),
            }
        }
        out
    }

    /// Consecutive user messages made only of tool results go out as one; the transcript keeps one per result.
    /// Anthropic's API joins them itself. An Anthropic-compatible endpoint that does not finds the later results of
    /// parallel calls missing from the message after the calls and refuses every request of the session.
    pub fn joined_results(messages: Vec<Value>) -> Vec<Value> {
        let results = |m: &Value| {
            role(m) == "user"
                && matches!(m.get("content"), Some(Value::Array(c))
                    if !c.is_empty() && c.iter().all(|b| b.is_object() && ty(b) == "tool_result"))
        };
        let mut out: Vec<Value> = vec![];
        for m in messages {
            match out.last_mut() {
                Some(last) if results(&m) && results(last) => {
                    let mut joined = last["content"].as_array().cloned().unwrap_or_default();
                    joined.extend(m["content"].as_array().cloned().unwrap_or_default());
                    last["content"] = Value::Array(joined);
                }
                _ => out.push(m),
            }
        }
        out
    }

    pub fn tools(specs: &[Value]) -> Vec<Value> {
        // Tool inputs stream as generated; they are validated before running.
        specs
            .iter()
            .map(|t| {
                json!({"name": t["name"], "description": t["description"], "input_schema": t["parameters"],
                "eager_input_streaming": true})
            })
            .collect()
    }

    /// Resolve local image blocks (a "path" the model wrote) only on the wire, so a bad attachment cannot poison
    /// later turns.
    pub fn materialize_images(items: &[Value], workdir: &str) -> Vec<Value> {
        fn image(block: &Value, workdir: &str) -> Value {
            if Anthropic::valid_image_source(block.get("source").unwrap_or(&Value::Null)) {
                return block.clone();
            }
            let cache = block.get("cache_control").cloned();
            let unavailable = |reason: String| {
                let mut m = Map::new();
                m.insert("type".into(), json!("text"));
                m.insert("text".into(), json!(format!("[harness] image not sent: {reason}")));
                if let Some(c) = &cache {
                    m.insert("cache_control".into(), c.clone());
                }
                Value::Object(m)
            };
            let raw = match block.get("path").and_then(Value::as_str) {
                Some(r) if !r.is_empty() => r.to_string(),
                _ => return unavailable("missing or invalid source and no local image path.".into()),
            };
            let data = match imagefiles::local_data(&raw, Path::new(workdir), None, imagefiles::MAX_BYTES) {
                Ok(d) => d,
                Err(reason) => return unavailable(reason),
            };
            let mut m = Map::new();
            m.insert("type".into(), json!("image"));
            m.insert(
                "source".into(),
                json!({"type": "base64", "media_type": image_mime(&data),
                    "data": base64::engine::general_purpose::STANDARD.encode(&data)}),
            );
            if let Some(c) = cache {
                m.insert("cache_control".into(), c);
            }
            Value::Object(m)
        }
        fn content(blocks: &[Value], workdir: &str) -> Vec<Value> {
            blocks
                .iter()
                .map(|b| {
                    if ty(b) == "image" {
                        image(b, workdir)
                    } else if ty(b) == "tool_result" && b.get("content").map(Value::is_array).unwrap_or(false) {
                        let mut b2 = b.clone();
                        b2["content"] = Value::Array(content(b["content"].as_array().unwrap(), workdir));
                        b2
                    } else {
                        b.clone()
                    }
                })
                .collect()
        }
        items
            .iter()
            .map(|m| match m.get("content") {
                Some(Value::Array(c)) => {
                    let mut m2 = m.clone();
                    m2["content"] = Value::Array(content(c, workdir));
                    m2
                }
                _ => m.clone(),
            })
            .collect()
    }

    pub fn params(req: &Request) -> Map<String, Value> {
        let cfg = req.cfg;
        let model = cfg.get("model").and_then(Value::as_str).unwrap_or("");
        let old = NO_ADAPTIVE_THINKING.iter().any(|p| claude_name(model).starts_with(p));
        let max_tokens = cfg.get("max_output_tokens").and_then(Value::as_i64).filter(|n| *n != 0).unwrap_or(if old {
            64000
        } else {
            MAX_TOKENS
        });
        let workdir = cfg.get("workdir").and_then(Value::as_str).filter(|w| !w.is_empty()).unwrap_or("/app");
        let items = imagefiles::outgoing(req.items, super::ANTHROPIC, req.home);
        let messages = Anthropic::materialize_images(&Anthropic::joined_results(Anthropic::sendable(&items)), workdir);
        let system = takes_system(model);
        // A system message must precede an assistant message or end the list; one that does not, and every one on a
        // model that takes none, goes as user text on the wire. The transcript keeps it as it is.
        let n = messages.len();
        let messages: Vec<Value> = messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if role(m) == "system" && !(system && (i + 1 == n || role(&messages[i + 1]) == "assistant")) {
                    let mut m2 = m.clone();
                    m2["role"] = json!("user");
                    m2
                } else {
                    m.clone()
                }
            })
            .collect();
        let mut p = Map::new();
        p.insert("model".into(), json!(deployment(model, cfg.get("accounts"))));
        p.insert("max_tokens".into(), json!(max_tokens));
        p.insert("system".into(), json!(req.prompt));
        p.insert("messages".into(), Value::Array(messages));
        p.insert("tools".into(), Value::Array(Anthropic::tools(req.tools)));
        p.insert("cache_control".into(), json!({"type": "ephemeral"}));
        let effort = cfg.get("reasoning_effort").and_then(Value::as_str).filter(|e| !e.is_empty()).unwrap_or("medium");
        if !old && (effort == "none" || effort == "off") {
            // Claude has no "none" effort: thinking is turned off instead
            p.insert("thinking".into(), json!({"type": "disabled"}));
        } else if !old {
            let mut thinking = json!({"type": "adaptive"});
            if truthy(cfg.get("reasoning_summary")) {
                thinking["display"] = json!("summarized");
            }
            p.insert("thinking".into(), thinking);
            p.insert("output_config".into(), json!({"effort": effort}));
        }
        if !cfg.get("parallel_tool_calls").map(|v| truthy(Some(v))).unwrap_or(true) {
            p.insert("tool_choice".into(), json!({"type": "auto", "disable_parallel_tool_use": true}));
        }
        p
    }
}

/// Assemble a streamed message from its events, the way the SDK's message stream does, passing the events on in the
/// Responses event names the display understands.
pub fn read_stream(sse: &mut Sse, hooks: &mut dyn Hooks) -> Result<Value, CallError> {
    let mut msg: Map<String, Value> = Map::new();
    let mut blocks: Vec<Value> = vec![];
    let mut json_acc: HashMap<usize, String> = HashMap::new();
    let mut kinds: HashMap<usize, String> = HashMap::new();
    while let Some((event, data)) = sse.next_event()? {
        let d: Value = match serde_json::from_str(&data) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let t = d.get("type").and_then(Value::as_str).map(str::to_string).or(event).unwrap_or_default();
        let index = d.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        match t.as_str() {
            "message_start" => {
                msg = d.get("message").and_then(Value::as_object).cloned().unwrap_or_default();
                blocks = msg.get("content").and_then(Value::as_array).cloned().unwrap_or_default();
            }
            "content_block_start" => {
                let block = d.get("content_block").cloned().unwrap_or(json!({}));
                let kind = ty(&block).to_string();
                if kind == "thinking" {
                    hooks.on_stream("response.reasoning_summary_part.added", &json!({}))?;
                }
                kinds.insert(index, kind);
                while blocks.len() <= index {
                    blocks.push(json!({}));
                }
                blocks[index] = block;
            }
            "content_block_delta" => {
                let delta = d.get("delta").cloned().unwrap_or(json!({}));
                let Some(block) = blocks.get_mut(index) else { continue };
                let append = |b: &mut Value, k: &str, s: &str| {
                    let prev = b.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                    b[k] = json!(prev + s);
                };
                match ty(&delta) {
                    "text_delta" => {
                        let s = delta.get("text").and_then(Value::as_str).unwrap_or("");
                        append(block, "text", s);
                        hooks.on_stream("response.output_text.delta", &json!({"delta": s}))?;
                    }
                    "thinking_delta" => {
                        let s = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                        append(block, "thinking", s);
                        hooks.on_stream("response.reasoning_summary_text.delta", &json!({"delta": s}))?;
                    }
                    "signature_delta" => {
                        block["signature"] = delta.get("signature").cloned().unwrap_or(Value::Null);
                    }
                    "input_json_delta" => {
                        json_acc
                            .entry(index)
                            .or_default()
                            .push_str(delta.get("partial_json").and_then(Value::as_str).unwrap_or(""));
                    }
                    "citations_delta" => {
                        let mut list = block.get("citations").and_then(Value::as_array).cloned().unwrap_or_default();
                        list.push(delta.get("citation").cloned().unwrap_or(Value::Null));
                        block["citations"] = Value::Array(list);
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(acc) = json_acc.remove(&index) {
                    if !acc.trim().is_empty() {
                        if let Some(b) = blocks.get_mut(index) {
                            // A cut-off input stays a string the digest marks as not runnable rather than a crash.
                            b["input"] = serde_json::from_str(&acc).unwrap_or(Value::String(acc));
                        }
                    }
                }
                let kind = kinds.get(&index).map(String::as_str).unwrap_or("");
                hooks.on_stream(
                    if kind == "thinking" {
                        "response.reasoning_summary_part.done"
                    } else {
                        "response.output_item.done"
                    },
                    &json!({}),
                )?;
            }
            "message_delta" => {
                if let Some(Value::Object(delta)) = d.get("delta") {
                    for (k, v) in delta {
                        msg.insert(k.clone(), v.clone());
                    }
                }
                if let Some(Value::Object(u)) = d.get("usage") {
                    let usage = msg.entry("usage").or_insert(json!({}));
                    for (k, v) in u {
                        if !v.is_null() {
                            usage[k] = v.clone();
                        }
                    }
                }
            }
            "message_stop" => {
                hooks.on_stream("response.completed", &json!({}))?;
                break;
            }
            "error" => {
                let err = d.get("error").cloned().unwrap_or(json!({}));
                let code = err.get("type").and_then(Value::as_str).map(str::to_string);
                return Err(CallError::stream_failure(code, data));
            }
            _ => {}
        }
    }
    msg.insert("content".into(), Value::Array(blocks));
    Ok(Value::Object(msg))
}

impl Provider for Anthropic {
    fn name(&self) -> &'static str {
        super::ANTHROPIC
    }
    fn api_base(&self) -> &'static str {
        "https://api.anthropic.com"
    }
    fn api_key_env(&self) -> &'static str {
        "ANTHROPIC_API_KEY"
    }
    fn image_part(&self) -> &'static str {
        "an image block"
    }

    fn user(&self, parts: &[Value]) -> Value {
        let content: Vec<Value> = parts
            .iter()
            .map(|p| {
                let url = p.get("image_url").and_then(Value::as_str).unwrap_or("");
                match (ty(p), data_url(url)) {
                    ("input_image", Some((media, data))) => {
                        json!({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
                    }
                    _ => json!({"type": "text", "text": p.get("text").and_then(Value::as_str).unwrap_or("")}),
                }
            })
            .collect();
        json!({"role": "user", "content": content})
    }

    fn note(&self, text: &str) -> Value {
        // A text block after the tool results, earlier copies left in place: append-only, so later thinking stays
        // valid.
        json!({"role": "user", "content": [{"type": "text", "text": text}]})
    }

    /// A mid-conversation system message where the model takes one: only after a user message (one right after a
    /// system message is merged into it). Anywhere else the note is user text.
    fn add_note(&self, items: &mut Vec<Value>, model: &str, text: &str) {
        let system = takes_system(model);
        if let Some(last) = items.last_mut() {
            if system && role(last) == "system" {
                if let Some(Value::String(c)) = last.get_mut("content") {
                    c.push('\n');
                    c.push_str(text);
                    return;
                }
            }
            if system && role(last) == "user" {
                items.push(json!({"role": "system", "content": text}));
                return;
            }
        }
        items.push(self.note(text));
    }

    /// Missing results go in a user message right after their assistant message. On the wire it is joined with the
    /// results that follow (`joined_results`), and the API merges it with a user message after it, so the
    /// tool_result blocks come first, as they must.
    fn pair_calls(&self, items: &mut Vec<Value>, text: &str) -> usize {
        let missing: std::collections::HashSet<String> = self.open_calls(items).into_iter().collect();
        let mut added = 0;
        let mut i = 0;
        while i < items.len() {
            let ids: Vec<String> = match (role(&items[i]), items[i].get("content")) {
                ("assistant", Some(Value::Array(c))) => c
                    .iter()
                    .filter(|b| ty(b) == "tool_use")
                    .filter_map(|b| b.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect(),
                _ => vec![],
            };
            let blocks: Vec<Value> = ids
                .iter()
                .filter(|t| missing.contains(*t))
                .map(|t| json!({"type": "tool_result", "tool_use_id": t, "content": text, "is_error": true}))
                .collect();
            if !blocks.is_empty() {
                added += blocks.len();
                items.insert(i + 1, json!({"role": "user", "content": blocks}));
                i += 1;
            }
            i += 1;
        }
        added
    }

    fn tool_result(&self, call_id: &str, output: &str) -> Value {
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]})
    }

    fn digest(&self, resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Call>, String) {
        let blocks: Vec<Value> = resp
            .get("output")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter(|b| keep_reasoning || !matches!(ty(b), "thinking" | "redacted_thinking"))
            .map(Anthropic::clean_block)
            .collect();
        let text: String = blocks
            .iter()
            .filter(|b| ty(b) == "text")
            .map(|b| b.get("text").and_then(Value::as_str).unwrap_or(""))
            .collect();
        let cut = matches!(resp.get("stop_reason").and_then(Value::as_str), Some("max_tokens" | "refusal"));
        let calls = blocks
            .iter()
            .filter(|b| ty(b) == "tool_use")
            .map(|b| {
                let input = b.get("input").cloned().unwrap_or(Value::Null);
                Call {
                    call_id: b.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                    name: b.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                    arguments: crate::pyjson::dumps(&input),
                    invalid: if cut {
                        Some("the response was cut off before this call was complete; it was not run".into())
                    } else {
                        None
                    },
                }
            })
            .collect();
        let items = if blocks.is_empty() { vec![] } else { vec![json!({"role": "assistant", "content": blocks})] };
        (items, calls, text)
    }

    fn open_calls(&self, items: &[Value]) -> Vec<String> {
        let blocks_of = |r: &'static str| {
            items
                .iter()
                .filter(move |i| role(i) == r)
                .filter_map(|i| i.get("content").and_then(Value::as_array))
                .flatten()
        };
        let answered: std::collections::HashSet<&str> = blocks_of("user")
            .filter(|b| ty(b) == "tool_result")
            .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
            .collect();
        blocks_of("assistant")
            .filter(|b| ty(b) == "tool_use")
            .filter_map(|b| b.get("id").and_then(Value::as_str))
            .filter(|id| !answered.contains(id))
            .map(str::to_string)
            .collect()
    }

    fn strip_images(&self, items: &mut [Value]) -> usize {
        fn clean(content: &mut [Value]) -> usize {
            let mut removed = 0;
            for b in content.iter_mut() {
                if ty(b) == "image" {
                    removed += 1;
                    *b = json!({"type": "text", "text": IMAGE_REMOVED});
                } else if ty(b) == "tool_result" {
                    if let Some(Value::Array(inner)) = b.get_mut("content") {
                        removed += clean(inner);
                    }
                }
            }
            removed
        }
        items
            .iter_mut()
            .map(|it| match it.get_mut("content") {
                Some(Value::Array(c)) => clean(c),
                _ => 0,
            })
            .sum()
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            if role(it) != "assistant" {
                continue;
            }
            if let Some(Value::Array(c)) = it.get_mut("content") {
                let before = c.len();
                c.retain(|b| !matches!(ty(b), "thinking" | "redacted_thinking"));
                removed += before - c.len();
            }
        }
        removed
    }

    fn send(
        &self,
        req: &mut Request,
        token: Option<&str>,
        _kind: &str,
        hooks: &mut dyn Hooks,
    ) -> Result<Value, CallError> {
        if req.cfg.get("auth").and_then(Value::as_str) == Some("google") {
            return Err(CallError::Http {
                status: 401,
                body: crate::pyjson::dumps(&json!({"error": {"type": "authentication_error",
                        "message": crate::runtime::auth::GOOGLE_UNSUPPORTED}})),
                retry_after: None,
            });
        }
        let Some(token) = token else {
            let need = match super::key_env(req.cfg, self.name()) {
                Some(env) => format!("set {env}"),
                None => "name the variable that holds the key for this address (\"api_key_env\")".to_string(),
            };
            return Err(CallError::Http {
                status: 401,
                body: crate::pyjson::dumps(&json!({"error": {"type": "authentication_error", "message": need}})),
                retry_after: None,
            });
        };
        let params = Anthropic::params(req);
        let messages: Vec<Value> = params["messages"].as_array().cloned().unwrap_or_default();
        let points = Anthropic::cache_points(req.request_ends, &messages);
        hooks.sending(&params, "messages", &points);
        let mut wire = params.clone();
        if !points.is_empty() {
            wire.insert("messages".into(), Value::Array(mark_cache_points(&messages, &points)));
        }
        let cached = wire.clone();
        wire.insert("stream".into(), json!(true));
        let (url, headers) = Anthropic::endpoint(req.cfg, token, "text/event-stream");
        let started = Instant::now(); // generation time counts against the cache lifetime
        let data = match post(hooks, &url, &headers, &wire)? {
            Answer::Stream(mut s) => {
                let ra = s.retry_after;
                let mut sse = Sse::new(&mut s);
                read_stream(&mut sse, hooks).map_err(|e| with_header_retry(e, ra))?
            }
            Answer::Json(v) => {
                if truthy(v.get("error")) {
                    let code = v["error"].get("type").and_then(Value::as_str).map(str::to_string);
                    return Err(CallError::stream_failure(code, crate::pyjson::dumps(&v)));
                }
                v
            }
        };
        let stop = data.get("stop_reason").and_then(Value::as_str).unwrap_or("").to_string();
        if stop.is_empty() {
            // A stream cut before message_delta/message_stop yields a message with no stop reason, often a thinking
            // block without its signature. It is not a reply; retry rather than keep it.
            return Err(CallError::StreamInterrupted("the stream ended before message_stop (no stop_reason)".into()));
        }
        req.request_ends.push(messages.len());
        let excess = req.request_ends.len().saturating_sub(3);
        req.request_ends.drain(..excess);
        let usage = Anthropic::usage(&data);
        req.cache.last = None;
        if stop == "tool_use" && truthy(req.cfg.get("cache_keepalive_s")) && !req.cache.off {
            let held = &usage["input_tokens_details"];
            let tokens = ["cached_tokens", "cache_write_tokens"].iter().filter_map(|k| held[k].as_i64()).sum();
            if tokens != 0 {
                req.cache.last = Some(CachedRequest { body: cached, started, tokens });
            }
        }
        let mut details = json!({"reason": stop});
        if truthy(data.get("stop_details")) {
            details["stop_details"] = data["stop_details"].clone();
        }
        let incomplete = matches!(stop.as_str(), "max_tokens" | "model_context_window_exceeded");
        Ok(json!({
            "output": data.get("content").cloned().unwrap_or(json!([])),
            "model": data.get("model").cloned().unwrap_or(Value::Null),
            "stop_reason": stop,
            "status": if incomplete { "incomplete" } else { "completed" },
            "incomplete_details": if matches!(stop.as_str(),
                "max_tokens" | "refusal" | "model_context_window_exceeded") { details } else { Value::Null },
            "refusal": if stop == "refusal" {
                data.get("stop_details").filter(|v| truthy(Some(v))).cloned().unwrap_or(json!({"type": "refusal"}))
            } else { Value::Null },
            "input_transformations": data.get("input_transformations").cloned().unwrap_or(Value::Null),
            "usage": usage,
        }))
    }

    /// The zero-output Messages API is not streamed. Never fall back to generating a reply.
    fn keepalive(
        &self,
        cfg: &Map<String, Value>,
        token: &str,
        body: &Map<String, Value>,
        idle: Duration,
        cancel: Arc<AtomicBool>,
    ) -> Result<Value, CallError> {
        let mut body = body.clone();
        body.insert("max_tokens".into(), json!(0));
        let raw = crate::pyjson::dumps(&Value::Object(body)).into_bytes();
        let (url, headers) = Anthropic::endpoint(cfg, token, "application/json");
        let mut resp = http::post_streamed(&url, &headers, raw, idle.min(Duration::from_secs(30)), cancel)?;
        let answer = resp.read_all().map_err(read_failure)?;
        let data: Value = serde_json::from_slice(&answer).map_err(|e| CallError::Json(e.to_string()))?;
        if !data.get("usage").is_some_and(Value::is_object) {
            return Err(CallError::Json("the reply reports no usage".into()));
        }
        Ok(Anthropic::usage(&data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_message_models() {
        assert!(takes_system("claude-opus-5-5"));
        assert!(takes_system("gw-claude-sonnet-5-5"));
        assert!(takes_system("claude-opus-6"));
        assert!(!takes_system("claude-haiku-4-5"));
    }

    #[test]
    fn notes_become_system_messages_after_user_text() {
        let mut items = vec![json!({"role": "user", "content": [{"type": "text", "text": "hi"}]})];
        Anthropic.add_note(&mut items, "claude-opus-5-5", "a");
        Anthropic.add_note(&mut items, "claude-opus-5-5", "b");
        assert_eq!(items[1], json!({"role": "system", "content": "a\nb"}));
        let mut items = vec![json!({"role": "user", "content": []})];
        Anthropic.add_note(&mut items, "claude-haiku-4-5", "a");
        assert_eq!(items[1], json!({"role": "user", "content": [{"type": "text", "text": "a"}]}));
    }

    #[test]
    fn cache_points_skip_thinking_and_respect_the_limit() {
        let msgs = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "a"}]}),
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": "s"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "b"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "c"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "d"}]}),
        ];
        assert_eq!(Anthropic::cache_points(&[2, 4], &msgs), vec![0, 3]);
        assert!(Anthropic::cache_points(&[], &msgs).is_empty());
    }

    #[test]
    fn sendable_drops_unsigned_thinking_and_empty_messages() {
        let items = vec![
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]}),
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"},
                {"type": "text", "text": ""}]}),
            json!({"role": "user", "content": ""}),
        ];
        let s = Anthropic::sendable(&items);
        assert_eq!(
            s,
            vec![json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]})]
        );
    }

    #[test]
    fn joins_only_messages_made_of_tool_results() {
        let result = |n: u32| json!({"type": "tool_result", "tool_use_id": format!("toolu_bash_{n}"), "content": n});
        let text = |t: &str| json!({"type": "text", "text": t});
        let calls: Vec<Value> = (1..=3)
            .map(|n| json!({"type": "tool_use", "id": format!("toolu_bash_{n}"), "name": "bash", "input": {}}))
            .collect();
        let items = vec![
            json!({"role": "user", "content": [text("task")]}),
            json!({"role": "user", "content": [text("more")]}),
            json!({"role": "assistant", "content": calls}),
            json!({"role": "user", "content": [result(1)]}),
            json!({"role": "user", "content": [result(2)]}),
            json!({"role": "user", "content": [result(3), text("a note the model wrote next to its result")]}),
            json!({"role": "user", "content": [text("status")]}),
        ];
        let before = items.clone();
        let cfg: Map<String, Value> =
            serde_json::from_value(json!({"model": "claude-opus-5-5", "workdir": "/tmp"})).unwrap();
        let (mut ends, mut nso) = (vec![], false);
        let req = Request {
            cfg: &cfg,
            prompt: "p",
            items: &items,
            tools: &[],
            session_id: "s",
            home: Path::new("/nonexistent"),
            request_ends: &mut ends,
            no_stream_options: &mut nso,
            cache: &mut Default::default(),
        };
        let sent = Anthropic::params(&req)["messages"].as_array().unwrap().clone();
        let sizes: Vec<usize> = sent.iter().map(|m| m["content"].as_array().unwrap().len()).collect();
        assert_eq!(sizes, [1, 1, 3, 2, 2, 1]);
        assert_eq!(sent[3]["content"], json!([result(1), result(2)]));
        assert_eq!(sent[4], items[5]);
        assert_eq!(items, before, "the transcript is not rewritten");
    }

    #[test]
    fn digest_marks_cut_calls() {
        let resp = json!({"stop_reason": "max_tokens", "output": [
            {"type": "text", "text": "a", "citations": null},
            {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}]});
        let (items, calls, text) = Anthropic.digest(&resp, true);
        assert_eq!(text, "a");
        assert_eq!(items[0]["content"][0], json!({"type": "text", "text": "a"}));
        assert_eq!(calls[0].arguments, r#"{"command": "ls"}"#);
        assert!(calls[0].invalid.is_some());
    }

    #[test]
    fn params_turn_late_system_messages_into_user_text() {
        let cfg: Map<String, Value> =
            serde_json::from_value(json!({"model": "claude-opus-5-5", "reasoning_effort": "high"})).unwrap();
        let items = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "a"}]}),
            json!({"role": "system", "content": "note"}),
            json!({"role": "user", "content": [{"type": "text", "text": "b"}]}),
        ];
        let (mut ends, mut nso) = (vec![], false);
        let req = Request {
            cfg: &cfg,
            prompt: "p",
            items: &items,
            tools: &[],
            session_id: "s",
            home: Path::new("/nonexistent"),
            request_ends: &mut ends,
            no_stream_options: &mut nso,
            cache: &mut Default::default(),
        };
        let p = Anthropic::params(&req);
        assert_eq!(p["messages"][1]["role"], "user");
        assert_eq!(p["thinking"], json!({"type": "adaptive"}));
        assert_eq!(p["output_config"], json!({"effort": "high"}));
        assert_eq!(p["max_tokens"], MAX_TOKENS);
    }
}
