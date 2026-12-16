//! OpenAI-compatible Chat Completions (OpenRouter, Gemini, DeepSeek, Kimi, Qwen, vLLM, Ollama, ...). The transcript
//! is the `messages` list without the system message, which comes from prompt.md.

use super::anthropic::Anthropic;
use super::{
    check_json_reply, deployment, host_of, plain, post, text_of, with_header_retry, Answer, Call, CallError, Hooks,
    Provider, Request, Sse, IMAGE_REMOVED,
};
use crate::pyjson;
use crate::runtime::imagefiles;
use crate::util::truthy;
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

pub struct Chat;

const INTERLEAVED_HOSTS: &[&str] = &[
    "deepseek.com",
    "moonshot.ai",
    "moonshot.cn",
    "kimi.ai",
    "kimi.com",
    "bigmodel.cn",
    "z.ai",
    "minimax.io",
    "minimax.cn",
    "minimaxi.com",
    "aliyuncs.com",
    "qwencloud.com",
];
const FILL_EMPTY_HOSTS: &[&str] =
    &["deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com", "bigmodel.cn", "z.ai"];
const MISTRAL_MODELS: &[&str] = &["mistral", "codestral", "devstral", "ministral", "pixtral"];
const REASONING_KEYS: &[&str] = &["reasoning_content", "reasoning", "reasoning_details"];

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).expect("valid regex"))
}

fn interleaved_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(
        &R,
        concat!(
            r"(?i)^(?:deepseek-(?:reasoner|r\d|v3\.2|v[4-9]|flash)|kimi-k[2-9]|glm-(?:4\.[5-9]|[5-9])|",
            r"minimax-m[2-9]|qwen[3-9]|qwq)",
        ),
    )
}

fn starts_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| s.starts_with(p))
}

fn ends_any(s: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|p| s.ends_with(p))
}

/// (host, model lowercased, model slug without provider prefix or @account).
pub fn target(api_base: &str, model: &str) -> (String, String, String) {
    let host = host_of(api_base);
    let raw = model.to_lowercase();
    let slug = raw.rsplit('/').next().unwrap_or("").split('@').next().unwrap_or("").to_string();
    (host, raw, slug)
}

/// (send_reasoning, fill_empty_on_tool_calls). DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax and Qwen expect earlier
/// `reasoning_content` back during tool-call turns; OpenRouter verifies `reasoning_details`. Generic compatible
/// servers often reject unknown fields on assistant messages.
pub fn sends_reasoning(setting: &Value, host: &str, slug: &str, items: &[Value]) -> (bool, bool) {
    let interleaved = ends_any(host, INTERLEAVED_HOSTS)
        || interleaved_re().is_match(slug)
        || items.iter().any(|i| truthy(i.get("reasoning_details")));
    static FILL: OnceLock<Regex> = OnceLock::new();
    let fill_empty = ends_any(host, FILL_EMPTY_HOSTS)
        || re(&FILL, r"^(?:deepseek-(?:reasoner|r\d|v[4-9])|kimi-k[2-9]|glm-)").is_match(slug);
    let s = match setting {
        Value::Bool(true) => "on",
        Value::Bool(false) => "off",
        Value::String(s) => s.as_str(),
        _ => "auto",
    };
    match s {
        "on" | "true" | "always" => (true, fill_empty),
        "off" | "false" | "never" => (false, false),
        _ => (interleaved || host.contains("openrouter.ai"), fill_empty),
    }
}

/// Use the provider's field names without changing effort levels. `request_extra` overrides these fields.
pub fn effort_fields(effort: &Value, host: &str, slug: &str) -> Map<String, Value> {
    let mut out = Map::new();
    let eff = match effort {
        Value::String(s) if !s.is_empty() => s.clone(),
        Value::Null | Value::Bool(false) => return out,
        Value::String(_) => return out,
        other => other.to_string(),
    };
    let off = eff == "none" || eff == "off";
    let put = |m: &mut Map<String, Value>, k: &str, v: Value| {
        m.insert(k.into(), v);
    };
    let thinking = |t: &str| json!({"type": t});
    if host.contains("openrouter.ai") {
        put(&mut out, "reasoning", json!({"effort": if off { "none" } else { &eff }}));
    } else if host.ends_with(".mistral.ai") && slug.starts_with("deepseek-v4") {
        put(&mut out, "reasoning_effort", json!(if off { "none" } else { &eff }));
    } else if host.ends_with("deepseek.com") || starts_any(slug, &["deepseek-reasoner", "deepseek-v3.2", "deepseek-v4"])
    {
        if off {
            put(&mut out, "thinking", thinking("disabled"));
        } else {
            put(&mut out, "thinking", thinking("enabled"));
            if starts_any(slug, &["deepseek-v4", "deepseek-flash"]) {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        }
    } else if ends_any(host, &["moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com"])
        || starts_any(slug, &["kimi-k2", "kimi-k3"])
    {
        if slug.starts_with("kimi-k3") {
            if !off {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        } else if slug.starts_with("kimi-k2.7") {
            put(&mut out, "thinking", thinking("enabled"));
        } else if starts_any(slug, &["kimi-k2.5", "kimi-k2.6"]) {
            put(&mut out, "thinking", thinking(if off { "disabled" } else { "enabled" }));
        }
    } else if ends_any(host, &["bigmodel.cn", "z.ai"]) || starts_any(slug, &["glm-4.5", "glm-4.6", "glm-4.7", "glm-5"])
    {
        static GLM: OnceLock<Regex> = OnceLock::new();
        if re(&GLM, r"^glm-(?:5\.[3-9]|[6-9])").is_match(slug) {
            // GLM-5.3 and later always think; disabled is an error
            put(&mut out, "thinking", thinking("enabled"));
            if !off {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        } else if slug.starts_with("glm-5.2") && !off {
            put(&mut out, "thinking", thinking("enabled"));
            put(&mut out, "reasoning_effort", json!(eff));
        } else {
            put(&mut out, "thinking", thinking(if off { "disabled" } else { "enabled" }));
        }
    } else if slug == "minimax-m4" && ["api.minimax.io", "api.minimax.cn", "api.minimaxi.com"].contains(&host) {
        // M4 always reasons adaptively; off/none are not valid effort values.
        if ["low", "medium", "high", "xhigh", "max"].contains(&eff.as_str()) {
            put(&mut out, "reasoning_effort", json!(eff));
        }
    } else if ends_any(host, &["minimax.io", "minimax.cn", "minimaxi.com"])
        || starts_any(slug, &["minimax-m2", "minimax-m3"])
    {
        if slug.starts_with("minimax-m3.1") {
            if !off {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        } else if slug.starts_with("minimax-m3") {
            put(&mut out, "thinking", thinking(if off { "disabled" } else { "adaptive" }));
        }
    } else if ends_any(host, &["aliyuncs.com", "qwencloud.com"]) {
        if off {
            put(&mut out, "enable_thinking", json!(false));
        } else {
            put(&mut out, "enable_thinking", json!(true));
            if starts_any(slug, &["qwen3.8", "qwen4"]) {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        }
    } else if host.ends_with("mistral.ai")
        || starts_any(slug, &["mistral-large-4", "mistral-medium-26", "mistral-medium-3"])
    {
        if slug.starts_with("mistral-large-4") {
            if !off {
                put(&mut out, "reasoning_effort", json!(eff));
            }
        } else if starts_any(slug, &["mistral-medium-26", "mistral-medium-3"]) {
            put(&mut out, "reasoning_effort", json!(if off { "none" } else { &eff }));
        }
    } else if host.ends_with("groq.com") && starts_any(slug, &["gpt-oss", "qwen3"]) {
        if off {
            if slug.starts_with("qwen3") {
                put(&mut out, "reasoning_effort", json!("none"));
            }
        } else {
            put(&mut out, "reasoning_effort", json!(eff));
        }
    } else if (host.contains("generativelanguage.googleapis.com")
        || starts_any(
            slug,
            &[
                "gemini-2.5",
                "gemini-3",
                "gemini-4",
                "o1",
                "o3",
                "o4",
                "gpt-5",
                "gpt-6",
                "grok-3-mini",
                "grok-4",
                "qwen3",
                "qwen4",
            ],
        ))
        && !(off && host.contains("generativelanguage.googleapis.com"))
    {
        put(&mut out, "reasoning_effort", json!(eff));
    }
    out
}

/// Mistral takes tool call IDs of exactly nine letters and digits.
fn mistral_id(raw: &str, mapping: &mut HashMap<String, String>) -> String {
    if let Some(v) = mapping.get(raw) {
        return v.clone();
    }
    let clean: String = raw.chars().filter(|c| c.is_alphanumeric()).collect();
    let digest = crate::util::sha_hex(raw.as_bytes());
    let mut cand: String = if clean.chars().count() >= 9 {
        clean.chars().take(9).collect()
    } else {
        (clean + &digest).chars().take(9).collect()
    };
    if cand.is_empty() {
        cand = "call00001".into();
    }
    let used: std::collections::HashSet<String> = mapping.values().cloned().collect();
    while used.contains(&cand) {
        cand = format!("{:x}", Sha256::digest(format!("{cand}x").as_bytes()))[..9].to_string();
    }
    mapping.insert(raw.to_string(), cand.clone());
    cand
}

/// Accumulate streamed indexed dicts (such as OpenRouter `reasoning_details`).
fn merge_stream_list(acc: &mut Vec<Value>, incoming: &Value) {
    let Some(list) = incoming.as_array() else { return };
    for item in list {
        let Some(obj) = item.as_object() else { continue };
        let idx = obj.get("index").and_then(Value::as_i64);
        let same = idx
            .filter(|i| *i >= 0 && (*i as usize) < acc.len())
            .map(|i| acc[i as usize].get("type") == obj.get("type"))
            .unwrap_or(false);
        if same {
            let cur = acc[idx.unwrap() as usize].as_object_mut().unwrap();
            for (k, v) in obj {
                if ["text", "summary", "data", "signature"].contains(&k.as_str()) && v.is_string() {
                    let prev = cur.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                    cur.insert(k.clone(), json!(prev + v.as_str().unwrap()));
                } else if !v.is_null() {
                    cur.insert(k.clone(), v.clone());
                }
            }
        } else {
            acc.push(item.clone());
        }
    }
}

/// OpenRouter forwards Anthropic `cache_control` breakpoints on `anthropic/*` models.
fn mark_anthropic_cache(messages: &mut [Value]) {
    let n = messages.len();
    let mut targets = vec![0];
    if n > 1 {
        targets.push(n - 1);
    }
    for idx in targets {
        let m = &mut messages[idx];
        match m.get("content").cloned() {
            Some(Value::String(c)) if !c.is_empty() => {
                m["content"] = json!([{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]);
            }
            Some(Value::Array(mut blocks)) if !blocks.is_empty() => {
                if let Some(Value::Object(last)) = blocks.last_mut() {
                    if !last.contains_key("cache_control") {
                        last.insert("cache_control".into(), json!({"type": "ephemeral"}));
                        m["content"] = Value::Array(blocks);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Repair known content-part wrappers on send; the editable transcript keeps the original attachments and block names.
pub fn normalize_parts(items: &[Value]) -> Vec<Value> {
    fn part(block: &Value) -> Value {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
        let mut cache = Map::new();
        if let Some(c) = block.get("cache_control") {
            cache.insert("cache_control".into(), c.clone());
        }
        if let (true, Some(Value::String(text))) = (matches!(kind, "input_text" | "output_text"), block.get("text")) {
            let mut out = Map::new();
            out.insert("type".into(), json!("text"));
            out.insert("text".into(), json!(text));
            out.extend(cache);
            return Value::Object(out);
        }
        if !["image_url", "input_image", "image"].contains(&kind) {
            return block.clone();
        }
        let mut raw = block.get("image_url").cloned().unwrap_or(Value::Null);
        if kind == "image_url" && raw.get("url").and_then(Value::as_str).map(|u| !u.is_empty()).unwrap_or(false) {
            return block.clone();
        }
        let mut detail = block.get("detail").cloned().unwrap_or(Value::Null);
        if kind == "image" {
            raw = Value::Null;
            if let Some(src) = block.get("source").filter(|s| Anthropic::valid_image_source(s)) {
                raw = if src["type"] == "url" {
                    src["url"].clone()
                } else {
                    json!(format!(
                        "data:{};base64,{}",
                        src["media_type"].as_str().unwrap_or(""),
                        src["data"].as_str().unwrap_or("")
                    ))
                };
            }
        }
        // Models sometimes paste an entire image block into its own image_url field.
        while let Value::Object(m) = &raw {
            if let Some(d) = m.get("detail") {
                detail = d.clone();
            }
            if let Some(u) = m.get("url").and_then(Value::as_str).filter(|u| !u.is_empty()) {
                raw = json!(u);
                break;
            }
            raw = m.get("image_url").cloned().unwrap_or(Value::Null);
        }
        if let Some(u) = raw.as_str().filter(|u| !u.is_empty()) {
            let mut url = Map::new();
            url.insert("url".into(), json!(u));
            if matches!(detail.as_str(), Some("auto" | "low" | "high")) {
                url.insert("detail".into(), detail);
            }
            let mut out = Map::new();
            out.insert("type".into(), json!("image_url"));
            out.insert("image_url".into(), Value::Object(url));
            out.extend(cache);
            return Value::Object(out);
        }
        let mut out = Map::new();
        out.insert("type".into(), json!("text"));
        out.insert("text".into(), json!("[harness] image not sent: missing or invalid image URL or source."));
        out.extend(cache);
        Value::Object(out)
    }
    items
        .iter()
        .map(|m| match m.get("content") {
            Some(Value::Array(c)) => {
                let mut m = m.clone();
                m["content"] = Value::Array(c.iter().map(part).collect());
                m
            }
            _ => m.clone(),
        })
        .collect()
}

impl Chat {
    pub fn tools(specs: &[Value]) -> Vec<Value> {
        specs
            .iter()
            .map(|t| {
                json!({"type": "function", "function": {"name": t["name"], "description": t["description"],
                "parameters": t["parameters"]}})
            })
            .collect()
    }

    pub fn body(&self, req: &Request) -> Map<String, Value> {
        let cfg = req.cfg;
        let api_base = cfg.get("api_base").and_then(Value::as_str).unwrap_or("");
        let model = cfg.get("model").and_then(Value::as_str).unwrap_or("");
        let (host, raw, slug) = target(api_base, model);
        let (send_reasoning, fill_empty) =
            sends_reasoning(cfg.get("send_reasoning").unwrap_or(&json!("auto")), &host, &slug, req.items);
        let mistral = host.ends_with("mistral.ai") || starts_any(&slug, MISTRAL_MODELS);
        let mut id_map = HashMap::new();
        let mut messages = vec![json!({"role": "system", "content": req.prompt})];
        for it in normalize_parts(&imagefiles::outgoing(req.items, self.name(), req.home)) {
            let role = it.get("role").and_then(Value::as_str).unwrap_or("").to_string();
            if role == "assistant" {
                let mut m = it.as_object().cloned().unwrap_or_default();
                if !send_reasoning {
                    for k in REASONING_KEYS {
                        m.remove(*k);
                    }
                }
                let has_reasoning = REASONING_KEYS.iter().any(|k| truthy(m.get(*k)));
                if !truthy(m.get("content")) && !truthy(m.get("tool_calls")) && !(send_reasoning && has_reasoning) {
                    continue; // nothing to send (a cut-off reply); most APIs reject it
                }
                if m.get("content").map(Value::is_null).unwrap_or(true) {
                    m.insert("content".into(), json!("")); // gateways reject null assistant content
                }
                if send_reasoning && fill_empty && truthy(m.get("tool_calls")) && !m.contains_key("reasoning_content") {
                    let r = m.get("reasoning").and_then(Value::as_str).unwrap_or("").to_string();
                    m.insert("reasoning_content".into(), json!(r));
                }
                if mistral && truthy(m.get("tool_calls")) {
                    let calls: Vec<Value> = m["tool_calls"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|mut tc| {
                            let id = tc.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                            tc["id"] = json!(mistral_id(&id, &mut id_map));
                            tc
                        })
                        .collect();
                    m.insert("tool_calls".into(), Value::Array(calls));
                }
                messages.push(Value::Object(m));
            } else if role == "tool" && mistral {
                let mut m = it.clone();
                let id = it.get("tool_call_id").and_then(Value::as_str).unwrap_or("").to_string();
                m["tool_call_id"] = json!(mistral_id(&id, &mut id_map));
                messages.push(m);
            } else {
                if mistral
                    && role == "user"
                    && messages.last().and_then(|l| l.get("role")).and_then(Value::as_str) == Some("tool")
                {
                    messages.push(json!({"role": "assistant", "content": "Done."}));
                }
                if role == "tool" {
                    // A tool result the model wrote as content parts is refused by a gateway that wants a string.
                    let mut m = it.clone();
                    m["content"] = json!(plain(it.get("content").unwrap_or(&Value::Null)));
                    messages.push(m);
                } else {
                    messages.push(it);
                }
            }
        }
        if host.contains("openrouter.ai") && (raw.contains("anthropic/") || slug.starts_with("claude-")) {
            mark_anthropic_cache(&mut messages);
        }
        let stream = cfg.get("stream").map(|v| truthy(Some(v))).unwrap_or(true);
        let mut body = Map::new();
        body.insert("model".into(), json!(deployment(model, cfg.get("accounts"))));
        body.insert("messages".into(), Value::Array(messages));
        body.insert("tools".into(), Value::Array(Chat::tools(req.tools)));
        body.insert("stream".into(), json!(stream));
        if stream && !*req.no_stream_options {
            body.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if let Some(n) = cfg.get("max_output_tokens").and_then(Value::as_i64).filter(|n| *n != 0) {
            let key = if starts_any(&slug, &["o1", "o3", "o4", "gpt-5", "gpt-6"]) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body.insert(key.into(), json!(n));
        }
        body.extend(effort_fields(cfg.get("reasoning_effort").unwrap_or(&Value::Null), &host, &slug));
        if let Some(Value::Object(extra)) = cfg.get("request_extra") {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone()); // explicit user fields always win
            }
        }
        body
    }

    pub fn usage(u: &Value) -> Value {
        let details = u.get("prompt_tokens_details").cloned().unwrap_or(json!({}));
        let int = |v: Option<&Value>| v.and_then(Value::as_i64).unwrap_or(0);
        let cached = {
            let c = int(details.get("cached_tokens"));
            if c != 0 {
                c
            } else {
                int(u.get("prompt_cache_hit_tokens"))
            }
        };
        let mut out = json!({
            "input_tokens": int(u.get("prompt_tokens")),
            "input_tokens_details": {"cached_tokens": cached,
                "cache_write_tokens": int(details.get("cache_write_tokens"))},
            "output_tokens": int(u.get("completion_tokens")),
            "output_tokens_details": {
                "reasoning_tokens": int(u.get("completion_tokens_details").and_then(|d| d.get("reasoning_tokens")))},
        });
        if let Some(c) = u.get("cost").filter(|c| c.is_number()) {
            out["cost_usd"] = json!(c.as_f64().unwrap_or(0.0));
        }
        out
    }

    pub fn from_json(data: &Value) -> Value {
        let choice =
            data.get("choices").and_then(Value::as_array).and_then(|a| a.first()).cloned().unwrap_or(json!({}));
        let msg = choice.get("message").cloned().unwrap_or(json!({}));
        let mut out = Map::new();
        out.insert("role".into(), json!("assistant"));
        out.insert("content".into(), msg.get("content").filter(|c| truthy(Some(c))).cloned().unwrap_or(json!("")));
        if truthy(msg.get("tool_calls")) {
            out.insert("tool_calls".into(), msg["tool_calls"].clone());
        }
        let reasoning = msg
            .get("reasoning_content")
            .filter(|v| truthy(Some(v)))
            .or_else(|| msg.get("reasoning").filter(|v| truthy(Some(v))));
        if let Some(r) = reasoning {
            out.insert("reasoning_content".into(), r.clone());
        }
        if truthy(msg.get("reasoning_details")) {
            out.insert("reasoning_details".into(), msg["reasoning_details"].clone());
        }
        let finish = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("");
        json!({"output": Value::Object(out), "usage": Chat::usage(data.get("usage").unwrap_or(&json!({}))),
               "model": data.get("model").cloned().unwrap_or(Value::Null),
               "status": if finish == "length" { "incomplete" } else { "completed" },
               "refusal": if truthy(msg.get("refusal")) || finish == "content_filter" {
                   json!({"type": "refusal"})
               } else { Value::Null },
               "incomplete_details": if finish == "length" { json!({"reason": "length"}) } else { Value::Null }})
    }

    pub fn read_stream(sse: &mut Sse, hooks: &mut dyn Hooks) -> Result<Value, CallError> {
        let (mut content, mut reasoning) = (String::new(), String::new());
        let mut model = Value::Null;
        let mut finish: Option<String> = None;
        let mut reasoning_details: Vec<Value> = vec![];
        let mut calls: BTreeMap<i64, Value> = BTreeMap::new();
        let mut usage = json!({});
        let (mut done, mut started_reasoning, mut refused) = (false, false, false);
        while let Some((_event, data)) = sse.next_event()? {
            if data.trim() == "[DONE]" {
                done = true;
                break;
            }
            let chunk: Value = match serde_json::from_str(&data) {
                Ok(c) => c,
                Err(_) => continue,
            };
            if truthy(chunk.get("error")) {
                let err = if chunk["error"].is_object() {
                    chunk["error"].clone()
                } else {
                    json!({"message": chunk["error"].to_string()})
                };
                let code = err.get("code").or_else(|| err.get("type")).and_then(Value::as_str).map(str::to_string);
                return Err(CallError::stream_failure(code, pyjson::dumps(&json!({"error": err}))));
            }
            if truthy(chunk.get("model")) {
                model = chunk["model"].clone();
            }
            if truthy(chunk.get("usage")) {
                usage = chunk["usage"].clone();
            }
            for choice in chunk.get("choices").and_then(Value::as_array).cloned().unwrap_or_default() {
                let delta = choice.get("delta").cloned().unwrap_or(json!({}));
                refused = refused || truthy(delta.get("refusal"));
                if truthy(delta.get("reasoning_details")) {
                    merge_stream_list(&mut reasoning_details, &delta["reasoning_details"]);
                }
                let piece = delta
                    .get("reasoning_content")
                    .filter(|v| truthy(Some(v)))
                    .or_else(|| delta.get("reasoning").filter(|v| truthy(Some(v))));
                if let Some(Value::String(p)) = piece {
                    if !started_reasoning {
                        started_reasoning = true;
                        hooks.on_stream("response.reasoning_summary_part.added", &json!({}))?;
                    }
                    reasoning += p;
                    hooks.on_stream("response.reasoning_summary_text.delta", &json!({"delta": p}))?;
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str).filter(|c| !c.is_empty()) {
                    content += c;
                    hooks.on_stream("response.output_text.delta", &json!({"delta": c}))?;
                }
                for tc in delta.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default() {
                    let idx = tc.get("index").and_then(Value::as_i64).unwrap_or(calls.len() as i64);
                    let slot = calls.entry(idx).or_insert_with(
                        || json!({"id": null, "type": "function", "function": {"name": "", "arguments": ""}}),
                    );
                    if truthy(tc.get("id")) {
                        slot["id"] = tc["id"].clone();
                    }
                    let f = tc.get("function").cloned().unwrap_or(json!({}));
                    let name = slot["function"]["name"].as_str().unwrap_or("").to_string()
                        + f.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = slot["function"]["arguments"].as_str().unwrap_or("").to_string()
                        + f.get("arguments").and_then(Value::as_str).unwrap_or("");
                    slot["function"]["name"] = json!(name);
                    slot["function"]["arguments"] = json!(args);
                    // Keep vendor tool-call fields (e.g. Gemini `extra_content.google.thought_signature`).
                    if let Some(o) = tc.as_object() {
                        for (k, v) in o {
                            if ["index", "id", "type", "function"].contains(&k.as_str()) || v.is_null() {
                                continue;
                            }
                            match (v, slot.get(k)) {
                                (Value::Object(new), Some(Value::Object(old))) => {
                                    let mut merged = old.clone();
                                    merged.extend(new.clone());
                                    slot[k] = Value::Object(merged);
                                }
                                _ => slot[k] = v.clone(),
                            }
                        }
                    }
                }
                if let Some(f) = choice.get("finish_reason").and_then(Value::as_str).filter(|f| !f.is_empty()) {
                    finish = Some(f.to_string());
                }
            }
        }
        if !done && finish.is_none() {
            return Err(CallError::StreamInterrupted("the stream ended before its final chunk".into()));
        }
        if started_reasoning {
            hooks.on_stream("response.reasoning_summary_part.done", &json!({}))?;
        }
        hooks.on_stream("response.output_item.done", &json!({}))?;
        hooks.on_stream("response.completed", &json!({}))?;
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert(
            "content".into(),
            if !content.is_empty() {
                json!(content)
            } else if !calls.is_empty() {
                json!("")
            } else {
                Value::Null
            },
        );
        if !calls.is_empty() {
            let list: Vec<Value> = calls
                .into_values()
                .enumerate()
                .map(|(n, mut c)| {
                    if !truthy(c.get("id")) {
                        c["id"] = json!(format!("call_{n}"));
                    }
                    c
                })
                .collect();
            msg.insert("tool_calls".into(), Value::Array(list));
        }
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(reasoning));
        }
        if !reasoning_details.is_empty() {
            msg.insert("reasoning_details".into(), Value::Array(reasoning_details));
        }
        let finish = finish.unwrap_or_default();
        Ok(json!({"output": Value::Object(msg), "usage": Chat::usage(&usage), "model": model,
                  "status": if finish == "length" { "incomplete" } else { "completed" },
                  "refusal": if refused || finish == "content_filter" {
                      json!({"type": "refusal"})
                  } else { Value::Null },
                  "incomplete_details": if finish == "length" { json!({"reason": "length"}) } else { Value::Null }}))
    }

    fn post_once(
        &self,
        req: &Request,
        url: &str,
        headers: &[(String, String)],
        hooks: &mut dyn Hooks,
    ) -> Result<Value, CallError> {
        let body = self.body(req);
        hooks.sending(&body, "messages", &[]);
        match post(hooks, url, headers, &body)? {
            Answer::Stream(mut s) => {
                let ra = s.retry_after;
                let mut sse = Sse::new(&mut s);
                Chat::read_stream(&mut sse, hooks).map_err(|e| with_header_retry(e, ra))
            }
            Answer::Json(v) => {
                // A service that ignored "stream" answers with one JSON response, which must be a finished one.
                let data = check_json_reply(v, |d| {
                    d.get("choices")
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .map(|c| {
                            c.get("message").map(Value::is_object).unwrap_or(false)
                                && !c.get("finish_reason").map(Value::is_null).unwrap_or(true)
                        })
                        .unwrap_or(false)
                })?;
                Ok(Chat::from_json(&data))
            }
        }
    }
}

impl Provider for Chat {
    fn name(&self) -> &'static str {
        super::CHAT
    }
    fn api_base(&self) -> &'static str {
        "" // no default: set api_base for the service you use
    }
    fn api_key_env(&self) -> &'static str {
        "OPENAI_API_KEY"
    }
    fn image_part(&self) -> &'static str {
        "an image_url part"
    }

    fn user(&self, parts: &[Value]) -> Value {
        if parts.iter().all(|p| p.get("type").and_then(Value::as_str) == Some("input_text")) {
            let text: String = parts.iter().map(|p| p.get("text").and_then(Value::as_str).unwrap_or("")).collect();
            return json!({"role": "user", "content": text});
        }
        let content: Vec<Value> = parts
            .iter()
            .map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("input_image") {
                    json!({"type": "image_url",
                        "image_url": {"url": p.get("image_url").cloned().unwrap_or(Value::Null)}})
                } else {
                    json!({"type": "text", "text": p.get("text").and_then(Value::as_str).unwrap_or("")})
                }
            })
            .collect();
        json!({"role": "user", "content": content})
    }

    fn note(&self, text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn tool_result(&self, call_id: &str, output: &str) -> Value {
        json!({"role": "tool", "tool_call_id": call_id, "content": output})
    }

    /// Missing tool messages go right after their assistant message, which must be followed by tool messages.
    fn pair_calls(&self, items: &mut Vec<Value>, text: &str) -> usize {
        let missing: std::collections::HashSet<String> = self.open_calls(items).into_iter().collect();
        let mut added = 0;
        let mut i = 0;
        while i < items.len() {
            let ids: Vec<String> = if items[i].get("role").and_then(Value::as_str) == Some("assistant") {
                items[i]
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|c| c.get("id").and_then(Value::as_str)).map(str::to_string).collect())
                    .unwrap_or_default()
            } else {
                vec![]
            };
            let new: Vec<Value> = ids
                .iter()
                .filter(|c| missing.contains(*c))
                .map(|c| json!({"role": "tool", "tool_call_id": c, "content": text}))
                .collect();
            let n = new.len();
            for (k, v) in new.into_iter().enumerate() {
                items.insert(i + 1 + k, v);
            }
            added += n;
            i += 1 + n;
        }
        added
    }

    fn digest(&self, resp: &Value, keep_reasoning: bool) -> (Vec<Value>, Vec<Call>, String) {
        let mut msg = resp
            .get("output")
            .filter(|o| truthy(Some(o)))
            .cloned()
            .unwrap_or(json!({"role": "assistant", "content": ""}));
        if !keep_reasoning {
            if let Some(m) = msg.as_object_mut() {
                for k in REASONING_KEYS {
                    m.remove(*k);
                }
            }
        }
        let calls = msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|c| Call {
                        call_id: c.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                        name: c
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        arguments: c
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("{}")
                            .to_string(),
                        invalid: None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let text = text_of(msg.get("content").unwrap_or(&Value::Null));
        (vec![msg], calls, text)
    }

    fn open_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: std::collections::HashSet<&str> = items
            .iter()
            .filter(|i| i.get("role").and_then(Value::as_str) == Some("tool"))
            .filter_map(|i| i.get("tool_call_id").and_then(Value::as_str))
            .collect();
        items
            .iter()
            .filter(|i| i.get("role").and_then(Value::as_str) == Some("assistant"))
            .flat_map(|i| i.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default())
            .filter_map(|c| c.get("id").and_then(Value::as_str).map(str::to_string))
            .filter(|c| !answered.contains(c.as_str()))
            .collect()
    }

    fn strip_images(&self, items: &mut [Value]) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            if let Some(Value::Array(content)) = it.get_mut("content") {
                for part in content.iter_mut() {
                    if matches!(part.get("type").and_then(Value::as_str), Some("image_url" | "input_image" | "image")) {
                        removed += 1;
                        *part = json!({"type": "text", "text": IMAGE_REMOVED});
                    }
                }
            }
        }
        removed
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut removed = 0;
        for it in items.iter_mut() {
            if let Some(m) = it.as_object_mut() {
                for k in REASONING_KEYS {
                    if m.remove(*k).is_some() {
                        removed += 1;
                    }
                }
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
        let base = req.cfg.get("api_base").and_then(Value::as_str).unwrap_or("").to_string();
        if base.is_empty() {
            return Err(CallError::Http {
                status: 400,
                body: pyjson::dumps(
                    &json!({"error": {"message": "openai-chat needs api_base, e.g. https://openrouter.ai/api/v1"}}),
                ),
                retry_after: None,
            });
        }
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if let Some(t) = token {
            headers.push(("Authorization".into(), format!("Bearer {t}")));
        }
        if host_of(&base).contains("openrouter.ai") {
            headers.push(("x-session-id".into(), super::responses::uuid_form(req.session_id)));
        }
        let url = format!("{}/chat/completions", base.trim_end_matches('/'));
        match self.post_once(req, &url, &headers, hooks) {
            Err(CallError::Http { status: 400, body, .. })
                if body.contains("stream_options") && !*req.no_stream_options =>
            {
                *req.no_stream_options = true;
                self.post_once(req, &url, &headers, hooks)
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_fields_per_service() {
        let e = json!("high");
        assert_eq!(
            effort_fields(&e, "openrouter.ai", "x"),
            json!({"reasoning": {"effort": "high"}}).as_object().unwrap().clone()
        );
        assert_eq!(
            effort_fields(&e, "api.deepseek.com", "deepseek-v4-pro"),
            json!({"thinking": {"type": "enabled"}, "reasoning_effort": "high"}).as_object().unwrap().clone()
        );
        assert_eq!(
            effort_fields(&json!("none"), "api.deepseek.com", "deepseek-chat"),
            json!({"thinking": {"type": "disabled"}}).as_object().unwrap().clone()
        );
        assert_eq!(
            effort_fields(&e, "api.z.ai", "glm-5.3"),
            json!({"thinking": {"type": "enabled"}, "reasoning_effort": "high"}).as_object().unwrap().clone()
        );
        assert!(effort_fields(&json!("none"), "generativelanguage.googleapis.com", "gemini-4-neon").is_empty());
        assert!(effort_fields(&Value::Null, "x", "gpt-6").is_empty());
        assert!(effort_fields(&e, "localhost", "llama3").is_empty());
    }

    #[test]
    fn reasoning_is_sent_back_where_expected() {
        assert_eq!(sends_reasoning(&json!("auto"), "api.deepseek.com", "deepseek-chat", &[]), (true, true));
        assert_eq!(sends_reasoning(&json!("auto"), "localhost", "llama", &[]), (false, false));
        assert_eq!(sends_reasoning(&json!(false), "api.deepseek.com", "x", &[]), (false, false));
    }

    #[test]
    fn mistral_ids_are_nine_alphanumerics() {
        let mut m = HashMap::new();
        let a = mistral_id("call_abc|def-123456", &mut m);
        assert_eq!(a.len(), 9);
        assert!(a.chars().all(|c| c.is_alphanumeric()));
        assert_eq!(mistral_id("call_abc|def-123456", &mut m), a);
    }

    #[test]
    fn pair_calls_inserts_after_assistant() {
        let mut items = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a"}, {"id": "b"}]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "x"}),
        ];
        assert_eq!(Chat.pair_calls(&mut items, "lost"), 1);
        assert_eq!(items[1]["tool_call_id"], "b");
    }

    #[test]
    fn user_message_is_a_string_without_images() {
        assert_eq!(
            Chat.user(&[json!({"type": "input_text", "text": "a"}), json!({"type": "input_text", "text": "b"})]),
            json!({"role": "user", "content": "ab"})
        );
    }

    #[test]
    fn normalize_nested_image_url() {
        let items =
            vec![json!({"role": "user", "content": [{"type": "image_url", "image_url": {"image_url": {"url": "data:x",
                "detail": "low"}}}]})];
        let out = normalize_parts(&items);
        assert_eq!(out[0]["content"][0], json!({"type": "image_url", "image_url": {"url": "data:x", "detail": "low"}}));
    }

    #[test]
    fn responses_text_parts_become_plain_text_parts() {
        // Upstream #239: a model that edits its transcript may write the text parts of the Responses API.
        let items = vec![
            json!({"role": "user", "content": [
                {"type": "input_text", "text": "look", "cache_control": {"type": "ephemeral"}},
                {"type": "input_image", "image_url": "data:x"}]}),
            json!({"role": "assistant", "content": [{"type": "output_text", "text": "seen", "annotations": []}]}),
            json!({"role": "user", "content": [{"type": "input_text", "text": 1}, {"type": "text", "text": "t"}]}),
        ];
        let out = normalize_parts(&items);
        assert_eq!(
            out[0]["content"],
            json!([{"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
                {"type": "image_url", "image_url": {"url": "data:x"}}])
        );
        assert_eq!(out[1]["content"], json!([{"type": "text", "text": "seen"}]));
        assert_eq!(out[2]["content"], items[2]["content"], "not a known wrapper: sent as it is");
    }
}
