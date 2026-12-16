//! Switching APIs mid-session (/model across Responses, Anthropic Messages and Chat Completions): a transcript in one
//! API's format as another's. Reasoning only verifies for the model that wrote it, so it is left out.

use super::{chat::Chat, data_url, plain, Provider, ANTHROPIC, CHAT, RESPONSES};
use crate::pyjson;
use crate::runtime::imagefiles;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

const OTHER_URL_IMAGE: &str =
    "[harness] an image that was not inline data was left out when the transcript changed format";

fn ty(v: &Value) -> &str {
    v.get("type").and_then(Value::as_str).unwrap_or("")
}

fn role(v: &Value) -> &str {
    v.get("role").and_then(Value::as_str).unwrap_or("")
}

/// Anthropic rejects tool_use IDs outside `^[a-zA-Z0-9_-]{1,64}$` (Responses IDs may have `|` or >64 chars).
fn anthropic_id(raw: &Value, mapping: &mut HashMap<String, String>) -> String {
    static OK: OnceLock<Regex> = OnceLock::new();
    let s = raw.as_str().unwrap_or("").to_string();
    if let Some(v) = mapping.get(&s) {
        return v.clone();
    }
    let ok = OK.get_or_init(|| Regex::new(r"^[a-zA-Z0-9_-]{1,64}$").unwrap());
    if ok.is_match(&s) && !mapping.values().any(|v| *v == s) {
        mapping.insert(s.clone(), s.clone());
        return s;
    }
    let stem: String =
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).take(48).collect();
    let stem = stem.trim_matches('_');
    let stem = if stem.is_empty() { "call" } else { stem };
    let cand: String = format!("{stem}_{}", &crate::util::sha_hex(s.as_bytes())[..12]).chars().take(64).collect();
    mapping.insert(s, cand.clone());
    cand
}

fn anthropic_parts(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) => {
            if s.is_empty() {
                vec![]
            } else {
                vec![json!({"type": "text", "text": s})]
            }
        }
        Value::Array(a) => {
            let mut out = vec![];
            for p in a {
                match ty(p) {
                    "input_text" | "output_text" | "text" if crate::util::truthy(p.get("text")) => {
                        out.push(json!({"type": "text", "text": p["text"]}))
                    }
                    "refusal" if crate::util::truthy(p.get("refusal")) => {
                        out.push(json!({"type": "text", "text": p["refusal"]}))
                    }
                    "input_image" | "image_url" => {
                        let url = match p.get("image_url") {
                            Some(Value::Object(u)) => u.get("url").and_then(Value::as_str).unwrap_or("").to_string(),
                            Some(Value::String(u)) => u.clone(),
                            _ => String::new(),
                        };
                        out.push(match data_url(&url) {
                            None if url.starts_with(imagefiles::PREFIX) => {
                                json!({"type": "image", "source": {"type": "url", "url": url}})
                            }
                            Some((m, d)) => {
                                json!({"type": "image", "source": {"type": "base64", "media_type": m, "data": d}})
                            }
                            None => json!({"type": "text", "text": OTHER_URL_IMAGE}),
                        });
                    }
                    _ => {}
                }
            }
            out
        }
        _ => vec![],
    }
}

/// A Responses transcript as Messages API messages.
pub fn to_anthropic(items: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = vec![];
    let mut ids = HashMap::new();
    fn push(out: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
        if blocks.is_empty() {
            return;
        }
        if role == "assistant" {
            if let Some(last) = out.last_mut() {
                if last["role"] == "assistant" {
                    last["content"].as_array_mut().unwrap().extend(blocks);
                    return;
                }
            }
        }
        out.push(json!({"role": role, "content": blocks}));
    }
    for it in items {
        match ty(it) {
            "function_call" => {
                let inp: Value = serde_json::from_str(
                    it.get("arguments").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("{}"),
                )
                .unwrap_or(json!({}));
                let id = anthropic_id(it.get("call_id").unwrap_or(&Value::Null), &mut ids);
                push(
                    &mut out,
                    "assistant",
                    vec![json!({"type": "tool_use", "id": id, "name": it.get("name").cloned().unwrap_or(Value::Null),
                    "input": if inp.is_object() { inp } else { json!({}) }})],
                );
            }
            "function_call_output" => {
                let o = it.get("output").cloned().unwrap_or(Value::Null);
                let content = if o.is_string() {
                    o
                } else {
                    let parts = anthropic_parts(&o);
                    if parts.is_empty() {
                        json!("")
                    } else {
                        Value::Array(parts)
                    }
                };
                let id = anthropic_id(it.get("call_id").unwrap_or(&Value::Null), &mut ids);
                push(&mut out, "user", vec![json!({"type": "tool_result", "tool_use_id": id, "content": content})]);
            }
            "reasoning" => continue,
            _ => match role(it) {
                "developer" | "system" => {
                    out.push(json!({"role": "system", "content": plain(it.get("content").unwrap_or(&Value::Null))}))
                }
                r @ ("user" | "assistant") => {
                    push(&mut out, r, anthropic_parts(it.get("content").unwrap_or(&Value::Null)))
                }
                _ => {}
            },
        }
    }
    out
}

fn responses_parts(blocks: &[Value]) -> Vec<Value> {
    let mut out = vec![];
    for b in blocks {
        match ty(b) {
            "text" | "input_text" | "output_text" if crate::util::truthy(b.get("text")) => {
                out.push(json!({"type": "input_text", "text": b["text"]}))
            }
            "image" => {
                let src = b.get("source").cloned().unwrap_or(json!({}));
                let url = src.get("url").and_then(Value::as_str).unwrap_or("");
                if ty(&src) == "url" && url.starts_with(imagefiles::PREFIX) {
                    out.push(json!({"type": "input_image", "image_url": url}));
                    continue;
                }
                out.push(if src.get("type").and_then(Value::as_str) == Some("base64") {
                    let media = src
                        .get("media_type")
                        .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| pyjson::dumps(v)))
                        .unwrap_or("None".into());
                    let data = src
                        .get("data")
                        .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| pyjson::dumps(v)))
                        .unwrap_or("None".into());
                    json!({"type": "input_image", "image_url": format!("data:{media};base64,{data}")})
                } else {
                    json!({"type": "input_text", "text": OTHER_URL_IMAGE})
                });
            }
            "image_url" => {
                let url = match b.get("image_url") {
                    Some(Value::Object(u)) => u.get("url").cloned().unwrap_or(Value::Null),
                    Some(other) => other.clone(),
                    None => Value::Null,
                };
                if crate::util::truthy(Some(&url)) {
                    out.push(json!({"type": "input_image",
                        "image_url": url.as_str().map(str::to_string).unwrap_or_else(|| url.to_string())}));
                }
            }
            "input_image" if crate::util::truthy(b.get("image_url")) => {
                let u = &b["image_url"];
                out.push(json!({"type": "input_image",
                    "image_url": u.as_str().map(str::to_string).unwrap_or_else(|| u.to_string())}));
            }
            _ => {}
        }
    }
    out
}

/// A Messages API transcript as Responses items. An image inside a tool result follows the output as a user message.
pub fn to_responses(items: &[Value]) -> Vec<Value> {
    let mut out = vec![];
    for it in items {
        let c = it.get("content").cloned().unwrap_or(Value::Null);
        if role(it) == "system" {
            out.push(
                json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": plain(&c)}]}),
            );
            continue;
        }
        let blocks: Vec<Value> = match &c {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(a) => a.iter().filter(|b| b.is_object()).cloned().collect(),
            _ => vec![],
        };
        match role(it) {
            "assistant" => {
                let mut texts: Vec<Value> = vec![];
                for b in &blocks {
                    if ty(b) == "text" && crate::util::truthy(b.get("text")) {
                        texts.push(json!({"type": "output_text", "text": b["text"]}));
                    } else if ty(b) == "tool_use" {
                        if !texts.is_empty() {
                            out.push(
                                json!({"type": "message", "role": "assistant", "content": std::mem::take(&mut texts)}),
                            );
                        }
                        let input =
                            b.get("input").filter(|v| crate::util::truthy(Some(v))).cloned().unwrap_or(json!({}));
                        out.push(
                            json!({"type": "function_call", "call_id": b.get("id").cloned().unwrap_or(Value::Null),
                                        "name": b.get("name").cloned().unwrap_or(Value::Null),
                                            "arguments": pyjson::dumps(&input)}),
                        );
                    }
                }
                if !texts.is_empty() {
                    out.push(json!({"type": "message", "role": "assistant", "content": texts}));
                }
            }
            "user" => {
                let mut parts = vec![];
                for b in &blocks {
                    if ty(b) == "tool_result" {
                        let rc = b.get("content").cloned().unwrap_or(Value::Null);
                        let (sub, text) = match &rc {
                            Value::Array(a) => (responses_parts(a), plain(&rc)),
                            Value::String(s) => (vec![], s.clone()),
                            Value::Null => (vec![], String::new()),
                            other => (vec![], other.to_string()),
                        };
                        out.push(json!({"type": "function_call_output",
                            "call_id": b.get("tool_use_id").cloned().unwrap_or(Value::Null), "output": text}));
                        let images: Vec<Value> = sub.into_iter().filter(|p| p["type"] == "input_image").collect();
                        if !images.is_empty() {
                            out.push(json!({"type": "message", "role": "user", "content": images}));
                        }
                    } else {
                        parts.extend(responses_parts(std::slice::from_ref(b)));
                    }
                }
                if !parts.is_empty() {
                    out.push(json!({"type": "message", "role": "user", "content": parts}));
                }
            }
            _ => {}
        }
    }
    out
}

/// A Responses transcript as Chat Completions messages.
pub fn responses_to_chat(items: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = vec![];
    let chat = Chat;
    for it in items {
        match ty(it) {
            "reasoning" => continue,
            "function_call" => {
                let call = json!({"id": it.get("call_id").cloned().unwrap_or(Value::Null), "type": "function",
                    "function": {"name": it.get("name").and_then(Value::as_str).unwrap_or(""),
                                 "arguments": it.get("arguments").and_then(Value::as_str)
                                     .filter(|s| !s.is_empty()).unwrap_or("{}")}});
                if let Some(last) = out.last_mut().filter(|l| role(l) == "assistant") {
                    let m = last.as_object_mut().unwrap();
                    m.entry("tool_calls").or_insert(json!([])).as_array_mut().unwrap().push(call);
                } else {
                    out.push(json!({"role": "assistant", "content": "", "tool_calls": [call]}));
                }
            }
            "function_call_output" => {
                let o = it.get("output").cloned().unwrap_or(Value::Null);
                let content = if o.is_string() { o } else { json!(plain(&o)) };
                out.push(json!({"role": "tool", "tool_call_id": it.get("call_id").cloned().unwrap_or(Value::Null),
                    "content": content}));
            }
            _ => match role(it) {
                "developer" | "system" => out.push(chat.note(&plain(it.get("content").unwrap_or(&Value::Null)))),
                "user" => {
                    let c = it.get("content").cloned().unwrap_or(Value::Null);
                    out.push(match &c {
                        Value::String(_) => json!({"role": "user", "content": c}),
                        Value::Array(a) => chat.user(&responses_parts(a)),
                        _ => chat.user(&[]),
                    });
                }
                "assistant" => {
                    let text = plain(it.get("content").unwrap_or(&Value::Null));
                    if !text.is_empty() {
                        match out.last_mut() {
                            Some(last) if role(last) == "assistant" && !crate::util::truthy(last.get("tool_calls")) => {
                                let prev = last.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                                last["content"] = json!(prev + &text);
                            }
                            _ => out.push(json!({"role": "assistant", "content": text})),
                        }
                    }
                }
                _ => {}
            },
        }
    }
    out
}

/// A Chat Completions transcript as Responses items. Vendor-specific reasoning fields are left out.
pub fn chat_to_responses(items: &[Value]) -> Vec<Value> {
    let mut out = vec![];
    for it in items {
        let c = it.get("content").cloned().unwrap_or(Value::Null);
        match role(it) {
            "system" | "developer" => out.push(
                json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": plain(&c)}]}),
            ),
            "user" => {
                let parts = match &c {
                    Value::String(s) => vec![json!({"type": "input_text", "text": s})],
                    Value::Array(a) => responses_parts(a),
                    _ => vec![],
                };
                if !parts.is_empty() {
                    out.push(json!({"type": "message", "role": "user", "content": parts}));
                }
            }
            "assistant" => {
                let text = plain(&c);
                if !text.is_empty() {
                    out.push(json!({"type": "message", "role": "assistant", "content": [{"type": "output_text",
                        "text": text}]}));
                }
                for tc in it.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default() {
                    let f = tc.get("function").cloned().unwrap_or(json!({}));
                    out.push(json!({"type": "function_call", "call_id": tc.get("id").cloned().unwrap_or(Value::Null),
                        "name": f.get("name").cloned().unwrap_or(Value::Null),
                        "arguments": f.get("arguments").and_then(Value::as_str)
                            .filter(|s| !s.is_empty()).unwrap_or("{}")}));
                }
            }
            "tool" => {
                let output = if c.is_string() { c.clone() } else { json!(plain(&c)) };
                out.push(json!({"type": "function_call_output",
                    "call_id": it.get("tool_call_id").cloned().unwrap_or(Value::Null), "output": output}));
            }
            _ => {}
        }
    }
    out
}

/// `items` in the transcript format of `dst`, or None when `src` or `dst` is unknown.
pub fn convert(items: &[Value], src: &str, dst: &str) -> Option<Vec<Value>> {
    let known = [RESPONSES, ANTHROPIC, CHAT, super::COPILOT];
    if !known.contains(&src) || !known.contains(&dst) {
        return None;
    }
    if src == dst {
        return Some(items.to_vec());
    }
    let resp = match src {
        RESPONSES => items.to_vec(),
        ANTHROPIC => to_responses(items),
        _ => chat_to_responses(items),
    };
    Some(match dst {
        RESPONSES => resp,
        ANTHROPIC => to_anthropic(&resp),
        _ => responses_to_chat(&resp),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn responses_transcript() -> Vec<Value> {
        vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]}),
            json!({"type": "reasoning", "encrypted_content": "x"}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}),
            json!({"type": "function_call", "call_id": "call|1", "name": "bash", "arguments": "{\"command\": \"ls\"}"}),
            json!({"type": "function_call_output", "call_id": "call|1", "output": "a\nb"}),
            json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "[harness] turn \
                1"}]}),
        ]
    }

    #[test]
    fn responses_to_anthropic_and_back() {
        let a = convert(&responses_transcript(), RESPONSES, ANTHROPIC).unwrap();
        assert_eq!(a.len(), 4);
        assert_eq!(a[1]["content"][0], json!({"type": "text", "text": "ok"}));
        let id = a[1]["content"][1]["id"].as_str().unwrap();
        assert!(Regex::new(r"^[a-zA-Z0-9_-]{1,64}$").unwrap().is_match(id));
        assert_eq!(a[2]["content"][0]["tool_use_id"], id);
        assert_eq!(a[3], json!({"role": "system", "content": "[harness] turn 1"}));
        let back = convert(&a, ANTHROPIC, RESPONSES).unwrap();
        assert_eq!(back[2]["type"], "function_call");
        assert_eq!(back[2]["arguments"], "{\"command\": \"ls\"}");
        assert_eq!(back[3]["output"], "a\nb");
    }

    #[test]
    fn responses_to_chat_groups_calls() {
        let c = convert(&responses_transcript(), RESPONSES, CHAT).unwrap();
        assert_eq!(c[1]["role"], "assistant");
        assert_eq!(c[1]["content"], "ok");
        assert_eq!(c[1]["tool_calls"][0]["id"], "call|1");
        assert_eq!(c[2]["role"], "tool");
        assert_eq!(c[3], json!({"role": "user", "content": "[harness] turn 1"}));
        let back = chat_to_responses(&c);
        assert_eq!(back[2]["type"], "function_call");
    }

    #[test]
    fn unknown_formats() {
        assert!(convert(&[], "x", RESPONSES).is_none());
    }
}
