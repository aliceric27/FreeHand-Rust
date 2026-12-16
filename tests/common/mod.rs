//! A fake model server on 127.0.0.1 for the offline tests: it records each request and answers with scripted
//! replies (server-sent event streams or error statuses). No real API is called.
#![allow(dead_code)]

use freehand::runtime::agent::Agent;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const KEY_ENV: &str = "FH_TEST_KEY";
pub const KEY: &str = "test-key-not-a-secret";

/// One FREEHAND_HOME for the whole test binary (the variable is process-wide), and the fake key.
pub fn setup() -> &'static Path {
    static HOME: OnceLock<PathBuf> = OnceLock::new();
    HOME.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap().keep();
        std::env::set_var("FREEHAND_HOME", &dir);
        std::env::set_var(KEY_ENV, KEY);
        dir
    })
}

#[derive(Debug, Clone)]
pub struct Req {
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl Req {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

pub enum Reply {
    Sse(String),
    Status(u16, String),
    /// A stream of `head` and then only `beat`, every 20 ms, until the client hangs up (or for 12 s).
    Stall {
        head: String,
        beat: &'static str,
    },
    /// A stream whose parts come 150 ms apart, with `beat` in between.
    Slow {
        parts: Vec<String>,
        beat: &'static str,
    },
}

const STREAM_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";

/// How prompt-cache keep-alives (max_tokens 0) are answered.
pub enum Keepalive {
    Status(u16, String),
    /// No answer for 5 s.
    Silent,
}

pub struct Fake {
    pub base: String,
    pub requests: Arc<Mutex<Vec<Req>>>,
    /// Prompt-cache keep-alives are answered beside the script and collected here.
    pub keepalives: Arc<Mutex<Vec<Req>>>,
    pub on_keepalive: Arc<Mutex<Keepalive>>,
    /// How many stalled streams the client gave up.
    pub hung_up: Arc<AtomicUsize>,
}

fn stall(stream: &mut TcpStream, head: &str, beat: &str) -> bool {
    let end = Instant::now() + Duration::from_secs(12);
    let mut sent = stream.write_all(format!("{STREAM_HEAD}{head}").as_bytes());
    while sent.is_ok() && Instant::now() < end {
        sent = stream.write_all(beat.as_bytes());
        std::thread::sleep(Duration::from_millis(20));
    }
    sent.is_err()
}

fn slow(stream: &mut TcpStream, parts: &[String], beat: &str) {
    let _ = stream.write_all(STREAM_HEAD.as_bytes());
    for part in parts {
        let _ = stream.write_all(part.as_bytes());
        for _ in 0..2 {
            let _ = stream.write_all(beat.as_bytes());
            std::thread::sleep(Duration::from_millis(75));
        }
    }
}

/// Serve the scripted replies, one per request, in order.
pub fn serve(replies: Vec<Reply>) -> Fake {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(vec![]));
    let seen = requests.clone();
    let keepalives = Arc::new(Mutex::new(vec![]));
    let pings = keepalives.clone();
    let on_keepalive = Arc::new(Mutex::new(Keepalive::Status(200, keepalive_usage(5, 0, 995))));
    let answer = on_keepalive.clone();
    let hung_up = Arc::new(AtomicUsize::new(0));
    let gave_up = hung_up.clone();
    std::thread::spawn(move || {
        let mut replies = replies.into_iter();
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            if reader.read_line(&mut first).is_err() {
                continue;
            }
            let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
            let mut headers = vec![];
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let line = line.trim_end();
                if line.is_empty() {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    headers.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            let len: usize = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .map(|(_, v)| v.parse().unwrap())
                .unwrap_or(0);
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            if body["max_tokens"] == 0 {
                pings.lock().unwrap().push(Req { path, headers, body });
                match &*answer.lock().unwrap() {
                    Keepalive::Status(code, text) => {
                        let _ = stream.write_all(json_reply(*code, text).as_bytes());
                    }
                    Keepalive::Silent => {
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_secs(5));
                            drop(stream);
                        });
                    }
                }
                continue;
            }
            seen.lock().unwrap().push(Req { path, headers, body });
            let out = match replies.next() {
                Some(Reply::Stall { head, beat }) => {
                    if stall(&mut stream, &head, beat) {
                        gave_up.fetch_add(1, Ordering::SeqCst);
                    }
                    continue;
                }
                Some(Reply::Slow { parts, beat }) => {
                    slow(&mut stream, &parts, beat);
                    continue;
                }
                Some(Reply::Sse(text)) => format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: \
                    close\r\n\r\n{text}"
                ),
                Some(Reply::Status(code, text)) => json_reply(code, &text),
                None => "HTTP/1.1 500 Error\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_string(),
            };
            let _ = stream.write_all(out.as_bytes());
            let _ = stream.flush();
        }
    });
    Fake { base, requests, keepalives, on_keepalive, hung_up }
}

fn json_reply(code: u16, text: &str) -> String {
    format!(
        "HTTP/1.1 {code} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
            Connection: close\r\n\r\n{text}",
        text.len()
    )
}

/// The Messages API's answer to a request with max_tokens 0.
pub fn keepalive_usage(input: i64, written: i64, read: i64) -> String {
    json!({"id": "msg_k", "type": "message", "role": "assistant", "model": "m", "content": [],
        "stop_reason": "max_tokens", "stop_sequence": null, "usage": {"input_tokens": input,
        "cache_creation_input_tokens": written, "cache_read_input_tokens": read, "output_tokens": 0}})
    .to_string()
}

pub fn sse(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}\n\n")).collect()
}

pub fn usage() -> Value {
    json!({"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 200}, "output_tokens": 50,
           "output_tokens_details": {"reasoning_tokens": 10}})
}

pub fn responses_call(call_id: &str, command: &str) -> Reply {
    let args = json!({"command": command, "description": "Run a test command"}).to_string();
    Reply::Sse(sse(&[
        json!({"type": "response.output_item.done", "output_index": 0,
               "item": {"type": "function_call", "id": "fc_1", "call_id": call_id, "name": "bash", "arguments": args}}),
        json!({"type": "response.completed", "response": {"status": "completed", "model": "gpt-6.1-sol",
            "usage": usage()}}),
    ]))
}

pub fn responses_text(text: &str) -> Reply {
    Reply::Sse(sse(&[
        json!({"type": "response.output_text.delta", "delta": text}),
        json!({"type": "response.output_item.done", "output_index": 0,
               "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text",
                   "text": text}]}}),
        json!({"type": "response.completed", "response": {"status": "completed", "model": "gpt-6.1-sol",
            "usage": usage()}}),
    ]))
}

pub fn chat_text(text: &str) -> Reply {
    let chunk = json!({"model": "m", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]});
    Reply::Sse(sse(&[chunk]) + "data: [DONE]\n\n")
}

/// A session directory with the given config (api_base, key variable and workdir filled in).
pub fn session(fake: &Fake, mut config: Value, task: &str) -> (tempfile::TempDir, PathBuf) {
    setup();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("session");
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    let base =
        config.get("api_base").and_then(Value::as_str).map(|s| s.to_string()).unwrap_or(format!("{}/v1", fake.base));
    config["api_base"] = json!(base);
    config["api_key_env"] = json!(KEY_ENV);
    config["workdir"] = json!(work.to_string_lossy());
    config["reasoning_effort"] = json!("low");
    std::fs::write(root.join("config.json"), config.to_string()).unwrap();
    std::fs::write(root.join("prompt.md"), "You are a test agent.\n").unwrap();
    std::fs::write(root.join("task.md"), task).unwrap();
    (tmp, root)
}

pub fn agent(root: &Path) -> Agent {
    let mut a = Agent::new(root).unwrap();
    a.log_to_stderr = false;
    a
}

pub fn transcript(root: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(root.join("transcript.json")).unwrap()).unwrap();
    v["items"].as_array().unwrap().clone()
}

pub fn journal_kinds(root: &Path) -> Vec<String> {
    std::fs::read_to_string(root.join("log/journal.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap()["kind"].as_str().unwrap().to_string())
        .collect()
}

/// A Messages stream whose content blocks arrive whole; tool inputs stream as one JSON delta.
pub fn anthropic_reply(blocks: &[Value], stop: &str) -> Reply {
    anthropic_reply_with(blocks, stop, json!({"input_tokens": 10}), 5)
}

pub fn anthropic_reply_with(blocks: &[Value], stop: &str, usage: Value, output: i64) -> Reply {
    let mut events = vec![json!({"type": "message_start", "message": {"id": "m", "type": "message",
        "role": "assistant", "model": "deepseek-v4-pro", "content": [], "usage": usage}})];
    for (i, b) in blocks.iter().enumerate() {
        if b["type"] == "tool_use" {
            let mut start = b.clone();
            start["input"] = json!({});
            events.push(json!({"type": "content_block_start", "index": i, "content_block": start}));
            events.push(json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta",
                "partial_json": b["input"].to_string()}}));
        } else {
            events.push(json!({"type": "content_block_start", "index": i, "content_block": b}));
        }
        events.push(json!({"type": "content_block_stop", "index": i}));
    }
    events.push(json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": output}}));
    events.push(json!({"type": "message_stop"}));
    Reply::Sse(sse(&events))
}
