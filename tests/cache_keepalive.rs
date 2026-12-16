//! While a command runs longer than the prompt cache lives, the cache is read again so the next call does not have to
//! write the whole context a second time (upstream #715).

mod common;

use common::*;
use freehand::runtime::agent::{Agent, TurnError};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const EACH: f64 = 5.0 * 1e-5 + 995.0 * 1e-6; // one refresh: 5 new tokens, 995 from the cache

fn prices() -> Value {
    json!({"input": 1e-5, "cached_input": 1e-6, "cache_write": 1.25e-5, "output": 5e-5})
}

fn usage(input: i64, written: i64, read: i64) -> Value {
    json!({"input_tokens": input, "cache_creation_input_tokens": written, "cache_read_input_tokens": read})
}

fn bash(n: u32, command: &str) -> Reply {
    bash_with(n, json!({"command": command, "description": "Wait"}), usage(100, 50, 850))
}

fn bash_with(n: u32, input: Value, usage: Value) -> Reply {
    let call = json!({"type": "tool_use", "id": format!("toolu_{n}"), "name": "bash", "input": input});
    anthropic_reply_with(&[call], "tool_use", usage, 40)
}

fn done() -> Reply {
    anthropic_reply_with(&[json!({"type": "text", "text": "done"})], "end_turn", usage(100, 50, 850), 40)
}

fn claude(fake: &Fake, extra: Value) -> (tempfile::TempDir, PathBuf) {
    let mut config = json!({"model": "claude-opus-5-5", "provider": "anthropic", "api_base": fake.base,
        "pricing_per_token": prices(), "cache_keepalive_s": 0.3});
    config.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    session(fake, config, "t")
}

struct Ran {
    fake: Fake,
    agent: Agent,
    root: PathBuf,
    _tmp: tempfile::TempDir,
}

impl Ran {
    fn pings(&self) -> Vec<Value> {
        self.fake.keepalives.lock().unwrap().iter().map(|r| r.body.clone()).collect()
    }
    fn requests(&self) -> Vec<Value> {
        self.fake.requests.lock().unwrap().iter().map(|r| r.body.clone()).collect()
    }
    fn events(&self) -> Vec<Value> {
        events(&self.root)
    }
    fn spent(&self) -> f64 {
        self.agent.meta["cache_keepalive_cost_usd"].as_f64().unwrap()
    }
}

fn events(root: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(root.join("log/journal.jsonl")).unwrap();
    let all = text.lines().map(|l| serde_json::from_str::<Value>(l).unwrap());
    all.filter(|e| e["kind"] == "cache_keepalive").collect()
}

fn run_on(fake: Fake, extra: Value) -> Ran {
    let (tmp, root) = claude(&fake, extra);
    let mut agent = agent(&root);
    assert_eq!(agent.run().unwrap(), 0);
    Ran { fake, agent, root, _tmp: tmp }
}

fn run(replies: Vec<Reply>, extra: Value) -> Ran {
    run_on(serve(replies), extra)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 2e-6 // meta.json keeps six decimals
}

#[test]
fn a_long_command_keeps_the_cache_warm_with_the_last_request_and_no_reply() {
    let r = run(vec![bash(1, "sleep 1.4; echo ready"), done()], json!({}));
    let (requests, pings, events) = (r.requests(), r.pings(), r.events());
    assert_eq!(requests.len(), 2);
    assert!(pings.len() >= 2, "{}", pings.len());
    let same = |body: &Value| {
        let mut b = body.as_object().unwrap().clone();
        b.shift_remove("max_tokens");
        b.shift_remove("stream");
        Value::Object(b).to_string() // the key order too: any difference would write the context again
    };
    for ping in &pings {
        assert_eq!(same(ping), same(&requests[0]));
        assert_eq!(ping["max_tokens"], 0);
        assert!(ping.get("stream").is_none());
    }
    let sent = r.fake.keepalives.lock().unwrap()[0].clone();
    assert_eq!((sent.path.as_str(), sent.header("x-api-key")), ("/v1/messages", Some(KEY)));
    assert_eq!(sent.header("anthropic-version"), Some("2023-06-01"));
    let m = &r.agent.meta;
    assert_eq!(m["model_calls"], 2);
    assert_eq!(m["cache_keepalives"], json!(pings.len()));
    assert_eq!(events.len(), pings.len());
    for e in &events {
        let keys: Vec<&String> = e.as_object().unwrap().keys().skip(3).collect();
        let order = ["ok", "hit", "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "cost_usd"];
        assert_eq!(keys, order, "the key order of the Python journal");
        assert_eq!((&e["ok"], &e["hit"]), (&json!(true), &json!(true)));
        assert_eq!((&e["cached_tokens"], &e["output_tokens"]), (&json!(995), &json!(0)));
    }
    let n = pings.len() as f64;
    assert!(close(r.spent(), n * EACH));
    let calls = 2.0 * (100.0 * 1e-5 + 850.0 * 1e-6 + 50.0 * 1.25e-5 + 40.0 * 5e-5);
    assert!(close(m["cost_usd"].as_f64().unwrap(), calls + n * EACH), "the model sees what it really costs");
    assert_eq!(m["cached_tokens"], json!(2 * 850 + 995 * pings.len()));
    assert_eq!(m["last_context_tokens"], 1000, "a refresh does not change the size of the context");
    assert!(json!(transcript(&r.root)).to_string().contains("ready"));
}

#[test]
fn no_keepalive_for_a_short_command_or_when_turned_off() {
    // an interval that a slow start of the login shell does not reach
    let r = run(vec![bash(1, "echo quick"), done()], json!({"cache_keepalive_s": 20}));
    assert!(r.pings().is_empty() && !r.agent.meta.contains_key("cache_keepalives"));
    for off in [json!(0), Value::Null, json!(300)] {
        let r = run(vec![bash(1, "sleep 0.8"), done()], json!({"cache_keepalive_s": off}));
        assert!(r.pings().is_empty(), "{off}");
    }
}

#[test]
fn a_prompt_too_short_to_be_cached_is_not_refreshed() {
    let wait = json!({"command": "sleep 0.8", "description": "Wait"});
    let script = vec![
        bash_with(1, wait.clone(), usage(900, 0, 0)),
        bash_with(2, wait, usage(100, 4000, 0)), // long enough: from here on there is a cache
        done(),
    ];
    let fake = serve(script);
    *fake.on_keepalive.lock().unwrap() = Keepalive::Status(200, keepalive_usage(5, 0, 4000));
    let r = run_on(fake, json!({}));
    let (pings, events) = (r.pings(), r.events());
    assert!(!pings.is_empty() && pings.len() == events.len());
    assert!(events.iter().all(|e| e["hit"] == true));
    assert!(pings.iter().all(|p| p["messages"] == r.requests()[1]["messages"]), "none for the first request");
}

#[test]
fn a_provider_without_explicit_cache_lifetimes_is_left_alone() {
    let fake = serve(vec![responses_call("call_1", "sleep 0.8"), responses_text("done")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol", "cache_keepalive_s": 0.2}), "t");
    assert_eq!(agent(&root).run().unwrap(), 0);
    assert_eq!(fake.requests.lock().unwrap().len(), 2);
    assert!(events(&root).is_empty());
}

#[test]
fn a_refusal_disables_refreshing_for_the_session() {
    let fake = serve(vec![bash(1, "sleep 0.7"), bash(2, "sleep 0.7"), done()]);
    let refused = r#"{"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: 0"}}"#;
    *fake.on_keepalive.lock().unwrap() = Keepalive::Status(400, refused.into());
    let r = run_on(fake, json!({}));
    assert_eq!(r.pings().len(), 1);
    assert_eq!(r.requests().len(), 3);
    assert_eq!((&r.events()[0]["ok"], &r.events()[0]["status"]), (&json!(false), &json!(400)));
}

#[test]
fn a_miss_or_partial_rewrite_stops_refreshing() {
    for read in [0, 510] {
        let fake = serve(vec![bash(1, "sleep 1.6"), done()]);
        *fake.on_keepalive.lock().unwrap() = Keepalive::Status(200, keepalive_usage(0, 1000 - read, read));
        let r = run_on(fake, json!({}));
        assert_eq!(r.pings().len(), 1);
        assert_eq!(r.events()[0]["hit"], false);
        assert!(close(r.spent(), (1000 - read) as f64 * 1.25e-5 + read as f64 * 1e-6));
    }
}

#[test]
fn it_stops_when_another_read_would_cost_more_than_the_savings() {
    // 900 cached tokens save $0.0018 on a write. One refresh costs $0.001045; a second would lose money.
    let mut p = prices();
    p["cache_write"] = json!(3e-6);
    let r = run(vec![bash(1, "sleep 1.1"), done()], json!({"pricing_per_token": p}));
    assert_eq!(r.pings().len(), 1);
    assert!(close(r.spent(), 0.001045));
}

#[test]
fn a_failed_keepalive_never_fails_the_command() {
    let fake = serve(vec![bash(1, "sleep 1.2; echo fine"), done()]);
    let overloaded = r#"{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}"#;
    *fake.on_keepalive.lock().unwrap() = Keepalive::Status(529, overloaded.into());
    let r = run_on(fake, json!({}));
    let failed = r.events();
    assert_eq!((r.pings().len(), failed.len()), (1, 1));
    assert_eq!((&failed[0]["ok"], &failed[0]["status"]), (&json!(false), &json!(529)));
    assert!(json!(transcript(&r.root)).to_string().contains("fine"));
    assert!(!r.agent.meta.contains_key("cache_keepalives"));
}

#[test]
fn the_timeout_still_kills_a_command_that_is_being_kept_warm() {
    let call = json!({"command": "sleep 30", "description": "Wait", "timeout_s": 1});
    let r = run(vec![bash_with(1, call, usage(100, 50, 850)), done()], json!({"cache_keepalive_max": 1}));
    assert!(json!(transcript(&r.root)).to_string().contains("[killed after 1s timeout]"));
    assert_eq!(r.pings().len(), 1, "cache_keepalive_max");
}

#[test]
fn the_interval_counts_from_the_start_of_the_request() {
    // The reply takes 6 parts x 150 ms, so the refresh is due about 0.4 s into the command, not 1.2 s.
    let Reply::Sse(reply) = bash(1, "sleep 0.9") else { unreachable!() };
    let parts: Vec<String> = reply.split_inclusive("\n\n").map(str::to_string).collect();
    assert_eq!(parts.len(), 6);
    let slow = Reply::Slow { parts, beat: "event: ping\ndata: {\"type\": \"ping\"}\n\n" };
    let r = run(vec![slow, done()], json!({"cache_keepalive_s": 1.2}));
    assert_eq!(r.pings().len(), 1);
}

#[test]
fn no_refresh_when_the_price_is_unknown_or_a_limit_is_reached() {
    for extra in [
        json!({"model": "unknown-model", "pricing_per_token": null}),
        json!({"max_cost_usd": 0.005}),
        json!({"cache_keepalive_max": 0}),
    ] {
        let r = run(vec![bash(1, "sleep 0.7"), done()], extra.clone());
        assert!(r.pings().is_empty(), "{extra}");
    }
}

#[test]
fn it_stops_refreshing_as_soon_as_the_cost_limit_is_reached() {
    let r = run(vec![bash(1, "sleep 1.2")], json!({"max_cost_usd": 0.00552}));
    assert_eq!(r.pings().len(), 1);
    assert_eq!(r.agent.meta["status"], "stopped_max_cost");
}

#[test]
fn a_stalled_refresh_does_not_hold_up_the_command() {
    for end in ["timeout", "cancel", "exit"] {
        let command = if end == "exit" { "sleep 0.7" } else { "sleep 2.5; echo late" };
        let call = json!({"command": command, "description": "Wait", "timeout_s": 1});
        let fake = serve(vec![bash_with(1, call, usage(100, 50, 850)), done()]);
        *fake.on_keepalive.lock().unwrap() = Keepalive::Silent;
        let (_tmp, root) = claude(&fake, json!({"cache_keepalive_s": 0.15}));
        let mut a = agent(&root);
        if end == "cancel" {
            let (shared, pings) = (a.shared.clone(), fake.keepalives.clone());
            std::thread::spawn(move || {
                while pings.lock().unwrap().is_empty() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                shared.cancel();
            });
        }
        let began = Instant::now();
        let result = a.run();
        assert!(began.elapsed() < Duration::from_secs(3), "{end}: {:?}", began.elapsed());
        let said = json!(transcript(&root)).to_string();
        match end {
            "cancel" => assert!(matches!(result, Err(TurnError::Cancelled))),
            "timeout" => assert!(said.contains("killed after 1s timeout"), "{said}"),
            _ => assert!(said.contains("exit 0"), "{said}"),
        }
        assert_eq!(fake.keepalives.lock().unwrap().len(), 1, "{end}");
        assert!(events(&root).is_empty(), "{end}: an abandoned refresh is not counted");
    }
}

#[test]
fn a_person_can_turn_keepalives_off_for_new_sessions() {
    let home = setup();
    let settings = json!({"provider": "anthropic", "cache_keepalive_s": 0, "cache_keepalive_max": 3});
    std::fs::write(home.join("config.json"), settings.to_string()).unwrap();
    let config = freehand::session::new_config(home, true, &serde_json::Map::new());
    std::fs::remove_file(home.join("config.json")).unwrap();
    assert_eq!((&config["cache_keepalive_s"], &config["cache_keepalive_max"]), (&json!(0), &json!(3)));
}
