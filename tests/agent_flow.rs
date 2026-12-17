//! The agent loop end to end against a fake model server on 127.0.0.1: no real API is called. Each test scripts the
//! server's replies (Responses, Messages or Chat Completions streams) and checks what the agent sent and wrote.

mod common;

use common::*;
use freehand::runtime::agent::{Agent, TurnError, NO_RESULT};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[test]
fn responses_turn_runs_bash_and_writes_the_session_files() {
    let fake = serve(vec![responses_call("call_1", "echo hi"), responses_text("All done.")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "say hi");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);

    let reqs = fake.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].path, "/v1/responses");
    assert_eq!(reqs[0].header("authorization"), Some(&*format!("Bearer {KEY}")));
    assert_eq!(reqs[0].body["model"], "gpt-6.1-sol");
    assert_eq!(reqs[0].body["instructions"], "You are a test agent.\n");
    assert_eq!(reqs[0].body["input"][0]["content"][0]["text"], "say hi");
    assert_eq!(reqs[0].body["tools"][0]["name"], "bash");
    let second = reqs[1].body["input"].as_array().unwrap();
    let output = second.iter().find(|i| i["type"] == "function_call_output").unwrap();
    assert_eq!(output["call_id"], "call_1");
    assert!(output["output"].as_str().unwrap().starts_with("hi\n[exit 0, "));

    let items = transcript(&root);
    let raw = std::fs::read_to_string(root.join("transcript.json")).unwrap();
    assert!(raw.starts_with("{\n \"items\": [\n  {") && raw.ends_with("]\n}\n"), "Python json.dumps(indent=1) layout");
    let status = items.iter().find(|i| i["role"] == "developer").unwrap();
    assert!(status["content"][0]["text"]
        .as_str()
        .unwrap()
        .starts_with("[harness] turn 1 | context 1,000 tokens | total in 1,000 (cached 200) out 50"));
    let reply = items.iter().rev().find(|i| i["role"] == "assistant").unwrap();
    assert_eq!(reply["content"][0]["text"], "All done.");
    // the status line follows every turn, the last one included, as in the Python runtime
    assert!(items.last().unwrap()["content"][0]["text"].as_str().unwrap().starts_with("[harness] turn 2 |"));

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root.join(".state/meta.json")).unwrap()).unwrap();
    assert_eq!(meta["status"], "done");
    assert_eq!(meta["finish_summary"], "All done.");
    assert_eq!(meta["model_calls"], 2);
    assert_eq!(meta["bash_calls"], 1);
    assert_eq!(meta["turn"], 2);
    assert!(root.join("log/outputs/t001_c1.txt").is_file());
    assert!(root.join(".state/transcript.last_good.json").is_file());
    assert_eq!(std::fs::read_to_string(root.join("log/result.md")).unwrap(), "# done\n\nAll done.\n");
    let kinds = journal_kinds(&root);
    for k in ["model_call", "tool_call", "tool_result", "assistant", "finish"] {
        assert!(kinds.contains(&k.to_string()), "journal has {k}: {kinds:?}");
    }
}

#[test]
fn a_server_error_is_retried() {
    let fake = serve(vec![Reply::Status(500, r#"{"error": {"message": "boom"}}"#.into()), responses_text("ok")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "t");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);
    assert_eq!(fake.requests.lock().unwrap().len(), 2);
    assert_eq!(a.meta["throttle_waits"], 1);
    assert_eq!(a.meta["finish_summary"], "ok");
}

#[test]
fn a_rejected_key_ends_the_run_with_a_readable_error() {
    let fake = serve(vec![Reply::Status(
        401,
        r#"{"error": {"message": "Incorrect API key", "code": "invalid_api_key"}}"#.into(),
    )]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "t");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 1);
    assert_eq!(fake.requests.lock().unwrap().len(), 1, "a non-retryable code is not retried");
    let summary = a.meta["finish_summary"].as_str().unwrap();
    assert!(summary.starts_with("127.0.0.1 did not accept the API key (HTTP 401): Incorrect API key."), "{summary}");
}

#[test]
fn an_edited_transcript_is_adopted_before_the_next_call() {
    let fake = serve(vec![responses_text("first"), responses_text("second")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol", "max_turns": null}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    assert_eq!(a.submit("hello", vec![], true).unwrap().0, "replied");
    // the person (or the model, through bash) rewrites the transcript between turns
    let edited =
        json!({"items": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edited"}]}]});
    std::fs::write(root.join("transcript.json"), edited.to_string()).unwrap();
    assert_eq!(a.submit("again", vec![], true).unwrap(), ("replied".to_string(), "second".to_string()));
    let reqs = fake.requests.lock().unwrap().clone();
    let input = reqs[1].body["input"].as_array().unwrap();
    assert_eq!(input[0]["content"][0]["text"], "edited");
    let notes: Vec<&str> =
        input.iter().filter(|i| i["role"] == "developer").map(|i| i["content"][0]["text"].as_str().unwrap()).collect();
    // user, reply and status line before the edit; the edited file has one item
    assert!(notes.iter().any(|n| n.contains("loaded your edited transcript.json (3 -> 1 items)")), "{notes:?}");
    assert!(journal_kinds(&root).contains(&"transcript_edit".to_string()));
    assert_eq!(a.meta["transcript_edits"], 1);
}

#[test]
fn a_resumed_session_gives_unanswered_calls_a_result() {
    let fake = serve(vec![]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "t");
    std::fs::create_dir_all(root.join(".state")).unwrap();
    std::fs::write(root.join(".state/meta.json"), json!({"turn": 3, "session_id": "abc"}).to_string()).unwrap();
    let items = json!({"items": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
        {"type": "function_call", "call_id": "c9", "name": "bash", "arguments": "{\"command\": \"sleep 100\"}"}]});
    std::fs::write(root.join("transcript.json"), items.to_string()).unwrap();
    let mut a = agent(&root);
    assert!(a.start().unwrap(), "resumed");
    let items = transcript(&root);
    assert_eq!(items[2], json!({"type": "function_call_output", "call_id": "c9", "output": NO_RESULT}));
    assert!(a.notes[0].contains("1 tool call(s) had no result"));
}

#[test]
fn cancelling_kills_the_running_command() {
    let fake = serve(vec![responses_call("call_1", "sleep 30")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "t");
    let mut a = agent(&root);
    let shared = a.shared.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(700));
        shared.cancel();
    });
    let t0 = Instant::now();
    assert!(matches!(a.run(), Err(TurnError::Cancelled)));
    assert!(t0.elapsed() < Duration::from_secs(10), "the sleep was killed");
    a.interrupted();
    let items = transcript(&root);
    let last = items.iter().rev().find(|i| i["type"] == "function_call_output").unwrap();
    assert_eq!(last["output"], "[interrupted by the user before this finished]");
}

#[test]
fn anthropic_messages_stream_with_a_tool_call() {
    let tool = sse(&[
        json!({"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5",
               "content": [], "stop_reason": null, "usage": {"input_tokens": 100, "output_tokens": 1,
                   "cache_read_input_tokens": 0}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "",
            "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "**Plan** \
            list"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1",
            "name": "bash", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta",
            "partial_json": "{\"command\": \"echo "}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta",
            "partial_json": "claude\", \"description\": \"Say\"}"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
            "usage": {"output_tokens": 30}}),
        json!({"type": "message_stop"}),
    ]);
    let text = sse(&[
        json!({"type": "message_start", "message": {"id": "m2", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5",
               "content": [], "usage": {"input_tokens": 50, "output_tokens": 1, "cache_read_input_tokens": 100}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Printed it."}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}),
        json!({"type": "message_stop"}),
    ]);
    let fake = serve(vec![Reply::Sse(tool), Reply::Sse(text)]);
    let (_tmp, root) =
        session(&fake, json!({"model": "claude-opus-5-5", "provider": "anthropic", "api_base": fake.base}), "t");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);
    let reqs = fake.requests.lock().unwrap().clone();
    assert_eq!(reqs[0].path, "/v1/messages");
    assert_eq!(reqs[0].header("x-api-key"), Some(KEY));
    assert_eq!(reqs[0].header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(reqs[0].body["stream"], true);
    assert_eq!(reqs[0].body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(reqs[0].body["tools"][0]["input_schema"]["required"], json!(["command", "description"]));
    let items = transcript(&root);
    assert_eq!(items[1]["content"][0], json!({"type": "thinking", "thinking": "**Plan** list", "signature": "sig"}));
    assert_eq!(items[1]["content"][1]["input"], json!({"command": "echo claude", "description": "Say"}));
    let result = &items[2]["content"][0];
    assert_eq!(result["tool_use_id"], "toolu_1");
    assert!(result["content"].as_str().unwrap().starts_with("claude\n[exit 0"));
    // the second request sends the first reply back with its thinking block and a cache breakpoint
    assert_eq!(reqs[1].body["messages"][1]["content"][0]["signature"], "sig");
    assert_eq!(a.meta["input_tokens"], 250);
    assert_eq!(a.meta["cached_tokens"], 100);
    assert_eq!(a.meta["finish_summary"], "Printed it.");
}

#[test]
fn chat_completions_stream_with_a_tool_call() {
    let chunk = |delta: Value, finish: Value| {
        json!({"model": "m", "choices": [{"index": 0, "delta": delta,
        "finish_reason": finish}]})
    };
    let tool = sse(&[
        chunk(json!({"role": "assistant", "reasoning_content": "think"}), Value::Null),
        chunk(
            json!({"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "bash",
                "arguments": "{\"command\""}}]}),
            Value::Null,
        ),
        chunk(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": ": \"echo chat\", \"description\": \
                \"x\"}"}}]}),
            json!("tool_calls"),
        ),
        json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}),
    ]) + "data: [DONE]\n\n";
    let text = sse(&[chunk(json!({"content": "fine"}), json!("stop"))]) + "data: [DONE]\n\n";
    let fake = serve(vec![Reply::Sse(tool), Reply::Sse(text)]);
    let (_tmp, root) = session(&fake, json!({"model": "deepseek-v4-pro", "provider": "openai-chat"}), "t");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);
    let reqs = fake.requests.lock().unwrap().clone();
    assert_eq!(reqs[0].path, "/v1/chat/completions");
    assert_eq!(reqs[0].body["messages"][0], json!({"role": "system", "content": "You are a test agent.\n"}));
    assert_eq!(reqs[0].body["stream_options"], json!({"include_usage": true}));
    let items = transcript(&root);
    assert_eq!(
        items[1]["tool_calls"][0]["function"]["arguments"],
        "{\"command\": \"echo chat\", \"description\": \"x\"}"
    );
    assert_eq!(items[1]["reasoning_content"], "think");
    assert_eq!(items[2]["role"], "tool");
    assert!(items[2]["content"].as_str().unwrap().starts_with("chat\n[exit 0"));
    assert_eq!(a.meta["finish_summary"], "fine");
}

#[test]
fn the_command_line_prints_json_events_and_the_result() {
    let fake = serve(vec![responses_call("call_1", "echo from-cli"), responses_text("CLI done.")]);
    let home = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args([
            "-p",
            "run it",
            "--json",
            "--api-base",
            &format!("{}/v1", fake.base),
            "--api-key-env",
            KEY_ENV,
            "--effort",
            "low",
        ])
        .current_dir(work.path())
        .env("FREEHAND_HOME", home.path())
        .env(KEY_ENV, KEY)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let events: Vec<Value> =
        String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(events[0]["type"], "session");
    assert_eq!(events[0]["schema"], 1);
    let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert!(types.contains(&"tool_start") && types.contains(&"tool_end") && types.contains(&"text"), "{types:?}");
    let result = events.last().unwrap();
    assert_eq!(result["type"], "result");
    assert_eq!(result["status"], "done");
    assert_eq!(result["summary"], "CLI done.");
    // the task carried the context block, and the session is listed for this directory
    let reqs = fake.requests.lock().unwrap().clone();
    let first = reqs[0].body["input"][0]["content"][0]["text"].as_str().unwrap();
    assert!(first.starts_with("<context>\n<environment>\ncwd: ") && first.ends_with("</context>\n\nrun it\n"));
    let listed = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["sessions", "--all"])
        .env("FREEHAND_HOME", home.path())
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&listed.stdout).contains("run it"));
}

#[test]
fn the_command_line_refuses_to_start_without_credentials() {
    let home = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["-p", "task", "--api-key-env", "FH_TEST_UNSET_KEY"])
        .current_dir(work.path())
        .env("FREEHAND_HOME", home.path())
        .env_remove("FH_TEST_UNSET_KEY")
        .env_remove("OPENAI_API_KEY")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("Not signed in."));
    assert!(
        std::fs::read_dir(home.path().join("sessions")).map(|d| d.count()).unwrap_or(0) == 0,
        "the session was removed"
    );
}

// upstream f0e2395: deleting a session removes a link in Freehand's home, never what it points to
#[cfg(unix)]
#[test]
fn deleting_a_session_never_follows_a_link_out_of_the_home() {
    use std::os::unix::fs::symlink;
    let home = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let keep = |name: &str| {
        let d = outside.path().join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("keep.txt"), "keep").unwrap();
        d
    };
    let rm = |id: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
            .args(["sessions", "rm", id, "--yes"])
            .env("FREEHAND_HOME", home.path())
            .output()
            .unwrap()
    };
    let sessions = home.path().join("sessions");
    let trace = home.path().join("trace");
    std::fs::create_dir_all(&sessions).unwrap();
    std::fs::create_dir_all(&trace).unwrap();

    // a session folder that is itself a link, and its trace folder too
    symlink(keep("linked"), sessions.join("20260101-000000-aaaa")).unwrap();
    symlink(keep("linked-trace"), trace.join("20260101-000000-aaaa")).unwrap();
    let out = rm("20260101-000000-aaaa");
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(std::fs::symlink_metadata(sessions.join("20260101-000000-aaaa")).is_err(), "the link is gone");
    assert!(std::fs::symlink_metadata(trace.join("20260101-000000-aaaa")).is_err(), "the trace link is gone");
    assert!(outside.path().join("linked/keep.txt").is_file());
    assert!(outside.path().join("linked-trace/keep.txt").is_file());

    // a real session folder that holds a link to a folder outside
    let real = sessions.join("20260101-000000-bbbb");
    std::fs::create_dir_all(&real).unwrap();
    symlink(keep("inner"), real.join("log")).unwrap();
    let out = rm("20260101-000000-bbbb");
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(!real.exists());
    assert!(outside.path().join("inner/keep.txt").is_file());
}

#[cfg(feature = "gui")]
#[test]
fn the_window_stops_before_opening_when_the_session_to_resume_is_unknown() {
    let home = setup();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["--resume", "no-such-session", "app"])
        .env("FREEHAND_HOME", home)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // a window that opens would wait for a person: close it, and fail
    let start = std::time::Instant::now();
    while child.try_wait().unwrap().is_none() && start.elapsed() < std::time::Duration::from_secs(20) {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let _ = child.kill();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("No single session matches 'no-such-session'"), "{out:?}");
}

fn bash_use(n: u32, command: &str) -> Value {
    json!({"type": "tool_use", "id": format!("toolu_bash_{n}"), "name": "bash",
        "input": {"command": command, "description": "Run"}})
}

/// The tool_use ids that an endpoint which does not join consecutive user messages finds without a tool_result in
/// the message right after their assistant message: it answers such a request with HTTP 400.
fn unpaired_calls(messages: &[Value]) -> Vec<String> {
    let ids = |m: &Value, kind: &str, key: &str| -> Vec<String> {
        m["content"]
            .as_array()
            .map(|c| c.iter().filter(|b| b["type"] == kind).map(|b| b[key].as_str().unwrap().to_string()).collect())
            .unwrap_or_default()
    };
    let mut missing = vec![];
    for (i, m) in messages.iter().enumerate() {
        if m["role"] != "assistant" {
            continue;
        }
        let after = messages.get(i + 1).filter(|n| n["role"] == "user").map(|n| ids(n, "tool_result", "tool_use_id"));
        let after = after.unwrap_or_default();
        missing.extend(ids(m, "tool_use", "id").into_iter().filter(|c| !after.contains(c)));
    }
    missing
}

fn result_ids(m: &Value) -> Vec<String> {
    m["content"]
        .as_array()
        .map(|c| {
            c.iter()
                .filter(|b| b["type"] == "tool_result")
                .map(|b| b["tool_use_id"].as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn anthropic_parallel_tool_results_go_out_in_one_message() {
    // Upstream #298: one user message per result is fine for Anthropic, which joins them; a compatible endpoint
    // (DeepSeek) answers 400 to every later request of the session.
    let fake = serve(vec![
        anthropic_reply(&[bash_use(1, "echo one"), bash_use(2, "echo two")], "tool_use"),
        anthropic_reply(&[json!({"type": "text", "text": "both ran"})], "end_turn"),
    ]);
    let config = json!({"model": "deepseek-v4-pro", "provider": "anthropic", "api_base": fake.base,
        "status_line": false});
    let (_tmp, root) = session(&fake, config, "t");
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);
    assert_eq!(a.meta["finish_summary"], "both ran");
    let reqs = fake.requests.lock().unwrap().clone();
    let sent = reqs[1].body["messages"].as_array().unwrap().clone();
    assert_eq!(unpaired_calls(&sent), Vec::<String>::new());
    let at = sent.iter().position(|m| m["role"] == "assistant").unwrap();
    assert_eq!(result_ids(&sent[at + 1]), ["toolu_bash_1", "toolu_bash_2"]);
    // The transcript keeps its shape: one message per result.
    let kept: Vec<Vec<String>> = transcript(&root).iter().map(result_ids).filter(|r| !r.is_empty()).collect();
    assert_eq!(kept, [["toolu_bash_1"], ["toolu_bash_2"]]);
}

#[test]
fn anthropic_result_added_after_a_crash_joins_the_ones_already_there() {
    // The process stopped between two parallel calls: the repaired result must not sit in a message of its own.
    let fake = serve(vec![anthropic_reply(&[json!({"type": "text", "text": "resumed"})], "end_turn")]);
    let config = json!({"model": "deepseek-v4-pro", "provider": "anthropic", "api_base": fake.base,
        "status_line": false});
    let (_tmp, root) = session(&fake, config, "t");
    let mut a = agent(&root);
    a.start().unwrap();
    a.items = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "t"}]}),
        json!({"role": "assistant", "content": [bash_use(1, "a"), bash_use(2, "b")]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_bash_1", "content": "a"}]}),
    ];
    a.save_transcript(true).unwrap();
    a.save_meta();
    let mut a = agent(&root);
    assert_eq!(a.run().unwrap(), 0);
    assert_eq!(a.meta["finish_summary"], "resumed");
    let reqs = fake.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 1);
    let sent = reqs[0].body["messages"].as_array().unwrap().clone();
    assert_eq!(unpaired_calls(&sent), Vec::<String>::new());
    let at = sent.iter().position(|m| m["role"] == "assistant").unwrap();
    let mut ids = result_ids(&sent[at + 1]);
    ids.sort();
    assert_eq!(ids, ["toolu_bash_1", "toolu_bash_2"]);
}

/// A session whose files say it ran before: four turns, one message.
fn session_with_history(fake: &Fake) -> (tempfile::TempDir, PathBuf, String, String) {
    let (tmp, root) = session(fake, json!({"model": "gpt-6.1-sol"}), "t");
    std::fs::create_dir_all(root.join(".state")).unwrap();
    let transcript = r#"{"items": [{"role": "user", "content": "keep me"}]}"#.to_string();
    let meta = r#"{"turn": 4, "session_id": "keep-this"}"#.to_string();
    std::fs::write(root.join("transcript.json"), &transcript).unwrap();
    std::fs::write(root.join(".state/meta.json"), &meta).unwrap();
    (tmp, root, transcript, meta)
}

#[test]
fn a_second_process_leaves_a_busy_session_untouched() {
    // Upstream #287: the crash handler wrote the empty state of a process that never loaded the session.
    let fake = serve(vec![]);
    let (_tmp, root, transcript, meta) = session_with_history(&fake);
    let lock = freehand::util::FileLock::try_exclusive(&root.join(".state/session.lock")).unwrap().unwrap();
    assert_eq!(freehand::runtime::agent::run_session(&root, false), 2);
    drop(lock);
    assert_eq!(std::fs::read_to_string(root.join("transcript.json")).unwrap(), transcript);
    assert_eq!(std::fs::read_to_string(root.join(".state/meta.json")).unwrap(), meta);
    assert!(!root.join(".state/last_error.txt").exists());
    assert!(fake.requests.lock().unwrap().is_empty());
}

#[test]
fn a_start_on_malformed_metadata_keeps_the_transcript() {
    let fake = serve(vec![]);
    let (_tmp, root, transcript, _) = session_with_history(&fake);
    std::fs::write(root.join(".state/meta.json"), "{not json").unwrap();
    assert_eq!(freehand::runtime::agent::run_session(&root, false), 1);
    assert_eq!(std::fs::read_to_string(root.join("transcript.json")).unwrap(), transcript);
    let error = std::fs::read_to_string(root.join(".state/last_error.txt")).unwrap();
    assert!(error.contains("meta.json"), "{error}");
    assert!(fake.requests.lock().unwrap().is_empty());
}

#[test]
fn model_list_and_sign_in_requests_send_the_user_agent() {
    // Upstream #364: gateways such as Cloudflare refuse a request without a User-Agent of its own (HTTP 403, 1010).
    use freehand::runtime::http;
    let body = r#"{"data": [{"id": "m1"}]}"#.to_string();
    let fake = serve(vec![Reply::Status(200, body.clone()), Reply::Status(200, body)]);
    let wait = Duration::from_secs(10);
    assert_eq!(http::get_json(&format!("{}/v1/models", fake.base), Some("key"), wait).unwrap()["data"][0]["id"], "m1");
    http::post_form(&format!("{}/oauth/token", fake.base), &[("grant_type", "refresh_token")], wait).unwrap();
    let agent = format!("freehand/{}", freehand::runtime::agent::VERSION);
    let reqs = fake.requests.lock().unwrap().clone();
    let seen: Vec<(&str, Option<&str>)> = reqs.iter().map(|r| (r.path.as_str(), r.header("user-agent"))).collect();
    assert_eq!(seen, [("/v1/models", Some(agent.as_str())), ("/oauth/token", Some(agent.as_str()))]);
}

/// An agent whose transcript holds four long exchanges, so that there is an older part to summarize.
fn long_conversation(fake: &Fake, compaction: Value) -> (tempfile::TempDir, PathBuf, Agent) {
    let config = json!({"model": "gpt-6.1-sol", "max_turns": null, "compaction": compaction});
    let (tmp, root) = session(fake, config, "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    for i in 0..4 {
        a.items.push(json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": format!("question {i} {}", "x".repeat(4000))}]}));
        a.items.push(json!({"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": format!("answer {i} {}", "y".repeat(4000))}]}));
    }
    (tmp, root, a)
}

fn first_text(a: &Agent) -> &str {
    a.items[0]["content"][0]["text"].as_str().unwrap()
}

const SUMMARIZED: &str = "The conversation history before this point was compacted into the following summary:";

#[test]
fn with_summaries_off_a_fallback_waits_for_the_window_edge() {
    let fake = serve(vec![responses_text("checkpoint")]);
    // a start point chosen for opted-in compaction does not apply to the fallback
    let opts = json!({"enabled": false, "threshold_tokens": 1000, "reserve_tokens": 1000, "keep_recent_tokens": 1500});
    let (_tmp, root, mut a) = long_conversation(&fake, opts);
    let before = a.context_tokens();
    a.cfg.insert("context_window".into(), json!(before + 1000));
    assert!(!a.compact_context(false).unwrap());
    assert_eq!(fake.requests.lock().unwrap().len(), 0);
    a.cfg.insert("context_window".into(), json!(before + 999));
    assert!(a.compact_context(false).unwrap());
    assert_eq!(fake.requests.lock().unwrap().len(), 1);
    assert!(first_text(&a).starts_with(SUMMARIZED));
    let journal = std::fs::read_to_string(root.join("log/journal.jsonl")).unwrap();
    let event: Value =
        journal.lines().map(|l| serde_json::from_str(l).unwrap()).rfind(|e: &Value| e["kind"] == "compaction").unwrap();
    assert_eq!((&event["reason"], &event["fallback"]), (&json!("fallback"), &json!(true)));
    let keys: Vec<&String> = event.as_object().unwrap().keys().rev().take(3).collect();
    assert_eq!(keys, ["fallback", "reason", "archive"], "the key order of the Python journal");
}

#[test]
fn the_fallback_needs_a_known_window_before_the_overflow() {
    let fake = serve(vec![]);
    let (_tmp, _root, mut a) = long_conversation(&fake, json!({"enabled": false, "threshold_tokens": 1000}));
    a.cfg.remove("context_window");
    assert!(!a.compact_context(false).unwrap());
    assert_eq!(fake.requests.lock().unwrap().len(), 0);
}

#[test]
fn the_fallback_summarizes_once_on_overflow_then_retries() {
    let too_long = || Reply::Status(400, r#"{"error": {"message": "prompt is too long"}}"#.into());
    let fake = serve(vec![too_long(), responses_text("checkpoint"), responses_text("finished")]);
    let (_tmp, _root, mut a) = long_conversation(&fake, json!({"enabled": false, "keep_recent_tokens": 1500}));
    assert_eq!(a.run_turn(true).unwrap(), ("replied".to_string(), "finished".to_string()));
    assert_eq!(fake.requests.lock().unwrap().len(), 3);
    assert!(first_text(&a).starts_with(SUMMARIZED));

    // still too long after the summary: the turn ends, without a second summary
    let fake = serve(vec![too_long(), responses_text("checkpoint"), too_long()]);
    let (_tmp, _root, mut a) = long_conversation(&fake, json!({"enabled": false, "keep_recent_tokens": 1500}));
    assert_eq!(a.run_turn(true).unwrap().0, "context_full");
    assert_eq!(fake.requests.lock().unwrap().len(), 3);

    // nothing older to summarize
    let fake = serve(vec![too_long()]);
    let (_tmp, _root, mut a) = long_conversation(&fake, json!({"enabled": false}));
    a.items.truncate(1);
    assert_eq!(a.run_turn(true).unwrap().0, "context_full");
    assert_eq!(fake.requests.lock().unwrap().len(), 1);
}

const IMAGE: &str = "data:image/png;base64,iVBORw0KGgo=";

#[test]
fn chat_422_that_names_a_message_restores_the_last_accepted_transcript() {
    // Upstream #239: every later request of the session failed the same way.
    let rejection = json!({"error": {"message": "Failed to deserialize the JSON body into the target type: \
        messages[2]: missing field `tool_call_id` at line 1 column 153954"}});
    let fake = serve(vec![chat_text("first"), Reply::Status(422, rejection.to_string()), chat_text("recovered")]);
    let (_tmp, root) = session(&fake, json!({"model": "some-model", "provider": "openai-chat"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    assert_eq!(a.submit("hello", vec![], true).unwrap().0, "replied");
    let mut items = transcript(&root);
    items.push(json!({"role": "tool", "content": "result without an id"}));
    std::fs::write(root.join("transcript.json"), json!({"items": items}).to_string()).unwrap();
    assert_eq!(a.submit("again", vec![], true).unwrap(), ("replied".to_string(), "recovered".to_string()));
    let reqs = fake.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    assert!(reqs[2].body["messages"].to_string().contains("HTTP 422"));
    assert!(!transcript(&root).iter().any(|i| i["role"] == "tool"));
    assert_eq!(journal_kinds(&root).iter().filter(|k| *k == "transcript_revert").count(), 1);
    assert_eq!(a.meta["transcript_edit_pending"], false);
}

#[test]
fn a_schema_error_that_names_image_url_is_not_a_rejected_image() {
    let message = "messages[1]: unknown variant `input_text`, expected one of `text`, `image_url`, `file`";
    let fake = serve(vec![Reply::Status(422, json!({"error": {"message": message}}).to_string()), chat_text("no")]);
    let (_tmp, root) = session(&fake, json!({"model": "some-model", "provider": "openai-chat"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    a.items.push(json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE}}]}));
    a.save_transcript(true).unwrap();
    assert_eq!(a.run_turn(true).unwrap().0, "error");
    assert_eq!(fake.requests.lock().unwrap().len(), 1);
    assert_eq!(transcript(&root)[0]["content"][0]["image_url"]["url"], IMAGE);
    let journal = std::fs::read_to_string(root.join("log/journal.jsonl")).unwrap_or_default();
    assert!(!journal.contains("image_strip"), "{journal}");

    // an error about the image itself still drops the attachments
    let invalid = json!({"error": {"message": "Invalid image: cannot be decoded"}}).to_string();
    let fake = serve(vec![Reply::Status(400, invalid), chat_text("went on")]);
    let (_tmp, root) = session(&fake, json!({"model": "some-model", "provider": "openai-chat"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    a.items.push(json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMAGE}}]}));
    a.save_transcript(true).unwrap();
    assert_eq!(a.run_turn(true).unwrap(), ("replied".to_string(), "went on".to_string()));
    assert!(journal_kinds(&root).contains(&"image_strip".to_string()));
}

const PING: &str = "event: ping\ndata: {\"type\": \"ping\"}\n\n";
const COMMENT: &str = ": keep-alive\n\n";

#[test]
fn a_stream_of_only_keepalives_times_out_and_is_retried() {
    // Upstream #483: each keep-alive reset the idle timeout, so the call neither failed nor was retried.
    let start = sse(&[json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant",
        "model": "claude-opus-5-5", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}})]);
    let half = sse(&[json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "half a "}}]})]);
    let created = sse(&[json!({"type": "response.created", "response": {"id": "resp_0"}})]);
    let beat = "event: keepalive\ndata: {\"type\": \"keepalive\", \"sequence_number\": 7}\n\n";
    let claude = || anthropic_reply(&[json!({"type": "text", "text": "done"})], "end_turn");
    let cases = [
        ("anthropic", start.clone(), PING, claude()),
        ("anthropic", start, COMMENT, claude()),
        ("openai-chat", half, COMMENT, chat_text("done")),
        ("openai-responses", created.clone(), COMMENT, responses_text("done")),
        ("openai-responses", created, beat, responses_text("done")),
    ];
    // at the same time: each waits for its limit
    let running = cases.map(|(p, head, beat, reply)| std::thread::spawn(move || stalls_once(p, head, beat, reply)));
    for case in running {
        case.join().unwrap();
    }
}

fn stalls_once(provider: &str, head: String, beat: &'static str, reply: Reply) {
    let fake = serve(vec![Reply::Stall { head, beat }, reply]);
    let mut config = json!({"model": "some-model", "provider": provider, "stream_idle_timeout_ms": 500});
    if provider == "anthropic" {
        config["api_base"] = json!(fake.base);
    }
    let (_tmp, root) = session(&fake, config, "t");
    let mut a = agent(&root);
    let retries = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let seen = retries.clone();
    a.observer = Some(Box::new(move |kind, data| {
        if kind == "retry" {
            seen.lock().unwrap().push(data["detail"].as_str().unwrap().to_string());
        }
    }));
    assert_eq!(a.run().unwrap(), 0, "{provider}");
    assert_eq!(a.meta["finish_summary"], "done");
    assert_eq!(fake.hung_up.load(std::sync::atomic::Ordering::SeqCst), 1, "{provider}: the connection was closed");
    assert!(!json!(transcript(&root)).to_string().contains("half a "));
    let why = "the service did not answer in time (only keep-alives and no reply data for 2 s)";
    assert_eq!(retries.lock().unwrap()[0], why, "{provider}");
}

#[test]
fn a_slow_reply_between_keepalives_is_not_cut() {
    // Each part comes well within the limit (4 x 300 ms = 1.2 s); the whole reply, 11 parts 150 ms apart, takes
    // longer than it.
    let Reply::Sse(reply) =
        anthropic_reply(&["slow ", "but ", "all ", "there"].map(|t| json!({"type": "text", "text": t})), "end_turn")
    else {
        unreachable!()
    };
    let parts: Vec<String> = reply.split_inclusive("\n\n").map(str::to_string).collect();
    let fake = serve(vec![Reply::Slow { parts, beat: PING }]);
    let config = json!({"model": "claude-opus-5-5", "provider": "anthropic", "api_base": fake.base,
        "stream_idle_timeout_ms": 300});
    let (_tmp, root) = session(&fake, config, "t");
    let mut a = agent(&root);
    let began = Instant::now();
    assert_eq!(a.run().unwrap(), 0);
    assert!(
        began.elapsed() > Duration::from_millis(1200),
        "the reply has to outlast the limit for this to show anything"
    );
    assert_eq!(fake.requests.lock().unwrap().len(), 1);
    assert!(a.meta["finish_summary"].as_str().unwrap().ends_with("there"));
}

/// A second Agent on the same session folder stands for another process: each takes the session's lock on a file
/// descriptor of its own.
fn free(root: &Path) -> bool {
    freehand::util::FileLock::try_exclusive(&root.join(".state/session.lock")).unwrap().is_some()
}

/// The last line of every message of the person.
fn said_by_the_person(root: &Path) -> Vec<String> {
    transcript(root)
        .iter()
        .filter(|i| i["role"] == "user")
        .map(|i| i["content"][0]["text"].as_str().unwrap().lines().last().unwrap().to_string())
        .collect()
}

/// Stop the turn as its first command starts.
fn stop_at_the_first_command(a: &mut Agent) {
    let shared = a.shared.clone();
    a.observer = Some(Box::new(move |kind, _| {
        if kind == "tool_start" {
            shared.cancel();
        }
    }));
}

#[test]
fn submit_tidies_a_stopped_turn_itself() {
    // Upstream #497: the caller saved the stopped turn after the session lock was free again.
    let fake = serve(vec![responses_call("call_1", "sleep 30")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    stop_at_the_first_command(&mut a);
    assert!(matches!(a.submit("run a command", vec![], true), Err(TurnError::Cancelled)));
    assert_eq!(journal_kinds(&root).iter().filter(|k| *k == "interrupt").count(), 1);
    let items = transcript(&root);
    let outputs: Vec<&Value> =
        items.iter().filter(|i| i["type"] == "function_call_output").map(|i| &i["output"]).collect();
    assert_eq!(outputs, ["[interrupted by the user before this finished]"]);
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root.join(".state/meta.json")).unwrap()).unwrap();
    assert_eq!(meta["status"], "idle");
    assert!(free(&root));
}

#[test]
fn output_shared_between_turns_goes_after_what_another_window_did() {
    let fake = serve(vec![responses_text("hi")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "unused");
    let (mut here, mut there) = (agent(&root), agent(&root));
    here.start().unwrap();
    there.start().unwrap();
    assert_eq!(there.submit("hello from the other window", vec![], true).unwrap().1, "hi");
    here.add_user_context("I ran this command myself:\n$ true").unwrap();
    assert_eq!(said_by_the_person(&root), ["hello from the other window", "$ true"]);
    assert!(!journal_kinds(&root).contains(&"transcript_edit".to_string()), "their turn is not an edit by hand");
}

#[test]
fn the_cleanup_of_a_stopped_turn_runs_under_the_session_lock() {
    let fake = serve(vec![responses_call("call_1", "sleep 30")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    stop_at_the_first_command(&mut a);
    let mut was_free = vec![];
    let result = a.submit_with("run a command", vec![], true, |a| {
        was_free.push(free(&a.h));
        a.interrupted();
    });
    assert!(matches!(result, Err(TurnError::Cancelled)));
    assert_eq!(was_free, [false]);
    assert!(free(&root));
}

#[test]
fn output_is_not_shared_into_a_turn_another_window_is_running() {
    let fake = serve(vec![responses_text("hi")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "unused");
    let mut a = agent(&root);
    a.start().unwrap();
    a.submit("hello", vec![], true).unwrap();
    let before = transcript(&root);
    let lock = freehand::util::FileLock::try_exclusive(&root.join(".state/session.lock")).unwrap().unwrap();
    assert!(matches!(a.add_user_context("not now"), Err(TurnError::SessionBusy(_))));
    assert_eq!(transcript(&root), before);
    drop(lock);
    a.add_user_context("now").unwrap();
    assert_eq!(said_by_the_person(&root), ["hello", "now"]);
}

#[test]
fn a_turn_stopped_before_it_began_keeps_what_another_window_did() {
    let fake = serve(vec![responses_text("hi")]);
    let (_tmp, root) = session(&fake, json!({"model": "gpt-6.1-sol"}), "unused");
    let (mut here, mut there) = (agent(&root), agent(&root));
    here.start().unwrap();
    there.start().unwrap();
    there.submit("hello from the other window", vec![], true).unwrap();
    here.shared.cancel(); // in the moment before the turn takes the lock
    assert!(matches!(here.submit("never sent", vec![], false), Err(TurnError::Cancelled)));
    assert_eq!(said_by_the_person(&root), ["hello from the other window"]);
    assert_eq!(fake.requests.lock().unwrap().len(), 1);
}

#[cfg(unix)]
#[test]
fn a_message_stopped_on_the_command_line_is_tidied_once() {
    let home = setup();
    let fake = serve(vec![responses_text("first"), responses_call("call_1", "sleep 30")]);
    let config = json!({"api_base": format!("{}/v1", fake.base), "api_key_env": KEY_ENV, "model": "gpt-6.1-sol"});
    let work = tempfile::tempdir().unwrap();
    let d = freehand::session::create(Some(work.path()), true, config.as_object().unwrap(), true).unwrap();
    let mut a = agent(&d);
    a.start().unwrap();
    a.submit("say first", vec![], true).unwrap();
    let child = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
        .args(["-p", "run a command", "--resume", &d.file_name().unwrap().to_string_lossy()])
        .current_dir(work.path())
        .env("FREEHAND_HOME", home)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while !journal_kinds(&d).contains(&"tool_call".to_string()) && t0.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(50));
    }
    // SAFETY: a signal to the child this test started and has not waited for.
    unsafe { libc::kill(child.id() as i32, libc::SIGINT) };
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(130), "{out:?}");
    let kinds = journal_kinds(&d);
    assert_eq!(kinds.iter().filter(|k| *k == "interrupt").count(), 1);
    assert_eq!(kinds.last().unwrap(), "finish");
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(d.join(".state/meta.json")).unwrap()).unwrap();
    assert_eq!(meta["status"], "interrupted");
}

const OPENAI: &str = "sk-openai-made-up";

/// A session as the command line creates it, and its first turn.
fn first_turn(config: Value) -> (PathBuf, (String, String)) {
    setup();
    freehand::runtime::auth::Store::default().set_api_key("OPENAI_API_KEY", Some(OPENAI)).unwrap();
    let work = tempfile::tempdir().unwrap();
    let d = freehand::session::create(Some(work.path()), true, config.as_object().unwrap(), true).unwrap();
    let mut a = agent(&d);
    a.start().unwrap();
    let said = a.submit("hi", vec![], true).unwrap();
    (d, said)
}

fn saved_config(d: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(d.join("config.json")).unwrap()).unwrap()
}

#[test]
fn another_address_is_not_sent_the_openai_key() {
    // Upstream #498: an api_base without a key variable got OPENAI_API_KEY, a key of another service.
    for (provider, reply) in [("openai-chat", chat_text("ok")), ("openai-responses", responses_text("ok"))] {
        let fake = serve(vec![reply]);
        let base = format!("{}/v1", fake.base);
        let (d, said) = first_turn(json!({"provider": provider, "api_base": base, "model": "some-model"}));
        assert_eq!(said, ("replied".to_string(), "ok".to_string()), "a local server that needs no key still answers");
        assert_eq!(fake.requests.lock().unwrap()[0].header("authorization"), None, "{provider}");
        assert_eq!(saved_config(&d)["api_key_env"], Value::Null);
    }
}

#[test]
fn another_address_is_sent_the_key_that_is_named_for_it() {
    for (env, key) in [(KEY_ENV, KEY), ("OPENAI_API_KEY", OPENAI)] {
        let fake = serve(vec![chat_text("ok")]);
        let config = json!({"provider": "openai-chat", "api_base": format!("{}/v1", fake.base), "model": "some-model",
            "api_key_env": env});
        first_turn(config);
        let sent = fake.requests.lock().unwrap()[0].header("authorization").unwrap().to_string();
        let real = std::env::var(env).unwrap_or(key.to_string());
        assert!(sent == format!("Bearer {real}"), "{env} signs the request");
    }
}

#[test]
fn a_saved_session_without_a_key_name_does_not_fall_back_to_the_openai_key() {
    let fake = serve(vec![chat_text("first"), chat_text("second")]);
    let config = json!({"provider": "openai-chat", "api_base": format!("{}/v1", fake.base), "model": "some-model"});
    let (d, _) = first_turn(config);
    let mut cfg = saved_config(&d);
    cfg.as_object_mut().unwrap().shift_remove("api_key_env"); // the runtime's default used to stand in for it
    std::fs::write(d.join("config.json"), cfg.to_string()).unwrap();
    let mut a = agent(&d);
    a.start().unwrap();
    a.submit("again", vec![], true).unwrap();
    assert_eq!(a.cfg["api_key_env"], Value::Null);
    assert_eq!(fake.requests.lock().unwrap()[1].header("authorization"), None);
}

#[test]
fn a_rejected_request_that_carried_no_key_says_how_to_name_one() {
    let fake = serve(vec![Reply::Status(401, r#"{"error": {"message": "missing bearer token"}}"#.into())]);
    let config = json!({"provider": "openai-chat", "api_base": format!("{}/v1", fake.base), "model": "some-model"});
    let (_, (status, said)) = first_turn(config);
    assert_eq!(status, "error");
    assert_eq!(
        said,
        "127.0.0.1 asked for an API key and none was sent (HTTP 401): missing bearer token. Name the variable that \
         holds the key for this address with --api-key-env (or \"api_key_env\" in config.json)."
    );

    // the Messages provider stops before it sends anything
    let fake = serve(vec![]);
    let (_, (_, said)) =
        first_turn(json!({"provider": "anthropic", "api_base": fake.base.clone(), "model": "claude-opus-5-5"}));
    assert!(said.contains("name the variable that holds the key for this address (\"api_key_env\")"), "{said}");
    assert!(fake.requests.lock().unwrap().is_empty());
}

#[test]
fn listing_models_at_another_address_does_not_send_the_openai_key() {
    let list = || Reply::Status(200, r#"{"data": [{"id": "m1"}]}"#.into());
    let fake = serve(vec![list(), list()]);
    let home = tempfile::tempdir().unwrap();
    let models = |settings: Value| {
        std::fs::write(home.path().join("config.json"), settings.to_string()).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
            .arg("models")
            .env("FREEHAND_HOME", home.path())
            .env("OPENAI_API_KEY", OPENAI)
            .env(KEY_ENV, KEY)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "m1\n");
    };
    let base = format!("{}/v1", fake.base);
    models(json!({"provider": "openai-chat", "api_base": base}));
    models(json!({"provider": "openai-chat", "api_base": base, "api_key_env": KEY_ENV}));
    let reqs = fake.requests.lock().unwrap().clone();
    let sent: Vec<Option<&str>> = reqs.iter().map(|r| r.header("authorization")).collect();
    assert_eq!(sent, [None, Some(&*format!("Bearer {KEY}"))]);
}

#[test]
fn the_aimlapi_preset_signs_in_with_its_own_key_and_address() {
    // Upstream #253: an OpenAI-compatible service listed next to OpenRouter.
    use std::io::Write;
    let home = tempfile::tempdir().unwrap();
    let login = |args: &[&str]| {
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_freehand"))
            .arg("login")
            .args(args)
            .env("FREEHAND_HOME", home.path())
            .env_remove("AIMLAPI_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"aimlapi-key-never-shown\n").unwrap();
        let out = child.wait_with_output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let said = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
        assert!(!said.contains("aimlapi-key-never-shown"), "{said}");
        said
    };
    let settings = || saved_config(home.path());
    assert!(login(&["aimlapi"]).contains("New sessions use AI/ML API"));
    assert_eq!(settings()["provider"], "openai-chat");
    assert_eq!(settings()["api_base"], "https://api.aimlapi.com/v1");
    assert_eq!(settings()["api_key_env"], "AIMLAPI_API_KEY");
    assert_eq!(settings()["model"], "anthropic/claude-opus-5.5");

    // another service is already the default: it stays, unless --default is passed
    std::fs::remove_file(home.path().join("config.json")).unwrap();
    std::fs::write(home.path().join("auth.json"), r#"{"api_keys": {"OPENAI_API_KEY": "sk-made-up"}}"#).unwrap();
    assert!(login(&["aimlapi"]).contains("freehand login aimlapi --default"));
    assert!(!home.path().join("config.json").exists() || settings()["provider"] != "openai-chat");
    login(&["aimlapi", "--default"]);
    assert_eq!(settings()["api_base"], "https://api.aimlapi.com/v1");

    let names: Vec<&str> = freehand::session::services().iter().map(|s| s.name).collect();
    let at = |name: &str| names.iter().position(|n| *n == name);
    assert_eq!(at("aimlapi"), at("openrouter").map(|i| i + 1));
}
