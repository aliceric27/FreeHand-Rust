//! What a person sees of a running agent: a plain terminal renderer (stdout or stderr) and the `-p --json` events.
//!
//! The Python Freehand draws a full-screen interface with rich and prompt_toolkit. This port prints a simple, linear
//! log of the same events: the reply as it streams, reasoning titles, each command with the head of its output, retries
//! and context edits.

use crate::pyjson;
use crate::runtime::agent::Agent;
use regex::Regex;
use serde_json::{json, Value};
use std::io::Write;
use std::sync::OnceLock;

/// The schema of the events `-p --json` prints; raised when an event changes its meaning or loses a field.
pub const JSON_SCHEMA: i64 = 1;
const OUTPUT_LINES: usize = 6;

/// Text from the model or a command with terminal control sequences removed: written raw, they act on the terminal
/// (clear the screen, move the cursor, set the clipboard) instead of being read. Newlines and tabs stay.
/// Unlike the Python `clean`, it also removes the 8-bit controls (U+0080 to U+009F), which some terminals act on.
pub fn clean(text: &str) -> String {
    static ESCAPES: OnceLock<Regex> = OnceLock::new();
    let re = ESCAPES.get_or_init(|| {
        Regex::new(concat!(
            r"(?:\x1b\[|\x{9b})[0-9;?<>=]*[ -/]*[@-~]",
            r"|(?:\x1b\]|\x{9d})[^\x07\x1b\x{9c}]*(?:\x07|\x1b\\|\x{9c})",
            r"|\x1b[()][A-Z0-9]|[\x00-\x08\x0b-\x1f\x7f-\x{9f}]"
        ))
        .unwrap()
    });
    re.replace_all(text, "").into_owned()
}

/// Where a control sequence starts that the end of *text* cuts off: the next delta may bring the rest of it. An
/// operating system command is waited for within its line only, so that one without an end cannot hold back a reply.
fn cut_sequence(text: &str) -> usize {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    let re = OPEN.get_or_init(|| {
        Regex::new(concat!(
            r"(?:(?:\x1b\[|\x{9b})[0-9;?<>=]*[ -/]*",
            r"|(?:\x1b\]|\x{9d})[^\x07\x1b\x{9c}\n]*\x1b?|\x1b[()]?)$"
        ))
        .unwrap()
    });
    re.find(text).map(|m| m.start()).unwrap_or(text.len())
}

pub fn kfmt(n: f64) -> String {
    if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.1}K", n / 1e3)
    } else {
        format!("{}", n as i64)
    }
}

/// What a context edit did, in tokens: "48.2K → ≈9.6K tokens (-80%)"; in items when no request has reported usage.
pub fn edit_note(data: &Value) -> String {
    let t0 = data.get("tokens_before").and_then(Value::as_i64).unwrap_or(0);
    let t1 = data.get("tokens_after_est").and_then(Value::as_i64);
    let mut note = match t1 {
        Some(t1) if t0 != 0 => {
            let pct = 100.0 * (t1 - t0) as f64 / t0 as f64;
            format!(
                "{} → ≈{} tokens ({}{:.0}%)",
                kfmt(t0 as f64),
                kfmt(t1 as f64),
                if pct >= 0.0 { "+" } else { "" },
                pct
            )
        }
        _ => format!(
            "{} → {} items",
            data.get("before").map(py).unwrap_or_default(),
            data.get("after").map(py).unwrap_or_default()
        ),
    };
    let images = data.get("images_after").and_then(Value::as_i64).unwrap_or(0)
        - data.get("images_before").and_then(Value::as_i64).unwrap_or(0);
    if images != 0 {
        note += &format!(
            " · {}{images} image{}",
            if images > 0 { "+" } else { "" },
            if images.abs() != 1 { "s" } else { "" }
        );
    }
    note
}

fn py(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// What a compaction did, in tokens; it says so when it was the fallback for a context that no longer fit.
pub fn compaction_note(data: &Value) -> String {
    let tokens = |k: &str| kfmt(data.get(k).and_then(Value::as_f64).unwrap_or(0.0));
    let head = if crate::util::truthy(data.get("fallback")) {
        "The context was nearly full and was compacted as a fallback"
    } else {
        "The context was compacted"
    };
    format!("{head}: {} → ≈{} tokens", tokens("tokens_before"), tokens("estimated_tokens_after"))
}

/// The images a model put into its context to view them: "2 images · 1400×954, 1400×954".
pub fn viewed_note(viewed: &[Value]) -> String {
    let sizes: Vec<String> = viewed
        .iter()
        .map(|v| match v.get("w").filter(|w| crate::util::truthy(Some(w))) {
            Some(w) => format!("{}×{}", py(w), v.get("h").map(py).unwrap_or_default()),
            None => format!("{} KB", v.get("kb").map(py).unwrap_or_else(|| "0".into())),
        })
        .collect();
    let mut shown = sizes.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
    if sizes.len() > 3 {
        shown += &format!(", +{}", sizes.len() - 3);
    }
    format!("{} image{} · {shown}", viewed.len(), if viewed.len() != 1 { "s" } else { "" })
}

pub fn cost_text(agent: &Agent, long: bool) -> String {
    let m = &agent.meta;
    let known = m.get("cost_known").map(|v| crate::util::truthy(Some(v))).unwrap_or(true);
    if !known || m.get("input_tokens").and_then(Value::as_i64).unwrap_or(0) == 0 {
        return String::new();
    }
    let cost = m.get("cost_usd").and_then(Value::as_f64).unwrap_or(0.0);
    if m.get("auth").and_then(Value::as_str) == Some("chatgpt") {
        return format!("≈${cost:.2}{}", if long { " at API prices" } else { "" });
    }
    format!("${cost:.2}")
}

/// "gpt-6.1-sol · high · context 12.3K/500.0K (2%) · session in 40.1K (80% cached) out 2.0K · $0.05".
pub fn status_text(agent: &Agent) -> String {
    let m = &agent.meta;
    let i = |k: &str| m.get(k).and_then(Value::as_i64).unwrap_or(0);
    let cached = if i("input_tokens") != 0 {
        format!(" ({:.0}% cached)", 100.0 * i("cached_tokens") as f64 / i("input_tokens") as f64)
    } else {
        String::new()
    };
    let cost = cost_text(agent, true);
    let cost = if cost.is_empty() { cost } else { format!(" · {cost}") };
    let last = i("last_context_tokens") as f64;
    let used = match agent.cfg.get("context_window").and_then(Value::as_i64).filter(|w| *w != 0) {
        Some(w) => format!("{}/{} ({:.0}%)", kfmt(last), kfmt(w as f64), 100.0 * last / w as f64),
        None => kfmt(last),
    };
    format!(
        "{} · {} · context {used} · session in {}{cached} out {}{cost}",
        agent.model(),
        agent.cfg.get("reasoning_effort").map(py).unwrap_or_default(),
        kfmt(i("input_tokens") as f64),
        kfmt(i("output_tokens") as f64)
    )
}

/// The footer under the input: "claude-opus-5-5 · high" on the left, "12% context · $0.40" on the right.
pub fn footer(agent: &Agent) -> crate::tui::Footer {
    let effort = agent.cfg.get("reasoning_effort").map(py).unwrap_or_default();
    let last = agent.meta.get("last_context_tokens").and_then(Value::as_i64).unwrap_or(0);
    let window = agent.cfg.get("context_window").and_then(Value::as_i64);
    footer_text(&agent.model(), &effort, last, window, &cost_text(agent, false))
}

fn footer_text(model: &str, effort: &str, last: i64, window: Option<i64>, cost: &str) -> crate::tui::Footer {
    let model = if effort.is_empty() || effort == "None" { model.to_string() } else { format!("{model} · {effort}") };
    let mut right = vec![];
    if let Some(w) = window.filter(|w| *w > 0) {
        right.push(format!("{:.0}% context", 100.0 * last as f64 / w as f64));
    }
    if !cost.is_empty() {
        right.push(cost.to_string());
    }
    crate::tui::Footer { model, right: right.join(" · ") }
}

/// `freehand -p --json`: one JSON object per line on stdout for what the agent does.
pub struct JsonEvents<W: Write + Send> {
    pub out: W,
}

impl<W: Write + Send> JsonEvents<W> {
    pub fn emit(&mut self, obj: &Value) {
        let _ = writeln!(self.out, "{}", pyjson::to_string(obj, pyjson::UNICODE));
        let _ = self.out.flush();
    }

    pub fn observe(&mut self, kind: &str, data: &Value) {
        let with_type = |t: &str| {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), json!(t));
            if let Value::Object(d) = data {
                m.extend(d.clone());
            }
            Value::Object(m)
        };
        match kind {
            "stream" => {
                let name = match data.get("event").and_then(Value::as_str) {
                    Some("response.output_text.delta") => "text",
                    Some("response.reasoning_summary_text.delta") => "reasoning",
                    _ => return,
                };
                let delta = data.get("data").and_then(|d| d.get("delta")).cloned().unwrap_or(json!(""));
                self.emit(&json!({"type": name, "delta": delta}));
            }
            "model_call" => self.emit(&json!({"type": "model_call", "turn": data.get("turn")})),
            "tool_start" => self.emit(&json!({"type": "tool_start", "name": data["name"], "args": data["args"]})),
            "tool_end" => {
                let result = data
                    .get("result")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| py(&data["result"]));
                self.emit(&json!({"type": "tool_end", "name": data["name"], "result": result}))
            }
            "transcript_edit" => self.emit(&with_type("context_edit")),
            "retry" | "transport_fallback" | "compaction_start" | "compaction" | "compaction_failed" => {
                self.emit(&with_type(kind))
            }
            _ => {}
        }
    }
}

pub fn is_tty(fd: i32) -> bool {
    use std::io::IsTerminal;
    match fd {
        0 => std::io::stdin().is_terminal(),
        1 => std::io::stdout().is_terminal(),
        2 => std::io::stderr().is_terminal(),
        _ => false,
    }
}

/// A linear terminal log of the agent's events.
pub struct Renderer {
    out: Box<dyn Write + Send>,
    color: bool,
    /// Show reasoning summaries: "off", "titles" or "full".
    pub thinking: String,
    open: bool,
    spinning: bool,
    in_reply: bool,
    /// The last model call streamed reply text.
    streamed: bool,
    /// The end of the reply so far, when it may be the start of a control sequence.
    held: String,
    summary: String,
}

impl Renderer {
    pub fn new(out: Box<dyn Write + Send>, color: bool) -> Self {
        Renderer {
            out,
            color,
            thinking: "titles".into(),
            open: false,
            spinning: false,
            in_reply: false,
            streamed: false,
            held: String::new(),
            summary: String::new(),
        }
    }

    pub fn stderr() -> Self {
        Renderer::new(Box::new(std::io::stderr()), is_tty(2))
    }

    pub fn stdout() -> Self {
        Renderer::new(Box::new(std::io::stdout()), is_tty(1))
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn working(&mut self, tick: usize) {
        if !self.color || self.open || self.in_reply || !self.held.is_empty() {
            return;
        }
        let frame = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'][tick % 10];
        let _ = write!(self.out, "\r \x1b[36m{frame}\x1b[0m working");
        let _ = self.out.flush();
        self.spinning = true;
    }

    pub fn close_line(&mut self) {
        if self.spinning {
            let _ = write!(self.out, "\r\x1b[K");
            let _ = self.out.flush();
            self.spinning = false;
        }
        let held = clean(&std::mem::take(&mut self.held));
        if !held.is_empty() {
            let _ = write!(self.out, "{held}");
            self.open = true;
        }
        if self.open {
            let _ = writeln!(self.out);
            self.open = false;
        }
    }

    pub fn line(&mut self, code: &str, text: &str) {
        self.close_line();
        let t = self.paint(code, &clean(text));
        let _ = writeln!(self.out, "{t}");
        let _ = self.out.flush();
    }

    pub fn dim(&mut self, text: &str) {
        self.line("2", text);
    }

    pub fn warn(&mut self, text: &str) {
        self.line("33", text);
    }

    pub fn error(&mut self, text: &str) {
        self.line("31", text);
    }

    fn reasoning_done(&mut self) {
        let text = std::mem::take(&mut self.summary);
        let text = text.trim();
        if text.is_empty() || self.thinking == "off" {
            return;
        }
        // Reasoning summaries arrive as "**Title**" followed by a paragraph.
        let (title, body) = match text.strip_prefix("**").and_then(|r| r.split_once("**")) {
            Some((t, rest)) => (t.trim().to_string(), rest.trim().to_string()),
            None => {
                let first = text.lines().next().unwrap_or("").chars().take(100).collect::<String>();
                (first.clone(), text[text.find(&first).map(|i| i + first.len()).unwrap_or(0)..].trim().to_string())
            }
        };
        self.dim(&format!(" ◇ {title}"));
        if self.thinking == "full" {
            for l in body.lines().filter(|l| !l.trim().is_empty()) {
                let t = format!("   │ {l}");
                self.line("2;3", &t);
            }
        }
    }

    /// The turn ended with this reply: printed here when the service sent it whole instead of as text deltas.
    pub fn finish_reply(&mut self, text: &str) {
        if !self.streamed && !text.trim().is_empty() {
            self.close_line();
            let _ = writeln!(self.out, "{}", clean(text.trim_end()));
            let _ = self.out.flush();
        }
    }

    pub fn observe(&mut self, kind: &str, data: &Value) {
        match kind {
            "model_call" => {
                self.in_reply = false;
                self.streamed = false;
            }
            "stream" => {
                let delta = data.get("data").and_then(|d| d.get("delta")).and_then(Value::as_str).unwrap_or("");
                match data.get("event").and_then(Value::as_str).unwrap_or("") {
                    "response.output_text.delta" => {
                        if !self.in_reply {
                            self.close_line();
                            self.in_reply = true;
                        }
                        self.streamed = self.streamed || !delta.is_empty();
                        let mut text = std::mem::take(&mut self.held) + delta;
                        self.held = text.split_off(cut_sequence(&text));
                        let text = clean(&text);
                        let _ = write!(self.out, "{text}");
                        let _ = self.out.flush();
                        if !text.is_empty() {
                            self.open = !text.ends_with('\n');
                        }
                    }
                    "response.reasoning_summary_text.delta" => self.summary.push_str(delta),
                    "response.reasoning_summary_part.done" => self.reasoning_done(),
                    "response.output_item.done" | "response.completed" => {
                        self.reasoning_done();
                        self.close_line();
                        self.in_reply = false;
                    }
                    _ => {}
                }
            }
            "tool_start" => {
                self.reasoning_done();
                let args = &data["args"];
                let desc = args.get("description").and_then(Value::as_str).unwrap_or("");
                let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
                if !desc.is_empty() {
                    let t = format!(" ● {desc}");
                    self.line("1", &t);
                }
                let first = cmd.lines().next().unwrap_or("");
                let more = if cmd.lines().count() > 1 { " …" } else { "" };
                let t = format!("   $ {first}{more}");
                self.line("36", &t);
            }
            "tool_end" => {
                let result = data.get("result").and_then(Value::as_str).unwrap_or("");
                let lines: Vec<&str> = result.lines().collect();
                let (body, tail) = match lines.split_last() {
                    Some((last, rest)) if last.starts_with('[') => (rest.to_vec(), Some(*last)),
                    _ => (lines.clone(), None),
                };
                let n = body.len();
                for l in body.iter().take(OUTPUT_LINES) {
                    let t = format!("   │ {}", clean(l).chars().take(200).collect::<String>());
                    self.dim(&t);
                }
                if n > OUTPUT_LINES {
                    let t = format!("   │ … {} more lines", n - OUTPUT_LINES);
                    self.dim(&t);
                }
                if let Some(t) = tail {
                    let t = format!("   └ {t}");
                    self.dim(&t);
                }
            }
            "retry" => {
                let reason = data.get("reason").and_then(Value::as_str).unwrap_or("");
                let wait = data.get("wait_s").and_then(Value::as_f64).unwrap_or(0.0);
                let t = format!(" ↻ {reason}; retrying in {wait:.0}s");
                self.warn(&t);
            }
            "transcript_edit" => {
                if let Some(v) = data.get("viewed").and_then(Value::as_array).filter(|v| !v.is_empty()) {
                    let t = format!(" ◉ The model viewed {}", viewed_note(v));
                    self.dim(&t);
                } else {
                    let who = if data.get("when").and_then(Value::as_str) == Some("between turns") {
                        "You edited"
                    } else {
                        "The model edited"
                    };
                    let t = format!(" ↺ {who} the context: {}", edit_note(data));
                    self.dim(&t);
                }
            }
            "compaction_start" => self.dim(" … compacting the context"),
            "compaction" => {
                let t = format!(" ↺ {}", compaction_note(data));
                self.dim(&t);
            }
            "compaction_failed" => {
                let t = format!(" ! The context was not compacted: {}", data.get("error").map(py).unwrap_or_default());
                self.warn(&t);
            }
            "delivered" => {
                let t = format!(" › {}", data.get("text").and_then(Value::as_str).unwrap_or(""));
                self.line("1", &t);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Buf(Arc<Mutex<Vec<u8>>>);
    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn spinner_yields_to_streaming_text() {
        let buf = Buf::default();
        let mut r = Renderer::new(Box::new(buf.clone()), true);
        r.working(0);
        r.working(1);
        r.observe("stream", &json!({"event":"response.output_text.delta", "data":{"delta":"answer"}}));
        r.working(2);
        let output = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains('⠋') && output.contains('⠙') && output.ends_with("\r\x1b[Kanswer"));
    }

    #[test]
    fn the_footer_names_the_model_and_effort_and_shows_context_and_cost() {
        let f = footer_text("claude-opus-5-5", "high", 120_000, Some(1_000_000), "$0.40");
        assert_eq!((f.model.as_str(), f.right.as_str()), ("claude-opus-5-5 · high", "12% context · $0.40"));
        let f = footer_text("gpt-6.1-sol", "None", 0, None, "");
        assert_eq!((f.model.as_str(), f.right.as_str()), ("gpt-6.1-sol", ""));
    }

    #[test]
    fn notes() {
        assert_eq!(kfmt(48200.0), "48.2K");
        assert_eq!(kfmt(999.0), "999");
        assert_eq!(
            edit_note(&json!({"tokens_before": 48200, "tokens_after_est": 9640})),
            "48.2K → ≈9.6K tokens (-80%)"
        );
        assert_eq!(
            edit_note(&json!({"before": 10, "after": 4, "images_before": 2, "images_after": 1})),
            "10 → 4 items · -1 image"
        );
        let mut data = json!({"tokens_before": 48200, "estimated_tokens_after": 9640, "fallback": false});
        assert_eq!(compaction_note(&data), "The context was compacted: 48.2K → ≈9.6K tokens");
        data["fallback"] = json!(true);
        assert_eq!(
            compaction_note(&data),
            "The context was nearly full and was compacted as a fallback: 48.2K → ≈9.6K tokens"
        );
        assert_eq!(viewed_note(&[json!({"w": 1400, "h": 954}), json!({"kb": 12})]), "2 images · 1400×954, 12 KB");
    }

    #[test]
    fn json_events() {
        let buf = Buf::default();
        let mut j = JsonEvents { out: buf.clone() };
        j.observe("stream", &json!({"event": "response.output_text.delta", "data": {"delta": "hé"}}));
        j.observe("stream", &json!({"event": "response.completed", "data": {}}));
        j.observe("tool_start", &json!({"name": "bash", "args": {"command": "ls"}, "output": "/x"}));
        j.observe("transcript_edit", &json!({"when": "mid-turn", "before": 3}));
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert_eq!(
            text,
            "{\"type\": \"text\", \"delta\": \"hé\"}\n{\"type\": \"tool_start\", \"name\": \"bash\", \"args\": \
                {\"command\": \"ls\"}}\n\
{\"type\": \"context_edit\", \"when\": \"mid-turn\", \"before\": 3}\n"
        );
    }

    #[test]
    fn a_reply_that_was_not_streamed_is_printed_once() {
        let buf = Buf::default();
        let mut r = Renderer::new(Box::new(buf.clone()), false);
        // a service that sends the finished message without text deltas
        r.observe("model_call", &json!({"turn": 1}));
        r.observe("stream", &json!({"event": "response.output_item.done", "data": {}}));
        r.observe("stream", &json!({"event": "response.completed", "data": {}}));
        r.finish_reply("Fertig");
        // a streamed reply is not printed a second time
        r.observe("model_call", &json!({"turn": 2}));
        r.observe("stream", &json!({"event": "response.output_text.delta", "data": {"delta": "Streamed"}}));
        r.observe("stream", &json!({"event": "response.completed", "data": {}}));
        r.finish_reply("Streamed");
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert_eq!(text, "Fertig\nStreamed\n");
    }

    #[test]
    fn clean_keeps_text_newlines_and_tabs_but_no_terminal_sequences() {
        let text = "a\x1b[2Jb\x1b]52;c;cGFzdGVk\x1b\\c\x1b]8;;https://evil.example\x1b\\link\x1b]8;;\x1b\\";
        assert_eq!(clean(text), "abclink");
        assert_eq!(clean("one\ntwo\tthree"), "one\ntwo\tthree");
        assert_eq!(clean("\x1b]52;c;never ended"), "]52;c;never ended");
        // the same sequences with the one-character (8-bit) forms of ESC [, ESC ] and ESC \
        assert_eq!(clean("a\u{9b}2Jb\u{9d}52;c;cGFzdGVk\u{9c}c\u{9d}0;title\x07d\u{85}"), "abcd");
        assert_eq!(clean("é à 標題 \u{a0}"), "é à 標題 \u{a0}");
    }

    #[test]
    fn escapes_in_a_reply_and_a_command_are_shown_as_text() {
        let buf = Buf::default();
        let mut r = Renderer::new(Box::new(buf.clone()), false);
        r.thinking = "full".into();
        let delta =
            |r: &mut Renderer, kind: &str, t: &str| r.observe("stream", &json!({"event": kind, "data": {"delta": t}}));
        delta(&mut r, "response.reasoning_summary_text.delta", "**Pl\x1b[2Jan**\nlook\x1b[H here");
        // a sequence that arrives in parts is left out whole
        for t in [
            "A \x1b",
            "[2",
            "J\u{9b}",
            "2Jreply \x1b]8;;https://evil.example\x1b",
            "\\link\x1b]52;c;cGFz",
            "dGVk\x07.\n",
        ] {
            delta(&mut r, "response.output_text.delta", t);
        }
        // one that never ends is text: nothing of the reply is lost
        delta(&mut r, "response.output_text.delta", "end \x1b]52;open");
        r.observe("stream", &json!({"event": "response.completed", "data": {}}));
        let args = json!({"command": "echo \x1b[2Jhi", "description": "Say\x1b[2J hi"});
        r.observe("tool_start", &json!({"name": "bash", "args": args}));
        r.observe("tool_end", &json!({"name": "bash", "result": "\x1b[31mhi\x1b[0m\n[exit 0, 0.0s]"}));
        r.observe("model_call", &json!({"turn": 2}));
        r.finish_reply("Do\x1b[2Jne");
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(!text.contains('\x1b') && !text.contains(['\x07', '\u{9b}']), "{text:?}");
        assert!(text.contains("A reply link.\nend ]52;open\n"), "{text:?}");
        assert!(text.contains(" ◇ Plan\n   │ look here\n"), "{text:?}");
        assert!(text.contains(" ● Say hi\n   $ echo hi\n   │ hi\n   └ [exit 0, 0.0s]\nDone\n"), "{text:?}");
    }

    #[test]
    fn renderer_shows_commands_and_output_heads() {
        let buf = Buf::default();
        let mut r = Renderer::new(Box::new(buf.clone()), false);
        r.observe("stream", &json!({"event": "response.output_text.delta", "data": {"delta": "Looking."}}));
        r.observe("tool_start", &json!({"name": "bash", "args": {"command": "ls", "description": "List files"}}));
        let out: String = (1..=8).map(|i| format!("f{i}\n")).collect::<String>() + "[exit 0, 0.0s]";
        r.observe("tool_end", &json!({"name": "bash", "result": out}));
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(text.starts_with("Looking.\n ● List files\n   $ ls\n   │ f1\n"));
        assert!(text.contains("   │ … 2 more lines\n   └ [exit 0, 0.0s]\n"));
    }
}
