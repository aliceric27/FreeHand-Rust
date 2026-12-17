//! The interactive session: the input box of `tui`, the conversation printed as it streams, Ctrl-C to stop a turn,
//! and the slash commands. Most of the Python Freehand's full-screen interface (rewind, file snapshots, themes) is not
//! ported; the commands below act on the same session files.

use crate::cli::{record_message, watch_interrupts, Cli};
use crate::render::{self, Renderer};
use crate::runtime::agent::{Agent, TurnError};
use crate::session;
use crate::tui;
use serde_json::{json, Map, Value};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

pub const HELP: &[(&str, &str)] = &[
    ("/new", "start a new session in this directory"),
    ("/resume", "switch to an earlier session (/resume ID)"),
    ("/fork", "copy this conversation into a new session and go on there (also /branch)"),
    ("/rename", "give this session a title"),
    ("/status", "model, credentials, context and cost of this session"),
    ("/model", "switch the model: pick from a list, or /model NAME"),
    ("/effort", "reasoning effort: none, low, medium, high, xhigh or max"),
    ("/usage", "this session's tokens and cost"),
    ("/thinking", "show the model's reasoning summaries: off, titles or full"),
    ("/context", "open the model's editable transcript in $EDITOR"),
    ("/export", "save this session as Markdown (/export notes.md)"),
    ("/skills", "the skills a new session here is told about"),
    ("/help", "commands and keys"),
    ("/quit", "leave (Ctrl-D or Ctrl-C twice also work)"),
];

// Simple choices need no line editor. Let the console echo input without repainting on every key.
fn prompt_line(prompt: &str) -> Option<String> {
    eprint!("{prompt}");
    std::io::stderr().flush().ok()?;
    let mut answer = String::new();
    (std::io::stdin().read_line(&mut answer).ok()? > 0).then_some(answer)
}

/// The first time in a folder: whether the person trusts what is in it. None when they backed out.
fn ask_trust(cwd: &Path) -> Option<bool> {
    let path = session::project_key(cwd);
    #[cfg(windows)]
    let path = tui::display_path(&path);
    eprintln!("Do you trust the files in this folder?\n  {path}");
    eprintln!(
        "Either way, commands run with your permissions: Freehand has no sandbox. Use a container for code you do \
not trust."
    );
    eprintln!("  y  Yes, I trust this folder (its AGENTS.md and project skills are loaded)");
    eprintln!("  n  No (its AGENTS.md and project skills are left out)");
    loop {
        match prompt_line("trust? [y/n] ")?.trim() {
            "Y" | "y" => break set(cwd, true),
            "N" | "n" => break set(cwd, false),
            _ => continue,
        }
    }
}

fn set(cwd: &Path, trusted: bool) -> Option<bool> {
    if let Err(e) = session::set_trust(cwd, trusted) {
        eprintln!("{e}");
    }
    Some(trusted)
}

fn session_row(s: &session::Info) -> String {
    let cost = s.meta.get("cost_usd").and_then(Value::as_f64).unwrap_or(0.0);
    let cost = if cost >= 0.01 { format!(" · ${cost:.2}") } else { String::new() };
    let title = if s.title.is_empty() { "(no title)" } else { &s.title };
    let title = render::clean(title);
    format!("{title}  ({}, {} call{}{cost})", s.id(), s.turns, if s.turns != 1 { "s" } else { "" })
}

fn pick_session(cwd: &Path, wanted: Option<&str>, latest: bool) -> Option<PathBuf> {
    if let Some(w) = wanted.filter(|w| !w.is_empty()) {
        let found = session::find(w);
        if found.is_none() {
            eprintln!("No single session matches '{w}'.");
        }
        return found;
    }
    let found = session::for_cwd(cwd, true);
    if found.is_empty() {
        eprintln!("No earlier session in this directory; starting a new one.");
        return None;
    }
    if latest {
        return Some(found[0].path.clone());
    }
    for (i, s) in found.iter().take(20).enumerate() {
        eprintln!("{:>3}  {}", i + 1, session_row(s));
    }
    let answer = prompt_line("Resume which session? (number, Enter starts a new one) ")?;
    let n: usize = answer.trim().parse().ok()?;
    found.get(n.checked_sub(1)?).map(|s| s.path.clone())
}

pub fn run_interactive(cwd: &Path, args: &Cli, overrides: Map<String, Value>) -> i32 {
    if !std::io::stdin().is_terminal() {
        eprintln!("The interactive session needs a terminal; use `freehand -p \"<task>\"` for scripts.");
        return 2;
    }
    let mut d =
        if args.cont || args.resume.is_some() { pick_session(cwd, args.resume.as_deref(), args.cont) } else { None };
    let resumed = d.is_some();
    if let (Some(old), true) = (&d, args.fork) {
        match session::fork(old) {
            Ok(new) => {
                eprintln!(
                    "Forked {} into {}.",
                    old.file_name().unwrap().to_string_lossy(),
                    new.file_name().unwrap().to_string_lossy()
                );
                d = Some(new);
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }
    let d = match d {
        Some(d) => d,
        None => {
            if session::trust(cwd).is_none() && ask_trust(cwd).is_none() {
                return 0;
            }
            match session::create(Some(cwd), true, &overrides, true) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Cannot create a session: {e}");
                    return 2;
                }
            }
        }
    };
    let mut app = match Repl::open(&d, cwd) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    if resumed {
        let bound: Vec<&str> =
            ["provider", "api_base", "api_key_env"].into_iter().filter(|k| overrides.contains_key(*k)).collect();
        if !bound.is_empty() {
            // the transcript is in the session's provider format
            let flags: Vec<String> = bound.iter().map(|k| format!("--{}", k.replace('_', "-"))).collect();
            eprintln!("Ignored for a resumed session: {}.", flags.join(", "));
        }
        for (k, v) in overrides {
            if !bound.contains(&k.as_str()) {
                app.agent.cfg.insert(k, v); // model and effort apply to it, without becoming defaults
            }
        }
    }
    app.run(args.first.clone())
}

pub struct Repl {
    pub dir: PathBuf,
    pub cwd: PathBuf,
    pub agent: Agent,
    renderer: Arc<Mutex<Renderer>>,
    /// The next message is the session's first: it carries the context block.
    fresh: bool,
    /// The models the picker offers, fetched once.
    models: Option<Vec<(String, String)>>,
}

impl Repl {
    pub fn open(dir: &Path, cwd: &Path) -> Result<Repl, String> {
        let mut agent = Agent::new(dir).map_err(|e| e.to_string())?;
        agent.log_to_stderr = false;
        agent.login_hint = "`freehand login` (in another terminal)".into();
        agent.start()?;
        let renderer = Arc::new(Mutex::new(Renderer::stdout()));
        let r2 = renderer.clone();
        agent.observer = Some(Box::new(move |k, v| r2.lock().unwrap().observe(k, v)));
        let fresh = agent.items.is_empty();
        Ok(Repl { dir: dir.to_path_buf(), cwd: cwd.to_path_buf(), agent, renderer, fresh, models: None })
    }

    fn say(&self, text: &str) {
        self.renderer.lock().unwrap().dim(text);
    }

    fn trusted(&self) -> bool {
        self.agent.cfg.get("project_instructions") != Some(&json!(false))
    }

    /// The logo with the name, the slogan, the model and the folder; then the resumed conversation's title and a
    /// missing credential.
    fn banner(&self) {
        let info = session::info(&self.dir);
        let title = info.as_ref().map(|i| i.title.clone()).filter(|t| !t.is_empty());
        let width = crossterm::terminal::size().map(|(w, _)| w as usize).unwrap_or(80);
        let room = tui::banner_room(width);
        let effort = self.agent.cfg.get("reasoning_effort").and_then(Value::as_str).unwrap_or("").to_string();
        let parts: Vec<String> = [self.agent.model(), effort].into_iter().filter(|p| !p.is_empty()).collect();
        let provider = self.agent.provider.name();
        let extra = if provider == crate::runtime::providers::RESPONSES { vec![] } else { vec![provider.to_string()] };
        let home = std::env::home_dir().map(|p| p.to_string_lossy().into_owned());
        let lines = [
            tui::about_line(&parts, &extra, room),
            tui::short_place(&self.cwd.to_string_lossy(), home.as_deref(), room),
        ];
        let version = format!("{} (Rust)", crate::runtime::agent::RUST_VERSION);
        let mut r = self.renderer.lock().unwrap();
        r.close_line();
        drop(r);
        let mut out = std::io::stdout();
        for row in tui::banner_rows(&version, &lines, width) {
            let _ = writeln!(out, "{row}");
        }
        let _ = writeln!(out);
        let _ = out.flush();
        if let Some(t) = title.filter(|_| !self.fresh) {
            self.say(&format!("Resumed: {t} · {} items", self.agent.items.len()));
        }
        if let Some(problem) = session::credentials_problem(&self.agent.cfg) {
            self.renderer.lock().unwrap().warn(&problem);
        }
    }

    pub fn run(&mut self, first: Option<String>) -> i32 {
        if std::io::stdout().is_terminal() {
            #[cfg(windows)]
            let _ = crossterm::ansi_support::supports_ansi();
            // start on a clean page, as the Python Freehand: the shell commands before are gone, the welcome on top
            print!("\x1b[2J\x1b[3J\x1b[H");
            if let Ok((w, h)) = crossterm::terminal::size() {
                let _ = tui::animate_logo(w as usize, h as usize);
            }
        }
        self.banner();
        let history = crate::runtime::auth::home().join("history.txt");
        let saved = tui::load_history(&std::fs::read_to_string(&history).unwrap_or_default());
        let mut input = tui::Input::new(saved).with_commands(HELP);
        let mut pending = first;
        loop {
            let line = match pending.take() {
                Some(l) => l,
                None => match tui::read_line(&mut input, &render::footer(&self.agent)) {
                    Ok(tui::Read::Line(l)) => l,
                    Ok(tui::Read::Quit) => break,
                    Ok(tui::Read::Model) => {
                        self.choose_model();
                        continue;
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        break;
                    }
                },
            };
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            if let Some(rest) = text.strip_prefix("!!") {
                self.shell(rest.trim(), false);
            } else if let Some(rest) = text.strip_prefix('!') {
                self.shell(rest.trim(), true);
            } else if text.starts_with('/') {
                match self.command(text) {
                    Flow::Quit => break,
                    Flow::Go => {}
                }
            } else {
                self.send(text);
            }
        }
        let _ = tui::write_history(&history, &input.history, 1000);
        0
    }

    /// Run one turn.
    pub fn send(&mut self, text: &str) {
        let at = self.agent.items.len();
        let mut body = text.to_string();
        if self.fresh {
            body = session::context_block(&self.cwd, 40000, self.trusted()) + &body;
            self.fresh = false;
        }
        record_message(&self.dir, at, text);
        watch_interrupts(&self.agent.shared);
        let t0 = std::time::Instant::now();
        let result = std::thread::scope(|scope| {
            let (stop, wait) = std::sync::mpsc::channel::<()>();
            let renderer = self.renderer.clone();
            if std::io::stdout().is_terminal() {
                scope.spawn(move || {
                    let mut tick = 0;
                    while wait
                        .recv_timeout(std::time::Duration::from_millis(100))
                        .is_err_and(|e| e == std::sync::mpsc::RecvTimeoutError::Timeout)
                    {
                        renderer.lock().unwrap().working(tick);
                        tick += 1;
                    }
                });
            }
            let result = self.agent.submit(&body, vec![], true);
            drop(stop);
            result
        });
        self.renderer.lock().unwrap().close_line();
        match result {
            Ok((status, summary)) => {
                if status == "replied" || status == "done" {
                    self.renderer.lock().unwrap().finish_reply(&summary);
                } else {
                    let mut r = self.renderer.lock().unwrap();
                    if status == "error" {
                        r.error(&summary);
                    } else {
                        r.warn(&format!("{status}: {summary}"));
                    }
                }
            }
            Err(TurnError::Cancelled) => {
                self.renderer.lock().unwrap().warn("Interrupted · tell the model what to do instead");
            }
            Err(e) => self.renderer.lock().unwrap().error(&e.to_string()),
        }
        let line = format!("{} · {:.0}s", render::status_text(&self.agent), t0.elapsed().as_secs_f64());
        self.say(&line);
    }

    /// `!command`: run it here and share what it printed with the model.
    fn shell(&mut self, command: &str, share: bool) {
        if command.is_empty() {
            self.say("!command shares output with the model · !!command runs locally only");
            return;
        }
        let mark = if share { "!" } else { "!!" };
        self.renderer.lock().unwrap().line("35", &format!(" {mark} {command}"));
        let workdir = self
            .agent
            .cfg
            .get("workdir")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| self.cwd.clone());
        #[cfg(windows)]
        let mut shell = crate::shell::interactive_command(command);
        #[cfg(unix)]
        let mut shell = {
            let mut cmd = Command::new("bash");
            cmd.args(["-lc", command]);
            cmd
        };
        let out = shell.current_dir(&workdir).stdin(std::process::Stdio::null()).output();
        let (rc, output) = match out {
            Ok(o) => (
                o.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr),
            ),
            Err(e) => (-1, e.to_string()),
        };
        {
            let mut r = self.renderer.lock().unwrap();
            for l in output.lines().take(40) {
                r.dim(&format!("   {l}"));
            }
            if rc != 0 {
                r.warn(&format!("   exit {rc}"));
            }
        }
        if !share {
            return;
        }
        let shared = format!("I ran this command myself:\n$ {command}\n{}\n[exit {rc}]", output.trim_end());
        match self.agent.add_user_context(&shared) {
            Ok(()) => {}
            Err(TurnError::SessionBusy(_)) => self.renderer.lock().unwrap().warn(
                "The model is working on this session in another Freehand window or terminal; this output was not \
                shared.",
            ),
            Err(e) => self.renderer.lock().unwrap().error(&e.to_string()),
        }
    }

    fn switch_to(&mut self, d: PathBuf) {
        match Repl::open(&d, &self.cwd) {
            Ok(new) => {
                *self = new;
                self.banner();
            }
            Err(e) => self.renderer.lock().unwrap().error(&e),
        }
    }

    fn command(&mut self, text: &str) -> Flow {
        let (name, arg) = text.split_once(char::is_whitespace).map(|(a, b)| (a, b.trim())).unwrap_or((text, ""));
        match name {
            "/quit" | "/exit" | "/q" => return Flow::Quit,
            "/help" | "/?" => {
                let mut r = self.renderer.lock().unwrap();
                for (c, about) in HELP {
                    r.dim(&format!("  {c:<10} {about}"));
                }
                r.dim("  !command   run a command here and share its output with the model");
                r.dim("  !!command  run locally without sharing or saving in input history");
            }
            "/new" | "/clear" => {
                if session::trust(&self.cwd).is_none() && ask_trust(&self.cwd).is_none() {
                    return Flow::Go;
                }
                match session::create(Some(&self.cwd), true, &Map::new(), true) {
                    Ok(d) => self.switch_to(d),
                    Err(e) => self.renderer.lock().unwrap().error(&e.to_string()),
                }
            }
            "/resume" => {
                if let Some(d) = pick_session(&self.cwd, Some(arg).filter(|a| !a.is_empty()), false) {
                    self.switch_to(d);
                }
            }
            "/fork" | "/branch" => match session::fork(&self.dir) {
                Ok(d) => {
                    self.say(&format!("Forked into {}.", d.file_name().unwrap().to_string_lossy()));
                    self.switch_to(d);
                }
                Err(e) => self.renderer.lock().unwrap().error(&e),
            },
            "/rename" => {
                if arg.is_empty() {
                    self.say("Give the title after /rename.");
                } else if let Err(e) = session::set_title(&self.dir, arg) {
                    self.renderer.lock().unwrap().error(&e.to_string());
                } else {
                    self.say(&format!("Renamed to {arg}."));
                }
            }
            "/status" | "/usage" => {
                let auth = self.agent.meta.get("auth").and_then(Value::as_str).unwrap_or("not used yet").to_string();
                let lines = [
                    render::status_text(&self.agent),
                    format!(
                        "provider {} · api {} · credential {auth}",
                        self.agent.provider.name(),
                        self.agent.cfg.get("api_base").and_then(Value::as_str).unwrap_or("")
                    ),
                    format!("session {}", self.dir.display()),
                ];
                for l in lines {
                    self.say(&l);
                }
            }
            "/model" => self.set_model(arg),
            "/effort" => match crate::chat::set_effort(&mut self.agent, &self.dir, arg) {
                Ok(()) => self.say(&format!("Reasoning effort: {arg}.")),
                Err(e) => {
                    let now = self.agent.cfg.get("reasoning_effort").and_then(Value::as_str).unwrap_or("").to_string();
                    self.say(&format!("Effort is {now}. {e}"));
                }
            },
            "/thinking" => {
                let mut r = self.renderer.lock().unwrap();
                if ["off", "titles", "full"].contains(&arg) {
                    r.thinking = arg.to_string();
                    r.dim(&format!("Reasoning summaries: {arg}."));
                } else {
                    let now = r.thinking.clone();
                    r.dim(&format!("Reasoning summaries: {now}. Choose off, titles or full."));
                }
            }
            "/context" => self.edit_context(),
            "/export" => {
                let target = if arg.is_empty() {
                    self.cwd.join(format!("{}.md", self.dir.file_name().unwrap().to_string_lossy()))
                } else {
                    self.cwd.join(arg)
                };
                match std::fs::write(&target, session::export_markdown(&self.dir, 60)) {
                    Ok(()) => self.say(&format!("Exported to {}", target.display())),
                    Err(e) => self.renderer.lock().unwrap().error(&e.to_string()),
                }
            }
            "/skills" => {
                let found = session::skills(&self.cwd, self.trusted());
                if found.is_empty() {
                    self.say("No skills.");
                }
                for s in found {
                    self.say(&format!("{}  {}", s.name, s.description));
                }
            }
            _ => self.say(&format!("Unknown command {name}; /help lists them.")),
        }
        Flow::Go
    }

    /// The model picker: the provider's models, fetched the first time.
    fn choose_model(&mut self) {
        if self.models.is_none() {
            self.say("Listing the models…");
            match session_models(&self.agent) {
                Ok(list) => self.models = Some(list),
                Err(e) => {
                    self.renderer.lock().unwrap().error(&e);
                    self.say("Name the model instead: /model NAME.");
                    return;
                }
            }
        }
        let items = self.models.clone().unwrap_or_default();
        let mut picker = tui::Picker::new("Switch model", items, &self.agent.model());
        match tui::pick(&mut picker) {
            Ok(Some(model)) if model != self.agent.model() => self.set_model(&model),
            Ok(_) => {}
            Err(e) => self.renderer.lock().unwrap().error(&e.to_string()),
        }
    }

    fn set_model(&mut self, arg: &str) {
        if arg.is_empty() {
            self.choose_model();
            return;
        }
        if let Err(e) = crate::chat::switch_model(&mut self.agent, &self.dir, arg) {
            self.renderer.lock().unwrap().error(&e);
            return;
        }
        let model = arg;
        self.say(&format!("Model: {model}."));
    }

    /// /context: the model's editable transcript in $EDITOR; the edit is adopted before the next call.
    fn edit_context(&mut self) {
        let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).unwrap_or_else(|_| {
            if cfg!(windows) {
                "notepad.exe".into()
            } else {
                "vi".into()
            }
        });
        let path = self.dir.join("transcript.json");
        #[cfg(windows)]
        let status = Command::new(&editor).arg(&path).status();
        #[cfg(unix)]
        let status = Command::new("sh").arg("-c").arg(format!("{editor} \"$1\"")).arg("sh").arg(&path).status();
        if let Err(e) = status {
            self.renderer.lock().unwrap().error(&format!("cannot start {editor}: {e}"));
            return;
        }
        self.agent.load_transcript_if_edited("between turns");
    }
}

/// The models of the session's own API, asked with the credential its calls use: (slug, display name).
fn session_models(agent: &Agent) -> Result<Vec<(String, String)>, String> {
    let name = agent.provider.name();
    let default_base = crate::runtime::providers::defaults(name).0;
    let base = agent.cfg.get("api_base").and_then(Value::as_str).filter(|b| !b.is_empty()).unwrap_or(default_base);
    let token = agent.credentials(false).map_err(|e| format!("{e:?}"))?.0;
    if token.is_none() && base.trim_end_matches('/') == default_base.trim_end_matches('/') {
        return Err(session::credentials_problem(&agent.cfg).unwrap_or_else(|| "No credential.".into()));
    }
    let list = crate::cli::fetch_models(name, &token.unwrap_or_default(), base)
        .map_err(|e| format!("Could not list the models at {base}: {e}"))?;
    Ok(list.into_iter().map(|(slug, n, _)| (slug, n)).collect())
}

enum Flow {
    Go,
    Quit,
}
