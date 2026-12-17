//! Command line entry point: the interactive session, headless runs and the subcommands.

use crate::render::{self, JsonEvents, Renderer, JSON_SCHEMA};
use crate::runtime::agent::{self, Agent, TurnError, RUST_VERSION, VERSION};
use crate::runtime::calltrace;
use crate::runtime::http;
use crate::runtime::providers::{self, ANTHROPIC, CHAT, RESPONSES};
use crate::runtime::{agent::Shared, auth};
use crate::session;
use crate::util;
use clap::{Parser, Subcommand};
use serde_json::{json, Map, Value};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub const UNTRUSTED_HEADLESS: &str =
    "This folder is not trusted, so its AGENTS.md and project skills are left out. To \
load them, run `freehand` here once and trust the folder.";

/// `freehand login <service>` saves an API key under the variable the provider reads it from.
pub const KEY_SERVICES: &[(&str, &str, &str, &str)] = &[
    ("openai", "OpenAI", RESPONSES, "OPENAI_API_KEY"),
    ("anthropic", "Anthropic", ANTHROPIC, "ANTHROPIC_API_KEY"),
    ("openrouter", "OpenRouter", CHAT, "OPENROUTER_API_KEY"),
    ("aimlapi", "AI/ML API", CHAT, "AIMLAPI_API_KEY"),
    ("gemini", "Google Gemini", CHAT, "GEMINI_API_KEY"),
    ("deepseek", "DeepSeek", CHAT, "DEEPSEEK_API_KEY"),
    ("kimi", "Moonshot Kimi", CHAT, "MOONSHOT_API_KEY"),
    ("kimi-cn", "Moonshot Kimi (CN)", CHAT, "MOONSHOT_API_KEY"),
    ("qwen", "Alibaba Qwen", CHAT, "DASHSCOPE_API_KEY"),
    ("qwen-cn", "Alibaba Qwen (CN)", CHAT, "DASHSCOPE_API_KEY"),
    ("zai", "Z.ai GLM", CHAT, "ZAI_API_KEY"),
    ("zhipu", "Zhipu GLM (CN)", CHAT, "ZHIPU_API_KEY"),
    ("minimax", "MiniMax", CHAT, "MINIMAX_API_KEY"),
    ("minimax-cn", "MiniMax (CN)", CHAT, "MINIMAX_API_KEY"),
    ("xai", "xAI", CHAT, "XAI_API_KEY"),
    ("groq", "Groq", CHAT, "GROQ_API_KEY"),
    ("mistral", "Mistral", CHAT, "MISTRAL_API_KEY"),
    ("bedrock", "Amazon Bedrock", ANTHROPIC, "AWS_BEARER_TOKEN_BEDROCK"),
    ("bedrock-openai", "Bedrock (OpenAI API)", CHAT, "AWS_BEARER_TOKEN_BEDROCK"),
    ("azure", "Azure OpenAI", RESPONSES, "AZURE_OPENAI_API_KEY"),
    ("azure-claude", "Azure Foundry Claude", ANTHROPIC, "ANTHROPIC_FOUNDRY_API_KEY"),
];

#[derive(Parser, Debug)]
#[command(name = "freehand", version = RUST_VERSION)]
#[command(about = "An agent harness that leaves the decisions to the model. Run \
without a command for an interactive session in the current directory.")]
pub struct Cli {
    /// run TASK without the interactive UI; activity goes to stderr, the final summary to stdout. `-p -` reads TASK
    /// from standard input
    #[arg(short = 'p', long = "print", value_name = "TASK", allow_hyphen_values = true)]
    pub task: Option<String>,
    /// with -p: print one JSON event per line on stdout (text, tool_start, tool_end, context_edit, ..., then result)
    #[arg(long)]
    pub json: bool,
    /// continue the most recent session in this directory (with -p: TASK is its next message)
    #[arg(short = 'c', long = "continue")]
    pub cont: bool,
    /// resume a session by ID (prefix), or the latest one in this directory
    #[arg(long, num_args = 0..=1, default_missing_value = "", value_name = "SESSION")]
    pub resume: Option<String>,
    /// with --resume or -c: go on in a copy of the session, leaving it as it was
    #[arg(long, alias = "fork-session")]
    pub fork: bool,
    /// model for this session
    #[arg(long)]
    pub model: Option<String>,
    /// reasoning effort for this session (none: thinking off)
    #[arg(long, value_parser = ["none", "low", "medium", "high", "xhigh", "max"])]
    pub effort: Option<String>,
    /// the model API: OpenAI Responses (default), Anthropic, or OpenAI-compatible Chat Completions (--api-base)
    #[arg(long, value_parser = [RESPONSES, ANTHROPIC, CHAT])]
    pub provider: Option<String>,
    /// API base URL, e.g. https://openrouter.ai/api/v1 for --provider openai-chat
    #[arg(long)]
    pub api_base: Option<String>,
    /// environment variable that holds the API key
    #[arg(long)]
    pub api_key_env: Option<String>,
    #[command(subcommand)]
    pub command: Option<Cmd>,
    /// the session's first message, when the first word is not a command
    #[arg(skip)]
    pub first: Option<String>,
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Continue with ChatGPT (your ChatGPT plan), or save an API key: `login openai`, `login anthropic`
    Login {
        /// chatgpt (the default) signs in through the browser; the others ask for an API key
        #[arg(default_value = "chatgpt")]
        service: String,
        /// save a key under this variable's name instead, for a gateway or another service that config.json names
        /// with "api_key_env"
        #[arg(long, value_name = "NAME")]
        key_env: Option<String>,
        /// make this the provider of new sessions
        #[arg(long)]
        default: bool,
        /// the region of a regional service (bedrock: default AWS_REGION or us-east-1)
        #[arg(long)]
        region: Option<String>,
        /// the resource name in an Azure service's address (azure, azure-claude)
        #[arg(long)]
        resource: Option<String>,
        /// the deployment name an Azure service calls the model by
        #[arg(long)]
        deployment: Option<String>,
        /// register another ChatGPT account
        #[arg(long)]
        new_account: bool,
        /// local callback port
        #[arg(long, default_value_t = auth::DEFAULT_PORT)]
        port: u16,
        /// print the sign-in link instead of opening a browser
        #[arg(long)]
        no_browser: bool,
    },
    /// revoke and remove the ChatGPT sign-in, or remove a saved API key
    Logout {
        #[arg(default_value = "chatgpt")]
        service: String,
        /// remove the key saved under this variable's name
        #[arg(long, value_name = "NAME")]
        key_env: Option<String>,
    },
    /// show the sign-in and which API keys are there
    Status,
    /// list the models you can use
    Models {
        /// default: the provider of new sessions
        #[arg(long, value_parser = [RESPONSES, ANTHROPIC, CHAT])]
        provider: Option<String>,
    },
    /// list, export or delete sessions
    Sessions {
        #[arg(default_value = "list", value_parser = ["list", "export", "rm"])]
        action: String,
        /// session ID (a unique prefix is enough)
        id: Option<String>,
        /// list sessions from every directory
        #[arg(long)]
        all: bool,
        #[arg(long, default_value_t = 30)]
        limit: usize,
        /// export: write to this file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// rm: do not ask
        #[arg(short, long)]
        yes: bool,
    },
    /// what each model call of a session was sent and got back
    Trace {
        /// session ID (a unique prefix; default: the latest session here)
        id: Option<String>,
        /// print request N exactly as it was sent (JSON)
        #[arg(long)]
        request: Option<i64>,
        /// rebuild every request and check it against its hash
        #[arg(long)]
        verify: bool,
        /// --request: write to this file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// list the skills a session here is told about
    Skills,
    /// open the desktop window: projects, conversations and a composer, on the same sessions
    App,
    /// run the session in $FREEHAND_SESSION (default /freehand) headless: the container mode of the runtime
    #[command(hide = true)]
    Run,
}

const COMMANDS: &[&str] = &["login", "logout", "status", "models", "sessions", "trace", "skills", "app", "run", "help"];
const VALUE_OPTIONS: &[&str] = &["-p", "--print", "--model", "--effort", "--provider", "--api-base", "--api-key-env"];

/// `freehand "fix the failing test"`: a first word that is not a subcommand is the session's first message. Returns
/// the arguments without it, and the message.
pub fn first_message(argv: &[String]) -> (Vec<String>, Option<String>) {
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "--" {
            return (argv.to_vec(), None);
        }
        if arg.starts_with('-') && arg != "-" {
            i += if VALUE_OPTIONS.contains(&arg.as_str()) { 2 } else { 1 };
            if arg == "--resume" && i < argv.len() && !argv[i].starts_with('-') && !COMMANDS.contains(&argv[i].as_str())
            {
                i += 1; // its optional session ID
            }
            continue;
        }
        if COMMANDS.contains(&arg.as_str()) {
            return (argv.to_vec(), None);
        }
        let mut rest = argv[..i].to_vec();
        rest.extend_from_slice(&argv[i + 1..]);
        return (rest, Some(arg.clone()));
    }
    (argv.to_vec(), None)
}

/// The cancel flag of the turn running now; Ctrl-C sets it.
fn current() -> &'static Mutex<Option<Arc<Shared>>> {
    static C: OnceLock<Mutex<Option<Arc<Shared>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(None))
}

pub fn watch_interrupts(shared: &Arc<Shared>) {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    *current().lock().unwrap() = Some(shared.clone());
    INSTALLED.get_or_init(|| {
        let _ = ctrlc::set_handler(|| {
            if let Some(s) = current().lock().unwrap().as_ref() {
                s.cancel();
            }
        });
    });
}

/// True when *exe* is the program of a macOS app bundle (`X.app/Contents/MacOS/`) and was given nothing to do:
/// Finder opened the app, and the app is the window. In a terminal the bare command stays the interactive mode.
pub fn opened_as_app(exe: Option<&Path>, args: &[String]) -> bool {
    let Some(exe) = exe else { return false };
    let macos = exe.parent();
    let contents = macos.and_then(Path::parent);
    let bundle = contents.and_then(Path::parent);
    let in_bundle = macos.is_some_and(|d| d.ends_with("Contents/MacOS"))
        && bundle.is_some_and(|b| b.extension().is_some_and(|e| e == "app"));
    in_bundle && args.iter().all(|a| a.starts_with("-psn_"))
}

pub fn main(argv: Vec<String>) -> i32 {
    let (rest, first) = first_message(&argv);
    let mut full = vec!["freehand".to_string()];
    full.extend(rest);
    let mut args = match Cli::try_parse_from(full) {
        Ok(a) => a,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() { 2 } else { 0 };
        }
    };
    args.first = first;
    if args.first.is_some() && args.task.is_some() {
        eprintln!(
            "freehand: error: give the task once: after -p, or as '{}' without -p",
            args.first.as_deref().unwrap_or("")
        );
        return 2;
    }
    if let Err(e) = session::read_settings() {
        eprintln!("{e}"); // going on would mean the defaults, and writing over the file
        return 2;
    }
    if let Some(cmd) = args.command.take() {
        return match cmd {
            Cmd::Login { service, key_env, default, region, resource, deployment, new_account, port, no_browser } => {
                cmd_login(&service, key_env, default, region, resource, deployment, new_account, port, no_browser)
            }
            Cmd::Logout { service, key_env } => cmd_logout(&service, key_env),
            Cmd::Status => cmd_status(),
            Cmd::Models { provider } => cmd_models(provider),
            Cmd::Sessions { action, id, all, limit, output, yes } => cmd_sessions(&action, id, all, limit, output, yes),
            Cmd::Trace { id, request, verify, output } => cmd_trace(id, request, verify, output),
            Cmd::Skills => cmd_skills(),
            Cmd::App => cmd_app(args.resume.as_deref(), args.cont),
            Cmd::Run => agent::container_main(),
        };
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut overrides = Map::new();
    for (k, v) in [
        ("model", &args.model),
        ("reasoning_effort", &args.effort),
        ("provider", &args.provider),
        ("api_base", &args.api_base),
        ("api_key_env", &args.api_key_env),
    ] {
        if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
            overrides.insert(k.into(), json!(v));
        }
    }
    if args.provider.as_deref() == Some(CHAT) && !(args.api_base.is_some() && args.model.is_some()) {
        eprintln!(
            "--provider openai-chat needs --api-base and --model (for example --api-base https://openrouter.ai/api/v1 \
--model <model id> --api-key-env OPENROUTER_API_KEY)."
        );
        return 2;
    }
    if let Some(task) = args.task.clone() {
        return run_print(&task, &cwd, overrides, args.json, args.cont, args.resume.clone());
    }
    crate::repl::run_interactive(&cwd, &args, overrides)
}

/// Headless: one task, activity on stderr, the model's final reply on stdout. With *cont* or *resume* the task is the
/// next message of an earlier session; `-` reads the task from standard input.
pub fn run_print(
    task: &str,
    cwd: &Path,
    overrides: Map<String, Value>,
    as_json: bool,
    cont: bool,
    resume: Option<String>,
) -> i32 {
    let mut task = task.to_string();
    if task.trim() == "-" {
        task.clear();
        let _ = std::io::stdin().read_to_string(&mut task);
    }
    if task.trim().is_empty() {
        eprintln!("No task: give it after -p, or use `-p -` and write it to standard input.");
        return 2;
    }
    let mut d: Option<PathBuf> = None;
    match resume.as_deref() {
        Some(id) if !id.is_empty() => match session::find(id) {
            Some(found) => d = Some(found),
            None => {
                eprintln!("No single session matches '{id}' (see `freehand sessions --all`).");
                return 2;
            }
        },
        _ if cont || resume.is_some() => match session::for_cwd(cwd, false).first() {
            Some(s) => d = Some(s.path.clone()),
            None => eprintln!("No earlier session in this directory; starting a new one."),
        },
        _ => {}
    }
    let (rc, summary) = match d {
        Some(d) => {
            let bound: Vec<&str> =
                ["provider", "api_base", "api_key_env"].into_iter().filter(|k| overrides.contains_key(*k)).collect();
            if !bound.is_empty() {
                // a session keeps the API it was started with
                let flags: Vec<String> = bound.iter().map(|k| format!("--{}", k.replace('_', "-"))).collect();
                eprintln!("Ignored for a resumed session: {}.", flags.join(", "));
            }
            let kept: Map<String, Value> =
                overrides.into_iter().filter(|(k, _)| !bound.contains(&k.as_str())).collect();
            run_headless(&d, as_json, Some(task.trim()), &kept)
        }
        None => {
            let trusted = session::trust(cwd) == Some(true);
            if !trusted
                && (!session::project_files(cwd).is_empty()
                    || session::skills(cwd, true) != session::skills(cwd, false))
            {
                eprintln!("{UNTRUSTED_HEADLESS}");
            }
            let d = match session::create(Some(cwd), false, &overrides, true) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Cannot create a session: {e}");
                    return 2;
                }
            };
            let mut probe = Agent::new(&d).expect("session directory");
            probe.log_to_stderr = false;
            probe.load_config();
            if let Some(problem) = session::credentials_problem(&probe.cfg) {
                // before any request: the service would only answer 401
                let _ = std::fs::remove_dir_all(&d);
                let _ = std::fs::remove_dir_all(calltrace::trace_dir(&d));
                eprintln!("{problem}");
                if as_json {
                    println!(
                        "{}",
                        crate::pyjson::dumps(&json!({"type": "result", "status": "error", "summary": problem}))
                    );
                }
                return 2;
            }
            let body = format!("{}{}\n", session::context_block(cwd, 40000, trusted), task.trim());
            if let Err(e) = std::fs::write(d.join("task.md"), body) {
                eprintln!("Cannot write the task: {e}");
                return 2;
            }
            run_headless(&d, as_json, None, &Map::new())
        }
    };
    if !summary.is_empty() {
        // the answer is what stdout is for: `x=$(freehand -p ...)` must not take an error for one
        if rc == 0 {
            println!("{summary}");
        } else {
            eprintln!("{summary}");
        }
    }
    rc
}

/// Run a session without the interface. A new one works on its task.md; with *message* an earlier one gets that as
/// its next message and ends when the model replies. Returns (exit code, the reply to print).
pub fn run_headless(d: &Path, as_json: bool, message: Option<&str>, overrides: &Map<String, Value>) -> (i32, String) {
    let mut agent = match Agent::new(d) {
        Ok(a) => a,
        Err(e) => return (2, format!("cannot open {}: {e}", d.display())),
    };
    agent.log_to_stderr = false;
    let events: Option<Arc<Mutex<JsonEvents<std::io::Stdout>>>> =
        as_json.then(|| Arc::new(Mutex::new(JsonEvents { out: std::io::stdout() })));
    let renderer = Arc::new(Mutex::new(Renderer::stderr()));
    match &events {
        Some(ev) => {
            let ev2 = ev.clone();
            agent.observer = Some(Box::new(move |k, v| ev2.lock().unwrap().observe(k, v)));
            ev.lock().unwrap().emit(
                &json!({"type": "session", "schema": JSON_SCHEMA, "id": d.file_name().unwrap().to_string_lossy(),
                "path": d.to_string_lossy(), "version": VERSION, "resumed": message.is_some()}),
            );
        }
        None => {
            let r2 = renderer.clone();
            agent.observer = Some(Box::new(move |k, v| r2.lock().unwrap().observe(k, v)));
        }
    }
    watch_interrupts(&agent.shared);
    let stopped = |agent: &mut Agent| {
        renderer.lock().unwrap().close_line();
        agent.interrupted();
        agent.finish("interrupted", "interrupted by the user");
    };
    let result: Result<(String, String, i32), TurnError> = match message {
        None => agent.run().map(|rc| {
            let status = agent.meta.get("status").and_then(Value::as_str).unwrap_or("").to_string();
            let summary = agent.meta.get("finish_summary").and_then(Value::as_str).unwrap_or("").to_string();
            (status, summary, rc)
        }),
        Some(text) => {
            if let Err(e) = agent.start() {
                return (2, e);
            }
            agent.cfg.extend(overrides.clone());
            if let Some(problem) = session::credentials_problem(&agent.cfg) {
                if let Some(ev) = &events {
                    ev.lock().unwrap().emit(&json!({"type": "result", "status": "error", "summary": problem,
                        "session": d.to_string_lossy()}));
                    return (2, String::new());
                }
                return (2, problem);
            }
            record_message(d, agent.items.len(), text);
            // For a message, submit_with runs `stopped` while it holds the session lock, so the save cannot land in a
            // turn another process started on this session after the lock was let go.
            agent.submit_with(text, vec![], false, stopped).map(|(status, summary)| {
                let rc = if status == "error" || status == "stopped_usage_limit" { 1 } else { 0 };
                (status, summary, rc)
            })
        }
    };
    let (status, summary, rc) = match result {
        Ok(r) => r,
        Err(TurnError::Cancelled) => {
            if message.is_none() {
                stopped(&mut agent);
            }
            return (130, String::new());
        }
        Err(e) => return (1, e.to_string()),
    };
    renderer.lock().unwrap().close_line();
    if let Some(ev) = &events {
        let m = &agent.meta;
        let usage: Map<String, Value> = [
            "model_calls",
            "tool_calls",
            "input_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "output_tokens",
            "cost_usd",
        ]
        .iter()
        .map(|k| (k.to_string(), m.get(*k).cloned().unwrap_or(Value::Null)))
        .collect();
        ev.lock()
            .unwrap()
            .emit(&json!({"type": "result", "status": status, "summary": summary, "session": d.to_string_lossy(),
            "model": agent.cfg.get("model"), "usage": usage}));
        return (rc, String::new());
    }
    let line = format!("{} · {status} · session {}", render::status_text(&agent), d.display());
    renderer.lock().unwrap().dim(&line);
    (rc, summary)
}

/// Each message that started a turn: where the transcript stood before it (messages.json, as the Python interface
/// keeps it; session lists are ordered by its last time).
pub fn record_message(d: &Path, items: usize, text: &str) {
    let path = d.join("messages.json");
    let mut records = util::read_json(&path).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default();
    records.push(json!({"items": items, "commit": null, "text": text.chars().take(4000).collect::<String>(),
        "time": util::float(util::now())}));
    let _ = util::write_json(&path, &Value::Array(records));
}

// ---- sign-in ------------------------------------------------------------------------------------ //

pub fn plan_line() -> String {
    format!("Using ChatGPT plan · Manage usage: {}", auth::USAGE_URL)
}

/// A key typed without echo, or the first line of a pipe; never an argument, which the shell would record.
fn read_secret(prompt: &str) -> std::io::Result<String> {
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        let mut line = String::new();
        stdin.lock().read_line(&mut line)?;
        return Ok(line.trim().to_string());
    }
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    #[cfg(windows)]
    let (handle, old) = {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::{GetConsoleMode, SetConsoleMode, ENABLE_ECHO_INPUT};
        let handle = stdin.as_raw_handle();
        let mut mode = 0;
        // Fail closed rather than reading a visible credential if the console rejects the change.
        unsafe {
            if GetConsoleMode(handle, &mut mode) == 0 || SetConsoleMode(handle, mode & !ENABLE_ECHO_INPUT) == 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        (handle, mode)
    };
    #[cfg(unix)]
    // SAFETY: termios calls on stdin's descriptor; the old settings are restored before returning.
    let old = unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        libc::tcgetattr(0, &mut t);
        let old = t;
        t.c_lflag &= !libc::ECHO;
        libc::tcsetattr(0, libc::TCSANOW, &t);
        old
    };
    let mut line = String::new();
    let r = stdin.lock().read_line(&mut line);
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Console::SetConsoleMode(handle, old);
    }
    #[cfg(unix)]
    unsafe {
        libc::tcsetattr(0, libc::TCSANOW, &old);
    }
    eprintln!();
    r.map(|_| line.trim().to_string())
}

/// A line typed at a terminal, or *offered* when nothing is typed or nobody is there to type it.
fn read_line(prompt: &str, offered: &str) -> String {
    if !std::io::stdin().is_terminal() {
        return offered.to_string();
    }
    if offered.is_empty() {
        eprint!("{prompt}: ");
    } else {
        eprint!("{prompt} [{offered}]: ");
    }
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    let t = line.trim();
    if t.is_empty() {
        offered.to_string()
    } else {
        t.to_string()
    }
}

/// Save an API key under *name* in auth.json and, when it is the only credential there is or *default* is set, make
/// its provider (and service preset) the one new sessions use. Returns what to tell the person, and whether another
/// provider is still the default.
#[allow(clippy::too_many_arguments)]
fn save_key(
    label: &str,
    provider: Option<&str>,
    name: &str,
    key: &str,
    default: bool,
    service: &str,
    places: &[(String, String)],
    model: Option<&str>,
) -> Result<(Vec<String>, bool), String> {
    let store = auth::Store::default();
    let others = store.has_login() || KEY_SERVICES.iter().any(|s| providers::api_key(s.3).is_some());
    store.set_api_key(name, Some(key)).map_err(|e| e.to_string())?;
    let mut said = vec![format!(
        "Saved in {} (only your account can read it). It is used when {name} is not set in the environment.",
        store.path.display()
    )];
    let Some(provider) = provider else {
        said.push(format!("Name it in the settings that use it: \"api_key_env\": \"{name}\"."));
        return Ok((said, false));
    };
    let extra = session::service_settings(service, places, model)?;
    let settings = session::load_settings();
    let current = settings.get("provider").and_then(Value::as_str).unwrap_or(RESPONSES);
    let same_service =
        current == provider && extra.iter().filter(|(k, _)| *k != "model").all(|(k, v)| settings.get(k) == Some(v));
    if default || (!same_service && !others) {
        let dropped = session::set_default_provider(provider, &extra)?;
        let note = if dropped.is_empty() {
            ".".to_string()
        } else {
            format!(
                " (removed the previous provider's {} from {}).",
                dropped.join(", "),
                session::settings_path().display()
            )
        };
        said.push(format!("New sessions use {label}{note}"));
        return Ok((said, false));
    }
    Ok((said, !same_service))
}

/// On a machine reached over SSH, or in a container, the browser that signs in is on another computer.
fn remote_sign_in(port: u16) -> Option<String> {
    if std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some() {
        return Some(format!(
            "This is a remote machine: the sign-in ends at 127.0.0.1:{port} here. Forward that port from your own \
                computer \
first (ssh -L {port}:127.0.0.1:{port} <this host>), then open the link there."
        ));
    }
    if Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists() {
        return Some(format!(
            "This is a container: the sign-in ends at 127.0.0.1:{port} inside it, which your browser cannot reach. \
                Sign in \
on your own machine instead, or publish the port."
        ));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn cmd_login(
    service: &str,
    key_env: Option<String>,
    default: bool,
    region: Option<String>,
    resource: Option<String>,
    deployment: Option<String>,
    new_account: bool,
    port: u16,
    no_browser: bool,
) -> i32 {
    if key_env.is_none() && ["copilot", "vertex", "vertex-claude"].contains(&service) {
        eprintln!("{service} is not supported by the Rust port of Freehand; use the Python Freehand for it.");
        return 1;
    }
    let target: Option<(String, Option<&str>, String)> = match &key_env {
        Some(env) => Some((env.clone(), None, env.clone())),
        None => KEY_SERVICES.iter().find(|s| s.0 == service).map(|s| (s.1.to_string(), Some(s.2), s.3.to_string())),
    };
    if target.is_none() && service != "chatgpt" {
        eprintln!(
            "Unknown service '{service}'. Services: chatgpt, {}.",
            KEY_SERVICES.iter().map(|s| s.0).collect::<Vec<_>>().join(", ")
        );
        return 2;
    }
    if let Some((label, provider, name)) = target {
        // the places the service's address leaves open, from the flags or typed at a terminal
        let mut places = vec![];
        if key_env.is_none() {
            for (place, offered) in session::service_places(service) {
                let given = match place.as_str() {
                    "region" => region.clone(),
                    "resource" => resource.clone(),
                    _ => None,
                };
                let value =
                    given.unwrap_or_else(|| read_line(&format!("{label} {place}"), &offered)).trim().to_string();
                if let Some(problem) = session::place_problem(&place, &value) {
                    eprintln!(
                        "{problem}{}",
                        if value.is_empty() { format!(" Pass --{place}.") } else { String::new() }
                    );
                    return 1;
                }
                places.push((place, value));
            }
        }
        let preset = if key_env.is_none() { session::service(service) } else { None };
        let model = preset.filter(|p| p.deployment).map(|p| {
            deployment
                .clone()
                .unwrap_or_else(|| read_line(&format!("{label} deployment name"), p.model.unwrap_or("")))
                .trim()
                .to_string()
        });
        let key = match read_secret(&format!("{label} API key (not shown): ")) {
            Ok(k) => k,
            Err(_) => return 1,
        };
        if key.is_empty() {
            eprintln!("No key given; nothing was saved.");
            return 1;
        }
        let (said, other_default) =
            match save_key(&label, provider, &name, &key, default, service, &places, model.as_deref()) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
        println!("{}", said.join("\n"));
        if other_default {
            let extra = session::service_settings(service, &places, model.as_deref()).unwrap_or_default();
            let mut flags = format!("--provider {}", provider.unwrap_or(""));
            if let Some(b) = extra.get("api_base").and_then(Value::as_str) {
                flags += &format!(" --api-base {b} --api-key-env {name}");
            }
            if let Some(m) = model.filter(|_| preset.map(|p| p.deployment).unwrap_or(false)) {
                flags += &format!(" --model {m}");
            }
            println!("Use it with `freehand {flags}`, or make it the default: `freehand login {service} --default`.");
        }
        return 0;
    }
    let store = auth::Store::default();
    let hint = remote_sign_in(port);
    if let Some(h) = &hint {
        eprintln!("{h}");
    }
    let quiet = no_browser || hint.is_some();
    let open = move |url: &str| {
        if quiet {
            eprintln!("Open this link to sign in:\n{url}");
        } else {
            eprintln!("Opening your browser to sign in. If it does not open, use this link:\n{url}");
            auth::open_browser(url);
        }
    };
    let notify = |m: &str| eprintln!("{m}");
    let (acct, first) = match auth::login(&store, new_account, port, &open, &notify, Duration::from_secs(600)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Sign-in failed: {e:?}");
            return 1;
        }
    };
    let who =
        acct.get("email").and_then(Value::as_str).or_else(|| acct.get("subject").and_then(Value::as_str)).unwrap_or("");
    println!("Signed in with ChatGPT as {who}.");
    if !util::truthy(acct.get("plan_usage")) {
        println!(
            "Plan usage was not granted, so Freehand cannot use your ChatGPT plan with this sign-in. Run `freehand \
login` again and allow it, or use your own API key (`freehand login openai`)."
        );
        return 1;
    }
    if first {
        println!(
            "\nYou're using your ChatGPT plan\nFreehand's requests count toward your ChatGPT plan usage. You can cap \
Freehand's weekly share or check your usage at {}\n",
            auth::USAGE_URL
        );
    }
    println!("{}", plan_line());
    if default {
        if let Err(e) = session::set_default_provider(RESPONSES, &Map::new()) {
            eprintln!("{e}");
            return 1;
        }
    }
    0
}

fn cmd_logout(service: &str, key_env: Option<String>) -> i32 {
    let store = auth::Store::default();
    let target = match &key_env {
        Some(env) => Some((env.clone(), env.clone())),
        None => KEY_SERVICES.iter().find(|s| s.0 == service).map(|s| (s.1.to_string(), s.3.to_string())),
    };
    if let Some((label, name)) = target {
        match store.set_api_key(&name, None) {
            Ok(true) => println!("Removed the saved {label} API key."),
            Ok(false) => println!("No {label} API key is saved."),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
        return 0;
    }
    if service != "chatgpt" {
        eprintln!("Unknown service '{service}'.");
        return 2;
    }
    if !store.active().map(|a| util::truthy(a.get("refresh_token"))).unwrap_or(false) {
        println!("Not signed in.");
        return 0;
    }
    if auth::logout(&store) {
        println!("Signed out; the refresh token was revoked.");
    } else {
        println!(
            "Signed out locally, but revocation could not be confirmed. To be sure, disconnect Freehand in ChatGPT \
Settings > Security and login > Sign in with ChatGPT."
        );
    }
    0
}

/// Every credential Freehand could use, without showing any of them.
fn cmd_status() -> i32 {
    let store = auth::Store::default();
    let acct = store.active();
    let signed_in = acct.as_ref().map(|a| util::truthy(a.get("refresh_token"))).unwrap_or(false);
    if let (true, Some(a)) = (signed_in, &acct) {
        let who =
            a.get("email").and_then(Value::as_str).or_else(|| a.get("subject").and_then(Value::as_str)).unwrap_or("");
        println!("Signed in with ChatGPT as {who}");
        if util::truthy(a.get("plan_usage")) {
            println!("{}", plan_line());
        } else {
            println!("Plan usage is not enabled for this sign-in; run `freehand login` again and allow it.");
        }
        let left = a.get("expires_at").and_then(Value::as_f64).unwrap_or(0.0) - util::now();
        let state =
            if left > 0.0 { format!("valid for {} min", (left / 60.0).floor() as i64) } else { "expired".into() };
        println!("Access token: {state} (refreshed automatically)");
    } else {
        println!("Not signed in with ChatGPT (`freehand login`).");
    }
    let saved = store.api_keys();
    let mut names: Vec<String> = KEY_SERVICES.iter().map(|s| s.3.to_string()).chain(saved.keys().cloned()).collect();
    names.sort();
    names.dedup();
    let found: Vec<(String, &str)> = names
        .into_iter()
        .filter_map(|n| {
            if std::env::var(&n).map(|v| !v.is_empty()).unwrap_or(false) {
                Some((n, "environment"))
            } else if saved.contains_key(&n) {
                Some((n, "saved"))
            } else {
                None
            }
        })
        .collect();
    for (name, wher) in &found {
        println!("API key {name}: {wher}");
    }
    if found.is_empty() {
        println!("No API keys (`freehand login openai`, `freehand login anthropic`, or the environment).");
    }
    let settings = session::load_settings();
    println!(
        "Provider of new sessions: {}{}",
        settings.get("provider").and_then(Value::as_str).unwrap_or(RESPONSES),
        if session::gateway().is_some() { " (through the gateway in config.json)" } else { "" }
    );
    println!("Credentials: {}", store.path.display());
    if signed_in || !found.is_empty() {
        0
    } else {
        1
    }
}

/// A service's model list: (slug, display name, context window), cached in models.json.
pub fn fetch_models(name: &str, token: &str, base: &str) -> Result<Vec<(String, String, Option<i64>)>, String> {
    let timeout = Duration::from_secs(60);
    let int = |m: &Value, keys: &[&str]| keys.iter().find_map(|k| m.get(*k).and_then(Value::as_i64));
    let models: Vec<(String, String, Option<i64>)> = if name == ANTHROPIC {
        let url = format!("{}/v1/models?limit=1000", base.trim_end_matches('/'));
        let mut headers = vec![("anthropic-version", providers::anthropic::API_VERSION)];
        if !token.is_empty() {
            headers.push(("x-api-key", token));
        }
        let data = http::get_json_with(&url, &headers, timeout).map_err(|e| format!("{e:?}"))?;
        data.get("data")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|m| {
                        let id = m.get("id").and_then(Value::as_str)?.to_string();
                        let n = m.get("display_name").and_then(Value::as_str).unwrap_or(&id).to_string();
                        Some((id, n, int(m, &["max_input_tokens"])))
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        let signed = Some(token).filter(|t| !t.is_empty());
        let data =
            http::get_json(&format!("{}/models", base.trim_end_matches('/')), signed, timeout).map_err(
                |e| match e {
                    http::HttpError::Status { status, body } => {
                        format!("HTTP {status}: {}", agent::error_detail(&body))
                    }
                    other => format!("{other:?}"),
                },
            )?;
        if let Some(list) = data.get("models").and_then(Value::as_array) {
            list.iter()
                .filter(|m| m.get("visibility").and_then(Value::as_str).unwrap_or("list") == "list")
                .filter_map(|m| {
                    let slug = m.get("slug").and_then(Value::as_str)?.to_string();
                    let n = m.get("display_name").and_then(Value::as_str).unwrap_or(&slug).to_string();
                    Some((slug, n, int(m, &["context_window"])))
                })
                .collect()
        } else {
            data.get("data")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|m| {
                            let id = m.get("id").and_then(Value::as_str)?.to_string();
                            let n = m
                                .get("name")
                                .or_else(|| m.get("display_name"))
                                .and_then(Value::as_str)
                                .unwrap_or(&id)
                                .to_string();
                            let w = int(m, &["context_window", "context_length", "max_model_len", "input_token_limit"])
                                .or_else(|| {
                                    m.get("top_provider").and_then(|t| t.get("context_length")).and_then(Value::as_i64)
                                });
                            Some((id, n, w))
                        })
                        .collect()
                })
                .unwrap_or_default()
        }
    };
    let _ = session::remember_models(&models);
    Ok(models)
}

/// The models of the provider new sessions use (or --provider), with whatever credential a session would.
fn cmd_models(provider: Option<String>) -> i32 {
    let settings = session::load_settings();
    let gw = if provider.is_some() { None } else { session::gateway() };
    let name = provider
        .clone()
        .or_else(|| settings.get("provider").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| RESPONSES.into());
    let default_base = providers::defaults(&name).0;
    let mine = settings.get("provider").and_then(Value::as_str).unwrap_or(RESPONSES) == name;
    let pick = |k: &str| -> Option<String> {
        gw.as_ref()
            .and_then(|g| g.get(k))
            .or_else(|| if mine { settings.get(k) } else { None })
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let base = pick("api_base").unwrap_or_else(|| default_base.to_string());
    let signs = json!({"api_base": base, "api_key_env": pick("api_key_env")});
    let env = providers::key_env(signs.as_object().unwrap(), &name).unwrap_or_default();
    if base.is_empty() {
        eprintln!("This provider has no address of its own: set \"api_base\" in config.json.");
        return 1;
    }
    let token = if name == RESPONSES && gw.is_none() && auth::Store::default().has_login() {
        match auth::Store::default().access_token(false) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("{e:?}");
                return 1;
            }
        }
    } else {
        match providers::api_key(&env) {
            Some(k) => k,
            None if base.trim_end_matches('/') == default_base.trim_end_matches('/') => {
                let mut cfg = Map::new();
                cfg.insert("provider".into(), json!(name));
                eprintln!("{}", session::credentials_problem(&cfg).unwrap_or_else(|| format!("Set {env}.")));
                return 1;
            }
            None => String::new(),
        }
    };
    match fetch_models(&name, &token, &base) {
        Ok(models) => {
            for (slug, n, _) in models {
                if n == slug {
                    println!("{slug}");
                } else {
                    println!("{slug}  ({n})");
                }
            }
            0
        }
        Err(e) => {
            eprintln!("Could not list the models at {base}: {e}");
            1
        }
    }
}

/// The window. With `--resume ID` or `-c` it opens on that session, as `-p` would go on in it; an unknown ID stops
/// here, before a window opens.
fn cmd_app(resume: Option<&str>, cont: bool) -> i32 {
    let cwd = std::env::current_dir().ok();
    let session = match resume {
        Some(id) if !id.is_empty() => match session::find(id) {
            Some(found) => Some(found),
            None => {
                eprintln!("No single session matches '{id}' (see `freehand sessions --all`).");
                return 2;
            }
        },
        _ if cont || resume.is_some() => {
            let here = cwd.as_deref().and_then(|c| session::for_cwd(c, false).first().map(|s| s.path.clone()));
            if here.is_none() {
                eprintln!("No earlier session in this directory; starting a new one.");
            }
            here
        }
        _ => None,
    };
    #[cfg(feature = "gui")]
    {
        crate::gui::run(cwd, session)
    }
    #[cfg(not(feature = "gui"))]
    {
        let _ = session;
        eprintln!("This freehand was built without the window; build it with the \"gui\" feature (the default).");
        2
    }
}

// ---- sessions ----------------------------------------------------------------------------------- //

fn cmd_sessions(action: &str, id: Option<String>, all: bool, limit: usize, output: Option<PathBuf>, yes: bool) -> i32 {
    if action == "rm" || action == "export" {
        let Some(d) = id.as_deref().and_then(session::find) else {
            eprintln!("No single session matches '{}' (see `freehand sessions`).", id.unwrap_or_default());
            return 1;
        };
        if action == "export" {
            let text = session::export_markdown(&d, 60);
            match output {
                Some(o) => {
                    if let Err(e) = std::fs::write(&o, text) {
                        eprintln!("{e}");
                        return 1;
                    }
                    println!("Exported to {}", o.display());
                }
                None => println!("{text}"),
            }
            return 0;
        }
        if !yes {
            let title =
                session::info(&d).map(|i| i.title).filter(|t| !t.is_empty()).unwrap_or_else(|| "untitled".into());
            print!("Delete session {} ({title})? [y/N] ", d.file_name().unwrap().to_string_lossy());
            let _ = std::io::stdout().flush();
            let mut answer = String::new();
            let _ = std::io::stdin().lock().read_line(&mut answer);
            if answer.trim().to_lowercase() != "y" {
                return 1;
            }
        }
        if let Err(e) = std::fs::remove_dir_all(&d) {
            eprintln!("{e}");
            return 1;
        }
        let _ = std::fs::remove_dir_all(calltrace::trace_dir(&d));
        println!("Deleted {}", d.file_name().unwrap().to_string_lossy());
        return 0;
    }
    let here = std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let rows: Vec<session::Info> =
        session::all_sessions().into_iter().filter(|r| all || r.cwd().as_deref() == Some(&here)).collect();
    for r in rows.iter().take(limit) {
        let i = |k: &str| r.meta.get(k).and_then(Value::as_i64).unwrap_or(0);
        let when = chrono::DateTime::from_timestamp(r.updated as i64, 0)
            .map(|t| t.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M").to_string())
            .unwrap_or_default();
        let wher = if all { format!("  {}", r.cwd().unwrap_or_default()) } else { String::new() };
        let title = if r.title.is_empty() { "(untitled)".to_string() } else { r.title.chars().take(60).collect() };
        println!(
            "{}  {when}  {:>4} calls  {:>6.2}M in  {title}{wher}",
            r.id(),
            i("model_calls"),
            i("input_tokens") as f64 / 1e6
        );
    }
    if rows.is_empty() {
        println!("{}", if all { "No sessions yet." } else { "No sessions here yet." });
    }
    0
}

/// What every model call of a session was sent and got back, from its trace.
fn cmd_trace(id: Option<String>, request: Option<i64>, verify: bool, output: Option<PathBuf>) -> i32 {
    let d = match &id {
        Some(id) => session::find(id),
        None => std::env::current_dir().ok().and_then(|c| session::for_cwd(&c, false).first().map(|s| s.path.clone())),
    };
    let Some(d) = d else {
        match id {
            Some(id) => eprintln!("No single session matches '{id}' (see `freehand sessions`)."),
            None => eprintln!("No session here yet (pass a session ID)."),
        }
        return 1;
    };
    let dir = calltrace::trace_dir(&d);
    let r = calltrace::Reader::new(&dir);
    let name = d.file_name().unwrap().to_string_lossy().into_owned();
    if r.requests.is_empty() {
        eprintln!("{name} has no call trace: sessions record one from this version of Freehand on.");
        return 1;
    }
    if let Some(n) = request {
        let Some(body) = r.body(n) else {
            eprintln!("No request {n}; this session has 1 to {}.", r.requests.keys().max().unwrap());
            return 1;
        };
        let text = crate::pyjson::to_string(&body, crate::pyjson::FILE) + "\n";
        match output {
            Some(o) => {
                if let Err(e) = std::fs::write(&o, text) {
                    eprintln!("{e}");
                    return 1;
                }
                println!(
                    "Request {n} written to {}{}",
                    o.display(),
                    if r.check(n) { "" } else { " (it does NOT match the recorded hash)" }
                );
            }
            None => print!("{text}"),
        }
        return 0;
    }
    if verify {
        let bad: Vec<String> = r.requests.keys().filter(|n| !r.check(**n)).map(|n| n.to_string()).collect();
        let tail = if bad.is_empty() { String::new() } else { format!("; these do not: {}", bad.join(", ")) };
        println!("{} of {} requests rebuild exactly as sent{tail}", r.requests.len() - bad.len(), r.requests.len());
        return if bad.is_empty() { 0 } else { 1 };
    }
    let mut edits: std::collections::BTreeMap<i64, Vec<&Value>> = std::collections::BTreeMap::new();
    for ev in &r.edits {
        edits.entry(ev.get("turn").and_then(Value::as_i64).unwrap_or(0)).or_default().push(ev);
    }
    let size: u64 = std::fs::read_dir(&dir)
        .map(|rd| rd.filter_map(Result::ok).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum())
        .unwrap_or(0);
    let failed = r.responses.values().flatten().filter(|x| !util::truthy(x.get("ok"))).count();
    let n_edits: usize = edits.values().map(Vec::len).sum();
    println!(
        "{name} · {} requests ({failed} failed) · {n_edits} context edits · trace {:.1} MB",
        r.requests.len(),
        size as f64 / 1e6
    );
    println!("{:>4}  {:>4}  {:>5}  {:>4}  outcome", "#", "turn", "items", "new");
    let len = |v: Option<&Value>| v.and_then(Value::as_array).map(Vec::len).unwrap_or(0);
    for (n, rec) in &r.requests {
        let turn = rec.get("turn").and_then(Value::as_i64).unwrap_or(0);
        for ev in edits.remove(&(turn - 1)).unwrap_or_default() {
            println!(
                "      edit ({}): {} items removed, {} written, {} in the transcript after it",
                ev.get("when").and_then(Value::as_str).unwrap_or(""),
                len(ev.get("removed")),
                len(ev.get("added")),
                len(ev.get("after"))
            );
        }
        let empty = json!({});
        let o = r.responses.get(n).and_then(|v| v.last()).unwrap_or(&empty);
        let u = o.get("usage").cloned().unwrap_or(json!({}));
        let what = if util::truthy(o.get("ok")) {
            format!(
                "ok · {} in, {} out",
                agent::thousands(u.get("input_tokens").and_then(Value::as_i64).unwrap_or(0)),
                agent::thousands(u.get("output_tokens").and_then(Value::as_i64).unwrap_or(0))
            )
        } else if o.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
            let why =
                o.get("status").filter(|s| util::truthy(Some(s))).or_else(|| o.get("error_type")).map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                });
            format!("failed: {}", why.unwrap_or_else(|| "no answer".into()))
        } else {
            "no outcome (cut short)".into()
        };
        println!(
            "{n:>4}  {turn:>4}  {:>5}  {:>4}  {what}",
            rec.get("items").and_then(Value::as_i64).unwrap_or(0),
            len(rec.get("add"))
        );
    }
    println!("freehand trace ID --request N prints a request exactly as sent; --verify checks them all.");
    0
}

/// The skills a session started here would be told about, and where they are looked for.
fn cmd_skills() -> i32 {
    let cwd = std::env::current_dir().unwrap_or_default();
    let trusted = session::trust(&cwd) == Some(true);
    let found = session::skills(&cwd, trusted);
    for s in &found {
        println!("{}  {}\n    {}", s.name, s.description.chars().take(100).collect::<String>(), s.path.display());
    }
    if found.is_empty() {
        println!("No skills. A skill is a directory with a SKILL.md that opens with `name:` and `description:`, in:");
        for d in session::skill_dirs(&cwd, trusted) {
            println!("  {}", d.display());
        }
    }
    if !trusted {
        println!("This folder is not trusted, so its own skills are left out.");
    }
    0
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_program_in_an_app_bundle_opens_the_window_when_given_nothing() {
        let bundled = Path::new("/Applications/Freehand Rust.app/Contents/MacOS/freehand");
        assert!(opened_as_app(Some(bundled), &[]));
        // older macOS adds a process serial number when Finder opens an app
        assert!(opened_as_app(Some(bundled), &["-psn_0_12345".to_string()]));
        assert!(!opened_as_app(Some(bundled), &["-p".to_string(), "hi".to_string()]));
        assert!(!opened_as_app(Some(Path::new("/usr/local/bin/freehand")), &[]));
        assert!(!opened_as_app(Some(Path::new("/x/NotAnApp/Contents/MacOS/freehand")), &[]));
        assert!(!opened_as_app(None, &[]));
    }

    use super::*;

    fn v(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn first_word_is_the_first_message() {
        assert_eq!(first_message(&v(&["fix the test"])), (vec![], Some("fix the test".into())));
        assert_eq!(first_message(&v(&["--model", "x", "hi"])), (v(&["--model", "x"]), Some("hi".into())));
        assert_eq!(first_message(&v(&["--resume", "abc", "hi"])), (v(&["--resume", "abc"]), Some("hi".into())));
        assert_eq!(first_message(&v(&["sessions", "list"])), (v(&["sessions", "list"]), None));
        assert_eq!(first_message(&v(&["-p", "task"])), (v(&["-p", "task"]), None));
    }

    #[test]
    fn arguments_parse() {
        let a = Cli::try_parse_from(v(&["freehand", "-p", "-", "--json", "--effort", "low"])).unwrap();
        assert_eq!(a.task.as_deref(), Some("-"));
        assert!(a.json);
        let a = Cli::try_parse_from(v(&["freehand", "--resume"])).unwrap();
        assert_eq!(a.resume.as_deref(), Some(""));
        let a = Cli::try_parse_from(v(&["freehand", "sessions", "export", "2026", "-o", "x.md"])).unwrap();
        assert!(matches!(a.command, Some(Cmd::Sessions { ref action, .. }) if action == "export"));
        assert!(Cli::try_parse_from(v(&["freehand", "--effort", "huge"])).is_err());
    }
}
