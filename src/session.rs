//! Sessions on disk, user settings, and the context the first message carries (environment, AGENTS.md).
//!
//! A session is a runtime directory under $FREEHAND_HOME/sessions/<id>/ with the runtime's usual layout (prompt.md,
//! config.json, transcript.json, log/, .state/) plus session.json (cwd, created, mode). The files are those the Python
//! Freehand writes, so either can list, resume and export the other's sessions.

use crate::pyjson;
use crate::render::{edit_note, viewed_note};
use crate::runtime::agent::{default_config, plan_signs, Agent};
use crate::runtime::auth;
use crate::runtime::imagefiles;
use crate::runtime::pricing::base_model;
use crate::runtime::providers::{self, ANTHROPIC, CHAT, RESPONSES};
use crate::util::{self, truthy, FileLock};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

pub const PROMPT: &str = include_str!("prompt.md");
pub const DEFAULT_MODEL: &str = "gpt-6.1-sol";
pub const TRASHED_AT: &str = ".trashed-at";
/// Appended to the system prompt in interactive sessions only; headless runs use prompt.md unchanged.
pub const INTERACTIVE_NOTE: &str = "\nThis is an interactive session with a person. A reply without a tool call ends \
your turn and is shown to them; their next message continues the session.\n";
pub const USER_SETTINGS: &[&str] = &[
    "model",
    "reasoning_effort",
    "api_base",
    "auth",
    "api_key_env",
    "bash_timeout_s",
    "request_extra",
    "shell_environment_policy",
    "retry_budget_s",
    "request_max_retries",
    "stream_max_retries",
    "unbounded_connection_retries",
    "stream_idle_timeout_ms",
    "compaction",
    "progress_updates",
    "next_question",
    "send_reasoning",
    "image_max_bytes",
    "context_window",
    "max_output_tokens",
    "model_options",
    "service_tier",
    "cache_keepalive_s",
    "cache_keepalive_max",
];
pub const PROVIDER_SETTINGS: &[&str] = &[
    "model",
    "api_base",
    "auth",
    "api_key_env",
    "request_extra",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "model_options",
    "service_tier",
];
pub const PROJECT_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md"]; // per directory, the first that exists

pub fn default_model(provider: &str) -> Value {
    match provider {
        RESPONSES => json!(DEFAULT_MODEL),
        ANTHROPIC => json!("claude-opus-5-5"),
        providers::COPILOT => json!("auto"),
        _ => Value::Null,
    }
}

/// A built-in service preset for `freehand login <service>`.
pub struct Service {
    pub name: &'static str,
    pub label: &'static str,
    pub provider: &'static str,
    pub api_key_env: Option<&'static str>,
    pub api_base: Option<&'static str>,
    pub model: Option<&'static str>,
    pub region: Option<&'static str>,
    pub deployment: bool,
    pub auth: Option<&'static str>,
}

macro_rules! svc {
    ($name:expr, $label:expr, $prov:expr, $env:expr, $base:expr, $model:expr) => {
        Service {
            name: $name,
            label: $label,
            provider: $prov,
            api_key_env: $env,
            api_base: $base,
            model: $model,
            region: None,
            deployment: false,
            auth: None,
        }
    };
}

pub fn services() -> &'static [Service] {
    static S: OnceLock<Vec<Service>> = OnceLock::new();
    S.get_or_init(|| {
        let mut v = vec![
            svc!("openai", "OpenAI", RESPONSES, Some("OPENAI_API_KEY"), None, None),
            svc!("anthropic", "Anthropic", ANTHROPIC, Some("ANTHROPIC_API_KEY"), None, None),
            svc!(
                "openrouter",
                "OpenRouter",
                CHAT,
                Some("OPENROUTER_API_KEY"),
                Some("https://openrouter.ai/api/v1"),
                Some("anthropic/claude-opus-5.5")
            ),
            svc!(
                "aimlapi",
                "AI/ML API",
                CHAT,
                Some("AIMLAPI_API_KEY"),
                Some("https://api.aimlapi.com/v1"),
                Some("anthropic/claude-opus-5.5")
            ),
            svc!(
                "gemini",
                "Google Gemini",
                CHAT,
                Some("GEMINI_API_KEY"),
                Some("https://generativelanguage.googleapis.com/v1beta/openai"),
                Some("gemini-4-neon")
            ),
            svc!(
                "deepseek",
                "DeepSeek",
                CHAT,
                Some("DEEPSEEK_API_KEY"),
                Some("https://api.deepseek.com/v1"),
                Some("deepseek-v4-pro")
            ),
            svc!(
                "kimi",
                "Moonshot Kimi",
                CHAT,
                Some("MOONSHOT_API_KEY"),
                Some("https://api.moonshot.ai/v1"),
                Some("kimi-k3.1-pro")
            ),
            svc!(
                "kimi-cn",
                "Moonshot Kimi (CN)",
                CHAT,
                Some("MOONSHOT_API_KEY"),
                Some("https://api.moonshot.cn/v1"),
                Some("kimi-k3.1-pro")
            ),
            svc!(
                "qwen",
                "Alibaba Qwen",
                CHAT,
                Some("DASHSCOPE_API_KEY"),
                Some("https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
                Some("qwen3.8-max")
            ),
            svc!(
                "qwen-cn",
                "Alibaba Qwen (CN)",
                CHAT,
                Some("DASHSCOPE_API_KEY"),
                Some("https://dashscope.aliyuncs.com/compatible-mode/v1"),
                Some("qwen3.8-max")
            ),
            svc!("zai", "Z.ai GLM", CHAT, Some("ZAI_API_KEY"), Some("https://api.z.ai/api/paas/v4"), Some("glm-5.3")),
            svc!(
                "zhipu",
                "Zhipu GLM (CN)",
                CHAT,
                Some("ZHIPU_API_KEY"),
                Some("https://open.bigmodel.cn/api/paas/v4"),
                Some("glm-5.3")
            ),
            svc!(
                "minimax",
                "MiniMax",
                CHAT,
                Some("MINIMAX_API_KEY"),
                Some("https://api.minimax.io/v1"),
                Some("MiniMax-M3")
            ),
            svc!(
                "minimax-cn",
                "MiniMax (CN)",
                CHAT,
                Some("MINIMAX_API_KEY"),
                Some("https://api.minimax.cn/v1"),
                Some("MiniMax-M3")
            ),
            svc!("xai", "xAI", CHAT, Some("XAI_API_KEY"), Some("https://api.x.ai/v1"), Some("grok-4.7")),
            svc!(
                "groq",
                "Groq",
                CHAT,
                Some("GROQ_API_KEY"),
                Some("https://api.groq.com/openai/v1"),
                Some("openai/gpt-oss-120b")
            ),
            svc!(
                "mistral",
                "Mistral",
                CHAT,
                Some("MISTRAL_API_KEY"),
                Some("https://api.mistral.ai/v1"),
                Some("mistral-large-4")
            ),
        ];
        let mut bedrock = svc!(
            "bedrock",
            "Amazon Bedrock",
            ANTHROPIC,
            Some("AWS_BEARER_TOKEN_BEDROCK"),
            Some("https://bedrock-runtime.{region}.amazonaws.com/anthropic"),
            Some("global.anthropic.claude-opus-5-5")
        );
        bedrock.region = Some("us-east-1");
        let mut bedrock_openai = svc!(
            "bedrock-openai",
            "Bedrock (OpenAI API)",
            CHAT,
            Some("AWS_BEARER_TOKEN_BEDROCK"),
            Some("https://bedrock-runtime.{region}.amazonaws.com/openai/v1"),
            Some("openai.gpt-oss-120b-1:0")
        );
        bedrock_openai.region = Some("us-east-1");
        let mut azure = svc!(
            "azure",
            "Azure OpenAI",
            RESPONSES,
            Some("AZURE_OPENAI_API_KEY"),
            Some("https://{resource}.openai.azure.com/openai/v1"),
            Some(DEFAULT_MODEL)
        );
        azure.deployment = true;
        let mut azure_claude = svc!(
            "azure-claude",
            "Azure Foundry Claude",
            ANTHROPIC,
            Some("ANTHROPIC_FOUNDRY_API_KEY"),
            Some("https://{resource}.services.ai.azure.com/anthropic"),
            Some("claude-opus-5-5")
        );
        azure_claude.deployment = true;
        let mut vertex = svc!(
            "vertex",
            "Google Vertex AI",
            CHAT,
            None,
            Some("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"),
            Some("google/gemini-4-neon")
        );
        vertex.auth = Some("google");
        let mut vertex_claude = svc!(
            "vertex-claude",
            "Vertex AI Claude",
            ANTHROPIC,
            None,
            Some("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global"),
            Some("claude-opus-5-5")
        );
        vertex_claude.auth = Some("google");
        v.extend([bedrock, bedrock_openai, azure, azure_claude, vertex, vertex_claude]);
        v
    })
}

pub fn service(name: &str) -> Option<&'static Service> {
    services().iter().find(|s| s.name == name)
}

/// What a preset's address leaves open ("{region}"): the pattern a value must match, so that no value can move the
/// address to another host, and how one is described.
pub fn place_rule(place: &str) -> Option<(&'static Regex, &'static str)> {
    static REGION: OnceLock<Regex> = OnceLock::new();
    static RESOURCE: OnceLock<Regex> = OnceLock::new();
    static PROJECT: OnceLock<Regex> = OnceLock::new();
    let (cell, pat, what) = match place {
        "region" => (&REGION, r"^[a-z]{2}(?:-[a-z]+)+-\d{1,2}$", "a region name like us-east-1"),
        "resource" => (&RESOURCE, r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$", "a resource name like my-resource"),
        "project" => (&PROJECT, r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$", "a Google Cloud project ID like my-project"),
        _ => return None,
    };
    Some((cell.get_or_init(|| Regex::new(pat).unwrap()), what))
}

/// What *service*'s address leaves open, each with the value offered first.
pub fn service_places(name: &str) -> Vec<(String, String)> {
    let Some(preset) = service(name) else { return vec![] };
    static PLACE: OnceLock<Regex> = OnceLock::new();
    let re = PLACE.get_or_init(|| Regex::new(r"\{(\w+)\}").unwrap());
    re.captures_iter(preset.api_base.unwrap_or(""))
        .map(|c| {
            let place = c[1].to_string();
            let names: &[&str] = match place.as_str() {
                "region" => &["AWS_REGION", "AWS_DEFAULT_REGION"],
                "project" => &["GOOGLE_CLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT", "GCLOUD_PROJECT"],
                _ => &[],
            };
            let found = names
                .iter()
                .filter_map(|n| std::env::var(n).ok())
                .map(|v| v.trim().to_string())
                .find(|v| place_rule(&place).map(|(r, _)| r.is_match(v)).unwrap_or(false));
            let offered = found.unwrap_or_else(|| {
                if place == "region" {
                    preset.region.unwrap_or("").to_string()
                } else {
                    String::new()
                }
            });
            (place, offered)
        })
        .collect()
}

pub fn place_problem(place: &str, value: &str) -> Option<String> {
    let (pattern, what) = place_rule(place)?;
    if value.is_empty() {
        return Some(format!("Enter {what}."));
    }
    if pattern.is_match(value) {
        None
    } else {
        Some(format!("'{value}' is not {what}."))
    }
}

/// What a key service sets besides its provider: its address (with *places* filled in), the variable its key is saved
/// under and its model. Nothing for the two whose provider is the service.
pub fn service_settings(
    name: &str,
    places: &[(String, String)],
    model: Option<&str>,
) -> Result<Map<String, Value>, String> {
    let Some(preset) = service(name) else { return Ok(Map::new()) };
    let Some(base) = preset.api_base else { return Ok(Map::new()) };
    let mut base = base.to_string();
    for (place, offered) in service_places(name) {
        let given =
            places.iter().find(|(p, _)| *p == place).map(|(_, v)| v.trim().to_string()).filter(|v| !v.is_empty());
        let value = given.unwrap_or(offered);
        if let Some(problem) = place_problem(&place, &value) {
            return Err(problem);
        }
        base = base.replace(&format!("{{{place}}}"), &value);
    }
    let mut out = Map::new();
    out.insert("api_base".into(), json!(base));
    if let Some(e) = preset.api_key_env {
        out.insert("api_key_env".into(), json!(e));
    }
    if let Some(m) = model.or(preset.model) {
        out.insert("model".into(), json!(m));
    }
    if let Some(a) = preset.auth {
        out.insert("auth".into(), json!(a));
    }
    Ok(out)
}

/// Context windows reported by the services (the cache in models.json is preferred).
pub fn known_context_window(model: &str) -> Option<i64> {
    let table: &[(&str, i64)] = &[
        ("gpt-6.2-astra", 1050000),
        ("gpt-6.2-sol", 1050000),
        ("gpt-6.1-terra", 1050000),
        ("gpt-6.1-sol", 500000),
        ("gpt-6-astra", 272000),
        ("gpt-6-sol", 272000),
        ("gpt-6-luna", 272000),
        ("gpt-5.6-sol", 272000),
        ("gpt-5.6-terra", 272000),
        ("gpt-5.6-luna", 272000),
        ("claude-fable-5-2", 1000000),
        ("claude-fable-5-1", 1000000),
        ("claude-fable-5", 1000000),
        ("claude-opus-5-5", 1000000),
        ("claude-opus-5", 1000000),
        ("claude-opus-4-8", 1000000),
        ("claude-opus-4-7", 1000000),
        ("claude-opus-4-6", 1000000),
        ("claude-sonnet-4-6", 1000000),
        ("claude-sonnet-5-5", 1000000),
        ("claude-sonnet-5", 1000000),
        ("claude-haiku-5-5", 1000000),
        ("claude-haiku-4-5", 200000),
        ("claude-sonnet-4-5", 200000),
        ("claude-opus-4-5", 200000),
        ("gemini-4-neon", 1048576),
        ("gemini-4-hydrogen", 1048576),
        ("gemini-4-carbon", 1048576),
        ("gemini-4-argon", 1048576),
        ("gemini-3.8-flash", 1048576),
        ("gemini-3.1-pro-preview", 1048576),
        ("gemini-2.5-pro", 1048576),
        ("gemini-2.5-flash", 1048576),
        ("deepseek-v4-pro", 1048576),
        ("deepseek-v4.1-flash", 1048576),
        ("deepseek-v4-flash", 1048576),
        ("deepseek-chat", 128000),
        ("deepseek-reasoner", 128000),
        ("kimi-k3.1-pro", 1048576),
        ("kimi-k3", 1048576),
        ("kimi-k2.7-code", 262144),
        ("kimi-k2.6", 262144),
        ("qwen4-max", 1000000),
        ("qwen3.8-max", 1000000),
        ("qwen3.8-flash", 1000000),
        ("glm-5.3", 1048576),
        ("glm-5.3-flash", 1048576),
        ("glm-5", 200000),
        ("glm-4.7", 200000),
        ("MiniMax-M3", 1000000),
        ("MiniMax-M3.1-Flash", 1048576),
        ("minimax-m3", 1000000),
        ("minimax-m3.1-flash", 1048576),
        ("mistral-large-4", 1048576),
        ("mistral-large-4-0", 1048576),
        ("devstral-2512", 262144),
        ("gpt-oss-120b", 131072),
        ("grok-4.7", 500000),
        ("grok-4.6", 500000),
        ("grok-4.5", 500000),
        ("grok-4", 256000),
    ];
    table.iter().find(|(m, _)| *m == model).map(|(_, w)| *w)
}

pub fn sessions_dir() -> PathBuf {
    auth::home().join("sessions")
}

pub fn settings_path() -> PathBuf {
    auth::home().join("config.json")
}

/// The person's settings; {} when there is no file. A file that is not a JSON object is an error, so that nothing goes
/// on as if the settings were the defaults (and nothing writes over what is in the file).
pub fn read_settings() -> Result<Map<String, Value>, String> {
    let path = settings_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(e) => return Err(format!("{} cannot be read ({e}).", path.display())),
    };
    let data: Value = serde_json::from_str(&text).map_err(|e| {
        format!(
            "{} is not valid JSON (line {}, column {}: {e}). Fix it, or move the file away to start from the defaults.",
            path.display(),
            e.line(),
            e.column()
        )
    })?;
    let Value::Object(data) = data else {
        return Err(format!(
            "{} must hold a JSON object ({{...}}). Fix it, or move the file away to start from the defaults.",
            path.display()
        ));
    };
    crate::runtime::compaction::validate(data.get("compaction")).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(data)
}

/// The settings, or {} when the file cannot be used: the command line refuses to start with such a file.
pub fn load_settings() -> Map<String, Value> {
    read_settings().unwrap_or_default()
}

/// The "gateway" setting: one service that serves GPT through the Responses API and Claude through the Messages API
/// with one key (such as LiteLLM). With it, the model's name picks the API.
pub fn gateway() -> Option<Map<String, Value>> {
    load_settings().get("gateway").and_then(Value::as_object).filter(|g| truthy(g.get("api_base"))).cloned()
}

pub fn gateway_route(model: &str, gw: &Map<String, Value>) -> Map<String, Value> {
    let base = gw.get("api_base").and_then(Value::as_str).unwrap_or("").trim_end_matches('/').to_string();
    let mut route = Map::new();
    let (provider, api_base) = if model.contains("claude-") {
        let b = gw
            .get("anthropic_api_base")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| base.strip_suffix("/v1").unwrap_or(&base).to_string());
        (ANTHROPIC, b)
    } else if model.contains("gemini-") {
        (CHAT, base.clone())
    } else {
        (RESPONSES, base.clone())
    };
    route.insert("provider".into(), json!(provider));
    if provider != ANTHROPIC {
        route.insert("api_base".into(), json!(api_base));
    }
    route.insert("api_key_env".into(), gw.get("api_key_env").cloned().unwrap_or(Value::Null));
    route.insert("auth".into(), json!("api_key"));
    route.insert("accounts".into(), gw.get("accounts").cloned().unwrap_or(Value::Null));
    if provider == ANTHROPIC {
        route.insert("api_base".into(), json!(api_base));
    }
    route
}

/// Serialize config.json / models.json read-modify-write across concurrent processes.
fn settings_lock() -> std::io::Result<FileLock> {
    let home = auth::home();
    std::fs::create_dir_all(&home)?;
    FileLock::exclusive(&home.join("config.lock"))
}

pub fn write_settings(data: &Map<String, Value>) -> std::io::Result<()> {
    util::write_json(&settings_path(), &Value::Object(data.clone())).map(|_| ())
}

pub fn connection_settings() -> Vec<&'static str> {
    let mut v = vec!["provider", "gateway", "reasoning_effort"];
    v.extend_from_slice(PROVIDER_SETTINGS);
    v
}

/// Keep the active profile in step with the flat settings.
pub fn sync_connection(data: &mut Map<String, Value>) {
    let Some(cid) = data.get("active_connection").and_then(Value::as_str).map(str::to_string) else { return };
    let config: Map<String, Value> =
        connection_settings().into_iter().filter_map(|k| data.get(k).map(|v| (k.to_string(), v.clone()))).collect();
    if let Some(Value::Object(p)) = data.get_mut("connections").and_then(|c| c.get_mut(&cid)) {
        p.insert("config".into(), Value::Object(config));
    }
}

/// Set one key. Fails rather than replace a file it could not read.
pub fn save_setting(key: &str, value: Value) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings()?;
    data.insert(key.into(), value);
    sync_connection(&mut data);
    write_settings(&data).map_err(|e| e.to_string())
}

/// (provider, api_base, api_key_env, auth mode, gateway): what makes two connections the same.
fn identity(config: &Map<String, Value>) -> (String, String, String, String, Value) {
    let name =
        config.get("provider").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(RESPONSES).to_string();
    let default_base = providers::defaults(&name).0;
    let base = config
        .get("api_base")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_base)
        .trim_end_matches('/')
        .to_string();
    let mut mode = config.get("auth").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("auto").to_string();
    if mode == "auto" && (name != RESPONSES || base != default_base.trim_end_matches('/')) {
        mode = "api_key".into();
    }
    let env = providers::key_env(config, &name).unwrap_or_default();
    (name, base, env, mode, config.get("gateway").cloned().unwrap_or(Value::Null))
}

fn config_of(data: &Map<String, Value>) -> Map<String, Value> {
    connection_settings().into_iter().filter_map(|k| data.get(k).map(|v| (k.to_string(), v.clone()))).collect()
}

fn connection_label(config: &Map<String, Value>) -> String {
    if config.get("provider").and_then(Value::as_str) == Some(providers::COPILOT) {
        return "GitHub Copilot".into();
    }
    if truthy(config.get("gateway")) {
        return "Gateway".into();
    }
    let (name, base, env, _, _) = identity(config);
    for s in services() {
        let own = s.api_base.unwrap_or(providers::defaults(s.provider).0).trim_end_matches('/');
        let mut pattern = regex::escape(own);
        for place in ["region", "resource", "project"] {
            let (rule, _) = place_rule(place).unwrap();
            let inner = rule.as_str().trim_start_matches('^').trim_end_matches('$');
            pattern = pattern.replace(&regex::escape(&format!("{{{place}}}")), inner);
        }
        let same_base = Regex::new(&format!("^{pattern}$")).map(|r| r.is_match(&base)).unwrap_or(false);
        let preset_env = s.api_key_env.unwrap_or(""); // none (Vertex): an address of its own, signed another way
        if s.provider == name && same_base && env == preset_env {
            return s.label.into();
        }
    }
    "Current connection".into()
}

/// Make *name* the provider of new sessions (with preset keys like api_base / api_key_env / model). Earlier
/// connections stay as profiles; the provider settings removed from the flat settings are returned for a notice.
pub fn set_default_provider(name: &str, extra: &Map<String, Value>) -> Result<Vec<String>, String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings()?;
    // materialize: the flat settings become the active profile
    if !data.get("connections").map(Value::is_object).unwrap_or(false) {
        data.insert("connections".into(), json!({}));
    }
    let active = data.get("active_connection").and_then(Value::as_str).map(str::to_string);
    let known = active.as_ref().map(|c| data["connections"].get(c).is_some()).unwrap_or(false);
    if !known {
        let cid = if data["connections"].get("current").is_none() { "current".to_string() } else { uuid_hex(12) };
        let config = config_of(&data);
        data["connections"][&cid] = json!({"name": connection_label(&config), "config": config});
        data.insert("active_connection".into(), json!(cid));
    }
    sync_connection(&mut data);
    let mut config = Map::new();
    config.insert("provider".into(), json!(name));
    for (k, v) in extra {
        if !v.is_null() {
            config.insert(k.clone(), v.clone());
        }
    }
    let changed = identity(&config) != identity(&config_of(&data));
    let dropped: Vec<String> = if changed {
        PROVIDER_SETTINGS
            .iter()
            .filter(|k| data.contains_key(**k) && !extra.contains_key(**k))
            .map(|k| k.to_string())
            .collect()
    } else {
        vec![]
    };
    let found = data["connections"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, p)| {
            p.get("config").and_then(Value::as_object).map(|c| identity(c) == identity(&config)).unwrap_or(false)
        })
        .map(|(cid, _)| cid.clone());
    let cid = match found {
        Some(c) => c,
        None => {
            let cid = uuid_hex(12);
            data["connections"][&cid] = json!({"name": connection_label(&config), "config": config});
            cid
        }
    };
    // activate
    if Some(&cid) != data.get("active_connection").and_then(Value::as_str).map(str::to_string).as_ref() {
        sync_connection(&mut data);
    }
    for k in connection_settings() {
        data.remove(k);
    }
    if let Some(Value::Object(c)) = data["connections"][&cid].get("config").cloned() {
        data.extend(c);
    }
    data.entry("provider").or_insert(json!(RESPONSES));
    data.insert("active_connection".into(), json!(cid));
    write_settings(&data).map_err(|e| e.to_string())?;
    Ok(dropped)
}

fn uuid_hex(n: usize) -> String {
    uuid::Uuid::new_v4().simple().to_string()[..n].to_string()
}

/// Why a session with this config has nothing to sign its requests with, in words for the person. None when it has,
/// and for any service but the two public ones: a gateway or a local server may need no key at all.
pub fn credentials_problem(cfg: &Map<String, Value>) -> Option<String> {
    let name = cfg.get("provider").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(RESPONSES);
    if name == providers::COPILOT {
        return Some("GitHub Copilot is not supported by the Rust port of Freehand.".into());
    }
    let default_base = providers::defaults(name).0;
    let mode = cfg.get("auth").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("auto");
    let env = providers::key_env(cfg, name).unwrap_or_default();
    if mode == "google" {
        return Some(auth::GOOGLE_UNSUPPORTED.into());
    }
    if mode == "none" || name == CHAT {
        return None;
    }
    let base = cfg.get("api_base").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(default_base);
    if base.trim_end_matches('/') != default_base.trim_end_matches('/') {
        return None;
    }
    if name == RESPONSES && (mode == "auto" || mode == "chatgpt") && auth::Store::default().has_login() {
        return None; // (only OpenAI's own address gets the sign-in: agent::plan_signs)
    }
    if (mode == "auto" || mode == "api_key") && providers::api_key(&env).is_some() {
        return None;
    }
    if name == ANTHROPIC {
        return Some(format!(
            "No Anthropic API key. Save one with `freehand login anthropic`, or set {env}.\n(Claude subscriptions \
                cannot \
be used; Claude models need an API key.)"
        ));
    }
    if mode == "chatgpt" {
        return Some("Not signed in with ChatGPT. Run `freehand login`.".into());
    }
    Some(format!(
        "Not signed in. One of these sets Freehand up:\n  freehand login             sign in with ChatGPT (uses your \
            Plus \
or Pro plan)\n  freehand login openai      save an OpenAI API key (or set {env})\n  freehand login anthropic   save an \
Anthropic API key and use Claude models"
    ))
}

pub fn models_cache() -> Map<String, Value> {
    util::read_json(&auth::home().join("models.json")).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// Fetch the model list with its context windows and cache it in $FREEHAND_HOME/models.json.
pub fn remember_models(models: &[(String, String, Option<i64>)]) -> std::io::Result<()> {
    let _lock = settings_lock()?;
    let previous = models_cache();
    let mut known = previous.get("models").and_then(Value::as_object).cloned().unwrap_or_default();
    for (slug, name, window) in models {
        let mut entry = known.get(slug).and_then(Value::as_object).cloned().unwrap_or_default();
        entry.insert("display_name".into(), json!(name));
        if let Some(w) = window {
            entry.insert("context_window".into(), json!(w));
        }
        known.insert(slug.clone(), Value::Object(entry));
    }
    let mut cache = Map::new();
    cache.insert("fetched".into(), util::float(util::now()));
    cache.insert("models".into(), Value::Object(known));
    if let Some(e) = previous.get("efforts").filter(|e| truthy(Some(e))) {
        cache.insert("efforts".into(), e.clone());
    }
    util::write_json(&auth::home().join("models.json"), &Value::Object(cache)).map(|_| ())
}

pub fn context_window(model: &str) -> Option<i64> {
    let cache = models_cache();
    let cached =
        cache.get("models").and_then(|m| m.get(model)).and_then(|e| e.get("context_window")).and_then(Value::as_i64);
    let bm = base_model(model);
    cached
        .or_else(|| known_context_window(model))
        .or_else(|| known_context_window(&bm))
        .or_else(|| known_context_window(&bm.to_lowercase()))
}

/// Only explicitly configured per-model options override connection defaults.
pub fn model_changes(config: &Map<String, Value>, model: &str) -> Map<String, Value> {
    let options = config.get("model_options").and_then(Value::as_object).filter(|o| !o.is_empty());
    let defaults = config.get("model_defaults").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut changed = Map::new();
    match options {
        None => {
            let window = defaults.get("context_window").filter(|w| truthy(Some(w))).cloned();
            changed.insert("context_window".into(), window.unwrap_or_else(|| json!(context_window(model))));
        }
        Some(options) => {
            for k in ["context_window", "max_output_tokens", "image_max_bytes", "request_extra", "service_tier"] {
                changed.insert(k.into(), defaults.get(k).cloned().unwrap_or(Value::Null));
            }
            changed.insert(
                "reasoning_effort".into(),
                defaults
                    .get("reasoning_effort")
                    .cloned()
                    .unwrap_or_else(|| default_config()["reasoning_effort"].clone()),
            );
            if let Some(Value::Object(o)) = options.get(model) {
                for (k, v) in o {
                    if !v.is_null() {
                        changed.insert(k.clone(), v.clone());
                    }
                }
            }
            if !truthy(changed.get("context_window")) {
                changed.insert("context_window".into(), json!(context_window(model)));
            }
        }
    }
    changed
}

/// The config.json a session started in *cwd* now would get: the settings, the gateway's route, the overrides.
pub fn new_config(cwd: &Path, interactive: bool, overrides: &Map<String, Value>) -> Map<String, Value> {
    let settings = load_settings();
    let mut gw = settings.get("gateway").and_then(Value::as_object).filter(|g| truthy(g.get("api_base"))).cloned();
    if truthy(overrides.get("provider")) {
        gw = None;
    }
    let route = gw.as_ref().map(|g| {
        let model = overrides
            .get("model")
            .or_else(|| settings.get("model"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_MODEL)
            .to_string();
        let mut r = Map::new();
        r.insert("model".into(), json!(model));
        r.extend(gateway_route(&model, g));
        r
    });
    let pick = |m: Option<&Map<String, Value>>, k: &str| {
        m.and_then(|m| m.get(k)).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string)
    };
    let name = pick(route.as_ref(), "provider")
        .or_else(|| pick(Some(overrides), "provider"))
        .or_else(|| pick(Some(&settings), "provider"))
        .unwrap_or_else(|| RESPONSES.to_string());
    let default_base = providers::defaults(&name).0;
    let mut config = Map::new();
    config.insert("provider".into(), json!(name));
    config.insert("model".into(), default_model(&name));
    config.insert("reasoning_effort".into(), default_config()["reasoning_effort"].clone());
    config.insert("workdir".into(), json!(cwd.to_string_lossy()));
    config.insert("auth".into(), json!("auto"));
    config.insert("api_key_env".into(), Value::Null);
    config.insert("retry_budget_s".into(), Value::Null);
    if !default_base.is_empty() {
        config.insert("api_base".into(), json!(default_base));
    }
    let same = route.is_some() || pick(Some(&settings), "provider").unwrap_or_else(|| RESPONSES.into()) == name;
    for (k, v) in &settings {
        if USER_SETTINGS.contains(&k.as_str()) && (same || !PROVIDER_SETTINGS.contains(&k.as_str())) {
            config.insert(k.clone(), v.clone());
        }
    }
    if let Some(r) = &route {
        config.extend(r.clone());
    }
    if interactive {
        config.insert("max_turns".into(), Value::Null); // no turn cap: the person can interrupt any time
        config.insert("reasoning_summary".into(), json!("auto"));
        config.entry("progress_updates").or_insert(json!(true));
    }
    config.insert("gateway".into(), gw.map(Value::Object).unwrap_or(Value::Null));
    config.insert(
        "connection_id".into(),
        settings.get("active_connection").filter(|v| truthy(Some(v))).cloned().unwrap_or(json!("current")),
    );
    let mut defaults = Map::new();
    let keys =
        ["reasoning_effort", "context_window", "max_output_tokens", "image_max_bytes", "request_extra", "service_tier"];
    for k in keys {
        defaults.insert(k.into(), overrides.get(k).or_else(|| config.get(k)).cloned().unwrap_or(Value::Null));
    }
    config.insert("model_defaults".into(), Value::Object(defaults));
    let model = pick(Some(overrides), "model").or_else(|| pick(Some(&config), "model")).unwrap_or_default();
    let changes = model_changes(&config, &model);
    config.extend(changes);
    config.extend(overrides.clone());
    if !config.contains_key("context_window") {
        let w = pick(Some(&config), "model").and_then(|m| context_window(&m));
        config.insert("context_window".into(), json!(w));
    }
    // Last, once the address is settled: the provider's own key only goes to the provider's own address.
    let name = pick(Some(&config), "provider").unwrap_or_else(|| RESPONSES.to_string());
    let env = providers::key_env(&config, &name);
    config.insert("api_key_env".into(), json!(env));
    config
}

/// A new session directory. *cwd* None: a workspace of its own under Freehand's home.
pub fn create(
    cwd: Option<&Path>,
    interactive: bool,
    overrides: &Map<String, Value>,
    mut project: bool,
) -> std::io::Result<PathBuf> {
    let sid = format!("{}-{}", util::strftime_local("%Y%m%d-%H%M%S"), uuid_hex(6));
    let d = sessions_dir().join(&sid);
    std::fs::create_dir_all(&d)?;
    let cwd = match cwd {
        Some(c) => c.to_path_buf(),
        None => {
            project = false;
            let w = auth::home().join("workspaces").join(&sid);
            std::fs::create_dir_all(&w)?;
            w.canonicalize()?
        }
    };
    std::fs::write(d.join("prompt.md"), format!("{PROMPT}{}", if interactive { INTERACTIVE_NOTE } else { "" }))?;
    let mut config = new_config(&cwd, interactive, overrides);
    // Decided once, when the session starts: a folder the person has not said they trust keeps its AGENTS.md and
    // project skills out of the context.
    if !config.contains_key("project_instructions") {
        config.insert("project_instructions".into(), json!(project && trust(&cwd) == Some(true)));
    }
    if !project {
        config.insert("workdir".into(), json!(cwd.to_string_lossy()));
        config.insert("project_instructions".into(), json!(false));
    }
    util::write_json_ascii(&d.join("config.json"), &Value::Object(config))?;
    let info = json!({"id": sid, "cwd": cwd.to_string_lossy(),
        "project": if project { json!(cwd.to_string_lossy()) } else { Value::Null },
                      "created": util::strftime_local("%Y-%m-%dT%H:%M:%S%z"), "interactive": interactive});
    util::write_json_ascii(&d.join("session.json"), &info)?;
    Ok(d)
}

/// A session as lists show it.
#[derive(Debug, Clone)]
pub struct Info {
    pub data: Map<String, Value>,
    pub meta: Map<String, Value>,
    pub path: PathBuf,
    pub turns: i64,
    pub updated: f64,
    pub asked: f64,
    pub has_messages: bool,
    pub title: String,
}

impl Info {
    pub fn id(&self) -> String {
        self.data
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| self.path.file_name().unwrap().to_string_lossy().into_owned())
    }
    pub fn cwd(&self) -> Option<String> {
        self.data.get("cwd").and_then(Value::as_str).map(str::to_string)
    }
    pub fn interactive(&self) -> bool {
        self.data.get("interactive").map(|v| truthy(Some(v))).unwrap_or(true)
    }
    /// The selected folder, not the working directory; older sessions were always started in a project.
    pub fn project(&self) -> Option<String> {
        match self.data.get("project") {
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => None,
            None => self.cwd(),
        }
    }
}

fn mtime(p: &Path) -> f64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn info(d: &Path) -> Option<Info> {
    let data = util::read_json(&d.join("session.json")).ok()?.as_object()?.clone();
    let meta_path = d.join(".state").join("meta.json");
    let meta = util::read_json(&meta_path).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default();
    let updated = if meta.is_empty() { mtime(&d.join("session.json")) } else { mtime(&meta_path) };
    let records = util::read_json(&d.join("messages.json")).ok().and_then(|v| v.as_array().cloned());
    let (asked, has_messages) = match records {
        Some(r) if !r.is_empty() => (r.last().and_then(|x| x.get("time")).and_then(Value::as_f64).unwrap_or(0.0), true),
        _ => (0.0, false),
    };
    let title = data
        .get("title")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| first_user_text(d));
    Some(Info {
        turns: meta.get("turn").and_then(Value::as_i64).unwrap_or(0),
        asked: if asked != 0.0 { asked } else { updated },
        updated,
        has_messages,
        title,
        data,
        meta,
        path: d.to_path_buf(),
    })
}

/// transcript.json whether wrapped in {"items": [...]} or edited as a bare list.
pub fn transcript_items(d: &Path) -> Vec<Value> {
    let Ok(data) = util::read_json(&d.join("transcript.json")) else { return vec![] };
    let items = match &data {
        Value::Object(m) => m.get("items").cloned().unwrap_or(Value::Null),
        other => other.clone(),
    };
    items.as_array().map(|a| a.iter().filter(|i| i.is_object()).cloned().collect()).unwrap_or_default()
}

/// The person's first words in the session, without the context block that precedes them.
pub fn first_user_text(d: &Path) -> String {
    for it in transcript_items(d) {
        if it.get("role").and_then(Value::as_str) == Some("user") {
            let text = match it.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(a)) => a.iter().filter_map(|c| c.get("text").and_then(Value::as_str)).collect(),
                _ => String::new(),
            };
            let text = text.rsplit("</context>").next().unwrap_or("").trim().to_string();
            return if text.is_empty() { String::new() } else { clip_title(text.lines().next().unwrap_or(""), 80) };
        }
    }
    String::new()
}

/// A first line too long to be a title, ended at a word with an ellipsis.
pub fn clip_title(line: &str, limit: usize) -> String {
    let chars: Vec<char> = line.chars().collect();
    if chars.len() <= limit {
        return line.to_string();
    }
    let mut cut: String = chars[..limit - 1].iter().collect();
    if let Some(space) = cut.rfind(' ') {
        if cut[..space].chars().count() > limit / 2 {
            cut.truncate(space);
        }
    }
    format!("{}…", cut.trim_end_matches([' ', ',', ';', ':', '-']))
}

fn session_dirs() -> Vec<PathBuf> {
    std::fs::read_dir(sessions_dir())
        .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default()
}

/// Every session the person has sent a message in, or that has run a model call; the one written to last first.
pub fn all_sessions() -> Vec<Info> {
    let mut found: Vec<Info> =
        session_dirs().iter().filter_map(|d| info(d)).filter(|s| s.turns != 0 || s.has_messages).collect();
    found.sort_by(|a, b| b.asked.partial_cmp(&a.asked).unwrap_or(std::cmp::Ordering::Equal));
    found
}

pub fn find(prefix: &str) -> Option<PathBuf> {
    let matches: Vec<PathBuf> = session_dirs()
        .into_iter()
        .filter(|d| d.file_name().map(|n| n.to_string_lossy().starts_with(prefix)).unwrap_or(false))
        .collect();
    if matches.len() == 1 {
        matches.into_iter().next()
    } else {
        None
    }
}

/// Sessions started in *cwd* (the interactive ones, unless told otherwise), most recently used first.
pub fn for_cwd(cwd: &Path, interactive_only: bool) -> Vec<Info> {
    let want = cwd.to_string_lossy();
    let mut found: Vec<Info> = session_dirs()
        .iter()
        .filter_map(|d| info(d))
        .filter(|s| {
            s.cwd().as_deref() == Some(&want)
                && (s.turns != 0 || s.has_messages)
                && (s.interactive() || !interactive_only)
        })
        .collect();
    found.sort_by(|a, b| b.asked.partial_cmp(&a.asked).unwrap_or(std::cmp::Ordering::Equal));
    found
}

fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &to)?;
        } else {
            std::fs::copy(entry.path(), to)?;
        }
    }
    Ok(())
}

/// A new session in *d*'s folder holding its conversation, titled "… (branch)". *d* is left as it is.
pub fn fork(d: &Path) -> Result<PathBuf, String> {
    let items = transcript_items(d);
    let src = info(d).ok_or_else(|| format!("{} is not a session", d.display()))?;
    let cwd = src.cwd().map(PathBuf::from).unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let new = create(Some(&cwd), src.interactive(), &Map::new(), src.project().is_some()).map_err(|e| e.to_string())?;
    let io = |e: std::io::Error| e.to_string();
    for name in ["config.json", "prompt.md", "snapshots.json"] {
        if d.join(name).exists() {
            std::fs::copy(d.join(name), new.join(name)).map_err(io)?;
        }
    }
    for name in ["images", imagefiles::DIRECTORY, "snapshots.git"] {
        if d.join(name).is_dir() {
            copy_dir(&d.join(name), &new.join(name)).map_err(io)?;
        }
    }
    std::fs::create_dir_all(new.join("log")).map_err(io)?;
    if d.join("log/journal.jsonl").exists() {
        std::fs::copy(d.join("log/journal.jsonl"), new.join("log/journal.jsonl")).map_err(io)?;
    }
    let messages = util::read_json(&d.join("messages.json")).unwrap_or(json!([]));
    util::write_json(&new.join("messages.json"), &messages).map_err(io)?;
    std::fs::create_dir_all(new.join(".state")).map_err(io)?;
    let mut meta = src.meta.clone();
    meta.insert("status".into(), json!("idle"));
    meta.insert("finish_summary".into(), Value::Null);
    util::write_json(&new.join(".state/meta.json"), &Value::Object(meta)).map_err(io)?;
    let mut copy = Agent::new(&new).map_err(io)?; // writes the transcript with its hash and last good copy
    copy.log_to_stderr = false;
    copy.start()?;
    copy.items = items;
    copy.save_transcript(true).map_err(io)?;
    copy.save_meta();
    let title = if src.title.is_empty() { "Untitled".to_string() } else { src.title.clone() };
    let title = if title.ends_with("(branch)") { title } else { format!("{title} (branch)") };
    set_title(&new, &title).map_err(io)?;
    Ok(new)
}

/// Take a session out of every list by moving it to trash/ under Freehand's home: not deleted, so a mistake can be
/// undone by moving it back. Refused while a turn runs in it elsewhere.
pub fn trash(d: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(d.join(".state")).map_err(|e| e.to_string())?;
    let _lock = FileLock::try_exclusive(&d.join(".state/session.lock"))
        .map_err(|e| e.to_string())?
        .ok_or("the model is working in that session in another Freehand; stop it there first")?;
    let name = d.file_name().unwrap().to_string_lossy().into_owned();
    let mut target = auth::home().join("trash").join(&name);
    std::fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
    if target.exists() {
        target = target.with_file_name(format!("{name}-{}", util::now() as i64));
    }
    std::fs::write(d.join(TRASHED_AT), b"").map_err(|e| e.to_string())?;
    // Windows cannot move a directory with an open child. The marker blocks new turns after unlock.
    #[cfg(windows)]
    drop(_lock);
    if let Err(error) = std::fs::rename(d, &target) {
        let _ = std::fs::remove_file(d.join(TRASHED_AT));
        return Err(error.to_string());
    }
    Ok(target)
}

pub fn set_title(d: &Path, title: &str) -> std::io::Result<()> {
    let path = d.join("session.json");
    let mut data = util::read_json(&path)?;
    data["title"] = json!(title);
    util::write_json(&path, &data).map(|_| ())
}

pub fn clean_title(reply: &str) -> String {
    static LABEL: OnceLock<Regex> = OnceLock::new();
    let label = LABEL.get_or_init(|| Regex::new(r"(?i)^(title|标题)\s*[:：]\s*").unwrap());
    let mut line = reply.trim().lines().find(|x| !x.trim().is_empty()).unwrap_or("").to_string();
    let wrap: &[char] = &['*', '_', '`', '"', '\'', '“', '”', '‘', '’', '「', '」', '『', '』'];
    for _ in 0..2 {
        line = line.trim().trim_start_matches('#').trim().trim_matches(wrap).trim().to_string();
        line = label.replace(&line, "").into_owned();
    }
    line.trim_end_matches(['.', '。', '!', '！']).trim().chars().take(80).collect()
}

/// A message as the person wrote it: without the project context put before the first one.
pub fn user_text(text: &str) -> String {
    let text =
        if text.starts_with("<context>") { text.split_once("</context>").map(|(_, r)| r).unwrap_or("") } else { text };
    text.trim().to_string()
}

fn python_num(v: Option<&Value>) -> String {
    match v {
        Some(Value::Number(n)) if n.is_f64() => pyjson::float_repr(n.as_f64().unwrap()),
        Some(Value::Number(n)) => n.to_string(),
        _ => "None".into(),
    }
}

/// The whole session as Markdown, from its journal: every message, command, output and context edit, including what
/// the model later removed from its own context.
pub fn export_markdown(d: &Path, max_output_lines: usize) -> String {
    let s = info(d);
    let meta = s.as_ref().map(|s| s.meta.clone()).unwrap_or_default();
    let cfg = util::read_json(&d.join("config.json")).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default();
    let name = d.file_name().unwrap().to_string_lossy().into_owned();
    let data = s.as_ref().map(|s| s.data.clone()).unwrap_or_default();
    let title = s.as_ref().map(|s| s.title.clone()).filter(|t| !t.is_empty()).unwrap_or_else(|| name.clone());
    let py = |v: Option<&Value>| match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "None".into(),
        Some(other) => other.to_string(),
    };
    let mut out: Vec<String> = vec![
        format!("# {title}"),
        String::new(),
        format!(
            "Freehand session `{name}` · {} · {} {} · started {}",
            py(data.get("cwd")),
            cfg.get("provider").and_then(Value::as_str).unwrap_or("openai-responses"),
            py(cfg.get("model")),
            py(data.get("created"))
        ),
        String::new(),
    ];
    let fence = "````";
    let mut open_console = false;
    let lines = std::fs::read_to_string(d.join("log/journal.jsonl")).unwrap_or_default();
    for raw in lines.lines() {
        let Ok(ev) = serde_json::from_str::<Value>(raw) else { continue };
        let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
        if open_console && ["user", "assistant", "tool_call", "transcript_edit", "interrupt"].contains(&kind) {
            out.extend([fence.to_string(), String::new()]);
            open_console = false;
        }
        let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
        match kind {
            "user" if !truthy(ev.get("context_only")) => {
                let q = if truthy(ev.get("queued")) { " (queued while the model worked)" } else { "" };
                out.extend([format!("## You{q}"), String::new(), user_text(text), String::new()]);
            }
            "user" => out.extend([
                "## You (shared)".into(),
                String::new(),
                format!("{fence}text"),
                text.to_string(),
                fence.into(),
                String::new(),
            ]),
            "assistant" if !text.is_empty() => {
                out.extend(["## Model".into(), String::new(), text.to_string(), String::new()])
            }
            "tool_call" => {
                let args: Value =
                    serde_json::from_str(ev.get("args").and_then(Value::as_str).unwrap_or("{}")).unwrap_or(json!({}));
                let tool = ev.get("tool").and_then(Value::as_str).unwrap_or("");
                if tool == "bash" {
                    out.extend([
                        format!("{fence}console"),
                        format!("$ {}", args.get("command").and_then(Value::as_str).unwrap_or("")),
                    ]);
                    open_console = true;
                } else if tool == "apply_patch" {
                    out.extend([
                        format!("{fence}diff"),
                        args.get("patch").and_then(Value::as_str).unwrap_or("").trim().to_string(),
                        fence.into(),
                        String::new(),
                    ]);
                } else if tool == "finish" {
                    out.extend([
                        format!("**Finished:** {}", args.get("summary").and_then(Value::as_str).unwrap_or("")),
                        String::new(),
                    ]);
                } else {
                    out.extend([format!("`{tool}` {}", pyjson::dumps(&args)), String::new()]);
                }
            }
            "tool_result" if ev.get("tool").and_then(Value::as_str) == Some("bash") => {
                if !open_console {
                    out.push(format!("{fence}console"));
                }
                let body_text = ev
                    .get("output")
                    .and_then(Value::as_str)
                    .and_then(|p| std::fs::read(p).ok())
                    .map(|b| String::from_utf8_lossy(&b).into_owned())
                    .map(|t| t.split_once('\n').map(|(_, r)| r.to_string()).unwrap_or(t))
                    .unwrap_or_default();
                let mut body: Vec<String> = body_text.trim_end_matches('\n').lines().map(str::to_string).collect();
                if body.len() > max_output_lines {
                    let half = max_output_lines / 2;
                    let n = body.len();
                    let mut cut = body[..half].to_vec();
                    cut.push(format!("… {} lines …", n - max_output_lines));
                    cut.extend(body[n - half..].iter().cloned());
                    body = cut;
                }
                let status = if truthy(ev.get("killed")) {
                    "killed (timeout)".into()
                } else {
                    format!("exit {}", python_num(ev.get("exit_code")))
                };
                out.extend(body);
                out.extend([format!("[{status}, {}s]", python_num(ev.get("duration_s"))), fence.into(), String::new()]);
                open_console = false;
            }
            "transcript_edit" if ev.get("viewed").and_then(Value::as_array).map(|v| !v.is_empty()).unwrap_or(false) => {
                out.extend([
                    format!("> ◉ The model viewed {}", viewed_note(ev["viewed"].as_array().unwrap())),
                    String::new(),
                ]);
            }
            "transcript_edit" => {
                let who = if ev.get("when").and_then(Value::as_str) == Some("between turns") {
                    "You edited"
                } else {
                    "The model edited"
                };
                let mut e = ev.clone();
                e["before"] = ev.get("items_before").cloned().unwrap_or(Value::Null);
                e["after"] = ev.get("items_after").cloned().unwrap_or(Value::Null);
                out.extend([format!("> ↺ {who} the context: {}", edit_note(&e)), String::new()]);
            }
            "interrupt" => out.extend(["> ⏹ interrupted".into(), String::new()]),
            _ => {}
        }
    }
    if open_console {
        out.extend([fence.into(), String::new()]);
    }
    if !meta.is_empty() {
        let i = |k: &str| meta.get(k).and_then(Value::as_i64).unwrap_or(0);
        let cached =
            if i("input_tokens") != 0 { 100.0 * i("cached_tokens") as f64 / i("input_tokens") as f64 } else { 0.0 };
        let cost = if meta.get("cost_known").map(|v| truthy(Some(v))).unwrap_or(true) {
            format!("${:.2} at API prices", meta.get("cost_usd").and_then(Value::as_f64).unwrap_or(0.0))
        } else {
            "cost unknown".into()
        };
        use crate::runtime::agent::thousands;
        out.extend([
            "---".into(),
            String::new(),
            format!(
                "{} model calls · {} tool calls · input {} tokens ({cached:.0}% cached) · output {} · {cost}",
                i("model_calls"),
                i("tool_calls"),
                thousands(i("input_tokens")),
                thousands(i("output_tokens"))
            ),
            String::new(),
        ]);
    }
    out.join("\n")
}

// ---- context for the first message ---------------------------------------------------------------------------- //

/// Git run by Freehand itself in a folder nobody has looked at yet: a repository's own .git/config can name a command
/// (core.fsmonitor) that git would run, so opening a folder would run code from it.
pub fn git_root(cwd: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .args(["-c", "core.fsmonitor=false", "rev-parse", "--show-toplevel"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() && !s.is_empty() {
        Some(PathBuf::from(s))
    } else {
        None
    }
}

fn resolve(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| p.to_path_buf())
}

/// What a trust decision is recorded for: the repository a folder is in, or the folder itself.
pub fn project_key(cwd: &Path) -> String {
    let c = resolve(cwd);
    git_root(&c).unwrap_or(c).to_string_lossy().into_owned()
}

/// Some(true/false) once the person has said whether they trust this folder (`projects` in config.json), else None.
pub fn trust(cwd: &Path) -> Option<bool> {
    let settings = load_settings();
    match settings.get("projects").and_then(|p| p.get(project_key(cwd))).and_then(Value::as_str) {
        Some("trusted") => Some(true),
        Some("untrusted") => Some(false),
        _ => None,
    }
}

pub fn set_trust(cwd: &Path, trusted: bool) -> Result<(), String> {
    let _lock = settings_lock().map_err(|e| e.to_string())?;
    let mut data = read_settings()?;
    let mut projects = data.get("projects").and_then(Value::as_object).cloned().unwrap_or_default();
    projects.insert(project_key(cwd), json!(if trusted { "trusted" } else { "untrusted" }));
    data.insert("projects".into(), Value::Object(projects));
    write_settings(&data).map_err(|e| e.to_string())
}

/// AGENTS.md (or CLAUDE.md) from the repository root down to cwd, outermost first.
pub fn project_files(cwd: &Path) -> Vec<PathBuf> {
    let cwd = resolve(cwd);
    let root = git_root(&cwd).map(|r| resolve(&r)).unwrap_or_else(|| cwd.clone());
    let mut dirs: Vec<PathBuf> = vec![cwd.clone()];
    dirs.extend(cwd.ancestors().skip(1).filter(|p| p.starts_with(&root)).map(Path::to_path_buf));
    let mut found = vec![];
    for d in dirs.iter().rev() {
        for name in PROJECT_FILES {
            if d.join(name).is_file() {
                found.push(d.join(name));
                break;
            }
        }
    }
    found
}

#[cfg(windows)]
fn uname() -> (String, String, String) {
    ("Windows".into(), String::new(), std::env::consts::ARCH.into())
}

#[cfg(unix)]
fn uname() -> (String, String, String) {
    // SAFETY: uname fills a zeroed struct of fixed-size C strings.
    unsafe {
        let mut u: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut u) != 0 {
            return (String::new(), String::new(), String::new());
        }
        let s = |f: &[libc::c_char]| std::ffi::CStr::from_ptr(f.as_ptr()).to_string_lossy().into_owned();
        (s(&u.sysname), s(&u.release), s(&u.machine))
    }
}

pub fn environment(cwd: &Path) -> String {
    let (system, release, machine) = uname();
    let os_name = if system == "Darwin" {
        let v = Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        format!("macOS {v}")
    } else {
        format!("{system} {release}")
    };
    #[cfg(unix)]
    let shell = {
        let shell = std::env::var("SHELL").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "sh".into());
        Path::new(&shell).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(shell)
    };
    let mut lines = vec![
        format!("cwd: {}", cwd.display()),
        format!("os: {os_name} ({machine})"),
        #[cfg(unix)]
        format!("shell: {shell} (commands run in bash -lc)"),
        #[cfg(windows)]
        format!("shell: {}", crate::shell::description()),
        format!("date: {}", util::strftime_local("%Y-%m-%d")),
    ];
    if let Some(root) = git_root(cwd) {
        lines.push(format!("git repository: {}", root.display()));
    }
    lines.join("\n")
}

/// The person's own instructions for every session: AGENTS.md in $FREEHAND_HOME.
pub fn user_file() -> Option<PathBuf> {
    let f = auth::home().join("AGENTS.md");
    f.is_file().then_some(f)
}

/// The `key: value` lines between the two `---` lines that open a SKILL.md.
pub fn front_matter(text: &str) -> Map<String, Value> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Map::new();
    if lines.first().map(|l| l.trim() != "---").unwrap_or(true) {
        return out;
    }
    let mut key: Option<String> = None;
    for line in &lines[1..] {
        if line.trim() == "---" {
            break;
        }
        if let Some(k) = &key {
            if line.starts_with(' ') || line.starts_with('\t') {
                let prev = out.get(k).and_then(Value::as_str).unwrap_or("").to_string();
                out.insert(k.clone(), json!(format!("{prev} {}", line.trim()).trim()));
                continue;
            }
        }
        let Some((name, value)) = line.split_once(':') else { continue };
        if name.trim().is_empty() || name.trim_start().starts_with('#') {
            continue;
        }
        let (k, v) = (name.trim().to_string(), value.trim());
        let v =
            if [">", "|", ">-", "|-"].contains(&v) { String::new() } else { v.trim_matches(['"', '\'']).to_string() };
        out.insert(k.clone(), json!(v));
        key = Some(k);
    }
    out
}

/// Where skills are looked for: the person's own, then (in a folder they trust) the repository's and cwd's.
pub fn skill_dirs(cwd: &Path, project: bool) -> Vec<PathBuf> {
    let mut dirs = vec![auth::home().join("skills")];
    if project {
        let cwd = resolve(cwd);
        let mut bases = vec![git_root(&cwd).unwrap_or_else(|| cwd.clone())];
        if !bases.contains(&cwd) {
            bases.push(cwd);
        }
        for base in bases {
            dirs.push(base.join(".agents/skills"));
            dirs.push(base.join(".freehand/skills"));
        }
    }
    dirs
}

#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub model_invocation: bool,
}

/// Skills as the Agent Skills format has them: a directory with a SKILL.md that opens with a name and a description.
/// One entry per name; a later directory (the project's) replaces an earlier one (the person's).
pub fn skills(cwd: &Path, project: bool) -> Vec<Skill> {
    let mut found: Vec<Skill> = vec![];
    for root in skill_dirs(cwd, project) {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|rd| rd.filter_map(Result::ok).map(|e| e.path().join("SKILL.md")).filter(|p| p.is_file()).collect())
            .unwrap_or_default();
        files.sort();
        for f in files {
            let Ok(bytes) = std::fs::read(&f) else { continue };
            let text: String = String::from_utf8_lossy(&bytes).chars().take(8000).collect();
            let meta = front_matter(&text);
            let get = |k: &str| meta.get(k).and_then(Value::as_str).unwrap_or("").to_string();
            let name = Some(get("name"))
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| f.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned());
            let description: String =
                get("description").split_whitespace().collect::<Vec<_>>().join(" ").chars().take(500).collect();
            let invocation =
                !["true", "yes", "1"].contains(&get("disable-model-invocation").trim().to_lowercase().as_str());
            let skill = Skill { name: name.clone(), description, path: f.clone(), model_invocation: invocation };
            match found.iter_mut().find(|s| s.name == name) {
                Some(s) => *s = skill,
                None => found.push(skill),
            }
        }
    }
    found
}

/// Environment and instructions, sent once at the start of a session as part of the first message: the person's own
/// AGENTS.md, the project's, and where the skills are. *project* is false in a folder the person does not trust.
pub fn context_block(cwd: &Path, max_chars: usize, project: bool) -> String {
    let mut parts = vec![format!("<environment>\n{}\n</environment>", environment(cwd))];
    let mut files: Vec<(PathBuf, &str)> = user_file().map(|f| vec![(f, "user_instructions")]).unwrap_or_default();
    if project {
        files.extend(project_files(cwd).into_iter().map(|f| (f, "project_instructions")));
    }
    for (f, tag) in files {
        let raw = std::fs::read(&f).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let text = if raw.chars().count() > max_chars {
            format!("{}\n…[truncated; full file: {}]", raw.chars().take(max_chars).collect::<String>(), f.display())
        } else {
            raw
        };
        parts.push(format!("<{tag} path=\"{}\">\n{}\n</{tag}>", f.display(), text.trim()));
    }
    let listed: Vec<Skill> = skills(cwd, project).into_iter().filter(|s| s.model_invocation).collect();
    if !listed.is_empty() {
        let rows: Vec<String> =
            listed.iter().map(|s| format!("- {}: {} ({})", s.name, s.description, s.path.display())).collect();
        parts.push(format!(
            "<skills>\nInstructions the person keeps for particular kinds of task, one file each. Read a file when \
                your \
task matches its description.\n{}\n</skills>",
            rows.join("\n")
        ));
    }
    format!("<context>\n{}\n</context>\n\n", parts.join("\n"))
}

/// Whether the ChatGPT sign-in would sign a session with this config (re-exported for the interface).
pub fn uses_plan(cfg: &Map<String, Value>) -> bool {
    plan_signs(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// FREEHAND_HOME is process-wide: tests that set it run one at a time.
    pub static HOME: Mutex<()> = Mutex::new(());

    fn with_home<T>(f: impl FnOnce(&Path) -> T) -> T {
        let _g = HOME.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", dir.path());
        let r = f(dir.path());
        std::env::remove_var("FREEHAND_HOME");
        r
    }

    #[cfg(unix)]
    #[test]
    fn the_home_is_private_to_its_owner_even_if_an_older_version_left_it_open() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        with_home(|tmp| {
            let fresh = tmp.join("parent/fresh");
            std::env::set_var("FREEHAND_HOME", &fresh);
            assert_eq!(auth::home(), fresh);
            assert_eq!(mode(&fresh), 0o700);
            assert_ne!(mode(&tmp.join("parent")), 0o700, "only the home itself is closed");
            let old = tmp.join("old");
            std::fs::create_dir(&old).unwrap();
            std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o755)).unwrap();
            std::env::set_var("FREEHAND_HOME", &old);
            auth::home();
            assert_eq!(mode(&old), 0o700);
        });
    }

    #[test]
    fn titles() {
        assert_eq!(clean_title("**Title: \"Fix the parser\".**"), "Fix the parser\""); // as the Python clean_title
        assert_eq!(clean_title("**Fix the parser**"), "Fix the parser");
        assert_eq!(clean_title("# 标题：修复"), "修复");
        let long = "word ".repeat(30);
        let t = clip_title(long.trim(), 80);
        assert!(t.ends_with('…') && t.chars().count() <= 80);
        assert_eq!(clip_title("short", 80), "short");
    }

    #[test]
    fn front_matter_reads_folded_values() {
        let m = front_matter("---\nname: pdf\ndescription: >\n  Read and\n  write PDFs\n# c: x\n---\nbody");
        assert_eq!(m["name"], "pdf");
        assert_eq!(m["description"], "Read and write PDFs");
        assert!(front_matter("no front matter").is_empty());
    }

    #[test]
    fn service_addresses_fill_their_places() {
        let s = service_settings("bedrock", &[("region".into(), "eu-west-1".into())], None).unwrap();
        assert_eq!(s["api_base"], "https://bedrock-runtime.eu-west-1.amazonaws.com/anthropic");
        assert!(service_settings("azure", &[("resource".into(), "evil.com/x".into())], None).is_err());
        assert!(service_settings("openai", &[], None).unwrap().is_empty());
    }

    #[test]
    fn gateway_routes_by_model_name() {
        let gw: Map<String, Value> =
            serde_json::from_value(json!({"api_base": "http://127.0.0.1:4000/v1", "api_key_env": "K"})).unwrap();
        assert_eq!(gateway_route("gw-claude-opus-5-5", &gw)["api_base"], "http://127.0.0.1:4000");
        assert_eq!(gateway_route("gw-claude-opus-5-5", &gw)["provider"], ANTHROPIC);
        assert_eq!(gateway_route("gemini-4-neon", &gw)["provider"], CHAT);
        assert_eq!(gateway_route("gpt-6", &gw)["provider"], RESPONSES);
    }

    #[test]
    fn the_send_reasoning_setting_reaches_new_sessions() {
        with_home(|_| {
            save_setting("send_reasoning", json!(true)).unwrap();
            assert_eq!(new_config(Path::new("/tmp/project"), true, &Map::new())["send_reasoning"], true);
        });
    }

    #[test]
    fn the_image_limit_follows_the_connection_and_the_model() {
        with_home(|_| {
            save_setting("image_max_bytes", json!(3_000_000)).unwrap();
            let options = json!({"small": {"image_max_bytes": 500_000}, "large": {"context_window": 200000}});
            save_setting("model_options", options).unwrap();
            let o: Map<String, Value> = serde_json::from_value(json!({"model": "small"})).unwrap();
            let c = new_config(Path::new("/tmp/project"), true, &o);
            assert_eq!(c["image_max_bytes"], 500_000);
            let keys: Vec<&str> = c["model_defaults"].as_object().unwrap().keys().map(String::as_str).collect();
            let order = ["reasoning_effort", "context_window", "max_output_tokens", "image_max_bytes"];
            assert_eq!(keys, [&order[..], &["request_extra", "service_tier"]].concat());
            assert_eq!(c["model_defaults"]["image_max_bytes"], 3_000_000);
            assert_eq!(model_changes(&c, "large")["image_max_bytes"], 3_000_000);
        });
    }

    #[test]
    fn new_config_for_an_interactive_session() {
        with_home(|_| {
            let cwd = Path::new("/tmp/project");
            let c = new_config(cwd, true, &Map::new());
            assert_eq!(c["provider"], RESPONSES);
            assert_eq!(c["model"], DEFAULT_MODEL);
            assert_eq!(c["max_turns"], Value::Null);
            assert_eq!(c["progress_updates"], true);
            assert_eq!(c["context_window"], 500000);
            assert_eq!(c["connection_id"], "current");
            let o: Map<String, Value> = serde_json::from_value(json!({"provider": "anthropic"})).unwrap();
            let c = new_config(cwd, false, &o);
            assert_eq!(c["model"], "claude-opus-5-5");
            assert_eq!(c["api_key_env"], "ANTHROPIC_API_KEY");
            assert!(!c.contains_key("max_turns"));
            for provider in [RESPONSES, ANTHROPIC] {
                let o = json!({"provider": provider, "api_base": "https://gateway.example/v1"});
                assert_eq!(new_config(cwd, false, o.as_object().unwrap())["api_key_env"], Value::Null);
            }
        });
    }

    #[test]
    fn sessions_are_created_listed_and_found() {
        with_home(|home| {
            let cwd = home.join("work");
            std::fs::create_dir_all(&cwd).unwrap();
            let d = create(Some(&cwd), true, &Map::new(), true).unwrap();
            assert!(d.join("prompt.md").is_file() && d.join("config.json").is_file());
            let raw = std::fs::read_to_string(d.join("session.json")).unwrap();
            assert!(raw.starts_with("{\n \"id\": "));
            assert!(for_cwd(&cwd, true).is_empty()); // no message and no call yet
            std::fs::write(
                d.join("transcript.json"),
                r#"{"items": [{"role": "user", "content": "<context>x</context>\n\nhello there"}]}"#,
            )
            .unwrap();
            util::write_json(&d.join("messages.json"), &json!([{"time": 1.0}])).unwrap();
            let found = for_cwd(&cwd, true);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].title, "hello there");
            let id = d.file_name().unwrap().to_string_lossy().into_owned();
            assert_eq!(find(&id[..20]), Some(d.clone()));
            let copy = fork(&d).unwrap();
            assert_eq!(info(&copy).unwrap().title, "hello there (branch)");
            assert_eq!(transcript_items(&copy).len(), 1);
            let moved = trash(&d).unwrap();
            assert!(moved.join(TRASHED_AT).exists() && !d.exists());
        });
    }

    #[test]
    fn trust_is_recorded_per_project() {
        with_home(|home| {
            let dir = home.join("p");
            std::fs::create_dir_all(&dir).unwrap();
            assert_eq!(trust(&dir), None);
            set_trust(&dir, true).unwrap();
            assert_eq!(trust(&dir), Some(true));
            set_trust(&dir, false).unwrap();
            assert_eq!(trust(&dir), Some(false));
        });
    }

    #[test]
    fn default_provider_keeps_the_old_connection_as_a_profile() {
        with_home(|_| {
            save_setting("model", json!("gpt-6.1-sol")).unwrap();
            let extra = service_settings("deepseek", &[], None).unwrap();
            let dropped = set_default_provider(CHAT, &extra).unwrap();
            assert!(dropped.is_empty());
            let s = load_settings();
            assert_eq!(s["provider"], CHAT);
            assert_eq!(s["model"], "deepseek-v4-pro");
            assert_eq!(s["connections"].as_object().unwrap().len(), 2);
            assert_eq!(s["connections"]["current"]["config"]["model"], "gpt-6.1-sol");
        });
    }

    #[test]
    fn context_block_has_instructions_and_skills_only_when_trusted() {
        with_home(|home| {
            let dir = home.join("repo");
            std::fs::create_dir_all(dir.join(".agents/skills/pdf")).unwrap();
            std::fs::write(dir.join("AGENTS.md"), "Use tabs.\n").unwrap();
            std::fs::write(dir.join(".agents/skills/pdf/SKILL.md"), "---\nname: pdf\ndescription: PDFs\n---\n")
                .unwrap();
            let trusted = context_block(&dir, 40000, true);
            assert!(trusted.starts_with("<context>\n<environment>\ncwd: "));
            assert!(trusted.contains("<project_instructions path="));
            assert!(trusted.contains("- pdf: PDFs ("));
            assert!(trusted.ends_with("</context>\n\n"));
            let untrusted = context_block(&dir, 40000, false);
            assert!(!untrusted.contains("Use tabs.") && !untrusted.contains("<skills>"));
        });
    }
}
