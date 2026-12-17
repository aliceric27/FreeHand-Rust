//! Sign in with ChatGPT: OpenAI's documented self-serve flow for open-source, locally run apps.
//!
//! The first sign-in registers this app with `client_id=dynamic_agent_client`; OpenAI returns an issued client ID
//! bound to the user and workspace, which every later sign-in and refresh uses. Credentials live in
//! $FREEHAND_HOME/auth.json (default ~/.freehand), written atomically with owner-only access, like the
//! Python Freehand, so both read one sign-in. Tokens are never logged or printed.

use super::http::{self, HttpError};
use crate::util::{self, FileLock};
use base64::Engine;
use rand::RngCore;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
#[cfg(unix)]
use std::sync::Mutex;
use std::time::Duration;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::write_private;
#[cfg(windows)]
pub use windows::{home, private_file};

pub const AGENT_NAME: &str = "Freehand";
pub const DYNAMIC_CLIENT_ID: &str = "dynamic_agent_client";
pub const RESOURCE: &str = "https://api.openai.com/v1";
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
pub const CALLBACK_PATH: &str = "/auth/callback";
pub const DEFAULT_PORT: u16 = 1455;
pub const USAGE_URL: &str = "https://chatgpt.com/settings/usage";
pub const REFRESH_MARGIN_S: f64 = 300.0;
const TERMINAL_REFRESH_ERRORS: &[&str] = &[
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

pub fn scope() -> String {
    format!("openid profile email offline_access resource.invoke {PLAN_SCOPE}")
}

#[derive(Debug, Clone)]
pub enum AuthError {
    /// A temporary sign-in or refresh problem, worth retrying.
    Temporary(String),
    /// No usable credentials: the person has to sign in.
    NeedLogin(String),
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::Temporary(m) | AuthError::NeedLogin(m) => write!(f, "{m}"),
        }
    }
}

/// $FREEHAND_HOME (default ~/.freehand), kept private to its owner (0700) like ~/.ssh.
///
/// Everything under it (sessions, transcripts, traces, logs) is written with the default umask, so the directory
/// itself is what keeps other local accounts out. A home created or left wider by an older version is tightened the
/// first time this process uses it.
#[cfg(unix)]
pub fn home() -> PathBuf {
    static PRIVATE: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
    let path = match std::env::var("FREEHAND_HOME") {
        Ok(h) if !h.is_empty() => PathBuf::from(h),
        _ => util::home_dir().join(".freehand"),
    };
    if PRIVATE.lock().unwrap_or_else(|e| e.into_inner()).insert(path.clone()) {
        let _ = make_private(&path); // a home that cannot be changed is used as it is
    }
    path
}

#[cfg(unix)]
fn make_private(path: &Path) -> std::io::Result<()> {
    if !path.is_dir() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::DirBuilder::new().mode(0o700).create(path)?;
    }
    let meta = std::fs::metadata(path)?;
    // SAFETY: getuid only reads the process's user.
    if meta.permissions().mode() & 0o077 != 0 && meta.uid() == unsafe { libc::getuid() } {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

pub fn auth_base() -> String {
    match std::env::var("FREEHAND_AUTH_BASE") {
        Ok(b) if !b.is_empty() => b.trim_end_matches('/').to_string(),
        _ => "https://auth.openai.com".into(),
    }
}

pub fn b64url(data: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(data)
}

fn random_token(n: usize) -> String {
    let mut buf = vec![0u8; n];
    rand::thread_rng().fill_bytes(&mut buf);
    b64url(&buf)
}

pub fn jwt_claims(token: &str) -> Result<Value, AuthError> {
    let payload = token.split('.').nth(1).ok_or_else(|| AuthError::Temporary("malformed ID token".into()))?;
    let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .map_err(|e| AuthError::Temporary(format!("malformed ID token ({e})")))?;
    serde_json::from_slice(&raw).map_err(|e| AuthError::Temporary(format!("malformed ID token ({e})")))
}

/// The error code of a service's error body: {"error": {"code"|"type"}}, {"error": "code"} or {"code"}.
pub fn error_code(body: &str) -> Option<String> {
    let data: Value = serde_json::from_str(body).ok()?;
    let obj = data.as_object()?;
    match obj.get("error") {
        Some(Value::Object(e)) => e
            .get("code")
            .filter(|v| crate::util::truthy(Some(v)))
            .or_else(|| e.get("type"))
            .and_then(Value::as_str)
            .map(str::to_string),
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => obj.get("code").and_then(Value::as_str).map(str::to_string),
    }
}

/// auth.json: {"active": <subject>, "accounts": {<subject>: record}}, plus a stable per-install host ID.
pub struct Store {
    pub root: PathBuf,
    pub path: PathBuf,
}

impl Default for Store {
    fn default() -> Self {
        Store::new(None)
    }
}

impl Store {
    pub fn new(root: Option<&Path>) -> Store {
        let root = root.map(Path::to_path_buf).unwrap_or_else(home);
        let path = root.join("auth.json");
        Store { root, path }
    }

    pub fn load(&self) -> Map<String, Value> {
        #[cfg(unix)]
        let value = util::read_json(&self.path).ok();
        #[cfg(windows)]
        let value = windows::read_private(&self.path).ok().and_then(|text| serde_json::from_str(&text).ok());
        let mut data = match value {
            Some(Value::Object(m)) => m,
            _ => Map::new(),
        };
        data.entry("active").or_insert(Value::Null);
        if !data.get("accounts").map(Value::is_object).unwrap_or(false) {
            data.insert("accounts".into(), json!({}));
        }
        data
    }

    #[cfg(windows)]
    fn write_private(&self, path: &Path, text: &str) -> std::io::Result<()> {
        windows::write_private(path, text)
    }

    #[cfg(unix)]
    fn write_private(&self, path: &Path, text: &str) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        let _ = std::fs::set_permissions(&self.root, std::fs::Permissions::from_mode(0o700));
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
    }

    pub fn save(&self, data: &Map<String, Value>) -> std::io::Result<()> {
        let text = crate::pyjson::to_string(&Value::Object(data.clone()), crate::pyjson::FILE_ASCII) + "\n";
        self.write_private(&self.path, &text)
    }

    /// Opaque, stable, per-install ID (urn:uuid form), created once before the first sign-in.
    pub fn host_id(&self) -> std::io::Result<String> {
        let path = self.root.join("host_id");
        #[cfg(unix)]
        let existing = std::fs::read_to_string(&path);
        #[cfg(windows)]
        let existing = windows::read_private(&path);
        if let Ok(v) = existing {
            let v = v.trim();
            if v.starts_with("urn:uuid:") {
                return Ok(v.to_string());
            }
        }
        let value = format!("urn:uuid:{}", uuid::Uuid::new_v4());
        self.write_private(&path, &format!("{value}\n"))?;
        Ok(value)
    }

    pub fn active(&self) -> Option<Map<String, Value>> {
        let data = self.load();
        let active = data.get("active")?.as_str()?.to_string();
        data.get("accounts")?.get(&active)?.as_object().cloned()
    }

    pub fn has_login(&self) -> bool {
        match self.active() {
            Some(a) => util::truthy(a.get("refresh_token")) && util::truthy(a.get("plan_usage")),
            None => false,
        }
    }

    /// API keys saved with `freehand login <provider>`, each under the name of the environment variable it stands
    /// in for (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...).
    pub fn api_keys(&self) -> Map<String, Value> {
        match self.load().get("api_keys") {
            Some(Value::Object(m)) => m
                .iter()
                .filter(|(_, v)| v.as_str().map(|s| !s.is_empty()).unwrap_or(false))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            _ => Map::new(),
        }
    }

    fn locked(&self) -> std::io::Result<FileLock> {
        #[cfg(unix)]
        std::fs::create_dir_all(&self.root)?;
        let path = self.root.join("auth.lock");
        #[cfg(windows)]
        windows::prepare(&path)?;
        FileLock::exclusive(&path)
    }

    /// Save a key under `name`, or remove it with None. Returns whether anything changed.
    pub fn set_api_key(&self, name: &str, value: Option<&str>) -> std::io::Result<bool> {
        let _lock = self.locked()?;
        let mut data = self.load();
        let mut keys = match data.get("api_keys") {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        };
        match value {
            None if !keys.contains_key(name) => return Ok(false),
            None => {
                keys.remove(name);
            }
            Some(v) => {
                keys.insert(name.into(), json!(v));
            }
        }
        data.insert("api_keys".into(), Value::Object(keys));
        self.save(&data)?;
        Ok(true)
    }

    /// A valid access token for the active account, refreshing it when it is near expiry (or when forced).
    pub fn access_token(&self, force_refresh: bool) -> Result<String, AuthError> {
        let need = || AuthError::NeedLogin("not signed in with ChatGPT; run `freehand login`".into());
        let acct = self.active().ok_or_else(need)?;
        if !util::truthy(acct.get("refresh_token")) {
            return Err(need());
        }
        let fresh = |a: &Map<String, Value>| {
            a.get("expires_at").and_then(Value::as_f64).unwrap_or(0.0) - REFRESH_MARGIN_S > util::now()
        };
        if !force_refresh && fresh(&acct) {
            return Ok(util::s(&Value::Object(acct), "access_token").to_string());
        }
        let seen = acct.get("access_token").cloned();
        let _lock = self.locked().map_err(|e| AuthError::Temporary(e.to_string()))?;
        let mut data = self.load(); // another process may have refreshed while we waited
        let active = data.get("active").and_then(Value::as_str).map(str::to_string).ok_or_else(need)?;
        let acct = data
            .get_mut("accounts")
            .and_then(|a| a.get_mut(&active))
            .and_then(Value::as_object_mut)
            .ok_or_else(need)?;
        if !util::truthy(acct.get("refresh_token")) {
            return Err(need());
        }
        if fresh(acct) && (!force_refresh || acct.get("access_token") != seen.as_ref()) {
            return Ok(acct.get("access_token").and_then(Value::as_str).unwrap_or("").to_string());
        }
        let client_id = acct.get("client_id").and_then(Value::as_str).unwrap_or("").to_string();
        let refresh = acct.get("refresh_token").and_then(Value::as_str).unwrap_or("").to_string();
        let url = format!("{}/api/accounts/oauth/token", auth_base());
        let result = http::post_form(
            &url,
            &[
                ("grant_type", "refresh_token"),
                ("client_id", &client_id),
                ("refresh_token", &refresh),
                ("resource", RESOURCE),
            ],
            Duration::from_secs(60),
        );
        let token = match result {
            Ok(t) => t,
            Err(HttpError::Status { status, body }) => {
                let code = error_code(&body);
                if code.as_deref().map(|c| TERMINAL_REFRESH_ERRORS.contains(&c)).unwrap_or(false) {
                    clear_tokens(acct);
                    let _ = self.save(&data);
                    return Err(AuthError::NeedLogin(format!(
                        "the ChatGPT sign-in is no longer valid ({}); run `freehand login`",
                        code.unwrap_or_default()
                    )));
                }
                return Err(AuthError::Temporary(format!(
                    "token refresh failed (HTTP {status}, {})",
                    code.unwrap_or_else(|| "no error code".into())
                )));
            }
            Err(e) => return Err(AuthError::Temporary(format!("token refresh failed ({e})"))),
        };
        apply_token_response(acct, &token)?;
        let out = acct.get("access_token").and_then(Value::as_str).unwrap_or("").to_string();
        self.save(&data).map_err(|e| AuthError::Temporary(e.to_string()))?;
        Ok(out)
    }
}

fn clear_tokens(acct: &mut Map<String, Value>) {
    for k in ["access_token", "refresh_token", "id_token", "expires_at"] {
        acct.remove(k);
    }
}

/// Replace access token, expiry, scopes and (rotated) refresh token together.
fn apply_token_response(acct: &mut Map<String, Value>, token: &Value) -> Result<(), AuthError> {
    for field in ["access_token", "refresh_token", "expires_in"] {
        if !util::truthy(token.get(field)) {
            return Err(AuthError::Temporary(format!("token response is missing {field}")));
        }
    }
    let scopes: Vec<Value> = match token.get("scope").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        Some(s) => s.split_whitespace().map(|x| json!(x)).collect(),
        None => acct.get("scopes").and_then(Value::as_array).cloned().unwrap_or_default(),
    };
    let plan = scopes.iter().any(|s| s.as_str() == Some(PLAN_SCOPE));
    let expires_in = token["expires_in"]
        .as_f64()
        .or_else(|| token["expires_in"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(0.0);
    acct.insert("access_token".into(), token["access_token"].clone());
    acct.insert("refresh_token".into(), token["refresh_token"].clone());
    acct.insert(
        "token_type".into(),
        token.get("token_type").filter(|v| util::truthy(Some(v))).cloned().unwrap_or(json!("Bearer")),
    );
    acct.insert("expires_at".into(), util::float(util::now() + expires_in));
    acct.insert("scopes".into(), Value::Array(scopes));
    acct.insert("plan_usage".into(), json!(plan));
    acct.insert("saved_at".into(), json!(util::strftime_utc("%Y-%m-%dT%H:%M:%SZ")));
    if util::truthy(token.get("id_token")) {
        acct.insert("id_token".into(), token["id_token"].clone());
    }
    Ok(())
}

/// Validate the ID token's claims. It comes straight from the token endpoint over TLS, which OpenID Connect Core
/// (3.1.3.7) accepts in place of checking the signature.
pub fn check_id_token(id_token: &str, client_id: &str, nonce: &str) -> Result<Value, AuthError> {
    let claims = jwt_claims(id_token)?;
    let err = |m: &str| Err(AuthError::Temporary(m.to_string()));
    if claims.get("iss").and_then(Value::as_str) != Some(auth_base().as_str()) {
        return err("ID token issuer does not match");
    }
    let aud_ok = match claims.get("aud") {
        Some(Value::Array(a)) => a.iter().any(|x| x.as_str() == Some(client_id)),
        Some(Value::String(s)) => s == client_id,
        _ => false,
    };
    if !aud_ok {
        return err("ID token audience does not match the issued client ID");
    }
    if claims.get("exp").and_then(Value::as_f64).unwrap_or(0.0) < util::now() - 60.0 {
        return err("ID token has expired");
    }
    if claims.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return err("ID token nonce does not match this sign-in");
    }
    if !util::truthy(claims.get("sub")) {
        return err("ID token has no subject");
    }
    Ok(claims)
}

fn query_params(query: &str) -> Map<String, Value> {
    url::form_urlencoded::parse(query.as_bytes()).map(|(k, v)| (k.into_owned(), json!(v.into_owned()))).collect()
}

fn page(status: u16, text: &str) -> Vec<u8> {
    let body = format!(
        "<!doctype html><meta charset=utf-8><title>Freehand</title><body \
            style='font-family:system-ui;padding:3em'><p>{text}</p></body>"
    );
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        _ => "Not Found",
    };
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: \
            close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// Loopback listener for the browser redirect. It is started before the browser opens.
struct Callback {
    port: u16,
    rx: mpsc::Receiver<Map<String, Value>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Callback {
    fn start(state: String, port: u16) -> std::io::Result<Callback> {
        let listener = TcpListener::bind(("127.0.0.1", port)).or_else(|e| {
            if port == 0 {
                Err(e)
            } else {
                TcpListener::bind(("127.0.0.1", 0)) // only the port may vary
            }
        })?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let (tx, rx) = mpsc::channel();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = stop.clone();
        std::thread::spawn(move || loop {
            if stop2.load(std::sync::atomic::Ordering::SeqCst) {
                return;
            }
            let (mut conn, _) = match listener.accept() {
                Ok(c) => c,
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };
            let _ = conn.set_nonblocking(false);
            let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
            let mut buf = vec![0u8; 16384];
            let n = conn.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let target = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/").to_string();
            let (path, query) = target.split_once('?').unwrap_or((&target, ""));
            if path != CALLBACK_PATH {
                let _ = conn.write_all(&page(404, "Not found."));
                continue;
            }
            let mut q = query_params(query);
            if q.get("state").and_then(Value::as_str) != Some(state.as_str()) {
                let _ = conn.write_all(&page(400, "This sign-in link does not match the pending Freehand sign-in."));
                continue;
            }
            if util::truthy(q.get("error")) {
                let _ = conn.write_all(&page(400, "ChatGPT was not connected. You can close this window."));
            } else if !util::truthy(q.get("code")) {
                let _ = conn.write_all(&page(400, "The callback did not contain an authorization code."));
                q = Map::new();
                q.insert("error".into(), json!("missing_code"));
            } else {
                let _ = conn.write_all(&page(200, "Signed in. You can close this window and return to the terminal."));
            }
            let _ = tx.send(q);
            return;
        });
        Ok(Callback { port, rx, stop })
    }

    fn redirect_uri(&self) -> String {
        format!("http://127.0.0.1:{}{CALLBACK_PATH}", self.port) // 127.0.0.1, never localhost
    }
}

impl Drop for Callback {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Open a URL in the person's browser.
pub fn open_browser(url: &str) {
    #[cfg(windows)]
    let opener =
        PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into())).join("explorer.exe");
    #[cfg(unix)]
    let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let _ = std::process::Command::new(opener)
        .arg(url)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Run the browser sign-in. Returns (account record, first_sign_in).
pub fn login(
    store: &Store,
    new_account: bool,
    port: u16,
    open: &dyn Fn(&str),
    notify: &dyn Fn(&str),
    timeout: Duration,
) -> Result<(Map<String, Value>, bool), AuthError> {
    let tmp = |e: std::io::Error| AuthError::Temporary(e.to_string());
    let host_id = store.host_id().map_err(tmp)?;
    let existing = if new_account { None } else { store.active() };
    let reauth = existing.as_ref().map(|e| util::truthy(e.get("client_id"))).unwrap_or(false);
    let client_id = if reauth {
        existing.as_ref().and_then(|e| e.get("client_id")).and_then(Value::as_str).unwrap_or("").to_string()
    } else {
        DYNAMIC_CLIENT_ID.to_string()
    };
    let mut vb = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut vb);
    let verifier = b64url(&vb);
    let (state, nonce) = (random_token(32), random_token(32));
    let cb = Callback::start(state.clone(), port).map_err(tmp)?;
    let challenge = b64url(&Sha256::digest(verifier.as_bytes()));
    let scope = scope();
    let redirect = cb.redirect_uri();
    let mut params: Vec<(&str, &str)> = vec![
        ("client_id", &client_id),
        ("response_type", "code"),
        ("redirect_uri", &redirect),
        ("scope", &scope),
        ("resource", RESOURCE),
        ("state", &state),
        ("nonce", &nonce),
        ("code_challenge", &challenge),
        ("code_challenge_method", "S256"),
        ("ext_agent_host_id", &host_id),
    ];
    let hint = existing.as_ref().and_then(|e| e.get("email")).and_then(Value::as_str).unwrap_or("").to_string();
    if reauth {
        if !hint.is_empty() {
            params.push(("login_hint", &hint));
        }
    } else {
        params.push(("agent_name_hint", AGENT_NAME)); // first registration only
    }
    let query: String = url::form_urlencoded::Serializer::new(String::new()).extend_pairs(params.iter()).finish();
    let url = format!("{}/api/accounts/authorize?{query}", auth_base());
    notify(&format!("Continue with ChatGPT in your browser. If it does not open, visit:\n{url}"));
    open(&url);
    let result = cb
        .rx
        .recv_timeout(timeout)
        .map_err(|_| AuthError::Temporary("timed out waiting for the browser sign-in".into()))?;
    drop(cb);
    if let Some(e) = result.get("error").and_then(Value::as_str) {
        return Err(AuthError::Temporary(format!("ChatGPT sign-in was not completed ({e})")));
    }
    let mut issued = result.get("client_id").and_then(Value::as_str).unwrap_or("").to_string();
    if reauth {
        if !issued.is_empty() && issued != client_id {
            return Err(AuthError::Temporary(
                "the callback returned a different client ID than this registration; not saved".into(),
            ));
        }
        issued = client_id.clone();
    } else if issued.is_empty() || issued == DYNAMIC_CLIENT_ID {
        return Err(AuthError::Temporary(
            "registration incomplete: the callback did not contain an issued client ID".into(),
        ));
    }
    let code = result.get("code").and_then(Value::as_str).unwrap_or("").to_string();
    let token = http::post_form(
        &format!("{}/api/accounts/oauth/token", auth_base()),
        &[
            ("grant_type", "authorization_code"),
            ("client_id", &issued),
            ("code", &code),
            ("code_verifier", &verifier),
            ("redirect_uri", &redirect),
            ("resource", RESOURCE),
        ],
        Duration::from_secs(60),
    )
    .map_err(|e| match e {
        HttpError::Status { status, body } => AuthError::Temporary(format!(
            "code exchange failed (HTTP {status}, {}); run `freehand login` again",
            error_code(&body).unwrap_or_else(|| "no error code".into())
        )),
        other => AuthError::Temporary(format!("code exchange failed ({other})")),
    })?;
    let id_token = token.get("id_token").and_then(Value::as_str).unwrap_or("");
    if id_token.is_empty() {
        return Err(AuthError::Temporary("token response did not contain an ID token".into()));
    }
    let claims = check_id_token(id_token, &issued, &nonce)?;
    let sub = claims["sub"].as_str().unwrap_or("").to_string();
    if reauth {
        if let Some(prev) = existing.as_ref().and_then(|e| e.get("subject")).and_then(Value::as_str) {
            if !prev.is_empty() && prev != sub {
                return Err(AuthError::Temporary(
                    "signed in as a different account; use `freehand login --new-account` to add it".into(),
                ));
            }
        }
    }
    let mut data = store.load();
    let mut acct = data["accounts"].get(&sub).and_then(Value::as_object).cloned().unwrap_or_default();
    let first = !util::truthy(acct.get("client_id"));
    acct.insert("subject".into(), json!(sub));
    acct.insert("email".into(), claims.get("email").cloned().unwrap_or(Value::Null));
    acct.insert("issuer".into(), claims.get("iss").cloned().unwrap_or(Value::Null));
    acct.insert("client_id".into(), json!(issued));
    acct.insert("ext_agent_host_id".into(), json!(host_id));
    apply_token_response(&mut acct, &token)?;
    data["accounts"].as_object_mut().unwrap().insert(sub.clone(), Value::Object(acct.clone()));
    data.insert("active".into(), json!(sub));
    store.save(&data).map_err(tmp)?;
    Ok((acct, first))
}

/// Revoke the refresh token, then clear the tokens. Keeps the issued client ID and the host ID.
/// Returns whether revocation was confirmed.
pub fn logout(store: &Store) -> bool {
    let mut data = store.load();
    let active = match data.get("active").and_then(Value::as_str) {
        Some(a) => a.to_string(),
        None => return true,
    };
    let acct = match data.get_mut("accounts").and_then(|a| a.get_mut(&active)).and_then(Value::as_object_mut) {
        Some(a) => a,
        None => return true,
    };
    let refresh = acct.get("refresh_token").and_then(Value::as_str).unwrap_or("").to_string();
    if refresh.is_empty() {
        return true;
    }
    let client_id = acct.get("client_id").and_then(Value::as_str).unwrap_or("").to_string();
    let mut revoked = false;
    for attempt in 0..3u64 {
        let conf =
            http::get_json(&format!("{}/.well-known/openid-configuration", auth_base()), None, Duration::from_secs(60));
        let endpoint = conf.ok().and_then(|c| c.get("revocation_endpoint").and_then(Value::as_str).map(str::to_string));
        if let Some(ep) = endpoint {
            match http::post_form(
                &ep,
                &[("token", &refresh), ("token_type_hint", "refresh_token"), ("client_id", &client_id)],
                Duration::from_secs(60),
            ) {
                Ok(_) => {
                    revoked = true;
                    break;
                }
                Err(HttpError::Status { status, .. }) if status < 500 => break,
                Err(_) => {}
            }
        }
        std::thread::sleep(Duration::from_secs(attempt + 1));
    }
    clear_tokens(acct);
    let _ = store.save(&data);
    revoked
}

/// Models this credential may use, in the server's order. Plan sign-in returns {"models": [...]} with slug,
/// display_name and visibility; an API key returns the standard {"data": [{"id": ...}]}.
pub fn list_models(token: &str, api_base: &str, timeout: Duration) -> Result<Vec<(String, String)>, HttpError> {
    let data = http::get_json(&format!("{}/models", api_base.trim_end_matches('/')), Some(token), timeout)?;
    if let Some(models) = data.get("models").and_then(Value::as_array) {
        return Ok(models
            .iter()
            .filter(|m| m.get("visibility").and_then(Value::as_str).unwrap_or("list") == "list")
            .filter_map(|m| {
                let slug = m.get("slug").and_then(Value::as_str)?.to_string();
                let name = m.get("display_name").and_then(Value::as_str).unwrap_or(&slug).to_string();
                Some((slug, name))
            })
            .collect());
    }
    Ok(data
        .get("data")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str))
                .map(|s| (s.to_string(), s.to_string()))
                .collect()
        })
        .unwrap_or_default())
}

pub const GOOGLE_UNSUPPORTED: &str = "Vertex AI signs requests with a Google Cloud sign-in, which the Rust port of \
Freehand does not support yet; use the Python Freehand for Vertex AI";

/// Vertex AI's access token. Not supported in this port: the person is told so instead of a failed request.
pub fn google_token(_force_refresh: bool) -> Result<String, AuthError> {
    Err(AuthError::NeedLogin(GOOGLE_UNSUPPORTED.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes() {
        assert_eq!(error_code(r#"{"error": {"code": "invalid_grant"}}"#).as_deref(), Some("invalid_grant"));
        assert_eq!(
            error_code(r#"{"error": {"code": null, "type": "rate_limit_error"}}"#).as_deref(),
            Some("rate_limit_error")
        );
        assert_eq!(error_code(r#"{"error": "invalid_grant"}"#).as_deref(), Some("invalid_grant"));
        assert_eq!(error_code(r#"{"code": "x"}"#).as_deref(), Some("x"));
        assert_eq!(error_code("not json"), None);
    }

    #[test]
    fn api_keys_round_trip_with_private_mode() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(Some(dir.path()));
        assert!(store.set_api_key("OPENAI_API_KEY", Some("sk-1")).unwrap());
        assert_eq!(store.api_keys()["OPENAI_API_KEY"], "sk-1");
        #[cfg(unix)]
        assert_eq!(std::fs::metadata(&store.path).unwrap().permissions().mode() & 0o777, 0o600);
        assert!(store.set_api_key("OPENAI_API_KEY", None).unwrap());
        assert!(!store.set_api_key("OPENAI_API_KEY", None).unwrap());
        assert!(store.api_keys().is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn credentials_must_not_be_hard_links() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(Some(dir.path()));
        let other = dir.path().join("other");
        std::fs::write(&other, r#"{"active":"other"}"#).unwrap();
        std::fs::hard_link(&other, &store.path).unwrap();
        assert!(store.load()["active"].is_null());
        assert!(store.save(&Map::new()).is_err());
        assert!(private_file(&store.path).is_err());
        assert!(private_file(dir.path()).is_err());
    }

    #[test]
    fn fresh_token_is_returned_without_refresh() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(Some(dir.path()));
        let mut data = store.load();
        data.insert("active".into(), json!("sub1"));
        data.insert(
            "accounts".into(),
            json!({"sub1": {"access_token": "at", "refresh_token": "rt",
            "expires_at": util::now() + 3600.0, "plan_usage": true, "client_id": "c"}}),
        );
        store.save(&data).unwrap();
        assert!(store.has_login());
        assert_eq!(store.access_token(false).unwrap(), "at");
    }

    #[test]
    fn missing_login_needs_login() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(Some(dir.path()));
        assert!(matches!(store.access_token(false), Err(AuthError::NeedLogin(_))));
    }

    #[test]
    fn id_token_claims_are_checked() {
        let claims = json!({"iss": auth_base(), "aud": ["cid"], "exp": util::now() + 100.0, "nonce": "n", "sub": "s"});
        let token = format!("h.{}.sig", b64url(claims.to_string().as_bytes()));
        assert!(check_id_token(&token, "cid", "n").is_ok());
        assert!(check_id_token(&token, "other", "n").is_err());
        assert!(check_id_token(&token, "cid", "bad").is_err());
    }
}
