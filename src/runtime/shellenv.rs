//! The environment bash commands get (`shell_environment_policy`).
//!
//! Freehand does not sandbox commands, so this is not a security boundary; it keeps API keys and tokens out of
//! commands for people who ask for that, so the model does not see them in a command's output by accident.

use serde_json::Value;
use std::collections::BTreeMap;

pub const CORE_ENV: &[&str] = &[
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LOGNAME",
    "PATH",
    "SHELL",
    "TERM",
    "TMPDIR",
    "USER",
    "TZ",
    "FREEHAND_HOME",
    "FREEHAND_SESSION",
];
#[cfg(windows)]
const WINDOWS_CORE_ENV: &[&str] = &[
    "APPDATA",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATHEXT",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "PSMODULEPATH",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
];
pub const DEFAULT_ENV_EXCLUDES: &[&str] = &["*KEY*", "*SECRET*", "*TOKEN*"];

fn is_core(key: &str) -> bool {
    #[cfg(windows)]
    return CORE_ENV.iter().chain(WINDOWS_CORE_ENV).any(|k| k.eq_ignore_ascii_case(key));
    #[cfg(unix)]
    CORE_ENV.contains(&key)
}

/// `fnmatch.fnmatchcase`: `*`, `?`, `[seq]` and `[!seq]`.
pub fn fnmatch(name: &str, pat: &str) -> bool {
    let n: Vec<char> = name.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    matches(&n, &p)
}

fn matches(n: &[char], p: &[char]) -> bool {
    if p.is_empty() {
        return n.is_empty();
    }
    match p[0] {
        '*' => (0..=n.len()).any(|i| matches(&n[i..], &p[1..])),
        '?' => !n.is_empty() && matches(&n[1..], &p[1..]),
        '[' => {
            if let Some(end) = p.iter().skip(2).position(|&c| c == ']').map(|i| i + 2) {
                if n.is_empty() {
                    return false;
                }
                let (neg, set) = if p[1] == '!' { (true, &p[2..end]) } else { (false, &p[1..end]) };
                let mut hit = false;
                let mut i = 0;
                while i < set.len() {
                    if i + 2 < set.len() && set[i + 1] == '-' {
                        hit |= set[i] <= n[0] && n[0] <= set[i + 2];
                        i += 3;
                    } else {
                        hit |= set[i] == n[0];
                        i += 1;
                    }
                }
                hit != neg && matches(&n[1..], &p[end + 1..])
            } else {
                !n.is_empty() && n[0] == '[' && matches(&n[1..], &p[1..])
            }
        }
        c => !n.is_empty() && n[0] == c && matches(&n[1..], &p[1..]),
    }
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// Subprocess environment filtering according to `shell_environment_policy`. Defaults to inherit "all" with
/// ignore_default_excludes true; ignore_default_excludes false drops variables matching *KEY*, *SECRET*, *TOKEN*.
pub fn filter_env(env: &BTreeMap<String, String>, policy: Option<&Value>) -> BTreeMap<String, String> {
    let policy = match policy.and_then(Value::as_object) {
        Some(p) if !p.is_empty() => p,
        _ => return env.clone(),
    };
    let inherit = policy.get("inherit").and_then(Value::as_str).unwrap_or("all").to_lowercase();
    let mut out: BTreeMap<String, String> = match inherit.as_str() {
        "none" => BTreeMap::new(),
        "core" => env.iter().filter(|(k, _)| is_core(k)).map(|(k, v)| (k.clone(), v.clone())).collect(),
        _ => env.clone(),
    };
    let ignore_defaults = policy.get("ignore_default_excludes").cloned().unwrap_or(Value::Bool(true));
    let mut excludes: Vec<String> = if ignore_defaults == Value::Bool(false) {
        DEFAULT_ENV_EXCLUDES.iter().map(|s| s.to_string()).collect()
    } else {
        vec![]
    };
    excludes.extend(strings(policy.get("exclude")));
    if !excludes.is_empty() {
        let pats: Vec<String> = excludes.iter().map(|p| p.to_uppercase()).collect();
        out.retain(|k, _| !pats.iter().any(|p| fnmatch(&k.to_uppercase(), p)));
    }
    let only: Vec<String> = strings(policy.get("include_only")).iter().map(|p| p.to_uppercase()).collect();
    if !only.is_empty() {
        out.retain(|k, _| only.iter().any(|p| fnmatch(&k.to_uppercase(), p)));
    }
    if let Some(set) = policy.get("set").and_then(Value::as_object) {
        for (k, v) in set {
            #[cfg(windows)]
            if !v.is_null() {
                out.retain(|name, _| !name.eq_ignore_ascii_case(k));
            }
            match v {
                Value::Null => {}
                Value::String(s) => {
                    out.insert(k.clone(), s.clone());
                }
                other => {
                    // str() of a JSON value in Python: True, 1, 1.5
                    let text = match other {
                        Value::Bool(true) => "True".to_string(),
                        Value::Bool(false) => "False".to_string(),
                        Value::Number(n) if n.is_f64() => crate::pyjson::float_repr(n.as_f64().unwrap_or(0.0)),
                        o => o.to_string(),
                    };
                    out.insert(k.clone(), text);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn env() -> BTreeMap<String, String> {
        [("PATH", "/bin"), ("HOME", "/h"), ("OPENAI_API_KEY", "k"), ("GH_TOKEN", "t"), ("EDITOR", "vi")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn no_policy_inherits_everything() {
        assert_eq!(filter_env(&env(), None), env());
        assert_eq!(filter_env(&env(), Some(&json!({}))), env());
    }

    #[test]
    fn default_excludes_only_when_asked() {
        let out = filter_env(&env(), Some(&json!({"ignore_default_excludes": false})));
        assert!(!out.contains_key("OPENAI_API_KEY") && !out.contains_key("GH_TOKEN"));
        assert!(out.contains_key("EDITOR"));
    }

    #[test]
    fn core_include_only_and_set() {
        let out = filter_env(&env(), Some(&json!({"inherit": "core", "set": {"X": 1, "Y": null}})));
        assert_eq!(out.keys().cloned().collect::<Vec<_>>(), vec!["HOME", "PATH", "X"]);
        assert_eq!(out["X"], "1");
        let out = filter_env(&env(), Some(&json!({"include_only": ["p*"]})));
        assert_eq!(out.keys().cloned().collect::<Vec<_>>(), vec!["PATH"]);
    }

    #[cfg(windows)]
    #[test]
    fn core_keeps_windows_shell_variables_regardless_of_case() {
        let names = ["Path", "SystemRoot", "ComSpec", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "AppData"];
        let env = names.map(|k| (k.to_string(), "original".to_string())).into_iter().collect();
        assert_eq!(filter_env(&env, Some(&json!({"inherit": "core"}))), env);
        let policy = json!({"inherit": "core", "exclude": ["temp"], "set": {"PATH": "new"}});
        let out = filter_env(&env, Some(&policy));
        assert!(!out.contains_key("TEMP") && !out.contains_key("Path"));
        assert_eq!(out["PATH"], "new");
    }

    #[test]
    fn fnmatch_classes() {
        assert!(fnmatch("ABC", "A[B-C]C"));
        assert!(!fnmatch("ABC", "A[!B]C"));
        assert!(fnmatch("A_KEY_B", "*KEY*"));
        assert!(fnmatch("AX", "A?"));
    }
}
