//! Small helpers shared by the runtime and the interface: hashes, atomic JSON files, advisory locks, time.

use crate::pyjson;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub type Obj = Map<String, Value>;

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub fn sha_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// `round(x, n)` as Python does it for the values written to logs (half to even is close enough for display).
pub fn round(x: f64, n: i32) -> f64 {
    let p = 10f64.powi(n);
    (x * p).round() / p
}

/// A JSON number that Python would write as a float (`3.0`), not an int.
pub fn float(x: f64) -> Value {
    serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
}

pub fn read_json(path: &Path) -> io::Result<Value> {
    let text = fs::read_to_string(path)?;
    serde_json::from_str(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// `read_json(path, default)`: the default only when the file is missing.
pub fn read_json_or(path: &Path, default: Value) -> io::Result<Value> {
    match read_json(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(default),
        other => other,
    }
}

fn tmp_path(path: &Path, tag: &str) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    path.with_file_name(format!(".{name}.{}.{tag}.tmp", std::process::id()))
}

/// Write through a temporary file and rename, so a crash leaves the old file whole. Returns the bytes written.
pub fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = tmp_path(path, &uuid::Uuid::new_v4().simple().to_string()[..6]);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
    }
    fs::rename(&tmp, path)
}

/// `write_json` of the runtime: indent 1, non-ASCII kept, a trailing newline.
pub fn write_json(path: &Path, data: &Value) -> io::Result<Vec<u8>> {
    let raw = (pyjson::to_string(data, pyjson::FILE) + "\n").into_bytes();
    write_atomic(path, &raw)?;
    Ok(raw)
}

/// Python's `json.dumps(data, indent=1) + "\n"` (ASCII escapes), as session.json and auth.json are written.
pub fn write_json_ascii(path: &Path, data: &Value) -> io::Result<()> {
    write_atomic(path, (pyjson::to_string(data, pyjson::FILE_ASCII) + "\n").as_bytes())
}

pub fn append_line(path: &Path, line: &str) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())?;
    f.write_all(b"\n")
}

/// An exclusive lock held until dropped.
pub struct FileLock {
    file: File,
}

impl FileLock {
    fn open(path: &Path) -> io::Result<File> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        OpenOptions::new().create(true).append(true).read(true).open(path)
    }

    /// Wait for the lock.
    pub fn exclusive(path: &Path) -> io::Result<FileLock> {
        let file = Self::open(path)?;
        #[cfg(unix)]
        flock(&file, libc::LOCK_EX)?;
        #[cfg(windows)]
        file.lock()?;
        Ok(FileLock { file })
    }

    /// The lock now, or None when another process holds it.
    pub fn try_exclusive(path: &Path) -> io::Result<Option<FileLock>> {
        let file = Self::open(path)?;
        #[cfg(windows)]
        match file.try_lock() {
            Ok(()) => Ok(Some(FileLock { file })),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(e)) => Err(e),
        }
        #[cfg(unix)]
        match flock(&file, libc::LOCK_EX | libc::LOCK_NB) {
            Ok(()) => Ok(Some(FileLock { file })),
            Err(e) if e.raw_os_error() == Some(libc::EWOULDBLOCK) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        let _ = flock(&self.file, libc::LOCK_UN);
        #[cfg(windows)]
        let _ = self.file.unlock();
    }
}

#[cfg(unix)]
fn flock(file: &File, op: libc::c_int) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: flock on a file descriptor this File owns.
    let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub fn strftime_local(fmt: &str) -> String {
    chrono::Local::now().format(fmt).to_string()
}

pub fn strftime_utc(fmt: &str) -> String {
    chrono::Utc::now().format(fmt).to_string()
}

/// Respect HOME when set, including in Git Bash; otherwise use the Windows user profile.
pub fn home_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    #[cfg(windows)]
    let home = home.filter(|p| !p.as_os_str().is_empty()).or_else(std::env::home_dir);
    home.unwrap_or_else(|| PathBuf::from(std::path::MAIN_SEPARATOR_STR))
}

/// Look up a program on PATH, like `shutil.which`.
#[cfg(windows)]
pub fn which(name: &str) -> Option<PathBuf> {
    let extensions =
        std::env::var("PATHEXT").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| ".COM;.EXE;.BAT;.CMD".into());
    let extensions = extensions.split(';').filter(|ext| ext.starts_with('.') && !ext.contains(['/', '\\', ':']));
    let lower = name.to_ascii_lowercase();
    let explicit = lower.ends_with(".exe") || extensions.clone().any(|ext| lower.ends_with(&ext.to_ascii_lowercase()));
    let find = |path: PathBuf| {
        if explicit {
            return path.is_file().then_some(path);
        }
        extensions.clone().map(|ext| path.with_added_extension(&ext[1..])).find(|p| p.is_file())
    };
    if Path::new(name).components().count() > 1 {
        return find(PathBuf::from(name));
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(name)).find_map(find)
}

#[cfg(unix)]
pub fn which(name: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let p = dir.join(name);
        if let Ok(meta) = fs::metadata(&p) {
            if meta.is_file() && meta.permissions().mode() & 0o111 != 0 {
                return Some(p);
            }
        }
    }
    None
}

/// Truncate a string to at most `n` characters (not bytes).
pub fn clip(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Shorthand for building a JSON object from pairs in order.
#[macro_export]
macro_rules! obj {
    ($($k:expr => $v:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut m = serde_json::Map::new();
        $( m.insert(($k).to_string(), serde_json::Value::from($v)); )*
        serde_json::Value::Object(m)
    }};
}

/// `d.get(k)` as a string slice, "" when absent or not a string.
pub fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

/// Python truthiness of a JSON value.
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_matches_known_digest() {
        assert_eq!(sha_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn write_json_is_python_layout() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.json");
        let raw = write_json(&p, &serde_json::json!({"a": "é", "b": [1]})).unwrap();
        assert_eq!(String::from_utf8(raw).unwrap(), "{\n \"a\": \"é\",\n \"b\": [\n  1\n ]\n}\n");
    }

    #[cfg(windows)]
    #[test]
    fn which_resolves_an_explicit_program_with_or_without_exe() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("test-tool.exe");
        fs::write(&exe, []).unwrap();
        for name in ["test-tool", "test-tool.exe"] {
            let found = which(dir.path().join(name).to_str().unwrap()).unwrap();
            assert_eq!(found.canonicalize().unwrap(), exe.canonicalize().unwrap());
        }
    }

    #[test]
    fn try_lock_reports_a_held_lock() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("l.lock");
        let first = FileLock::try_exclusive(&p).unwrap();
        assert!(first.is_some());
        // A second open in this process is refused while held.
        assert!(FileLock::try_exclusive(&p).unwrap().is_none());
        drop(first);
        assert!(FileLock::try_exclusive(&p).unwrap().is_some());
    }
}
