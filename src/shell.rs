//! Keep the selected interpreter stable for the lifetime of the session, including `!` commands.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn interpreter() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let program_files = std::env::var_os("ProgramFiles").unwrap_or_else(|| r"C:\Program Files".into());
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let ps = Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
        let pwsh = Path::new(&program_files).join(r"PowerShell\7\pwsh.exe");
        let bash = Path::new(&program_files).join(r"Git\bin\bash.exe");
        // Never search the working directory for an interpreter, or launch the WSL bash stub.
        match std::env::var("FREEHAND_SHELL").unwrap_or_default().to_ascii_lowercase().as_str() {
            "powershell" => ps,
            "pwsh" => pwsh,
            "bash" => bash,
            _ if bash.is_file() => bash,
            _ if pwsh.is_file() => pwsh,
            _ => ps,
        }
    })
}

fn bash() -> bool {
    interpreter().file_name().is_some_and(|name| name == "bash.exe")
}

pub fn description() -> &'static str {
    if bash() {
        "bash -lc (Git for Windows)"
    } else {
        "PowerShell -NoProfile -NonInteractive -Command (use PowerShell syntax, not Bash)"
    }
}

pub fn command(text: &str) -> Command {
    build(interpreter(), text)
}

/// User-entered ! commands prefer native PowerShell; agent commands retain Git Bash compatibility.
pub fn interactive_command(text: &str) -> Command {
    if std::env::var_os("FREEHAND_SHELL").is_some() {
        return command(text);
    }
    let programs = std::env::var_os("ProgramFiles").unwrap_or_else(|| r"C:\Program Files".into());
    let pwsh = Path::new(&programs).join(r"PowerShell\7\pwsh.exe");
    if pwsh.is_file() {
        return build(&pwsh, text);
    }
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    build(&Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"), text)
}

fn build(path: &Path, text: &str) -> Command {
    let mut cmd = Command::new(path);
    if path.file_name().is_some_and(|name| name == "bash.exe") {
        cmd.args(["-lc", text]);
    } else {
        let script = format!(
            "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n{text}\n\
             if (!$?) {{ if ($LASTEXITCODE) {{ exit $LASTEXITCODE }}; exit 1 }}"
        );
        cmd.args(["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", &script]);
    }
    cmd
}

#[cfg(test)]
mod tests {
    #[test]
    fn bang_supports_powershell() {
        if std::env::var_os("FREEHAND_SHELL").is_none() {
            let out = super::interactive_command("Write-Output ('測試' + (1+2))").output().unwrap();
            assert!(out.status.success());
            assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "測試3");
        }
    }

    #[test]
    fn shell_preserves_output_and_failure() {
        let output = super::command("echo fh-ok; exit 7").output().unwrap();
        assert_eq!(output.status.code(), Some(7));
        assert!(String::from_utf8_lossy(&output.stdout).contains("fh-ok"));
    }
}
