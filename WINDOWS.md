# Freehand CLI for Windows x64

Extract the release ZIP. Open Windows Terminal in a trusted project and run the executable by path:

```powershell
& 'C:\Tools\Freehand\freehand.exe' --version
& 'C:\Tools\Freehand\freehand.exe' login openai
& 'C:\Tools\Freehand\freehand.exe'
```

The CLI uses the same terminal renderer, composer, model picker and session format as on Unix. It is not a sandbox:
commands execute with your Windows account's rights. No WSL, Docker or Node runtime is required.
Use a standard (non-elevated) terminal. Modern Windows Terminal is recommended; key combinations, multiline paste,
IME and glyph widths depend on the terminal. For multiline input try Alt+Enter.

The single tool keeps its `bash` API name. It prefers Git for Windows in `%ProgramFiles%\Git`, then PowerShell 7
in `%ProgramFiles%\PowerShell\7`, then built-in Windows PowerShell. Set `$env:FREEHAND_SHELL` to `bash`, `pwsh`
or `powershell` before launch to select one explicitly. Git Bash gives the closest match to Unix examples.
For user commands, `!Get-Location` runs PowerShell 7 (or Windows PowerShell) and shares the result with the model.
`!!Get-Location` runs without sharing or saving in Freehand input history. Both show output in the terminal.
An explicit `FREEHAND_SHELL` overrides both user and agent commands. Each command runs in a fresh process.
`/context` uses Notepad by default; `EDITOR` or `VISUAL` can name an editor executable without arguments.

Sessions, history and credentials normally live in `%USERPROFILE%\.freehand`. Credentials use the shared JSON
format protected by Windows file permissions, not encryption. If overriding `FREEHAND_HOME`, use a dedicated,
absolute, local NTFS directory under your own account, without junctions or symlinks. Never select a shared folder.

Build from source with Rust 1.95 MSVC and Visual Studio C++ Build Tools:

```powershell
cargo build --locked --release --no-default-features --bin freehand
```
