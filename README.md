# Freehand (Rust)

A Rust port of [Freehand](https://github.com/microsoft/FreeHand), an agent harness that leaves the decisions to the
model. The model gets a short system prompt, one `bash` tool, and control over its own context: it can read and edit
its own transcript (`transcript.json`) between turns.

This port is one program and needs no Python. It follows the Python version 0.1.4 and uses the same files, so the
Python and the Rust program can open each other's sessions. [PORTING.md](PORTING.md) lists what is ported and what is
not.

> **Freehand has no sandbox.** The model's commands run with your permissions and nothing asks first. Use a
> container or a VM for code you do not trust.

## Install

**Windows x64:** [Download the native CLI](https://github.com/aliceric27/FreeHand-Rust/releases/latest)
([Windows instructions](WINDOWS.md)). The Windows build shares the Unix terminal interface and excludes the GUI.

On a Mac with Apple Silicon (macOS 13 or newer), with [Homebrew](https://brew.sh):

```bash
brew tap shchahrykovich/apps && brew trust shchahrykovich/apps && brew install --cask freehand-rust
```

Homebrew loads casks only from taps you trust, so the tap is added and trusted once. This installs
`Freehand Rust.app` (the window) and the `freehand` command; `brew upgrade` updates it. The app is signed and notarized. Or
download the disk image from the [releases](https://github.com/shchahrykovich/FreeHand-Rust/releases).

## Build

You need Rust 1.95 or newer. For the Windows CLI, use `--no-default-features`.

```bash
cargo build --release            # the program is target/release/freehand
cargo install --path .           # or install it into ~/.cargo/bin
cargo build --release --no-default-features   # without the window (no egui), for a server or a container
```

## Sign in

```bash
freehand login                   # ChatGPT plan, through the browser
freehand login openai            # or save an API key: openai, anthropic, openrouter, deepseek, gemini, ...
freehand status                  # what is signed in
```

An API key in the environment also works, for example `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.
These two are sent only to OpenAI's and Anthropic's own addresses. With an `--api-base` of your own (a gateway, a
proxy, a local server) no key is sent unless `--api-key-env` (or `api_key_env` in `config.json`) names one.

## Use

```bash
freehand                                     # interactive session in the current directory
freehand -p "fix the failing test"           # one task without the interactive UI; the summary goes to stdout
freehand -p "fix the failing test" --json    # the same, with one JSON event per line
freehand -c                                  # continue the latest session in this directory
freehand --resume ID                         # resume a session by ID; --fork continues in a copy
freehand --provider anthropic --model claude-opus-5-5
freehand --provider openai-chat --api-base https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --model MODEL
freehand sessions                            # list, export or delete sessions
freehand trace                               # what each model call sent and got back
freehand app                                 # the window: projects, conversations, the model's work
freehand -c app                              # the window, on the latest session in this directory
```

In the interactive mode, `/help` lists the commands. `!command` runs a command yourself and shares its output with
the model. Ctrl-C stops a turn, Ctrl-D leaves.

`freehand app` is a native window (egui), drawn after the Python Freehand's browser interface: the same sidebar of
projects, the same conversation view and the same composer. It reads and writes the same files as the Python
version, so both list the same conversations, and both use the `web_theme`, `show_thinking` and `web_projects`
settings in `config.json`. ⌘N starts a conversation, ⌘K searches the titles.

## Files

Everything lives in `$FREEHAND_HOME` (default `~/.freehand`), a directory only you can open (mode 0700):

| Path | What |
| --- | --- |
| `sessions/<id>/transcript.json` | what the model sees; the model may edit it |
| `sessions/<id>/log/` | `journal.jsonl` (every call, command and note), full command outputs, `result.md` |
| `sessions/<id>/.state/meta.json` | counters, tokens, cost |
| `trace/<id>/` | every request as sent, for `freehand trace` |
| `auth.json` | the sign-in and saved API keys (mode 0600) |
| `config.json` | your settings |

## Development

See [AGENTS.md](AGENTS.md) for the commands and the rules. The tests never call a real model API: they use a fake
server on 127.0.0.1.

The Python original is on the `Upstream` branch of this repository. [PORTING.md](PORTING.md) names the commit this
port follows.

## The macOS app

`scripts/build-app.sh` builds `build/Freehand Rust.app` (ad-hoc signed: it runs on this Mac). Opened from Finder,
the program in it opens the window; in a terminal, `Freehand Rust.app/Contents/MacOS/freehand` is the usual command.
Its bundle id is `io.github.shchahrykovich.freehand-rust`, not the Python desktop app's.

A release to GitHub (Apple Silicon only, macOS 13 or newer):

1. Commit and push every change: the release tag names the commit the app was built from.
2. Give the notary credentials: copy `scripts/notarize.env.example` to `.env.notarize` (ignored by git) and fill it
   in, or set `FH_NOTARIZE_ENV` to such a file. A "Developer ID Application" identity must be in the keychain.
3. Run `scripts/publish.sh`. It builds the app signed with Developer ID and the hardened runtime, puts it in
   `dist/freehand-rust-<version>.dmg`, has Apple notarize it, staples the ticket, creates the release `v<version>`
   with `gh`, uploads the image and checks its size. Last, `scripts/update-tap.sh` writes the new version and sha256
   into `Casks/freehand-rust.rb` of [shchahrykovich/homebrew-apps](https://github.com/shchahrykovich/homebrew-apps)
   (from `packaging/homebrew/freehand-rust.rb`) and pushes it.

`scripts/release.sh [--notarize]` makes the disk image without publishing it. The version is not bumped by these
scripts: it follows the upstream version (see AGENTS.md).

## License

MIT, as the original. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
