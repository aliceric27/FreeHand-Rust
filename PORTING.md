# Porting notes: Python Freehand → Rust

This crate is a port of the Python [Freehand](https://github.com/microsoft/FreeHand). This file records which
Python version it follows, how the files map, what is ported, and what is not.

## The upstream reference

| What | Value |
| --- | --- |
| Python repository | `https://github.com/microsoft/FreeHand`, git remote `upstream` |
| Local branch with the Python code | **`Upstream`** (tracks `upstream/main`) |
| Ported from commit | `f0e2395f46d07c3b55b51c285fd200db9df9979c` (2026-12-16, version 0.1.5) |

The `main` branch holds only the Rust code. The `Upstream` branch holds only the Python code. Use `Upstream` to
read the original and to see what changed upstream since this port.

To find the upstream changes that are not ported yet:

1. `git fetch upstream && git branch -f Upstream upstream/main`
2. `git log --oneline f0e2395..Upstream -- src/freehand/runtime src/freehand/session.py src/freehand/cli.py src/freehand/ui.py src/freehand/connections.py src/freehand/prompt.md`
3. `git diff f0e2395 Upstream -- src/freehand/runtime`
4. Port the changes, with tests (see [AGENTS.md](AGENTS.md)).
5. Put the new commit in the table above, in the same change.

To read a Python file without a checkout: `git show Upstream:src/freehand/runtime/agent.py`.

## Compatibility

Both programs use the same files. A session that one program writes, the other can list, resume, export and
trace. Both read the same sign-in and settings in `$FREEHAND_HOME` (default `~/.freehand`).

The JSON files are byte-identical to Python's `json.dumps`. [src/pyjson.rs](src/pyjson.rs) does this:

| File | Python call | Rust function |
| --- | --- | --- |
| `transcript.json`, `.state/meta.json`, `messages.json`, `config.json` in `$FREEHAND_HOME` | `json.dumps(v, indent=1, ensure_ascii=False)` | `pyjson::write_json` |
| `session.json`, a session's `config.json`, `auth.json` | `json.dumps(v, indent=1)` | `pyjson::write_json_ascii` |
| `log/journal.jsonl` lines | `json.dumps(v, ensure_ascii=False)` | `pyjson` unicode style |

This matters for three reasons:

1. `meta.json` keeps the SHA-256 of `transcript.json`. The runtime uses it to see that the model edited the file.
2. `$FREEHAND_HOME/trace/<session>/requests.jsonl` keeps a hash of each request. `freehand trace --verify` rebuilds
   each request and compares.
3. A person can switch between the Python and the Rust program on one session.

What was checked by hand against the Python code on the `Upstream` branch (2026-12-07):

| Check | Result |
| --- | --- |
| Python `json.dumps` again on the files of a Rust session | same bytes for `transcript.json`, `meta.json`, `session.json`, `config.json` |
| `transcript_sha` in a Rust `meta.json` | equals the SHA-256 of `transcript.json` |
| Python `session.info`, `all_sessions`, `Agent.start` on a Rust session | title, turn count and items read correctly |
| `freehand sessions export` (Rust) and `session.export_markdown` (Python) | identical Markdown |
| `freehand trace --verify`, Python and Rust, on a Rust session | 2 of 2 requests rebuild exactly as sent |
| `tool_specs("root")` and `DEFAULT_CONFIG` | equal to Python (run `cargo run -q --example dump_specs`, see AGENTS.md) |

## File map

| Python (`Upstream` branch) | Rust (`main` branch) |
| --- | --- |
| `src/freehand/runtime/agent.py` | [src/runtime/agent.rs](src/runtime/agent.rs) (loop, retries, notes, transcript edits); [src/runtime/images.rs](src/runtime/images.rs); [src/runtime/pricing.rs](src/runtime/pricing.rs) |
| `src/freehand/runtime/providers.py` | [src/runtime/providers/](src/runtime/providers): `mod.rs` (trait, shared code), `responses.rs`, `chat.rs`, `anthropic.rs`, `convert.rs` (transcript conversion between APIs) |
| `src/freehand/runtime/compaction.py` | [src/runtime/compaction.rs](src/runtime/compaction.rs) |
| `src/freehand/runtime/auth.py` | [src/runtime/auth.rs](src/runtime/auth.rs) (ChatGPT sign-in, `auth.json`) |
| `src/freehand/runtime/calltrace.py` | [src/runtime/calltrace.rs](src/runtime/calltrace.rs) |
| `src/freehand/runtime/imagefiles.py` | [src/runtime/imagefiles.rs](src/runtime/imagefiles.rs) (local images kept in the session as `image-blobs/`) |
| `src/freehand/runtime/progress.py` | [src/runtime/progress.rs](src/runtime/progress.rs) |
| `src/freehand/runtime/shellenv.py` | [src/runtime/shellenv.rs](src/runtime/shellenv.rs) |
| `urllib` calls in the runtime | [src/runtime/http.rs](src/runtime/http.rs) (`ureq`, cancellable streams) |
| `json.dumps` | [src/pyjson.rs](src/pyjson.rs) |
| small helpers (atomic writes, locks, time) | [src/util.rs](src/util.rs) |
| `src/freehand/session.py`, `connections.py` | [src/session.rs](src/session.rs) |
| `src/freehand/cli.py` | [src/cli.rs](src/cli.rs) |
| `src/freehand/ui.py` (`Renderer`, `JsonEvents`, `run_headless`, the REPL) | [src/render.rs](src/render.rs), [src/repl.rs](src/repl.rs), `run_headless` in [src/cli.rs](src/cli.rs) |
| `src/freehand/tui.py` (the input between two rules, the footer, the `/` command menu, the `?` shortcuts, Ctrl-C twice to quit, the model picker) | [src/tui.rs](src/tui.rs), a smaller part of it; the input is pinned to the bottom of the terminal |
| `src/freehand/brand.py` (the logo's f in braille, the name and the slogan in the welcome) | [src/tui.rs](src/tui.rs) (`banner_rows`), in the dark palette's colours only |
| `src/freehand/prompt.md` | [src/prompt.md](src/prompt.md) (the same text) |
| `src/freehand/web/app.js`, `app.css` (the look, the sidebar, the conversation, the composer), `server.py` (project list, pin, archive) | [src/gui/](src/gui): `mod.rs` (window, sidebar, dialogs, settings), `view.rs` (conversation, composer, model menu), `md.rs` (Markdown), `theme.rs`, `icons.rs`, `store.rs` (project list), `models.rs` (model names and icons), `jobs.rs` (`login`/`models` in a child process); [src/chat.rs](src/chat.rs) (one conversation on a thread) |
| `src/freehand/modelicons.py`, `model-icons.json`, `web/assets/logo-*.svg`, `welcome-tagline.svg` | `icon_for` in [src/gui/models.rs](src/gui/models.rs); [assets/](assets) (copied) |
| `src/freehand/safepath.py` (removal that never follows a link) | `std::fs::remove_dir_all` in `freehand sessions rm` ([src/cli.rs](src/cli.rs)) already removes a link itself and follows none inside the tree; the rest of `safepath` serves undo, `gc` and the workbench, which are not ported |
| `tests/fakes.py`, `tests/fake_providers.py` | [tests/common/mod.rs](tests/common/mod.rs) (fake HTTP server) |

## What is ported

| Area | Status |
| --- | --- |
| The agent loop: one `bash` tool, status line, harness notes, `transcript.json` edits, repair of unanswered calls, cancel | ported |
| Providers: OpenAI Responses, Chat Completions (OpenRouter, DeepSeek, Kimi, Qwen, GLM, …), Anthropic Messages | ported, HTTP + SSE |
| Retries, error messages, usage-limit handling, context-full handling, compaction (opt-in, and the last-resort fallback at the edge of the window) | ported |
| Local images in the transcript (a path or a `file:` URL): copied once to the session's `image-blobs/`, the same bytes in every later request | ported |
| Anthropic prompt-cache refreshes while a command runs (`cache_keepalive_s`, `cache_keepalive_max`) | ported |
| Call trace (`$FREEHAND_HOME/trace/<session>/`) and `freehand trace` with `--request` and `--verify` | ported |
| ChatGPT sign-in, API keys (`login`, `logout`, `status`), `models`, `skills` | ported |
| Sessions: create, list, resume, continue, fork, rename, delete, Markdown export | ported |
| Headless mode `-p`, with `--json` events (schema 1) | ported |
| Interactive mode: an input box with a footer (model, context, cost), `?` for shortcuts, a model picker (`/model`, Alt-P) and the commands `/new /resume /fork /rename /status /usage /model /effort /thinking /context /export /skills /help /quit` and `!command` | ported, simpler than Python |
| Context block of the first message (environment, `AGENTS.md`/`CLAUDE.md`, skills), project trust | ported |
| Container mode (hidden `freehand run`, `$FREEHAND_SESSION`) | ported |
| Desktop interface (`freehand web` / the desktop app) | `freehand app`, a native egui window with the same look: sidebar of projects (pin, rename, archive, delete, fork), conversation with Markdown and the model's steps, composer with model and effort menu, settings (theme, thinking, sign-in). Settings keys `web_theme`, `show_thinking`, `web_projects` are shared with Python |

## What is not ported

| Python feature | Python file | Note |
| --- | --- | --- |
| The rest of the full-screen TUI: the activity line while the model works, the context bar and its animation, the `@` file menu, Esc to stop, search, rewind, copying a mouse selection | `tui.py`, `meter.py`, `inputs.py`, `style.py`, `terminal_theme.py` | `src/tui.rs` draws only the input and its footer, and only between turns |
| `@file` completion and image paths in a typed message, and the resizing of a large attached image to fit `image_max_bytes` | `inputs.py`, `attachments.py` | images still work when the model adds them to its transcript; the `image_max_bytes` setting, per connection and per model, is ported |
| Math (TeX between `$…$` and `$$…$$`) in Markdown | `web/md.js`, `web/app.css` | `freehand app` shows the formula's source as text |
| Browser interface, workbench, terminals, and in `freehand app`: Activity, attachments, the drawer (diffs, context), full-text search, the display note for images | `server.py`, `control.py`, `web/`, `daemon.py`, `workbench*.py`, `terminals.py`, `gitflow.py`, `desktop/` | the window does not show images, so a window session gets no `DISPLAY_NOTE` |
| In the model menu of `freehand app`: the other connections' models, favorites and recent models, and the connection and source beside each model | `web/app.js`, `server.py` | the menu lists the active connection's models by name |
| `freehand web`, `acp`, `mcp`, `stats`, `doctor`, `gc`, `update`, `check` | `cli.py`, `acp*.py`, `mcp.py`, `stats.py` | |
| Snapshots and `/undo` | `snapshots.py` | |
| Lifecycle hooks | `hooks.py` | |
| User slash commands (Markdown files) | `usercommands.py` | |
| Automatic session titles, next-message suggestions | `ui.py`, `suggestions.py` | the title is the first message; `/rename` sets one |
| Plan limits display | `limits.py` | |
| Model metadata (efforts per model, effort fitting), models.dev catalog sync | `modelmetadata.py`, `session.py` | `--effort` is sent as given |
| HTML export and resume replay from the journal | `export.py`, `html_preview.py` | Markdown export is ported |
| GitHub Copilot provider | `runtime/copilot.py`, `copilot_bridge.py` | |
| Vertex AI (Google sign-in) | `runtime/auth.py` | `"auth": "google"` stops with a message that names the Python Freehand |
| Responses over WebSocket | `runtime/wsclient.py` | HTTP streaming only |
| Harbor benchmark integration | `integrations/harbor.py` | |

## Known differences

1. The interactive mode draws its input with [crossterm](https://crates.io/crates/crossterm), not prompt_toolkit,
   and only between turns: while the model works the terminal is in its normal mode, and Ctrl-C stops the turn.
   It prints the same status line after each turn.
2. A reply that a service sends whole (without text deltas) is printed once at the end of the turn
   (`Renderer::finish_reply`).
3. The Rust program reports its own release in its banner and `--version`, for example `Freehand 0.1.5-r1 (Rust)`
   (see [AGENTS.md](AGENTS.md)). `meta.json` keeps `"version": "0.1.5"`, as in Python.
4. The renderer removes the 8-bit terminal controls (U+0080 to U+009F) too; the Python `ui.clean` removes only the
   7-bit ones.
5. A model request that is abandoned before the service has answered (Ctrl-C, or a prompt-cache refresh whose command
   has ended) is given up at once, but its connection closes only at the read timeout (at most 30 s for a refresh).
   Python closes the socket immediately.
