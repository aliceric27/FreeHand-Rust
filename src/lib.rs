//! Freehand: an agent harness with one ReAct loop and one bash tool. A Rust port of the Python Freehand.
#![recursion_limit = "256"]

pub mod chat;
pub mod cli;
pub mod conversation;
#[cfg(feature = "gui")]
pub mod gui;
pub mod pyjson;
pub mod render;
pub mod repl;
pub mod runtime;
pub mod session;
#[cfg(windows)]
pub mod shell;
pub mod tui;
pub mod util;
