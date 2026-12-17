//! The live bottom of the interactive screen, kept simple: the input between two rules, then either a footer (the
//! model, the context and the cost) or the shortcuts (`?`). It is drawn in place below what the agent printed; while
//! the model works the terminal is back in its normal mode and the output scrolls as before. Also the arrow-key
//! picker that `/model` and Alt-P open.
//!
//! The editing rules (`Input`, `Picker`) and the drawing (`input_frame`, `picker_frame`) are pure, so the tests run
//! without a terminal; `Screen` is the only part that talks to one.

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::{cursor, queue, terminal};
use std::io::{self, Write};
use std::time::{Duration, Instant};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// The keys `?` lists. Only what this port does: the Python list has keys for features that are not ported.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("/", "commands"),
    ("tab", "complete a command"),
    ("!", "shell command"),
    ("enter", "send"),
    ("alt+enter", "new line"),
    ("↑ ↓", "history"),
    ("alt+p", "switch model"),
    ("ctrl+a ctrl+e", "line start / end"),
    ("ctrl+u", "delete to line start"),
    ("ctrl+k", "delete to line end"),
    ("ctrl+w", "delete a word"),
    ("ctrl+l", "redraw"),
    ("ctrl+c", "stop the model, clear the input"),
    ("ctrl+c ctrl+c", "quit"),
    ("ctrl+d", "quit"),
];
const PLACEHOLDER: &str = "Ask anything · / commands · ! shell command";
const AGAIN: &str = "Press Ctrl-C again to quit";
const AGAIN_FOR: Duration = Duration::from_millis(1500);
const PICKER_ROWS: usize = 10;
const MENU_ROWS: usize = 8;
/// Commands that are nothing without what follows them: Enter in the menu writes them and waits for the rest.
const NEEDS_ARG: &[&str] = &["/rename"];

#[derive(Debug, Clone, PartialEq)]
pub enum Key {
    Char(char),
    Enter,
    NewLine,
    Backspace,
    Delete,
    Left,
    Right,
    Home,
    End,
    Up,
    Down,
    WordBack,
    ToStart,
    ToEnd,
    Esc,
    CtrlC,
    CtrlD,
    Redraw,
    Model,
    Paste(String),
    Tab,
}

/// A terminal event as one of the keys above; None for what the input does not use.
pub fn key_of(ev: &Event) -> Option<Key> {
    let k: &KeyEvent = match ev {
        Event::Key(k) if k.kind != KeyEventKind::Release => k,
        Event::Paste(s) => return Some(Key::Paste(s.replace("\r\n", "\n").replace('\r', "\n"))),
        Event::Resize(..) => return Some(Key::Redraw),
        _ => return None,
    };
    let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
    let alt = k.modifiers.contains(KeyModifiers::ALT);
    Some(match k.code {
        KeyCode::Char(c) if ctrl => match c {
            'c' => Key::CtrlC,
            'd' => Key::CtrlD,
            'a' => Key::Home,
            'e' => Key::End,
            'b' => Key::Left,
            'f' => Key::Right,
            'p' => Key::Up,
            'n' => Key::Down,
            'h' => Key::Backspace,
            'w' => Key::WordBack,
            'u' => Key::ToStart,
            'k' => Key::ToEnd,
            'l' => Key::Redraw,
            'j' => Key::NewLine,
            _ => return None,
        },
        KeyCode::Char('p') if alt => Key::Model,
        KeyCode::Char(c) => Key::Char(c),
        KeyCode::Enter if alt || k.modifiers.contains(KeyModifiers::SHIFT) => Key::NewLine,
        KeyCode::Enter => Key::Enter,
        KeyCode::Backspace if alt => Key::WordBack,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Delete => Key::Delete,
        KeyCode::Left => Key::Left,
        KeyCode::Right => Key::Right,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::Up => Key::Up,
        KeyCode::Down => Key::Down,
        KeyCode::Esc => Key::Esc,
        KeyCode::Tab => Key::Tab,
        _ => return None,
    })
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Edit,
    Submit(String),
    Quit,
    Model,
}

/// The text being written, its history and the state of the keys that act twice (Ctrl-C) or toggle (`?`).
pub struct Input {
    pub text: String,
    /// The cursor, as a byte offset into `text`.
    pub at: usize,
    /// The shortcut list is shown in place of the footer.
    pub help: bool,
    pub history: Vec<String>,
    hist: Option<usize>,
    draft: String,
    last_ctrl_c: Option<Instant>,
    flash: Option<(String, Instant)>,
    /// The slash commands the menu offers: (name, what it does).
    pub commands: Vec<(String, String)>,
    /// The marked row of the menu.
    pub menu_at: usize,
    /// Esc closed the menu; typing opens it again.
    menu_closed: bool,
}

impl Input {
    pub fn new(history: Vec<String>) -> Input {
        Input {
            text: String::new(),
            at: 0,
            help: false,
            history,
            hist: None,
            draft: String::new(),
            last_ctrl_c: None,
            flash: None,
            commands: vec![],
            menu_at: 0,
            menu_closed: false,
        }
    }

    pub fn with_commands(mut self, commands: &[(&str, &str)]) -> Input {
        self.commands = commands.iter().map(|(c, about)| (c.to_string(), about.to_string())).collect();
        self
    }

    /// The commands that match what is typed before the cursor, as indexes into `commands`: those that start with
    /// it, then those that have it inside (tui.py's _suggest).
    pub fn menu(&self) -> Vec<usize> {
        let before = &self.text[..self.at];
        if !before.starts_with('/') || before.contains(char::is_whitespace) {
            return vec![];
        }
        let starts: Vec<usize> = (0..self.commands.len()).filter(|&i| self.commands[i].0.starts_with(before)).collect();
        let inside = (0..self.commands.len())
            .filter(|&i| before.len() > 1 && self.commands[i].0[1..].contains(&before[1..]) && !starts.contains(&i));
        starts.iter().copied().chain(inside).collect()
    }

    pub fn menu_visible(&self) -> bool {
        !self.menu_closed && !self.menu().is_empty()
    }

    /// The marked command in place of what was typed before the cursor.
    fn accept_menu(&mut self) -> String {
        let menu = self.menu();
        let command = self.commands[menu[self.menu_at.min(menu.len() - 1)]].0.clone();
        self.text = command.clone() + &self.text[self.at..];
        self.at = command.len();
        self.menu_closed = true;
        command
    }

    /// A short note in the footer, in place of the hint, until *until*.
    pub fn flash_text(&self, now: Instant) -> Option<&str> {
        self.flash.as_ref().filter(|(_, until)| now < *until).map(|(t, _)| t.as_str())
    }

    /// How long until the screen must change without a key: the flash goes away.
    pub fn next_wake(&self, now: Instant) -> Option<Duration> {
        self.flash.as_ref().filter(|(_, until)| now < *until).map(|(_, until)| *until - now)
    }

    fn set(&mut self, text: String) {
        self.at = text.len();
        self.text = text;
    }

    fn prev_char(&self) -> usize {
        self.text[..self.at].char_indices().next_back().map(|(i, _)| i).unwrap_or(0)
    }

    fn next_char(&self) -> usize {
        self.text[self.at..].chars().next().map(|c| self.at + c.len_utf8()).unwrap_or(self.at)
    }

    fn line_start(&self) -> usize {
        self.text[..self.at].rfind('\n').map(|i| i + 1).unwrap_or(0)
    }

    fn line_end(&self) -> usize {
        self.text[self.at..].find('\n').map(|i| self.at + i).unwrap_or(self.text.len())
    }

    /// Up and Down move between the lines of a message of several lines; past its first or last line they go
    /// through the history.
    fn vertical(&mut self, up: bool) -> bool {
        let start = self.line_start();
        let column = self.text[start..self.at].chars().count();
        let target = if up {
            if start == 0 {
                return false;
            }
            self.text[..start - 1].rfind('\n').map(|i| i + 1).unwrap_or(0)
        } else {
            let end = self.line_end();
            if end == self.text.len() {
                return false;
            }
            end + 1
        };
        let line_end = self.text[target..].find('\n').map(|i| target + i).unwrap_or(self.text.len());
        self.at = self.text[target..line_end].char_indices().nth(column).map(|(i, _)| target + i).unwrap_or(line_end);
        true
    }

    fn history_step(&mut self, back: bool) {
        match (self.hist, back) {
            (None, true) if !self.history.is_empty() => {
                self.draft = std::mem::take(&mut self.text);
                self.hist = Some(self.history.len() - 1);
            }
            (Some(i), true) if i > 0 => self.hist = Some(i - 1),
            (Some(i), false) if i + 1 < self.history.len() => self.hist = Some(i + 1),
            (Some(_), false) => {
                self.hist = None;
                let draft = std::mem::take(&mut self.draft);
                self.set(draft);
                return;
            }
            _ => return,
        }
        let entry = self.history[self.hist.unwrap()].clone();
        self.set(entry);
    }

    pub fn handle(&mut self, key: Key, now: Instant) -> Outcome {
        if self.menu_visible() {
            let rows = self.menu().len();
            match key {
                Key::Up => {
                    self.menu_at = (self.menu_at + rows - 1) % rows;
                    return Outcome::Edit;
                }
                Key::Down => {
                    self.menu_at = (self.menu_at + 1) % rows;
                    return Outcome::Edit;
                }
                Key::Esc => {
                    self.menu_closed = true;
                    return Outcome::Edit;
                }
                Key::Tab => {
                    self.accept_menu();
                    return Outcome::Edit;
                }
                Key::Enter => {
                    let command = self.accept_menu();
                    if NEEDS_ARG.contains(&command.as_str()) {
                        self.insert(" ");
                        return Outcome::Edit;
                    }
                }
                _ => {}
            }
        }
        let before = self.text.clone();
        let outcome = self.edit(key, now);
        if self.text != before {
            self.menu_at = 0;
            self.menu_closed = false;
        }
        outcome
    }

    fn edit(&mut self, key: Key, now: Instant) -> Outcome {
        if key == Key::Char('?') && self.text.is_empty() {
            self.help = !self.help;
            return Outcome::Edit;
        }
        if self.help && matches!(key, Key::Esc | Key::CtrlC) {
            self.help = false;
            return Outcome::Edit;
        }
        if key != Key::Redraw {
            self.help = false;
        }
        if key != Key::CtrlC {
            self.flash = None;
        }
        match key {
            Key::CtrlC => {
                if !self.text.is_empty() {
                    self.text.clear();
                    self.at = 0;
                    self.hist = None;
                } else if self.last_ctrl_c.is_some_and(|t| now.duration_since(t) < AGAIN_FOR) {
                    return Outcome::Quit;
                } else {
                    self.last_ctrl_c = Some(now);
                    self.flash = Some((AGAIN.into(), now + AGAIN_FOR));
                }
            }
            Key::CtrlD if self.text.is_empty() => return Outcome::Quit,
            Key::CtrlD | Key::Delete => {
                let next = self.next_char();
                self.text.replace_range(self.at..next, "");
            }
            Key::Model => return Outcome::Model,
            Key::Enter => {
                let text = std::mem::take(&mut self.text);
                self.at = 0;
                self.hist = None;
                self.draft.clear();
                if text.trim().is_empty() {
                    return Outcome::Edit;
                }
                if !text.trim_start().starts_with("!!") && self.history.last() != Some(&text) {
                    self.history.push(text.clone());
                }
                return Outcome::Submit(text);
            }
            Key::NewLine => self.insert("\n"),
            Key::Char(c) => self.insert(c.encode_utf8(&mut [0; 4])),
            Key::Paste(s) => self.insert(&s),
            Key::Backspace => {
                let prev = self.prev_char();
                self.text.replace_range(prev..self.at, "");
                self.at = prev;
            }
            Key::WordBack => {
                let head = &self.text[..self.at];
                let kept = head.trim_end_matches(|c: char| c.is_whitespace());
                let start = kept.rfind(char::is_whitespace).map(|i| i + 1).unwrap_or(0);
                self.text.replace_range(start..self.at, "");
                self.at = start;
            }
            Key::ToStart => {
                let start = self.line_start();
                self.text.replace_range(start..self.at, "");
                self.at = start;
            }
            Key::ToEnd => {
                let end = self.line_end();
                self.text.replace_range(self.at..end, "");
            }
            Key::Left => self.at = self.prev_char(),
            Key::Right => self.at = self.next_char(),
            Key::Home => self.at = self.line_start(),
            Key::End => self.at = self.line_end(),
            Key::Up => {
                if !self.vertical(true) {
                    self.history_step(true);
                }
            }
            Key::Down => {
                if !self.vertical(false) {
                    self.history_step(false);
                }
            }
            Key::Esc | Key::Redraw | Key::Tab => {}
        }
        Outcome::Edit
    }

    fn insert(&mut self, s: &str) {
        self.text.insert_str(self.at, s);
        self.at += s.len();
    }
}

/// What to draw: one string per terminal row (with colours), and where the cursor goes (row, column).
#[derive(Debug, PartialEq)]
pub struct Frame {
    pub rows: Vec<String>,
    pub cursor: (usize, usize),
}

/// The footer's text: the model (and its effort) on the left; the context used and the cost on the right.
pub struct Footer {
    pub model: String,
    pub right: String,
}

fn paint(code: &str, text: &str) -> String {
    if text.is_empty() {
        String::new()
    } else {
        format!("\x1b[{code}m{text}\x1b[0m")
    }
}

fn width_of(s: &str) -> usize {
    UnicodeWidthStr::width(s)
}

fn cell(c: char) -> (char, usize) {
    if c.is_control() {
        (' ', 1)
    } else {
        (c, c.width().unwrap_or(0))
    }
}

/// *s* cut to at most *width* cells, with "…" when something was cut.
fn fit(s: &str, width: usize) -> String {
    if width_of(s) <= width {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in s.chars() {
        let w = cell(c).1;
        if used + w + 1 > width {
            break;
        }
        out.push(c);
        used += w;
    }
    if width > 0 {
        out.push('…');
    }
    out
}

/// The text broken into rows of *room* cells, and the row and column of byte offset *at*.
fn wrap(text: &str, at: usize, room: usize) -> (Vec<String>, (usize, usize)) {
    let mut rows = vec![String::new()];
    let mut col = 0;
    let mut cursor = None;
    for (i, c) in text.char_indices() {
        if c == '\n' {
            if i == at {
                cursor = Some((rows.len() - 1, col));
            }
            rows.push(String::new());
            col = 0;
            continue;
        }
        let (shown, w) = cell(c);
        if col > 0 && col + w > room {
            rows.push(String::new());
            col = 0;
        }
        if i == at {
            cursor = Some((rows.len() - 1, col));
        }
        rows.last_mut().unwrap().push(shown);
        col += w;
    }
    let cursor = cursor.unwrap_or_else(|| {
        if col >= room {
            rows.push(String::new());
            (rows.len() - 1, 0)
        } else {
            (rows.len() - 1, col)
        }
    });
    (rows, cursor)
}

fn footer_row(footer: &Footer, hint: &str, flash: bool, width: usize) -> String {
    let model = format!("  {}", footer.model);
    let right = if footer.right.is_empty() { String::new() } else { format!("{}  ", footer.right) };
    let gap = "   ";
    for (with_right, with_hint) in [(true, true), (false, true), (false, false)] {
        let r = if with_right { right.as_str() } else { "" };
        let used = width_of(&model) + if with_hint { width_of(gap) + width_of(hint) } else { 0 } + width_of(r);
        if used < width {
            let mut out = paint("2", &model);
            if with_hint {
                out += gap;
                out += &if flash { paint("33", hint) } else { paint("2", hint) };
            }
            out += &" ".repeat(width - used - 1);
            return out + &paint("2", r);
        }
    }
    if flash {
        return paint("33", &fit(&format!("  {hint}"), width.saturating_sub(1)));
    }
    paint("2", &fit(&model, width.saturating_sub(1)))
}

/// The shortcuts in as many columns as fit, filled down the columns so related keys stay together.
fn help_rows(width: usize) -> Vec<String> {
    let key_w = SHORTCUTS.iter().map(|(k, _)| width_of(k)).max().unwrap_or(0) + 1;
    let what_w = SHORTCUTS.iter().map(|(_, w)| width_of(w)).max().unwrap_or(0) + 1;
    let cols = (width.saturating_sub(1) / (2 + key_w + what_w)).clamp(1, 3);
    let rows = SHORTCUTS.len().div_ceil(cols);
    (0..rows)
        .map(|r| {
            let mut line = String::new();
            for c in 0..cols {
                if let Some((key, what)) = SHORTCUTS.get(c * rows + r) {
                    line += &format!("  {}", paint("1", &format!("{key:<key_w$}", key_w = key_w)));
                    line += &paint("2", &format!("{what:<what_w$}", what_w = what_w));
                }
            }
            line
        })
        .collect()
}

/// The commands that match what is typed, the one Enter takes marked; MENU_ROWS at most, scrolled to the mark.
fn menu_rows(input: &Input, width: usize) -> Vec<String> {
    let menu = input.menu();
    let at = input.menu_at.min(menu.len().saturating_sub(1));
    let label_w = menu.iter().map(|&i| width_of(&input.commands[i].0)).max().unwrap_or(0).min(40) + 3;
    let start = at.saturating_sub(MENU_ROWS / 2).min(menu.len().saturating_sub(MENU_ROWS));
    let mut rows: Vec<String> = menu
        .iter()
        .enumerate()
        .skip(start)
        .take(MENU_ROWS)
        .map(|(row, &i)| {
            let (name, about) = &input.commands[i];
            let label = format!("{name:<label_w$}");
            let about = if width >= label_w + 16 { fit(about, width - label_w - 4) } else { String::new() };
            if row == at {
                paint("36;1", " ❯ ") + &paint("36;1", &label) + &paint("2", &about)
            } else {
                "   ".to_string() + &label + &paint("2", &about)
            }
        })
        .collect();
    if menu.len() > MENU_ROWS {
        rows.push(paint("2", &format!("   {} of {} · ↑↓ for more", at + 1, menu.len())));
    }
    rows
}

pub fn input_frame(input: &Input, width: usize, footer: &Footer, now: Instant) -> Frame {
    let width = width.max(10);
    let mark = if input.text.starts_with("!!") { 2 } else { usize::from(input.text.starts_with('!')) };
    let rule = paint(if mark > 0 { "35" } else { "2" }, &"─".repeat(width));
    let mut rows = vec![rule.clone()];
    let indent = (mark + 1).max(2);
    let (lines, (crow, ccol)) = wrap(&input.text[mark..], input.at.saturating_sub(mark), width - indent - 1);
    let prompt = if mark > 0 { paint("35;1", &format!("{} ", &input.text[..mark])) } else { paint("36;1", "› ") };
    if input.text.is_empty() {
        rows.push(prompt.clone() + &paint("2", &fit(PLACEHOLDER, width - 3)));
    } else {
        for (i, line) in lines.iter().enumerate() {
            rows.push(if i == 0 { prompt.clone() } else { " ".repeat(indent) } + line);
        }
    }
    let cursor = if input.at < mark { (1, input.at) } else { (1 + crow, indent + ccol) };
    rows.push(rule);
    if input.menu_visible() {
        rows.extend(menu_rows(input, width));
    } else if mark > 0 {
        let hint = if mark == 2 { "!! local only · not shared" } else { "! shell · output shared · !! local only" };
        rows.push(paint("35", &fit(hint, width - 1)));
    } else if input.help {
        rows.extend(help_rows(width));
    } else {
        let (hint, flash) = match input.flash_text(now) {
            Some(f) => (f, true),
            None => ("? for shortcuts", false),
        };
        rows.push(footer_row(footer, hint, flash, width));
    }
    Frame { rows, cursor }
}

#[derive(Debug, PartialEq)]
pub enum Pick {
    Edit,
    Chosen(String),
    Cancel,
}

/// A list to choose one from with the arrow keys. Typing filters it; Enter on a filter that matches nothing takes
/// the typed text, so a model the list does not know can still be named.
pub struct Picker {
    pub title: String,
    /// (value, description)
    pub items: Vec<(String, String)>,
    pub current: String,
    pub filter: String,
    /// The marked row, as an index into `visible()`.
    pub at: usize,
}

impl Picker {
    pub fn new(title: &str, items: Vec<(String, String)>, current: &str) -> Picker {
        let at = items.iter().position(|(v, _)| v == current).unwrap_or(0);
        Picker { title: title.into(), items, current: current.into(), filter: String::new(), at }
    }

    pub fn visible(&self) -> Vec<usize> {
        let f = self.filter.to_lowercase();
        (0..self.items.len())
            .filter(|&i| {
                let (v, d) = &self.items[i];
                f.is_empty() || v.to_lowercase().contains(&f) || d.to_lowercase().contains(&f)
            })
            .collect()
    }

    pub fn handle(&mut self, key: Key) -> Pick {
        let shown = self.visible();
        match key {
            Key::Esc | Key::CtrlC | Key::CtrlD | Key::Model => return Pick::Cancel,
            Key::Enter => {
                return match shown.get(self.at) {
                    Some(&i) => Pick::Chosen(self.items[i].0.clone()),
                    None if !self.filter.trim().is_empty() => Pick::Chosen(self.filter.trim().to_string()),
                    None => Pick::Edit,
                };
            }
            Key::Up => self.at = self.at.saturating_sub(1),
            Key::Down => self.at = (self.at + 1).min(shown.len().saturating_sub(1)),
            Key::Char(c) => {
                self.filter.push(c);
                self.at = 0;
            }
            Key::Paste(s) => {
                self.filter.push_str(s.trim());
                self.at = 0;
            }
            Key::Backspace => {
                self.filter.pop();
                self.at = 0;
            }
            Key::ToStart | Key::WordBack => {
                self.filter.clear();
                self.at = 0;
            }
            _ => {}
        }
        Pick::Edit
    }
}

pub fn picker_frame(p: &Picker, width: usize) -> Frame {
    let width = width.max(10);
    let mut rows = vec![paint("2", &"─".repeat(width))];
    let head = format!("  {}", p.title);
    let typed = if p.filter.is_empty() { String::new() } else { format!("  {}", p.filter) };
    let hint = if p.filter.is_empty() { "  type to filter" } else { "" };
    let title_row = paint("1", &head) + &typed + &paint("2", hint);
    let cursor = (1, (width_of(&head) + width_of(&typed)).min(width - 1));
    rows.push(title_row);
    let shown = p.visible();
    let start = p.at.saturating_sub(PICKER_ROWS / 2).min(shown.len().saturating_sub(PICKER_ROWS));
    let label_w = shown.iter().map(|&i| width_of(&p.items[i].0)).max().unwrap_or(0).min(40) + 3;
    for (row, &i) in shown.iter().enumerate().skip(start).take(PICKER_ROWS) {
        let (value, about) = &p.items[i];
        let marked = row == p.at;
        let now = if *value == p.current { "✓ " } else { "  " };
        let label = format!("{now}{:<label_w$}", fit(value, label_w - 1), label_w = label_w);
        let room = width.saturating_sub(label_w + 6);
        let about = if about != value && room >= 12 { fit(about, room) } else { String::new() };
        rows.push(if marked {
            paint("36;1", " ❯ ") + &paint("36", &label) + &paint("2", &about)
        } else {
            "   ".to_string() + &label + &paint("2", &about)
        });
    }
    if shown.is_empty() {
        let none = if p.filter.trim().is_empty() {
            "  nothing to choose".to_string()
        } else {
            format!("  no match · enter uses \"{}\"", p.filter.trim())
        };
        rows.push(paint("2", &fit(&none, width - 1)));
    } else if shown.len() > PICKER_ROWS {
        rows.push(paint("2", &format!("   {} of {} · ↑↓ for more", p.at + 1, shown.len())));
    }
    rows.push(paint("2", "  enter choose · esc cancel"));
    Frame { rows, cursor }
}

/// The input history in the file rustyline wrote before: "#V2", then one entry a line with "\" and line breaks
/// escaped. A file without the header has one entry a line.
pub fn load_history(text: &str) -> Vec<String> {
    let mut lines = text.lines();
    let escaped = text.starts_with("#V2");
    if escaped {
        lines.next();
    }
    lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            if !escaped {
                return l.to_string();
            }
            let mut out = String::new();
            let mut chars = l.chars();
            while let Some(c) = chars.next() {
                match (c, chars.clone().next()) {
                    ('\\', Some('n')) => {
                        out.push('\n');
                        chars.next();
                    }
                    ('\\', Some('\\')) => {
                        out.push('\\');
                        chars.next();
                    }
                    _ => out.push(c),
                }
            }
            out
        })
        .collect()
}

/// The last *keep* entries in the format `load_history` reads (and rustyline too).
pub fn save_history(entries: &[String], keep: usize) -> String {
    let mut out = String::from("#V2\n");
    for e in &entries[entries.len().saturating_sub(keep)..] {
        out += &e.replace('\\', "\\\\").replace('\n', "\\n");
        out.push('\n');
    }
    out
}

// ---- the welcome (brand.py) ---------------------------------------------------------------------------------- //
// The logo's script f drawn as one thin stroke in braille cells, with the name and the slogan beside it. The
// spectrum runs along the stroke as in the logo: from the left tip up over the loop, down the stem, round the lower
// loop and out to the right tip.

const MARK: [&str; 6] = ["   ⢰⠋⢳", "   ⢸ ⡼", "   ⣼⠞⠁", "⣠⠴⠚⣇⣠⠤⠖⠒⠂", " ⡴⢋⡇", " ⢧⡼"];
/// How far along the stroke each cell is: 0 the left tip, z the right one.
const ALONG: [&str; 6] = ["   eca", "   g 7", "   i55", "123wwxyzz", " tvv", " ro"];
pub const MARK_WIDTH: usize = 9;
const SCALE: &str = "0123456789abcdefghijklmnopqrstuvwxyz";
/// The dark palette's s1..s8 (style.py); the light one is not ported.
const SPECTRUM: [u32; 8] = [0xFFC42E, 0xFF8A2A, 0xFF4A4A, 0xFF4D8D, 0xD43DD0, 0x7A4DFF, 0x3A78FF, 0x22C3F3];
const DIM: (u8, u8, u8) = (0x9C, 0x9C, 0xA1);
pub const SLOGAN: &str = "Give the model a freehand!";

/// The colour at *t* (0..1) along the spectrum, its stops spread evenly (meter.ramp).
fn ramp(t: f64) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0) * (SPECTRUM.len() - 1) as f64;
    let i = (t as usize).min(SPECTRUM.len() - 2);
    let f = t - i as f64;
    let part = |c: u32, shift: u32| ((c >> shift) & 0xFF) as f64;
    let mix =
        |shift| (part(SPECTRUM[i], shift) + (part(SPECTRUM[i + 1], shift) - part(SPECTRUM[i], shift)) * f).round();
    (mix(16) as u8, mix(8) as u8, mix(0) as u8)
}

fn rgb(code: &str, (r, g, b): (u8, u8, u8), text: &str) -> String {
    format!("\x1b[{code}38;2;{r};{g};{b}m{text}\x1b[0m")
}

fn mark_row(i: usize, progress: f64) -> String {
    let mut out = String::new();
    for (ch, at) in MARK[i].chars().zip(ALONG[i].chars()) {
        if ch == ' ' {
            out.push(' ');
        } else {
            let t = SCALE.find(at).unwrap_or(0) as f64 / (SCALE.len() - 1) as f64;
            if t <= progress {
                out += &rgb("", ramp(t), &ch.to_string());
            } else {
                out.push(' ');
            }
        }
    }
    out + &" ".repeat(MARK_WIDTH - MARK[i].chars().count())
}

/// The welcome, a string per row: the f with the name, the version, the slogan and *lines* (what this session is)
/// beside it. A terminal too narrow for the drawing gets the same text alone.
pub fn banner_rows(version: &str, lines: &[String], width: usize) -> Vec<String> {
    let head = paint("1", "Freehand") + &paint("2", &format!("  v{version}"));
    let mut beside = vec![String::new(), head, rgb("3;", DIM, SLOGAN), String::new()];
    beside.extend(lines.iter().map(|l| paint("2", l)));
    if width < MARK_WIDTH + 24 {
        return beside[1..].iter().map(|row| format!("  {row}")).collect();
    }
    (0..MARK.len().max(beside.len()))
        .map(|i| {
            let drawing = if i < MARK.len() { mark_row(i, 1.0) } else { " ".repeat(MARK_WIDTH) };
            match beside.get(i).filter(|t| !t.is_empty()) {
                Some(text) => format!("  {drawing}   {text}"),
                None => format!("  {drawing}").trim_end().to_string(),
            }
        })
        .collect()
}

/// Draw only the logo on the cleared startup page, without scrolling the session text.
pub fn animate_logo(width: usize, height: usize) -> io::Result<()> {
    if width < MARK_WIDTH + 24 || height < MARK.len() + 2 || std::env::var_os("NO_COLOR").is_some() {
        return Ok(());
    }
    let mut out = io::stdout().lock();
    for step in 0..10 {
        let mut buf = Vec::new();
        for i in 0..MARK.len() {
            queue!(buf, cursor::MoveTo(2, i as u16))?;
            write!(buf, "{}", mark_row(i, step as f64 / 10.0))?;
        }
        queue!(buf, cursor::MoveTo(0, 0))?;
        out.write_all(&buf)?;
        out.flush()?;
        std::thread::sleep(Duration::from_millis(24));
    }
    Ok(())
}

/// The room beside the drawing for a line of the welcome.
pub fn banner_room(width: usize) -> usize {
    width.saturating_sub(if width < MARK_WIDTH + 24 { 2 } else { MARK_WIDTH + 5 }).saturating_sub(1)
}

/// "model · effort", and the extras after it while they fit in *room* (the first one is given up last).
pub fn about_line(parts: &[String], extra: &[String], room: usize) -> String {
    let mut extra = extra.to_vec();
    loop {
        let all: Vec<&String> = parts.iter().chain(extra.iter()).collect();
        let line = all.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" · ");
        if extra.is_empty() || width_of(&line) <= room {
            return line;
        }
        extra.pop();
    }
}

/// A folder that is too long keeps its end, which is what tells it apart.
pub fn short_place(path: &str, home: Option<&str>, room: usize) -> String {
    #[cfg(windows)]
    let display = display_path(path);
    #[cfg(windows)]
    let path = display.as_str();
    let p = match home {
        Some(h)
            if !h.is_empty()
                && (path == h
                    || path.starts_with(&format!("{h}{}", std::path::MAIN_SEPARATOR))
                    || path.starts_with(&format!("{h}/"))) =>
        {
            format!("~{}", &path[h.len()..])
        }
        _ => path.to_string(),
    };
    if width_of(&p) <= room || room == 0 {
        return p;
    }
    let chars: Vec<char> = p.chars().collect();
    let mut tail = String::new();
    let mut used = 1;
    for c in chars.iter().rev() {
        let w = cell(*c).1;
        if used + w > room {
            break;
        }
        tail.insert(0, *c);
        used += w;
    }
    format!("…{tail}")
}

/// Save the input history, the last *keep* entries. What was typed can hold a secret, so the file is the owner's
/// alone (rustyline made it so too), and an older file that others could read is made private.
#[cfg(windows)]
pub fn write_history(path: &std::path::Path, entries: &[String], keep: usize) -> io::Result<()> {
    crate::runtime::auth::write_private(path, &save_history(entries, keep))
}

#[cfg(unix)]
pub fn write_history(path: &std::path::Path, entries: &[String], keep: usize) -> io::Result<()> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    f.write_all(save_history(entries, keep).as_bytes())
}

/// Where a frame of *need* rows goes when the text above it ends at row *floor* of a terminal *height* rows high: at
/// the bottom, as in a full-screen program. Returns how many rows the text must scroll up first (the frame does not
/// fit below it), the row where the text then ends, and the frame's first row.
pub fn pinned(floor: u16, height: u16, need: u16) -> (u16, u16, u16) {
    let height = height.max(1);
    let floor = floor.min(height - 1);
    let need = need.min(height);
    let scroll = (floor + need).saturating_sub(height);
    (scroll, floor - scroll, height - need)
}

/// Presentation only: retain canonical paths for trust decisions and filesystem operations.
#[cfg(any(windows, test))]
pub fn display_path(path: &str) -> String {
    if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{unc}");
    }
    if let Some(drive) = path.strip_prefix(r"\\?\").filter(|s| s.as_bytes().get(1..3) == Some(b":\\")) {
        return drive.to_owned();
    }
    path.to_owned()
}

#[derive(Default)]
struct PaintCache {
    geometry: (u16, u16, u16),
    rows: Vec<String>,
    cursor: Option<(u16, u16)>,
}

impl PaintCache {
    fn update(&mut self, size: (u16, u16), floor: u16, frame: &Frame) -> io::Result<(u16, Vec<u8>)> {
        let (width, height) = size;
        let need = frame.rows.len().min(height as usize) as u16;
        let (scroll, floor, first) = pinned(floor, height, need);
        let geometry = (width, height, first);
        let mut buf = Vec::new();
        if scroll > 0 {
            queue!(buf, cursor::MoveTo(0, height - 1))?;
            buf.extend(std::iter::repeat_n(b'\n', scroll as usize));
        }
        if scroll > 0 || self.geometry != geometry {
            queue!(buf, cursor::MoveTo(0, floor), terminal::Clear(terminal::ClearType::FromCursorDown))?;
            self.rows.clear();
            self.geometry = geometry;
        }
        let skip = frame.rows.len() - need as usize;
        for (i, row) in frame.rows[skip..].iter().enumerate() {
            if self.rows.get(i) == Some(row) {
                continue;
            }
            queue!(buf, cursor::MoveTo(0, first + i as u16))?;
            write!(buf, "{row}\x1b[K")?;
            if i == self.rows.len() {
                self.rows.push(row.clone());
            } else {
                self.rows[i].clone_from(row);
            }
        }
        let pos = (frame.cursor.1 as u16, first + frame.cursor.0.saturating_sub(skip) as u16);
        if !buf.is_empty() || self.cursor != Some(pos) {
            queue!(buf, cursor::MoveTo(pos.0, pos.1))?;
            self.cursor = Some(pos);
        }
        Ok((floor, buf))
    }
}

/// The terminal in raw mode while a frame is shown. Dropping it gives the terminal back as it was.
pub struct Screen {
    out: io::Stdout,
    cache: PaintCache,
    /// The row of the frame the cursor is on: drawing again starts that many rows up (when not pinned).
    row: usize,
    /// The terminal row where the text above ends; the frame is pinned to the bottom below it. None when the
    /// terminal did not say where its cursor is: the frame is then drawn right under the text.
    floor: Option<u16>,
}

impl Screen {
    pub fn open() -> io::Result<Screen> {
        terminal::enable_raw_mode()?;
        // Construct the guard first so even a failed terminal write restores console input.
        let mut screen = Screen { out: io::stdout(), row: 0, floor: None, cache: PaintCache::default() };
        #[cfg(unix)]
        queue!(screen.out, event::EnableBracketedPaste)?;
        screen.out.flush()?;
        screen.floor = cursor::position().ok().map(|(col, row)| if col > 0 { row + 1 } else { row });
        Ok(screen)
    }

    pub fn width(&self) -> usize {
        // Leave the last cell free: ConHost may immediately wrap and scroll when it is filled.
        terminal::size().map(|(w, _)| w as usize).unwrap_or(80).saturating_sub(1)
    }

    fn top(&mut self) -> io::Result<()> {
        if let Some(floor) = self.floor {
            let height = terminal::size().map(|(_, h)| h).unwrap_or(24);
            queue!(self.out, cursor::MoveTo(0, floor.min(height.saturating_sub(1))))?;
            return Ok(());
        }
        queue!(self.out, cursor::MoveToColumn(0))?;
        if self.row > 0 {
            queue!(self.out, cursor::MoveUp(self.row as u16))?;
        }
        self.row = 0;
        Ok(())
    }

    pub fn draw(&mut self, f: &Frame) -> io::Result<()> {
        let Some(floor) = self.floor else {
            self.top()?;
            queue!(self.out, terminal::Clear(terminal::ClearType::FromCursorDown))?;
            write!(self.out, "{}", f.rows.join("\r\n"))?;
            let up = f.rows.len().saturating_sub(1).saturating_sub(f.cursor.0);
            if up > 0 {
                queue!(self.out, cursor::MoveUp(up as u16))?;
            }
            queue!(self.out, cursor::MoveToColumn(f.cursor.1 as u16))?;
            self.row = f.cursor.0;
            return self.out.flush();
        };
        let (w, h) = terminal::size().unwrap_or((80, 24));
        let (floor, buf) = self.cache.update((w, h.max(1)), floor, f)?;
        self.floor = Some(floor);
        if !buf.is_empty() {
            self.out.write_all(&buf)?;
            self.out.flush()?;
        }
        Ok(())
    }

    pub fn clear(&mut self) -> io::Result<()> {
        self.top()?;
        queue!(self.out, terminal::Clear(terminal::ClearType::FromCursorDown))?;
        self.out.flush()
    }

    /// The next key, or None when *wait* passed first.
    pub fn key(&self, wait: Option<Duration>) -> io::Result<Option<Key>> {
        if let Some(w) = wait {
            if !event::poll(w)? {
                return Ok(None);
            }
        }
        Ok(key_of(&event::read()?))
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        #[cfg(unix)]
        let _ = queue!(self.out, event::DisableBracketedPaste);
        let _ = self.out.flush();
        let _ = terminal::disable_raw_mode();
    }
}

pub enum Read {
    Line(String),
    Quit,
    Model,
}

/// Show the input until the person sends a message, quits or asks for the model picker. A sent message stays on
/// the screen above, as the conversation's record of it.
pub fn read_line(input: &mut Input, footer: &Footer) -> io::Result<Read> {
    let mut screen = Screen::open()?;
    loop {
        let now = Instant::now();
        screen.draw(&input_frame(input, screen.width(), footer, now))?;
        let Some(key) = screen.key(input.next_wake(now))? else { continue };
        if key == Key::Redraw {
            screen.cache = PaintCache::default();
        }
        let outcome = input.handle(key, Instant::now());
        let done = match outcome {
            Outcome::Edit => continue,
            Outcome::Submit(text) => Read::Line(text),
            Outcome::Quit => Read::Quit,
            Outcome::Model => Read::Model,
        };
        screen.clear()?;
        drop(screen);
        if let Read::Line(text) = &done {
            if !text.trim_start().starts_with('!') {
                echo(text);
            }
        }
        return Ok(done);
    }
}

fn echo(text: &str) {
    let mut out = io::stdout();
    for (i, line) in text.split('\n').enumerate() {
        let lead = if i == 0 { paint("36;1", "› ") } else { "  ".into() };
        let _ = writeln!(out, "{lead}{line}");
    }
    let _ = out.flush();
}

/// Show the picker until the person chooses or backs out.
pub fn pick(p: &mut Picker) -> io::Result<Option<String>> {
    let mut screen = Screen::open()?;
    loop {
        screen.draw(&picker_frame(p, screen.width()))?;
        let Some(key) = screen.key(None)? else { continue };
        let result = match p.handle(key) {
            Pick::Edit => continue,
            Pick::Chosen(v) => Some(v),
            Pick::Cancel => None,
        };
        screen.clear()?;
        return Ok(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(input: &mut Input, text: &str) {
        for c in text.chars() {
            input.handle(Key::Char(c), Instant::now());
        }
    }

    fn plain(s: &str) -> String {
        regex::Regex::new("\x1b\\[[0-9;]*m").unwrap().replace_all(s, "").into_owned()
    }

    #[test]
    fn native_paths_and_shell_input() {
        assert_eq!(display_path(r"\\?\F:\Downloads\測試"), r"F:\Downloads\測試");
        assert_eq!(display_path(r"\\?\UNC\server\share"), r"\\server\share");
        let mut input = Input::new(vec![]);
        keys(&mut input, "!!echo 1");
        let f = input_frame(&input, 80, &footer(), Instant::now());
        assert_eq!(plain(&f.rows[1]), "!! echo 1");
        assert_eq!(f.cursor, (1, 9));
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("!!echo 1".into()));
        assert!(input.history.is_empty());
    }

    #[test]
    fn digits_only_repaint_the_changed_row() {
        let mut cache = PaintCache::default();
        let mut input = Input::new(vec![]);
        for digit in ["", "1", "2"] {
            keys(&mut input, digit);
            let f = input_frame(&input, 79, &footer(), Instant::now());
            let (_, bytes) = cache.update((80, 24), 5, &f).unwrap();
            if !digit.is_empty() {
                let s = String::from_utf8(bytes).unwrap();
                assert!(s.contains(digit) && !s.contains(['J', '─', '\n']));
            }
            assert!(cache.update((80, 24), 5, &f).unwrap().1.is_empty());
        }
    }

    fn footer() -> Footer {
        Footer { model: "claude-opus-5-5 · high".into(), right: "12% context · $0.40".into() }
    }

    #[test]
    fn the_frame_sits_at_the_bottom_and_the_text_scrolls_up_when_it_does_not_fit() {
        assert_eq!(pinned(3, 40, 4), (0, 3, 36)); // a fresh screen: the input at the bottom, a gap above
        assert_eq!(pinned(38, 40, 4), (2, 36, 36)); // the text reached the bottom: it moves up by two rows
        assert_eq!(pinned(39, 40, 50), (39, 0, 0)); // taller than the terminal: as much as fits
        assert_eq!(pinned(90, 40, 4), (3, 36, 36)); // the terminal got smaller since
    }

    #[test]
    fn the_welcome_draws_the_f_beside_the_name_slogan_and_session() {
        let lines = vec!["claude-opus-5-5 · high · anthropic".to_string(), "~/Projects".to_string()];
        let rows: Vec<String> = banner_rows("0.1.3-r1", &lines, 100).iter().map(|r| plain(r)).collect();
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0], "     ⢰⠋⢳");
        assert_eq!(rows[1], "     ⢸ ⡼      Freehand  v0.1.3-r1");
        assert_eq!(rows[2], "     ⣼⠞⠁      Give the model a freehand!");
        assert_eq!(rows[3], "  ⣠⠴⠚⣇⣠⠤⠖⠒⠂");
        assert_eq!(rows[4], "   ⡴⢋⡇        claude-opus-5-5 · high · anthropic");
        assert_eq!(rows[5], "   ⢧⡼         ~/Projects");
        assert!(banner_rows("1", &lines, 100)[0].contains("\x1b[38;2;"), "the stroke is in colour");
        let narrow: Vec<String> = banner_rows("1", &lines, 30).iter().map(|r| plain(r)).collect();
        let expected = ["  Freehand  v1", "  Give the model a freehand!", "  ", "  claude-opus-5-5 · high · anthropic"];
        assert_eq!(narrow[..4], expected.map(String::from));
        assert_eq!(narrow[4], "  ~/Projects");
    }

    #[test]
    fn the_spectrum_runs_from_the_first_stop_to_the_last() {
        assert_eq!(ramp(0.0), (0xFF, 0xC4, 0x2E));
        assert_eq!(ramp(1.0), (0x22, 0xC3, 0xF3));
        assert_eq!(ramp(0.5 / 7.0), (0xFF, 0xA7, 0x2C)); // halfway between the first two stops
    }

    #[test]
    fn the_welcome_lines_give_up_extras_and_keep_the_end_of_a_long_folder() {
        let parts = vec!["model-x".to_string(), "high".to_string()];
        let extra = vec!["anthropic".to_string()];
        assert_eq!(about_line(&parts, &extra, 80), "model-x · high · anthropic");
        assert_eq!(about_line(&parts, &extra, 20), "model-x · high");
        assert_eq!(short_place("/Users/me/code/app", Some("/Users/me"), 80), "~/code/app");
        assert_eq!(short_place("/Users/meme/app", Some("/Users/me"), 80), "/Users/meme/app");
        assert_eq!(short_place("/very/long/path/to/project", None, 10), "…o/project");
    }

    const COMMANDS: &[(&str, &str)] = &[
        ("/new", "start a new session"),
        ("/resume", "switch to an earlier session"),
        ("/rename", "give this session a title"),
        ("/model", "switch the model"),
        ("/help", "commands and keys"),
    ];

    fn names(input: &Input) -> Vec<&str> {
        input.menu().iter().map(|&i| input.commands[i].0.as_str()).collect()
    }

    #[test]
    fn a_slash_opens_the_command_menu_and_typing_narrows_it() {
        let mut input = Input::new(vec![]).with_commands(COMMANDS);
        assert!(!input.menu_visible());
        keys(&mut input, "/");
        assert_eq!(names(&input), vec!["/new", "/resume", "/rename", "/model", "/help"]);
        keys(&mut input, "re");
        assert_eq!(names(&input), vec!["/resume", "/rename"]);
        keys(&mut input, "n");
        assert_eq!(names(&input), vec!["/rename"]);
        let mut inside = Input::new(vec![]).with_commands(COMMANDS);
        keys(&mut inside, "/el"); // inside /model and /help
        assert_eq!(names(&inside), vec!["/model", "/help"]);
        keys(&mut inside, "p me");
        assert!(!inside.menu_visible(), "a space ends the command's name");
    }

    #[test]
    fn enter_in_the_menu_runs_the_marked_command() {
        let mut input = Input::new(vec![]).with_commands(COMMANDS);
        keys(&mut input, "/m");
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("/model".into()));
        keys(&mut input, "/");
        input.handle(Key::Down, Instant::now());
        input.handle(Key::Down, Instant::now());
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("/resume".into()));
        keys(&mut input, "/");
        input.handle(Key::Up, Instant::now()); // from the first row up goes round to the last
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("/help".into()));
    }

    #[test]
    fn a_command_that_needs_a_name_waits_for_it_after_enter() {
        let mut input = Input::new(vec![]).with_commands(COMMANDS);
        keys(&mut input, "/ren");
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Edit);
        assert_eq!(input.text, "/rename ");
        assert!(!input.menu_visible());
        keys(&mut input, "Parser fix");
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("/rename Parser fix".into()));
    }

    #[test]
    fn tab_completes_and_esc_closes_the_menu_until_the_next_key() {
        let mut input = Input::new(vec![]).with_commands(COMMANDS);
        keys(&mut input, "/he");
        input.handle(Key::Tab, Instant::now());
        assert_eq!((input.text.as_str(), input.at), ("/help", 5));
        assert!(!input.menu_visible());
        input.handle(Key::Backspace, Instant::now());
        assert!(input.menu_visible());
        input.handle(Key::Esc, Instant::now());
        assert!(!input.menu_visible());
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("/hel".into())); // as typed
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.text, "/hel", "without the menu Up goes through the history");
    }

    #[test]
    fn the_menu_replaces_the_footer_and_marks_the_row_enter_takes() {
        let mut input = Input::new(vec![]).with_commands(COMMANDS);
        keys(&mut input, "/");
        input.handle(Key::Down, Instant::now());
        let rows: Vec<String> =
            input_frame(&input, 80, &footer(), Instant::now()).rows.iter().map(|r| plain(r)).collect();
        assert_eq!(rows.len(), 3 + COMMANDS.len());
        assert!(rows[3].starts_with("   /new      start a new session"), "{}", rows[3]);
        assert!(rows[4].starts_with(" ❯ /resume   switch to an earlier session"), "{}", rows[4]);
        assert!(!rows.iter().any(|r| r.contains("? for shortcuts")));
    }

    #[test]
    fn a_long_menu_shows_eight_rows_and_where_the_mark_is() {
        let many: Vec<(String, String)> = (0..12).map(|i| (format!("/c{i:02}"), String::new())).collect();
        let mut input = Input::new(vec![]);
        input.commands = many;
        keys(&mut input, "/");
        for _ in 0..10 {
            input.handle(Key::Down, Instant::now());
        }
        let rows: Vec<String> =
            input_frame(&input, 80, &footer(), Instant::now()).rows.iter().map(|r| plain(r)).collect();
        assert_eq!(rows.len(), 3 + MENU_ROWS + 1);
        assert!(rows.iter().any(|r| r.starts_with(" ❯ /c10")));
        assert_eq!(rows.last().unwrap(), "   11 of 12 · ↑↓ for more");
    }

    #[test]
    fn ctrl_c_on_an_empty_input_asks_once_then_quits() {
        let mut input = Input::new(vec![]);
        let t0 = Instant::now();
        assert_eq!(input.handle(Key::CtrlC, t0), Outcome::Edit);
        assert_eq!(input.flash_text(t0), Some(AGAIN));
        assert_eq!(input.handle(Key::CtrlC, t0 + Duration::from_millis(500)), Outcome::Quit);
    }

    #[test]
    fn a_second_ctrl_c_after_the_note_is_gone_asks_again() {
        let mut input = Input::new(vec![]);
        let t0 = Instant::now();
        input.handle(Key::CtrlC, t0);
        let later = t0 + Duration::from_secs(2);
        assert_eq!(input.flash_text(later), None);
        assert_eq!(input.handle(Key::CtrlC, later), Outcome::Edit);
        assert_eq!(input.handle(Key::CtrlC, later + Duration::from_millis(100)), Outcome::Quit);
    }

    #[test]
    fn ctrl_c_clears_written_text_and_does_not_quit() {
        let mut input = Input::new(vec![]);
        keys(&mut input, "half a thought");
        let t0 = Instant::now();
        assert_eq!(input.handle(Key::CtrlC, t0), Outcome::Edit);
        assert_eq!(input.text, "");
        assert_eq!(input.flash_text(t0), None);
        assert_eq!(input.handle(Key::CtrlC, t0), Outcome::Edit); // the first press on the empty input only asks
    }

    #[test]
    fn ctrl_d_quits_only_on_an_empty_input() {
        let mut input = Input::new(vec![]);
        keys(&mut input, "ab");
        input.handle(Key::Home, Instant::now());
        assert_eq!(input.handle(Key::CtrlD, Instant::now()), Outcome::Edit);
        assert_eq!(input.text, "b");
        input.handle(Key::CtrlD, Instant::now());
        assert_eq!(input.handle(Key::CtrlD, Instant::now()), Outcome::Quit);
    }

    #[test]
    fn question_mark_toggles_the_shortcuts_only_on_an_empty_input() {
        let mut input = Input::new(vec![]);
        input.handle(Key::Char('?'), Instant::now());
        assert!(input.help);
        assert_eq!(input.text, "");
        input.handle(Key::Esc, Instant::now());
        assert!(!input.help);
        keys(&mut input, "why?");
        assert!(!input.help);
        assert_eq!(input.text, "why?");
    }

    #[test]
    fn typing_closes_the_shortcuts_and_keeps_the_key() {
        let mut input = Input::new(vec![]);
        input.handle(Key::Char('?'), Instant::now());
        keys(&mut input, "h");
        assert!(!input.help);
        assert_eq!(input.text, "h");
    }

    #[test]
    fn enter_sends_and_remembers_the_message_but_not_a_blank_one() {
        let mut input = Input::new(vec![]);
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Edit);
        keys(&mut input, "   ");
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Edit);
        keys(&mut input, "fix it");
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("fix it".into()));
        assert_eq!(input.text, "");
        assert_eq!(input.history, vec!["fix it".to_string()]);
    }

    #[test]
    fn alt_enter_and_a_pasted_text_add_lines_instead_of_sending() {
        let mut input = Input::new(vec![]);
        keys(&mut input, "one");
        assert_eq!(input.handle(Key::NewLine, Instant::now()), Outcome::Edit);
        input.handle(Key::Paste("two\nthree".into()), Instant::now());
        assert_eq!(input.handle(Key::Enter, Instant::now()), Outcome::Submit("one\ntwo\nthree".into()));
    }

    #[test]
    fn up_and_down_walk_the_history_and_bring_back_the_draft() {
        let mut input = Input::new(vec!["first".into(), "second".into()]);
        keys(&mut input, "draft");
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.text, "second");
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.text, "first");
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.text, "first");
        input.handle(Key::Down, Instant::now());
        input.handle(Key::Down, Instant::now());
        assert_eq!(input.text, "draft");
        assert_eq!(input.at, 5);
    }

    #[test]
    fn up_moves_between_the_lines_of_a_long_message_before_the_history() {
        let mut input = Input::new(vec!["old".into()]);
        input.handle(Key::Paste("abcdef\nxy".into()), Instant::now());
        input.handle(Key::Up, Instant::now());
        assert_eq!((input.text.as_str(), input.at), ("abcdef\nxy", 2));
        input.handle(Key::Up, Instant::now());
        assert_eq!(input.text, "old");
    }

    #[test]
    fn editing_keys_work_on_multibyte_text() {
        let mut input = Input::new(vec![]);
        keys(&mut input, "привет мир");
        input.handle(Key::WordBack, Instant::now());
        assert_eq!(input.text, "привет ");
        input.handle(Key::Backspace, Instant::now());
        input.handle(Key::Left, Instant::now());
        input.handle(Key::Backspace, Instant::now());
        assert_eq!(input.text, "привт");
        input.handle(Key::ToEnd, Instant::now());
        assert_eq!(input.text, "прив");
        input.handle(Key::ToStart, Instant::now());
        assert_eq!(input.text, "");
    }

    #[test]
    fn alt_p_asks_for_the_model_picker() {
        let mut input = Input::new(vec![]);
        assert_eq!(input.handle(Key::Model, Instant::now()), Outcome::Model);
        let alt_p = Event::Key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT));
        assert_eq!(key_of(&alt_p), Some(Key::Model));
        let ctrl_c = Event::Key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert_eq!(key_of(&ctrl_c), Some(Key::CtrlC));
        let shift_enter = Event::Key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        assert_eq!(key_of(&shift_enter), Some(Key::NewLine));
        assert_eq!(key_of(&Event::Paste("a\r\nb".into())), Some(Key::Paste("a\nb".into())));
    }

    #[test]
    fn the_frame_puts_the_input_between_two_rules_and_the_model_in_the_footer() {
        let mut input = Input::new(vec![]);
        keys(&mut input, "hello");
        let f = input_frame(&input, 80, &footer(), Instant::now());
        let rows: Vec<String> = f.rows.iter().map(|r| plain(r)).collect();
        assert_eq!(rows[0], "─".repeat(80));
        assert_eq!(rows[1], "› hello");
        assert_eq!(rows[2], "─".repeat(80));
        assert!(rows[3].starts_with("  claude-opus-5-5 · high   ? for shortcuts"), "{}", rows[3]);
        assert!(rows[3].ends_with("12% context · $0.40  "), "{}", rows[3]);
        assert_eq!(width_of(&rows[3]), 79);
        assert_eq!(f.cursor, (1, 7));
    }

    #[test]
    fn an_empty_input_shows_the_placeholder_and_the_cursor_at_its_start() {
        let f = input_frame(&Input::new(vec![]), 80, &footer(), Instant::now());
        assert_eq!(plain(&f.rows[1]), format!("› {PLACEHOLDER}"));
        assert_eq!(f.cursor, (1, 2));
    }

    #[test]
    fn a_narrow_footer_gives_up_the_context_first_then_the_hint() {
        let input = Input::new(vec![]);
        let row = plain(&input_frame(&input, 45, &footer(), Instant::now()).rows[3]);
        assert!(row.contains("? for shortcuts") && !row.contains("context"), "{row}");
        let row = plain(&input_frame(&input, 30, &footer(), Instant::now()).rows[3]);
        assert_eq!(row.trim_end(), "  claude-opus-5-5 · high");
    }

    #[test]
    fn the_ctrl_c_note_takes_the_hint_place_in_the_footer() {
        let mut input = Input::new(vec![]);
        let t0 = Instant::now();
        input.handle(Key::CtrlC, t0);
        let row = plain(&input_frame(&input, 80, &footer(), t0).rows[3]);
        assert!(row.contains(AGAIN) && !row.contains("? for shortcuts"), "{row}");
    }

    #[test]
    fn the_shortcuts_replace_the_footer() {
        let mut input = Input::new(vec![]);
        input.handle(Key::Char('?'), Instant::now());
        let f = input_frame(&input, 120, &footer(), Instant::now());
        let text: String = f.rows[3..].iter().map(|r| plain(r) + "\n").collect();
        assert!(!text.contains("? for shortcuts"));
        for (key, what) in SHORTCUTS {
            assert!(text.contains(key) && text.contains(what), "{key} missing in\n{text}");
        }
        assert!(f.rows.len() - 3 < SHORTCUTS.len()); // in columns at this width
        assert!(f.rows.iter().all(|r| width_of(&plain(r)) <= 120));
    }

    #[test]
    fn long_text_wraps_and_the_cursor_follows() {
        let (rows, cursor) = wrap("abcdefgh", 8, 5);
        assert_eq!(rows, vec!["abcde", "fgh"]);
        assert_eq!(cursor, (1, 3));
        let (rows, cursor) = wrap("abcde", 5, 5);
        assert_eq!(rows, vec!["abcde", ""]);
        assert_eq!(cursor, (1, 0));
        let (rows, cursor) = wrap("ab\ncd", 2, 5);
        assert_eq!(rows, vec!["ab", "cd"]);
        assert_eq!(cursor, (0, 2));
        let (rows, cursor) = wrap("日本語", 6, 4); // two cells a character; byte 6 is before 語
        assert_eq!(rows, vec!["日本", "語"]);
        assert_eq!(cursor, (1, 0));
    }

    fn models() -> Picker {
        let items = vec![
            ("claude-opus-5-5".to_string(), "Claude Opus 5.5".to_string()),
            ("claude-sonnet-5-5".to_string(), "Claude Sonnet 5.5".to_string()),
            ("claude-haiku-5-5".to_string(), "Claude Haiku 5.5".to_string()),
        ];
        Picker::new("Switch model", items, "claude-sonnet-5-5")
    }

    #[test]
    fn the_picker_starts_on_the_current_model_and_moves_with_the_arrows() {
        let mut p = models();
        assert_eq!(p.at, 1);
        p.handle(Key::Down);
        p.handle(Key::Down);
        assert_eq!(p.handle(Key::Enter), Pick::Chosen("claude-haiku-5-5".into()));
        p.handle(Key::Up);
        p.handle(Key::Up);
        p.handle(Key::Up);
        assert_eq!(p.handle(Key::Enter), Pick::Chosen("claude-opus-5-5".into()));
        assert_eq!(p.handle(Key::Esc), Pick::Cancel);
        assert_eq!(p.handle(Key::CtrlC), Pick::Cancel);
    }

    #[test]
    fn typing_in_the_picker_filters_and_an_unknown_name_is_taken_as_typed() {
        let mut p = models();
        for c in "haiku".chars() {
            p.handle(Key::Char(c));
        }
        assert_eq!(p.visible(), vec![2]);
        assert_eq!(p.handle(Key::Enter), Pick::Chosen("claude-haiku-5-5".into()));
        p.handle(Key::ToStart);
        for c in "my-model".chars() {
            p.handle(Key::Char(c));
        }
        assert!(p.visible().is_empty());
        let shown: String = picker_frame(&p, 80).rows.iter().map(|r| plain(r) + "\n").collect();
        assert!(shown.contains("enter uses \"my-model\""), "{shown}");
        assert_eq!(p.handle(Key::Enter), Pick::Chosen("my-model".into()));
    }

    #[test]
    fn the_picker_frame_marks_the_row_enter_takes_and_the_current_model() {
        let p = models();
        let rows: Vec<String> = picker_frame(&p, 80).rows.iter().map(|r| plain(r)).collect();
        assert!(rows[1].starts_with("  Switch model"));
        assert!(rows[2].starts_with("     claude-opus-5-5"), "{}", rows[2]);
        assert!(rows[3].starts_with(" ❯ ✓ claude-sonnet-5-5"), "{}", rows[3]);
        assert!(rows[3].contains("Claude Sonnet 5.5"));
    }

    #[test]
    fn a_long_list_scrolls_around_the_marked_row() {
        let items = (0..30).map(|i| (format!("m{i}"), String::new())).collect();
        let mut p = Picker::new("Switch model", items, "m25");
        let rows: Vec<String> = picker_frame(&p, 80).rows.iter().map(|r| plain(r)).collect();
        assert!(rows.iter().any(|r| r.starts_with(" ❯ ✓ m25")));
        assert!(rows.iter().any(|r| r.contains("26 of 30")));
        assert_eq!(rows.len(), 2 + PICKER_ROWS + 2);
        p.handle(Key::Down);
        assert_eq!(p.handle(Key::Enter), Pick::Chosen("m26".into()));
    }

    /// What a person typed can hold a secret: the history is the owner's alone, as rustyline kept it, even when an
    /// older file was readable by others.
    #[cfg(unix)]
    #[test]
    fn the_history_file_is_readable_only_by_its_owner() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("home").join("history.txt");
        write_history(&path, &["export TOKEN=secret".to_string()], 10).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_history(&path, &["again".to_string()], 10).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(load_history(&std::fs::read_to_string(&path).unwrap()), vec!["again".to_string()]);
    }

    #[test]
    fn history_round_trips_and_reads_what_rustyline_wrote() {
        // rustyline's save_history changes the process's umask for a moment, which breaks tests that create folders
        // at the same time: its file format is written out here instead.
        let written_by_rustyline = "#V2\none\nback\\\\slash\ntwo\\nlines\n";
        let entries = load_history(written_by_rustyline);
        assert_eq!(entries, vec!["one".to_string(), "back\\slash".to_string(), "two\nlines".to_string()]);
        assert_eq!(save_history(&entries, 10), written_by_rustyline);
        assert_eq!(load_history("plain\nlines\n"), vec!["plain".to_string(), "lines".to_string()]);

        let mine = vec!["a\nb".to_string(), "c\\n".to_string(), "d".to_string()];
        assert_eq!(load_history(&save_history(&mine, 2)), mine[1..].to_vec());
        assert_eq!(load_history(&save_history(&mine, 10)), mine);

        use rustyline::history::History;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.txt");
        std::fs::write(&path, save_history(&mine, 10)).unwrap();
        let mut ed = rustyline::DefaultEditor::new().unwrap();
        ed.load_history(&path).unwrap();
        assert_eq!(ed.history().len(), 3);
        assert_eq!(ed.history().get(0, rustyline::history::SearchDirection::Forward).unwrap().unwrap().entry, "a\nb");
    }
}
