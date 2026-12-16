//! `freehand app`: the desktop window, drawn with egui as the Python Freehand's window is drawn with HTML
//! (src/freehand/web): the sidebar with the projects and their conversations, the conversation, and the composer.
//! No browser and no web page: the window runs the same agent runtime as the command line, on the same session
//! files and the same settings (config.json's `web_theme`, `show_thinking` and `web_projects`).

mod icons;
mod jobs;
mod md;
mod models;
mod store;
mod theme;
mod view;

use crate::chat::{Chat, Notify};
use crate::cli::KEY_SERVICES;
use crate::runtime::auth;
use crate::session::{self, Info};
use crate::util;
use eframe::egui;
use egui::{
    Align, Color32, CornerRadius, Frame, Id, Key, Margin, Modifiers, Rect, RichText, ScrollArea, Sense, Stroke, Ui,
};
use jobs::Job;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use theme::Palette;
use view::{Action, MdCache, ModelList};

/// The sidebar's width (`#app { grid-template-columns: 264px … }`).
const SIDEBAR: f32 = 264.0;
/// On macOS the window has no title bar: its buttons sit over the sidebar, as in the Python desktop app.
const MAC: bool = cfg!(target_os = "macos");

/// Open the window. *start*: the folder `freehand app` was run in, the first conversation's folder.
/// Open the window in *start*, or on *session* when one is given.
pub fn run(start: Option<PathBuf>, session: Option<PathBuf>) -> i32 {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Freehand")
        .with_inner_size([1280.0, 820.0])
        .with_min_inner_size([760.0, 480.0]);
    if MAC {
        viewport = viewport.with_fullsize_content_view(true).with_titlebar_shown(false).with_title_shown(false);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    match eframe::run_native("Freehand", options, Box::new(move |cc| Ok(Box::new(App::new(cc, start, session))))) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("The window could not open: {e}");
            1
        }
    }
}

/// An open conversation and what the person is typing in it.
struct Open {
    chat: Chat,
    draft: String,
    was_busy: bool,
}

enum Dialog {
    Settings,
    Rename { dir: PathBuf, text: String },
    Trust { cwd: PathBuf, message: String },
    Delete { dir: PathBuf, title: String },
}

struct Toast {
    text: String,
    error: bool,
    until: f64,
}

struct App {
    settings: store::Settings,
    sessions: Vec<Info>,
    refreshed: f64,
    open: Vec<Open>,
    current: usize,
    /// The sidebar's search, while it is open.
    search: Option<String>,
    md: MdCache,
    models: HashMap<String, ModelList>,
    model_jobs: HashMap<String, Job>,
    dialog: Option<Dialog>,
    toast: Option<Toast>,
    status: Option<Job>,
    /// Signed in with ChatGPT, as the last `freehand status` found it.
    signed_in: bool,
    login: Option<(Job, &'static str)>,
    /// The service whose key is being typed, an index into KEY_SERVICES.
    key_open: Option<usize>,
    /// The environment variables a key is saved under in auth.json, as the last `freehand status` found them.
    saved_keys: HashSet<String>,
    key_text: String,
    key_default: bool,
    notify: Notify,
    sidebar: bool,
    /// Conversations that finished while another one was shown.
    unread: HashSet<PathBuf>,
    /// Projects showing all their conversations, not only the first MAX_LISTED.
    unfolded: HashSet<String>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, start: Option<PathBuf>, session: Option<PathBuf>) -> App {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        theme::install_fonts(&cc.egui_ctx);
        let settings = store::Settings::load();
        theme::apply(&cc.egui_ctx, &settings.theme);
        let ctx = cc.egui_ctx.clone();
        let notify: Notify = Arc::new(move || ctx.request_repaint());
        let sessions = session::all_sessions();
        let first = start.filter(|d| usable_start(d)).or_else(|| {
            store::projects(&sessions, &settings.projects, None).into_iter().find_map(|p| p.path.filter(|p| p.is_dir()))
        });
        let chat = match &first {
            Some(dir) => Chat::new_in(dir, true),
            None => Chat::new_loose(Default::default()),
        };
        let mut app = App {
            settings,
            sessions,
            refreshed: util::now(),
            open: vec![Open { chat, draft: String::new(), was_busy: false }],
            current: 0,
            search: None,
            md: MdCache::new(),
            models: HashMap::new(),
            model_jobs: HashMap::new(),
            dialog: None,
            toast: None,
            status: None,
            signed_in: auth::Store::default().has_login(),
            login: None,
            key_open: None,
            saved_keys: auth::Store::default().api_keys().keys().cloned().collect(),
            key_text: String::new(),
            key_default: true,
            notify,
            sidebar: true,
            unread: HashSet::new(),
            unfolded: HashSet::new(),
        };
        if let Some(dir) = session {
            app.show_session(&dir);
        }
        app
    }

    fn say(&mut self, text: impl Into<String>, error: bool) {
        self.toast = Some(Toast { text: text.into(), error, until: util::now() + if error { 8.0 } else { 4.0 } });
    }

    fn refresh(&mut self) {
        self.sessions = session::all_sessions();
        self.refreshed = util::now();
    }

    fn chat(&self) -> &Chat {
        &self.open[self.current].chat
    }

    /// The folder of a new conversation started now: the shown conversation's, unless it is in no folder.
    fn here(&self) -> Option<PathBuf> {
        let c = self.chat();
        (!c.is_loose() && (c.project || c.dir.is_none())).then(|| c.cwd.clone())
    }

    /// Keep the conversations that are working or hold a draft, and the one shown; drop the others.
    fn tidy(&mut self) {
        let shown = self.chat().dir.clone();
        self.open
            .retain(|o| o.chat.busy() || !o.draft.trim().is_empty() || (o.chat.dir.is_some() && o.chat.dir == shown));
    }

    fn show(&mut self, o: Open) {
        self.tidy();
        self.open.push(o);
        self.current = self.open.len() - 1;
    }

    /// Show a session, opening it unless it is open already.
    fn show_session(&mut self, dir: &Path) {
        self.unread.remove(dir);
        if let Some(i) = self.open.iter().position(|o| o.chat.dir.as_deref() == Some(dir)) {
            self.current = i;
            return;
        }
        match Chat::open(dir) {
            Ok(chat) => self.show(Open { chat, draft: String::new(), was_busy: false }),
            Err(e) => self.say(format!("Cannot open the session: {e}"), true),
        }
    }

    /// A new conversation in *cwd*; None: in no folder.
    fn new_conversation(&mut self, cwd: Option<&Path>, ctx: &egui::Context) {
        let chat = match cwd {
            Some(c) => Chat::new_in(c, true),
            None => Chat::new_loose(Default::default()),
        };
        // a new conversation that was not written in yet is replaced, not kept beside the new one
        if self.chat().dir.is_none() && self.open[self.current].draft.trim().is_empty() && !self.chat().busy() {
            self.open[self.current] = Open { chat, draft: String::new(), was_busy: false };
        } else {
            self.show(Open { chat, draft: String::new(), was_busy: false });
        }
        ctx.memory_mut(|m| m.request_focus(view::composer_id()));
    }

    fn add_folder(&mut self, ctx: &egui::Context) {
        let Some(dir) = rfd::FileDialog::new().set_title("Choose a project folder").pick_folder() else { return };
        if let Err(e) = store::list_project(&dir, true) {
            self.say(e, true);
        }
        self.settings = store::Settings::load();
        self.new_conversation(Some(&dir), ctx);
    }

    fn send(&mut self, text: String) {
        let o = &mut self.open[self.current];
        if o.chat.dir.is_none() && !o.chat.is_loose() && session::trust(&o.chat.cwd).is_none() {
            self.dialog = Some(Dialog::Trust { cwd: o.chat.cwd.clone(), message: text });
            return;
        }
        let first = o.chat.dir.is_none();
        if let Err(e) = o.chat.send(&text, self.notify.clone()) {
            o.draft = text;
            self.say(e, true);
            return;
        }
        // worked in again: a folder taken off the list is a project of the sidebar again (as server.py)
        let cwd = o.chat.cwd.to_string_lossy().into_owned();
        if first && o.chat.project && self.settings.projects.hidden.contains(&cwd) {
            let _ = store::list_project(Path::new(&cwd), true);
            self.settings = store::Settings::load();
        }
        self.refresh();
    }

    fn models_for(&mut self, provider: &str, force: bool) {
        if !force && (self.models.contains_key(provider) || self.model_jobs.contains_key(provider)) {
            return;
        }
        let ctx = self.notify.clone();
        let job = Job::run(&["models", "--provider", provider], None, move || ctx());
        self.model_jobs.insert(provider.to_string(), job);
        let list = self.models.entry(provider.to_string()).or_default();
        list.loading = true;
        list.error = None;
    }

    fn check_status(&mut self) {
        let ctx = self.notify.clone();
        self.status = Some(Job::run(&["status"], None, move || ctx()));
    }

    /// Collect finished background work.
    fn poll(&mut self) {
        let mut ended = false;
        let shown = self.current;
        for (i, o) in self.open.iter_mut().enumerate() {
            o.chat.poll();
            if o.was_busy && !o.chat.busy() {
                ended = true;
                if i != shown {
                    if let Some(d) = &o.chat.dir {
                        self.unread.insert(d.clone());
                    }
                }
            }
            o.was_busy = o.chat.busy();
        }
        if ended || util::now() - self.refreshed > 5.0 {
            self.refresh();
        }
        let done: Vec<String> =
            self.model_jobs.iter().filter(|(_, j)| j.finished().is_some()).map(|(p, _)| p.clone()).collect();
        for p in done {
            let Some(out) = self.model_jobs.remove(&p).and_then(|j| j.finished()) else { continue };
            let list = self.models.entry(p).or_default();
            list.loading = false;
            if out.ok {
                list.models = jobs::parse_models(&out.stdout);
                list.error = None;
            } else {
                list.error = Some(out.text());
            }
        }
        if self.status.as_ref().and_then(Job::finished).is_some() {
            self.status = None;
            self.signed_in = auth::Store::default().has_login();
            self.saved_keys = auth::Store::default().api_keys().keys().cloned().collect();
        }
        if let Some((out, what)) = self.login.as_ref().and_then(|(j, w)| j.finished().map(|o| (o, *w))) {
            self.login = None;
            self.say(if out.text().is_empty() { format!("{what}: done") } else { out.text() }, !out.ok);
            self.models.clear();
            self.check_status();
        }
    }

    fn act(&mut self, actions: Vec<Action>, ctx: &egui::Context) {
        for a in actions {
            let i = self.current;
            match a {
                Action::Send(text) => self.send(text),
                Action::Stop => self.open[i].chat.stop(),
                Action::Model(m) => {
                    if let Err(e) = self.open[i].chat.set_model(&m) {
                        self.say(e, true);
                    }
                }
                Action::Effort(e) => {
                    if let Err(e) = self.open[i].chat.set_effort(&e) {
                        self.say(e, true);
                    }
                }
                Action::RefreshModels => {
                    let p = self.open[i].chat.provider();
                    self.models_for(&p, true);
                }
                Action::OpenSettings => self.open_settings(),
                Action::Fork(dir) => self.fork(&dir),
                Action::WorkIn(dir) => self.new_conversation(dir.as_deref(), ctx),
                Action::AddFolder => self.add_folder(ctx),
            }
        }
    }

    fn fork(&mut self, dir: &Path) {
        match session::fork(dir) {
            Ok(new) => {
                self.refresh();
                self.show_session(&new);
            }
            Err(e) => self.say(e, true),
        }
    }

    fn open_settings(&mut self) {
        self.dialog = Some(Dialog::Settings);
        self.check_status();
    }

    // ---- the sidebar --------------------------------------------------------------------------------------------

    fn sidebar(&mut self, ui: &mut Ui, p: &Palette) {
        let ctx = ui.ctx().clone();
        if MAC {
            drag_area(ui, Rect::from_min_size(ui.max_rect().min - egui::vec2(12.0, 46.0), egui::vec2(SIDEBAR, 40.0)));
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        // the brand (`.brand`): the logo, and the button that folds the sidebar away
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            ui.add(icons::logo(p.dark, 27.0));
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if view::icon_button(ui, "side", 16.0, 28.0, p.muted, "Hide the sidebar").clicked() {
                    self.sidebar = false;
                }
            });
        });
        ui.add_space(14.0);
        if nav_row(ui, "plus", "New conversation", "⌘N", NavLook::Primary, p).clicked() {
            let here = self.here();
            self.new_conversation(here.as_deref(), &ctx);
        }
        ui.add_space(3.0);
        match self.search.as_mut() {
            None => {
                if nav_row(ui, "search", "Search", "⌘K", NavLook::Plain, p).clicked() {
                    self.search = Some(String::new());
                    ctx.memory_mut(|m| m.request_focus(Id::unique("search")));
                }
            }
            Some(q) => {
                let r = Frame::new()
                    .fill(p.raised)
                    .stroke(Stroke::new(1.0, p.muted))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            icons::icon(ui, "search", 16.0, p.muted);
                            ui.add_space(4.0);
                            ui.add(
                                egui::TextEdit::singleline(q)
                                    .id(Id::unique("search"))
                                    .hint_text(RichText::new("Search conversations").color(p.faint))
                                    .font(theme::font(13.0))
                                    .frame(Frame::new())
                                    .desired_width(f32::INFINITY),
                            )
                        })
                        .inner
                    })
                    .inner;
                if r.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
                    self.search = None;
                }
            }
        }
        ui.add_space(16.0);
        // the projects
        let query = self.search.clone().unwrap_or_default();
        let shown_cwd = (!self.chat().is_loose()).then(|| self.chat().cwd.clone());
        let mut groups =
            store::filter(store::projects(&self.sessions, &self.settings.projects, shown_cwd.as_deref()), &query);
        let loose = store::loose(&self.sessions);
        let loose_group = store::Project { path: None, name: "No project".into(), sessions: loose, missing: false };
        if let Some(g) = store::filter(vec![loose_group], &query).pop().filter(|g| !g.sessions.is_empty()) {
            groups.push(g);
        }
        let mut clicked: Option<Click> = None;
        if section_head(ui, "Projects", p) {
            clicked = Some(Click::AddFolder);
        }
        let current = self.chat().dir.clone();
        let busy: HashSet<PathBuf> =
            self.open.iter().filter(|o| o.chat.busy()).filter_map(|o| o.chat.dir.clone()).collect();
        let drafts: HashSet<PathBuf> = self
            .open
            .iter()
            .filter(|o| !o.draft.trim().is_empty() && !o.chat.busy())
            .filter_map(|o| o.chat.dir.clone())
            .collect();
        let now = util::now();
        let foot = 44.0;
        ScrollArea::vertical().max_height((ui.available_height() - foot).max(60.0)).auto_shrink([false, false]).show(
            ui,
            |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                if groups.is_empty() {
                    let text = if query.is_empty() { "Add a folder with + to start." } else { "Nothing found." };
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        ui.label(RichText::new(text).font(theme::font(13.0)).color(p.faint));
                    });
                }
                for (gi, g) in groups.iter().enumerate() {
                    let key = g.path.as_ref().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
                    let fold_id = Id::unique(("folded", &key));
                    let folded = query.is_empty() && ui.ctx().data(|d| d.get_temp::<bool>(fold_id).unwrap_or(false));
                    let here = g.path.is_some() && g.path == shown_cwd;
                    let sign = if folded { folded_sign(g, &busy, &self.unread) } else { None };
                    match project_head(ui, g, folded, here, sign, gi, p) {
                        Some(HeadClick::Toggle) => {
                            ui.ctx().data_mut(|d| d.insert_temp(fold_id, !folded));
                        }
                        Some(HeadClick::New) => clicked = Some(Click::New(g.path.clone())),
                        Some(HeadClick::Reveal) => {
                            if let Some(x) = &g.path {
                                reveal(x);
                            }
                        }
                        Some(HeadClick::Remove) => clicked = g.path.clone().map(Click::Remove),
                        None => {}
                    }
                    if !folded {
                        let all = self.unfolded.contains(&key) || !query.is_empty();
                        let n = if all { g.sessions.len() } else { g.sessions.len().min(store::MAX_LISTED) };
                        for r in &g.sessions[..n] {
                            let state = RowState {
                                current: current.as_deref() == Some(r.dir.as_path()),
                                busy: busy.contains(&r.dir),
                                unread: self.unread.contains(&r.dir),
                                draft: drafts.contains(&r.dir),
                            };
                            if let Some(c) = session_row(ui, r, state, now, p) {
                                clicked = Some(c);
                            }
                        }
                        if g.sessions.is_empty() {
                            note_row(ui, "No sessions yet", p);
                        } else if n < g.sessions.len() {
                            let more = format!("Show all {}", g.sessions.len());
                            if note_row(ui, &more, p).clicked() {
                                self.unfolded.insert(key.clone());
                            }
                        }
                    }
                    ui.add_space(6.0);
                }
                ui.add_space(8.0);
            },
        );
        // the foot (`.side-foot`): Settings
        ui.with_layout(egui::Layout::bottom_up(Align::Min), |ui| {
            let (rect, r) = ui.allocate_exact_size(egui::vec2(110.0, 34.0), Sense::click());
            let hot = r.hovered();
            if hot {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            icons::paint(
                ui,
                Rect::from_center_size(rect.left_center() + egui::vec2(18.0, 0.0), egui::vec2(16.0, 16.0)),
                "gear",
                16.0,
                p.muted,
            );
            ui.painter().text(
                rect.left_center() + egui::vec2(36.0, 0.0),
                egui::Align2::LEFT_CENTER,
                "Settings",
                theme::font(13.0),
                if hot { p.ink } else { p.soft },
            );
            if r.clicked() {
                clicked = Some(Click::Settings);
            }
        });
        match clicked {
            Some(Click::Open(d)) => self.show_session(&d),
            Some(Click::New(d)) => self.new_conversation(d.as_deref(), &ctx),
            Some(Click::AddFolder) => self.add_folder(&ctx),
            Some(Click::Remove(d)) => {
                if let Err(e) = store::list_project(&d, false) {
                    self.say(e, true);
                }
                self.settings = store::Settings::load();
            }
            Some(Click::Settings) => self.open_settings(),
            Some(Click::Menu(dir, title, what)) => self.session_action(&dir, &title, what),
            None => {}
        }
    }

    fn session_action(&mut self, dir: &Path, title: &str, what: MenuItem) {
        match what {
            MenuItem::Rename => self.dialog = Some(Dialog::Rename { dir: dir.to_path_buf(), text: title.to_string() }),
            MenuItem::Pin(on) => match set_flag(dir, "pinned", on) {
                Ok(()) => self.refresh(),
                Err(e) => self.say(e, true),
            },
            MenuItem::Archive => match set_flag(dir, "archived", true) {
                Ok(()) => self.refresh(),
                Err(e) => self.say(e, true),
            },
            MenuItem::Fork => self.fork(dir),
            MenuItem::Export => {
                let name = format!("{}.md", dir.file_name().unwrap_or_default().to_string_lossy());
                if let Some(target) = rfd::FileDialog::new().set_file_name(name).save_file() {
                    match std::fs::write(&target, session::export_markdown(dir, 60)) {
                        Ok(()) => self.say(format!("Exported to {}", target.display()), false),
                        Err(e) => self.say(e.to_string(), true),
                    }
                }
            }
            MenuItem::Reveal => reveal(dir),
            MenuItem::Trash => self.dialog = Some(Dialog::Delete { dir: dir.to_path_buf(), title: title.to_string() }),
        }
    }

    // ---- the main area ------------------------------------------------------------------------------------------

    /// The header (`#head`): the project above the title, and the conversation's menu.
    fn header(&mut self, ui: &mut Ui, p: &Palette) {
        if MAC {
            drag_area(ui, ui.max_rect());
        }
        let chat = self.chat();
        let project = if chat.is_loose() || !chat.project {
            String::new()
        } else {
            chat.cwd.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        };
        let started = chat.dir.is_some();
        let title = if chat.title.is_empty() { "New conversation".to_string() } else { chat.title.clone() };
        let dir = chat.dir.clone();
        let pinned = dir.as_deref().is_some_and(|d| flag_of(d, "pinned"));
        let mut chosen: Option<MenuItem> = None;
        let rect = ui.max_rect();
        let mut left = rect.left();
        ui.horizontal_centered(|ui| {
            if !self.sidebar {
                if MAC {
                    ui.add_space(70.0);
                }
                if view::icon_button(ui, "side", 16.0, 28.0, p.muted, "Show the sidebar").clicked() {
                    self.sidebar = true;
                }
                left = ui.cursor().left() + 8.0;
            }
            if dir.is_some() {
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    let r = view::icon_button(ui, "moreVertical", 16.0, 28.0, p.muted, "");
                    view::menu(&r, p).width(220.0).show(|ui| {
                        chosen = session_menu(ui, pinned);
                    });
                });
            }
        });
        // the project over the title, both centred on the header's middle (`.head-context`)
        let width = (rect.right() - left - 48.0).max(80.0);
        let title_g = ui.fonts_mut(|f| {
            f.layout_job(egui::text::LayoutJob {
                wrap: egui::text::TextWrapping::truncate_at_width(width),
                ..egui::text::LayoutJob::single_section(
                    title.clone(),
                    egui::TextFormat::simple(theme::font_medium(14.0), p.ink),
                )
            })
        });
        let crumb = (started && !project.is_empty())
            .then(|| ui.fonts_mut(|f| f.layout_no_wrap(project.clone(), theme::font(11.0), p.muted)));
        let height = title_g.size().y + crumb.as_ref().map_or(0.0, |c| c.size().y + 2.0);
        let mut y = rect.center().y - height / 2.0;
        if let Some(c) = crumb {
            let h = c.size().y;
            ui.painter().galley(egui::pos2(left, y), c, p.muted);
            y += h + 2.0;
        }
        ui.painter().galley(egui::pos2(left, y), title_g, p.ink);
        if let (Some(what), Some(dir)) = (chosen, dir) {
            self.session_action(&dir, &title, what);
        }
    }

    /// A conversation not started yet (`.welcome`): the logo, the tagline, the folder, and the composer, centred.
    fn welcome(&mut self, ui: &mut Ui, models: &ModelList, actions: &mut Vec<Action>, p: &Palette) {
        let height = 86.0 + 22.0 + 52.0 + 40.0 + 30.0 + 26.0 + 130.0;
        ui.add_space(((ui.available_height() - height) / 2.0 - 20.0).max(16.0));
        ui.vertical_centered(|ui| {
            ui.add(icons::logo(p.dark, 86.0));
            ui.add_space(22.0);
            ui.add(icons::tagline(52.0));
            ui.add_space(40.0);
            self.work_in(ui, actions, p);
        });
        ui.add_space(26.0);
        view::column(ui, 32.0, |ui| {
            let o = &mut self.open[self.current];
            view::composer(ui, &o.chat, &mut o.draft, models, actions);
        });
    }

    /// "Work in textkit ⌄" (`.welcome .where`): the folder of the conversation, and the others to choose from.
    fn work_in(&mut self, ui: &mut Ui, actions: &mut Vec<Action>, p: &Palette) {
        let chat = self.chat();
        let loose = chat.is_loose();
        let name = if loose {
            "no project".to_string()
        } else {
            chat.cwd.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        };
        let lead = ui.fonts_mut(|f| f.layout_no_wrap("Work in ".into(), theme::font(14.5), p.muted));
        let bold = ui.fonts_mut(|f| f.layout_no_wrap(name, theme::font_semibold(14.5), p.ink));
        let w = 16.0 + 8.0 + lead.size().x + bold.size().x + 8.0 + 13.0 + 28.0;
        let (rect, r) = ui.allocate_exact_size(egui::vec2(w, 30.0), Sense::click());
        if r.hovered() {
            ui.painter().rect_filled(rect, 8.0, p.hover);
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let cy = rect.center().y;
        let mut x = rect.left() + 14.0;
        icons::paint(
            ui,
            Rect::from_center_size(egui::pos2(x + 8.0, cy), egui::vec2(16.0, 16.0)),
            "folder",
            16.0,
            p.soft,
        );
        x += 24.0;
        let lw = lead.size().x;
        ui.painter().galley(egui::pos2(x, cy - lead.size().y / 2.0), lead, p.muted);
        x += lw;
        let bw = bold.size().x;
        ui.painter().galley(egui::pos2(x, cy - bold.size().y / 2.0), bold, p.ink);
        x += bw + 8.0;
        icons::paint(
            ui,
            Rect::from_center_size(egui::pos2(x + 6.5, cy), egui::vec2(13.0, 13.0)),
            "down",
            13.0,
            p.faint,
        );
        let r = r.on_hover_text(if loose {
            "A folder of its own, made for this conversation".into()
        } else {
            chat.cwd.display().to_string()
        });
        let current = (!loose).then(|| chat.cwd.clone());
        let projects = store::projects(&self.sessions, &self.settings.projects, current.as_deref());
        view::menu(&r, p).width(280.0).show(|ui| {
            for g in projects.iter().filter(|g| !g.missing) {
                let Some(path) = &g.path else { continue };
                if view::menu_row(ui, &g.name, current.as_ref() == Some(path), p.ink)
                    .on_hover_text(path.display().to_string())
                    .clicked()
                {
                    actions.push(Action::WorkIn(Some(path.clone())));
                    ui.close();
                }
            }
            if view::menu_row(ui, "No project", loose, p.ink).clicked() {
                actions.push(Action::WorkIn(None));
                ui.close();
            }
            hairline(ui, p);
            if view::menu_row(ui, "Choose a folder…", false, p.soft).clicked() {
                actions.push(Action::AddFolder);
                ui.close();
            }
        });
    }

    // ---- dialogs ------------------------------------------------------------------------------------------------

    fn dialogs(&mut self, ui: &mut Ui, p: &Palette) {
        let Some(dialog) = self.dialog.take() else { return };
        let ctx = ui.ctx().clone();
        let mut keep = true;
        let frame = Frame::new()
            .fill(p.raised)
            .stroke(Stroke::new(1.0, p.hair))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(22, 20))
            .shadow(egui::Shadow { offset: [0, 10], blur: 30, spread: 0, color: Color32::from_black_alpha(60) });
        let modal = egui::Modal::new(Id::unique("dialog")).frame(frame);
        let dialog = match dialog {
            Dialog::Rename { dir, mut text } => {
                let r = modal.show(&ctx, |ui| {
                    ui.set_width(436.0);
                    title(ui, "Rename the conversation", p);
                    let edit = ui.add(
                        egui::TextEdit::singleline(&mut text)
                            .font(theme::font(14.0))
                            .margin(Margin::symmetric(10, 7))
                            .desired_width(f32::INFINITY),
                    );
                    edit.request_focus();
                    ui.add_space(16.0);
                    button_row(ui, |ui| {
                        let save = button(ui, "Rename", true, p) || ui.input(|i| i.key_pressed(Key::Enter));
                        if button(ui, "Cancel", false, p) {
                            keep = false;
                        }
                        if save && !text.trim().is_empty() {
                            match session::set_title(&dir, text.trim()) {
                                Ok(()) => {
                                    for o in &mut self.open {
                                        if o.chat.dir.as_deref() == Some(dir.as_path()) {
                                            o.chat.title = text.trim().to_string();
                                        }
                                    }
                                    self.refresh();
                                }
                                Err(e) => self.say(e.to_string(), true),
                            }
                            keep = false;
                        }
                    });
                });
                if r.should_close() {
                    keep = false;
                }
                Dialog::Rename { dir, text }
            }
            Dialog::Delete { dir, title: name } => {
                let r = modal.show(&ctx, |ui| {
                    ui.set_width(436.0);
                    title(ui, "Move to the trash?", p);
                    let trash = auth::home().join("trash");
                    let text = format!("“{name}” goes to {}. You can move it back from there.", trash.display());
                    body(ui, &text, p);
                    ui.add_space(16.0);
                    button_row(ui, |ui| {
                        let go = button(ui, "Move to the trash", true, p);
                        if button(ui, "Cancel", false, p) {
                            keep = false;
                        }
                        if go {
                            let working =
                                self.open.iter().any(|o| o.chat.dir.as_deref() == Some(&*dir) && o.chat.busy());
                            if working {
                                self.say("The model is working in it. Stop it first.", true);
                            } else {
                                match session::trash(&dir) {
                                    Ok(_) => {
                                        // the conversation shown is replaced by a new one in its folder
                                        let here = self.here();
                                        self.open.retain(|o| o.chat.dir.as_deref() != Some(dir.as_path()));
                                        let chat = match &here {
                                            Some(c) => Chat::new_in(c, true),
                                            None => Chat::new_loose(Default::default()),
                                        };
                                        self.open.push(Open { chat, draft: String::new(), was_busy: false });
                                        self.current = self.open.len() - 1;
                                        self.refresh();
                                    }
                                    Err(e) => self.say(e, true),
                                }
                            }
                            keep = false;
                        }
                    });
                });
                if r.should_close() {
                    keep = false;
                }
                Dialog::Delete { dir, title: name }
            }
            Dialog::Trust { cwd, message } => {
                let mut answer: Option<bool> = None;
                let r = modal.show(&ctx, |ui| {
                    ui.set_width(436.0);
                    title(ui, "Do you trust the files in this folder?", p);
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(p.side)
                        .stroke(Stroke::new(1.0, p.hair))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::symmetric(11, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                icons::icon(ui, "folder", 15.0, p.muted);
                                let path = session::project_key(&cwd);
                                let shown = short_path(&path);
                                let text = RichText::new(shown).font(theme::mono(12.5)).color(p.soft);
                                ui.add(egui::Label::new(text).wrap()).on_hover_text(path);
                            });
                        });
                    ui.add_space(8.0);
                    body(
                        ui,
                        "Either way, commands run with your permissions: Freehand has no sandbox. \
                         Use a container for code you do not trust.",
                        p,
                    );
                    ui.add_space(14.0);
                    ui.spacing_mut().item_spacing.y = 6.0;
                    if choice(ui, "Yes, I trust this folder", "Its AGENTS.md and project skills are loaded", p) {
                        answer = Some(true);
                    }
                    if choice(ui, "No", "Its AGENTS.md and project skills are left out", p) {
                        answer = Some(false);
                    }
                });
                if r.should_close() {
                    keep = false;
                }
                if let Some(trusted) = answer {
                    keep = false;
                    match session::set_trust(&cwd, trusted) {
                        Ok(()) => self.send(message.clone()),
                        Err(e) => self.say(e, true),
                    }
                }
                Dialog::Trust { cwd, message }
            }
            Dialog::Settings => {
                let r = modal.show(&ctx, |ui| self.settings_page(ui, &mut keep, p));
                if r.should_close() {
                    keep = false;
                }
                Dialog::Settings
            }
        };
        if keep && self.dialog.is_none() {
            self.dialog = Some(dialog);
        }
    }

    /// Settings (`.settings`): grouped rows, each a label on the left and its control on the right.
    fn settings_page(&mut self, ui: &mut Ui, keep: &mut bool, p: &Palette) {
        ui.set_width(560.0);
        ui.allocate_ui_with_layout(egui::vec2(560.0, 30.0), egui::Layout::left_to_right(Align::Center), |ui| {
            ui.label(RichText::new("Settings").font(theme::font_semibold(15.5)).color(p.ink));
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if view::icon_button(ui, "close", 16.0, 28.0, p.muted, "Close (Esc)").clicked() {
                    *keep = false;
                }
            });
        });
        // the dialog stays inside the window: its head stays, the rest scrolls
        let room = (ui.ctx().content_rect().height() - 64.0 - 40.0 - 30.0).max(160.0);
        ScrollArea::vertical().max_height(room).auto_shrink([false, true]).show(ui, |ui| {
            ui.set_width(560.0);
            self.settings_body(ui, p);
        });
    }

    fn settings_body(&mut self, ui: &mut Ui, p: &Palette) {
        group_label(ui, "Appearance", p);
        group(ui, p, |ui| {
            let mut theme_choice = self.settings.theme.clone();
            setting_row(ui, "Theme", p, |ui| {
                segmented(ui, &mut theme_choice, &[("system", "System"), ("light", "Light"), ("dark", "Dark")], p)
            });
            if theme_choice != self.settings.theme {
                match session::save_setting("web_theme", json!(theme_choice)) {
                    Ok(()) => {
                        theme::apply(ui.ctx(), &theme_choice);
                        self.settings.theme = theme_choice;
                    }
                    Err(e) => self.say(e, true),
                }
            }
            hairline(ui, p);
            let mut thinking = self.settings.thinking.clone();
            setting_row(ui, "Thinking", p, |ui| {
                segmented(ui, &mut thinking, &[("off", "Off"), ("titles", "Titles"), ("full", "Full")], p)
            });
            if thinking != self.settings.thinking {
                match session::save_setting("show_thinking", json!(thinking)) {
                    Ok(()) => self.settings.thinking = thinking,
                    Err(e) => self.say(e, true),
                }
            }
        });
        group_label(ui, "ChatGPT", p);
        let working = self.login.is_some();
        group(ui, p, |ui| {
            let detail = chatgpt_detail(auth::Store::default().active().filter(|_| self.signed_in));
            detail_row(ui, "ChatGPT plan", &detail, p, |ui| {
                ui.add_enabled_ui(!working, |ui| {
                    let (label, args, what) = chatgpt_action(self.signed_in);
                    if button(ui, label, false, p) {
                        let ctx = self.notify.clone();
                        self.login = Some((Job::run(args, None, move || ctx()), what));
                    }
                });
            });
        });
        if let Some((_, what)) = &self.login {
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                ui.add(egui::Spinner::new().size(12.0).color(p.faint));
                let text =
                    if *what == "ChatGPT sign-in" { "Finish the sign-in in your browser…" } else { "Working…" };
                ui.label(RichText::new(text).font(theme::font(12.5)).color(p.muted));
            });
        }
        group_label(ui, "API keys", p);
        group(ui, p, |ui| {
            let env_set = |name: &str| std::env::var(name).is_ok_and(|v| !v.is_empty());
            let saved_keys = self.saved_keys.clone();
            let has_key = |i: usize| key_state(KEY_SERVICES[i].3, &saved_keys, env_set) != KeyState::Missing;
            for i in listed_services(self.key_open, has_key) {
                let (service, label, _, env) = KEY_SERVICES[i];
                let state = key_state(env, &self.saved_keys, env_set);
                let typing = self.key_open == Some(i);
                let note = match state {
                    KeyState::Saved => "Key saved".to_string(),
                    KeyState::Environment => format!("From {env}"),
                    KeyState::Missing => "No key".to_string(),
                };
                detail_row(ui, label, &note, p, |ui| {
                    ui.add_enabled_ui(!working, |ui| match state {
                        KeyState::Saved => {
                            if button(ui, "Remove", false, p) {
                                let ctx = self.notify.clone();
                                self.login = Some((Job::run(&["logout", service], None, move || ctx()), "API key"));
                            }
                        }
                        _ if typing => {}
                        _ => {
                            if button(ui, "Add a key", false, p) {
                                self.key_open = Some(i);
                                self.key_text.clear();
                            }
                        }
                    });
                });
                if typing {
                    self.key_form(ui, i, working, p);
                }
                hairline(ui, p);
            }
            detail_row(ui, "More services", "Groq, xAI, Mistral, Bedrock, Azure, Kimi, Qwen…", p, |ui| {
                let mut pick: Option<usize> = None;
                egui::ComboBox::from_id_salt("key-service")
                    .selected_text(RichText::new("Choose…").font(theme::font(13.0)))
                    .width(190.0)
                    .show_ui(ui, |ui| {
                        for (i, s) in KEY_SERVICES.iter().enumerate().filter(|(i, _)| !is_common(*i)) {
                            if ui.selectable_label(false, s.1).clicked() {
                                pick = Some(i);
                            }
                        }
                    });
                if let Some(i) = pick {
                    self.key_open = Some(i);
                    self.key_text.clear();
                }
            });
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            let note = "Claude models need an Anthropic API key: Anthropic has no sign-in. \
                        Keys are saved in auth.json in Freehand's folder, readable only by you.";
            ui.add(egui::Label::new(RichText::new(note).font(theme::font(12.0)).color(p.faint)).wrap());
            ui.add_space(8.0);
        });
        ui.add_space(14.0);
        let about = format!(
            "Freehand {} (Rust) · sessions and settings in {}",
            crate::runtime::agent::RUST_VERSION,
            auth::home().display()
        );
        ui.label(RichText::new(about).font(theme::font(11.5)).color(p.faint));
    }
}

impl App {
    /// The key of KEY_SERVICES[*i*] being typed: the field, Save and Cancel, and whether new conversations use it.
    fn key_form(&mut self, ui: &mut Ui, i: usize, working: bool, p: &Palette) {
        let (service, _, _, env) = KEY_SERVICES[i];
        ui.horizontal(|ui| {
            ui.add_space(14.0);
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.key_text)
                    .password(true)
                    .hint_text(RichText::new(env).color(p.faint))
                    .font(theme::font(13.0))
                    .margin(Margin::symmetric(10, 6))
                    .desired_width(ui.available_width() - 190.0),
            );
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(14.0);
                ui.spacing_mut().item_spacing.x = 8.0;
                let ready = !self.key_text.trim().is_empty() && !working;
                let save = ui.add_enabled_ui(ready, |ui| button(ui, "Save", true, p)).inner || (enter && ready);
                if button(ui, "Cancel", false, p) {
                    self.key_open = None;
                    self.key_text.clear();
                }
                if save {
                    let mut args = vec!["login", service];
                    if self.key_default {
                        args.push("--default");
                    }
                    // the key goes to the child on its standard input, never on its command line
                    let key = std::mem::take(&mut self.key_text).trim().to_string();
                    let ctx = self.notify.clone();
                    self.login = Some((Job::run(&args, Some(key), move || ctx()), "API key"));
                    self.key_open = None;
                }
            });
        });
        ui.horizontal(|ui| {
            ui.add_space(14.0);
            ui.checkbox(&mut self.key_default, RichText::new("Use it for new conversations").font(theme::font(13.0)));
        });
        ui.add_space(4.0);
    }
}

/// The KEY_SERVICES always listed in the settings; the rest are under "More services".
const COMMON_SERVICES: &[&str] = &["openai", "anthropic", "openrouter", "gemini", "deepseek"];

fn is_common(i: usize) -> bool {
    COMMON_SERVICES.contains(&KEY_SERVICES[i].0)
}

#[derive(Debug, PartialEq)]
enum KeyState {
    /// saved in auth.json
    Saved,
    /// not saved, but set in the environment
    Environment,
    Missing,
}

/// Where the key named *env* comes from.
fn key_state(env: &str, saved: &HashSet<String>, env_set: impl Fn(&str) -> bool) -> KeyState {
    if saved.contains(env) {
        KeyState::Saved
    } else if env_set(env) {
        KeyState::Environment
    } else {
        KeyState::Missing
    }
}

/// The services the settings list, as indexes into KEY_SERVICES: the common ones, then every other one that has a
/// key, then the one whose key is being typed.
fn listed_services(open: Option<usize>, has_key: impl Fn(usize) -> bool) -> Vec<usize> {
    let (mut list, others): (Vec<usize>, Vec<usize>) = (0..KEY_SERVICES.len()).partition(|i| is_common(*i));
    list.extend(others.into_iter().filter(|i| has_key(*i)));
    if let Some(i) = open.filter(|i| !list.contains(i)) {
        list.push(i);
    }
    list
}

#[derive(Clone, Copy, PartialEq)]
enum MenuItem {
    Rename,
    Pin(bool),
    Archive,
    Fork,
    Export,
    Reveal,
    Trash,
}

enum Click {
    Open(PathBuf),
    New(Option<PathBuf>),
    AddFolder,
    Remove(PathBuf),
    Settings,
    Menu(PathBuf, String, MenuItem),
}

enum HeadClick {
    Toggle,
    New,
    Reveal,
    Remove,
}

#[derive(Clone, Copy)]
struct RowState {
    current: bool,
    busy: bool,
    unread: bool,
    draft: bool,
}

#[derive(PartialEq)]
enum NavLook {
    Primary,
    Plain,
}

/// A conversation's menu (rename, pin, fork, export, …); the item chosen, if any.
fn session_menu(ui: &mut Ui, pinned: bool) -> Option<MenuItem> {
    let p = theme::pal(ui);
    let mut chosen = None;
    let items: [(&str, MenuItem); 6] = [
        ("Rename…", MenuItem::Rename),
        (if pinned { "Unpin" } else { "Pin" }, MenuItem::Pin(!pinned)),
        ("Fork into a new conversation", MenuItem::Fork),
        ("Export as Markdown…", MenuItem::Export),
        ("Show the session folder", MenuItem::Reveal),
        ("Archive", MenuItem::Archive),
    ];
    for (text, item) in items {
        if view::menu_row(ui, text, false, p.ink).clicked() {
            chosen = Some(item);
            ui.close();
        }
    }
    hairline(ui, &p);
    if view::menu_row(ui, "Move to the trash…", false, p.red).clicked() {
        chosen = Some(MenuItem::Trash);
        ui.close();
    }
    chosen
}

/// A row of the sidebar's first buttons (`.new`, `.nav-action`): icon, words, and the key that does the same.
fn nav_row(ui: &mut Ui, icon: &str, text: &str, kbd: &str, look: NavLook, p: &Palette) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 36.0), Sense::click());
    let primary = look == NavLook::Primary;
    let fill = if primary { Some(if r.hovered() { p.hover } else { p.press }) } else { r.hovered().then_some(p.hover) };
    if let Some(f) = fill {
        ui.painter().rect_filled(rect, 8.0, f);
    }
    if r.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let cy = rect.center().y;
    icons::paint(
        ui,
        Rect::from_center_size(egui::pos2(rect.left() + 18.0, cy), egui::vec2(16.0, 16.0)),
        icon,
        16.0,
        p.muted,
    );
    let (font, color) = if primary {
        (theme::font_medium(13.0), p.ink)
    } else {
        (theme::font(13.0), if r.hovered() { p.ink } else { p.soft })
    };
    ui.painter().text(egui::pos2(rect.left() + 36.0, cy), egui::Align2::LEFT_CENTER, text, font, color);
    ui.painter().text(egui::pos2(rect.right() - 10.0, cy), egui::Align2::RIGHT_CENTER, kbd, theme::mono(11.0), p.faint);
    r
}

/// The heading of the projects (`.side-head`), with + to add a folder; true when + was clicked.
fn section_head(ui: &mut Ui, text: &str, p: &Palette) -> bool {
    let mut add = false;
    ui.horizontal(|ui| {
        ui.set_height(30.0);
        ui.add_space(8.0);
        ui.label(RichText::new(text).font(theme::font_medium(11.5)).color(p.faint));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            add = view::icon_button(ui, "plus", 15.0, 24.0, p.muted, "Add a project folder").clicked();
        });
    });
    add
}

/// What a folded group says about its rows, which are out of sight: (working, tooltip). Working takes priority over
/// finished but unread.
fn folded_sign(g: &store::Project, busy: &HashSet<PathBuf>, unread: &HashSet<PathBuf>) -> Option<(bool, String)> {
    let count = |set: &HashSet<PathBuf>| g.sessions.iter().filter(|r| set.contains(&r.dir)).count();
    let plural = |n: usize| if n == 1 { "1 conversation".to_string() } else { format!("{n} conversations") };
    match (count(busy), count(unread)) {
        (0, 0) => None,
        (0, fresh) => Some((false, format!("{} finished since you last looked", plural(fresh)))),
        (working, _) => Some((true, format!("{} working", plural(working)))),
    }
}

/// The dot of a conversation at work, or of one that finished unseen.
fn activity_dot(ui: &Ui, at: egui::Pos2, radius: f32, working: bool, p: &Palette) {
    let color = if working {
        // the logo's colours flowing through the dot
        let t = ui.input(|i| i.time) as f32;
        let k = (t / 2.6).fract() * (theme::SPECTRUM.len() - 1) as f32;
        let (a, b) = (k.floor() as usize, (k.floor() as usize + 1).min(theme::SPECTRUM.len() - 1));
        ui.ctx().request_repaint_after(Duration::from_millis(60));
        theme::SPECTRUM[a].lerp_to_gamma(theme::SPECTRUM[b], k.fract())
    } else {
        p.ok
    };
    ui.painter().circle_filled(at, radius, color);
}

/// A project's line (`.proj-head`): its folder and name; on hover, a new conversation and a menu.
fn project_head(
    ui: &mut Ui,
    g: &store::Project,
    folded: bool,
    here: bool,
    sign: Option<(bool, String)>,
    i: usize,
    p: &Palette,
) -> Option<HeadClick> {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 28.0), Sense::click());
    let hot = r.hovered() || ui.rect_contains_pointer(rect);
    if hot {
        ui.painter().rect_filled(rect, 8.0, p.hover);
    }
    let cy = rect.center().y;
    let icon = if folded || g.path.is_none() { "folder" } else { "folderOpen" };
    let mark = if hot || here { p.soft } else { p.muted };
    icons::paint(
        ui,
        Rect::from_center_size(egui::pos2(rect.left() + 12.5, cy), egui::vec2(15.0, 15.0)),
        icon,
        15.0,
        mark,
    );
    let color = if hot || here { p.ink } else { p.muted };
    let job = egui::text::LayoutJob {
        wrap: egui::text::TextWrapping::truncate_at_width(rect.width() - 90.0),
        ..egui::text::LayoutJob::single_section(
            g.name.clone(),
            egui::TextFormat::simple(theme::font_medium(13.0), color),
        )
    };
    let galley = ui.fonts_mut(|f| f.layout_job(job));
    let name_end = rect.left() + 25.0 + galley.size().x;
    ui.painter().galley(egui::pos2(rect.left() + 25.0, cy - galley.size().y / 2.0), galley, color);
    if let Some((working, text)) = sign {
        let at = egui::pos2(name_end + 10.0, cy);
        activity_dot(ui, at, 4.0, working, p);
        let around = Rect::from_center_size(at, egui::vec2(14.0, 14.0));
        ui.interact(around, r.id.with("sign"), Sense::hover()).on_hover_text(text);
    }
    let mut out = None;
    if hot && g.path.is_some() {
        let mut tools = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_max(egui::pos2(rect.right() - 54.0, rect.top() + 2.0), rect.right_bottom()))
                .layout(egui::Layout::right_to_left(Align::Center)),
        );
        tools.spacing_mut().item_spacing.x = 2.0;
        let more = view::icon_button(&mut tools, "more", 15.0, 24.0, p.muted, "");
        view::menu(&more, p).width(220.0).id(Id::unique(("proj-menu", i))).show(|ui| {
            if view::menu_row(ui, "New conversation", false, p.ink).clicked() {
                out = Some(HeadClick::New);
                ui.close();
            }
            if view::menu_row(ui, "Show in Finder", false, p.ink).clicked() {
                out = Some(HeadClick::Reveal);
                ui.close();
            }
            if view::menu_row(ui, "Remove from the sidebar", false, p.ink).clicked() {
                out = Some(HeadClick::Remove);
                ui.close();
            }
        });
        if view::icon_button(&mut tools, "plus", 15.0, 24.0, p.muted, "New conversation here").clicked() {
            out = Some(HeadClick::New);
        }
    }
    if out.is_none() && r.clicked() {
        out = Some(HeadClick::Toggle);
    }
    if let Some(path) = &g.path {
        r.on_hover_text(path.display().to_string());
    }
    out
}

/// A conversation's line (`#sessions .row`): title and age; a dot while it works or when it finished unseen.
fn session_row(ui: &mut Ui, row: &store::Row, s: RowState, now: f64, p: &Palette) -> Option<Click> {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 29.0), Sense::click());
    let hot = r.hovered() || ui.rect_contains_pointer(rect);
    if s.current {
        ui.painter().rect_filled(rect, 8.0, p.press);
    } else if hot {
        ui.painter().rect_filled(rect, 8.0, p.hover);
    }
    let cy = rect.center().y;
    let dot = egui::pos2(rect.left() + 12.5, cy);
    if s.busy || s.unread {
        activity_dot(ui, dot, 4.5, s.busy, p);
    } else if s.draft {
        icons::paint(ui, Rect::from_center_size(dot, egui::vec2(12.0, 12.0)), "pencil", 12.0, p.muted);
    }
    let title = if row.title.is_empty() { "New conversation" } else { row.title.as_str() };
    let (font, color) = if s.current { (theme::font_medium(13.5), p.ink) } else { (theme::font(13.5), p.soft) };
    let job = egui::text::LayoutJob {
        wrap: egui::text::TextWrapping::truncate_at_width(rect.width() - 24.0 - 44.0),
        ..egui::text::LayoutJob::single_section(title.to_string(), egui::TextFormat::simple(font, color))
    };
    let galley = ui.fonts_mut(|f| f.layout_job(job));
    ui.painter().galley(egui::pos2(rect.left() + 24.0, cy - galley.size().y / 2.0), galley, color);
    let mut out = None;
    if hot {
        let more_rect = Rect::from_center_size(egui::pos2(rect.right() - 15.0, cy), egui::vec2(24.0, 24.0));
        let mut tools = ui.new_child(egui::UiBuilder::new().max_rect(more_rect));
        let more = view::icon_button(&mut tools, "more", 15.0, 24.0, p.muted, "");
        let pinned = flag_of(&row.dir, "pinned");
        view::menu(&more, p).width(220.0).show(|ui| {
            if let Some(item) = session_menu(ui, pinned) {
                out = Some(Click::Menu(row.dir.clone(), row.title.clone(), item));
            }
        });
    } else {
        let age = store::age(now, row.asked);
        ui.painter().text(
            egui::pos2(rect.right() - 8.0, cy),
            egui::Align2::RIGHT_CENTER,
            age,
            theme::font(11.5),
            p.faint,
        );
    }
    if out.is_none() && r.clicked() {
        out = Some(Click::Open(row.dir.clone()));
    }
    if r.secondary_clicked() {
        r.on_hover_text(&row.title);
    }
    out
}

/// "No sessions yet", "Show all 80" (`.proj .none`, `.proj .all`).
fn note_row(ui: &mut Ui, text: &str, p: &Palette) -> egui::Response {
    let (rect, r) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 23.0), Sense::click());
    let color = if r.hovered() && text.starts_with("Show") { p.ink } else { p.faint };
    ui.painter().text(
        rect.left_center() + egui::vec2(24.0, 0.0),
        egui::Align2::LEFT_CENTER,
        text,
        theme::font(12.0),
        color,
    );
    r
}

fn hairline(ui: &mut Ui, p: &Palette) {
    ui.add_space(4.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(1.0, p.hair));
    ui.add_space(4.0);
}

/// A path with the home folder as "~" (app.js `short`).
fn short_path(path: &str) -> String {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && path.starts_with(&home) => format!("~{}", &path[home.len()..]),
        _ => path.to_string(),
    }
}

/// A dialog's title (`dialog h2`).
fn title(ui: &mut Ui, text: &str, p: &Palette) {
    ui.label(RichText::new(text).font(theme::font_semibold(15.5)).color(p.ink));
    ui.add_space(6.0);
}

/// A dialog's text (`dialog p`).
fn body(ui: &mut Ui, text: &str, p: &Palette) {
    ui.add(egui::Label::new(RichText::new(text).font(theme::font(13.0)).color(p.muted)).wrap());
}

/// Buttons on the right of a dialog (`dialog .row`), first the one that does it. A row of its own height: a
/// right-to-left layout alone takes all the height left, and a modal grows to the screen's.
fn button_row(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let size = egui::vec2(ui.available_width(), 32.0);
    ui.allocate_ui_with_layout(size, egui::Layout::right_to_left(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        add(ui)
    });
}

/// A choice of a dialog (`dialog .choices button`): a card as wide as the dialog, its label and a line under it.
fn choice(ui: &mut Ui, label: &str, detail: &str, p: &Palette) -> bool {
    let width = ui.available_width();
    let r = Frame::new()
        .stroke(Stroke::new(1.0, p.hair))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(width - 24.0);
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new(label).font(theme::font_medium(13.5)).color(p.ink));
            ui.label(RichText::new(detail).font(theme::font(12.5)).color(p.muted));
        })
        .response
        .interact(Sense::click());
    if r.hovered() {
        ui.painter().rect_filled(r.rect, 10.0, p.hover);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    r.clicked()
}

/// A button (`.btn`; `.btn.ink` for the one that does it); true when clicked.
fn button(ui: &mut Ui, text: &str, primary: bool, p: &Palette) -> bool {
    let (fill, color, stroke) = if primary { (p.ink, p.bg, p.ink) } else { (p.raised, p.ink, p.hair) };
    let b = egui::Button::new(RichText::new(text).font(theme::font_medium(13.0)).color(color))
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke))
        .corner_radius(CornerRadius::same(8))
        .min_size(egui::vec2(0.0, 30.0));
    let r = ui.add(b);
    if r.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    r.clicked()
}

fn group_label(ui: &mut Ui, text: &str, p: &Palette) {
    ui.add_space(14.0);
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        ui.label(RichText::new(text).font(theme::font_medium(11.5)).color(p.faint));
    });
    ui.add_space(6.0);
}

fn group(ui: &mut Ui, p: &Palette, add: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(p.bg)
        .stroke(Stroke::new(1.0, p.hair))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(0, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 4.0;
            add(ui);
        });
}

fn setting_row(ui: &mut Ui, label: &str, p: &Palette, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.set_min_height(36.0);
        ui.add_space(14.0);
        ui.label(RichText::new(label).font(theme::font(13.5)).color(p.ink));
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add_space(14.0);
            control(ui);
        });
    });
}

/// A setting with a line under its name (`.setting` with `small`), its control on the right.
fn detail_row(ui: &mut Ui, label: &str, detail: &str, p: &Palette, control: impl FnOnce(&mut Ui)) {
    let size = egui::vec2(ui.available_width(), 54.0);
    ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(Align::Center), |ui| {
        ui.add_space(14.0);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new(label).font(theme::font(13.5)).color(p.ink));
            ui.label(RichText::new(detail).font(theme::font(12.0)).color(p.muted));
        });
        ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
            ui.add_space(14.0);
            ui.spacing_mut().item_spacing.x = 8.0;
            control(ui);
        });
    });
}

/// The line under the ChatGPT row: the account signed in (`freehand status`'s name for it), or what signing in gives.
fn chatgpt_detail(account: Option<serde_json::Map<String, serde_json::Value>>) -> String {
    let Some(a) = account else { return "Use your ChatGPT plan".into() };
    let who = a.get("email").and_then(|v| v.as_str()).or_else(|| a.get("subject").and_then(|v| v.as_str()));
    format!("Signed in as {}", who.unwrap_or("your ChatGPT account"))
}

/// A setting's choices, as the models panel's effort: the value chosen, written back.
fn segmented(ui: &mut Ui, value: &mut String, choices: &[(&str, &str)], p: &Palette) {
    let owned: Vec<(&str, String)> = choices.iter().map(|(v, t)| (*v, t.to_string())).collect();
    ui.allocate_ui(egui::vec2(210.0, 28.0), |ui| {
        if let Some(v) = view::segmented(ui, value, &owned, p) {
            *value = v.to_string();
        }
    });
}

/// Where the window is dragged by, as the page's `-webkit-app-region: drag`; a double click zooms it.
fn drag_area(ui: &mut Ui, rect: Rect) {
    let r = ui.interact(rect, ui.scope_id().with("drag"), Sense::click_and_drag());
    if r.drag_started() {
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
    }
    if r.double_clicked() {
        let max = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Maximized(!max));
    }
}

fn flag_of(dir: &Path, key: &str) -> bool {
    util::read_json(&dir.join("session.json")).ok().and_then(|v| v.get(key).and_then(|x| x.as_bool())).unwrap_or(false)
}

/// Pin a session to the top of its project, or archive it out of the list, in its session.json (as server.py's
/// `flag`: archiving takes the pin off).
fn set_flag(dir: &Path, key: &str, on: bool) -> Result<(), String> {
    let path = dir.join("session.json");
    let mut data = util::read_json(&path).map_err(|e| e.to_string())?;
    let Some(map) = data.as_object_mut() else { return Err("session.json is not an object".into()) };
    if on {
        map.insert(key.into(), json!(true));
    } else {
        map.remove(key);
    }
    if key == "archived" && on {
        map.remove("pinned");
    }
    util::write_json(&path, &data).map(|_| ()).map_err(|e| e.to_string())
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.poll();
        let ctx = ui.ctx().clone();
        let p = theme::pal(ui);
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::N)) {
            let here = self.here();
            self.new_conversation(here.as_deref(), &ctx);
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::K)) {
            self.search = if self.search.is_some() { None } else { Some(String::new()) };
            ctx.memory_mut(|m| m.request_focus(Id::unique("search")));
        }
        if self.sidebar {
            let top = if MAC { 46 } else { 16 };
            egui::Panel::left("sidebar")
                .resizable(false)
                .exact_size(SIDEBAR)
                .frame(Frame::new().fill(p.side).inner_margin(Margin { left: 12, right: 12, top, bottom: 12 }))
                .show(ui, |ui| self.sidebar(ui, &p));
        }
        let mut actions = vec![];
        let provider = self.chat().provider();
        self.models_for(&provider, false);
        let models = self.models.remove(&provider).unwrap_or_default();
        let fresh = self.chat().dir.is_none() && self.chat().conv.entries.is_empty() && !self.chat().busy();
        egui::Panel::top("header")
            .exact_size(62.0)
            .show_separator_line(false)
            .frame(Frame::new().fill(p.bg).inner_margin(Margin::symmetric(24, 10)))
            .show(ui, |ui| self.header(ui, &p));
        if fresh {
            egui::CentralPanel::default().frame(Frame::new().fill(p.bg)).show(ui, |ui| {
                self.welcome(ui, &models, &mut actions, &p);
            });
        } else {
            egui::Panel::bottom("composer")
                .show_separator_line(false)
                .frame(Frame::new().fill(p.bg).inner_margin(Margin { left: 32, right: 32, top: 4, bottom: 18 }))
                .show(ui, |ui| {
                    view::column(ui, 0.0, |ui| {
                        let o = &mut self.open[self.current];
                        view::composer(ui, &o.chat, &mut o.draft, &models, &mut actions);
                    });
                });
            let thinking = self.settings.thinking.clone();
            let now = util::now();
            egui::CentralPanel::default().frame(Frame::new().fill(p.bg)).show(ui, |ui| {
                let shown = view::Shown { chat: &self.open[self.current].chat, thinking: &thinking, now };
                view::conversation(ui, shown, &mut self.md, &mut actions);
            });
            if self.chat().busy() {
                ctx.request_repaint_after(Duration::from_millis(500)); // the "Working · 12s" clock
            }
        }
        self.models.insert(provider, models);
        self.act(actions, &ctx);
        self.dialogs(ui, &p);
        if let Some(t) = &self.toast {
            if util::now() > t.until {
                self.toast = None;
            } else {
                let (text, error) = (t.text.clone(), t.error);
                egui::Area::new(Id::unique("toast")).anchor(egui::Align2::CENTER_TOP, [0.0, 16.0]).show(&ctx, |ui| {
                    view::popup_frame(&p).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
                        ui.set_max_width(520.0);
                        let color = if error { p.red } else { p.ink };
                        ui.add(egui::Label::new(RichText::new(text).font(theme::font(13.0)).color(color)).wrap());
                    });
                });
                ctx.request_repaint_after(Duration::from_millis(500));
            }
        }
        if self.status.is_some() || self.login.is_some() || !self.model_jobs.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(300));
        }
    }
}

/// The folder a terminal started `freehand app` in, unless it is no project (/ or the home folder).
fn usable_start(dir: &Path) -> bool {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    dir.is_dir() && dir != Path::new("/") && Some(dir.to_path_buf()) != home
}

/// Show a file or folder in the system's file manager.
fn reveal(path: &Path) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    #[cfg(not(target_os = "macos"))]
    let _ = std::process::Command::new("xdg-open")
        .arg(if path.is_dir() { path } else { path.parent().unwrap_or(path) })
        .spawn();
}

/// The ChatGPT row's one button: its label, the `freehand` command it runs, and the name of that work.
fn chatgpt_action(signed_in: bool) -> (&'static str, &'static [&'static str], &'static str) {
    if signed_in {
        ("Sign out", &["logout"], "Sign-out")
    } else {
        ("Sign in", &["login"], "ChatGPT sign-in")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The height *add* takes in a 800×600 screen with nothing else in it.
    fn height_of(add: impl Fn(&mut Ui)) -> f32 {
        let ctx = egui::Context::default();
        let mut height = 0.0;
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| height = ui.scope(|ui| add(ui)).response.rect.height());
        out.textures_delta.clear(); // no renderer takes the font texture here
        height
    }

    #[test]
    fn a_folded_group_says_what_its_hidden_conversations_do() {
        let row = |name: &str| store::Row { dir: name.into(), title: String::new(), asked: 0.0, pinned: false };
        let sessions = ["a", "b", "c"].map(row).to_vec();
        let g = store::Project { path: None, name: "Conversations".into(), sessions, missing: false };
        let set = |names: &[&str]| names.iter().map(PathBuf::from).collect::<HashSet<_>>();
        let sign = |busy: &[&str], unread: &[&str]| folded_sign(&g, &set(busy), &set(unread));
        assert_eq!(sign(&[], &["elsewhere"]), None);
        assert_eq!(sign(&["a", "b"], &["c"]), Some((true, "2 conversations working".into())));
        assert_eq!(sign(&["a"], &[]), Some((true, "1 conversation working".into())));
        assert_eq!(sign(&[], &["c"]), Some((false, "1 conversation finished since you last looked".into())));
    }

    #[test]
    fn a_row_of_buttons_is_as_tall_as_its_buttons() {
        let p = theme::palette(true);
        let h = height_of(|ui| {
            button_row(ui, |ui| {
                button(ui, "OK", true, &p);
            });
        });
        assert!(h < 40.0, "the row took {h} points");
    }

    #[test]
    fn the_key_list_shows_the_common_services_those_with_a_key_and_the_one_being_added() {
        let names = |list: Vec<usize>| list.into_iter().map(|i| KEY_SERVICES[i].0).collect::<Vec<_>>();
        let common = ["openai", "anthropic", "openrouter", "gemini", "deepseek"];
        assert_eq!(names(listed_services(None, |_| false)), common);
        let groq = KEY_SERVICES.iter().position(|s| s.0 == "groq").unwrap();
        let xai = KEY_SERVICES.iter().position(|s| s.0 == "xai").unwrap();
        let shown = names(listed_services(Some(groq), |i| i == xai));
        assert_eq!(shown, [&common[..], &["xai", "groq"]].concat());
    }

    #[test]
    fn a_key_is_saved_from_the_environment_or_missing() {
        let saved: HashSet<String> = ["ANTHROPIC_API_KEY".to_string()].into();
        let env = |name: &str| name == "OPENAI_API_KEY";
        assert_eq!(key_state("ANTHROPIC_API_KEY", &saved, env), KeyState::Saved);
        assert_eq!(key_state("OPENAI_API_KEY", &saved, env), KeyState::Environment);
        assert_eq!(key_state("GROQ_API_KEY", &saved, env), KeyState::Missing);
    }

    #[test]
    fn the_chatgpt_row_names_the_account_by_its_email_or_else_its_subject() {
        let acct = |v: serde_json::Value| v.as_object().cloned();
        assert_eq!(chatgpt_detail(acct(json!({"email": "a@b.c", "subject": "s"}))), "Signed in as a@b.c");
        assert_eq!(chatgpt_detail(acct(json!({"email": null, "subject": "user-1"}))), "Signed in as user-1");
        assert_eq!(chatgpt_detail(None), "Use your ChatGPT plan");
    }

    #[test]
    fn the_chatgpt_row_offers_sign_out_when_signed_in_and_sign_in_when_not() {
        assert_eq!(chatgpt_action(true), ("Sign out", &["logout"][..], "Sign-out"));
        assert_eq!(chatgpt_action(false), ("Sign in", &["login"][..], "ChatGPT sign-in"));
    }
}
