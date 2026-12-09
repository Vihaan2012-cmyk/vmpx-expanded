//! `vmpx-loader` — a minimal GUI for loading `.vmpx` instrumentation configs.
//!
//! Pure-white window: a "VMPX loader" title card, then one rounded box per
//! `.vmpx` file discovered under the working directory. Clicking a box loads it —
//! `vmpx instrument <file>` (plan-only) — and shows the plan below.

use std::path::{Path, PathBuf};
use std::process::Command;

use eframe::egui::{
    self, Align, Color32, CursorIcon, FontId, Frame, Layout, Margin, RichText, Rounding,
    ScrollArea, Sense, Stroke,
};

const WHITE: Color32 = Color32::from_rgb(255, 255, 255);
const CARD: Color32 = Color32::from_rgb(250, 250, 250);
const CARD_HOVER: Color32 = Color32::from_rgb(243, 245, 248);
const BORDER: Color32 = Color32::from_rgb(226, 226, 226);
const INK: Color32 = Color32::from_rgb(28, 28, 30);
const INK_SOFT: Color32 = Color32::from_rgb(120, 120, 124);
const ACCENT: Color32 = Color32::from_rgb(0, 103, 192);

struct Loader {
    files: Vec<PathBuf>,
    selected: Option<PathBuf>,
    output: String,
    launcher: Launcher,
}

#[derive(Clone)]
enum Launcher {
    /// A built `vmpx` binary.
    Binary(PathBuf),
    /// Fall back to `cargo run -p vmpx-cli`.
    Cargo,
}

impl Loader {
    fn new() -> Self {
        let mut me = Self {
            files: Vec::new(),
            selected: None,
            output: String::new(),
            launcher: find_vmpx(),
        };
        me.rescan();
        me
    }

    fn rescan(&mut self) {
        self.files = scan_vmpx();
    }

    fn load(&mut self, path: &Path) {
        self.selected = Some(path.to_path_buf());
        let (program, mut args) = match &self.launcher {
            Launcher::Binary(p) => (p.clone(), Vec::new()),
            Launcher::Cargo => (
                PathBuf::from("cargo"),
                vec!["run".into(), "--release".into(), "-q".into(), "-p".into(), "vmpx-cli".into(), "--".into()],
            ),
        };
        args.push("instrument".to_owned());
        args.push(path.to_string_lossy().into_owned());

        self.output = format!("$ {} {}\n\n", program.display(), args.join(" "));
        match Command::new(&program).args(&args).output() {
            Ok(out) => {
                self.output.push_str(&String::from_utf8_lossy(&out.stdout));
                let err = String::from_utf8_lossy(&out.stderr);
                if !err.trim().is_empty() {
                    self.output.push_str("\n");
                    self.output.push_str(&err);
                }
            }
            Err(e) => self.output.push_str(&format!("failed to launch vmpx: {e}")),
        }
    }
}

/// A rounded, clickable card. Returns true when clicked.
fn card(ui: &mut egui::Ui, title: &str, subtitle: Option<&str>, selected: bool) -> bool {
    let fill = if selected { CARD_HOVER } else { CARD };
    let stroke = Stroke::new(1.0, if selected { ACCENT } else { BORDER });
    let inner = Frame::none()
        .fill(fill)
        .rounding(Rounding::same(12.0))
        .stroke(stroke)
        .inner_margin(Margin::symmetric(18.0, 14.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                ui.label(RichText::new(title).font(FontId::proportional(15.0)).color(INK));
                if let Some(sub) = subtitle {
                    ui.label(RichText::new(sub).font(FontId::proportional(11.5)).color(INK_SOFT));
                }
            });
        });
    let resp = inner.response.interact(Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.clicked()
}

impl eframe::App for Loader {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let panel = Frame::none().fill(WHITE).inner_margin(Margin::same(22.0));
        egui::CentralPanel::default().frame(panel).show(ctx, |ui| {
            // Title card.
            Frame::none()
                .fill(WHITE)
                .rounding(Rounding::same(14.0))
                .stroke(Stroke::new(1.0, BORDER))
                .inner_margin(Margin::symmetric(20.0, 18.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("VMPX loader").font(FontId::proportional(22.0)).strong().color(INK));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button(RichText::new("Refresh").color(ACCENT)).clicked() {
                                self.rescan();
                            }
                        });
                    });
                    let n = self.files.len();
                    ui.label(
                        RichText::new(format!("{n} config{} detected", if n == 1 { "" } else { "s" }))
                            .font(FontId::proportional(12.0))
                            .color(INK_SOFT),
                    );
                });

            ui.add_space(16.0);

            // One rounded box per detected .vmpx.
            let files = self.files.clone();
            let mut to_load: Option<PathBuf> = None;
            if files.is_empty() {
                ui.label(RichText::new("No .vmpx files found under this directory.").color(INK_SOFT));
            } else {
                for path in &files {
                    let name = path.file_name().map_or_else(
                        || path.to_string_lossy().into_owned(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    let dir = path.parent().map(|p| p.to_string_lossy().into_owned());
                    let selected = self.selected.as_deref() == Some(path.as_path());
                    if card(ui, &name, dir.as_deref(), selected) {
                        to_load = Some(path.clone());
                    }
                    ui.add_space(10.0);
                }
            }
            if let Some(path) = to_load {
                self.load(&path);
            }

            // Plan output.
            if !self.output.is_empty() {
                ui.add_space(8.0);
                Frame::none()
                    .fill(Color32::from_rgb(248, 248, 248))
                    .rounding(Rounding::same(10.0))
                    .stroke(Stroke::new(1.0, BORDER))
                    .inner_margin(Margin::same(14.0))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                            ui.label(
                                RichText::new(&self.output)
                                    .font(FontId::monospace(12.0))
                                    .color(INK),
                            );
                        });
                    });
            }
        });
    }
}

/// Scan the working directory (bounded depth) for `.vmpx` files, skipping build
/// and VCS folders.
fn scan_vmpx() -> Vec<PathBuf> {
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut out = Vec::new();
    walk(&root, 0, &mut out);
    out.sort();
    out.dedup();
    out
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    const MAX_DEPTH: usize = 6;
    const MAX_FILES: usize = 400;
    if depth > MAX_DEPTH || out.len() >= MAX_FILES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if matches!(name, "target" | ".git" | "node_modules" | ".cargo") {
                    continue;
                }
            }
            walk(&path, depth + 1, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("vmpx") {
            out.push(path);
        }
    }
}

/// Locate a built `vmpx` binary under a `target/release` above the cwd or this
/// exe; otherwise fall back to `cargo run -p vmpx-cli`.
fn find_vmpx() -> Launcher {
    const NAMES: [&str; 4] = ["vmpx.exe", "vmpx-cli.exe", "vmpx", "vmpx-cli"];
    let roots = [
        std::env::current_dir().ok(),
        std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)),
    ];
    for root in roots.into_iter().flatten() {
        for dir in root.ancestors() {
            for name in NAMES {
                let cand = dir.join("target").join("release").join(name);
                if cand.is_file() {
                    return Launcher::Binary(cand);
                }
                if dir.ends_with("release") {
                    let here = dir.join(name);
                    if here.is_file() {
                        return Launcher::Binary(here);
                    }
                }
            }
        }
    }
    Launcher::Cargo
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([480.0, 640.0])
            .with_min_inner_size([380.0, 420.0])
            .with_title("VMPX loader"),
        ..Default::default()
    };
    eframe::run_native(
        "VMPX loader",
        options,
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::light());
            Ok(Box::new(Loader::new()))
        }),
    )
}
