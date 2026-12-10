//! `vmpx-loader` — a minimal GUI for loading `.vmpx` instrumentation configs.
//!
//! Pure-white window: a "VMPX loader" title, one squircle (G2-continuous
//! superellipse) box per `.vmpx` found under the working directory — labelled by
//! its `description:` — and Load / Delete-plan buttons. Clicking a box selects it;
//! Load runs `vmpx instrument <file>` (plan-only) and shows the plan. The window
//! auto-fits its content.

use std::path::{Path, PathBuf};
use std::process::Command;

use eframe::egui::{
    self, Align, Button, Color32, CursorIcon, FontId, Frame, Layout, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Shape, Stroke, ViewportCommand, pos2,
};

const WHITE: Color32 = Color32::from_rgb(255, 255, 255);
const CARD: Color32 = Color32::from_rgb(250, 250, 250);
const CARD_HOVER: Color32 = Color32::from_rgb(246, 248, 250);
const CARD_SEL: Color32 = Color32::from_rgb(240, 245, 251);
const BORDER: Color32 = Color32::from_rgb(228, 228, 228);
const INK: Color32 = Color32::from_rgb(28, 28, 30);
const INK_SOFT: Color32 = Color32::from_rgb(130, 130, 134);
const ACCENT: Color32 = Color32::from_rgb(0, 103, 192);

const WIDTH: f32 = 360.0;
/// Superellipse exponent: `point = r·cosᵉ`. e=1 is a circle; e<1 bulges the
/// corner into a squircle. 0.5 ≈ a classic G2 squircle.
const SQ_E: f32 = 0.5;

struct Entry {
    path: PathBuf,
    name: String,
    desc: Option<String>,
}

struct Loader {
    entries: Vec<Entry>,
    selected: Option<PathBuf>,
    output: String,
    launcher: Launcher,
    last_h: f32,
}

#[derive(Clone)]
enum Launcher {
    Binary(PathBuf),
    Cargo,
}

impl Loader {
    fn new() -> Self {
        let mut me = Self {
            entries: Vec::new(),
            selected: None,
            output: String::new(),
            launcher: find_vmpx(),
            last_h: 0.0,
        };
        me.rescan();
        me
    }

    fn rescan(&mut self) {
        self.entries = scan_vmpx()
            .into_iter()
            .map(|path| {
                let name = path
                    .file_name()
                    .map_or_else(|| path.to_string_lossy().into_owned(), |n| n.to_string_lossy().into_owned());
                let desc = read_description(&path);
                Entry { path, name, desc }
            })
            .collect();
    }

    fn load(&mut self) {
        let Some(path) = self.selected.clone() else { return };
        let (program, mut args) = match &self.launcher {
            Launcher::Binary(p) => (p.clone(), Vec::new()),
            Launcher::Cargo => (
                PathBuf::from("cargo"),
                vec!["run".into(), "--release".into(), "-q".into(), "-p".into(), "vmpx-cli".into(), "--".into()],
            ),
        };
        args.push("instrument".to_owned());
        args.push(path.to_string_lossy().into_owned());
        self.output = match Command::new(&program).args(&args).output() {
            Ok(out) => {
                let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
                let err = String::from_utf8_lossy(&out.stderr);
                if !err.trim().is_empty() {
                    s.push('\n');
                    s.push_str(&err);
                }
                s
            }
            Err(e) => format!("failed to launch vmpx: {e}"),
        };
    }
}

/// Points of a squircle (superellipse rounded rect) outline, clockwise.
fn squircle_points(rect: Rect, radius: f32, segs: usize) -> Vec<Pos2> {
    use std::f32::consts::{FRAC_PI_2, PI};
    let r = radius.min(rect.width() / 2.0).min(rect.height() / 2.0);
    // (corner center, start angle) — each sweeps +90° clockwise.
    let corners = [
        (rect.right() - r, rect.top() + r, -FRAC_PI_2),
        (rect.right() - r, rect.bottom() - r, 0.0),
        (rect.left() + r, rect.bottom() - r, FRAC_PI_2),
        (rect.left() + r, rect.top() + r, PI),
    ];
    let mut pts = Vec::with_capacity(segs * 4 + 4);
    for (cx, cy, a0) in corners {
        for i in 0..=segs {
            let t = a0 + (i as f32 / segs as f32) * FRAC_PI_2;
            let (c, s) = (t.cos(), t.sin());
            let dx = r * c.signum() * c.abs().powf(SQ_E);
            let dy = r * s.signum() * s.abs().powf(SQ_E);
            pts.push(pos2(cx + dx, cy + dy));
        }
    }
    pts
}

/// A squircle card with title + subtitle. Returns true when clicked.
fn card(ui: &mut egui::Ui, title: &str, subtitle: &str, selected: bool) -> bool {
    let bg = ui.painter().add(Shape::Noop); // painted behind the content
    let inner = Frame::none()
        .inner_margin(Margin::symmetric(15.0, 11.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).font(FontId::proportional(14.0)).color(INK));
            if !subtitle.is_empty() {
                ui.label(RichText::new(subtitle).font(FontId::proportional(11.5)).color(INK_SOFT));
            }
        });
    let resp = inner.response.interact(Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let fill = if selected {
        CARD_SEL
    } else if resp.hovered() {
        CARD_HOVER
    } else {
        CARD
    };
    let stroke = Stroke::new(1.0, if selected { ACCENT } else { BORDER });
    ui.painter().set(bg, Shape::convex_polygon(squircle_points(resp.rect, 16.0, 12), fill, stroke));
    resp.clicked()
}

impl eframe::App for Loader {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut desired_h = 0.0;
        let panel = Frame::none().fill(WHITE).inner_margin(Margin::same(14.0));
        egui::CentralPanel::default().frame(panel).show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 8.0;

            ui.horizontal(|ui| {
                ui.label(RichText::new("VMPX loader").font(FontId::proportional(18.0)).strong().color(INK));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(RichText::new("Refresh").size(12.0).color(ACCENT)).clicked() {
                        self.rescan();
                    }
                });
            });

            // Squircle cards — clicking selects (does not run).
            let entries: Vec<(PathBuf, String, String)> = self
                .entries
                .iter()
                .map(|e| (e.path.clone(), e.name.clone(), e.desc.clone().unwrap_or_default()))
                .collect();
            if entries.is_empty() {
                ui.label(RichText::new("No .vmpx files found.").size(12.0).color(INK_SOFT));
            } else {
                for (path, name, desc) in &entries {
                    let selected = self.selected.as_deref() == Some(path.as_path());
                    if card(ui, name, desc, selected) {
                        self.selected = Some(path.clone());
                    }
                }
            }

            // Load / Delete-plan buttons.
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                let can_load = self.selected.is_some();
                if ui
                    .add_enabled(can_load, Button::new(RichText::new("Load").color(WHITE)).fill(ACCENT))
                    .clicked()
                {
                    self.load();
                }
                if ui
                    .add_enabled(!self.output.is_empty(), Button::new(RichText::new("Delete plan").color(INK)))
                    .clicked()
                {
                    self.output.clear();
                }
            });

            // Plan output.
            if !self.output.is_empty() {
                let bg = ui.painter().add(Shape::Noop);
                let inner = Frame::none().inner_margin(Margin::same(11.0)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                        ui.label(RichText::new(&self.output).font(FontId::monospace(11.5)).color(INK));
                    });
                });
                ui.painter().set(
                    bg,
                    Shape::convex_polygon(
                        squircle_points(inner.response.rect, 14.0, 10),
                        Color32::from_rgb(248, 248, 248),
                        Stroke::new(1.0, BORDER),
                    ),
                );
            }

            desired_h = ui.min_rect().bottom() + 14.0;
        });

        if (desired_h - self.last_h).abs() > 1.0 {
            self.last_h = desired_h;
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(egui::vec2(WIDTH, desired_h)));
        }
    }
}

/// Read the top-level `description:` value from a `.vmpx` file, if present.
fn read_description(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("description:") {
            let v = rest.trim().trim_matches(['"', '\'']).trim();
            if !v.is_empty() {
                return Some(v.to_owned());
            }
        }
    }
    None
}

/// Scan the working directory (bounded depth) for `.vmpx` files.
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

/// Locate a built `vmpx` binary, else fall back to `cargo run -p vmpx-cli`.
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
            .with_inner_size([WIDTH, 240.0])
            .with_min_inner_size([WIDTH, 120.0])
            .with_resizable(false)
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
