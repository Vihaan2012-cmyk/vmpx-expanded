//! vmpx-studio: a native (egui) standalone RE workbench with a Ghidra Code
//! Browser-style layout, driving vmpx in-process. Left: program trees (sections /
//! streams / VM entries). Center: the Listing (real disassembly). Right: the
//! Decompiler pane. Bottom: console. Toolbar wires Load, Decompile, and our
//! Relink (vmpx rebuild) action. No browser, no CLI shell for analysis data --
//! the model and disassembly come from the vmpx libraries in-process.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{self, Color32, RichText, ScrollArea};
use iced_x86::InstructionInfoFactory;
use vmpx_disasm::decode_one;
use vmpx_pe::{PeImage, Rva};
use vmpx_studio::graft::{Graft, GraftMode};
use vmpx_studio::{CleanImage, Corpus, ProgramModel, clean_image, load_corpus, program_model};

// Exact VS Code (Dark+) palette.
const VSC_BG: Color32 = Color32::from_rgb(0x1e, 0x1e, 0x1e); // editor
const VSC_SIDE: Color32 = Color32::from_rgb(0x25, 0x25, 0x26); // side bar
const VSC_ACTIVITY: Color32 = Color32::from_rgb(0x33, 0x33, 0x33); // activity bar
const VSC_TAB: Color32 = Color32::from_rgb(0x2d, 0x2d, 0x2d); // inactive tab strip
const VSC_TITLE: Color32 = Color32::from_rgb(0x32, 0x32, 0x33); // title/menu bar
const VSC_BLUE: Color32 = Color32::from_rgb(0x00, 0x7a, 0xcc); // status bar / accent
const VSC_GREEN: Color32 = Color32::from_rgb(0x89, 0xd1, 0x85);
const C_FG: Color32 = Color32::from_rgb(0xcc, 0xcc, 0xcc); // ui foreground
const C_FG_DIM: Color32 = Color32::from_rgb(0x85, 0x85, 0x85); // dim labels
const C_ADDR: Color32 = Color32::from_rgb(0x56, 0x9c, 0xd6); // vscode blue (keyword)
const C_BYTES: Color32 = Color32::from_rgb(0x85, 0x85, 0x85);
const C_MNEM: Color32 = Color32::from_rgb(0xd4, 0xd4, 0xd4); // editor foreground
const C_SECTION: Color32 = Color32::from_rgb(0xdc, 0xdc, 0xaa); // vscode function-yellow
const C_VM: Color32 = Color32::from_rgb(0xce, 0x91, 0x78); // vscode string-orange
// Syntax-highlight palette (VS Code Dark+ token colors).
const C_KW: Color32 = Color32::from_rgb(0x56, 0x9c, 0xd6); // keyword blue
const C_NUM: Color32 = Color32::from_rgb(0xb5, 0xce, 0xa8); // number green
const C_COMMENT: Color32 = Color32::from_rgb(0x6a, 0x99, 0x55); // comment green
const C_REG: Color32 = Color32::from_rgb(0x9c, 0xdc, 0xfe); // variable light-blue
const C_CALL: Color32 = Color32::from_rgb(0xdc, 0xdc, 0xaa); // function yellow

/// A monospace text format at `size` in `color`, for `LayoutJob` spans.
fn tf(size: f32, color: Color32) -> egui::TextFormat {
    egui::TextFormat { font_id: egui::FontId::monospace(size), color, ..Default::default() }
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// A token starts with a digit -> treat as a number (hex `..h`, `0x..`, decimal).
fn is_number(t: &str) -> bool {
    t.as_bytes().first().is_some_and(u8::is_ascii_digit)
}

fn is_reg(t: &str) -> bool {
    matches!(
        t,
        "rax" | "rbx" | "rcx" | "rdx" | "rsi" | "rdi" | "rbp" | "rsp" | "rip"
            | "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14" | "r15"
            | "eax" | "ebx" | "ecx" | "edx" | "esi" | "edi" | "ebp" | "esp"
            | "r8d" | "r9d" | "r10d" | "r11d" | "r12d" | "r13d" | "r14d" | "r15d"
            | "ax" | "bx" | "cx" | "dx" | "si" | "di" | "bp" | "sp"
            | "al" | "bl" | "cl" | "dl" | "sil" | "dil" | "spl" | "bpl"
            | "r8b" | "r9b" | "r10b" | "r11b" | "r12b" | "r13b" | "r14b" | "r15b"
            | "xmm0" | "xmm1" | "xmm2" | "xmm3" | "xmm4" | "xmm5" | "xmm6" | "xmm7"
    )
}

fn is_asm_kw(t: &str) -> bool {
    matches!(t, "short" | "near" | "far" | "ptr" | "byte" | "word" | "dword" | "qword" | "xmmword")
}

fn is_c_kw(t: &str) -> bool {
    matches!(
        t,
        "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64"
            | "uint8_t" | "uint16_t" | "uint32_t" | "uint64_t" | "int" | "void"
            | "char" | "long" | "short" | "unsigned" | "signed" | "bool" | "size_t"
            | "if" | "else" | "for" | "while" | "do" | "goto" | "return" | "switch"
            | "case" | "break" | "continue" | "default" | "struct" | "union" | "enum"
            | "static" | "inline" | "const" | "constexpr" | "typedef" | "sizeof"
            | "offsetof" | "volatile" | "register" | "static_assert"
    )
}

/// Highlight one x86 disassembly line into a colored `LayoutJob`.
fn asm_job(text: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut first_word = true;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            let s = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            job.append(&chars[s..i].iter().collect::<String>(), 0.0, tf(12.0, C_MNEM));
        } else if is_ident(c) {
            let s = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let t: String = chars[s..i].iter().collect();
            let col = if first_word {
                C_CALL // mnemonic
            } else if is_reg(&t) {
                C_REG
            } else if is_asm_kw(&t) {
                C_KW
            } else if is_number(&t) {
                C_NUM
            } else {
                C_MNEM
            };
            first_word = false;
            job.append(&t, 0.0, tf(12.0, col));
        } else {
            job.append(&chars[i].to_string(), 0.0, tf(12.0, C_MNEM));
            i += 1;
        }
    }
    job
}

/// Highlight a run of C (no trailing comment) into `job`.
fn c_segment(job: &mut egui::text::LayoutJob, seg: &str) {
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            let s = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            job.append(&chars[s..i].iter().collect::<String>(), 0.0, tf(12.0, C_MNEM));
        } else if is_ident(c) {
            let s = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let t: String = chars[s..i].iter().collect();
            let call = chars.get(i).is_some_and(|&n| n == '(');
            let col = if is_c_kw(&t) {
                C_KW
            } else if is_number(&t) {
                C_NUM
            } else if call {
                C_CALL
            } else {
                C_MNEM
            };
            job.append(&t, 0.0, tf(12.0, col));
        } else {
            job.append(&chars[i].to_string(), 0.0, tf(12.0, C_MNEM));
            i += 1;
        }
    }
}

/// Highlight a block of devirtualized C into a colored `LayoutJob`
/// (line comments `//...` in green).
fn c_job(text: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    for line in text.split_inclusive('\n') {
        if let Some(p) = line.find("//") {
            c_segment(&mut job, &line[..p]);
            job.append(&line[p..], 0.0, tf(12.0, C_COMMENT));
        } else {
            c_segment(&mut job, line);
        }
    }
    job
}

/// Exact VS Code Dark+ egui visuals: flat (no rounding), tight, VS Code colors.
fn vscode_visuals() -> egui::Visuals {
    let mut v = egui::Visuals::dark();
    v.panel_fill = VSC_BG;
    v.window_fill = VSC_BG;
    v.extreme_bg_color = Color32::from_rgb(0x3c, 0x3c, 0x3c); // input bg (vscode)
    v.override_text_color = Some(C_FG);
    v.widgets.noninteractive.bg_fill = VSC_SIDE;
    v.widgets.inactive.bg_fill = Color32::from_rgb(0x3a, 0x3d, 0x41); // buttons
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(0x3a, 0x3d, 0x41);
    v.widgets.hovered.bg_fill = Color32::from_rgb(0x4a, 0x4d, 0x51);
    v.widgets.active.bg_fill = VSC_BLUE;
    v.selection.bg_fill = Color32::from_rgb(0x09, 0x45, 0x71); // vscode selection
    v.selection.stroke = egui::Stroke::new(1.0_f32, VSC_BLUE);
    v.hyperlink_color = Color32::from_rgb(0x3b, 0x8e, 0xea);
    // Flat VS Code look: no rounding anywhere.
    let r = egui::Rounding::ZERO;
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.rounding = r;
    }
    v.window_rounding = r;
    v.menu_rounding = r;
    v
}

/// Exact VS Code metrics mined from rscode: 22px list rows, 13px UI / 13px mono
/// fonts, 24px title, tight spacing.
fn vscode_style(ctx: &egui::Context) {
    use egui::{FontFamily::{Monospace, Proportional}, FontId, TextStyle};
    let mut style = (*ctx.style()).clone();
    style.text_styles = [
        (TextStyle::Heading, FontId::new(14.0, Proportional)),
        (TextStyle::Body, FontId::new(13.0, Proportional)),
        (TextStyle::Button, FontId::new(13.0, Proportional)),
        (TextStyle::Small, FontId::new(11.0, Proportional)),
        (TextStyle::Monospace, FontId::new(13.0, Monospace)),
    ].into();
    style.spacing.item_spacing = egui::vec2(4.0, 2.0); // VS Code tight rows
    style.spacing.interact_size.y = 22.0; // list row height
    style.spacing.button_padding = egui::vec2(8.0, 3.0);
    style.spacing.window_margin = egui::Margin::ZERO;
    style.spacing.menu_margin = egui::Margin::same(4.0);
    style.spacing.scroll.bar_width = 10.0;
    ctx.set_style(style);

    // Embed VS Code's real codicon icon font so activity-bar icons are exact.
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "codicon".to_owned(),
        egui::FontData::from_static(include_bytes!("../../assets/codicon.ttf")),
    );
    fonts
        .families
        .entry(egui::FontFamily::Name("codicon".into()))
        .or_default()
        .insert(0, "codicon".to_owned());
    ctx.set_fonts(fonts);
}

/// A codicon glyph in VS Code's icon font.
fn codicon(cp: char, size: f32, color: Color32) -> RichText {
    RichText::new(cp).family(egui::FontFamily::Name("codicon".into())).size(size).color(color)
}

#[derive(Clone, Copy, PartialEq)]
enum Nav {
    Functions,
    Sections,
    Streams,
    VmEntries,
}

/// Result of the startup load: the devirt corpus (per-RVA C) and the clean
/// devirt image (for native disassembly), loaded off-thread.
enum Init {
    Ok(Box<InitData>),
    Err(String),
}

struct InitData {
    corpus: Corpus,
    clean: Option<CleanImage>,
    clean_bytes: Vec<u8>,
    note: String,
}

struct Line {
    rva: u32,
    bytes: String,
    text: String,
}

enum Loaded {
    Ok(Box<ProgramModel>, Vec<u8>),
    Err(String),
}

struct App {
    target: String,
    vmpx_bin: String,
    model: Option<ProgramModel>,
    mapped: Vec<u8>,
    nav: Nav,
    sel_addr: Option<u32>,
    sel_label: String,
    listing: Vec<Line>,
    decompiled: String,
    console: Vec<String>,
    load_rx: Option<Receiver<Loaded>>,
    job_rx: Option<Receiver<(String, String)>>,
    busy: Option<String>,
    autoload_done: bool,
    graft_code: String,
    graft_payload_hex: String,
    menu_action: Option<&'static str>,
    // Devirt corpus (per-RVA C) + the clean devirt image (native disasm source).
    devirt_dir: String,
    clean_path: String,
    corpus: Corpus,
    clean: Option<CleanImage>,
    clean_bytes: Vec<u8>,
    init_rx: Option<Receiver<Init>>,
    init_note: String,
    // Grafts the user has attached, and the backup+neutralize+graft build job.
    grafts: Vec<Graft>,
    build_rx: Option<Receiver<(Result<String, String>, Vec<String>)>>,
    building: bool,
    // Live staged build progress (fraction 0..=1, label) + its channel.
    build_progress: Option<(f32, String)>,
    build_prog_rx: Option<Receiver<(f32, String)>>,
    // Build output path. Empty = auto (derived from the target, keeping its ext).
    out_path: String,
    // Demo mode (--demo): once loaded, auto-populate a representative live view
    // (select a stream -> bytecode, a recovered-C pane, and a seated graft) so a
    // single launch shows the editor fully in use (used for docs screenshots).
    demo: bool,
    demo_done: bool,
}

/// Default build-output path for `target`: insert `.grafted.packed` before the
/// target's own extension (keep `.dll`/`.xpl`/etc.; none stays none) rather than
/// forcing `.exe`.
fn default_build_out(target: &std::path::Path) -> PathBuf {
    let stem = target.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let name = match target.extension().and_then(|e| e.to_str()) {
        Some(e) => format!("{stem}.grafted.packed.{e}"),
        None => format!("{stem}.grafted.packed"),
    };
    target.with_file_name(name)
}

/// Is `rva` a relink target (a VM entry we would devirt + relink, or its
/// bootstrap/call-target)? Drives the "where it'll be relinked" highlight.
fn relink_target(model: &ProgramModel, rva: u32) -> bool {
    model.vm_entries.iter().any(|e| {
        e.rva == rva || e.call_target == Some(rva) || e.bootstrap_rva == Some(rva)
    })
}

/// A full code-editor pane (not a boxed widget): a dim line-number gutter beside a
/// borderless monospace editor that fills the area and scrolls as one.
fn code_editor(ui: &mut egui::Ui, id: &str, text: &mut String) {
    let line_count = text.lines().count().max(1);
    let rows = line_count.max(30);
    ScrollArea::both().id_source(id).auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            let gutter: String = (1..=line_count).map(|n| n.to_string()).collect::<Vec<_>>().join("\n");
            ui.add(egui::Label::new(
                RichText::new(gutter).monospace().size(13.0).color(C_FG_DIM),
            ));
            ui.add_space(8.0);
            ui.add(
                egui::TextEdit::multiline(text)
                    .code_editor()
                    .frame(false)
                    .desired_rows(rows)
                    .desired_width(f32::INFINITY),
            );
        });
    });
}

impl App {
    fn new() -> Self {
        let bin = ["target/release/vmpx.exe", "target/release/vmpx"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .unwrap_or("target/release/vmpx.exe")
            .to_owned();
        // Defaults point at the prepared systems/cl650 devirt artifacts.
        let devirt_dir = first_existing(&[
            "E:/fun/out/cl650/systems/grouped",
            "e:/fun/out/cl650/systems/grouped",
        ]).unwrap_or_default();
        let clean_path = first_existing(&[
            "E:/fun/out/cl650/systems/cl650_acf.bin",
            "e:/fun/out/cl650/systems/cl650_acf.bin",
        ]).unwrap_or_default();
        Self {
            target: String::new(),
            vmpx_bin: bin,
            model: None,
            mapped: Vec::new(),
            nav: Nav::Functions,
            sel_addr: None,
            sel_label: String::new(),
            listing: Vec::new(),
            decompiled: String::new(),
            console: vec!["VMP Editor ready.".to_owned()],
            load_rx: None,
            job_rx: None,
            busy: None,
            autoload_done: false,
            graft_code: "// edit the devirtualized C above, or author a replacement here.\n// Attach a machine-code payload (hex) to actually splice it in on Build.\n".to_owned(),
            graft_payload_hex: String::new(),
            menu_action: None,
            devirt_dir,
            clean_path,
            corpus: Corpus::default(),
            clean: None,
            clean_bytes: Vec::new(),
            init_rx: None,
            init_note: String::new(),
            grafts: Vec::new(),
            build_rx: None,
            building: false,
            build_progress: None,
            build_prog_rx: None,
            out_path: String::new(),
            demo: false,
            demo_done: false,
        }
    }

    /// Populate a representative live view for docs/screenshots: show the stream
    /// tree, select `.text` (real disassembly in the Listing), fill the decompiler
    /// pane with a recovered function, and seat + attach the token graft.
    fn demo_preload(&mut self) {
        self.demo_done = true;
        self.nav = Nav::Streams;
        if let Some(rva) = self.model.as_ref().and_then(|m| m.sections.iter().find(|s| s.name == ".text").map(|s| s.rva)) {
            self.select(".text", rva);
        }
        self.decompiled = "// recovered from main_vm region (vmpx decompile --native)\n\
u64 native_17b0(u64 a0, u64 a1)\n{\n    u64 rax;\n    u64 g0 = *(u64 *)(0x140004010ULL);\n\
    *(u64 *)(a1 - 8) = a0;\n    for (;;) {\n        rax = *(u64 *)(g0);\n\
        if (rax != 0) {\n            *(u64 *)(0x140004010ULL) =\n                unmodeled_aliased_load(0x140004010ULL) + 8;\n\
        } else {\n            break;\n        }\n    }\n    return rax;\n}\n".to_owned();
        self.sel_label = "main @ 0x1760".to_owned();
        self.sel_addr = Some(0x1760);
        self.graft_payload_hex = "48 B8 5e 50 00 00 40 01 00 00 C6 00 42".to_owned();
        self.graft_code = "// graft @ main (rva 0x1760), prepend mode.\n\
// Flip the output token before the original body runs:\n\
//   mov rax, &\"TOKEN=A\"   (0x14000505e)\n\
//   mov byte [rax], 'B'\n\
*(char *)0x14000505e = 'B';   // TOKEN=A -> TOKEN=B\n\
// then fall through to the original main().\n".to_owned();
        self.grafts.clear();
        self.grafts.push(Graft {
            site_rva: 0x1760,
            name: "flip_token".to_owned(),
            c_source: self.graft_code.clone(),
            payload: parse_hex(&self.graft_payload_hex),
            mode: GraftMode::Prepend,
        });
        self.log("demo: loaded target, selected .text, attached flip_token graft @ 0x1760");
    }

    /// Load the devirt corpus (per-RVA C) and the clean devirt image off-thread.
    fn start_init(&mut self, ctx: &egui::Context) {
        if self.init_rx.is_some() {
            return;
        }
        let dir = self.devirt_dir.trim().to_owned();
        let clean_path = self.clean_path.trim().to_owned();
        self.log(format!("indexing devirt corpus from {dir} ..."));
        let (tx, rx) = channel();
        self.init_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let corpus = if dir.is_empty() { Corpus::default() } else { load_corpus(std::path::Path::new(&dir)) };
            let (clean, clean_bytes, note) = if clean_path.is_empty() {
                (None, Vec::new(), "no devirt image configured".to_owned())
            } else {
                match std::fs::read(&clean_path) {
                    Ok(b) => match clean_image(&b) {
                        Ok(ci) => {
                            let note = format!("{} sections, base {:#x}", ci.sections.len(), ci.image_base);
                            (Some(ci), b, note)
                        }
                        Err(e) => (None, Vec::new(), format!("devirt image parse failed: {e}")),
                    },
                    Err(e) => (None, Vec::new(), format!("devirt image read failed: {e}")),
                }
            };
            let msg = Init::Ok(Box::new(InitData {
                note: format!("{} functions indexed; {note}", corpus.funcs.len()),
                corpus,
                clean,
                clean_bytes,
            }));
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    /// Build: splice every native graft into the PACKED original target's `.vmp2`
    /// and repack. Backs the target up first.
    fn start_build(&mut self, ctx: &egui::Context) {
        if self.building {
            self.log("build already running");
            return;
        }
        if self.target.trim().is_empty() {
            self.log("no target binary set");
            return;
        }
        let grafts = self.grafts.clone();
        if grafts.iter().all(|g| g.payload.is_empty()) {
            self.log("no machine-code grafts to splice (attach a graft with a hex payload)");
            return;
        }
        let target = PathBuf::from(self.target.trim());
        let out = if self.out_path.trim().is_empty() { None } else { Some(PathBuf::from(self.out_path.trim())) };
        self.building = true;
        self.build_progress = Some((0.0, "starting".into()));
        self.log(format!("BUILD: grafting {} site(s) -> stub in a non-image-CRC cave, repack, forge CRC...", grafts.len()));
        let (tx, rx) = channel();
        self.build_rx = Some(rx);
        let (ptx, prx) = channel::<(f32, String)>();
        self.build_prog_rx = Some(prx);
        let ctx = ctx.clone();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            let res = (|| -> Result<String, String> {
                let mut eng = vmpx_studio::engine::Engine::new();
                eng.load_target(&target)?;
                eng.grafts = grafts;
                eng.out_path = out;
                let outcome = eng.build_with_progress(|p, s| {
                    let _ = ptx.send((p, s.to_owned()));
                    ctx2.request_repaint();
                })?;
                Ok(serde_json::to_string_pretty(&outcome).unwrap_or_default())
            })();
            let lines: Vec<String> = match &res {
                Ok(s) => s.lines().map(str::to_owned).collect(),
                Err(e) => vec![e.clone()],
            };
            let _ = tx.send((res, lines));
            ctx.request_repaint();
        });
    }

    /// Attach a graft on the selected site. `Replace` with no payload stubs the
    /// function out to `xor eax,eax ; ret` (return 0), i.e. removes it.
    fn attach_graft(&mut self, mode: GraftMode) {
        let Some(rva) = self.sel_addr else {
            self.log("select a function first");
            return;
        };
        let mut payload = parse_hex(&self.graft_payload_hex);
        if mode == GraftMode::Replace && payload.is_empty() {
            payload = vec![0x31, 0xC0, 0xC3]; // xor eax,eax ; ret
        }
        let name = if self.sel_label.is_empty() { format!("graft_{rva:x}") } else { self.sel_label.clone() };
        self.grafts.retain(|g| g.site_rva != rva);
        self.grafts.push(Graft {
            site_rva: rva,
            name: name.clone(),
            c_source: self.graft_code.clone(),
            payload: payload.clone(),
            mode,
        });
        let verb = if mode == GraftMode::Replace { "REMOVE (stub ret)" } else { "graft" };
        self.log(format!("{verb} '{name}' @ {rva:#x} ({} payload byte(s))", payload.len()));
    }

    fn log(&mut self, s: impl Into<String>) {
        self.console.push(s.into());
        if self.console.len() > 500 {
            self.console.drain(0..self.console.len() - 500);
        }
    }

    fn start_load(&mut self, ctx: &egui::Context) {
        let path = self.target.trim().to_owned();
        if path.is_empty() {
            self.log("no target set");
            return;
        }
        self.busy = Some("loading + unpacking".to_owned());
        self.log(format!("loading {path} ..."));
        let (tx, rx) = channel();
        self.load_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let msg = match std::fs::read(&path) {
                Ok(bytes) => match program_model(&bytes) {
                    Ok(model) => {
                        // Re-unpack for the mapped image the listing disassembles.
                        match vmpx_unpack_image(&bytes) {
                            Ok(img) => Loaded::Ok(Box::new(model), img),
                            Err(e) => Loaded::Err(e),
                        }
                    }
                    Err(e) => Loaded::Err(e),
                },
                Err(e) => Loaded::Err(e.to_string()),
            };
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    fn select(&mut self, label: &str, rva: u32) {
        self.sel_label = label.to_owned();
        self.sel_addr = Some(rva);
        self.decode_listing(rva);
        // Instant devirt C from the corpus.
        self.decompiled = self.corpus.code.get(&rva).cloned().unwrap_or_default();
        // Preload the graft editor with any existing graft for this site.
        if let Some(g) = self.grafts.iter().find(|g| g.site_rva == rva) {
            self.graft_code = g.c_source.clone();
            self.graft_payload_hex =
                g.payload.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
        }
    }

    fn decode_listing(&mut self, rva: u32) {
        self.listing.clear();
        // Functions view disassembles the clean devirt image; other views use the
        // packed target's mapped image.
        let bytes: &[u8] = if self.nav == Nav::Functions && !self.clean_bytes.is_empty() {
            &self.clean_bytes
        } else if !self.mapped.is_empty() {
            &self.mapped
        } else {
            &self.clean_bytes
        };
        if bytes.is_empty() {
            return;
        }
        let Ok(pe) = PeImage::parse(bytes) else { return };
        let base = pe.optional.image_base.0;
        let mut factory = InstructionInfoFactory::new();
        let mut at = Rva(rva);
        for _ in 0..256 {
            let Ok(ins) = decode_one(&pe, at) else { break };
            let s = ins.summary(&mut factory);
            self.listing.push(Line {
                rva: at.0,
                bytes: s.bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(""),
                text: s.text.clone(),
            });
            match ins.next_rva() {
                Some(n) => at = n,
                None => break,
            }
        }
        let _ = base;
    }

    fn start_job(&mut self, ctx: &egui::Context, tag: &str, args: Vec<String>) {
        if self.busy.is_some() {
            self.log("busy; wait for the current action");
            return;
        }
        self.busy = Some(tag.to_owned());
        self.log(format!("$ {} {}", self.vmpx_bin, args.join(" ")));
        let bin = self.vmpx_bin.clone();
        let tag = tag.to_owned();
        let (tx, rx) = channel();
        self.job_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let out = std::process::Command::new(&bin).args(&args).output();
            let msg = match out {
                Ok(o) => (
                    tag,
                    format!(
                        "exit {}\n{}{}",
                        o.status.code().unwrap_or(-1),
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    ),
                ),
                Err(e) => (tag, format!("spawn failed: {e}")),
            };
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    fn poll(&mut self) {
        if let Some(rx) = &self.load_rx {
            if let Ok(msg) = rx.try_recv() {
                self.load_rx = None;
                self.busy = None;
                match msg {
                    Loaded::Ok(model, img) => {
                        self.mapped = img;
                        self.log(format!(
                            "loaded: {} sections, {} streams, {} VM entries",
                            model.sections.len(),
                            model.streams.len(),
                            model.vm_entries.len()
                        ));
                        self.model = Some(*model);
                        if self.demo && !self.demo_done {
                            self.demo_preload();
                        }
                    }
                    Loaded::Err(e) => self.log(format!("load failed: {e}")),
                }
            }
        }
        if let Some(rx) = &self.job_rx {
            if let Ok((tag, out)) = rx.try_recv() {
                self.job_rx = None;
                self.busy = None;
                if tag == "decompile" {
                    self.decompiled = out;
                    self.log("decompile done");
                } else {
                    self.log(format!("[{tag}] {}", out.lines().next().unwrap_or("")));
                    for l in out.lines().take(40) {
                        self.console.push(format!("  {l}"));
                    }
                }
            }
        }
        if let Some(rx) = &self.init_rx {
            if let Ok(msg) = rx.try_recv() {
                self.init_rx = None;
                match msg {
                    Init::Ok(d) => {
                        self.corpus = d.corpus;
                        self.clean = d.clean;
                        self.clean_bytes = d.clean_bytes;
                        self.init_note = d.note.clone();
                        self.log(format!("devirt ready: {}", d.note));
                    }
                    Init::Err(e) => self.log(format!("devirt init failed: {e}")),
                }
            }
        }
        if let Some(rx) = &self.build_prog_rx {
            while let Ok((p, s)) = rx.try_recv() {
                self.build_progress = Some((p, s));
            }
        }
        if let Some(rx) = &self.build_rx {
            if let Ok((res, lines)) = rx.try_recv() {
                self.build_rx = None;
                self.build_prog_rx = None;
                self.building = false;
                self.build_progress = None;
                for l in lines {
                    self.log(format!("  {l}"));
                }
                match res {
                    Ok(summary) => self.log(format!("BUILD OK: {summary}")),
                    Err(e) => self.log(format!("BUILD FAILED: {e}")),
                }
            }
        }
    }
}

/// First path in `cands` that exists on disk.
fn first_existing(cands: &[&str]) -> Option<String> {
    cands.iter().find(|p| std::path::Path::new(p).exists()).map(|s| (*s).to_owned())
}


/// Parse a flexible hex-byte string: `"90 90"`, `"0x90,0x90"`, or `"4889c8"`.
fn parse_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split(|c: char| c.is_whitespace() || c == ',') {
        let t = tok.trim().trim_start_matches("0x").trim_start_matches("0X");
        if t.is_empty() || t.len() % 2 != 0 {
            continue;
        }
        for pair in t.as_bytes().chunks(2) {
            if let Ok(b) = u8::from_str_radix(std::str::from_utf8(pair).unwrap_or(""), 16) {
                out.push(b);
            }
        }
    }
    out
}

/// Unpack a packed image to its mapped bytes (for the listing disassembler).
fn vmpx_unpack_image(bytes: &[u8]) -> Result<Vec<u8>, String> {
    vmpx_unpack::unpack_to_mapped_image(bytes, vmpx_unpack::UnpackLimits::default())
        .map(|r| r.image)
        .map_err(|e| e.to_string())
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Re-assert the dark VS Code theme every frame (eframe otherwise follows the
        // OS theme and washes it out to light gray).
        ctx.set_visuals(vscode_visuals());
        self.poll();
        if let Some(act) = self.menu_action.take() {
            match act {
                "load" => self.start_load(ctx),
                "decompile" => if let Some(rva) = self.sel_addr {
                    let t = self.target.clone();
                    self.start_job(ctx, "decompile", vec!["decompile".into(), "--native".into(), "--rva".into(), format!("{rva:#x}"), t]);
                },
                "relink" => {
                    let t = self.target.clone();
                    self.start_job(ctx, "relink", vec!["auto".into(), t.clone(), format!("{t}.relinked.exe"), "--detonate-steps".into(), "1500000000".into()]);
                },
                "build" => self.start_build(ctx),
                "quit" => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                _ => {}
            }
        }
        // Auto-index the devirt corpus + image once, at startup.
        if !self.autoload_done {
            self.autoload_done = true;
            // Demo mode skips the (external) devirt-corpus indexing so no overlay
            // covers the view; it seats its own recovered-C sample instead.
            if !self.demo {
                self.start_init(ctx);
            }
            if !self.target.trim().is_empty() {
                self.start_load(ctx);
            }
        }

        // ---- Centered progress overlay (indexing devirt corpus / building) ----
        let overlay = if self.building {
            Some(format!("Building \u{2014} backing up, neutralizing, grafting {} site(s)", self.grafts.len()))
        } else if self.init_rx.is_some() {
            Some("Devirtualising \u{2014} indexing corpus + clean image".to_owned())
        } else {
            None
        };
        if let Some(msg) = overlay {
            egui::Area::new("overlay".into())
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(VSC_SIDE)
                        .stroke(egui::Stroke::new(1.0_f32, VSC_BLUE))
                        .inner_margin(egui::Margin::symmetric(26.0, 20.0))
                        .show(ui, |ui| {
                            ui.set_width(380.0);
                            ui.vertical_centered(|ui| {
                                ui.add(egui::Spinner::new().size(26.0));
                                ui.add_space(10.0);
                                ui.label(RichText::new(&msg).color(C_FG).size(14.0).strong());
                                // Staged build progress bar (when building).
                                if let Some((frac, stage)) = &self.build_progress {
                                    ui.add_space(12.0);
                                    ui.add(
                                        egui::ProgressBar::new(*frac)
                                            .desired_width(320.0)
                                            .fill(VSC_BLUE)
                                            .text(RichText::new(format!("{}  {:.0}%", stage, frac * 100.0)).size(12.0)),
                                    );
                                    // Stage checklist.
                                    let stages = ["read", "graft + repack", "forge CRC", "write"];
                                    let done = (frac * stages.len() as f32).floor() as usize;
                                    ui.add_space(6.0);
                                    for (i, st) in stages.iter().enumerate() {
                                        let (mark, col) = if i < done { ("\u{2713}", VSC_GREEN) }
                                            else if i == done { ("\u{25b6}", VSC_BLUE) }
                                            else { ("\u{25cb}", C_FG_DIM) };
                                        ui.label(RichText::new(format!("{mark}  {st}")).color(col).size(11.0).monospace());
                                    }
                                }
                            });
                        });
                });
            ctx.request_repaint();
        }

        // ---- Title + menu bar (VS Code) ----
        egui::TopBottomPanel::top("titlebar").exact_height(30.0)
            .frame(egui::Frame::none().fill(VSC_TITLE).inner_margin(egui::Margin::symmetric(8.0, 4.0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("\u{2b22}").color(VSC_BLUE).size(15.0));
                    ui.add_space(4.0);
                    egui::menu::bar(ui, |ui| {
                        ui.menu_button("File", |ui| {
                            if ui.button("Load binary").clicked() { self.menu_action = Some("load"); ui.close_menu(); }
                            if ui.button("Relink (rebuild)").clicked() { self.menu_action = Some("relink"); ui.close_menu(); }
                            ui.separator();
                            if ui.button("Exit").clicked() { self.menu_action = Some("quit"); ui.close_menu(); }
                        });
                        ui.menu_button("Edit", |_ui| {});
                        ui.menu_button("Selection", |_ui| {});
                        ui.menu_button("View", |ui| {
                            if ui.button("Sections").clicked() { self.nav = Nav::Sections; ui.close_menu(); }
                            if ui.button("Streams").clicked() { self.nav = Nav::Streams; ui.close_menu(); }
                            if ui.button("VM Entries").clicked() { self.nav = Nav::VmEntries; ui.close_menu(); }
                        });
                        ui.menu_button("Go", |_ui| {});
                        ui.menu_button("Run", |ui| {
                            if ui.button("Backup + Neutralize + Graft + Build").clicked() { self.menu_action = Some("build"); ui.close_menu(); }
                            ui.separator();
                            if ui.button("Decompile selection").clicked() { self.menu_action = Some("decompile"); ui.close_menu(); }
                            if ui.button("Relink (full rebuild from packed)").clicked() { self.menu_action = Some("relink"); ui.close_menu(); }
                        });
                        ui.menu_button("Terminal", |_ui| {});
                        ui.menu_button("Help", |ui| { ui.label("VMP Editor"); });
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("VMP Editor").color(C_FG_DIM).size(12.0));
                    });
                });
            });

        // ---- Command toolbar ----
        egui::TopBottomPanel::top("actions").exact_height(34.0)
            .frame(egui::Frame::none().fill(VSC_BG).inner_margin(egui::Margin::symmetric(8.0, 5.0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let busy = self.busy.is_some();
                    ui.label(RichText::new("Target").color(C_FG_DIM).size(12.0));
                    ui.add(egui::TextEdit::singleline(&mut self.target).desired_width(360.0));
                    if ui.add_enabled(!busy, egui::Button::new("Load")).clicked() { self.start_load(ctx); }
                    if ui.add_enabled(!busy && self.sel_addr.is_some(), egui::Button::new("Decompile")).clicked() {
                        if let Some(rva) = self.sel_addr {
                            let t = self.target.clone();
                            self.start_job(ctx, "decompile", vec![
                                "decompile".into(), "--native".into(), "--rva".into(), format!("{rva:#x}"), t,
                            ]);
                        }
                    }
                    if ui.add_enabled(!busy, egui::Button::new("Relink")).clicked() {
                        let t = self.target.clone();
                        self.start_job(ctx, "relink", vec![
                            "auto".into(), t.clone(), format!("{t}.relinked.exe"),
                            "--detonate-steps".into(), "1500000000".into(),
                        ]);
                    }
                    if let Some(b) = &self.busy {
                        ui.add(egui::Spinner::new().size(14.0));
                        ui.label(RichText::new(b.clone()).color(C_FG_DIM).size(12.0));
                    }
                });
            });

        // ---- Status bar (outermost bottom) ----
        egui::TopBottomPanel::bottom("statusbar").exact_height(22.0)
            .frame(egui::Frame::none().fill(VSC_BLUE).inner_margin(egui::Margin::symmetric(8.0, 2.0)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new(self.busy.clone().unwrap_or_else(|| "Ready".into())).color(Color32::WHITE).size(12.0));
                    if let Some(m) = &self.model {
                        ui.add_space(10.0);
                        ui.label(RichText::new(format!("{} sections  {} streams  {} VM entries",
                            m.sections.len(), m.streams.len(), m.vm_entries.len())).color(Color32::WHITE).size(12.0));
                    }
                    if let Some(a) = self.sel_addr {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(format!("{a:#010x}")).color(Color32::WHITE).size(12.0));
                        });
                    }
                });
            });

        // ---- Bottom panel (Output) ----
        egui::TopBottomPanel::bottom("panel").resizable(true).default_height(140.0)
            .frame(egui::Frame::none().fill(VSC_BG).inner_margin(egui::Margin::symmetric(10.0, 4.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("OUTPUT").color(C_FG).size(11.0).strong());
                    ui.add_space(12.0);
                    ui.label(RichText::new("TERMINAL").color(C_FG_DIM).size(11.0));
                });
                ui.add_space(2.0);
                ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                    for l in &self.console {
                        ui.label(RichText::new(l).monospace().color(C_MNEM).size(12.0));
                    }
                });
            });

        // ---- Activity bar ----
        egui::SidePanel::left("activitybar").exact_width(48.0).resizable(false)
            .frame(egui::Frame::none().fill(VSC_ACTIVITY).inner_margin(egui::Margin::symmetric(0.0, 8.0)))
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    for (cp, tip, active) in [('\u{eaf0}', "Explorer", true), ('\u{ea6d}', "Search", false),
                        ('\u{ea68}', "Source Control", false), ('\u{eb2c}', "Run", false), ('\u{eae6}', "Extensions", false)] {
                        ui.add_space(12.0);
                        let col = if active { C_FG } else { C_FG_DIM };
                        ui.label(codicon(cp, 22.0, col)).on_hover_text(tip);
                    }
                });
            });

        // ---- Explorer side bar ----
        egui::SidePanel::left("explorer").resizable(true).default_width(280.0)
            .frame(egui::Frame::none().fill(VSC_SIDE).inner_margin(egui::Margin::symmetric(8.0, 6.0)))
            .show(ctx, |ui| {
                ui.label(RichText::new("EXPLORER").color(C_FG_DIM).size(11.0).strong());
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.nav, Nav::Functions, "Functions");
                    ui.selectable_value(&mut self.nav, Nav::Sections, "Sections");
                    ui.selectable_value(&mut self.nav, Nav::Streams, "Streams");
                    ui.selectable_value(&mut self.nav, Nav::VmEntries, "VM Entries");
                });
                ui.separator();
                let mut pick: Option<(String, u32)> = None;
                if self.nav == Nav::Functions {
                    let funcs = &self.corpus.funcs;
                    ui.label(RichText::new(format!("{} devirtualized functions", funcs.len())).color(C_FG_DIM).size(11.0));
                    let sel = self.sel_addr;
                    let grafts = &self.grafts;
                    ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, 18.0, funcs.len(), |ui, range| {
                        for i in range {
                            let f = &funcs[i];
                            let marked = grafts.iter().any(|g| g.site_rva == f.rva);
                            let lbl = format!("{}native_{:08x}  {}", if marked { "\u{25B8} " } else { "  " }, f.rva, f.category);
                            if ui.selectable_label(sel == Some(f.rva), RichText::new(lbl).monospace().size(12.0).color(C_VM)).clicked() {
                                pick = Some((format!("native_{:08x}", f.rva), f.rva));
                            }
                        }
                    });
                } else {
                    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        if let Some(m) = &self.model {
                            match self.nav {
                                Nav::Sections => for s in &m.sections {
                                    let tag = if s.executable { "x" } else if s.writable { "w" } else { "r" };
                                    let lbl = format!("{:<10} {:#010x} {:>9} [{tag}]", s.name, s.rva, s.virtual_size);
                                    if ui.selectable_label(false, RichText::new(lbl).monospace().size(12.0).color(C_SECTION)).clicked() {
                                        pick = Some((s.name.clone(), s.rva));
                                    }
                                },
                                Nav::Streams => for s in &m.streams {
                                    let pct = if s.compressed_size > 0 { s.compressed_size as f64 * 100.0 / s.decompressed_size.max(1) as f64 } else { 0.0 };
                                    let lbl = format!("{:<10} dst={:#010x} comp={:>9} ({pct:.0}%)", s.section, s.dest_rva, s.compressed_size);
                                    if ui.selectable_label(false, RichText::new(lbl).monospace().size(12.0).color(C_BYTES)).clicked() {
                                        pick = Some((s.section.clone(), s.dest_rva));
                                    }
                                },
                                Nav::VmEntries => for e in &m.vm_entries {
                                    let lbl = format!("vm_{:08x}  ct={}", e.rva, e.call_target.map(|c| format!("{c:#x}")).unwrap_or_else(|| "-".into()));
                                    if ui.selectable_label(false, RichText::new(lbl).monospace().size(12.0).color(C_VM)).clicked() {
                                        pick = Some((format!("vm_{:08x}", e.rva), e.rva));
                                    }
                                },
                                Nav::Functions => {}
                            }
                        } else if self.busy.is_some() {
                            ui.weak("loading...");
                        } else {
                            ui.weak("load a packed target for sections / streams / VM entries");
                        }
                    });
                }
                if let Some((label, rva)) = pick { self.select(&label, rva); }
            });

        // ---- Graft & Build dock ----
        egui::SidePanel::right("graft").resizable(true).default_width(400.0).width_range(360.0..=640.0)
            .frame(egui::Frame::none().fill(VSC_SIDE).inner_margin(0.0))
            .show(ctx, |ui| {
                // Header: the one-shot Backup + Neutralize + Graft + Build button.
                egui::Frame::none().fill(VSC_TAB).inner_margin(egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("GRAFTS").color(C_FG).size(12.0).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let loaded = self.model.is_some();
                            let enabled = !self.building && !self.target.trim().is_empty() && loaded;
                            if ui.add_enabled(enabled, egui::Button::new(
                                RichText::new("\u{2b22} Backup + Neutralize + Graft").color(Color32::WHITE),
                            ).fill(VSC_BLUE)).on_hover_text("Back up the packed target, splice native grafts into .vmp2, repack -> the chosen output (default keeps the target's extension)").clicked() {
                                self.menu_action = Some("build");
                            }
                        });
                    });
                });
                egui::Frame::none().inner_margin(egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
                    ui.label(RichText::new(format!("packed target: {}", self.target)).color(C_FG_DIM).size(10.0));
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("output").color(C_FG_DIM).size(11.0));
                        let hint = if self.target.trim().is_empty() {
                            "<target>.grafted.packed.<ext>".to_owned()
                        } else {
                            default_build_out(std::path::Path::new(self.target.trim()))
                                .display()
                                .to_string()
                        };
                        ui.add(
                            egui::TextEdit::singleline(&mut self.out_path)
                                .desired_width(f32::INFINITY)
                                .hint_text(hint),
                        )
                        .on_hover_text("Build output path. Empty = auto (keeps the target's extension).");
                    });
                    // Attached grafts, with remove.
                    let mut remove: Option<u32> = None;
                    if self.grafts.is_empty() {
                        ui.label(RichText::new("no grafts attached yet").color(C_FG_DIM).size(11.0));
                    } else {
                        for g in &self.grafts {
                            ui.horizontal(|ui| {
                                if ui.small_button("\u{2715}").clicked() { remove = Some(g.site_rva); }
                                let (kind, col) = match g.mode {
                                    GraftMode::Replace => ("remove", C_VM),
                                    GraftMode::Prepend if g.payload.is_empty() => ("C-only", C_FG_DIM),
                                    GraftMode::Prepend => ("graft", VSC_GREEN),
                                };
                                ui.label(RichText::new(format!("{} @ {:#x}  [{kind} {}B]", g.name, g.site_rva, g.payload.len()))
                                    .monospace().size(11.0).color(col));
                            });
                        }
                    }
                    if let Some(rva) = remove {
                        self.grafts.retain(|g| g.site_rva != rva);
                        self.log(format!("removed graft @ {rva:#x}"));
                    }
                    ui.separator();
                    if let Some(a) = self.sel_addr {
                        ui.label(RichText::new(format!("site {a:#010x}  {}", self.sel_label)).monospace().color(C_FG_DIM).size(11.0));
                    } else {
                        ui.label(RichText::new("select a function on the left").color(C_FG_DIM).size(11.0));
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("payload (hex)").color(C_FG_DIM).size(11.0));
                        ui.add(egui::TextEdit::singleline(&mut self.graft_payload_hex).desired_width(f32::INFINITY).hint_text("90 90  /  4889c8"));
                    });
                    ui.horizontal(|ui| {
                        let have = self.sel_addr.is_some();
                        if ui.add_enabled(have, egui::Button::new("Attach graft")).on_hover_text("Prepend: run payload, then the original body").clicked() {
                            self.attach_graft(GraftMode::Prepend);
                        }
                        if ui.add_enabled(have, egui::Button::new(RichText::new("Remove function").color(C_VM)))
                            .on_hover_text("Replace the whole function: detour to the payload (default xor eax,eax; ret). Original body never runs.").clicked() {
                            self.attach_graft(GraftMode::Replace);
                        }
                    });
                    ui.label(RichText::new("trampoline detour \u{2014} payload must be position-independent; C below is intent").color(C_FG_DIM).size(10.0));
                });
                egui::Frame::none().fill(VSC_BG).show(ui, |ui| { code_editor(ui, "graft", &mut self.graft_code); });
            });

        // ---- Editor: disassembly (protected) <-> devirtualized ----
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(VSC_BG).inner_margin(0.0))
            .show(ctx, |ui| {
                egui::Frame::none().fill(VSC_TAB).inner_margin(egui::Margin::symmetric(0.0, 0.0)).show(ui, |ui| {
                    egui::Frame::none().fill(VSC_BG).inner_margin(egui::Margin::symmetric(12.0, 5.0)).show(ui, |ui| {
                        let name = if self.sel_label.is_empty() { "untitled".to_owned() } else { format!("{}.asm", self.sel_label) };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).color(C_FG).size(12.0));
                            ui.add_space(10.0);
                            ui.label(RichText::new("Disassembly \u{2194} Devirtualized").color(C_FG_DIM).size(11.0));
                        });
                    });
                });
                let model = self.model.clone();
                let left_label = if self.nav == Nav::Functions {
                    "  DEVIRTUALIZED (native, from the clean image)"
                } else {
                    "  DISASSEMBLY (protected)"
                };
                ui.columns(2, |cols| {
                    cols[0].add_space(2.0);
                    cols[0].label(RichText::new(left_label).color(C_FG_DIM).size(11.0));
                    ScrollArea::both().id_source("disasm").auto_shrink([false, false]).show(&mut cols[0], |ui| {
                        if self.listing.is_empty() {
                            ui.weak("  select a function / section on the left");
                        } else {
                            for l in &self.listing {
                                let relink = model.as_ref().is_some_and(|m| relink_target(m, l.rva));
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(if relink { " \u{25B8}" } else { "  " }).color(VSC_GREEN).monospace().size(12.0));
                                    ui.label(RichText::new(format!("{:08x}", l.rva)).monospace().color(C_ADDR).size(12.0));
                                    ui.label(RichText::new(format!("{:<18}", l.bytes)).monospace().color(C_BYTES).size(12.0));
                                    ui.label(asm_job(&l.text));
                                });
                            }
                        }
                    });
                    cols[1].add_space(2.0);
                    cols[1].label(RichText::new("  DEVIRTUALIZED (decompiled C)").color(C_FG_DIM).size(11.0));
                    ScrollArea::both().id_source("devirt").auto_shrink([false, false]).show(&mut cols[1], |ui| {
                        if self.decompiled.is_empty() {
                            ui.weak("  no devirtualized C for this location");
                        } else {
                            ui.label(c_job(&self.decompiled));
                        }
                    });
                });
            });
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    // MCP stdio server front-end: `vmpx-studio --mcp` runs headless, exposing the
    // shared engine as MCP tools instead of opening the GUI.
    if args.iter().any(|a| a == "--mcp") {
        vmpx_studio::mcp::serve();
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 900.0])
            .with_min_inner_size([980.0, 600.0])
            .with_position([40.0, 40.0]) // keep it on-screen (was clipping off the left)
            .with_maximized(true)
            .with_title("VMP Editor"),
        ..Default::default()
    };
    eframe::run_native(
        "VMP Editor",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_visuals(vscode_visuals());
            vscode_style(&cc.egui_ctx);
            let mut app = App::new();
            app.demo = args.iter().any(|a| a == "--demo");
            if let Some(path) = args.iter().skip(1).find(|a| !a.starts_with("--")) {
                app.target = path.clone();
            }
            Ok(Box::new(app))
        }),
    )
}
