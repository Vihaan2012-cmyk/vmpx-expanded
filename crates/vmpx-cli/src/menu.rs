//! Bare `vmpx <input> [output]`: an in-depth, guided recovery front-end.
//!
//! Running `vmpx <file>` (no subcommand) walks you through a recovery:
//!   1. target probe (packed? PE kind) -> per-target recommendations
//!   2. operation(s)      -- every subcommand, grouped, ★ = recommended
//!   3. engine            -- proven (default) or experimental (the follower)
//!   4. execution         -- static / symbolic / dynamic / native (native confirms)
//!   5. options           -- accurate defaults applied; the exact command is shown
//!
//! It unpacks once up front and routes each selection to the matching recovery,
//! writing artifacts under the output directory. Non-interactive callers pass
//! `--ops 1,3` (or `all`), `--engine`, `--exec`; with no `--ops` and a TTY it
//! prompts on stdin.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, locate_packer_table, unpack_to_mapped_image};

pub struct Options {
    pub input: PathBuf,
    /// Output path for a bare `vmpx <input> <output>` invocation (handed to the
    /// run step for ops that write a file, e.g. clean/auto).
    pub output: Option<PathBuf>,
    pub dir: Option<PathBuf>,
    /// Selection like `1,3` or `all`. `None` => prompt on stdin.
    pub ops: Option<String>,
    /// Recovery engine: "proven" (default) or "experimental" (the follower).
    /// `None` => prompt (interactive) or default to the per-target recommendation.
    pub engine: Option<String>,
    /// Execution strategy: "static" | "symbolic" | "dynamic" | "native".
    /// `None` => prompt (interactive) or default to the per-target recommendation.
    pub exec: Option<String>,
    pub no_color: bool,
    /// Skip the native-exec confirmation prompt (non-interactive callers).
    pub assume_yes: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cat {
    Recover,
    Inspect,
    Engine,
    Verify,
    Dynamic,
}

impl Cat {
    fn title(self) -> &'static str {
        match self {
            Cat::Recover => "recover",
            Cat::Inspect => "inspect",
            Cat::Engine => "experimental engine (follower)",
            Cat::Verify => "verify",
            Cat::Dynamic => "dynamic / other",
        }
    }
}

/// How an operation consumes input and emits output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Single input = the mapped analysis image; stdout captured to a file.
    Mapped,
    /// Input + output file (the subcommand writes the output itself).
    InOut,
    /// Needs extra args we can't synthesize (2nd file, --remove, cfg); noted.
    Extra,
}

struct Op {
    n: u8,
    cmd: &'static str,
    label: &'static str,
    blurb: &'static str,
    cat: Cat,
    kind: Kind,
    out_ext: &'static str,
    /// Whether the experimental (follower) engine changes how this op runs.
    experimental: bool,
}

const OPS: &[Op] = &[
    // -- recover --
    Op { n: 1, cmd: "unpack", label: "Unpack", blurb: "static-unpack packed sections to a mapped image", cat: Cat::Recover, kind: Kind::InOut, out_ext: "mapped.bin", experimental: false },
    Op { n: 2, cmd: "devirt-wf", label: "Devirtualise", blurb: "recover VM-protected functions to C", cat: Cat::Recover, kind: Kind::Mapped, out_ext: "devirt.c", experimental: true },
    Op { n: 3, cmd: "decompile", label: "Decompile", blurb: "whole-binary native code to C", cat: Cat::Recover, kind: Kind::Mapped, out_ext: "native.c", experimental: true },
    Op { n: 4, cmd: "imports", label: "Recover imports", blurb: "inventory + rebuild the import table", cat: Cat::Recover, kind: Kind::Mapped, out_ext: "imports.txt", experimental: true },
    Op { n: 5, cmd: "oep", label: "Recover OEP", blurb: "rank original entry-point evidence", cat: Cat::Recover, kind: Kind::Mapped, out_ext: "oep.txt", experimental: false },
    Op { n: 6, cmd: "clean", label: "Clean (proof-gated)", blurb: "full pipeline; emit a clean PE only when safe", cat: Cat::Recover, kind: Kind::InOut, out_ext: "clean.bin", experimental: true },
    Op { n: 7, cmd: "auto", label: "Full auto", blurb: "complete pipeline to a clean PE", cat: Cat::Recover, kind: Kind::InOut, out_ext: "auto.bin", experimental: true },
    Op { n: 8, cmd: "generic-unpack", label: "Generic unpack", blurb: "non-VMProtect packer unpack", cat: Cat::Recover, kind: Kind::InOut, out_ext: "generic.bin", experimental: false },
    Op { n: 9, cmd: "strip", label: "Strip sections", blurb: "remove protector sections (needs --remove)", cat: Cat::Recover, kind: Kind::Extra, out_ext: "stripped.bin", experimental: false },
    // -- inspect --
    Op { n: 10, cmd: "report", label: "Report", blurb: "tiered static-analysis report", cat: Cat::Inspect, kind: Kind::Mapped, out_ext: "report.txt", experimental: false },
    Op { n: 11, cmd: "info", label: "Info", blurb: "PE structure by content", cat: Cat::Inspect, kind: Kind::Mapped, out_ext: "info.txt", experimental: false },
    Op { n: 12, cmd: "detect", label: "Detect", blurb: "protector detection verdict", cat: Cat::Inspect, kind: Kind::Mapped, out_ext: "detect.txt", experimental: false },
    Op { n: 13, cmd: "vm-list", label: "VM surface", blurb: "list discovered VM entry stubs", cat: Cat::Inspect, kind: Kind::Mapped, out_ext: "vm_entries.txt", experimental: true },
    // -- experimental engine (follower) --
    Op { n: 14, cmd: "follow", label: "Follow", blurb: "symbolic follower: dispatch/roles/imports/enumeration by execution", cat: Cat::Engine, kind: Kind::Mapped, out_ext: "follow.txt", experimental: true },
    // -- verify --
    Op { n: 15, cmd: "verify-equiv", label: "Verify equiv", blurb: "equivalence gate over recovered functions", cat: Cat::Verify, kind: Kind::Mapped, out_ext: "verifyequiv.txt", experimental: false },
    Op { n: 16, cmd: "verify", label: "Verify output", blurb: "reparse + structural verify", cat: Cat::Verify, kind: Kind::Mapped, out_ext: "verify.txt", experimental: false },
    Op { n: 17, cmd: "diff-original", label: "Diff original", blurb: "ground-truth differential (needs the unprotected original)", cat: Cat::Verify, kind: Kind::Extra, out_ext: "diff.txt", experimental: false },
    Op { n: 18, cmd: "compare", label: "Compare", blurb: "structural compare of two PEs (needs a 2nd file)", cat: Cat::Verify, kind: Kind::Extra, out_ext: "compare.txt", experimental: false },
    // -- dynamic / other --
    Op { n: 19, cmd: "native-dump", label: "Native dump", blurb: "dump from a native run (DANGEROUS)", cat: Cat::Dynamic, kind: Kind::Mapped, out_ext: "nativedump.txt", experimental: false },
    Op { n: 20, cmd: "instrument", label: "Instrument", blurb: "dynamic instrumentation (needs a .vmpx cfg)", cat: Cat::Dynamic, kind: Kind::Extra, out_ext: "instrument.txt", experimental: false },
    Op { n: 21, cmd: "batch", label: "Batch", blurb: "batch pairs (needs a pairs file)", cat: Cat::Dynamic, kind: Kind::Extra, out_ext: "batch.txt", experimental: false },
];

const EXECS: &[(&str, &str)] = &[
    ("static", "no execution; the sound default path"),
    ("symbolic", "symbolic execution (--symex) + the follower"),
    ("dynamic", "in-process sandbox emulator detonation"),
    ("native", "run the target on the real CPU (DANGEROUS)"),
];

struct Style {
    dim: &'static str,
    bold: &'static str,
    cyan: &'static str,
    green: &'static str,
    yellow: &'static str,
    red: &'static str,
    reset: &'static str,
}

impl Style {
    fn new(color: bool) -> Self {
        if color {
            Self { dim: "\x1b[2m", bold: "\x1b[1m", cyan: "\x1b[36m", green: "\x1b[32m", yellow: "\x1b[33m", red: "\x1b[31m", reset: "\x1b[0m" }
        } else {
            Self { dim: "", bold: "", cyan: "", green: "", yellow: "", red: "", reset: "" }
        }
    }
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{value:.1} {}", UNITS[unit]) }
}

/// Target facts that drive the recommendations.
struct Facts {
    packed: bool,
    is_pe: bool,
}

/// Is this op recommended for the probed target?
fn op_recommended(op: &Op, f: &Facts) -> bool {
    match op.n {
        1 => f.packed,                          // Unpack
        2 => f.is_pe,                           // Devirtualise
        4 => f.packed,                          // Recover imports
        10 => true,                             // Report -- always a safe first look
        13 => f.is_pe,                          // VM surface
        3 => f.is_pe && !f.packed,              // Decompile (native-ish)
        _ => false,
    }
}

fn recommended_engine(f: &Facts) -> &'static str {
    if f.packed { "experimental" } else { "proven" }
}

fn recommended_exec(f: &Facts) -> &'static str {
    if f.packed { "symbolic" } else { "static" }
}

/// Entry point for bare `vmpx <input> [output]` and `vmpx menu`.
///
/// # Errors
/// Returns a message on unreadable input, an empty selection, or a failed op.
#[allow(clippy::too_many_lines)]
pub fn run(o: Options) -> Result<(), String> {
    let interactive = std::io::stdin().is_terminal();
    let color = !o.no_color && std::io::stdout().is_terminal();
    let s = Style::new(color);

    let raw = std::fs::read(&o.input).map_err(|e| format!("read {}: {e}", o.input.display()))?;
    let stem = o.input.file_name().map_or_else(|| "target".to_owned(), |n| n.to_string_lossy().into_owned());
    let (kind_str, sections, facts) = match PeImage::parse(&raw) {
        Ok(pe) => {
            let packed = locate_packer_table(&pe, UnpackLimits::default()).is_ok();
            let kind = match pe.optional.kind {
                vmpx_pe::PeKind::Pe32Plus => "PE32+ x64",
                vmpx_pe::PeKind::Pe32 => "PE32 x86",
            };
            (kind, pe.sections.len(), Facts { packed, is_pe: true })
        }
        Err(_) => ("non-PE", 0, Facts { packed: false, is_pe: false }),
    };

    banner(&s, &stem, kind_str, raw.len(), sections, facts.packed);

    // --- Step 1: operations (all subcommands, grouped, ★ recommended) ---
    println!("   {}1 · operation{}   —  e.g. {}1,2{}  or  {}all{}   ({}★{} = recommended)", s.bold, s.reset, s.cyan, s.reset, s.cyan, s.reset, s.green, s.reset);
    println!();
    print_ops(&s, &facts);
    println!();
    let picks = select_ops(&s, &o, interactive)?;

    // --- Step 2: engine ---
    let eng_rec = recommended_engine(&facts);
    let engine = pick(
        &s, &o.engine, interactive, "2 · engine",
        &[("proven", "the proven recovery engine (default)"), ("experimental", "the follower: resolves by execution (new)")],
        eng_rec,
    )?;

    // --- Step 3: execution strategy ---
    let exec_rec = recommended_exec(&facts);
    let mut exec = pick(&s, &o.exec, interactive, "3 · execution", EXECS, exec_rec)?;
    if exec == "native" && !confirm_native(&s, interactive, o.assume_yes) {
        println!("    {}native execution declined — falling back to static{}", s.yellow, s.reset);
        exec = "static".to_owned();
    }

    println!();
    println!("   {}engine{} {}{engine}{}    {}execution{} {}{exec}{}", s.dim, s.reset, s.bold, s.reset, s.dim, s.reset, s.bold, s.reset);

    // --- output dir + unpack once ---
    let dir = o.dir.clone().unwrap_or_else(|| o.input.with_extension("recovered"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let mapped_path = dir.join(format!("{stem}.mapped.bin"));
    let needs_mapped = picks.iter().any(|n| OPS.iter().find(|op| op.n == *n).is_some_and(|op| op.kind == Kind::Mapped));
    let mapped = if facts.packed && (needs_mapped || picks.contains(&1)) {
        step(&s, "Unpack", "static-unpacking packed sections");
        let result = unpack_to_mapped_image(&raw, UnpackLimits::default()).map_err(|e| format!("unpack: {e}"))?;
        std::fs::write(&mapped_path, &result.image).map_err(|e| format!("write mapped: {e}"))?;
        done(&s, &format!("{} mapped → {}", human_size(result.image.len() as u64), disp(&mapped_path)));
        mapped_path.clone()
    } else {
        o.input.clone()
    };

    // --- run each selection ---
    let exe = std::env::current_exe().map_err(|e| format!("current exe: {e}"))?;
    let mut produced: Vec<String> = Vec::new();
    if facts.packed && picks.contains(&1) {
        produced.push(disp(&mapped_path).to_string());
    }
    for op in OPS.iter().filter(|op| picks.contains(&op.n)) {
        if op.n == 1 {
            continue; // unpack handled above
        }
        run_op(&s, &exe, op, &engine, &exec, &o, &mapped, &dir, &stem, &mut produced);
    }

    println!();
    if produced.is_empty() {
        println!("  {}nothing produced{}", s.dim, s.reset);
    } else {
        println!("  {}{}artifacts{}", s.bold, s.green, s.reset);
        for p in &produced {
            println!("    {p}");
        }
    }
    println!();
    Ok(())
}

fn banner(s: &Style, stem: &str, kind: &str, size: usize, sections: usize, packed: bool) {
    const WIDTH: usize = 58;
    let bar = "─".repeat(WIDTH);
    println!();
    println!("  {}{}┌{bar}┐{}", s.bold, s.cyan, s.reset);
    println!("  {}{}│{} {}vmpx{}  guided recovery{}{}│{}", s.bold, s.cyan, s.reset, s.bold, s.reset, " ".repeat(WIDTH - 21), s.cyan, s.reset);
    println!("  {}{}└{bar}┘{}", s.bold, s.cyan, s.reset);
    println!();
    println!("   {}target{}  {}{stem}{}", s.dim, s.reset, s.bold, s.reset);
    println!(
        "   {}format{}  {kind} · {} · {sections} sections{}",
        s.dim, s.reset, human_size(size as u64),
        if packed { format!(" · {}packed{}", s.red, s.reset) } else { String::new() }
    );
    println!();
}

fn print_ops(s: &Style, facts: &Facts) {
    let width = OPS.iter().map(|o| o.label.len()).max().unwrap_or(14);
    for cat in [Cat::Recover, Cat::Inspect, Cat::Engine, Cat::Verify, Cat::Dynamic] {
        println!("   {}{}{}", s.dim, cat.title(), s.reset);
        for op in OPS.iter().filter(|o| o.cat == cat) {
            let star = if op_recommended(op, facts) { format!("{}★{}", s.green, s.reset) } else { " ".to_owned() };
            println!("    {star} {}{:>2}{}  {}{:<width$}{}  {}{}{}", s.cyan, op.n, s.reset, s.bold, op.label, s.reset, s.dim, op.blurb, s.reset);
        }
    }
}

/// Resolve the operation selection: `--ops`, else prompt, else recommended.
fn select_ops(s: &Style, o: &Options, interactive: bool) -> Result<Vec<u8>, String> {
    if let Some(sel) = &o.ops {
        return parse_selection(sel);
    }
    if !interactive {
        // Default to the recommended set.
        let facts_dummy = Facts { packed: true, is_pe: true };
        let picks: Vec<u8> = OPS.iter().filter(|op| op_recommended(op, &facts_dummy)).map(|op| op.n).collect();
        if picks.is_empty() {
            return Err("no --ops given and stdin is not a terminal".to_owned());
        }
        return Ok(picks);
    }
    loop {
        print!("  {}>{} ", s.green, s.reset);
        std::io::stdout().flush().ok();
        let mut line = String::new();
        let n = std::io::stdin().read_line(&mut line).map_err(|e| format!("read selection: {e}"))?;
        if n == 0 {
            return Err("no operation selected".to_owned()); // EOF with nothing chosen
        }
        match parse_selection(&line) {
            Ok(picks) => return Ok(picks),
            Err(msg) => println!("    {}{msg} — try again{}", s.yellow, s.reset),
        }
    }
}

/// A single-choice step (engine, execution). Honors a non-interactive override,
/// else prompts, else returns the recommended default.
fn pick(s: &Style, given: &Option<String>, interactive: bool, title: &str, choices: &[(&str, &str)], rec: &str) -> Result<String, String> {
    if let Some(v) = given {
        let v = v.trim().to_lowercase();
        if let Some(found) = resolve_choice(&v, choices) {
            return Ok(found);
        }
        return Err(format!("unknown {title} {v:?} (choose: {})", choices.iter().map(|(k, _)| *k).collect::<Vec<_>>().join(", ")));
    }
    println!();
    println!("   {}{title}{}   ({}enter{} = {}{rec}{})", s.bold, s.reset, s.cyan, s.reset, s.green, s.reset);
    for (i, (k, blurb)) in choices.iter().enumerate() {
        let star = if *k == rec { format!("{}★{}", s.green, s.reset) } else { " ".to_owned() };
        println!("    {star} {}{:>2}{}  {}{:<10}{} {}{}{}", s.cyan, i + 1, s.reset, s.bold, k, s.reset, s.dim, blurb, s.reset);
    }
    if !interactive {
        return Ok(rec.to_owned());
    }
    loop {
        print!("  {}>{} ", s.green, s.reset);
        std::io::stdout().flush().ok();
        let mut line = String::new();
        let n = std::io::stdin().read_line(&mut line).map_err(|e| format!("read {title}: {e}"))?;
        if n == 0 {
            return Ok(rec.to_owned()); // EOF: take the recommended default
        }
        let v = line.trim().to_lowercase();
        if v.is_empty() {
            return Ok(rec.to_owned());
        }
        if let Some(found) = resolve_choice(&v, choices) {
            return Ok(found);
        }
        println!("    {}not a choice — enter 1-{}, a name, or press enter for {rec}{}", s.yellow, choices.len(), s.reset);
    }
}

/// Resolve a single-choice entry by 1-based number or by (case-folded) name.
fn resolve_choice(v: &str, choices: &[(&str, &str)]) -> Option<String> {
    if let Ok(n) = v.parse::<usize>() {
        return choices.get(n.checked_sub(1)?).map(|(k, _)| (*k).to_owned());
    }
    choices.iter().find(|(k, _)| *k == v).map(|(k, _)| (*k).to_owned())
}

fn confirm_native(s: &Style, interactive: bool, assume_yes: bool) -> bool {
    if assume_yes {
        return true;
    }
    if !interactive {
        return false; // never arm native non-interactively without --assume-yes
    }
    println!();
    println!("  {}{}⚠ native execution runs the UNTRUSTED target on your real CPU.{}", s.bold, s.red, s.reset);
    print!("  {}type 'yes' to arm native, anything else to decline:{} ", s.yellow, s.reset);
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).ok();
    line.trim().eq_ignore_ascii_case("yes")
}

/// Global flags implied by the execution strategy (all are clap `global=true`).
fn exec_globals(exec: &str) -> Vec<String> {
    match exec {
        "symbolic" | "dynamic" => vec!["--symex".to_owned()],
        "native" => vec!["--nativeexec".to_owned()],
        _ => Vec::new(),
    }
}

/// Builds and runs one operation, translating (op, engine, exec) to a real
/// `vmpx` child command. Prints the exact command before running.
#[allow(clippy::too_many_arguments)]
fn run_op(s: &Style, exe: &Path, op: &Op, engine: &str, exec: &str, o: &Options, mapped: &Path, dir: &Path, stem: &str, produced: &mut Vec<String>) {
    let experimental = engine == "experimental" && op.experimental;
    let globals = exec_globals(exec);
    // A bare `vmpx <in> <out>` output path overrides the default for the
    // clean/auto deliverable; everything else keeps the derived artifact name.
    let out = match (&o.output, op.cmd) {
        (Some(p), "clean" | "auto") => p.clone(),
        _ => dir.join(format!("{stem}.{}", op.out_ext)),
    };

    // Ops needing extra args we can't synthesize: show the template, don't run.
    if op.kind == Kind::Extra {
        step(s, op.label, "needs extra arguments");
        println!("    {}try:{} {}vmpx {} <args> {}{}", s.dim, s.reset, s.cyan, op.cmd, path(mapped), s.reset);
        return;
    }

    // The experimental engine = the follower bootstrap fallback, turned on for
    // the recovery child via VMPX_FOLLOWER_BOOTSTRAP (set at spawn). It feeds the
    // real decompile/devirt/clean paths, not just a side report.
    let plan: (Vec<String>, bool) = if op.cmd == "devirt-wf" {
        // Devirt: vm-list -> whole-function decompile (follower fallback via env).
        return run_devirt(s, exe, mapped, dir, stem, &globals, experimental, produced);
    } else if op.kind == Kind::InOut {
        // Input+output ops write their own file. The subcommand token must come
        // first: the bare `vmpx <input>` positional otherwise swallows it.
        let input = if matches!(op.cmd, "unpack" | "generic-unpack" | "auto") { &o.input } else { mapped };
        let mut a: Vec<String> = Vec::new();
        if op.cmd == "auto" {
            a.push("auto".to_owned());
            a.extend(globals.clone());
            a.push("--no-prompt".to_owned());
            a.push("--dir".to_owned());
            a.push(path(dir).to_owned());
            a.push(path(input).to_owned());
            a.push(out.file_name().unwrap().to_string_lossy().into_owned());
        } else {
            a.push(op.cmd.to_owned());
            a.extend(globals.clone());
            a.push(path(input).to_owned());
            a.push(path(&out).to_owned());
        }
        (a, false)
    } else {
        // Mapped single-input ops: capture stdout. Subcommand first (see above).
        let mut a: Vec<String> = Vec::new();
        a.push(op.cmd.to_owned());
        a.extend(globals.clone());
        if op.cmd == "decompile" {
            a.push("--native".to_owned());
            a.push("--all".to_owned());
            a.push("--fast".to_owned());
        }
        if op.cmd == "follow" {
            a.push("--roles".to_owned());
        }
        a.push(path(mapped).to_owned());
        (a, true)
    };

    let (args, capture) = plan;
    step(s, op.label, &format!("→ {}", disp(&out)));
    let env_note = if experimental { "  VMPX_FOLLOWER_BOOTSTRAP=1" } else { "" };
    println!("    {}${env_note} vmpx {}{}", s.dim, args.join(" "), s.reset);
    let mut cmd = Command::new(exe);
    cmd.args(&args);
    if experimental {
        cmd.env("VMPX_FOLLOWER_BOOTSTRAP", "1");
    }
    let status = if capture {
        let file = match std::fs::File::create(&out) {
            Ok(f) => f,
            Err(e) => return fail(s, &format!("create {}: {e}", disp(&out))),
        };
        cmd.stdout(file).stderr(std::process::Stdio::null()).status()
    } else {
        cmd.status()
    };
    match status {
        Ok(st) if st.success() => {
            let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
            done(s, &format!("{} → {}", human_size(size), disp(&out)));
            produced.push(disp(&out).to_string());
        }
        Ok(st) => fail(s, &format!("exited {}", st.code().unwrap_or(-1))),
        Err(e) => fail(s, &format!("spawn: {e}")),
    }
}

/// Devirtualise: discover VM entries, then whole-function-devirt to C. With
/// `experimental`, turns on the follower bootstrap fallback for the child.
fn run_devirt(s: &Style, exe: &Path, mapped: &Path, dir: &Path, stem: &str, globals: &[String], experimental: bool, produced: &mut Vec<String>) {
    step(s, "Devirtualise", "discovering VM entries");
    let listing = Command::new(exe).args(["vm-list", path(mapped)]).output();
    let entries: Vec<String> = match listing {
        Ok(out) => String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.split_once("entry=").map(|(_, r)| r))
            .filter_map(|r| r.split_whitespace().next())
            .map(str::to_owned)
            .collect(),
        Err(e) => return fail(s, &format!("vm-list: {e}")),
    };
    if entries.is_empty() {
        return fail(s, "no VM entries discovered");
    }
    done(s, &format!("{} VM entries", entries.len()));
    let out = dir.join(format!("{stem}.devirt.c"));
    step(s, "Devirtualise", &format!("recovering → {}", disp(&out)));
    // Subcommand first, then globals: the bare `vmpx <input>` positional would
    // otherwise capture the subcommand token.
    let mut args: Vec<String> = vec!["decompile".to_owned()];
    args.extend(globals.iter().filter(|g| *g != "--symex").cloned());
    args.extend(["--wf", "--symex", "--fast", "--instruction-limit", "40000"].iter().map(|x| (*x).to_owned()));
    for e in &entries {
        args.push("--rva".to_owned());
        args.push(e.clone());
    }
    args.push(path(mapped).to_owned());
    let env_note = if experimental { "  VMPX_FOLLOWER_BOOTSTRAP=1" } else { "" };
    println!("    {}${env_note} vmpx {}{}", s.dim, args.join(" "), s.reset);
    let file = match std::fs::File::create(&out) {
        Ok(f) => f,
        Err(e) => return fail(s, &format!("create {}: {e}", disp(&out))),
    };
    let mut cmd = Command::new(exe);
    cmd.args(&args);
    if experimental {
        cmd.env("VMPX_FOLLOWER_BOOTSTRAP", "1");
    }
    match cmd.stdout(file).stderr(std::process::Stdio::null()).status() {
        Ok(st) if st.success() => {
            let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
            done(s, &format!("{} → {}", human_size(size), disp(&out)));
            produced.push(disp(&out));
        }
        Ok(st) => fail(s, &format!("exited {}", st.code().unwrap_or(-1))),
        Err(e) => fail(s, &format!("spawn: {e}")),
    }
}

fn path(p: &Path) -> &str {
    p.to_str().unwrap_or("")
}

fn disp(p: &Path) -> String {
    p.display().to_string().replace('\\', "/")
}

fn step(s: &Style, label: &str, msg: &str) {
    println!("  {}▶{} {}{:<16}{} {}{msg}{}", s.cyan, s.reset, s.bold, label, s.reset, s.dim, s.reset);
}

fn done(s: &Style, msg: &str) {
    println!("    {}✓{} {msg}", s.green, s.reset);
}

fn fail(s: &Style, msg: &str) {
    println!("    {}✗{} {msg}", s.red, s.reset);
}

/// Parse `1,3` / `1 3` / `all` into the set of selected op numbers.
fn parse_selection(sel: &str) -> Result<Vec<u8>, String> {
    let sel = sel.trim();
    if sel.eq_ignore_ascii_case("all") || sel == "*" {
        return Ok(OPS.iter().map(|o| o.n).collect());
    }
    let mut picks: Vec<u8> = sel
        .split([',', ' ', '\t'])
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse::<u8>().ok())
        .filter(|n| OPS.iter().any(|o| o.n == *n))
        .collect();
    picks.sort_unstable();
    picks.dedup();
    if picks.is_empty() {
        return Err(format!("no valid operation in selection {sel:?} (choose 1-{})", OPS.len()));
    }
    Ok(picks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_parses_lists_and_all() {
        assert_eq!(parse_selection("1,3").unwrap(), vec![1, 3]);
        assert_eq!(parse_selection(" 2 4 2 ").unwrap(), vec![2, 4]);
        assert_eq!(parse_selection("all").unwrap(), OPS.iter().map(|o| o.n).collect::<Vec<_>>());
        assert!(parse_selection("xyz").is_err());
    }

    #[test]
    fn every_op_number_is_unique_and_contiguous() {
        let mut ns: Vec<u8> = OPS.iter().map(|o| o.n).collect();
        ns.sort_unstable();
        ns.dedup();
        assert_eq!(ns.len(), OPS.len(), "duplicate op numbers");
        assert_eq!(ns, (1..=OPS.len() as u8).collect::<Vec<_>>(), "op numbers must be 1..=N");
    }

    #[test]
    fn choice_resolves_by_number_or_name() {
        let c = &[("proven", "a"), ("experimental", "b")];
        assert_eq!(resolve_choice("1", c).as_deref(), Some("proven"));
        assert_eq!(resolve_choice("2", c).as_deref(), Some("experimental"));
        assert_eq!(resolve_choice("experimental", c).as_deref(), Some("experimental"));
        assert_eq!(resolve_choice("0", c), None);
        assert_eq!(resolve_choice("3", c), None);
        assert_eq!(resolve_choice("nope", c), None);
    }

    #[test]
    fn exec_globals_map_to_valid_flags() {
        assert_eq!(exec_globals("static"), Vec::<String>::new());
        assert_eq!(exec_globals("symbolic"), vec!["--symex"]);
        assert_eq!(exec_globals("native"), vec!["--nativeexec"]);
    }

    #[test]
    fn recommendations_track_packed() {
        let packed = Facts { packed: true, is_pe: true };
        assert_eq!(recommended_engine(&packed), "experimental");
        assert_eq!(recommended_exec(&packed), "symbolic");
        let native = Facts { packed: false, is_pe: true };
        assert_eq!(recommended_engine(&native), "proven");
        assert_eq!(recommended_exec(&native), "static");
    }
}
