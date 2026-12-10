//! Lightweight net-VSP ranker for captured Oreans VM functions.
//!
//! `<img> <vmfuncs-dir-or-seq-files...>`: for each `ctxNNN.seq.txt`, traces the
//! handler bodies and threads ONLY `rsp` (no per-register / flag / memory / image
//! threading — stack deltas are constant arithmetic on `rsp`). Prints a ranked
//! table of net `rsp` delta so a clean leaf callee (balanced / small positive
//! unwind back to the entry frame) can be told apart from a protector
//! continuation (large negative delta that never unwinds, like ctx027).
//!
//! This is the cheap probe that picks the first clean target for exit-frame
//! recovery, without paying for full `compose_sequence`.

use iced_x86::FlowControl;
use vmpx_disasm::{DirectJumpTraceLimits, Gpr, trace_direct_jump_fragments};
use vmpx_mutation::{BitWidth, Expr, lift_native_block};
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::ExprKind;

fn subst_rsp(e: &Expr, rsp: &Expr) -> Expr {
    match &e.kind {
        ExprKind::Register { name } if name == "rsp_in" => rsp.clone(),
        ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
        ExprKind::Load { address } => Expr::load(e.width, subst_rsp(address, rsp)),
        ExprKind::Unary { op, value } => Expr::unary(*op, subst_rsp(value, rsp)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, subst_rsp(left, rsp), subst_rsp(right, rsp)).expect("width")
        }
        ExprKind::Extract { value, lsb } => Expr::extract(e.width, *lsb, subst_rsp(value, rsp)).expect("width"),
        ExprKind::Concat { high, low } => Expr::concat(subst_rsp(high, rsp), subst_rsp(low, rsp)).expect("width"),
        ExprKind::Resize { op, value } => Expr::resize(*op, e.width, subst_rsp(value, rsp)).expect("width"),
        ExprKind::Intrinsic { name, arguments } => Expr::intrinsic(
            e.width,
            name.clone(),
            arguments.iter().map(|a| subst_rsp(a, rsp)).collect(),
        ),
    }
}

/// `rsp_in + const` (either order) → signed const. None if not that shape.
fn const_delta(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Register { name } if name == "rsp_in" => Some(0),
        ExprKind::Binary { op, left, right } if format!("{op:?}") == "Add" => {
            match (&left.kind, &right.kind) {
                (ExprKind::Register { name }, ExprKind::Const { value }) if name == "rsp_in" => Some(*value as i64),
                (ExprKind::Const { value }, ExprKind::Register { name }) if name == "rsp_in" => Some(*value as i64),
                _ => None,
            }
        }
        _ => None,
    }
}

struct Scan {
    dispatches: usize,
    delta: Option<i64>,
    nonconst_at: Option<usize>,
}

fn scan(pe: &PeImage, seq: &[u32]) -> Scan {
    let rsp_gpr = Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap();
    let mut rsp = Expr::register(BitWidth::W64, "rsp_in");
    let mut nonconst_at = None;

    for (i, &rva) in seq.iter().enumerate() {
        let mut limits = DirectJumpTraceLimits::default();
        limits.follow_conditional_fallthrough = true;
        limits.max_conditional_continuations = 256;
        let Ok(trace) = trace_direct_jump_fragments(pe, Rva(rva), limits) else { continue };
        for ins in trace.instructions().take(4000) {
            if ins.instruction.flow_control() != FlowControl::Next {
                continue;
            }
            let Ok(sem) = lift_native_block(&ins.bytes, u64::from(ins.rva.0)) else { continue };
            for (g, e) in &sem.regs {
                if *g == rsp_gpr {
                    rsp = subst_rsp(e, &rsp).simplify();
                    if nonconst_at.is_none() && const_delta(&rsp).is_none() {
                        nonconst_at = Some(i);
                    }
                }
            }
        }
    }
    Scan { dispatches: seq.len(), delta: const_delta(&rsp), nonconst_at }
}

fn read_seq(path: &std::path::Path) -> Vec<u32> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter_map(|l| u32::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: vm_vspscan <img> <vmfuncs-dir | seq-files...>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();

    // Collect seq files: a directory arg expands to its *.seq.txt, else literal files.
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for a in &args[2..] {
        let p = std::path::PathBuf::from(a);
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                for e in rd.flatten() {
                    let fp = e.path();
                    if fp.to_string_lossy().ends_with(".seq.txt") {
                        files.push(fp);
                    }
                }
            }
        } else {
            files.push(p);
        }
    }
    files.sort();

    let mut rows: Vec<(String, Scan)> = Vec::new();
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().replace(".seq.txt", "");
        rows.push((name, scan(&pe, &read_seq(f))));
    }

    // Rank: clean-callee candidates first (constant delta, closest to >= 0),
    // then non-constant, then large-negative continuations.
    rows.sort_by_key(|(_, s)| match s.delta {
        Some(d) => (0i64, -d), // constant: prefer larger (less negative / positive) delta
        None => (1, 0),
    });

    println!("{:<10} {:>11} {:>14}  note", "func", "dispatches", "net vsp_delta");
    println!("{}", "-".repeat(56));
    for (name, s) in &rows {
        let (delta_s, note) = match s.delta {
            Some(d) if d >= 0 => (format!("{d:+}"), "clean-callee candidate (balanced/unwinds)".to_string()),
            Some(d) if d >= -64 => (format!("{d:+}"), "small negative (near-balanced)".to_string()),
            Some(d) => (format!("{d:+}"), "continuation (deep unbalanced frame)".to_string()),
            None => (
                "non-const".to_string(),
                match s.nonconst_at {
                    Some(i) => format!("rsp became reg/mem-dependent at dispatch #{i} (stack switch?)"),
                    None => "rsp non-constant".to_string(),
                },
            ),
        };
        println!("{:<10} {:>11} {:>14}  {}", name, s.dispatches, delta_s, note);
    }
}
