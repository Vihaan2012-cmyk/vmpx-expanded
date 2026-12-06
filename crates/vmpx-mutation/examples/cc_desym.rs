//! Trace-composition symbolic de-mutator (generalizes over any mutated handler).
//! Takes a concrete lockstep trace (rip + 16 GPRs + rflags per step) and an
//! RVA-mapped image, splits the executed path into basic blocks, lifts each with
//! lift_native_block (VmAlgebra MBA-aware symbolic lifter), and composes them by
//! substituting block-entry register inputs and forwarding stack stores to loads.
//! Genuine memory reads (e.g. the integrity hash, the expected constant) remain
//! symbolic leaves, so the chosen store's value becomes f(inputs) with the junk
//! arithmetic collapsed. Prints the simplified value stored to a target address
//! (the VIP cell), exposing the branchless select `mask ? box : clean`.
//! usage: cc_desym <rawmem.bin> <trace.bin> <start_step> <end_step> <target_addr_hex> [base_hex]
use std::collections::BTreeMap;

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use vmpx_disasm::{Gpr, Width};
use vmpx_mutation::cfg_recovery::{lift_native_block_with, CfgOptions};
use vmpx_vm::{BitWidth, Expr, ExprKind};

const STEP: usize = 18 * 8;

fn gprs() -> [Gpr; 16] {
    [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx, Gpr::Rsp, Gpr::Rbp, Gpr::Rsi, Gpr::Rdi,
        Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
    ]
}

fn width_bits(w: Width) -> u32 {
    w.bits()
}

/// Forward stack stores into loads: replace Load{addr} with the most-recent store
/// whose simplified address matches and whose width matches; leave genuine
/// (unmatched) loads symbolic.
fn forward(e: &Expr, mem: &[(Expr, Expr, u32)]) -> Expr {
    match &e.kind {
        ExprKind::Load { address } => {
            let a = forward(address, mem).simplify();
            let wb = e.width.bits();
            for (sa, sv, sw) in mem.iter().rev() {
                if *sw == wb && sa.simplify() == a {
                    return sv.clone();
                }
            }
            Expr::load(e.width, a)
        }
        ExprKind::Unary { op, value } => Expr::unary(*op, forward(value, mem)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, forward(left, mem), forward(right, mem)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, forward(value, mem)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Concat { high, low } => {
            Expr::concat(forward(high, mem), forward(low, mem)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Resize { op, value } => {
            Expr::resize(*op, e.width, forward(value, mem)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Intrinsic { name, arguments } => {
            Expr::intrinsic(e.width, name.clone(), arguments.iter().map(|a| forward(a, mem)).collect())
        }
        _ => e.clone(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let img = std::fs::read(&a[1]).expect("rawmem");
    let trace = std::fs::read(&a[2]).expect("trace");
    let start: usize = a[3].parse().expect("start");
    let end: usize = a[4].parse().expect("end");
    let target: u64 = u64::from_str_radix(a[5].trim_start_matches("0x"), 16).expect("target");
    let base: u64 = a.get(6).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0x180000000);

    let nsteps = trace.len() / STEP;
    let rip_at = |i: usize| u64::from_le_bytes(trace[i * STEP..i * STEP + 8].try_into().unwrap());
    let end = end.min(nsteps);

    // Build straight-line byte segments [start,end) from the executed trace, split
    // at every control-transfer AND every unmodeled instruction (lock/rep). The
    // terminator/unmodeled instruction itself is excluded: its bytes are not lifted
    // (control-flow has no data effect; a lock VM-mutex op is off the data path).
    let decode = |rip: u64| {
        let off = rip.wrapping_sub(base) as usize;
        let mut d = Decoder::with_ip(64, &img[off..(off + 16).min(img.len())], rip, DecoderOptions::NONE);
        d.decode()
    };
    let mut segs: Vec<(u64, u64)> = Vec::new();
    let mut seg_start = rip_at(start);
    let mut seg_end = seg_start;
    for i in start..end {
        let rip = rip_at(i);
        let off = rip.wrapping_sub(base) as usize;
        if off + 16 > img.len() {
            break;
        }
        let insn = decode(rip);
        let is_ctrl = insn.flow_control() != FlowControl::Next;
        let is_unmodeled = insn.has_lock_prefix() || insn.has_rep_prefix() || insn.has_repne_prefix();
        if is_ctrl || is_unmodeled {
            if rip > seg_start {
                segs.push((seg_start, rip));
            }
            seg_start = if i + 1 < end { rip_at(i + 1) } else { rip };
            seg_end = seg_start;
        } else {
            seg_end = rip + insn.len() as u64;
        }
    }
    if seg_end > seg_start {
        segs.push((seg_start, seg_end));
    }
    eprintln!("segments: {}", segs.len());
    let mut opts = CfgOptions::PROVEN;
    opts.opaque_unprovable_load = true;

    // Concolic seed: registers take their CONCRETE trace value at the start step
    // (so addresses resolve exactly and stack push/pop forwards correctly); memory
    // reads stay symbolic `load` leaves, so the hash the verdict depends on surfaces
    // as load(...) in the result. VMPX_SYM_REGS=rax,rbp,... forces those registers
    // symbolic instead (to expose a register-resident verdict input).
    let sym_regs: std::collections::BTreeSet<String> = std::env::var("VMPX_SYM_REGS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_lowercase()).collect())
        .unwrap_or_default();
    let reg_val = |k: usize| u64::from_le_bytes(trace[start * STEP + 8 + 8 * k..start * STEP + 16 + 8 * k].try_into().unwrap());
    let mut regs: BTreeMap<Gpr, Expr> = BTreeMap::new();
    for (k, g) in gprs().into_iter().enumerate() {
        if sym_regs.contains(g.name()) {
            regs.insert(g, Expr::register(BitWidth::W64, g.input_name()));
        } else {
            regs.insert(g, Expr::constant(BitWidth::W64, reg_val(k)));
        }
    }
    let mut mem: Vec<(Expr, Expr, u32)> = Vec::new();
    let mut found: Option<Expr> = None;

    for (bi, &(ip, ipend)) in segs.iter().enumerate() {
        let off = ip.wrapping_sub(base) as usize;
        let offend = ipend.wrapping_sub(base) as usize;
        if offend > img.len() || offend <= off {
            continue;
        }
        let bs = match lift_native_block_with(&img[off..offend], ip, opts) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("seg {bi} @ {ip:#x}-{ipend:#x} lift error: {e:?}");
                continue;
            }
        };
        // Substitution map: block-entry reg inputs -> current state.
        let mut sub: BTreeMap<String, Expr> = BTreeMap::new();
        for g in gprs() {
            sub.insert(g.input_name(), regs[&g].clone());
        }
        let resolve = |e: &Expr, mem: &[(Expr, Expr, u32)]| -> Expr {
            let s = e.substitute(&sub).unwrap_or_else(|_| e.clone());
            forward(&s, mem).simplify()
        };
        // Resolve this block's stores against current memory, then append.
        let mut new_writes: Vec<(Expr, Expr, u32)> = Vec::new();
        for w in &bs.writes {
            let addr = resolve(&w.address, &mem);
            let val = resolve(&w.value, &mem);
            let wb = width_bits(w.width);
            // Target-address hit?
            if let ExprKind::Const { value } = addr.simplify().kind {
                if value == target {
                    found = Some(val.clone());
                }
            }
            new_writes.push((addr, val, wb));
        }
        for w in &new_writes {
            mem.push(w.clone());
        }
        // Update registers.
        let mut newregs = regs.clone();
        for (g, e) in &bs.regs {
            newregs.insert(*g, resolve(e, &mem));
        }
        regs = newregs;
    }

    println!("=== final RSP = {:?}", regs[&Gpr::Rsp].simplify());
    match found {
        Some(v) => {
            let s = v.simplify();
            println!("=== STORE to target {target:#x} value (simplified) ===");
            println!("{s:?}");
        }
        None => {
            println!("no store to target {target:#x} found in [{start},{end}]");
            // Fallback: dump the final VIP-cell-holding register region candidates.
            for g in gprs() {
                let e = regs[&g].simplify();
                let s = format!("{e:?}");
                if s.len() < 400 {
                    println!("  {}={s}", g.name());
                }
            }
        }
    }
}
