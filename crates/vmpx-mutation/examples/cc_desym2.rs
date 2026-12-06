//! Per-instruction concrete-address symbolic executor over a lockstep trace.
//! Unlike cc_desym (static block aliasing → opaque loads), this evaluates every
//! memory address CONCRETELY from the trace registers, so store→load forwarding is
//! exact. Register VALUES stay symbolic; a chosen memory region (VMPX_SYM_MEM=lo-hi)
//! or register set (VMPX_SYM_REGS) is the symbolic input, everything else concrete.
//! The value stored to a target address then becomes f(symbolic input), exposing
//! the integrity verdict select. Fully-concrete (no sym input) validates against the
//! trace (target store must equal its concrete trace value).
//! usage: cc_desym2 <rawmem> <trace> <start> <end> <target_addr_hex> [base_hex]
use std::collections::BTreeMap;

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use vmpx_disasm::Gpr;
use vmpx_mutation::cfg_recovery::{lift_native_block_with, CfgOptions};
use vmpx_vm::{BitWidth, Expr, ExprKind};

const STEP: usize = 18 * 8;

fn gprs() -> [Gpr; 16] {
    [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx, Gpr::Rsp, Gpr::Rbp, Gpr::Rsi, Gpr::Rdi,
        Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
    ]
}

struct Ctx<'a> {
    concrete: &'a BTreeMap<String, Expr>, // reg_in -> const(trace value at this step)
    sym: &'a BTreeMap<Gpr, Expr>,         // current symbolic reg state
    mem: &'a BTreeMap<u64, Expr>,         // concrete addr -> symbolic value
    img: &'a [u8],
    base: u64,
    sym_lo: u64,
    sym_hi: u64,
    reads: &'a mut Vec<u64>,
}

fn gpr_from_in(name: &str) -> Option<Gpr> {
    for g in gprs() {
        if g.input_name() == name {
            return Some(g);
        }
    }
    None
}

/// Resolve an expression: Load addresses are concretized from trace regs and
/// forwarded from mem/image; other register leaves become the current symbolic value.
fn resolve(e: &Expr, c: &mut Ctx) -> Expr {
    match &e.kind {
        ExprKind::Load { address } => {
            let a = address.substitute(c.concrete).map(|x| x.simplify()).unwrap_or_else(|_| address.as_ref().clone());
            if let ExprKind::Const { value } = a.kind {
                c.reads.push(value);
                let wbytes = (e.width.bits() / 8) as usize;
                if value >= c.sym_lo && value < c.sym_hi {
                    return Expr::register(e.width, format!("mem_{value:#x}"));
                }
                if let Some(v) = c.mem.get(&value) {
                    return v.clone();
                }
                // image/external memory: concrete constant from rawmem
                let off = value.wrapping_sub(c.base) as usize;
                if off + wbytes <= c.img.len() && wbytes <= 8 {
                    let mut buf = [0u8; 8];
                    buf[..wbytes].copy_from_slice(&c.img[off..off + wbytes]);
                    return Expr::constant(e.width, u64::from_le_bytes(buf));
                }
                return Expr::register(e.width, format!("ext_{value:#x}"));
            }
            Expr::load(e.width, a)
        }
        ExprKind::Register { name } => {
            if let Some(g) = gpr_from_in(name) {
                // width handling: inputs are W64; resize if needed handled by callers
                c.sym[&g].clone()
            } else {
                e.clone()
            }
        }
        ExprKind::Unary { op, value } => Expr::unary(*op, resolve(value, c)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, resolve(left, c), resolve(right, c)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, resolve(value, c)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Concat { high, low } => {
            Expr::concat(resolve(high, c), resolve(low, c)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Resize { op, value } => {
            Expr::resize(*op, e.width, resolve(value, c)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Intrinsic { name, arguments } => {
            Expr::intrinsic(e.width, name.clone(), arguments.iter().map(|x| resolve(x, c)).collect())
        }
        _ => e.clone(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let img = std::fs::read(&a[1]).expect("rawmem");
    let trace = std::fs::read(&a[2]).expect("trace");
    let start: usize = a[3].parse().unwrap();
    let end: usize = a[4].parse().unwrap();
    let target: u64 = u64::from_str_radix(a[5].trim_start_matches("0x"), 16).unwrap();
    let base: u64 = a.get(6).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0x180000000);
    let (sym_lo, sym_hi) = std::env::var("VMPX_SYM_MEM").ok().and_then(|v| {
        let p: Vec<_> = v.split('-').collect();
        Some((u64::from_str_radix(p[0].trim_start_matches("0x"), 16).ok()?, u64::from_str_radix(p.get(1)?.trim_start_matches("0x"), 16).ok()?))
    }).unwrap_or((1, 0));
    let sym_regs: std::collections::BTreeSet<String> = std::env::var("VMPX_SYM_REGS").ok().map(|v| v.split(',').map(|s| s.trim().to_lowercase()).collect()).unwrap_or_default();

    let nsteps = trace.len() / STEP;
    let end = end.min(nsteps);
    let reg_at = |i: usize, k: usize| u64::from_le_bytes(trace[i * STEP + 8 + 8 * k..i * STEP + 16 + 8 * k].try_into().unwrap());
    let rip_at = |i: usize| u64::from_le_bytes(trace[i * STEP..i * STEP + 8].try_into().unwrap());

    // Initial symbolic register state = PRE-state of `start`. The trace records
    // POST-instruction state, so pre-state of step i is reg_at(i-1).
    assert!(start >= 1, "start must be >= 1 (need pre-state)");
    let mut sym: BTreeMap<Gpr, Expr> = BTreeMap::new();
    for (k, g) in gprs().into_iter().enumerate() {
        if sym_regs.contains(g.name()) {
            sym.insert(g, Expr::register(BitWidth::W64, g.input_name()));
        } else {
            sym.insert(g, Expr::constant(BitWidth::W64, reg_at(start - 1, k)));
        }
    }
    let mut mem: BTreeMap<u64, Expr> = BTreeMap::new();
    let mut reads: Vec<u64> = Vec::new();
    let mut found: Option<(usize, Expr)> = None;
    let mut unmodeled = 0u64;

    let watch = std::env::var("VMPX_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"),16).ok());
    let opts = CfgOptions::PROVEN;
    for i in start..end {
        let rip = rip_at(i);
        let off = rip.wrapping_sub(base) as usize;
        if off + 16 > img.len() {
            break;
        }
        let mut dec = Decoder::with_ip(64, &img[off..off + 16], rip, DecoderOptions::NONE);
        let insn = dec.decode();
        let ilen = insn.len();
        // concrete reg map = PRE-state of step i = reg_at(i-1) (trace is post-state).
        let mut concrete: BTreeMap<String, Expr> = BTreeMap::new();
        for (k, g) in gprs().into_iter().enumerate() {
            concrete.insert(g.input_name(), Expr::constant(BitWidth::W64, reg_at(i - 1, k)));
        }
        if insn.flow_control() != FlowControl::Next || insn.has_lock_prefix() || insn.has_rep_prefix() {
            // Concretization barrier: resync all regs to the next step's concrete
            // values (symbolic info through this instr is dropped — off the modeled
            // data path). Memory effect (if any) approximated via its concrete store.
            for (k, g) in gprs().into_iter().enumerate() {
                sym.insert(g, Expr::constant(BitWidth::W64, reg_at(i, k)));
            }
            unmodeled += 1;
            continue;
        }
        let bs = match lift_native_block_with(&img[off..off + ilen], rip, opts) {
            Ok(b) => b,
            Err(_) => {
                if i + 1 < end {
                    for (k, g) in gprs().into_iter().enumerate() {
                        sym.insert(g, Expr::constant(BitWidth::W64, reg_at(i + 1, k)));
                    }
                }
                unmodeled += 1;
                continue;
            }
        };
        // Apply stores.
        for w in &bs.writes {
            let mut ctx = Ctx { concrete: &concrete, sym: &sym, mem: &mem, img: &img, base, sym_lo, sym_hi, reads: &mut reads };
            let addr = w.address.substitute(&concrete).map(|x| x.simplify()).unwrap_or_else(|_| w.address.clone());
            let val = resolve(&w.value, &mut ctx).simplify();
            if let ExprKind::Const { value } = addr.kind {
                if value == target {
                    found = Some((i, val.clone()));
                }
                if Some(value) == watch {
                    println!("[watch] step {i} rip={rip:#x} STORE [{value:#x}] = {:?}", val.simplify());
                }
                mem.insert(value, val);
            }
        }
        // Apply register updates.
        let mut newsym = sym.clone();
        for (g, e) in &bs.regs {
            let mut ctx = Ctx { concrete: &concrete, sym: &sym, mem: &mem, img: &img, base, sym_lo, sym_hi, reads: &mut reads };
            newsym.insert(*g, resolve(e, &mut ctx).simplify());
        }
        sym = newsym;
    }

    println!("steps {start}..{end}  unmodeled(barriers)={unmodeled}");
    // Validate: final concrete RSP vs trace
    println!("final sym rsp = {:?}", sym[&Gpr::Rsp].simplify());
    match found {
        Some((i, v)) => {
            println!("=== last STORE to {target:#x} at step {i}, value ===");
            println!("{:?}", v.simplify());
            // concrete trace value that should match (if fully concrete)
            // target is the VIP cell; its written value is the box VIP
            println!("(trace: box VIP = 0x18082bf20)");
        }
        None => println!("no store to {target:#x}"),
    }
    // Distinct read addresses OUTSIDE the known-noise regions (VM-context page,
    // bytecode regions, the native stack) — the candidate verdict/hash inputs.
    reads.sort_unstable();
    reads.dedup();
    let noise = |a: u64| {
        (base + 0x578000..base + 0x579000).contains(&a)  // VM context page
            || (base + 0x600000..base + 0x700000).contains(&a) // hash bytecode
            || (base + 0x800000..base + 0x900000).contains(&a) // box bytecode
            || (0x100003_f000..0x100004_0000).contains(&a)     // native stack
            || (base + 0x520000..base + 0x578000).contains(&a) // VM handler code
    };
    let cand: Vec<u64> = reads.iter().copied().filter(|a| !noise(*a)).collect();
    println!("candidate reads (outside ctx/bytecode/stack/handlers): {}", cand.len());
    for a in cand.iter().take(40) {
        let v = if *a >= base && (a.wrapping_sub(base) as usize) + 8 <= img.len() {
            format!("img64={:#x}", u64::from_le_bytes(img[(a - base) as usize..(a - base) as usize + 8].try_into().unwrap()))
        } else {
            "(non-image)".to_string()
        };
        println!("  {a:#x}  {v}");
    }
}
