//! Compose a captured VM handler sequence into the function's net semantics
//! (devirt step 4). Reads an ordered handler-RVA list (from vm_func_capture),
//! lifts each handler body, and chains the register/flag/VM-stack state across
//! the whole sequence -- the net stack writes + stack-pointer movement are what
//! the virtualized function computes. Same composition as `handlerbody`, carried
//! across handlers instead of within one.
//!
//! usage: vm_compose <flat_img> <handler_seq.txt> [max_handlers]
use std::collections::BTreeMap;

use iced_x86::FlowControl;
use vmpx_disasm::{DirectJumpTraceLimits, Flag, FlagState, Gpr, trace_direct_jump_fragments};
use vmpx_mutation::{BitWidth, Expr, lift_native_block};
use vmpx_pe::{ImageBase, PeImage, Rva, Va};
use vmpx_vm::ExprKind;

struct Img<'a> {
    data: &'a [u8],
    base: ImageBase,
}
impl Img<'_> {
    fn read(&self, va: u64, bits: u32) -> Option<u64> {
        let rva = self.base.checked_rva_of(Va(va))?;
        let off = rva.0 as usize;
        let wb = (bits / 8) as usize;
        if off + wb > self.data.len() {
            return None;
        }
        let mut v = 0u64;
        for i in 0..wb {
            v |= u64::from(self.data[off + i]) << (8 * i);
        }
        Some(v)
    }
}

fn pp(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Const { value } => format!("{value:#x}"),
        ExprKind::Register { name } => name.clone(),
        ExprKind::Load { address } => format!("load[{}]", pp(address)),
        ExprKind::Unary { op, value } => format!("{op:?}({})", pp(value)),
        ExprKind::Binary { op, left, right } => format!("({} {op:?} {})", pp(left), pp(right)),
        ExprKind::Extract { value, lsb } => format!("ext{}@{lsb}({})", e.width.bits(), pp(value)),
        ExprKind::Concat { high, low } => format!("cat({},{})", pp(high), pp(low)),
        ExprKind::Resize { op, value } => format!("{op:?}{}({})", e.width.bits(), pp(value)),
        ExprKind::Intrinsic { name, arguments } => {
            format!("{name}({})", arguments.iter().map(pp).collect::<Vec<_>>().join(","))
        }
    }
}

fn forward(e: &Expr, mem: &[(Expr, Expr, u32)], img: &Img) -> Expr {
    let rebuilt = match &e.kind {
        ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
        ExprKind::Load { address } => {
            let a = forward(address, mem, img).simplify();
            let w = e.width.bits();
            for (saddr, sval, sw) in mem.iter().rev() {
                if *sw == w && *saddr == a {
                    return sval.clone();
                }
            }
            if let ExprKind::Const { value } = &a.kind {
                if let Some(v) = img.read(*value, w) {
                    return Expr::constant(e.width, v);
                }
            }
            Expr::load(e.width, a)
        }
        ExprKind::Unary { op, value } => Expr::unary(*op, forward(value, mem, img)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, forward(left, mem, img), forward(right, mem, img)).expect("width")
        }
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, forward(value, mem, img)).expect("width")
        }
        ExprKind::Concat { high, low } => {
            Expr::concat(forward(high, mem, img), forward(low, mem, img)).expect("width")
        }
        ExprKind::Resize { op, value } => {
            Expr::resize(*op, e.width, forward(value, mem, img)).expect("width")
        }
        ExprKind::Intrinsic { name, arguments } => Expr::intrinsic(
            e.width,
            name.clone(),
            arguments.iter().map(|a| forward(a, mem, img)).collect(),
        ),
    };
    rebuilt.simplify()
}

fn subst(e: &Expr, repl: &BTreeMap<String, Expr>) -> Expr {
    e.substitute(repl).unwrap_or_else(|_| e.clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let img = Img { data: &bytes, base: pe.optional.image_base };
    let seq_txt = std::fs::read_to_string(&args[2]).unwrap();
    let max_handlers: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);

    // Dedup consecutive duplicate handler addresses (a dispatch can re-report the
    // same target); keep order.
    let mut handlers: Vec<Rva> = Vec::new();
    for line in seq_txt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(r) = u32::from_str_radix(line.trim_start_matches("0x"), 16) {
            if handlers.last().map(|p| p.0) != Some(r) {
                handlers.push(Rva(r));
            }
        }
    }
    println!("handlers in sequence: {} (unique {})", handlers.len(), {
        let s: std::collections::BTreeSet<u32> = handlers.iter().map(|r| r.0).collect();
        s.len()
    });
    handlers.truncate(max_handlers);

    // Carried composition state across the whole program.
    let mut regs: BTreeMap<Gpr, Expr> =
        Gpr::ALL.iter().map(|&g| (g, Expr::register(BitWidth::W64, &g.input_name()))).collect();
    let mut flags: BTreeMap<Flag, Expr> = BTreeMap::new();
    let mut mem: Vec<(Expr, Expr, u32)> = Vec::new();

    let (mut lifted, mut failed, mut hbodies) = (0usize, 0usize, 0usize);
    let mut limits = DirectJumpTraceLimits::default();
    limits.follow_conditional_fallthrough = true;
    limits.max_conditional_continuations = 64;

    for h in &handlers {
        let trace = match trace_direct_jump_fragments(&pe, *h, limits.clone()) {
            Ok(t) => t,
            Err(_) => {
                failed += 1;
                continue;
            }
        };
        hbodies += 1;
        for ins in trace.instructions() {
            if ins.instruction.flow_control() != FlowControl::Next {
                continue;
            }
            let sem = match lift_native_block(&ins.bytes, u64::from(ins.rva.0)) {
                Ok(s) => s,
                Err(_) => {
                    failed += 1;
                    continue;
                }
            };
            let mut repl: BTreeMap<String, Expr> =
                Gpr::ALL.iter().map(|&g| (g.input_name(), regs[&g].clone())).collect();
            for (f, e) in &flags {
                repl.insert(format!("{}_in", f.name()), e.clone());
            }
            let mut next = regs.clone();
            for (g, e) in &sem.regs {
                next.insert(*g, forward(&subst(e, &repl), &mem, &img));
            }
            let mut nflags = flags.clone();
            for (f, st) in &sem.flags {
                match st {
                    FlagState::Value(e) => {
                        nflags.insert(*f, forward(&subst(e, &repl), &mem, &img));
                    }
                    FlagState::Clobbered => {
                        nflags.remove(f);
                    }
                }
            }
            for w in &sem.writes {
                let a = forward(&subst(&w.address, &repl), &mem, &img);
                let v = forward(&subst(&w.value, &repl), &mem, &img);
                mem.push((a, v, w.width.bits()));
            }
            regs = next;
            flags = nflags;
            lifted += 1;
            // Keep the store log bounded: collapse to net last-write-wins.
            if mem.len() > 20_000 {
                let mut net: BTreeMap<(String, u32), (Expr, Expr)> = BTreeMap::new();
                for (a, v, w) in &mem {
                    net.insert((pp(a), *w), (a.clone(), v.clone()));
                }
                mem = net.into_values().map(|(a, v)| (a.clone(), v, 64)).collect();
            }
        }
    }

    eprintln!("handler bodies traced={hbodies} insns lifted={lifted} failed={failed} stores={}", mem.len());
    let rsp = regs[&Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap()].simplify();
    println!("\n=== net VM-stack-pointer movement ===\n  rsp = {}", pp(&rsp));
    println!("\n=== net stack/context writes (last-write-wins) ===");
    let mut net: BTreeMap<(String, u32), Expr> = BTreeMap::new();
    for (a, v, w) in &mem {
        net.insert((pp(a), *w), v.clone());
    }
    let mut shown = 0;
    for ((addr, w), v) in &net {
        let s = pp(v);
        if s == format!("load[{addr}]") {
            continue; // unchanged slot
        }
        let sh = if s.len() > 200 { format!("{}...", &s[..200]) } else { s };
        println!("  [{addr}] <-(w{w}) {sh}");
        shown += 1;
        if shown > 60 {
            println!("  ... ({} more)", net.len() - shown);
            break;
        }
    }
}
