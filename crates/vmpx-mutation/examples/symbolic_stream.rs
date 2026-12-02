//! SYMBOLIC self-VM stream decoder. Executes the handler decode code SYMBOLICALLY
//! (data reads from unknown memory become symbolic), so VMProtect's reversible
//! data-mutation of the key/VIP CANCELS under `Expr::simplify` (xor/MBA) and the
//! true, data-INDEPENDENT decode is recovered -- unlike concrete replay, which
//! diverges when a wrong data value fails to cancel. Reuses `lift_native_block`
//! per instruction (no x86 reimplementation) + Expr substitute/simplify.
//! usage: symbolic_stream <image> <dispatch_va_hex> <seed.txt> [max_handlers]
use std::collections::BTreeMap;
use std::rc::Rc;

use iced_x86::{ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction};
use vmpx_demutate::pipeline::demutate;
use vmpx_disasm::{Flag, Gpr};
use vmpx_mutation::{CfgOptions, ProblemClass, lift_native_block_with};
use vmpx_pe::{PeImage, Va};
use vmpx_tournament::Elo;
use vmpx_vm::{BinaryOp, BitWidth, Expr, ExprKind, ResizeOp};

#[derive(Clone)]
struct Sym<'a> {
    pe: &'a PeImage<'a>,
    regs: BTreeMap<Gpr, Expr>,
    flags: BTreeMap<Flag, Expr>,
    /// Only SYMBOLIC-ADDRESS writes (scanned linearly; small). A write with a
    /// CONCRETE address goes to `cmem` byte-addressed (its value may still be
    /// symbolic), so a concrete read is O(log n) instead of a per-byte linear scan
    /// of every prior write -- the decode was quadratic otherwise.
    /// (address, value, byte width); most recent last.
    stores: Vec<(Expr, Expr, u32)>,
    /// Concrete-address runtime writes, byte-addressed -> W8 value expr (Const for
    /// a concrete byte, Extract of a symbolic store value otherwise). Latest write
    /// per byte wins. Overrides `seed_mem`/image on read.
    cmem: BTreeMap<u64, Expr>,
    /// Immutable concrete memory snapshot (shared across forked states).
    seed_mem: Rc<BTreeMap<u64, u8>>,
    /// When set (SYM_ZEROFILL), an unseeded concrete read whose address lies in this
    /// [lo,hi] VM-stack span returns Const 0 instead of a free `mem_<addr>` variable:
    /// the capture dumper omits zero/untouched slots and the oracle reads them as 0,
    /// so within the captured frame span the sound value is 0. Excludes `sym_hole`.
    zerofill: Option<(u64, u64)>,
    /// SYM_SYMLO..SYM_SYMHI operand range kept symbolic; carved out of `zerofill`.
    sym_hole: Option<(u64, u64)>,
    elo: Rc<Elo>,
}

fn gpr_from_iced(r: iced_x86::Register) -> Option<Gpr> {
    use iced_x86::Register as R;
    Some(match r.full_register() {
        R::RAX => Gpr::Rax, R::RCX => Gpr::Rcx, R::RDX => Gpr::Rdx, R::RBX => Gpr::Rbx,
        R::RSP => Gpr::Rsp, R::RBP => Gpr::Rbp, R::RSI => Gpr::Rsi, R::RDI => Gpr::Rdi,
        R::R8 => Gpr::R8, R::R9 => Gpr::R9, R::R10 => Gpr::R10, R::R11 => Gpr::R11,
        R::R12 => Gpr::R12, R::R13 => Gpr::R13, R::R14 => Gpr::R14, R::R15 => Gpr::R15,
        _ => return None,
    })
}

const FLAGS: [Flag; 6] = [Flag::Cf, Flag::Zf, Flag::Sf, Flag::Of, Flag::Pf, Flag::Af];

use std::cell::Cell;
thread_local! {
    static N_INSN: Cell<u64> = const { Cell::new(0) };
    static N_PROVEN: Cell<u64> = const { Cell::new(0) };
    static N_FORK: Cell<u64> = const { Cell::new(0) };
    static CUR_IP: Cell<u64> = const { Cell::new(0) };
    static N_DEGEN: Cell<u64> = const { Cell::new(0) };
    static N_DEG2: Cell<u64> = const { Cell::new(0) };
    static N_ENTRY: Cell<u64> = const { Cell::new(0) };
    static VSP_LAST: Cell<(Option<u64>, Option<u64>)> = const { Cell::new((None, None)) };
    static RAX_SEEN: Cell<u64> = const { Cell::new(0) };
    static AT_N: Cell<u64> = const { Cell::new(0) };
    static HANDLER_IDX: Cell<u64> = const { Cell::new(0) };
    static HANDLER_VA: Cell<u64> = const { Cell::new(0) };
}
fn bump(c: &'static std::thread::LocalKey<Cell<u64>>) { c.with(|x| x.set(x.get() + 1)); }

fn c8(v: u64) -> Expr { Expr::constant(BitWidth::W8, v) }

/// Bitvector definition of `zf`/`sf` over a (possibly symbolic) result, exposing
/// the predicate's structure to simplification. `zf(v) = (v==0)`, `sf(v) = top bit`.
fn expand_flag(name: &str, args: &[Expr]) -> Option<Expr> {
    use vmpx_vm::{ResizeOp, UnaryOp};
    let v = args.first()?.clone();
    let bits = u64::from(v.width.bytes() * 8);
    let topsh = Expr::constant(v.width, bits - 1);
    let trunc8 = |e: Expr| Expr::resize(ResizeOp::Truncate, BitWidth::W8, e).ok();
    match name {
        "zf" => {
            // 1 iff v != 0 : ((v | -v) >> (bits-1)); zf = that ^ 1.
            let nz = Expr::binary(
                BinaryOp::Shr,
                Expr::binary(BinaryOp::Or, v.clone(), Expr::unary(UnaryOp::Neg, v)).ok()?,
                topsh,
            )
            .ok()?;
            Some(xor8(trunc8(nz)?, c8(1)))
        }
        "sf" => {
            let s = Expr::binary(BinaryOp::Shr, v, topsh).ok()?;
            Some(Expr::binary(BinaryOp::And, trunc8(s)?, c8(1)).ok()?)
        }
        _ => None,
    }
}

/// Evaluate a lift flag intrinsic (`zf`/`sf`/`pf`/`cf_<tag>`/`of_<tag>`) when all
/// its operands are constant -- the lift leaves these unevaluated, which is why
/// opaque branches looked symbolic. Returns the 0/1 `Expr`, or `None` if not a
/// foldable flag (then the branch stays symbolic and forks).
fn fold_flag(name: &str, args: &[Expr]) -> Option<Expr> {
    let cs: Vec<(u64, u32)> = args
        .iter()
        .map(|a| match &a.kind {
            ExprKind::Const { value } => Some((*value, a.width.bytes() * 8)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let (v0, bits) = *cs.first()?;
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let sb = |v: u64| (v >> (bits - 1)) & 1;
    let val: u64 = match name {
        "zf" => u64::from(v0 & mask == 0),
        "sf" => sb(v0),
        "pf" => u64::from((v0 & 0xff).count_ones() % 2 == 0),
        // Auxiliary carry = carry/borrow out of bit 3: ((a ^ b ^ result) >> 4) & 1.
        n if n.starts_with("af_") => {
            let a = v0;
            let b = cs.get(1)?.0;
            let c = cs.get(2).map_or(0, |x| x.0 & 1);
            let result = match &n[3..] {
                "add" => a.wrapping_add(b),
                "adc" => a.wrapping_add(b).wrapping_add(c),
                "sub" | "cmp" => a.wrapping_sub(b),
                "sbb" => a.wrapping_sub(b).wrapping_sub(c),
                "neg" => 0u64.wrapping_sub(a),
                "inc" => a.wrapping_add(1),
                "dec" => a.wrapping_sub(1),
                _ => return None,
            };
            (a ^ b ^ result) >> 4 & 1
        }
        n if n.starts_with("cf_") => {
            let a = v0 & mask;
            let b = cs.get(1)?.0 & mask;
            let c = cs.get(2).map_or(0, |x| x.0 & 1);
            match &n[3..] {
                "sub" | "cmp" => u64::from(a < b),
                "sbb" => u64::from(u128::from(a) < u128::from(b) + u128::from(c)),
                "add" => u64::from(a.wrapping_add(b) & mask < a),
                "adc" => u64::from(u128::from(a) + u128::from(b) + u128::from(c) > u128::from(mask)),
                "and" | "or" | "xor" | "test" => 0,
                "neg" => u64::from(a != 0),
                _ => return None,
            }
        }
        n if n.starts_with("of_") => {
            let a = v0 & mask;
            let b = cs.get(1)?.0 & mask;
            let c = cs.get(2).map_or(0, |x| x.0 & 1);
            match &n[3..] {
                "sub" | "cmp" => {
                    let r = a.wrapping_sub(b) & mask;
                    u64::from(sb(a) != sb(b) && sb(a) != sb(r))
                }
                // a - b - carry: signed overflow iff a,b differ in sign and the
                // result's sign differs from a's.
                "sbb" => {
                    let r = a.wrapping_sub(b).wrapping_sub(c) & mask;
                    u64::from(sb(a) != sb(b) && sb(a) != sb(r))
                }
                "add" => {
                    let r = a.wrapping_add(b) & mask;
                    u64::from(sb(a) == sb(b) && sb(a) != sb(r))
                }
                // a + b + carry: signed overflow iff a,b share a sign and the
                // result's sign differs from it.
                "adc" => {
                    let r = a.wrapping_add(b).wrapping_add(c) & mask;
                    u64::from(sb(a) == sb(b) && sb(a) != sb(r))
                }
                "and" | "or" | "xor" | "test" => 0,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(c8(val))
}
fn xor8(a: Expr, b: Expr) -> Expr {
    Expr::binary(BinaryOp::Xor, a, b).unwrap_or_else(|_| c8(0))
}

/// Count expr nodes up to `cap` (treats shared nodes as a tree, but bounded so
/// it can't hang on a pathological DAG). Returns `cap` iff the expr is >= cap.
fn expr_size_capped(e: &Expr, cap: usize) -> usize {
    fn go(e: &Expr, budget: &mut usize) {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        match &e.kind {
            ExprKind::Unary { value, .. }
            | ExprKind::Resize { value, .. }
            | ExprKind::Extract { value, .. } => go(value, budget),
            ExprKind::Load { address } => go(address, budget),
            ExprKind::Binary { left, right, .. } => {
                go(left, budget);
                go(right, budget);
            }
            ExprKind::Concat { high, low } => {
                go(high, budget);
                go(low, budget);
            }
            ExprKind::Intrinsic { arguments, .. } => {
                for a in arguments {
                    go(a, budget);
                }
            }
            _ => {}
        }
    }
    let mut b = cap;
    go(e, &mut b);
    cap - b
}

// WIDENING: when a bound register/flag expr grows past a size cap (un-cancelled
// mutation over genuinely-symbolic data -- e.g. a data-dependent reg-file read),
// replace it with a FRESH symbolic term keyed by (ip, slot). Sound (it only
// over-approximates an already-symbolic value as unknown) and it stops the
// exponential simplify/solve blow-up that a genuine VM data branch triggers. A
// concrete value folds to a Const (size 1) and is never widened.
thread_local! {
    static WIDEN_CAP: Cell<usize> = const { Cell::new(8000) };
}
fn widen(e: Expr, ip: u64, slot: &str) -> Expr {
    let cap = WIDEN_CAP.with(Cell::get);
    if expr_size_capped(&e, cap) >= cap {
        if std::env::var("SYM_WIDEN_DBG").is_ok() && N_DEG2.with(Cell::get) < 1 {
            bump(&N_DEG2);
            let full = format!("{:?}", e.kind);
            eprintln!("WIDEN ip={ip:#x} slot={slot} size={}", expr_size_capped(&e, 30000));
            for k in ["Load","Intrinsic","Register","Concat","Extract","Resize","Unary","Const","Binary"] {
                eprint!(" {k}={}", full.matches(k).count());
            }
            eprintln!();
            // the distinct intrinsic names present (the unfolded flag-ops).
            let mut inames: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
            let mut rest = full.as_str();
            while let Some(p) = rest.find("name: \"") {
                rest = &rest[p + 7..];
                if let Some(q) = rest.find('"') {
                    *inames.entry(rest[..q].to_string()).or_default() += 1;
                    rest = &rest[q + 1..];
                }
            }
            eprintln!("  intrinsic names: {inames:?}");
        }
        Expr::register(e.width, format!("w_{ip:x}_{slot}"))
    } else {
        e
    }
}

impl<'a> Sym<'a> {
    fn new(pe: &'a PeImage<'a>) -> Self {
        let mut regs = BTreeMap::new();
        for g in Gpr::ALL {
            regs.insert(g, Expr::register(BitWidth::W64, g.name()));
        }
        let mut flags = BTreeMap::new();
        for f in FLAGS {
            flags.insert(f, Expr::constant(BitWidth::W8, 0));
        }
        Sym {
            pe,
            regs,
            flags,
            stores: Vec::new(),
            cmem: BTreeMap::new(),
            seed_mem: Rc::new(BTreeMap::new()),
            zerofill: None,
            sym_hole: None,
            elo: Rc::new(Elo::new()),
        }
    }

    /// The branch-taken predicate as a 0/1 Expr over the current symbolic flags.
    fn condition_expr(&self, cc: ConditionCode) -> Option<Expr> {
        let f = |fl: Flag| self.flags.get(&fl).cloned().unwrap_or_else(|| c8(0));
        let not = |e: Expr| xor8(e, c8(1));
        let xo = |a: Expr, b: Expr| xor8(a, b);
        let or = |a: Expr, b: Expr| Expr::binary(BinaryOp::Or, a, b).unwrap_or_else(|_| c8(0));
        let and = |a: Expr, b: Expr| Expr::binary(BinaryOp::And, a, b).unwrap_or_else(|_| c8(0));
        Some(match cc {
            ConditionCode::b => f(Flag::Cf),
            ConditionCode::ae => not(f(Flag::Cf)),
            ConditionCode::e => f(Flag::Zf),
            ConditionCode::ne => not(f(Flag::Zf)),
            ConditionCode::s => f(Flag::Sf),
            ConditionCode::ns => not(f(Flag::Sf)),
            ConditionCode::o => f(Flag::Of),
            ConditionCode::no => not(f(Flag::Of)),
            ConditionCode::p => f(Flag::Pf),
            ConditionCode::np => not(f(Flag::Pf)),
            ConditionCode::be => or(f(Flag::Cf), f(Flag::Zf)),
            ConditionCode::a => and(not(f(Flag::Cf)), not(f(Flag::Zf))),
            ConditionCode::l => xo(f(Flag::Sf), f(Flag::Of)),
            ConditionCode::ge => not(xo(f(Flag::Sf), f(Flag::Of))),
            ConditionCode::le => or(f(Flag::Zf), xo(f(Flag::Sf), f(Flag::Of))),
            ConditionCode::g => and(not(f(Flag::Zf)), not(xo(f(Flag::Sf), f(Flag::Of)))),
            ConditionCode::None => return None,
        })
    }

    /// PROVE a branch predicate constant (opaque) via MBA/opaque-predicate
    /// de-mutation, so fake branches collapse instead of forking. Returns the
    /// taken/not-taken verdict, or `None` when genuinely data-dependent.
    fn prove_branch(&self, cc: ConditionCode) -> Option<bool> {
        let cx = self.resolve(&self.condition_expr(cc)?).simplify();
        if let ExprKind::Const { value } = cx.kind {
            return Some(value != 0);
        }
        if std::env::var("SYM_DEBUG").is_ok() && N_FORK.with(Cell::get) < 1 {
            eprintln!("[prove] cc={cc:?} cond={}",
                format!("{:?}", cx.kind).chars().take(2200).collect::<String>());
        }
        for class in [
            ProblemClass::OpaquePredicate,
            ProblemClass::LinearMba,
            ProblemClass::NonlinearMba,
        ] {
            if let Some(d) = demutate(&cx, class, &self.elo) {
                if let ExprKind::Const { value } = d.simplify().kind {
                    return Some(value != 0);
                }
            }
        }
        None
    }

    fn image_bytes(&self, va: u64, n: u32) -> Option<u64> {
        let rva = self.pe.optional.image_base.checked_rva_of(Va(va))?;
        // Serve ONLY read-only sections (.text/.rdata = code + const data, incl the
        // VM bytecode) from the file. A WRITABLE section (.data/.bss) holds runtime
        // data -- 0 in the file but set at run time -- so serving it would drift
        // registers to wrong concretes; leave those reads symbolic instead.
        let sec = self.pe.sections.iter().find(|s| s.contains_mapped_rva(rva))?;
        if sec.characteristics & 0x8000_0000 != 0 {
            return None;
        }
        let off = usize::try_from(self.pe.rva_to_file_offset(rva).ok()?.0).ok()?;
        let d = self.pe.data();
        let mut v = 0u64;
        for i in 0..n as usize {
            v |= u64::from(*d.get(off + i)?) << (i * 8);
        }
        Some(v)
    }

    /// Record one write to a CONCRETE address `addr` (value may be symbolic),
    /// byte-granular into `cmem` so the latest write per byte wins.
    fn write_concrete(&mut self, addr: u64, val: &Expr, w: u32) {
        let v = self.resolve(val).simplify();
        // SYM_SLOT=<addr>: trace writes to a memory slot (value or symbolic leaves).
        if let Ok(t) = std::env::var("SYM_SLOT") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16) == Ok(addr) {
                eprintln!("SLOT @{:#x} = {}", CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0),
                    format!("{:?}", v.kind).chars().take(90).collect::<String>());
            }
        }
        // SYM_WRALL: dump every concrete write into the VM-stack range (addr+val+rip).
        if std::env::var("SYM_WRALL").is_ok() && (0x10_0000_0000u64..0x11_0000_0000).contains(&addr) {
            let vs = if let ExprKind::Const { value } = v.kind { format!("{value:#x}") } else { "<sym>".into() };
            eprintln!("W rip={:#x} addr={addr:#x} val={vs}",
                CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0));
            if std::env::var("SYM_WREXPR").is_ok() && !matches!(v.kind, ExprKind::Const{..}) {
                eprintln!("WEXPR rip={:#x} addr={addr:#x} expr={}",
                    CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0),
                    format!("{:?}", v.kind).chars().take(400).collect::<String>());
            }
        }
        // SYM_EMIT: grouped-by-handler VM-stack write log for source emission.
        if std::env::var("SYM_EMIT").is_ok() && (0x10_0000_0000u64..0x11_0000_0000).contains(&addr) {
            let vs = if let ExprKind::Const { value } = v.kind { format!("{value:#x}") } else { "<sym>".into() };
            eprintln!("EW h={} hva={:#x} addr={addr:#x} w={w} val={vs}",
                HANDLER_IDX.with(Cell::get), HANDLER_VA.with(Cell::get));
        }
        // SYM_WRIP=<rva>: trace writes performed by a specific instruction (addr+val).
        if let Ok(t) = std::env::var("SYM_WRIP") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16)
                == Ok(CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0))
            {
                let vs = if let ExprKind::Const { value } = v.kind { format!("{value:#x}") } else { "<sym>".into() };
                let g = |r: Gpr| self.regs.get(&r).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                eprintln!("WRIP addr={addr:#x} val={vs} rsi={:x?} r10={:x?} rdi={:x?}", g(Gpr::Rsi), g(Gpr::R10), g(Gpr::Rdi));
            }
        }
        for i in 0..u64::from(w) {
            let byte = if let ExprKind::Const { value } = v.kind {
                Expr::constant(BitWidth::W8, (value >> (i * 8)) & 0xff)
            } else if let Ok(e) = Expr::extract(BitWidth::W8, u32::try_from(i * 8).unwrap_or(0), v.clone()) {
                e
            } else {
                continue;
            };
            self.cmem.insert(addr.wrapping_add(i), byte);
        }
    }

    /// Faithful byte-level read: the W8 value at concrete address `ba`. Concrete
    /// writes live byte-addressed in `cmem` (O(log n)); symbolic-ADDRESS stores
    /// cannot alias a concrete address so they are not consulted here. Then the
    /// seed, then the image. `None` only when the byte is nowhere mapped.
    fn byte_expr_at(&self, ba: u64) -> Option<Expr> {
        if let Some(e) = self.cmem.get(&ba) {
            return Some(e.clone());
        }
        if let Some(b) = self.seed_mem.get(&ba) {
            return Some(Expr::constant(BitWidth::W8, u64::from(*b)));
        }
        // SYM_ZEROFILL: a byte unseeded but inside the captured VM-stack span is a
        // zero/untouched slot the sparse dumper skipped (oracle reads it as 0). Sound
        // only within [lo,hi]; the SYM_SYMLO..SYM_SYMHI operand hole stays symbolic.
        if let Some((lo, hi)) = self.zerofill {
            // The captured VM-stack span, OR the VM work-buffer regions (0x50..0x90
            // ×10^9) which are VirtualAlloc'd zero-initialized scratch — an unseeded
            // read there is a genuine 0 (the oracle maps them zero), so zero-fill is sound.
            let in_work = (0x50_0000_0000u64..0x90_0000_0000).contains(&ba);
            if ((lo..=hi).contains(&ba) || in_work)
                && !self.sym_hole.is_some_and(|(a, b)| (a..b).contains(&ba))
            {
                return Some(Expr::constant(BitWidth::W8, 0));
            }
        }
        self.image_bytes(ba, 1).map(|b| Expr::constant(BitWidth::W8, b))
    }

    /// Rewrite every `Load` in `e` by resolving its address against the store list
    /// and the image, leaving genuinely-unknown reads as symbolic `Load`s.
    fn resolve(&self, e: &Expr) -> Expr {
        match &e.kind {
            ExprKind::Load { address } => {
                let addr = self.resolve(address).simplify();
                let w = e.width;
                if let ExprKind::Const { value } = addr.kind {
                    if let Ok(t) = std::env::var("SYM_RDIP") {
                        if u64::from_str_radix(t.trim_start_matches("0x"), 16)
                            == Ok(CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0))
                        {
                            let mut acc = 0u64; let mut ok = true;
                            for i in 0..u64::from(w.bytes()) {
                                match self.byte_expr_at(value.wrapping_add(i)) {
                                    Some(b) => if let ExprKind::Const { value: bv } = b.kind { acc |= (bv & 0xff) << (i*8); } else { ok = false; break; },
                                    None => { ok = false; break; }
                                }
                            }
                            eprintln!("RDIP addr={value:#x} val={}", if ok { format!("{acc:#x}") } else { "<sym>".into() });
                        }
                    }
                    // FAITHFUL byte-level assembly honouring store precedence AND
                    // symbolic store values: read each byte (Const or Extract of a
                    // symbolic store), then little-endian OR them into a w-wide
                    // value. All-concrete folds to a Const under simplify; a read
                    // over symbolic scratch yields a consistent symbolic value (so
                    // a write-then-read-back returns the written value, keeping
                    // compensated addresses exact).
                    let mut byte_exprs = Vec::with_capacity(w.bytes() as usize);
                    for i in 0..u64::from(w.bytes()) {
                        match self.byte_expr_at(value.wrapping_add(i)) {
                            Some(b) => byte_exprs.push(b),
                            None => {
                                byte_exprs.clear();
                                break;
                            }
                        }
                    }
                    if byte_exprs.len() == w.bytes() as usize {
                        let mut acc: Option<Expr> = None;
                        for (i, b) in byte_exprs.into_iter().enumerate() {
                            let wide = Expr::resize(ResizeOp::ZeroExtend, w, b)
                                .unwrap_or_else(|_| Expr::constant(w, 0));
                            let shifted = if i == 0 {
                                wide
                            } else {
                                Expr::binary(BinaryOp::Shl, wide, Expr::constant(w, (i as u64) * 8))
                                    .unwrap_or_else(|_| Expr::constant(w, 0))
                            };
                            acc = Some(match acc {
                                Some(p) => Expr::binary(BinaryOp::Or, p, shifted)
                                    .unwrap_or_else(|_| Expr::constant(w, 0)),
                                None => shifted,
                            });
                        }
                        if let Some(r) = acc {
                            return r.simplify();
                        }
                    }
                    // unknown concrete address: a STABLE named symbolic, so repeated
                    // reads of the same address are syntactically equal and cancel
                    // (x ^ m ^ m = x) under simplify -- recovering data-independent
                    // control flow without knowing the data.
                    // a read at an address that is neither image nor the VM scratch
                    // region (0x10_0000_0000..) is DEGENERATE (a base reg collapsed
                    // to ~0): flag it to pinpoint the drift.
                    let in_vm = (0x10_0000_0000..0x11_0000_0000).contains(&value);
                    let in_img = self.pe.optional.image_base.checked_rva_of(Va(value)).is_some();
                    if !in_vm && !in_img && std::env::var("SYM_DEBUG").is_ok()
                        && N_DEG2.with(Cell::get) < 4
                    {
                        bump(&N_DEG2);
                        let rv = |g: Gpr| match self.regs.get(&g).map(|e| e.simplify().kind) {
                            Some(ExprKind::Const { value }) => format!("{value:#x}"),
                            _ => "<sym>".into(),
                        };
                        let all: Vec<String> = [Gpr::Rax,Gpr::Rbx,Gpr::Rcx,Gpr::Rdx,Gpr::Rsi,Gpr::Rdi,Gpr::Rbp,Gpr::Rsp,Gpr::R8,Gpr::R9,Gpr::R10,Gpr::R11,Gpr::R12,Gpr::R13]
                            .iter().map(|g| format!("{}={}", g.name(), rv(*g))).collect();
                        eprintln!("[degen] ip={:#x} addr={value:#x} w={} | {}",
                            CUR_IP.with(Cell::get), w.bytes(), all.join(" "));
                    }
                    if std::env::var("SYM_MISS").is_ok() {
                        eprintln!("MISS ip={:#x} addr={value:#x} w={}", CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0), w.bytes());
                    }
                    return Expr::register(w, format!("mem_{value:x}_{}", w.bytes()));
                }
                // symbolic address: a syntactically-equal prior store wins.
                for (sa, sv, sw) in self.stores.iter().rev() {
                    if *sw == w.bytes() && sa.simplify() == addr {
                        return sv.clone();
                    }
                }
                if std::env::var("SYM_SYMADDR").is_ok() && N_DEG2.with(Cell::get) < 6 {
                    bump(&N_DEG2);
                    eprintln!("SYMADDR ip={:#x} w={} addr={}",
                        CUR_IP.with(Cell::get).wrapping_sub(self.pe.optional.image_base.0),
                        w.bytes(),
                        format!("{:?}", addr.kind).chars().take(300).collect::<String>());
                }
                Expr::load(w, addr)
            }
            ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
            ExprKind::Unary { op, value } => Expr::unary(*op, self.resolve(value)),
            ExprKind::Binary { op, left, right } => {
                Expr::binary(*op, self.resolve(left), self.resolve(right)).unwrap_or_else(|_| e.clone())
            }
            ExprKind::Resize { op, value } => {
                Expr::resize(*op, e.width, self.resolve(value)).unwrap_or_else(|_| e.clone())
            }
            ExprKind::Extract { lsb, value } => {
                Expr::extract(e.width, *lsb, self.resolve(value)).unwrap_or_else(|_| e.clone())
            }
            ExprKind::Concat { high, low } => {
                Expr::concat(self.resolve(high), self.resolve(low)).unwrap_or_else(|_| e.clone())
            }
            ExprKind::Intrinsic { name, arguments } => {
                // Segment bases: bind GS to the oracle's synthetic TEB (0x3000000000)
                // and FS to 0, so gs:/fs: accesses resolve to concrete linear addrs.
                if name == "segment_base_gs" {
                    return Expr::constant(e.width, 0x3000000000);
                }
                if name == "segment_base_fs" {
                    return Expr::constant(e.width, 0);
                }
                let args: Vec<Expr> =
                    arguments.iter().map(|a| self.resolve(a).simplify()).collect();
                if let Some(folded) = fold_flag(name, &args) {
                    return folded;
                }
                // expose zf/sf as bitvector definitions so a structured-symbolic
                // opaque predicate (e.g. zf(x|1)=0) can still simplify/prove.
                if let Some(expanded) = expand_flag(name, &args) {
                    return expanded.simplify();
                }
                Expr::intrinsic(e.width, name.clone(), args)
            }
        }
    }

    fn subst_map(&self) -> BTreeMap<String, Expr> {
        let mut m = BTreeMap::new();
        for g in Gpr::ALL {
            m.insert(g.input_name(), self.regs[&g].clone());
        }
        for f in FLAGS {
            m.insert(format!("{}_in", f.name()), self.flags[&f].clone());
        }
        m
    }

    /// Substitute current state into a lifted expr, resolve its loads, simplify.
    fn bind(&self, e: &Expr, m: &BTreeMap<String, Expr>) -> Expr {
        let subbed = e.substitute(m).unwrap_or_else(|_| e.clone());
        self.resolve(&subbed).simplify()
    }

    /// Lift + apply one straight-line (non-control) instruction's data effect.
    fn apply_data(&mut self, bytes: &[u8], ip: u64) -> bool {
        let Ok(sem) = lift_native_block_with(bytes, ip, data_opts()) else { return false };
        let m = self.subst_map();
        let mut new_regs = BTreeMap::new();
        for (g, e) in &sem.regs {
            new_regs.insert(*g, widen(self.bind(e, &m), ip, g.name()));
        }
        let mut new_flags = BTreeMap::new();
        for (f, fs) in &sem.flags {
            if let vmpx_disasm::FlagState::Value(e) = fs {
                new_flags.insert(*f, widen(self.bind(e, &m), ip, f.name()));
            }
        }
        let mut new_stores = Vec::new();
        for w in &sem.writes {
            let a = self.bind(&w.address, &m);
            let v = self.bind(&w.value, &m);
            if std::env::var("SYM_DEBUG").is_ok() {
                if let ExprKind::Const { value: ad } = a.simplify().kind {
                    if (0x1_0000_3ec58..0x1_0000_3ec60).contains(&ad) {
                        eprintln!("[wr58] @{:#x} w{} addr={ad:#x} val={:?}",
                            ip.wrapping_sub(self.pe.optional.image_base.0), w.width.bytes(),
                            format!("{:?}", v.simplify().kind).chars().take(60).collect::<String>());
                    }
                }
            }
            new_stores.push((a, v, w.width.bytes()));
        }
        // trace rsp DECREASES (pushes) to find the 3 unbalanced ones.
        if std::env::var("SYM_DEBUG").is_ok() && N_DEGEN.with(Cell::get) < 20 {
            let old = self.regs.get(&Gpr::Rsp).and_then(|r| if let ExprKind::Const{value}=r.simplify().kind {Some(value)} else {None});
            let new = new_regs.get(&Gpr::Rsp).and_then(|r| if let ExprKind::Const{value}=r.simplify().kind {Some(value)} else {None});
            if let (Some(o), Some(n)) = (old, new) {
                if n != o {
                    bump(&N_DEGEN);
                    let (ins, _) = decode_at(self.pe, ip).unwrap();
                    eprintln!("[rsp] @{:#x} {:?} {o:#x} -> {n:#x} ({:+})",
                        ip.wrapping_sub(self.pe.optional.image_base.0), ins.mnemonic(), n as i64 - o as i64);
                }
            }
        }
        for (g, e) in new_regs { self.regs.insert(g, e); }
        for (f, e) in new_flags { self.flags.insert(f, e); }
        // Concrete-address writes go byte-addressed into `cmem` (O(log n) reads);
        // only symbolic-address writes stay in the scanned list.
        for (a, v, w) in new_stores {
            if let ExprKind::Const { value: addr } = a.simplify().kind {
                self.write_concrete(addr, &v, w);
            } else {
                self.stores.push((a, v, w));
            }
        }
        true
    }

    fn eval_const(&self, e: &Expr) -> Option<u64> {
        match self.resolve(e).simplify().kind {
            ExprKind::Const { value } => Some(value),
            _ => None,
        }
    }

    fn condition(&self, cc: ConditionCode) -> Option<bool> {
        let f = |fl: Flag| self.flags.get(&fl).and_then(|e| self.eval_const(e)).map(|v| v & 1 != 0);
        Some(match cc {
            ConditionCode::b => f(Flag::Cf)?,
            ConditionCode::ae => !f(Flag::Cf)?,
            ConditionCode::e => f(Flag::Zf)?,
            ConditionCode::ne => !f(Flag::Zf)?,
            ConditionCode::s => f(Flag::Sf)?,
            ConditionCode::ns => !f(Flag::Sf)?,
            ConditionCode::o => f(Flag::Of)?,
            ConditionCode::no => !f(Flag::Of)?,
            ConditionCode::p => f(Flag::Pf)?,
            ConditionCode::np => !f(Flag::Pf)?,
            ConditionCode::be => f(Flag::Cf)? || f(Flag::Zf)?,
            ConditionCode::a => !f(Flag::Cf)? && !f(Flag::Zf)?,
            ConditionCode::l => f(Flag::Sf)? != f(Flag::Of)?,
            ConditionCode::ge => f(Flag::Sf)? == f(Flag::Of)?,
            ConditionCode::le => f(Flag::Zf)? || (f(Flag::Sf)? != f(Flag::Of)?),
            ConditionCode::g => !f(Flag::Zf)? && (f(Flag::Sf)? == f(Flag::Of)?),
            ConditionCode::None => return None,
        })
    }

    /// Run from `ip` to the next shared dispatch, forking at symbolic branches
    /// (opaque predicate: the live arm reaches a dispatch, the dead arm doesn't).
    /// Returns (next handler VA, VM state at that dispatch).
    fn run_to_next_dispatch(&self, ip: u64, dispatch: u64, budget: usize) -> Option<(u64, Sym<'a>)> {
        self.run_to_next_dispatch_v(ip, dispatch, budget, &mut std::collections::HashMap::new())
    }
    fn run_to_next_dispatch_v(
        &self, mut ip: u64, dispatch: u64, budget: usize,
        visited: &mut std::collections::HashMap<u64, u32>,
    ) -> Option<(u64, Sym<'a>)> {
        let mut st = self.clone();
        let mut last_ip = ip;
        let mut prev_ip;
        for _ in 0..budget {
            prev_ip = last_ip;
            last_ip = ip;
            // allow counted loops to ITERATE (the decode decrypt loop), only break a
            // true runaway: a single ip hit absurdly many times = no concrete exit.
            let c = visited.entry(ip).or_insert(0);
            *c += 1;
            if ip != dispatch && *c > 20_000 {
                if std::env::var("SYM_DEBUG").is_ok() { eprintln!("[sym] runaway loop @{ip:#x}"); }
                return None;
            }
            if std::env::var("SYM_DEBUG").is_ok() && N_ENTRY.with(Cell::get) < 2 {
                let prev = CUR_IP.with(Cell::get);
                let prva = prev.wrapping_sub(st.pe.optional.image_base.0);
                let crva = ip.wrapping_sub(st.pe.optional.image_base.0);
                if (0x27c9_0000..0x27ca_0000).contains(&crva) && !(0x27c9_0000..0x27ca_0000).contains(&prva) {
                    bump(&N_ENTRY);
                    let rsp = st.regs.get(&Gpr::Rsp).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                    let (pins, _) = decode_at(st.pe, prev).unwrap();
                    eprintln!("[enter27c9] from {prva:#x} ({:?} flow={:?}) -> {crva:#x} rsp={rsp:?}", pins.mnemonic(), pins.flow_control());
                }
            }
            bump(&N_INSN);
            CUR_IP.with(|c| c.set(ip));
            if std::env::var("SYM_FLOWALL").is_ok() {
                let crva = ip.wrapping_sub(st.pe.optional.image_base.0);
                let prva = prev_ip.wrapping_sub(st.pe.optional.image_base.0);
                if let Some((pins, _)) = decode_at(st.pe, prev_ip) {
                    let fall = prva.wrapping_add(pins.len() as u64);
                    if crva != fall {
                        println!("E {prva:#x} -> {crva:#x}");
                    }
                }
            }
            if let Ok(t) = std::env::var("SYM_ENTER") {
                let tgt = u64::from_str_radix(t.trim_start_matches("0x"), 16).unwrap_or(0);
                let crva = ip.wrapping_sub(st.pe.optional.image_base.0);
                let prva = prev_ip.wrapping_sub(st.pe.optional.image_base.0);
                // first time we cross into a 0x100-byte window around the target.
                if (crva & !0xff) == (tgt & !0xff) && (prva & !0xff) != (tgt & !0xff) {
                    let pins = decode_at(st.pe, prev_ip).map(|(i,_)| format!("{i}")).unwrap_or_default();
                    eprintln!("ENTER {crva:#x} from {prva:#x} [{pins}]");
                }
            }
            if std::env::var("SYM_VSP").is_ok() {
                let cst = |g: Gpr| st.regs.get(&g).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                let r9 = cst(Gpr::R9); let rbp = cst(Gpr::Rbp);
                VSP_LAST.with(|c| {
                    let (lr9, lrbp) = c.get();
                    if r9 != lr9 || rbp != lrbp {
                        let irva = ip.wrapping_sub(st.pe.optional.image_base.0);
                        eprintln!("VSP @{irva:#x} r9={:x?} rbp={:x?}", r9, rbp);
                        c.set((r9, rbp));
                    }
                });
            }
            if std::env::var("SYM_RAX").is_ok() {
                let cst = |g: Gpr| st.regs.get(&g).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                if let Some(rax) = cst(Gpr::Rax) {
                    if (0xf000..0xf300).contains(&(rax & 0xffffffff)) {
                        RAX_SEEN.with(|c| {
                            if c.get() != rax {
                                c.set(rax);
                                let (ins, _) = decode_at(st.pe, ip).unwrap();
                                eprintln!("RAX @{:#x} {} | rax={rax:#x} rsi={:x?} rdx={:x?} r10={:x?} cf={:x?}",
                                    ip.wrapping_sub(st.pe.optional.image_base.0), ins,
                                    cst(Gpr::Rsi), cst(Gpr::Rdx), cst(Gpr::R10),
                                    st.flags.get(&Flag::Cf).map(|e| st.resolve(e).simplify().kind));
                            }
                        });
                    }
                }
            }
            // SYM_REGAT=rva1,rva2,...: dump regs each time ip hits one of these (concrete only).
            if let Ok(t) = std::env::var("SYM_REGAT") {
                let r = ip.wrapping_sub(st.pe.optional.image_base.0);
                if t.split(',').any(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"),16)==Ok(r)) {
                    let f = |g: Gpr| st.regs.get(&g).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None})
                        .map_or("<sym>".to_string(), |v| format!("{v:#x}"));
                    eprintln!("REGAT {r:#x} rdx={} rax={} rcx={} rbp={} r8={} r11={} rdi={} rbx={}",
                        f(Gpr::Rdx), f(Gpr::Rax), f(Gpr::Rcx), f(Gpr::Rbp), f(Gpr::R8), f(Gpr::R11), f(Gpr::Rdi), f(Gpr::Rbx));
                }
            }
            // SYM_FLOWREGS=lo:hi : dump ALL GPRs at every instruction in RVA [lo,hi].
            // Lockstep checkpoint set vs the emulator's GT_FLOWREGS (FR lines).
            if let Ok(t) = std::env::var("SYM_FLOWREGS") {
                if let Some((lo, hi)) = t.split_once(':').and_then(|(a,b)| Some((
                    u64::from_str_radix(a.trim_start_matches("0x"),16).ok()?,
                    u64::from_str_radix(b.trim_start_matches("0x"),16).ok()?))) {
                    let r = ip.wrapping_sub(st.pe.optional.image_base.0);
                    if (lo..=hi).contains(&r) {
                        let g = |x: Gpr| st.regs.get(&x).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None})
                            .map_or("<sym>".into(), |v| format!("{v:#x}"));
                        eprintln!("FR {r:#x} rax={} rbx={} rcx={} rdx={} rsi={} rdi={} rbp={} r8={} r9={} r10={} r11={}",
                            g(Gpr::Rax),g(Gpr::Rbx),g(Gpr::Rcx),g(Gpr::Rdx),g(Gpr::Rsi),g(Gpr::Rdi),g(Gpr::Rbp),g(Gpr::R8),g(Gpr::R9),g(Gpr::R10),g(Gpr::R11));
                    }
                }
            }
            // SYM_FLAGAT=rva1,...: dump pre-instruction CF/ZF + key regs at target rips.
            if let Ok(t) = std::env::var("SYM_FLAGAT") {
                let r = ip.wrapping_sub(st.pe.optional.image_base.0);
                if t.split(',').any(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"),16)==Ok(r)) {
                    let fl = |x: Flag| st.flags.get(&x).map(|e| st.resolve(e).simplify().kind)
                        .map_or("<sym>".into(), |k| if let ExprKind::Const{value}=k {format!("{value:#x}")} else {"<sym>".into()});
                    let g = |x: Gpr| st.regs.get(&x).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None})
                        .map_or("<sym>".into(), |v| format!("{v:#x}"));
                    eprintln!("FLAGAT {r:#x} cf={} zf={} | r9={} rcx={} rbx={} r8={} rdx={}",
                        fl(Flag::Cf), fl(Flag::Zf), g(Gpr::R9), g(Gpr::Rcx), g(Gpr::Rbx), g(Gpr::R8), g(Gpr::Rdx));
                }
            }
            if std::env::var("SYM_AT").is_ok() {
                let r = ip.wrapping_sub(st.pe.optional.image_base.0);
                let cst = |g: Gpr| st.regs.get(&g).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                // handler-13 reg/ld: rbp=[r9+rax+0xf183], r11=[r9+rax*4+0x3c62c], adc rbp,r11.
                if r == 0x2b4c012 {
                    eprintln!("AT012 rax={:x?} rdi={:x?} r11={:x?} rdx={:x?}", cst(Gpr::Rax), cst(Gpr::Rdi), cst(Gpr::R11), cst(Gpr::Rdx));
                }
                if r == 0x2b4c08d {
                    let a = cst(Gpr::R9).zip(cst(Gpr::Rax)).map(|(r9,rax)| r9.wrapping_add(rax).wrapping_add(0xf183));
                    let v = a.and_then(|a| st.eval_const(&Expr::load(BitWidth::W64, Expr::constant(BitWidth::W64,a))));
                    eprintln!("AT08d r9={:x?} rax={:x?} addr={a:x?} val={v:x?}", cst(Gpr::R9), cst(Gpr::Rax));
                }
                if r == 0x2b4c0a6 {
                    let a = cst(Gpr::R9).zip(cst(Gpr::Rax)).map(|(r9,rax)| r9.wrapping_add(rax.wrapping_mul(4)).wrapping_add(0x3c62c));
                    let v = a.and_then(|a| st.eval_const(&Expr::load(BitWidth::W64, Expr::constant(BitWidth::W64,a))));
                    eprintln!("AT0a6 rbp={:x?} r9={:x?} rax={:x?} addr={a:x?} r11val={v:x?}", cst(Gpr::Rbp), cst(Gpr::R9), cst(Gpr::Rax));
                }
                if r == 0x2b4c0bd {
                    eprintln!("AT0bd rbp_after_adc={:x?} r11={:x?} cf={:x?}", cst(Gpr::Rbp), cst(Gpr::R11),
                        st.flags.get(&Flag::Cf).map(|e| st.resolve(e).simplify().kind));
                }
                // SYM_RETDISP=<rva>: dump each ret/jmp-rbx dispatch's target + [rsp]
                // (used to diff the dispatch sequence against the oracle REGAT).
                if let Ok(t) = std::env::var("SYM_RETDISP") {
                    if u64::from_str_radix(t.trim_start_matches("0x"), 16) == Ok(r) {
                        let f = |g: Gpr| cst(g).map_or("<sym>".to_string(), |v| format!("{v:#x}"));
                        eprintln!("RETDISP {r:#x} rax={} rdi={} r8={} r9={} rbx={} rdx={} rcx={} rbp={}",
                            f(Gpr::Rax), f(Gpr::Rdi), f(Gpr::R8), f(Gpr::R9), f(Gpr::Rbx), f(Gpr::Rdx), f(Gpr::Rcx), f(Gpr::Rbp));
                    }
                }
            }
            {
                let r = ip.wrapping_sub(st.pe.optional.image_base.0);
                if std::env::var("SYM_DEBUG").is_ok()
                    && [0x2bf6154u64,0x2d02595,0x2d025d8,0x2d0260f,0x2d02631,0x2d02619].contains(&r)
                {
                    let v = |g: Gpr| st.regs.get(&g).map(|e| e.simplify().kind).map_or("?".into(),
                        |k| if let ExprKind::Const{value}=k {format!("{value:#x}")} else {"<sym>".into()});
                    eprintln!("MYREG {r:#x} rsp={} rbp={} rdx={} rax={} r8={} rcx={}", v(Gpr::Rsp), v(Gpr::Rbp), v(Gpr::Rdx), v(Gpr::Rax), v(Gpr::R8), v(Gpr::Rcx));
                }
            }
            if std::env::var("SYM_DEBUG").is_ok() && ip.wrapping_sub(st.pe.optional.image_base.0) == 0x2d0262b {
                let rv = |g: Gpr| st.regs.get(&g).map(|e| e.simplify());
                let rsp = rv(Gpr::Rsp); let rdx = rv(Gpr::Rdx);
                if let (Some(ExprKind::Const{value:rsp}), Some(ExprKind::Const{value:rdx})) = (rsp.as_ref().map(|e|e.kind.clone()), rdx.as_ref().map(|e|e.kind.clone())) {
                    let addr = rsp.wrapping_add(rdx).wrapping_add(0x10);
                    let val = st.resolve(&Expr::load(BitWidth::W64, Expr::constant(BitWidth::W64, addr))).simplify();
                    eprintln!("[shl] rsp={rsp:#x} rdx={rdx:#x} addr={addr:#x} val={:?}", val.kind);
                }
            }
            if std::env::var("SYM_TRSP").is_ok() && N_INSN.with(Cell::get) < 3000 {
                let r = st.regs.get(&Gpr::Rsp).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                eprintln!("    ip={:#x} rsp={:?}", ip.wrapping_sub(st.pe.optional.image_base.0), r.map(|v| format!("{v:#x}")));
            }
            let Some((ins, ibytes)) = decode_at(st.pe, ip) else {
                if std::env::var("SYM_DEBUG").is_ok() {
                    let pins = decode_at(st.pe, prev_ip).map(|(i,_)| format!("{i}")).unwrap_or_default();
                    eprintln!("[sym] decode fail @{ip:#x} from prev={:#x} [{pins}]", prev_ip.wrapping_sub(st.pe.optional.image_base.0));
                }
                return None;
            };
            let flow = ins.flow_control();
            let next = ip.wrapping_add(ins.len() as u64);
            match flow {
                FlowControl::IndirectBranch => {
                    if ip == dispatch {
                        let rbx = st.regs.get(&Gpr::Rbx)?.clone();
                        let Some(h) = st.eval_const(&rbx) else {
                            if std::env::var("SYM_DEBUG").is_ok() {
                                eprintln!("[sym] DATA-DEPENDENT dispatch: rbx={}",
                                    format!("{:?}", st.resolve(&rbx).simplify().kind).chars().take(120).collect::<String>());
                            }
                            return None;
                        };
                        if st.pe.optional.image_base.checked_rva_of(Va(h)).is_none() {
                            if std::env::var("SYM_DEBUG").is_ok() { eprintln!("[sym] dispatch rbx out-of-image {h:#x}"); }
                            return None;
                        }
                        return Some((h, st));
                    }
                    match indirect_target(&st, &ins) {
                        Some(t) => {
                            let trva = t.wrapping_sub(st.pe.optional.image_base.0);
                            if std::env::var("SYM_JMP").is_ok()
                                && ip.wrapping_sub(st.pe.optional.image_base.0) == 0x27da4d9
                            {
                                eprintln!("JMP @27da4d9 -> {trva:#x}");
                            }
                            if std::env::var("SYM_DEBUG").is_ok()
                                && (st.pe.optional.image_base.checked_rva_of(Va(t)).is_none()
                                    || (0x27c9_0000..0x27ca_0000).contains(&trva))
                            {
                                eprintln!("[jmp] indirect @{:#x} {:?} -> {trva:#x} (op0={:?})",
                                    ip.wrapping_sub(st.pe.optional.image_base.0), ins.mnemonic(), ins.op0_register());
                            }
                            ip = t;
                        }
                        None => {
                            if std::env::var("SYM_DEBUG").is_ok() {
                                eprintln!("[sym] indirect jmp @{ip:#x}: target symbolic");
                            }
                            return None;
                        }
                    }
                }
                FlowControl::Return => {
                    let rsp = st.regs.get(&Gpr::Rsp)?.clone();
                    let Some(t) = st.eval_const(&Expr::load(BitWidth::W64, rsp.clone())) else {
                        if std::env::var("SYM_DEBUG").is_ok() {
                            eprintln!("[sym] RET @{ip:#x}: pop target symbolic ({})",
                                format!("{:?}", st.resolve(&Expr::load(BitWidth::W64, rsp)).simplify().kind).chars().take(80).collect::<String>());
                        }
                        return None;
                    };
                    // `ret imm16` pops the return AND cleans imm16 bytes off the
                    // stack; ignoring the immediate leaks it (VMProtect uses it to
                    // discard its `call $+5` pushes), drifting rsp/rbp.
                    let pop = 8 + if ins.op_count() > 0 { u64::from(ins.immediate16()) } else { 0 };
                    if let Ok(nr) = Expr::binary(
                        vmpx_vm::BinaryOp::Add, rsp, Expr::constant(BitWidth::W64, pop),
                    ) {
                        st.regs.insert(Gpr::Rsp, nr.simplify());
                    }
                    let trva2 = t.wrapping_sub(st.pe.optional.image_base.0);
                    if std::env::var("SYM_DEBUG").is_ok() && (0x27c9_0000..0x27ca_0000).contains(&trva2) {
                        eprintln!("[jmp] RET @{:#x} -> {trva2:#x} (pop{})",
                            ip.wrapping_sub(st.pe.optional.image_base.0),
                            if ins.op_count() > 0 { ins.immediate16() } else { 0 });
                    }
                    if st.pe.optional.image_base.checked_rva_of(Va(t)).is_none() {
                        return None;
                    }
                    ip = t;
                }
                FlowControl::UnconditionalBranch => {
                    let irva = ip.wrapping_sub(st.pe.optional.image_base.0);
                    if std::env::var("SYM_DEBUG").is_ok() && (0x2d02_000..0x2d03_000).contains(&irva) {
                        eprintln!("MYFLOW {irva:#x} -jmp-> {:#x}", ins.near_branch64().wrapping_sub(st.pe.optional.image_base.0));
                    }
                    ip = ins.near_branch64();
                }
                FlowControl::ConditionalBranch => {
                    // first try to PROVE the predicate constant (opaque); only a
                    // genuinely data-dependent branch forks (-> a VmCfg edge).
                    let verdict = st.condition(ins.condition_code())
                        .or_else(|| st.prove_branch(ins.condition_code()));
                    let irva2 = ip.wrapping_sub(st.pe.optional.image_base.0);
                    if let Ok(r) = std::env::var("SYM_BR") {
                        let (lo, hi) = r.split_once(':').unwrap_or(("0x2ab2000", "0x2ab3000"));
                        let lo = u64::from_str_radix(lo.trim_start_matches("0x"), 16).unwrap_or(0);
                        let hi = u64::from_str_radix(hi.trim_start_matches("0x"), 16).unwrap_or(0);
                        if (lo..hi).contains(&irva2) {
                            let tgt = ins.near_branch64().wrapping_sub(st.pe.optional.image_base.0);
                            eprintln!("BR {irva2:#x} {:?} verdict={verdict:?} -> taken={tgt:#x} fall={:#x}",
                                ins.condition_code(), next.wrapping_sub(st.pe.optional.image_base.0));
                        }
                    }
                    if std::env::var("SYM_LOOP").is_ok() && (0x2d54_e00..0x2d55_000).contains(&irva2) {
                        let cst = |g: Gpr| st.regs.get(&g).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                        let fv = |f: Flag| st.flags.get(&f).map(|e| e.simplify().kind.clone());
                        eprintln!("MYLOOP {irva2:#x} jcc {:?} verdict={verdict:?} ecx={:x?} r9={:x?} zf={:x?}",
                            ins.condition_code(), cst(Gpr::Rcx), cst(Gpr::R9), fv(Flag::Zf));
                    }
                    match verdict {
                        Some(true) => { bump(&N_PROVEN); ip = ins.near_branch64(); }
                        Some(false) => { bump(&N_PROVEN); ip = next; }
                        None => {
                            bump(&N_FORK);
                            if std::env::var("SYM_DEBUG").is_ok() {
                                let rsp = st.regs.get(&Gpr::Rsp).and_then(|e| if let ExprKind::Const{value}=e.simplify().kind {Some(value)} else {None});
                                eprintln!("[fork] @{:#x} {:?} rsp={rsp:?}", ip.wrapping_sub(st.pe.optional.image_base.0), ins.condition_code());
                            }
                            // genuinely data-dependent branch: try both arms,
                            // return the first that reaches a dispatch (the live
                            // arm; the dead opaque arm runs into garbage/budget).
                            let half = (budget / 2).max(64);
                            let t = ins.near_branch64();
                            let mut arms = [t, next];
                            if visited.contains_key(&t) && !visited.contains_key(&next) {
                                arms = [next, t];
                            }
                            for arm in arms {
                                if let Some(r) = st.run_to_next_dispatch_v(
                                    arm, dispatch, half, &mut visited.clone(),
                                ) {
                                    return Some(r);
                                }
                            }
                            return None;
                        }
                    }
                }
                FlowControl::Call => {
                    // a DIRECT call pushes its return address (VMProtect uses
                    // `call $+5` as a PC-relative PUSH) and we step into the target,
                    // whose `ret` our Return handler later pops -- so net-balanced.
                    if let Some(rsp) = st.regs.get(&Gpr::Rsp).cloned() {
                        if let Ok(nrsp) =
                            Expr::binary(BinaryOp::Sub, rsp, Expr::constant(BitWidth::W64, 8))
                        {
                            let nrsp = nrsp.simplify();
                            let retval = Expr::constant(BitWidth::W64, next);
                            if let ExprKind::Const { value: a } = nrsp.kind {
                                st.write_concrete(a, &retval, 8);
                            } else {
                                st.stores.push((nrsp.clone(), retval, 8));
                            }
                            st.regs.insert(Gpr::Rsp, nrsp);
                        }
                    }
                    let ctrva = ins.near_branch64().wrapping_sub(st.pe.optional.image_base.0);
                    if std::env::var("SYM_DEBUG").is_ok() && (0x27c9_0000..0x27ca_0000).contains(&ctrva) {
                        eprintln!("[jmp] CALL @{:#x} -> {ctrva:#x}", ip.wrapping_sub(st.pe.optional.image_base.0));
                    }
                    ip = if ins.near_branch64() != 0 { ins.near_branch64() } else { next };
                }
                FlowControl::IndirectCall => {
                    // an INDIRECT (API/helper) call we STEP OVER: in hardware the
                    // callee's `ret` pops the pushed return, so push+pop cancel --
                    // we must NOT net-push, or rsp drifts down 8 bytes per call.
                    ip = next;
                }
                _ => {
                    st.apply_data(&ibytes, ip);
                    ip = next;
                }
            }
        }
        if std::env::var("SYM_DEBUG").is_ok() {
            eprintln!("[sym] budget exhausted, last ip={:#x}", last_ip.wrapping_sub(self.pe.optional.image_base.0));
        }
        None
    }
}

fn data_opts() -> CfgOptions {
    CfgOptions { opaque_unprovable_load: true, model_xmm: true, ..CfgOptions::default() }
}

fn decode_at(pe: &PeImage<'_>, va: u64) -> Option<(Instruction, Vec<u8>)> {
    let rva = pe.optional.image_base.checked_rva_of(Va(va))?;
    let off = usize::try_from(pe.rva_to_file_offset(rva).ok()?.0).ok()?;
    let data = pe.data();
    let bytes = data.get(off..(off + 16).min(data.len()))?.to_vec();
    let mut dec = Decoder::with_ip(64, &bytes, va, DecoderOptions::NONE);
    let ins = dec.decode();
    Some((ins, bytes[..ins.len()].to_vec()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch");
    let seed_txt = std::fs::read_to_string(&a[3]).expect("seed");
    let max_handlers: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(40);
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let debug = std::env::var("SYM_DEBUG").is_ok();

    let mut st = Sym::new(&pe);
    // seed concrete register values (decode constants for this virtualized fn).
    for line in seed_txt.lines() {
        let Some((n, v)) = line.trim().split_once('=') else { continue };
        let Some(g) = name_to_gpr(n.trim()) else { continue };
        if let Ok(val) = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16) {
            st.regs.insert(g, Expr::constant(BitWidth::W64, val));
        }
    }
    // seed KNOWN VM-stack/frame memory as concrete stores; genuinely-unknown reads
    // (the reg-file reached via a pointer) stay symbolic and cancel on simplify.
    {
        // Load the sparse snapshot (operand stream + non-zero scratch) AND the
        // DENSE zero-inclusive VM-stack dump (selfvm_densemem.txt, from the oracle)
        // -- the sparse dump skipped zero qwords, so an uncaptured-0 scratch read
        // would otherwise return symbolic and collapse a compensated address.
        // SYM_SYMLO:SYM_SYMHI (hex) -- leave this VM-stack range UNSEEDED, so reads
        // there return a stable symbolic `mem_<addr>` instead of the concrete input.
        // Keeps VIP-stream + key + decode scratch concrete (decode fidelity) while
        // making the function's operand DATA symbolic -> a data-dependent branch
        // becomes symbolic and FORKS (all-inputs CFG edges, symbolic loop counts).
        let symrange: Option<(u64, u64)> = std::env::var("SYM_SYMLO").ok().zip(std::env::var("SYM_SYMHI").ok())
            .and_then(|(lo, hi)| Some((
                u64::from_str_radix(lo.trim_start_matches("0x"), 16).ok()?,
                u64::from_str_radix(hi.trim_start_matches("0x"), 16).ok()?,
            )));
        let mut seed = BTreeMap::new();
        // SYM_MEM overrides the memory-seed files (colon-separated) for decoding a
        // different function (e.g. function 2's selfvm_mem2.txt).
        let mem_paths: Vec<String> = std::env::var("SYM_MEM")
            .map(|v| v.split(';').map(str::to_string).collect())
            .unwrap_or_else(|_| vec![
                "E:\\VMPX\\native_dump\\selfvm_mem.txt".into(),
                "E:\\VMPX\\native_dump\\selfvm_densemem.txt".into(),
            ]);
        for path in &mem_paths {
            if let Ok(mtxt) = std::fs::read_to_string(path) {
                for line in mtxt.lines() {
                    if let Some((ad, vl)) = line.trim().split_once('=') {
                        if let (Ok(ad), Ok(vl)) = (
                            u64::from_str_radix(ad.trim().trim_start_matches("0x"), 16),
                            u64::from_str_radix(vl.trim().trim_start_matches("0x"), 16),
                        ) {
                            for i in 0..8u64 {
                                let a = ad.wrapping_add(i);
                                if symrange.is_some_and(|(lo, hi)| (lo..hi).contains(&a)) {
                                    continue;
                                }
                                seed.insert(a, ((vl >> (i * 8)) & 0xff) as u8);
                            }
                        }
                    }
                }
            }
        }
        // SYM_ZEROFILL: enable the in-span zero-fill fallback, bounded to the actual
        // captured VM-stack span [lo,hi] (min/max seeded scratch byte). Unseeded bytes
        // inside this span are the zero/untouched slots the sparse dumper skipped.
        if std::env::var("SYM_ZEROFILL").is_ok() {
            let vm = 0x10_0000_0000u64..0x11_0000_0000;
            let lo = seed.keys().copied().find(|a| vm.contains(a));
            let hi = seed.keys().copied().rev().find(|a| vm.contains(a));
            // SYM_ZFSPAN=lo:hi overrides the auto span (seed min/max) to cover the full
            // zero-initialized VM-stack frame when the capture missed its edges.
            let over = std::env::var("SYM_ZFSPAN").ok().and_then(|t| t.split_once(':').and_then(|(a,b)| Some((
                u64::from_str_radix(a.trim_start_matches("0x"),16).ok()?,
                u64::from_str_radix(b.trim_start_matches("0x"),16).ok()?))));
            if let Some((lo, hi)) = over.or_else(|| lo.zip(hi)) {
                st.zerofill = Some((lo, hi));
                st.sym_hole = symrange;
                eprintln!("ZEROFILL span [{lo:#x}..={hi:#x}] hole={symrange:x?}");
            }
        }
        st.seed_mem = Rc::new(seed);
    }

    let _ = debug;

    // SYM_CFG: build the devirtualized VmCfg -- fork at genuine VM branches,
    // record VM basic blocks (keyed by VIP = the virtual PC) and their edges,
    // instead of a single linear path. `max_handlers` bounds the node count.
    if let Ok(c) = std::env::var("SYM_WIDEN") {
        if let Ok(c) = c.parse() { WIDEN_CAP.with(|x| x.set(c)); }
    }
    if std::env::var("SYM_CFG").is_ok() {
        build_vmcfg(&st, dispatch, base, max_handlers);
        return;
    }

    // SYM_STARTIP: begin execution at a raw VM entry STUB (not the dispatcher), so a
    // cold entry's `push <key>; <mutated setup>; jmp dispatcher` runs first and the
    // decoder captures the VM state (VIP/KEY/VSP/rbx) the stub establishes. Enables
    // seedless cold-entry decode: `dispatch` stays the real jmp-rbx dispatcher.
    let mut ip = dispatch;
    if let Ok(t) = std::env::var("SYM_STARTIP") {
        if let Ok(v) = u64::from_str_radix(t.trim().trim_start_matches("0x"), 16) {
            ip = v;
            if std::env::var("SYM_DEBUG").is_ok() {
                eprintln!("[sym] cold start at stub {ip:#x}, dispatcher {dispatch:#x}");
            }
        }
    }
    let mut handlers = 0usize;
    let mut prev_vsp = None;
    while handlers < max_handlers {
        HANDLER_IDX.with(|c| c.set(handlers as u64));
        HANDLER_VA.with(|c| c.set(ip.wrapping_sub(base)));
        match st.run_to_next_dispatch(ip, dispatch, 60_000) {
            Some((h, nst)) => {
                let vip = nst.eval_const(nst.regs.get(&Gpr::Rsi).unwrap());
                let vsp = nst.eval_const(nst.regs.get(&Gpr::R9).unwrap());
                let dvsp = match (prev_vsp, vsp) {
                    (Some(p), Some(c)) => format!("{:+}", (c as i64).wrapping_sub(p as i64)),
                    _ => "?".into(),
                };
                prev_vsp = vsp;
                let rv = |g: Gpr| nst.eval_const(nst.regs.get(&g).unwrap())
                    .map_or("<sym>".into(), |v| format!("{v:#x}"));
                println!(
                    "  [{handlers:3}] h={:#09x} vip={} vsp={} dvsp={dvsp} | rbp={} rcx={} r8={} rdx={} rbx={} rax={} rdi={}",
                    h.wrapping_sub(base),
                    vip.map_or("<sym>".into(), |v| format!("{v:#x}")),
                    vsp.map_or("<sym>".into(), |v| format!("{:#07x}", v & 0xffffff)),
                    rv(Gpr::Rbp), rv(Gpr::Rcx), rv(Gpr::R8), rv(Gpr::Rsp),
                    rv(Gpr::Rbx), rv(Gpr::Rax), rv(Gpr::Rdi),
                );
                handlers += 1;
                st = nst;
                ip = h;
                if std::env::var("SYM_STORES").is_ok() {
                    eprintln!("[stores] after h{handlers}: {} dyn stores", st.stores.len());
                }
            }
            None => {
                println!("  [stopped: no dispatch reached from {ip:#x}]");
                break;
            }
        }
    }
    println!("decoded {handlers} handlers symbolically");
    println!(
        "instructions={} branches proven-opaque={} forked={}",
        N_INSN.with(Cell::get), N_PROVEN.with(Cell::get), N_FORK.with(Cell::get)
    );
    // SYM_OUT: dump the VM-stack top as symbolic expressions -- with symbolic
    // inputs (SYM_SYMLO/HI) these are the function's OUTPUTS as formulas of its
    // inputs = the devirtualized semantics (not just a concrete trace).
    if std::env::var("SYM_OUT").is_ok() {
        if let Some(vsp) = st.eval_const(st.regs.get(&Gpr::R9).unwrap()) {
            println!("VM-stack output (VSP={vsp:#x}):");
            for k in 0..8u64 {
                let a = vsp.wrapping_add(k * 8);
                let v = st.resolve(&Expr::load(BitWidth::W64, Expr::constant(BitWidth::W64, a))).simplify();
                let s = format!("{:?}", v.kind);
                println!("  [vsp+{:#04x}] = {}", k * 8, s.chars().take(160).collect::<String>());
            }
        }
    }
}

/// Recover the self-VM's devirtualized control-flow graph by symbolic execution:
/// nodes are VM program points (keyed by VIP, the virtual PC); edges are the
/// genuine VM transitions, with >1 successor at a real data-dependent branch.
/// Opaque (always-constant) branches are proven and do NOT fork. Nodes are
/// deduped by VIP so loops close; a node whose handler yields no resolvable
/// successor is recorded as `unresolved` (the data-dependent-arm frontier).
fn build_vmcfg(seed: &Sym<'_>, dispatch: u64, base: u64, max_nodes: usize) {
    // Build the CFG from the LINEAR concrete decode (the proven path), NOT by
    // forking: the self-VM is data-concrete here (seed inputs), so every branch
    // resolves and the trace is a single unrolled path. A VM LOOP shows up as a
    // repeated VIP; deduping consecutive (vip->vip) edges folds the loop and --
    // crucially -- the loop head gains a SECOND successor once the unrolled path
    // leaves the loop on its final data-determined iteration, so the exit edge is
    // recovered too. (A genuine all-INPUTS CFG, where the loop's trip count is
    // symbolic, needs symbolic VM-stack data; this is the concrete-input CFG.)
    let max_dispatch: usize = std::env::var("SYM_CFG_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(max_nodes.saturating_mul(40).max(2000));
    let mut seq: Vec<(u64, u64, u64)> = Vec::new(); // (vip, handler rva, vsp)
    {
        let mut st = seed.clone();
        let mut ip = dispatch;
        for _ in 0..max_dispatch {
            match st.run_to_next_dispatch(ip, dispatch, 60_000) {
                Some((h, nst)) => {
                    let vip = nst.eval_const(nst.regs.get(&Gpr::Rsi).unwrap()).unwrap_or(0);
                    let vsp = nst.eval_const(nst.regs.get(&Gpr::R9).unwrap()).unwrap_or(0);
                    seq.push((vip, h.wrapping_sub(base), vsp));
                    st = nst;
                    ip = h;
                }
                None => break,
            }
        }
    }
    let entry_h = seq.first().map_or(0, |s| s.1);
    // nodes = unique VIPs (first occurrence wins); edges = unique consecutive
    // (vip -> vip) pairs; a VIP with >1 distinct successor is a real branch
    // (loop head / exit).
    let mut nodes: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for (vip, h, vsp) in &seq {
        nodes.entry(*vip).or_insert((*h, *vsp));
    }
    let mut edge_set: std::collections::BTreeSet<(u64, u64)> = std::collections::BTreeSet::new();
    for w in seq.windows(2) {
        edge_set.insert((w[0].0, w[1].0));
    }
    let mut out_count: BTreeMap<u64, usize> = BTreeMap::new();
    for (f, _) in &edge_set {
        *out_count.entry(*f).or_default() += 1;
    }
    let edges: Vec<(u64, u64, bool)> = edge_set
        .iter()
        .map(|(f, t)| (*f, *t, out_count[f] > 1))
        .collect();
    // the last dispatch reached no further dispatch (function exit / boundary).
    let unresolved: Vec<(u64, u64)> = seq
        .last()
        .filter(|_| seq.len() < max_dispatch)
        .map(|(vip, h, _)| (*vip, *h))
        .into_iter()
        .collect();

    // report.
    let n_branch_nodes = {
        let mut s = std::collections::BTreeSet::new();
        for (f, _, b) in &edges {
            if *b {
                s.insert(*f);
            }
        }
        s.len()
    };
    println!("=== self-VM devirtualized VmCfg ===");
    println!(
        "nodes={} edges={} branch-nodes={} unresolved-arms={}",
        nodes.len(),
        edges.len(),
        n_branch_nodes,
        unresolved.len()
    );
    println!("entry VIP={:#x} (handler {entry_h:#x}); dispatches traced={}",
        seed.eval_const(seed.regs.get(&Gpr::Rsi).unwrap()).unwrap_or(0), seq.len());
    for (vip, (h, vsp)) in &nodes {
        let outs: Vec<u64> = edges.iter().filter(|(f, ..)| f == vip).map(|(_, t, _)| *t).collect();
        let kind = if outs.len() > 1 { "BRANCH" } else if outs.is_empty() { "exit/leaf" } else { "seq" };
        println!(
            "  VIP {vip:#014x} h={h:#09x} vsp={:#07x} [{kind}] -> {}",
            vsp & 0xffffff,
            outs.iter().map(|t| format!("{t:#x}")).collect::<Vec<_>>().join(", ")
        );
    }
    if !unresolved.is_empty() {
        println!("exit/boundary (last dispatch reached no further handler):");
        for (vip, h) in &unresolved {
            println!("  VIP {vip:#014x} h={h:#09x}");
        }
    }

    // emit a Graphviz .dot for inspection.
    let mut dot = String::from("digraph selfvm {\n  node [shape=box,fontname=monospace];\n");
    for (vip, (h, _)) in &nodes {
        let outs = edges.iter().filter(|(f, ..)| f == vip).count();
        let shape = if outs > 1 { "diamond" } else { "box" };
        dot.push_str(&format!("  \"{vip:#x}\" [label=\"{h:#x}\\nVIP {vip:#x}\",shape={shape}];\n"));
    }
    for (f, t, b) in &edges {
        let style = if *b { " [color=red]" } else { "" };
        dot.push_str(&format!("  \"{f:#x}\" -> \"{t:#x}\"{style};\n"));
    }
    dot.push_str("}\n");
    let out = "E:\\VMPX\\native_dump\\selfvm_vmcfg.dot";
    if std::fs::write(out, &dot).is_ok() {
        println!("wrote {out}");
    }
}

fn indirect_target(st: &Sym, ins: &Instruction) -> Option<u64> {
    if ins.op0_kind() == iced_x86::OpKind::Register {
        let g = gpr_from_iced(ins.op0_register())?;
        st.eval_const(st.regs.get(&g)?)
    } else {
        None
    }
}

fn name_to_gpr(n: &str) -> Option<Gpr> {
    Some(match n {
        "rax" => Gpr::Rax, "rbx" => Gpr::Rbx, "rcx" => Gpr::Rcx, "rdx" => Gpr::Rdx,
        "rsi" => Gpr::Rsi, "rdi" => Gpr::Rdi, "rbp" => Gpr::Rbp, "rsp" => Gpr::Rsp,
        "r8" => Gpr::R8, "r9" => Gpr::R9, "r10" => Gpr::R10, "r11" => Gpr::R11,
        "r12" => Gpr::R12, "r13" => Gpr::R13, "r14" => Gpr::R14, "r15" => Gpr::R15,
        _ => return None,
    })
}
