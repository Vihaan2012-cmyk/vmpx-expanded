//! Batch-classify every distinct VM handler (devirt translation layer, step 1).
//!
//! Reuses the handlerbody composition (compose each handler body symbolically,
//! forward stores into loads, simplify MBA) and emits a structured VM-op line per
//! handler, then aggregates: how many *distinct* operations hide behind the N
//! handler addresses. Few distinct ops = the VM is a small op-set duplicated per
//! site, which is exactly what maps onto DecodedVmInstruction for the lift.
//!
//! usage: vm_classify <flat_img> <handler_seq.txt>
use std::collections::{BTreeMap, BTreeSet};

use iced_x86::FlowControl;
use vmpx_disasm::{DirectJumpTraceLimits, Flag, FlagState, Gpr, trace_direct_jump_fragments};
use vmpx_mutation::{BitWidth, Expr, lift_native_block};
use vmpx_pe::{ImageBase, PeImage, Rva, Va};
use vmpx_vm::{ExprKind, ExprRef, distinct_node_count_bounded};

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

/// Store-forward + concretize every `Load`, memoized over node identity.
///
/// The symbolic state is a hash-consed DAG: a subtree reachable by N paths is one
/// allocation, but a naive recursive walk still *visits* it N times, so a mutated
/// handler whose MBA does not collapse makes this blow up 2^depth and hang. Keying
/// the memo on `ExprRef::id()` (the interned node's pointer) makes the walk O(nodes)
/// and is sound because the forward of a node is a pure function of the node + the
/// (fixed-for-this-call) store list.
type FwdMemo = std::collections::HashMap<usize, Expr>;

fn forward(e: &Expr, mem: &[(Expr, Expr, u32)], img: &Img) -> Expr {
    let mut memo = FwdMemo::new();
    forward_expr(e, mem, img, &mut memo)
}

fn forward_ref(r: &ExprRef, mem: &[(Expr, Expr, u32)], img: &Img, memo: &mut FwdMemo) -> Expr {
    if let Some(done) = memo.get(&r.id()) {
        return done.clone();
    }
    let out = forward_expr(r, mem, img, memo);
    memo.insert(r.id(), out.clone());
    out
}

fn forward_expr(e: &Expr, mem: &[(Expr, Expr, u32)], img: &Img, memo: &mut FwdMemo) -> Expr {
    let rebuilt = match &e.kind {
        ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
        ExprKind::Load { address } => {
            let a = forward_ref(address, mem, img, memo).simplify();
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
        ExprKind::Unary { op, value } => Expr::unary(*op, forward_ref(value, mem, img, memo)),
        ExprKind::Binary { op, left, right } => Expr::binary(
            *op,
            forward_ref(left, mem, img, memo),
            forward_ref(right, mem, img, memo),
        )
        .expect("w"),
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, forward_ref(value, mem, img, memo)).expect("w")
        }
        ExprKind::Concat { high, low } => Expr::concat(
            forward_ref(high, mem, img, memo),
            forward_ref(low, mem, img, memo),
        )
        .expect("w"),
        ExprKind::Resize { op, value } => {
            Expr::resize(*op, e.width, forward_ref(value, mem, img, memo)).expect("w")
        }
        ExprKind::Intrinsic { name, arguments } => Expr::intrinsic(
            e.width,
            name.clone(),
            arguments.iter().map(|a| forward_expr(a, mem, img, memo)).collect(),
        ),
    };
    rebuilt.simplify()
}

fn subst(e: &Expr, repl: &BTreeMap<String, Expr>) -> Expr {
    e.substitute(repl).unwrap_or_else(|_| e.clone())
}

fn has_load(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Load { .. } => true,
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
        ExprKind::Unary { value, .. } | ExprKind::Extract { value, .. } | ExprKind::Resize { value, .. } => has_load(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => has_load(left) || has_load(right),
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(has_load),
    }
}
fn core(e: &Expr) -> &Expr {
    match &e.kind {
        ExprKind::Resize { value, .. } | ExprKind::Extract { value, .. } => core(value),
        ExprKind::Concat { low, .. } => core(low),
        _ => e,
    }
}
fn classify_value(e: &Expr) -> String {
    let c = core(e);
    match &c.kind {
        ExprKind::Binary { op, left, right } => {
            let (l, r) = (core(left), core(right));
            let opn = format!("{op:?}");
            if has_load(l) && has_load(r) { return opn.to_uppercase(); }
            if has_load(l) || has_load(r) { return format!("{}i", opn.to_uppercase()); }
            "const".into()
        }
        ExprKind::Unary { op, value } => if has_load(value) { format!("{op:?}").to_uppercase() } else { "const".into() },
        ExprKind::Load { .. } => "COPY".into(),
        ExprKind::Const { .. } => "IMM".into(),
        _ => if has_load(c) { "expr".into() } else { "const".into() },
    }
}
fn base_tag(addr: &str) -> &'static str {
    if addr.contains("rbp_in") { "vreg" } else if addr.contains("rsp_in") { "vstk" } else { "mem" }
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Compose one handler body and return its canonical op string + vsp delta.
///
/// Caps are env-tunable (VMPX_MAX_INSNS / VMPX_NODE_CAP). The forward pass is now
/// memoized over node identity, so the old "a long handler hangs" reason to bail
/// tight is gone -- the limits just bound a genuinely pathological tail.
fn classify_handler(pe: &PeImage, img: &Img, start: Rva) -> Option<String> {
    let max_insns = env_usize("VMPX_MAX_INSNS", 256);
    let limits = DirectJumpTraceLimits {
        max_fragments: 4,
        max_instructions: max_insns,
        max_instructions_per_fragment: max_insns,
        ..DirectJumpTraceLimits::default()
    };
    let trace = trace_direct_jump_fragments(pe, start, limits).ok()?;
    let mut regs: BTreeMap<Gpr, Expr> =
        Gpr::ALL.iter().map(|&g| (g, Expr::register(BitWidth::W64, &g.input_name()))).collect();
    let mut flags: BTreeMap<Flag, Expr> = BTreeMap::new();
    let mut mem: Vec<(Expr, Expr, u32)> = Vec::new();
    let insns: Vec<_> = trace.instructions().collect();
    if insns.len() >= max_insns.saturating_sub(2) {
        return Some("(chain/large handler -- skipped)".into()); // not a normal op
    }
    // Cap checked BEFORE the per-instruction forward/simplify: that recursive
    // store-forwarding + MBA simplify is the O(n^2) step that explodes, so a cap
    // checked *after* it has already paid the cost. A mutated handler whose MBA
    // does not cancel grows the state monotonically, so bailing at the top of the
    // loop the moment it crosses the bound stops the blowup within one iteration.
    let node_cap: usize = env_usize("VMPX_NODE_CAP", 50_000);
    for ins in insns {
        if distinct_node_count_bounded(
            regs.values().chain(mem.iter().map(|(_, v, _)| v)),
            node_cap,
        ) > node_cap
        {
            return Some("(too complex -- skipped)".into());
        }
        if ins.instruction.flow_control() != FlowControl::Next {
            continue;
        }
        let Ok(sem) = lift_native_block(&ins.bytes, u64::from(ins.rva.0)) else { continue };
        let mut repl: BTreeMap<String, Expr> =
            Gpr::ALL.iter().map(|&g| (g.input_name(), regs[&g].clone())).collect();
        for (f, e) in &flags { repl.insert(format!("{}_in", f.name()), e.clone()); }
        let mut next = regs.clone();
        for (g, e) in &sem.regs { next.insert(*g, forward(&subst(e, &repl), &mem, img)); }
        let mut nflags = flags.clone();
        for (f, st) in &sem.flags {
            match st {
                FlagState::Value(e) => { nflags.insert(*f, forward(&subst(e, &repl), &mem, img)); }
                FlagState::Clobbered => { nflags.remove(f); }
            }
        }
        for w in &sem.writes {
            let a = forward(&subst(&w.address, &repl), &mem, img);
            let v = forward(&subst(&w.value, &repl), &mem, img);
            mem.push((a, v, w.width.bits()));
        }
        regs = next;
        flags = nflags;
    }
    let rsp = regs[&Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap()].simplify();
    let rsp_s = pp(&rsp);
    let sp_d = rsp_s.strip_prefix("(rsp_in Add ").map(|s| s.trim_end_matches(')').to_string())
        .unwrap_or_else(|| if rsp_s == "rsp_in" { "0".into() } else { "?".into() });
    let mut net: BTreeMap<(String, u32), Expr> = BTreeMap::new();
    for (a, v, w) in &mem { net.insert((pp(a), *w), v.clone()); }
    let mut ops: Vec<String> = Vec::new();
    for ((addr, w), v) in &net {
        if has_load(v) { ops.push(format!("{}=w{} {}", base_tag(addr), w, classify_value(v))); }
    }
    ops.sort();
    ops.dedup();
    let op = if ops.is_empty() { "(no-data-write)".to_string() } else { ops.join(",") };
    Some(format!("{op} | sp+={sp_d}"))
}

/// Collapse a raw op string to its primitive VM operation: drop operand width,
/// merge the immediate-operand variant (`ADDi`) into its base (`ADD`), and bucket
/// the exact stack delta into PUSH / POP / none. Width + key-immediate + exact sp
/// offset are per-site mutation noise; the primitive underneath is the real ISA.
fn canon_op(op: &str) -> String {
    let (writes, sp) = op.split_once(" | sp+=").unwrap_or((op, "0"));
    let spb = match sp {
        "0" => "",
        s if s.starts_with("0xffff") => " ;PUSH",
        "?" => " ;sp?",
        _ => " ;POP",
    };
    if writes.starts_with('(') {
        // (no-data-write) / (chain/large...) / (too complex...)
        let tag = writes.trim_start_matches('(').split(' ').next().unwrap_or("?");
        return format!("<{tag}>{spb}");
    }
    let mut parts: Vec<String> = writes
        .split(',')
        .map(|w| {
            let (tgt, rest) = w.split_once('=').unwrap_or(("?", w));
            let kind = rest.split_whitespace().last().unwrap_or(rest);
            format!("{tgt}:{}", kind.trim_end_matches('i'))
        })
        .collect();
    parts.sort();
    parts.dedup();
    format!("{}{}", parts.join(","), spb)
}

/// A primitive handler writes at most one data slot (or none); anything with
/// several distinct net writes is a fused chain of micro-ops, not one ISA op.
fn is_primitive(op: &str) -> bool {
    let writes = op.split(" | sp+=").next().unwrap_or(op);
    writes.starts_with("(no-data-write)") || !writes.contains(',')
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let img = Img { data: &bytes, base: pe.optional.image_base };
    let seq = std::fs::read_to_string(&args[2]).unwrap();
    let distinct: BTreeSet<u32> = seq
        .lines()
        .filter_map(|l| u32::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    // Classify handlers in parallel -- each is an independent symbolic
    // composition (slow, ~seconds each), so this scales across cores.
    use rayon::prelude::*;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(4);
    eprintln!("classifying {} distinct handlers across {threads} threads...", distinct.len());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(1 << 30)
        .build()
        .unwrap();
    let done = std::sync::atomic::AtomicU64::new(0);
    let total = distinct.len();
    let results: Vec<Option<String>> = pool.install(|| {
        distinct
            .par_iter()
            .map(|&rva| {
                let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n % 100 == 0 {
                    eprintln!("  ...{n}/{total}");
                }
                classify_handler(&pe, &img, Rva(rva))
            })
            .collect()
    });
    let mut op_hist: BTreeMap<String, u64> = BTreeMap::new();
    let (mut ok, mut failed) = (0u64, 0u64);
    for r in results {
        match r {
            Some(op) => {
                *op_hist.entry(op).or_default() += 1;
                ok += 1;
            }
            None => failed += 1,
        }
    }
    println!("classified {ok} handlers ({failed} failed) -> {} DISTINCT VM operations", op_hist.len());
    let mut v: Vec<_> = op_hist.iter().map(|(k, c)| (k.clone(), *c)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    println!("--- raw VM operation set (op x #handler-addresses) ---");
    for (op, c) in v.iter().take(40) {
        println!("  x{:<5} {op}", c);
    }

    // Canonical primitive ISA: collapse mutation noise, split primitive vs fused.
    let mut canon_prim: BTreeMap<String, u64> = BTreeMap::new();
    let mut canon_comp: BTreeMap<String, u64> = BTreeMap::new();
    let (mut n_prim, mut n_comp) = (0u64, 0u64);
    for (op, c) in &op_hist {
        let k = canon_op(op);
        if is_primitive(op) {
            *canon_prim.entry(k).or_default() += *c;
            n_prim += *c;
        } else {
            *canon_comp.entry(k).or_default() += *c;
            n_comp += *c;
        }
    }
    println!(
        "\n=== CANONICAL ISA === {} primitive ops ({n_prim} addrs) + {} fused-chain shapes ({n_comp} addrs)",
        canon_prim.len(),
        canon_comp.len()
    );
    let mut cp: Vec<_> = canon_prim.into_iter().collect();
    cp.sort_by(|a, b| b.1.cmp(&a.1));
    println!("--- primitive VM ISA (canonical op x #addrs) ---");
    for (op, c) in &cp {
        println!("  x{:<5} {op}", c);
    }
}
