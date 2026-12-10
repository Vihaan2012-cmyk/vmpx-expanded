//! Whole-function symbolic emulation of a virtualized function (phase 1).
//!
//! The method: trace-free, VPC-sensitive, constraint-free symbolic emulation over
//! the RAW virtualized code -- no per-handler decode. It threads an abstract
//! register /
//! flag / memory state (`Expr`, concrete values fold automatically via
//! `simplify`), follows control flow by resolving each branch target through
//! simplification (the static VM dispatch folds to a concrete handler address),
//! keys visited nodes by `(rip, VPC)` to break the interpreter's dispatch loop,
//! and stops at the native return (VM exit). Output: the flat executed CFG with
//! the symbolic state carried through -- the substrate a later pass simplifies to
//! recover the payload.
//!
//! usage: pushan <img> <entry_rva_hex> [max_steps]

use std::collections::{BTreeMap, HashMap};

use iced_x86::{ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction};
use vmpx_disasm::{Flag, FlagState, Gpr};
use vmpx_mutation::{BitWidth, Expr, lift_native_block};
use vmpx_pe::{ImageBase, PeImage, Va};
use vmpx_vm::ExprKind;

/// Out-of-image caller return address; a `ret` to it is the VM function's exit.
const EXIT_SENTINEL: u64 = 0x1337_0000;

struct Img<'a> {
    data: &'a [u8],
    base: ImageBase,
    image_base: u64,
    end: u64,
}
impl Img<'_> {
    fn read(&self, va: u64, bits: u32) -> Option<u64> {
        let off = self.base.checked_rva_of(Va(va))?.0 as usize;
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
    fn in_image(&self, va: u64) -> bool {
        va >= self.image_base && va < self.end
    }
    fn bytes_at(&self, va: u64, n: usize) -> Option<&[u8]> {
        let off = self.base.checked_rva_of(Va(va))?.0 as usize;
        self.data.get(off..(off + n).min(self.data.len()))
    }
}

/// Byte-addressable guest memory: a concrete byte map (handles sub-word and
/// overlapping accesses exactly, as VMProtect's stack mutation requires) plus a
/// symbolic-write fallback for non-concrete addresses/values.
#[derive(Clone)]
struct Mem {
    cmem: BTreeMap<u64, u8>,
    /// Symbolic value stored at a CONCRETE address (addr -> (value, bits)); needed
    /// so a symbolic VM-stack operand (e.g. a pushed symbolic arg) read back from a
    /// concrete slot stays symbolic instead of zero-filling.
    sym: BTreeMap<u64, (Expr, u32)>,
    /// Writes at symbolic addresses.
    smem: Vec<(Expr, Expr, u32)>,
}
impl Mem {
    fn load_bytes(&self, addr: u64, bits: u32, img: &Img) -> u64 {
        let n = u64::from(bits / 8);
        let mut v = 0u64;
        for i in 0..n {
            let b = self
                .cmem
                .get(&(addr + i))
                .copied()
                .or_else(|| img.read(addr + i, 8).map(|x| x as u8))
                .unwrap_or(0);
            v |= u64::from(b) << (8 * i);
        }
        v
    }
    fn store_bytes(&mut self, addr: u64, bits: u32, val: u64) {
        for i in 0..u64::from(bits / 8) {
            self.cmem.insert(addr + i, (val >> (8 * i)) as u8);
        }
    }
    fn load(&self, addr: &Expr, width: BitWidth, img: &Img) -> Expr {
        let bits = width.bits();
        if let ExprKind::Const { value } = &addr.kind {
            if let Some((v, w)) = self.sym.get(value)
                && *w == bits
            {
                return v.clone();
            }
            return Expr::constant(width, self.load_bytes(*value, bits, img));
        }
        for (saddr, sval, sw) in self.smem.iter().rev() {
            if *sw == bits && saddr == addr {
                return sval.clone();
            }
        }
        Expr::load(width, addr.clone())
    }
    fn store(&mut self, addr: &Expr, val: &Expr, bits: u32) {
        if let ExprKind::Const { value } = &addr.kind {
            let a = *value;
            let n = u64::from(bits / 8);
            // Clear any concrete/symbolic cell overlapping [a, a+n).
            for i in 0..n {
                self.cmem.remove(&(a + i));
            }
            self.sym.retain(|k, _| !(*k + 8 > a && *k < a + n));
            if let ExprKind::Const { value: v } = &val.kind {
                for i in 0..n {
                    self.cmem.insert(a + i, (v >> (8 * i)) as u8);
                }
            } else {
                self.sym.insert(a, (val.clone(), bits));
            }
        } else {
            self.smem.push((addr.clone(), val.clone(), bits));
        }
    }
    fn qword(&self, slot: u64, img: &Img) -> Expr {
        self.load(&Expr::constant(BitWidth::W64, slot), BitWidth::W64, img)
    }
    /// Join another memory into self (abstract-domain merge): a qword slot whose
    /// value differs becomes a fresh TOP (⊤) symbolic value, stable per (node,slot)
    /// so the fixpoint converges. Returns whether self changed.
    fn merge_from(&mut self, other: &Mem, img: &Img, key: (u64, u64)) -> bool {
        let mut changed = false;
        let mut slots: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
        for a in self.cmem.keys().chain(other.cmem.keys()) {
            slots.insert(a & !7);
        }
        for a in self.sym.keys().chain(other.sym.keys()) {
            slots.insert(*a);
        }
        for slot in slots {
            let sv = self.qword(slot, img);
            if sv == other.qword(slot, img) {
                continue;
            }
            let top = Expr::register(BitWidth::W64, &format!("phm_{:x}_{:x}_{slot:x}", key.0, key.1));
            if sv != top {
                for i in 0..8u64 {
                    self.cmem.remove(&(slot + i));
                }
                self.sym.insert(slot, (top, 64));
                changed = true;
            }
        }
        changed
    }
}

/// Resolve `Load`s against byte-addressable concrete memory (or the symbolic
/// write list for symbolic addresses), folding constants.
fn forward(e: &Expr, mem: &Mem, img: &Img) -> Expr {
    let rebuilt = match &e.kind {
        ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
        ExprKind::Load { address } => {
            let a = forward(address, mem, img).simplify();
            return mem.load(&a, e.width, img);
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

fn as_const(e: &Expr) -> Option<u64> {
    match &e.simplify().kind {
        ExprKind::Const { value } => Some(*value),
        _ => None,
    }
}

#[derive(Clone)]
struct State {
    regs: BTreeMap<Gpr, Expr>,
    flags: BTreeMap<Flag, Expr>,
    mem: Mem,
}

impl State {
    fn new() -> Self {
        // Entry state. The (static, seed-derived) VM dispatch stays concrete so it
        // resolves; the function's DATA inputs are symbolized (phase 2) so the
        // recovered payload is a function of inputs rather than one concrete run.
        let mut regs: BTreeMap<Gpr, Expr> = Gpr::ALL
            .iter()
            .map(|&g| (g, Expr::constant(BitWidth::W64, 0)))
            .collect();
        let find = |n: &str| Gpr::ALL.iter().find(|g| g.input_name() == n).copied().unwrap();
        // Match the reference executor's stack base: the VM's internal pointers
        // carry biases (e.g. `[r9+rbp-0x70000005]`) that assume the VM stack sits
        // at 0x70000000, so a mismatched base makes every biased address land in
        // the wrong region and zero-fill.
        regs.insert(find("rsp_in"), Expr::constant(BitWidth::W64, 0x7000_0000));
        if std::env::var("SYM_ARGS").is_ok() {
            // Win64 integer args: RCX, RDX, R8, R9 become symbolic inputs.
            for (reg, name) in [("rcx_in", "arg0"), ("rdx_in", "arg1"), ("r8_in", "arg2"), ("r9_in", "arg3")] {
                regs.insert(find(reg), Expr::register(BitWidth::W64, name));
            }
        }
        let mut mem = Mem { cmem: BTreeMap::new(), sym: BTreeMap::new(), smem: Vec::new() };
        // Caller return address at [rsp]: an out-of-image sentinel, so the VM's
        // final `ret` to the caller is detected as the VM exit.
        mem.store_bytes(0x7000_0000, 64, EXIT_SENTINEL);
        State { regs, flags: BTreeMap::new(), mem }
    }

    fn rsp_reg() -> Gpr {
        Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap()
    }

    fn apply(&mut self, sem: &vmpx_disasm::BlockSemantics<Expr>, img: &Img) {
        let mut repl: BTreeMap<String, Expr> =
            Gpr::ALL.iter().map(|&g| (g.input_name(), self.regs[&g].clone())).collect();
        for (f, e) in &self.flags {
            repl.insert(format!("{}_in", f.name()), e.clone());
        }
        let mut next = self.regs.clone();
        for (g, e) in &sem.regs {
            next.insert(*g, forward(&subst(e, &repl), &self.mem, img));
        }
        let mut nflags = self.flags.clone();
        for (f, st) in &sem.flags {
            match st {
                FlagState::Value(e) => {
                    nflags.insert(*f, forward(&subst(e, &repl), &self.mem, img));
                }
                FlagState::Clobbered => {
                    nflags.remove(f);
                }
            }
        }
        for w in &sem.writes {
            let a = forward(&subst(&w.address, &repl), &self.mem, img);
            let v = forward(&subst(&w.value, &repl), &self.mem, img);
            self.mem.store(&a, &v, w.width.bits());
        }
        self.regs = next;
        self.flags = nflags;
    }

    /// Join another state into self at a merge point: a register/memory cell whose
    /// value differs becomes TOP (a stable per-(node,cell) fresh symbol). The VPC is
    /// part of the node key, so the VIP register is identical here and never TOPs --
    /// dispatch stays concrete while loop-carried data merges. Returns whether self
    /// changed (drives the fixpoint).
    fn merge_from(&mut self, other: &State, img: &Img, key: (u64, u64)) -> bool {
        let mut changed = false;
        for &g in Gpr::ALL.iter() {
            if self.regs[&g] == other.regs[&g] {
                continue;
            }
            let top = Expr::register(BitWidth::W64, &format!("ph_{:x}_{:x}_{}", key.0, key.1, g.input_name()));
            if self.regs[&g] != top {
                self.regs.insert(g, top);
                changed = true;
            }
        }
        let fkeys: Vec<Flag> = self.flags.keys().chain(other.flags.keys()).copied().collect();
        for f in fkeys {
            if self.flags.get(&f) != other.flags.get(&f) && self.flags.remove(&f).is_some() {
                changed = true;
            }
        }
        changed | self.mem.merge_from(&other.mem, img, key)
    }

}

/// Evaluate a condition code from concrete flags; None if symbolic/unmodelled.
fn eval_cond(cc: ConditionCode, flags: &BTreeMap<Flag, Expr>) -> Option<bool> {
    let f = |flag: Flag| -> Option<bool> { as_const(flags.get(&flag)?).map(|v| v & 1 == 1) };
    Some(match cc {
        ConditionCode::e => f(Flag::Zf)?,
        ConditionCode::ne => !f(Flag::Zf)?,
        ConditionCode::b => f(Flag::Cf)?,
        ConditionCode::ae => !f(Flag::Cf)?,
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
        _ => return None,
    })
}

fn collect_registers(e: &Expr, out: &mut std::collections::BTreeSet<String>) {
    match &e.kind {
        ExprKind::Register { name } => {
            out.insert(name.clone());
        }
        ExprKind::Const { .. } => {}
        ExprKind::Load { address } => collect_registers(address, out),
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => collect_registers(value, out),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            collect_registers(left, out);
            collect_registers(right, out);
        }
        ExprKind::Intrinsic { arguments, .. } => {
            for a in arguments {
                collect_registers(a, out);
            }
        }
    }
}

/// Dep-free bounded value enumerator (the solver stand-in): substitute the symbolic
/// leaves with candidate values and collect the distinct in-image targets. 1 var is
/// swept 0..256 (a byte-opcode table dispatch); N vars enumerate a bounded cartesian
/// product over {0,1,-1} -- enough to flip each boolean/compare condition var, which
/// is what a loop-exit dispatch hinges on. This is a bit-blasting-lite enumerator in
/// place of an SMT solver (none available air-gapped).
fn enumerate_targets(tgt: &Expr, mem: &Mem, img: &Img) -> Vec<u64> {
    let mut leaves = std::collections::BTreeSet::new();
    collect_registers(tgt, &mut leaves);
    // Symbolic leaves: our args (arg*) and the fixpoint's TOP phis (ph_/phm_); skip
    // the lifter's *_in placeholders.
    let names: Vec<String> =
        leaves.into_iter().filter(|n| !n.ends_with("_in")).take(6).collect();
    if names.is_empty() {
        return Vec::new();
    }
    let mut out = std::collections::BTreeSet::new();
    let mut eval = |repl: &BTreeMap<String, Expr>, out: &mut std::collections::BTreeSet<u64>| {
        if let Some(c) = as_const(&forward(&subst(tgt, repl), mem, img))
            && img.in_image(c)
        {
            out.insert(c);
        }
    };
    if names.len() == 1 {
        for v in (0u64..256).chain([u64::MAX, 0x8000_0000_0000_0000]) {
            let repl = BTreeMap::from([(names[0].clone(), Expr::constant(BitWidth::W64, v))]);
            eval(&repl, &mut out);
        }
    } else {
        let cands = [0u64, 1, u64::MAX];
        let total = cands
            .len()
            .checked_pow(names.len() as u32)
            .unwrap_or(usize::MAX)
            .min(729);
        for combo in 0..total {
            let mut idx = combo;
            let mut repl = BTreeMap::new();
            for n in &names {
                repl.insert(n.clone(), Expr::constant(BitWidth::W64, cands[idx % cands.len()]));
                idx /= cands.len();
            }
            eval(&repl, &mut out);
        }
    }
    out.into_iter().take(16).collect()
}

fn gpr_of(reg: iced_x86::Register) -> Option<Gpr> {
    let name = format!("{:?}", reg.full_register()).to_lowercase() + "_in";
    Gpr::ALL.iter().find(|g| g.input_name() == name).copied()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: pushan <img> <entry_rva_hex> [max_steps]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let report = pe.report();
    let size = report
        .sections
        .iter()
        .map(|s| u64::from(s.virtual_address.0) + u64::from(s.mapped_span()))
        .max()
        .unwrap_or(0);
    // Build the RVA-indexed memory image (file offset != RVA): copy headers and
    // each section's raw bytes to its virtual address.
    let mut mapped = vec![0u8; size as usize];
    let hdr = (report.optional.size_of_headers as usize).min(bytes.len()).min(mapped.len());
    mapped[..hdr].copy_from_slice(&bytes[..hdr]);
    for s in &report.sections {
        let rva = s.virtual_address.0 as usize;
        let raw = s.pointer_to_raw_data.0 as usize;
        let n = (s.size_of_raw_data as usize).min(s.mapped_span() as usize);
        if raw.saturating_add(n) <= bytes.len() && rva.saturating_add(n) <= mapped.len() {
            mapped[rva..rva + n].copy_from_slice(&bytes[raw..raw + n]);
        }
    }
    let img = Img { data: &mapped, base: pe.optional.image_base, image_base: base, end: base + size };
    let entry_rva = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap();
    let max_steps: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(2_000_000);
    let vip_env = std::env::var("VIP").ok();

    let entry_va = base + u64::from(entry_rva);
    let rsp_g = State::rsp_reg();
    let vip_g = vip_env
        .as_deref()
        .and_then(|n| {
            let want = n.to_lowercase() + "_in";
            Gpr::ALL.iter().find(|g| g.input_name() == want).copied()
        })
        .or_else(|| Gpr::ALL.iter().find(|g| g.input_name() == "r9_in").copied());

    let rax_g = Gpr::ALL.iter().find(|g| g.input_name() == "rax_in").copied().unwrap();
    let node_cap = max_steps.min(8_000);

    // VPC-sensitive ABSTRACT-INTERPRETATION fixpoint. Each node (block_start, VPC)
    // stores a merged IN state; emulate it, propagate the OUT state to successors by
    // JOIN (differing cells -> TOP), re-queue a successor whose state grew. VPC is
    // the node key, so the dispatch stays concrete while loop-carried DATA becomes
    // TOP -> the loop condition goes symbolic -> the loop-exit arm is explored.
    // Merging replaces exponential path-cloning.
    let mut node_state: HashMap<(u64, u64), State> = HashMap::new();
    let mut worklist: Vec<(u64, u64)> = Vec::new();
    let mut edges: Vec<(u64, u64)> = Vec::new();
    let mut instrs = 0usize;
    let mut dispatches = 0usize;
    let mut symbolic_branches = 0usize;
    let mut symbolic_dispatch = 0usize;
    let mut exits: Vec<(u64, Expr)> = Vec::new();
    let mut ends: BTreeMap<&str, usize> = BTreeMap::new();
    let mut iters = 0usize;

    {
        let s0 = State::new();
        let vpc0 = vip_g.and_then(|g| as_const(&s0.regs[&g])).unwrap_or(0);
        node_state.insert((entry_va, vpc0), s0);
        worklist.push((entry_va, vpc0));
    }

    while let Some(key) = worklist.pop() {
        iters += 1;
        if iters > node_cap {
            break;
        }
        let mut st = node_state[&key].clone();
        let block_rip = key.0;
        if std::env::var("DBG").is_ok() && iters < 40 {
            eprintln!("node {:#x} vpc={:#x}", block_rip, key.1);
        }

        let mut rip = block_rip;
        let (succs, why): (Vec<u64>, &str) = loop {
            let Some(code) = img.bytes_at(rip, 16) else { break (vec![], "no-bytes") };
            let mut dec = Decoder::with_ip(64, code, rip, DecoderOptions::NONE);
            let ins: Instruction = dec.decode();
            if ins.is_invalid() {
                break (vec![], "bad-decode");
            }
            instrs += 1;
            let len = ins.len();
            match ins.flow_control() {
                FlowControl::Next => {
                    if let Ok(sem) = lift_native_block(&code[..len], rip) {
                        st.apply(&sem, &img);
                    }
                    rip += len as u64;
                }
                FlowControl::UnconditionalBranch => {
                    let t = ins.near_branch64();
                    break (vec![if t != 0 { t } else { rip + len as u64 }], "jmp");
                }
                FlowControl::ConditionalBranch => {
                    let ft = rip + len as u64;
                    let tk = ins.near_branch64();
                    break match eval_cond(ins.condition_code(), &st.flags) {
                        Some(true) => (vec![tk], "jcc"),
                        Some(false) => (vec![ft], "jcc"),
                        None => {
                            symbolic_branches += 1;
                            (vec![tk, ft], "jcc-fork")
                        }
                    };
                }
                FlowControl::Call => {
                    let t = ins.near_branch64();
                    let ret = rip + len as u64;
                    if let Some(sp) = as_const(&st.regs[&rsp_g]).map(|s| s.wrapping_sub(8)) {
                        st.mem.store_bytes(sp, 64, ret);
                        st.regs.insert(rsp_g, Expr::constant(BitWidth::W64, sp));
                    }
                    break (vec![if t != 0 { t } else { ret }], "call");
                }
                FlowControl::IndirectBranch => {
                    dispatches += 1;
                    let g = gpr_of(ins.op0_register());
                    match g.and_then(|g| as_const(&st.regs[&g])) {
                        Some(t) if img.in_image(t) => break (vec![t], "dispatch"),
                        Some(_) => {
                            exits.push((rip, st.regs[&rax_g].clone()));
                            break (vec![], "exit-dispatch");
                        }
                        None => {
                            symbolic_dispatch += 1;
                            let targets =
                                g.map_or(Vec::new(), |g| enumerate_targets(&st.regs[&g].simplify(), &st.mem, &img));
                            break (targets, "sym-dispatch");
                        }
                    }
                }
                FlowControl::IndirectCall => {
                    match gpr_of(ins.op0_register()).and_then(|g| as_const(&st.regs[&g])) {
                        Some(t) if img.in_image(t) => break (vec![t], "icall"),
                        _ => break (vec![], "icall-unresolved"),
                    }
                }
                FlowControl::Return => {
                    let Some(sp) = as_const(&st.regs[&rsp_g]) else {
                        break (vec![], "ret-symbolic-rsp");
                    };
                    let t = st.mem.load_bytes(sp, 64, &img);
                    st.regs.insert(rsp_g, Expr::constant(BitWidth::W64, sp.wrapping_add(8)));
                    if img.in_image(t) {
                        break (vec![t], "ret");
                    }
                    exits.push((rip, st.regs[&rax_g].clone()));
                    break (vec![], "exit-ret");
                }
                _ => break (vec![], "unhandled-flow"),
            }
        };
        if succs.is_empty() {
            *ends.entry(why).or_default() += 1;
        }
        let out_vpc = vip_g.and_then(|g| as_const(&st.regs[&g])).unwrap_or(0);
        for s in succs {
            edges.push((block_rip, s));
            let skey = (s, out_vpc);
            if let Some(existing) = node_state.get_mut(&skey) {
                if existing.merge_from(&st, &img, skey) {
                    worklist.push(skey);
                }
            } else {
                node_state.insert(skey, st.clone());
                worklist.push(skey);
            }
        }
    }

    println!("whole-function emulation (abstract-interpretation fixpoint): entry {entry_rva:#x}");
    println!(
        "  iters={iters} CFG-nodes={} edges={} dispatches={dispatches}",
        node_state.len(),
        edges.len()
    );
    println!(
        "  symbolic branches forked={symbolic_branches}, unresolved symbolic dispatches={symbolic_dispatch}"
    );
    println!("  native-return exits={}", exits.len());
    println!("  path-end reasons: {ends:?}");
    for (rip, rax) in exits.iter().take(6) {
        let s = format!("{:?}", rax.simplify().kind);
        println!("    exit@{rip:#x} rax = {}", if s.len() > 180 { &s[..180] } else { &s });
    }
}
