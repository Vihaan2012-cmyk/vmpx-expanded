//! General handler-table VM lifter (Oreans/Themida): a captured ordered handler
//! trace -> CFG -> per-handler classification -> `VmCfg` -> `lift_decoded_cfg`
//! -> native. Reuses the existing decode+lift back-end unchanged; nothing here is
//! tied to one target or a hardcoded address/key, so it runs on ANY function's
//! ordered handler sequence (from `vm_func_capture_all`'s `ctxNNN.seq.txt`).
//!
//! It reports, per function: CFG shape, how many handlers classified, and how far
//! the lift got (full native, or the first block/thing that stops it) -- so the
//! same command maps the lift frontier across every captured function.
//!
//! usage: vm_oreans_lift <flat_img> <ordered_seq.txt> [<ordered_seq.txt> ...]
use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::FlowControl;
use vmpx_disasm::{DirectJumpTraceLimits, Flag, FlagState, Gpr, trace_direct_jump_fragments};
use vmpx_mutation::{Expr, lift_native_block};
use vmpx_pe::{ImageBase, PeImage, Rva, Va};
use vmpx_recompile::CodeAddress;
use vmpx_vm::{
    BitWidth, BlockExit, CfgEdge, CfgEdgeKind, DecodedVmInstruction, EffectKnowledge, ExprKind,
    ExprRef, NativeCallSelectorOutcome, NativeFrameSource, NetEffect, NetWrite, RecoveryStatus,
    RelativeDispatchState, SymbolicExecutionLimits, VmBasicBlock, VmCfg, VmCfgLimits, VmExitReport,
    VmExitRestoreSlot, WriteTarget, X64NativeRegister, classify,
};
use vmpx_vmlift::{DecodedCfgInput, lift_decoded_cfg};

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

// ---- symbolic store-forward, memoized over node identity (same as vm_classify) ----
type FwdMemo = HashMap<usize, Expr>;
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
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, forward_ref(left, mem, img, memo), forward_ref(right, mem, img, memo))
                .expect("w")
        }
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, forward_ref(value, mem, img, memo)).expect("w")
        }
        ExprKind::Concat { high, low } => {
            Expr::concat(forward_ref(high, mem, img, memo), forward_ref(low, mem, img, memo))
                .expect("w")
        }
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

/// Compose a handler body into its net effect: surviving (last-write-wins) data
/// writes classified by VM target, VSP movement, and whether flags were touched.
fn compose_handler(pe: &PeImage, img: &Img, start: Rva) -> Option<NetEffect> {
    // Bound tightly to ONE handler: a larger window follows the inter-handler
    // direct jmp into the next handler and fuses several VM ops into one, which
    // inflates the VSP delta and breaks the single-op semantic.
    let max_insns = std::env::var("VMPX_HANDLER_INSNS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let limits = DirectJumpTraceLimits {
        max_fragments: 2,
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
        return None; // chain/large -- not a primitive handler
    }
    for ins in insns {
        if ins.instruction.flow_control() != FlowControl::Next {
            continue;
        }
        let Ok(sem) = lift_native_block(&ins.bytes, u64::from(ins.rva.0)) else { continue };
        let mut repl: BTreeMap<String, Expr> =
            Gpr::ALL.iter().map(|&g| (g.input_name(), regs[&g].clone())).collect();
        for (f, e) in &flags {
            repl.insert(format!("{}_in", f.name()), e.clone());
        }
        let mut next = regs.clone();
        for (g, e) in &sem.regs {
            next.insert(*g, forward(&subst(e, &repl), &mem, img));
        }
        let mut nflags = flags.clone();
        for (f, st) in &sem.flags {
            match st {
                FlagState::Value(e) => {
                    nflags.insert(*f, forward(&subst(e, &repl), &mem, img));
                }
                FlagState::Clobbered => {
                    nflags.remove(f);
                }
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
    // VSP delta from the final rsp = rsp_in + const.
    let rsp = regs[&Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap()].simplify();
    let vsp_delta = delta_of("rsp_in", &rsp);
    // Last-write-wins per (address, width) -> NetWrite with VM target.
    let mut net: BTreeMap<(String, u32), (Expr, Expr)> = BTreeMap::new();
    for (a, v, w) in &mem {
        net.insert((pp(a), *w), (a.clone(), v.clone()));
    }
    let mut writes = Vec::new();
    for ((astr, w), (_a, v)) in &net {
        let target = if astr.contains("rbp_in") {
            WriteTarget::VRegister
        } else if astr.contains("rsp_in") {
            WriteTarget::VStack
        } else {
            WriteTarget::Memory
        };
        writes.push(NetWrite { target, width: bitwidth(*w), value: v.clone() });
    }
    Some(NetEffect { writes, vsp_delta, writes_flags: !flags.is_empty() })
}

fn bitwidth(bits: u32) -> BitWidth {
    match bits {
        8 => BitWidth::W8,
        16 => BitWidth::W16,
        32 => BitWidth::W32,
        _ => BitWidth::W64,
    }
}
fn delta_of(reg: &str, e: &Expr) -> Option<i64> {
    let s = pp(e);
    if s == reg {
        return Some(0);
    }
    let inner = s.strip_prefix(&format!("({reg} Add "))?.strip_suffix(')')?;
    let v = u64::from_str_radix(inner.trim_start_matches("0x"), 16).ok()?;
    Some(v as i64)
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

// ---- generic frame / exit wiring (the lift needs these; real per-function
// recovery is a later milestone -- this lets the pipeline run end-to-end) ----
fn frame() -> Vec<NativeFrameSource> {
    let mut cells = vec![
        NativeFrameSource::Register { register: X64NativeRegister::Rdx },
        NativeFrameSource::Register { register: X64NativeRegister::Rcx },
    ];
    cells.extend(
        X64NativeRegister::ALL[1..]
            .iter()
            .map(|register| NativeFrameSource::Register { register: *register }),
    );
    cells.push(NativeFrameSource::Rflags);
    cells
}
fn exit_report() -> VmExitReport {
    VmExitReport {
        schema_version: 2,
        entry: Rva(0x1000),
        status: RecoveryStatus::Recovered,
        stack_switch: None,
        restored_registers: Vec::new(),
        restore_slots: X64NativeRegister::ALL
            .into_iter()
            .enumerate()
            .map(|(index, register)| VmExitRestoreSlot {
                register,
                stack_offset: u32::try_from(index).unwrap() * 8,
                pop: Rva(0x1001),
            })
            .collect(),
        flags_restore: Some(Rva(0x1010)),
        flags_stack_offset: Some(120),
        native_return: Some(Rva(0x1011)),
        return_stack_offset: Some(128),
        frame_size: Some(136),
        confidence: 100,
        evidence: Vec::new(),
        diagnostics: Vec::new(),
    }
}

fn mk_ins(hc: &vmpx_vm::HandlerClass, handler: u64, next: u64, vip: u64) -> DecodedVmInstruction {
    DecodedVmInstruction {
        state_before: RelativeDispatchState { vip: Va(vip), rolling_key: 0, handler: Va(handler) },
        encoded_bytes: Vec::new(),
        semantic: hc.semantic,
        semantic_metadata: None,
        input_width: None,
        operation_width: hc.operation_width,
        resize: None,
        operand: hc.operand,
        vsp_delta: hc.vsp_delta,
        flags_effect: hc.flags_effect,
        confidence: hc.confidence,
        state_after: RelativeDispatchState { vip: Va(vip + 1), rolling_key: 0, handler: Va(next) },
    }
}

fn lift_one(pe: &PeImage, img: &Img, name: &str, seq: &[u64]) {
    if seq.len() < 2 {
        println!("{name}: trace too short ({} dispatches)", seq.len());
        return;
    }
    // CFG: successors/predecessors from consecutive transitions.
    let distinct: BTreeSet<u64> = seq.iter().copied().collect();
    let mut succ: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let mut pred: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    for w in seq.windows(2) {
        succ.entry(w[0]).or_default().insert(w[1]);
        pred.entry(w[1]).or_default().insert(w[0]);
    }
    let out = |n: u64| succ.get(&n).map_or(0, BTreeSet::len);
    let inn = |n: u64| pred.get(&n).map_or(0, BTreeSet::len);
    let entry = seq[0];
    let mut block_start: BTreeSet<u64> = BTreeSet::from([entry]);
    for &n in &distinct {
        if inn(n) >= 2 {
            block_start.insert(n);
        }
        if out(n) >= 2 {
            if let Some(s) = succ.get(&n) {
                block_start.extend(s);
            }
        }
    }
    // Collapse each start into a straight-line block (list of handler VAs).
    let mut blocks: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &st in &block_start {
        let mut body = vec![st];
        let mut cur = st;
        while out(cur) == 1 {
            let nxt = *succ[&cur].iter().next().unwrap();
            if block_start.contains(&nxt) || inn(nxt) != 1 {
                break;
            }
            body.push(nxt);
            cur = nxt;
        }
        blocks.insert(st, body);
    }

    // Block-level successor graph + back-edge detection (DFS): an edge to a block
    // currently on the DFS path is a loop back-edge, which the lifter needs tagged
    // `LoopBack` (otherwise it errors "a block repeats on one path").
    let block_succ: BTreeMap<u64, BTreeSet<u64>> = blocks
        .iter()
        .map(|(&st, body)| {
            let last = *body.last().unwrap();
            let s: BTreeSet<u64> =
                succ.get(&last).into_iter().flatten().copied().filter(|t| blocks.contains_key(t)).collect();
            (st, s)
        })
        .collect();
    let mut back_edges: BTreeSet<(u64, u64)> = BTreeSet::new();
    {
        let mut state: HashMap<u64, u8> = HashMap::new(); // 0=on-stack,1=done
        let mut stack: Vec<(u64, Vec<u64>)> = vec![(entry, block_succ.get(&entry).map(|s| s.iter().copied().collect()).unwrap_or_default())];
        state.insert(entry, 0);
        while let Some((node, kids)) = stack.last_mut() {
            if let Some(k) = kids.pop() {
                match state.get(&k) {
                    Some(0) => { back_edges.insert((*node, k)); } // k on current path
                    Some(_) => {}
                    None => {
                        state.insert(k, 0);
                        let ks: Vec<u64> = block_succ.get(&k).map(|s| s.iter().copied().collect()).unwrap_or_default();
                        stack.push((k, ks));
                    }
                }
            } else {
                state.insert(*node, 1);
                stack.pop();
            }
        }
    }

    // Classify every distinct handler.
    let mut hc: HashMap<u64, vmpx_vm::HandlerClass> = HashMap::new();
    let mut classified = 0usize;
    for &h in &distinct {
        if let Some(ne) = compose_handler(pe, img, Rva(h as u32)) {
            hc.insert(h, classify(&ne));
            classified += 1;
        }
    }

    // Assemble VmCfg.
    let mut vm_blocks: BTreeMap<Va, VmBasicBlock> = BTreeMap::new();
    let mut edges: Vec<CfgEdge> = Vec::new();
    let mut vip = 0x100u64;
    for (&st, body) in &blocks {
        let last = *body.last().unwrap();
        let exit = if out(last) == 0 {
            BlockExit::VmExit
        } else {
            BlockExit::Branch
        };
        let mut instrs = Vec::new();
        for (i, &h) in body.iter().enumerate() {
            let next = body.get(i + 1).copied().unwrap_or(last);
            let Some(c) = hc.get(&h) else { continue };
            instrs.push(mk_ins(c, h, next, vip));
            vip += 2;
        }
        vm_blocks.insert(
            Va(st),
            VmBasicBlock {
                start: RelativeDispatchState { vip: Va(st), rolling_key: 0, handler: Va(st) },
                address: Some(Va(st)),
                instructions: instrs,
                exit,
                boundary_handler: None,
                native_call: None,
                vm_exit: None,
            },
        );
        if let Some(s) = block_succ.get(&st) {
            for &t in s {
                let kind = if back_edges.contains(&(st, t)) {
                    CfgEdgeKind::LoopBack
                } else {
                    CfgEdgeKind::Branch
                };
                edges.push(CfgEdge { from: Va(st), to: Va(t), kind });
            }
        }
    }
    let terminals = distinct.iter().filter(|&&n| out(n) == 0).count();
    let branches = distinct.iter().filter(|&&n| out(n) >= 2).count();
    println!(
        "{name}: {} dispatches, {} distinct ({classified} classified) -> {} blocks, {} edges, {branches} VM-branches, {terminals} terminals",
        seq.len(),
        distinct.len(),
        vm_blocks.len(),
        edges.len()
    );

    let cfg = VmCfg {
        entry: Va(entry),
        blocks: vm_blocks,
        edges,
        stalls: Vec::new(),
        discharge_refusal: None,
        limit_hit: None,
        visits: 0,
        frame_cells_known: 17,
        frame_note: None,
        assumptions: BTreeSet::new(),
        nested_entry_stubs: BTreeMap::new(),
    };
    let frame = frame();
    let mut exits: BTreeMap<Va, VmExitReport> = BTreeMap::new();
    for &n in &distinct {
        if out(n) == 0 {
            exits.insert(Va(n), exit_report());
        }
    }
    let calls: BTreeMap<Va, NativeCallSelectorOutcome> = BTreeMap::new();
    let input = DecodedCfgInput {
        cfg: &cfg,
        frame: &frame,
        top_offset: 0,
        image_base: 0,
        exits: &exits,
        native_calls: &calls,
        memory: None,
        limits: SymbolicExecutionLimits::default(),
        target_limits: VmCfgLimits::default(),
        max_expanded_blocks: 256,
    };
    match lift_decoded_cfg(&input, CodeAddress(0x1_8000_0000)) {
        Ok(l) => println!(
            "  LIFT OK: {} bytes native, {} blocks, {} exit paths, {} loops, {} cond-branches",
            l.replacement.compiled.bytes.len(),
            l.blocks.len(),
            l.exit_paths,
            l.loops,
            l.conditional_branches
        ),
        Err(e) => println!("  lift stopped: {e:?}"),
    }
}

fn run() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let img = Img { data: &bytes, base: pe.optional.image_base };
    for path in &args[2..] {
        let name = std::path::Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or(path);
        let seq: Vec<u64> = std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| u64::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
            .collect();
        // One pathological handler must not kill the whole batch.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lift_one(&pe, &img, name, &seq)))
            .is_err()
        {
            println!("{name}: PANICKED (skipped)");
        }
    }
}

fn main() {
    // Deep symbolic exprs recurse past the default 8 MiB stack; give the work a
    // big stack (as vm_classify does via its rayon pool).
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(run)
        .expect("spawn")
        .join()
        .expect("join");
}
