//! Oreans VM devirt — single-path (unrolled trace) slice via composed-transform
//! primitives.
//!
//! `<img> <ctxNNN.seq.txt>`: composes each distinct handler's body symbolically
//! (handlerbody lift), captures its NET effect — stack writes (`rsp_in + k`),
//! context writes (`rbp_in + k`), and net VSP delta — and emits it as ONE
//! `ComposedTransform` VM instruction. Oreans handlers fuse several primitive VM
//! ops, so this net-effect form is what the per-op executor needs. The captured
//! sequence is one unrolled path → a single linear `VmCfg`; `lift_decoded_cfg`
//! then emits native. Equivalence verification is a later stage.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::FlowControl;
use vmpx_disasm::{DirectJumpTraceLimits, Flag, FlagState, Gpr, trace_direct_jump_fragments};
use vmpx_mutation::{BitWidth, Expr, lift_native_block};
use vmpx_pe::{ImageBase, PeImage, Rva, Va};
use vmpx_recompile::CodeAddress;
use vmpx_vm::{
    BlockExit, ComposedTransformMetadata, ComposedWrite, DecodedVmInstruction, EffectKnowledge,
    ExprKind, NativeCallSelectorOutcome, NativeFrameSource, RecoveryStatus, RelativeDispatchState,
    SymbolicExecutionLimits, VmBasicBlock, VmCfg, VmCfgLimits, VmExitReport, VmExitRestoreSlot,
    VmHandlerSemantic, VmSemanticMetadata, X64NativeRegister,
};
use vmpx_vmlift::{DecodedCfgInput, lift_decoded_cfg};

struct Img<'a> {
    data: &'a [u8],
    base: ImageBase,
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
            if let ExprKind::Const { value } = &a.kind
                && let Some(v) = img.read(*value, w)
            {
                return Expr::constant(e.width, v);
            }
            Expr::load(e.width, a)
        }
        ExprKind::Unary { op, value } => Expr::unary(*op, forward(value, mem, img)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, forward(left, mem, img), forward(right, mem, img)).expect("width")
        }
        ExprKind::Extract { value, lsb } => Expr::extract(e.width, *lsb, forward(value, mem, img)).expect("width"),
        ExprKind::Concat { high, low } => Expr::concat(forward(high, mem, img), forward(low, mem, img)).expect("width"),
        ExprKind::Resize { op, value } => Expr::resize(*op, e.width, forward(value, mem, img)).expect("width"),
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

/// Split `base_reg + const` (either order) → `(reg, signed disp)`.
fn split_base_disp(e: &Expr) -> Option<(String, i64)> {
    match &e.kind {
        ExprKind::Register { name } => Some((name.clone(), 0)),
        ExprKind::Binary { op, left, right } if format!("{op:?}") == "Add" => {
            match (&left.kind, &right.kind) {
                (ExprKind::Register { name }, ExprKind::Const { value }) => Some((name.clone(), *value as i64)),
                (ExprKind::Const { value }, ExprKind::Register { name }) => Some((name.clone(), *value as i64)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn bitwidth(bits: u32) -> BitWidth {
    match bits {
        8 => BitWidth::W8,
        16 => BitWidth::W16,
        32 => BitWidth::W32,
        _ => BitWidth::W64,
    }
}

struct Transform {
    stack: Vec<ComposedWrite>,
    ctx: Vec<ComposedWrite>,
    vsp_delta: i32,
    skipped: usize,
}

/// Compose the WHOLE handler sequence to one net effect, threading native
/// register + flag + memory state across every handler (so a later handler
/// reading `r10`/`r15`/… sees the earlier handler's value, not a fresh input).
fn compose_sequence(pe: &PeImage, img: &Img, seq: &[u32]) -> Transform {
    let mut regs: BTreeMap<Gpr, Expr> =
        Gpr::ALL.iter().map(|&g| (g, Expr::register(BitWidth::W64, &g.input_name()))).collect();
    let mut flags: BTreeMap<Flag, Expr> = BTreeMap::new();
    let mut mem: Vec<(Expr, Expr, u32)> = Vec::new();

    for &rva in seq {
        let mut limits = DirectJumpTraceLimits::default();
        limits.follow_conditional_fallthrough = true;
        limits.max_conditional_continuations = 256;
        let Ok(trace) = trace_direct_jump_fragments(pe, Rva(rva), limits) else { continue };
        for ins in trace.instructions().take(4000) {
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
    }

    let rsp = regs[&Gpr::ALL.iter().find(|g| g.input_name() == "rsp_in").copied().unwrap()].simplify();
    let vsp_delta = const_delta(&rsp, "rsp_in").unwrap_or(0) as i32;

    // Net writes, last-write-wins per (address, width); keep the address Expr.
    let mut final_writes: BTreeMap<(String, u32), (Expr, Expr)> = BTreeMap::new();
    for (a, v, w) in &mem {
        final_writes.insert((pp(a), *w), (a.clone(), v.clone()));
    }
    let (mut stack, mut ctx, mut skipped) = (Vec::new(), Vec::new(), 0usize);
    for ((_, w), (addr, val)) in &final_writes {
        // A value that references a native input register but reads no VM
        // stack/context memory is the VM prologue snapshotting that register into
        // its frame — redundant, since the exit frame restores registers. Drop it.
        if !has_load(val) && references_native_reg(val) {
            continue;
        }
        let cw = |off| ComposedWrite { offset: off, width: bitwidth(*w), value: val.clone() };
        match split_base_disp(&addr.clone().simplify()) {
            Some((base, off)) if base == "rsp_in" => stack.push(cw(off)),
            Some((base, off)) if base == "rbp_in" => ctx.push(cw(off)),
            _ => skipped += 1,
        }
    }
    Transform { stack, ctx, vsp_delta, skipped }
}

fn has_load(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Load { .. } => true,
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
        ExprKind::Unary { value, .. } | ExprKind::Extract { value, .. } | ExprKind::Resize { value, .. } => has_load(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            has_load(left) || has_load(right)
        }
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(has_load),
    }
}

/// Does the expression read a native input register other than the VM's VSP/ctx?
fn references_native_reg(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Register { name } => name.ends_with("_in") && name != "rsp_in" && name != "rbp_in",
        ExprKind::Const { .. } => false,
        ExprKind::Load { address } => references_native_reg(address),
        ExprKind::Unary { value, .. } | ExprKind::Extract { value, .. } | ExprKind::Resize { value, .. } => references_native_reg(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            references_native_reg(left) || references_native_reg(right)
        }
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(references_native_reg),
    }
}

fn const_delta(e: &Expr, reg: &str) -> Option<i64> {
    match &e.kind {
        ExprKind::Register { name } if name == reg => Some(0),
        ExprKind::Binary { op, left, right } if format!("{op:?}") == "Add" => {
            if let (ExprKind::Register { name }, ExprKind::Const { value }) = (&left.kind, &right.kind)
                && name == reg
            {
                return Some(*value as i64);
            }
            None
        }
        _ => None,
    }
}

fn frame() -> Vec<NativeFrameSource> {
    let mut cells = vec![
        NativeFrameSource::Register { register: X64NativeRegister::Rdx },
        NativeFrameSource::Register { register: X64NativeRegister::Rcx },
    ];
    cells.extend(X64NativeRegister::ALL[1..].iter().map(|r| NativeFrameSource::Register { register: *r }));
    cells.push(NativeFrameSource::Rflags);
    cells
}

fn exit_report(exit_handler: Va) -> BTreeMap<Va, VmExitReport> {
    let report = VmExitReport {
        schema_version: 2,
        entry: Rva(0x1000),
        status: RecoveryStatus::Recovered,
        stack_switch: None,
        restored_registers: Vec::new(),
        restore_slots: X64NativeRegister::ALL
            .into_iter()
            .enumerate()
            .map(|(i, register)| VmExitRestoreSlot { register, stack_offset: u32::try_from(i).unwrap() * 8, pop: Rva(0x1001) })
            .collect(),
        flags_restore: Some(Rva(0x1010)),
        flags_stack_offset: Some(120),
        native_return: Some(Rva(0x1011)),
        return_stack_offset: Some(128),
        frame_size: Some(136),
        confidence: 100,
        evidence: Vec::new(),
        diagnostics: Vec::new(),
    };
    BTreeMap::from([(exit_handler, report)])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: vm_devirt <img> <ctxNNN.seq.txt>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let img = Img { data: &bytes, base: pe.optional.image_base };

    let seq: Vec<u32> = std::fs::read_to_string(&args[2])
        .unwrap()
        .lines()
        .filter_map(|l| u32::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    println!("sequence: {} dispatches", seq.len());

    // Whole-function composition across EVERY handler incl. the VM-leave, so the
    // epilogue unwinds the stack back to the entry frame (a clean return).
    let body = &seq[..];
    let t = compose_sequence(&pe, &img, body);
    println!(
        "composed whole function ({} dispatches): {} stack writes, {} context writes, {} skipped (non rsp/rbp), vsp_delta={}",
        body.len(),
        t.stack.len(),
        t.ctx.len(),
        t.skipped,
        t.vsp_delta,
    );

    // Diagnostic: which stored values leak a native input register (not rsp/rbp)?
    let regname = |n: &str| n.ends_with("_in") && n != "rsp_in" && n != "rbp_in";
    let mut leaks: Vec<String> = Vec::new();
    for w in t.stack.iter().chain(t.ctx.iter()) {
        let s = pp(&w.value);
        for reg in ["r10_in", "r11_in", "r12_in", "r13_in", "r14_in", "r15_in", "r8_in", "r9_in", "rax_in", "rbx_in", "rcx_in", "rdx_in", "rsi_in", "rdi_in"] {
            if regname(reg) && s.contains(reg) && leaks.len() < 6 {
                leaks.push(format!("[off {:+}] = {}", w.offset, if s.len() > 160 { &s[..160] } else { &s }));
                break;
            }
        }
    }
    if !leaks.is_empty() {
        println!("native-register leaks ({}):", leaks.len());
        for l in &leaks {
            println!("  {l}");
        }
    }

    let exit_handler = Va(u64::from(seq[seq.len() - 2]));
    let st = |vip: u64| RelativeDispatchState { vip: Va(vip), rolling_key: 0, handler: exit_handler };
    let instructions = vec![DecodedVmInstruction {
        state_before: st(0),
        encoded_bytes: Vec::new(),
        semantic: VmHandlerSemantic::StackAdjust,
        semantic_metadata: Some(VmSemanticMetadata::ComposedTransform(ComposedTransformMetadata {
            stack_writes: t.stack.clone(),
            context_writes: t.ctx.clone(),
            vsp_delta: t.vsp_delta,
        })),
        input_width: None,
        operation_width: Some(BitWidth::W64),
        resize: None,
        operand: None,
        vsp_delta: Some(t.vsp_delta),
        flags_effect: EffectKnowledge::Preserved,
        confidence: 80,
        state_after: st(1),
    }];

    let entry = Va(0);
    let block = VmBasicBlock {
        start: RelativeDispatchState { vip: Va(0), rolling_key: 0, handler: exit_handler },
        address: Some(Va(u64::from(seq[0]))),
        instructions,
        exit: BlockExit::VmExit,
        boundary_handler: None,
        native_call: None,
        vm_exit: None,
    };
    let cfg = VmCfg {
        entry,
        blocks: BTreeMap::from([(entry, block)]),
        edges: Vec::new(),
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
    let exits = exit_report(exit_handler);
    let calls: BTreeMap<Va, NativeCallSelectorOutcome> = BTreeMap::new();
    let input = DecodedCfgInput {
        cfg: &cfg,
        frame: &frame,
        top_offset: 0,
        image_base: pe.optional.image_base.0,
        exits: &exits,
        native_calls: &calls,
        memory: None,
        limits: SymbolicExecutionLimits::default(),
        target_limits: VmCfgLimits::default(),
        max_expanded_blocks: 256,
    };
    match lift_decoded_cfg(&input, CodeAddress(pe.optional.image_base.0)) {
        Ok(lifted) => println!(
            "\nLIFT OK: {} bytes native, {} blocks, {} exit paths, {} loops, {} conditional branches",
            lifted.replacement.compiled.bytes.len(),
            lifted.blocks.len(),
            lifted.exit_paths,
            lifted.loops,
            lifted.conditional_branches
        ),
        Err(e) => println!("\nLIFT FAILED: {e:?}"),
    }
}
