//! Self-VM DEVIRTUALIZER / de-mutator by net-transform synthesis. Each handler is
//! a heavily-mutated native body, but its OBSERVABLE semantics is the net
//! (before-stack -> after-stack) transform. We detonate, snapshot the VM operand
//! stack at every `jmp rbx` dispatch, and for each handler SYNTHESIZE that net
//! transform from the concrete runtime I/O over the self-VM's own grammar
//! (copy / copy+const / ~a / a OP b / a OP const). A form that reproduces every
//! observed instance at width>=32 is the opcode's de-mutated semantics -- mutation
//! is factored out because we fit WHAT the handler computes, not its mutated body.
//! usage: selfvm_synth <image> <dispatch_va_hex> [max_steps] [canon_map.txt]
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const WIN_LO: i64 = -0x28;
const WIN_QWORDS: usize = 28;
// Operand/result slots searched, relative to the respective VSP, at 2-byte
// granularity to catch VMProtect's sub-word operand packing.
const SLOT_LO: i64 = -0x20;
const SLOT_HI: i64 = 0x30;

fn reg_by_name(n: &str) -> Register {
    match n.trim().to_ascii_uppercase().as_str() {
        "RAX" => Register::RAX, "RCX" => Register::RCX, "RDX" => Register::RDX, "RBX" => Register::RBX,
        "RSP" => Register::RSP, "RBP" => Register::RBP, "RSI" => Register::RSI, "RDI" => Register::RDI,
        "R8" => Register::R8, "R9" => Register::R9, "R10" => Register::R10, "R11" => Register::R11,
        "R12" => Register::R12, "R13" => Register::R13, "R14" => Register::R14, "R15" => Register::R15,
        other => panic!("unknown register {other}"),
    }
}

struct Snap { handler: u64, vsp: u64, vip: u64, window: Vec<u64> }
/// An external call the self-VM made: position in the dispatch stream, the target
/// (an import stub / system address), and the VIP when it happened.
struct ExtCall { after_dispatch: usize, to: u64, vip: u64 }
struct Trace {
    dispatch: u64, vsp_reg: Register, vip_reg: Register,
    img_lo: u64, img_hi: u64,
    snaps: Rc<RefCell<Vec<Snap>>>,
    calls: Rc<RefCell<Vec<ExtCall>>>,
}
impl Hook for Trace {
    fn interest(&self) -> Interest { Interest { flow_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, m: &mut Memory) -> HookAction {
        if ev.from == self.dispatch {
            let vsp = cpu.reg(self.vsp_reg).unwrap_or(0);
            let vip = cpu.reg(self.vip_reg).unwrap_or(0);
            let mut window = Vec::with_capacity(WIN_QWORDS);
            for k in 0..WIN_QWORDS {
                let addr = vsp.wrapping_add((WIN_LO + 8 * k as i64) as u64);
                let mut b = [0u8; 8];
                window.push(if m.read(addr, &mut b).is_ok() { u64::from_le_bytes(b) } else { 0 });
            }
            self.snaps.borrow_mut().push(Snap { handler: ev.to, vsp, vip, window });
        }
        // Record a transfer OUT of the main image (an import stub / native call):
        // the self-VM's external behaviour, resolved to API names post-run.
        if matches!(ev.kind, FlowKind::Call | FlowKind::Jmp)
            && (ev.from >= self.img_lo && ev.from < self.img_hi)
            && (ev.to < self.img_lo || ev.to >= self.img_hi)
        {
            let vip = cpu.reg(self.vip_reg).unwrap_or(0);
            let after_dispatch = self.snaps.borrow().len();
            self.calls.borrow_mut().push(ExtCall { after_dispatch, to: ev.to, vip });
        }
        HookAction::Continue
    }
}

/// Read a width-sized value at `rel` bytes from `base_vsp` out of a snapshot
/// window. 2-byte granular: assemble from the covering qword(s).
fn read(s: &Snap, base_vsp: u64, rel: i64, w: u32) -> Option<u64> {
    let addr = base_vsp.wrapping_add(rel as u64);
    let lo = s.vsp.wrapping_add(WIN_LO as u64);
    let off = addr.wrapping_sub(lo) as i64;
    if off < 0 { return None; }
    let bytes = (w / 8) as i64;
    if off + bytes > (WIN_QWORDS as i64) * 8 { return None; }
    let mut val = 0u64;
    for i in 0..bytes {
        let bo = off + i;
        let q = s.window.get((bo / 8) as usize).copied()?;
        let byte = (q >> ((bo % 8) * 8)) & 0xff;
        val |= byte << (i * 8);
    }
    Some(val)
}

fn mask(w: u32, v: u64) -> u64 { if w >= 64 { v } else { v & ((1u64 << w) - 1) } }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op { Add, Sub, Nand, And, Or, Xor, Shl, Shr }
const OPS: [Op; 8] = [Op::Add, Op::Sub, Op::Nand, Op::And, Op::Or, Op::Xor, Op::Shl, Op::Shr];
fn apply(op: Op, a: u64, b: u64, w: u32) -> u64 {
    let sh = (b & u64::from(w - 1)) as u32;
    mask(w, match op {
        Op::Add => a.wrapping_add(b), Op::Sub => a.wrapping_sub(b),
        Op::Nand => !a | !b, Op::And => a & b, Op::Or => a | b, Op::Xor => a ^ b,
        Op::Shl => mask(w, a).wrapping_shl(sh), Op::Shr => mask(w, a).wrapping_shr(sh),
    })
}

/// Synthesized explanation of one output slot's value, over all instances.
#[derive(Clone)]
enum Form {
    Const(u64),
    Copy { a: i64 },
    AddConst { a: i64, k: u64 },
    Not { a: i64 },
    Bin { op: Op, a: i64, b: i64 },
    BinConst { op: Op, a: i64, k: u64 },
    Imm, // not a function of the input stack (decoded from bytecode)
}
impl Form {
    fn show(&self, w: u32) -> String {
        let s = |o: i64| if o == 0 { "tos".into() } else { format!("s[{o:+#x}]") };
        match self {
            Form::Const(k) => format!("{k:#x}"),
            Form::Copy { a } => s(*a),
            Form::AddConst { a, k } => format!("{}+{:#x}", s(*a), k),
            Form::Not { a } => format!("~{}", s(*a)),
            Form::Bin { op, a, b } => format!("{} {op:?} {}", s(*a), s(*b)),
            Form::BinConst { op, a, k } => format!("{} {op:?} {:#x}", s(*a), k),
            Form::Imm => format!("IMM.w{w}"),
        }
    }
}

/// Synthesize the simplest form explaining `outs` (output value per instance) as a
/// function of per-instance input readers. Requires a fit on EVERY instance.
fn synth(
    insts: &[(usize, usize)], snaps: &[Snap], ro: i64, w: u32,
) -> Option<Form> {
    let out: Vec<u64> = insts.iter()
        .filter_map(|&(_, j)| read(&snaps[j], snaps[j].vsp, ro, w))
        .map(|v| mask(w, v)).collect();
    if out.len() != insts.len() { return None; }
    let rd = |islot: i64, inst: usize| -> Option<u64> {
        let (i, _) = insts[inst];
        read(&snaps[i], snaps[i].vsp, islot, w)
    };
    let slots: Vec<i64> = (SLOT_LO..=SLOT_HI).step_by(2).collect();
    // 0. constant
    if out.iter().all(|&v| v == out[0]) { return Some(Form::Const(out[0])); }
    // 1. copy / add-const / not  (unary over one slot)
    for &a in &slots {
        let ina: Option<Vec<u64>> = (0..insts.len()).map(|t| rd(a, t)).collect();
        let Some(ina) = ina else { continue };
        if (0..out.len()).all(|t| ina[t] == out[t]) { return Some(Form::Copy { a }); }
        if (0..out.len()).all(|t| mask(w, !ina[t]) == out[t]) { return Some(Form::Not { a }); }
        let k = out[0].wrapping_sub(ina[0]);
        if (0..out.len()).all(|t| mask(w, ina[t].wrapping_add(k)) == out[t]) {
            if k == 0 { return Some(Form::Copy { a }); }
            return Some(Form::AddConst { a, k });
        }
    }
    // 2. binary over two distinct slots
    for &op in &OPS {
        for &a in &slots {
            for &b in &slots {
                if a == b { continue; }
                let mut ok = true;
                for t in 0..insts.len() {
                    let (Some(av), Some(bv)) = (rd(a, t), rd(b, t)) else { ok = false; break };
                    if apply(op, av, bv, w) != out[t] { ok = false; break; }
                }
                if ok { return Some(Form::Bin { op, a, b }); }
            }
        }
    }
    // 3. binary with a constant second operand (a OP imm)
    for &op in &[Op::Add, Op::Sub, Op::And, Op::Or, Op::Xor, Op::Shl, Op::Shr] {
        for &a in &slots {
            let ina: Option<Vec<u64>> = (0..insts.len()).map(|t| rd(a, t)).collect();
            let Some(ina) = ina else { continue };
            // derive k from the first instance, then require it to hold for all.
            for kcand in candidate_consts(op, ina[0], out[0], w) {
                if (0..out.len()).all(|t| apply(op, ina[t], kcand, w) == out[t]) {
                    return Some(Form::BinConst { op, a, k: kcand });
                }
            }
        }
    }
    None
}

/// Candidate constants k such that `a OP k == out` for the sampled pair.
fn candidate_consts(op: Op, a: u64, out: u64, w: u32) -> Vec<u64> {
    match op {
        Op::Add => vec![out.wrapping_sub(a)],
        Op::Sub => vec![a.wrapping_sub(out)],
        Op::Xor => vec![mask(w, a ^ out)],
        Op::Or | Op::And => vec![out],
        Op::Shl | Op::Shr => (0..u64::from(w)).collect(),
        _ => vec![],
    }
}

/// Authoritative opcode: the UNIQUE binary op that, with two distinct stack
/// slots, reproduces a whole-value result on EVERY instance at width>=32. This is
/// the interpreter's rigorous method (not lane synthesis), so it is trustworthy;
/// ambiguous or no-fit returns None. Coarse qword grid (whole-value ops land on
/// 8-byte slots). Returns (op, a_slot, b_slot, res_slot, width).
fn rigorous_op(insts: &[(usize, usize)], snaps: &[Snap]) -> Option<(Op, i64, i64, i64, u32)> {
    let offs: Vec<i64> = (-0x18..=0x28).step_by(8).collect();
    for &w in &[64u32, 32] {
        let mut found: Option<(Op, i64, i64, i64)> = None;
        let mut ops_seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for &op in &OPS {
            for &a in &offs { for &b in &offs {
                if a == b { continue; }
                for &ro in &offs {
                    let ok = insts.iter().all(|&(i, j)| {
                        match (read(&snaps[i], snaps[i].vsp, a, w),
                               read(&snaps[i], snaps[i].vsp, b, w),
                               read(&snaps[j], snaps[j].vsp, ro, w)) {
                            (Some(av), Some(bv), Some(res)) => apply(op, av, bv, w) == mask(w, res),
                            _ => false,
                        }
                    });
                    if ok {
                        ops_seen.insert(opname(op));
                        if found.is_none() { found = Some((op, a, b, ro)); }
                    }
                }
            }}
        }
        // Require a UNIQUE operation (ignoring And/Or coincidences alongside a real
        // arithmetic/shift op would be unsafe, so demand exactly one op fits).
        if ops_seen.len() == 1 {
            if let Some((op, a, b, ro)) = found { return Some((op, a, b, ro, w)); }
        }
    }
    None
}

/// Authoritative const-op: a unique (op, slot, nonzero const) with
/// `a OP k == res` on every instance at width>=32, excluding the copy case.
/// Catches shift/and/or/xor/add/sub by an immediate. Returns (op, a, k, res, w).
fn rigorous_const(insts: &[(usize, usize)], snaps: &[Snap]) -> Option<(Op, i64, u64, i64, u32)> {
    let offs: Vec<i64> = (-0x18..=0x28).step_by(8).collect();
    for &w in &[64u32, 32] {
        let mut found: Option<(Op, i64, u64, i64)> = None;
        let mut ops_seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for &op in &[Op::Shl, Op::Shr, Op::And, Op::Or, Op::Xor, Op::Add, Op::Sub] {
            for &a in &offs { for &ro in &offs {
                let Some((i0, j0)) = insts.first().copied() else { continue };
                let (Some(a0), Some(r0)) =
                    (read(&snaps[i0], snaps[i0].vsp, a, w), read(&snaps[j0], snaps[j0].vsp, ro, w))
                    else { continue };
                for k in candidate_consts(op, a0, mask(w, r0), w) {
                    if k == 0 { continue; }
                    if matches!(op, Op::Shl | Op::Shr) && u64::from(w) <= k { continue; }
                    let mut ok = true; let mut copy = true;
                    for &(i, j) in insts {
                        let (Some(av), Some(res)) =
                            (read(&snaps[i], snaps[i].vsp, a, w), read(&snaps[j], snaps[j].vsp, ro, w))
                            else { ok = false; break };
                        if apply(op, av, k, w) != mask(w, res) { ok = false; break; }
                        if mask(w, av) != mask(w, res) { copy = false; }
                    }
                    if ok && !copy {
                        ops_seen.insert(opname(op));
                        if found.is_none() { found = Some((op, a, k, ro)); }
                    }
                }
            }}
        }
        if ops_seen.len() == 1 {
            if let Some((op, a, k, ro)) = found { return Some((op, a, k, ro, w)); }
        }
    }
    None
}

/// Authoritative NOT: a unique slot `a` with `~a == res` on every instance at
/// width>=32 (and not merely a copy). Returns (a_slot, res_slot, width).
fn unary_not(insts: &[(usize, usize)], snaps: &[Snap]) -> Option<(i64, i64, u32)> {
    let offs: Vec<i64> = (-0x18..=0x28).step_by(8).collect();
    for &w in &[64u32, 32] {
        for &a in &offs { for &ro in &offs {
            let mut not_ok = true; let mut copy = true;
            for &(i, j) in insts {
                let (Some(av), Some(res)) =
                    (read(&snaps[i], snaps[i].vsp, a, w), read(&snaps[j], snaps[j].vsp, ro, w))
                    else { not_ok = false; break };
                if mask(w, !av) != mask(w, res) { not_ok = false; break; }
                if mask(w, av) != mask(w, res) { copy = false; }
            }
            if not_ok && !copy { return Some((a, ro, w)); }
        }}
    }
    None
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch va");
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let canon = a.get(4).cloned();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

    let mut sig_of: BTreeMap<u64, String> = BTreeMap::new();
    if let Some(p) = &canon {
        if let Ok(txt) = std::fs::read_to_string(p) {
            for line in txt.lines() {
                let Some(rest) = line.strip_prefix("H ") else { continue };
                if let Some(rva) = rest.split_whitespace().next()
                    .and_then(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
                {
                    sig_of.insert(rva, line.split("sig=").nth(1).unwrap_or("").to_string());
                }
            }
        }
    }

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let snaps_rc = Rc::new(RefCell::new(Vec::new()));
    // 3.11 self-VM: VSP=R9, VIP=RSI. Other instances (e.g. VMProtect 3.12's main
    // VM: VSP=RSI, VIP=R9) override via SELFVM_VSP / SELFVM_VIP.
    let vsp_reg = std::env::var("SELFVM_VSP").map(|s| reg_by_name(&s)).unwrap_or(Register::R9);
    let vip_reg = std::env::var("SELFVM_VIP").map(|s| reg_by_name(&s)).unwrap_or(Register::RSI);
    eprintln!("selfvm_synth: dispatch={dispatch:#x} vsp={vsp_reg:?} vip={vip_reg:?}");
    let img_lo = base;
    let img_hi = base + u64::from(pe.optional.size_of_image);
    let calls_rc = Rc::new(RefCell::new(Vec::new()));
    let hook = Trace {
        dispatch, vsp_reg, vip_reg, img_lo, img_hi,
        snaps: Rc::clone(&snaps_rc), calls: Rc::clone(&calls_rc),
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    let snaps = snaps_rc.borrow();
    println!("stop={:?} steps={} dispatches={}", r.stop, r.steps, snaps.len());

    // Import / API recovery: resolve each external transfer to module!symbol via
    // the detonation's observed import stubs, then report the self-VM's external
    // behaviour (distinct APIs + first calls in order).
    report_imports(&r.observed.imports, &calls_rc.borrow());

    // consecutive (handler run i -> observed at i+1) pairs per handler.
    let mut evs: BTreeMap<u64, Vec<(usize, usize)>> = BTreeMap::new();
    for i in 0..snaps.len().saturating_sub(1) {
        evs.entry(snaps[i].handler).or_default().push((i, i + 1));
    }

    // For each handler, find the output slots that CHANGE consistently and
    // synthesize each. An output slot is one whose post value is not already the
    // same slot's pre value on at least one instance (i.e. the handler writes it).
    let out_slots: Vec<i64> = (SLOT_LO..=SLOT_HI).step_by(2).collect();
    let mut explained = 0usize;
    let mut partial = 0usize;
    let mut handler_sem: Vec<(u64, usize, String, String)> = Vec::new();
    let mut models: BTreeMap<u64, OpModel> = BTreeMap::new();
    for (h, insts) in &evs {
        let rva = h.wrapping_sub(base);
        let fam = sig_of.get(&rva).map(|s| s.as_str()).unwrap_or("<?>");
        let n = insts.len();
        // candidate written slots: those whose post != aligned-pre on some instance.
        let mut writes: Vec<i64> = Vec::new();
        for &ro in &out_slots {
            let mut changed = false;
            for &(i, j) in insts {
                let post = read(&snaps[j], snaps[j].vsp, ro, 64);
                let pre_same_abs = read(&snaps[i], snaps[j].vsp, ro, 64);
                if post != pre_same_abs { changed = true; break; }
            }
            if changed { writes.push(ro); }
        }
        // synthesize each written slot at the widest width that fits.
        let mut forms: Vec<(i64, Form, u32)> = Vec::new();
        for &ro in &writes {
            let mut got: Option<(Form, u32)> = None;
            for &w in &[64u32, 32, 16] {
                if let Some(f) = synth(insts, &snaps, ro, w) {
                    let imm = matches!(f, Form::Imm);
                    if !imm { got = Some((f, w)); break; }
                    if got.is_none() { got = Some((f, w)); }
                }
            }
            if let Some((f, w)) = got { forms.push((ro, f, w)); }
            else { forms.push((ro, Form::Imm, 16)); }
        }
        let detail: Vec<String> = forms.iter()
            .filter(|(_, f, _)| interesting(f))
            .map(|(ro, f, w)| format!("@{ro:+#x}={}", f.show(*w))).collect();
        // dominant stack delta.
        let mut dv: BTreeMap<i64, usize> = BTreeMap::new();
        for &(i, j) in insts { *dv.entry(snaps[j].vsp.wrapping_sub(snaps[i].vsp) as i64).or_default() += 1; }
        let dvsp = dv.iter().max_by_key(|(_, c)| **c).map(|(d, _)| *d).unwrap_or(0);

        // AUTHORITATIVE opcode via the rigorous whole-value method; fall back to
        // lane synthesis + stack delta only for the labels it cannot settle.
        let (opcode, prim) = if let Some((op, a, b, res, w)) = rigorous_op(insts, &snaps) {
            (opname(op).to_string(), Some(PrimForm::Bin { op, a, b, res, w }))
        } else if let Some((a, res, w)) = unary_not(insts, &snaps) {
            ("NOT".to_string(), Some(PrimForm::Not { a, res, w }))
        } else if let Some((op, a, k, res, w)) = rigorous_const(insts, &snaps) {
            (format!("{}.imm", opname(op)), Some(PrimForm::BinConst { op, a, k, res, w }))
        } else if let Some((label, prim)) = lane_compose(&forms, insts, &snaps) {
            // The rigorous whole-value grid missed it, but the per-lane forms
            // reassemble into one wider bitwise op (sound lane composition).
            (label, Some(prim))
        } else {
            // no clean whole-value op: push (grew the stack with a decoded value),
            // vm-exit/ctx-restore, or a composed/control handler.
            let lane = classify(&forms).0;
            let label = if dvsp < 0 { "PUSH.imm" }
                else if dvsp >= 112 { "vmexit/ctx" }
                else if lane == "stack/ctrl" || lane == "PUSH.imm" { "ctrl/load" }
                else { "composed" };
            (label.to_string(), None)
        };
        if prim.is_some() { explained += 1; } else { partial += 1; }
        models.insert(*h, OpModel { class: opcode.clone(), dvsp, prim });
        handler_sem.push((rva, n, opcode, detail.join(" ; ")));
    }

    emit_program(&snaps, &models, base);

    handler_sem.sort_by(|a, b| b.1.cmp(&a.1));
    println!("\n=== DEVIRTUALIZED self-VM opcodes (synthesized from runtime I/O, de-mutated) ===");
    let mut histo: BTreeMap<String, usize> = BTreeMap::new();
    for (rva, n, opcode, detail) in &handler_sem {
        *histo.entry(opcode.clone()).or_default() += 1;
        if *n >= 7 {
            let d = detail.chars().take(96).collect::<String>();
            println!("  {rva:#09x} n={n:<4} {opcode:<14} {d}");
        }
    }
    println!("\nopcode histogram (all 131 handler copies -> op classes):");
    let mut hv: Vec<_> = histo.iter().collect();
    hv.sort_by(|a, b| b.1.cmp(a.1));
    for (op, c) in hv { println!("  {op:<16} {c}"); }
    println!(
        "\nhandlers whose net transform is fully a stack-function (demutated): {explained}; \
         push/imm-bearing: {partial}; total {}",
        evs.len()
    );
}

#[derive(Clone)]
enum PrimForm {
    Bin { op: Op, a: i64, b: i64, res: i64, w: u32 },
    BinConst { op: Op, a: i64, k: u64, res: i64, w: u32 },
    Not { a: i64, res: i64, w: u32 },
}
impl PrimForm {
    fn width(&self) -> u32 {
        match self { PrimForm::Bin { w, .. } | PrimForm::BinConst { w, .. } | PrimForm::Not { w, .. } => *w }
    }
    fn res(&self) -> i64 {
        match self { PrimForm::Bin { res, .. } | PrimForm::BinConst { res, .. } | PrimForm::Not { res, .. } => *res }
    }
}
#[derive(Clone)]
struct OpModel { class: String, dvsp: i64, prim: Option<PrimForm> }

/// Replay the dispatch sequence over an SSA-named VM stack and print a readable
/// de-mutated program for the first bounded VM-function segment. Each value cell
/// is named the first time it is defined; operands reference the name living at
/// their stack address, so the listing shows real data flow.
fn emit_program(snaps: &[Snap], models: &BTreeMap<u64, OpModel>, base: u64) {
    // segment at VIP discontinuities (a new bytecode range = a new VM function).
    let mut start = 0usize;
    for i in 1..snaps.len() {
        if snaps[i].vip.abs_diff(snaps[i - 1].vip) > 0x4000 { start = i; break; }
    }
    println!("\n=== DEVIRTUALIZED / DE-MUTATED PROGRAM (VM ops; fetch micro-op folded) ===");
    let mut names: BTreeMap<u64, String> = BTreeMap::new();
    let mut ctr = 0u32;
    let mut fresh = |v: &mut BTreeMap<u64, String>, addr: u64, c: &mut u32| -> String {
        let n = format!("v{c}"); *c += 1; v.insert(addr, n.clone()); n
    };
    let nameat = |v: &BTreeMap<u64, String>, addr: u64| -> String {
        v.get(&addr).cloned().unwrap_or_else(|| format!("in[{:#06x}]", addr & 0xffff))
    };
    let mut emitted = 0usize;
    let mut folded = 0usize;
    for idx in start..snaps.len().saturating_sub(1) {
        let s = &snaps[idx];
        let n = &snaps[idx + 1];
        if n.vip.abs_diff(s.vip) > 0x4000 { println!("  ---- function boundary ----"); }
        let Some(m) = models.get(&s.handler) else { continue };
        // fold the VM's fetch/dispatch micro-op (no data effect) for readability.
        if m.prim.is_none() && m.class == "ctrl/load" { folded += 1; continue; }
        let rva = s.handler.wrapping_sub(base);
        let tag = format!("; {:#08x} {}", rva, m.class);
        if let Some(p) = &m.prim {
            let concrete = read(n, n.vsp, p.res(), p.width()).unwrap_or(0);
            let dst = fresh(&mut names, n.vsp.wrapping_add(p.res() as u64), &mut ctr);
            let rhs = match p {
                PrimForm::Bin { op, a, b, .. } => format!(
                    "{}({}, {})", opname(*op),
                    nameat(&names, s.vsp.wrapping_add(*a as u64)),
                    nameat(&names, s.vsp.wrapping_add(*b as u64))),
                PrimForm::BinConst { op, a, k, .. } => format!(
                    "{}({}, {:#x})", opname(*op), nameat(&names, s.vsp.wrapping_add(*a as u64)), k),
                PrimForm::Not { a, .. } => format!(
                    "NOT({})", nameat(&names, s.vsp.wrapping_add(*a as u64))),
            };
            println!("  {dst} = {rhs:<28}  = {concrete:#018x}   {tag}");
        } else if m.dvsp < 0 {
            // a push: the decoded immediate now sits at the new top of stack.
            let w = ((-m.dvsp).min(8) * 8) as u32;
            let val = read(n, n.vsp, 0, w).unwrap_or(0);
            let dst = fresh(&mut names, n.vsp, &mut ctr);
            println!("  {dst} = push.w{w:<3} {val:#018x}            {tag}");
        } else if m.dvsp >= 112 {
            println!("  vmexit / ctx-restore (dvsp +{})               {tag}", m.dvsp);
        } else {
            println!("  ({} dvsp{:+})                                {tag}", m.class, m.dvsp);
        }
        emitted += 1;
        let cap = std::env::var("SYNTH_EMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(70usize);
        if emitted >= cap { println!("  ... (truncated)"); break; }
    }
    println!("  [{folded} fetch/dispatch micro-ops folded]");
}

/// Reassemble a handler's per-16-bit lanes into ONE whole-value op and VERIFY it
/// against the concrete I/O at width 64/32. The per-lane `forms` only HINT the op
/// and the base operand/result offsets (at 2-byte granularity the coarse
/// `rigorous_op` grid misses); the proof is the width>=32 fit on every instance,
/// so even SHL/SHR/ADD/SUB -- unsound to compose from independent lanes -- are
/// admitted only when the composed whole-value op actually reproduces the result.
/// Returns a whole-value `PrimForm` + label (e.g. `SHL.w64`, `XOR.w64`).
fn lane_compose(
    forms: &[(i64, Form, u32)], insts: &[(usize, usize)], snaps: &[Snap],
) -> Option<(String, PrimForm)> {
    // Candidate (op?, a, b?, res) hints from the interesting lanes. Each lane
    // already carries its own absolute operand/result offsets, so the lane whose
    // operands are the whole-value base verifies directly at width 64/32 -- no
    // rebasing (which mis-aligned when a non-interesting low slot existed).
    let mut cands: Vec<(Option<Op>, i64, Option<i64>, i64)> = Vec::new();
    for (ro, f, _) in forms {
        match f {
            Form::Bin { op, a, b } => cands.push((Some(*op), *a, Some(*b), *ro)),
            Form::Not { a } => cands.push((None, *a, None, *ro)),
            Form::BinConst { op: Op::Xor, a, k }
                if *k == u64::MAX || *k == 0xffff || *k == 0xffff_ffff =>
                cands.push((None, *a, None, *ro)),
            _ => {}
        }
    }
    cands.sort_by_key(|(_, _, _, res)| *res); // lowest lane (true base) first
    let verify_bin = |op: Op, a: i64, b: i64, res: i64, w: u32| -> bool {
        insts.iter().all(|&(i, j)| match (
            read(&snaps[i], snaps[i].vsp, a, w),
            read(&snaps[i], snaps[i].vsp, b, w),
            read(&snaps[j], snaps[j].vsp, res, w),
        ) {
            (Some(av), Some(bv), Some(r)) => apply(op, av, bv, w) == mask(w, r),
            _ => false,
        }) && !insts.iter().all(|&(i, j)| // reject pure copy
            read(&snaps[i], snaps[i].vsp, a, w) == read(&snaps[j], snaps[j].vsp, res, w))
    };
    let verify_not = |a: i64, res: i64, w: u32| -> bool {
        insts.iter().all(|&(i, j)| match (
            read(&snaps[i], snaps[i].vsp, a, w), read(&snaps[j], snaps[j].vsp, res, w),
        ) { (Some(av), Some(r)) => mask(w, !av) == mask(w, r), _ => false })
    };
    for &w in &[64u32, 32] {
        for &(op, a, b, res) in &cands {
            match (op, b) {
                (Some(op), Some(b)) => {
                    if verify_bin(op, a, b, res, w) {
                        return Some((format!("{}.w{w}", opname(op)),
                            PrimForm::Bin { op, a, b, res, w }));
                    }
                }
                (None, None) => {
                    if verify_not(a, res, w) {
                        return Some((format!("NOT.w{w}"), PrimForm::Not { a, res, w }));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Is this lane form a meaningful computation (not a flag word, zero, or pure
/// pass-through copy of the stack)?
fn interesting(f: &Form) -> bool {
    match f {
        Form::Const(_) | Form::Copy { .. } | Form::Imm => false,
        Form::AddConst { k, .. } => *k != 0,
        _ => true,
    }
}

/// Collapse a handler's synthesized lanes to one opcode class. The self-VM works
/// in 16-bit lanes, so a 64-bit op appears as several lane-ops; we name the
/// dominant genuine ALU operation, treating `x ^ all-ones` / `~x` as NOT (the
/// NAND primitive) and copies/consts/IMM as stack/flag bookkeeping.
fn classify(forms: &[(i64, Form, u32)]) -> (String, bool) {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut has_imm = false;
    for (_, f, w) in forms {
        match f {
            Form::Not { .. } => *counts.entry("NOT").or_default() += 1,
            Form::Bin { op, .. } => *counts.entry(opname(*op)).or_default() += 1,
            Form::BinConst { op, k, .. } => {
                let allones = *k == if *w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                if matches!(op, Op::Xor) && allones {
                    *counts.entry("NOT").or_default() += 1;
                } else if !matches!(op, Op::Add | Op::Sub) || *k != 0 {
                    *counts.entry(opname(*op)).or_default() += 1;
                }
            }
            Form::Imm => has_imm = true,
            _ => {}
        }
    }
    if counts.is_empty() {
        // only copies / consts / IMM: a push (new value) or a stack shuffle.
        return (if has_imm { "PUSH.imm".into() } else { "stack/ctrl".into() }, !has_imm);
    }
    // NAND basis: a NOT combined with AND/OR lanes is the ~a|~b / and-not op.
    let dominant = counts.iter().max_by_key(|(_, c)| **c).map(|(k, _)| *k).unwrap_or("?");
    let name = if counts.contains_key("NOT") && (counts.contains_key("OR") || counts.contains_key("AND")) {
        "NAND/andn"
    } else { dominant };
    (name.to_string(), true)
}
/// Resolve the self-VM's external transfers to `module!symbol` using the observed
/// import stubs, and print the recovered import set + call timeline. This is the
/// "imports" half of source recovery: what external API surface the devirtualized
/// program actually uses.
fn report_imports(
    imports: &[vmpx_emulate::ObservedImport], calls: &[ExtCall],
) {
    use std::collections::BTreeMap;
    let name = |im: &vmpx_emulate::ObservedImport| match &im.symbol {
        vmpx_emulate::SymbolOrOrdinal::Name(s) => format!("{}!{}", im.module, s),
        vmpx_emulate::SymbolOrOrdinal::Ordinal(o) => format!("{}!#{o}", im.module),
    };
    let stub_name: BTreeMap<u64, String> =
        imports.iter().map(|im| (im.stub_va_or_slot, name(im))).collect();
    // Resolve each external call; targets not matching a known stub are kept as
    // raw addresses (native thunks / forwarded entries).
    let mut resolved: Vec<(usize, u64, String)> = Vec::new();
    for c in calls {
        let who = stub_name.get(&c.to).cloned().unwrap_or_else(|| format!("sub_{:x}", c.to));
        resolved.push((c.after_dispatch, c.vip, who));
    }
    let mut distinct: BTreeMap<String, usize> = BTreeMap::new();
    for (_, _, w) in &resolved { *distinct.entry(w.clone()).or_default() += 1; }

    println!("\n=== IMPORTS / API CALLS (self-VM external behaviour) ===");
    println!("observed import stubs: {}  external calls: {}  distinct targets: {}",
        imports.len(), calls.len(), distinct.len());
    let named: Vec<_> = distinct.iter().filter(|(k, _)| k.contains('!')).collect();
    println!("resolved API imports used ({}):", named.len());
    let mut nv: Vec<_> = named.into_iter().collect();
    nv.sort_by(|a, b| b.1.cmp(a.1));
    for (api, n) in nv { println!("  {api:<40} x{n}"); }
    println!("call timeline (first 40, by dispatch position):");
    let cap = resolved.len().min(40);
    for (pos, vip, who) in resolved.iter().take(cap) {
        println!("  @disp {pos:<6} vip={vip:#x}  -> {who}");
    }
}

fn opname(op: Op) -> &'static str {
    match op {
        Op::Add => "ADD", Op::Sub => "SUB", Op::And => "AND", Op::Or => "OR",
        Op::Xor => "XOR", Op::Shl => "SHL", Op::Shr => "SHR", Op::Nand => "NAND",
    }
}
