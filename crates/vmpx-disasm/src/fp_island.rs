//! Symbolic lift of a straight-line native "FP island".
//!
//! VMProtect does NOT virtualize floating point. For an FP routine it keeps the
//! scalar-f64 instructions NATIVE and threads control through them from the VM:
//! each real native instruction is followed by `push <enc>; call <trampoline>`,
//! where the trampoline is a VM-entry prologue that re-enters the integer VM and
//! eventually returns to the next native instruction with the xmm file preserved
//! (the VM only touches GPRs/flags). For the DATA computation that round-trip is
//! a pass-through, so we decode the island LINEARLY, skip the `push;call`
//! trampoline pairs, and model every instruction's full semantics -- mirroring
//! `vmpx_emulate::sse_fp` -- to recover the output stores as expressions over the
//! inputs. The lifter FAILS CLOSED: the first unmodeled instruction stops the
//! lift and is reported, never approximated.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use std::collections::BTreeMap;
use std::rc::Rc;

use iced_x86::{Instruction, Mnemonic, OpKind, Register};
use vmpx_pe::{PeImage, Rva};

use crate::{DisasmError, decode_one, section_file_window};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BitOp {
    And,
    AndN,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

/// A symbolic value held in an xmm low lane, a GPR, or a memory cell. The low 64
/// bits are modeled; the interpretation (IEEE-754 double vs raw bits vs integer)
/// is fixed by the operator that consumes it.
#[derive(Clone)]
enum V {
    /// A named symbolic input (entry register / caller-supplied memory).
    In(String),
    /// An exact 64-bit pattern (an integer, or `f64::to_bits`).
    Const(u64),
    /// A symbolic memory load from a register-relative address.
    Load(String),
    FBin(FOp, Rc<V>, Rc<V>),
    FSqrt(Rc<V>),
    FNeg(Rc<V>),
    Bit(BitOp, Rc<V>, Rc<V>),
    /// Scalar-f64 compare (sse `cmpsd` predicate); yields an all-ones / all-zero mask.
    CmpMask(u8, Rc<V>, Rc<V>),
    /// `cond ? a : b`, recovered from the mask-blend idiom.
    Select(Rc<V>, Rc<V>, Rc<V>),
    IBin(IOp, Rc<V>, Rc<V>),
}

impl V {
    fn rc(self) -> Rc<V> {
        Rc::new(self)
    }
    /// Exact constant bits, when this folds to a literal.
    fn as_const(&self) -> Option<u64> {
        match self {
            V::Const(c) => Some(*c),
            _ => None,
        }
    }
}

/// Fold a float binary op over two constant operands, EXACTLY as
/// `vmpx_emulate::sse_fp`'s `F64::bin` (first-NaN quieted, invalid -> default QNaN,
/// min/max/unordered return the second operand).
fn fold_fbin(op: FOp, a: u64, b: u64) -> u64 {
    const QUIET: u64 = 1 << 51;
    const DNAN: u64 = 0xfff8_0000_0000_0000;
    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
    let r = match op {
        FOp::Min => return if x < y { a } else { b },
        FOp::Max => return if x > y { a } else { b },
        _ if x.is_nan() => return a | QUIET,
        _ if y.is_nan() => return b | QUIET,
        FOp::Add => x + y,
        FOp::Sub => x - y,
        FOp::Mul => x * y,
        FOp::Div => x / y,
    };
    if r.is_nan() { DNAN } else { r.to_bits() }
}

fn mk_fbin(op: FOp, a: Rc<V>, b: Rc<V>) -> Rc<V> {
    if let (Some(x), Some(y)) = (a.as_const(), b.as_const()) {
        return V::Const(fold_fbin(op, x, y)).rc();
    }
    V::FBin(op, a, b).rc()
}

fn mk_bit(op: BitOp, a: Rc<V>, b: Rc<V>) -> Rc<V> {
    // Idioms first (these survive even when only one side is constant).
    if op == BitOp::Xor && Rc::ptr_eq(&a, &b) {
        return V::Const(0).rc();
    }
    if op == BitOp::Xor && b.as_const() == Some(0x8000_0000_0000_0000) {
        return V::FNeg(a).rc();
    }
    if op == BitOp::Xor && a.as_const() == Some(0x8000_0000_0000_0000) {
        return V::FNeg(b).rc();
    }
    // Mask-blend select: `(mask & p) | (~mask & q)` -> `mask ? p : q`, where
    // `andn(mask, q) = ~mask & q`. Operand order on both the OR and the
    // commutative AND is arbitrary, so try every pairing.
    if op == BitOp::Or {
        for (andn_side, and_side) in [(&a, &b), (&b, &a)] {
            if let V::Bit(BitOp::AndN, m, q) = &**andn_side {
                if let V::Bit(BitOp::And, x, y) = &**and_side {
                    if Rc::ptr_eq(x, m) {
                        return V::Select(m.clone(), y.clone(), q.clone()).rc();
                    }
                    if Rc::ptr_eq(y, m) {
                        return V::Select(m.clone(), x.clone(), q.clone()).rc();
                    }
                }
            }
        }
    }
    if let (Some(x), Some(y)) = (a.as_const(), b.as_const()) {
        let r = match op {
            BitOp::And => x & y,
            BitOp::AndN => !x & y,
            BitOp::Or => x | y,
            BitOp::Xor => x ^ y,
        };
        return V::Const(r).rc();
    }
    V::Bit(op, a, b).rc()
}

/// Canonical 64-bit name of a GPR.
fn gpr_name(reg: Register) -> String {
    format!("{:?}", reg.full_register()).to_lowercase()
}

fn xmm_index(reg: Register) -> Option<usize> {
    if reg.is_xmm() {
        Some(reg.number())
    } else {
        None
    }
}

struct Machine<'a> {
    pe: &'a PeImage<'a>,
    xmm: Vec<Rc<V>>,
    gpr: BTreeMap<String, Rc<V>>,
    stores: Vec<(String, Rc<V>)>,
    /// Last `(u)comisd` operands (feeds a VM-decided branch we note, not take).
    compares: Vec<(Rc<V>, Rc<V>)>,
}

impl<'a> Machine<'a> {
    fn new(pe: &'a PeImage<'a>) -> Self {
        let xmm = (0..16).map(|i| V::In(format!("xmm{i}_in")).rc()).collect();
        Machine {
            pe,
            xmm,
            gpr: BTreeMap::new(),
            stores: Vec::new(),
            compares: Vec::new(),
        }
    }

    fn gpr_read(&mut self, reg: Register) -> Rc<V> {
        let n = gpr_name(reg);
        self.gpr
            .entry(n.clone())
            .or_insert_with(|| V::In(format!("{n}_in")).rc())
            .clone()
    }

    /// Read an f64 qword constant from the image, for a resolved rip-relative load.
    fn read_const_qword(&self, abs_va: u64) -> Option<u64> {
        let base = self.pe.optional.image_base.0;
        let rva = Rva((abs_va.checked_sub(base)?) as u32);
        let w = section_file_window(self.pe, rva).ok()?;
        (w.len() >= 8).then(|| u64::from_le_bytes(w[..8].try_into().unwrap()))
    }

    /// The source operand of a two-operand instruction: a register value, a
    /// resolved constant qword, or a symbolic register-relative load.
    fn source(&mut self, ins: &Instruction) -> Result<Rc<V>, String> {
        match ins.op1_kind() {
            OpKind::Register => {
                let r = ins.op1_register();
                if let Some(i) = xmm_index(r) {
                    Ok(self.xmm[i].clone())
                } else {
                    Ok(self.gpr_read(r))
                }
            }
            OpKind::Memory => Ok(self.mem_load(ins)),
            other => Err(format!("source operand kind {other:?}")),
        }
    }

    fn mem_label(&self, ins: &Instruction) -> Result<String, String> {
        if ins.memory_index() != Register::None {
            return Err("memory operand has an index register".to_owned());
        }
        if ins.is_ip_rel_memory_operand() {
            return Ok(format!("abs:{:#x}", ins.ip_rel_memory_address()));
        }
        let base = ins.memory_base();
        if base == Register::None {
            return Err("absolute memory operand".to_owned());
        }
        let disp = ins.memory_displacement64() as i64;
        Ok(format!("{}{:+#x}", gpr_name(base), disp))
    }

    fn mem_load(&self, ins: &Instruction) -> Rc<V> {
        match self.mem_label(ins) {
            Ok(label) => {
                if let Some(rest) = label.strip_prefix("abs:") {
                    if let Ok(va) = u64::from_str_radix(rest.trim_start_matches("0x"), 16) {
                        if let Some(bits) = self.read_const_qword(va) {
                            return V::Const(bits).rc();
                        }
                    }
                }
                V::Load(label).rc()
            }
            Err(_) => V::Load("mem?".to_owned()).rc(),
        }
    }

    fn set_xmm(&mut self, ins: &Instruction, v: Rc<V>) -> Result<(), String> {
        let i = xmm_index(ins.op0_register())
            .ok_or_else(|| format!("destination is not xmm: {:?}", ins.op0_register()))?;
        self.xmm[i] = v;
        Ok(())
    }

    fn fbin(&mut self, ins: &Instruction, op: FOp) -> Result<(), String> {
        let i = xmm_index(ins.op0_register()).ok_or("fp dst not xmm")?;
        let src = self.source(ins)?;
        self.xmm[i] = mk_fbin(op, self.xmm[i].clone(), src);
        Ok(())
    }

    fn bit(&mut self, ins: &Instruction, op: BitOp) -> Result<(), String> {
        let i = xmm_index(ins.op0_register()).ok_or("logical dst not xmm")?;
        let src = self.source(ins)?;
        self.xmm[i] = mk_bit(op, self.xmm[i].clone(), src);
        Ok(())
    }

    /// Model one instruction. Returns Ok(true) to stop (terminator reached).
    fn step(&mut self, ins: &Instruction) -> Result<bool, String> {
        match ins.mnemonic() {
            // --- moves (scalar double / aligned) ---
            Mnemonic::Movsd | Mnemonic::Movupd | Mnemonic::Movapd | Mnemonic::Movaps
            | Mnemonic::Movups | Mnemonic::Movq | Mnemonic::Movlpd | Mnemonic::Movhpd => {
                match (ins.op0_kind(), ins.op1_kind()) {
                    (OpKind::Memory, _) => {
                        let label = self.mem_label(ins)?;
                        let r = ins.op1_register();
                        let v = xmm_index(r)
                            .map(|i| self.xmm[i].clone())
                            .unwrap_or_else(|| self.gpr_read(r));
                        self.stores.push((label, v));
                    }
                    _ => {
                        let v = self.source(ins)?;
                        self.set_xmm(ins, v)?;
                    }
                }
                Ok(false)
            }
            Mnemonic::Addsd => self.fbin(ins, FOp::Add).map(|()| false),
            Mnemonic::Subsd => self.fbin(ins, FOp::Sub).map(|()| false),
            Mnemonic::Mulsd => self.fbin(ins, FOp::Mul).map(|()| false),
            Mnemonic::Divsd => self.fbin(ins, FOp::Div).map(|()| false),
            Mnemonic::Minsd => self.fbin(ins, FOp::Min).map(|()| false),
            Mnemonic::Maxsd => self.fbin(ins, FOp::Max).map(|()| false),
            Mnemonic::Sqrtsd => {
                let i = xmm_index(ins.op0_register()).ok_or("sqrt dst not xmm")?;
                let src = self.source(ins)?;
                self.xmm[i] = V::FSqrt(src).rc();
                Ok(false)
            }
            Mnemonic::Andpd | Mnemonic::Andps => self.bit(ins, BitOp::And).map(|()| false),
            Mnemonic::Andnpd | Mnemonic::Andnps => self.bit(ins, BitOp::AndN).map(|()| false),
            Mnemonic::Orpd | Mnemonic::Orps => self.bit(ins, BitOp::Or).map(|()| false),
            Mnemonic::Xorpd | Mnemonic::Xorps => self.bit(ins, BitOp::Xor).map(|()| false),
            Mnemonic::Cmpsd => {
                let i = xmm_index(ins.op0_register()).ok_or("cmp dst not xmm")?;
                let pred = ins.immediate8() & 7;
                let src = self.source(ins)?;
                self.xmm[i] = V::CmpMask(pred, self.xmm[i].clone(), src).rc();
                Ok(false)
            }
            Mnemonic::Ucomisd | Mnemonic::Comisd => {
                let i = xmm_index(ins.op0_register()).ok_or("comis dst not xmm")?;
                let src = self.source(ins)?;
                self.compares.push((self.xmm[i].clone(), src));
                Ok(false)
            }
            // --- integer glue we may meet between FP ops ---
            Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd => {
                match ins.op0_kind() {
                    OpKind::Register => {
                        let v = self.source(ins)?;
                        let d = ins.op0_register();
                        if let Some(di) = xmm_index(d) {
                            self.xmm[di] = v;
                        } else {
                            self.gpr.insert(gpr_name(d), v);
                        }
                    }
                    OpKind::Memory => {
                        let label = self.mem_label(ins)?;
                        let v = self.source(ins)?;
                        self.stores.push((label, v));
                    }
                    other => return Err(format!("mov dst kind {other:?}")),
                }
                Ok(false)
            }
            Mnemonic::Add | Mnemonic::Sub | Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
                let d = ins.op0_register();
                if d == Register::None {
                    return Err("int op on memory".to_owned());
                }
                let op = match ins.mnemonic() {
                    Mnemonic::Add => IOp::Add,
                    Mnemonic::Sub => IOp::Sub,
                    Mnemonic::And => IOp::And,
                    Mnemonic::Or => IOp::Or,
                    _ => IOp::Xor,
                };
                let a = self.gpr_read(d);
                let b = self.source(ins)?;
                self.gpr.insert(gpr_name(d), V::IBin(op, a, b).rc());
                Ok(false)
            }
            // --- terminators / ignorable ---
            Mnemonic::Ret => Ok(true),
            // Effectless junk VMProtect threads between round-trips: these touch
            // only EFLAGS control bits / are hints, never the modeled xmm/gpr/mem
            // data, so they are sound no-ops for value recovery.
            Mnemonic::Nop | Mnemonic::Sti | Mnemonic::Cli | Mnemonic::Stc | Mnemonic::Clc
            | Mnemonic::Cmc | Mnemonic::Cld | Mnemonic::Std | Mnemonic::Pause | Mnemonic::Wait
            | Mnemonic::Fnop | Mnemonic::Prefetchnta | Mnemonic::Prefetchw => {
                Ok(false)
            }
            other => Err(format!("unmodeled: {other:?}")),
        }
    }
}

/// One lifted FP island.
pub struct IslandLift {
    pub start: Rva,
    pub trampoline: Option<u64>,
    pub modeled: usize,
    pub skipped_roundtrips: usize,
    pub refused: Option<(u64, String)>,
    pub c_source: String,
}

/// After a VM round-trip the trampoline `ret`s (via its decrypted continuation)
/// to the next native FP op, which is NOT the linear fall-through: VMProtect pads
/// the gap with dead junk bytes. Scan forward for the next real SSE instruction
/// signature -- optional `f2`/`f3`/`66` mandatory prefix, optional REX, `0f`, then
/// an SSE opcode -- and resume there, so the junk is skipped. Returns the given
/// rva unchanged if an SSE anchor is already at it (the common contiguous case).
fn next_sse_anchor(pe: &PeImage<'_>, from: Rva, limit: u32) -> Rva {
    for off in 0..limit {
        let rva = Rva(from.0 + off);
        let Ok(w) = section_file_window(pe, rva) else { break };
        if is_sse_anchor(w) {
            return rva;
        }
    }
    from
}

fn is_sse_anchor(b: &[u8]) -> bool {
    let mut i = 0;
    let pfx = b.first().is_some_and(|&x| x == 0xf2 || x == 0xf3 || x == 0x66);
    if pfx {
        i += 1;
    }
    if b.get(i).is_some_and(|&x| (x & 0xf0) == 0x40) {
        i += 1; // REX
    }
    if b.get(i) != Some(&0x0f) {
        return false;
    }
    let Some(&op) = b.get(i + 1) else { return false };
    // Arithmetic/compare/convert SSE opcodes require a mandatory prefix to be a
    // scalar/packed float op; moves (movaps/movups/movlps/movhps) stand alone.
    let arith = matches!(
        op,
        0x2a | 0x2c | 0x2d | 0x51 | 0x54 | 0x55 | 0x56 | 0x57 | 0x58 | 0x59 | 0x5a | 0x5b
            | 0x5c | 0x5d | 0x5e | 0x5f | 0xc2 | 0xc6
    );
    let moves = matches!(op, 0x10 | 0x11 | 0x12 | 0x13 | 0x16 | 0x17 | 0x28 | 0x29 | 0x2e | 0x2f);
    (arith && pfx) || moves
}

/// Scan the island linearly to find the dominant `push imm; call T` target: the
/// VM-reentry trampoline that threads the native FP ops.
fn detect_trampoline(pe: &PeImage<'_>, start: Rva, max: usize) -> Option<u64> {
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut rva = start;
    let mut prev_push = false;
    for _ in 0..max {
        let Ok(di) = decode_one(pe, rva) else { break };
        let ins = di.instruction;
        if ins.mnemonic() == Mnemonic::Call
            && ins.op0_kind() == OpKind::NearBranch64
            && prev_push
        {
            *counts.entry(ins.near_branch_target()).or_default() += 1;
        }
        prev_push = ins.mnemonic() == Mnemonic::Push;
        match di.next_rva() {
            Some(n) => rva = n,
            None => break,
        }
    }
    counts.into_iter().max_by_key(|&(_, n)| n).map(|(t, _)| t)
}

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// One linear pass over every executable section, tallying `push imm; call T`
/// pairs. Returns the dominant target `T` (the VM-reentry trampoline) and all of
/// its call sites, sorted. Misaligned decodes in data/VM regions add noise but
/// the real trampoline -- called once per native FP op -- dominates decisively.
fn scan_trampoline_sites(pe: &PeImage<'_>) -> (Option<u64>, Vec<Rva>) {
    let mut sites: BTreeMap<u64, Vec<Rva>> = BTreeMap::new();
    let mut budget = 3_000_000usize;
    for s in &pe.sections {
        if s.characteristics & IMAGE_SCN_MEM_EXECUTE == 0 {
            continue;
        }
        let end = s.virtual_address.0.saturating_add(s.virtual_size);
        let mut rva = s.virtual_address;
        let mut prev_push: Option<Rva> = None;
        while rva.0 < end && budget > 0 {
            budget -= 1;
            let Ok(di) = decode_one(pe, rva) else {
                rva = Rva(rva.0 + 1);
                prev_push = None;
                continue;
            };
            let ins = di.instruction;
            if ins.mnemonic() == Mnemonic::Call
                && ins.op0_kind() == OpKind::NearBranch64
                && prev_push.is_some()
            {
                sites.entry(ins.near_branch_target()).or_default().push(rva);
            }
            prev_push = (ins.mnemonic() == Mnemonic::Push).then_some(rva);
            match di.next_rva() {
                Some(n) if n.0 > rva.0 => rva = n,
                _ => {
                    rva = Rva(rva.0 + 1);
                    prev_push = None;
                }
            }
        }
    }
    let dominant = sites
        .iter()
        .max_by_key(|(_, v)| v.len())
        .filter(|(_, v)| v.len() >= 4)
        .map(|(t, _)| *t);
    let list = dominant.map(|t| sites.remove(&t).unwrap_or_default());
    (dominant, list.unwrap_or_default())
}

/// The first native FP op of an island: the SSE instruction ending exactly at
/// the `push` that precedes the cluster's first trampoline call.
fn cluster_start(pe: &PeImage<'_>, first_call: Rva) -> Option<Rva> {
    let push = Rva(first_call.0.checked_sub(5)?); // push imm32 is 5 bytes
    if section_file_window(pe, push).ok()?.first() != Some(&0x68) {
        return None;
    }
    for len in [10u32, 9, 8, 6, 5, 4, 7, 12, 3] {
        let cand = Rva(push.0.checked_sub(len)?);
        if let Ok(di) = decode_one(pe, cand) {
            if di.instruction.len() == len as usize
                && is_sse_anchor(section_file_window(pe, cand).unwrap_or(&[]))
            {
                return Some(cand);
            }
        }
    }
    None
}

/// Locate every native FP island in the image: find the VM-reentry trampoline,
/// cluster its call sites (consecutive sites within 128 bytes belong to one
/// island), and resolve each island's first FP op. A cluster needs >= 3 threaded
/// calls to count, so stray `push;call` pairs are not mistaken for FP code.
#[must_use]
pub fn find_fp_islands(pe: &PeImage<'_>) -> (Option<u64>, Vec<Rva>) {
    let (tramp, sites) = scan_trampoline_sites(pe);
    let Some(_) = tramp else {
        return (None, Vec::new());
    };
    let mut starts = Vec::new();
    let mut i = 0;
    while i < sites.len() {
        let first = sites[i];
        let mut j = i;
        while j + 1 < sites.len() && sites[j + 1].0.saturating_sub(sites[j].0) < 128 {
            j += 1;
        }
        if j - i + 1 >= 3 {
            if let Some(st) = cluster_start(pe, first) {
                starts.push(st);
            }
        }
        i = j + 1;
    }
    (tramp, starts)
}

/// Lift the straight-line native FP island at `start`: skip `push;call
/// <trampoline>` VM round-trips, model every other instruction, and emit C for
/// the recovered output stores. Fails closed on the first unmodeled instruction.
///
/// # Errors
/// The island cannot be decoded at `start`.
pub fn lift_fp_island(pe: &PeImage<'_>, start: Rva, max_ops: usize) -> Result<IslandLift, DisasmError> {
    let trampoline = detect_trampoline(pe, start, max_ops);
    let base = pe.optional.image_base.0;
    let mut m = Machine::new(pe);
    let mut rva = start;
    let (mut modeled, mut skipped) = (0usize, 0usize);
    let mut refused = None;
    let mut pending_push = false;

    for _ in 0..max_ops {
        // Stop when control crosses into the trampoline (VM re-entry).
        if trampoline == Some(base + u64::from(rva.0)) {
            break;
        }
        let di = decode_one(pe, rva)?;
        let ins = di.instruction;
        let va = base + u64::from(rva.0);

        // `push <enc>; call <trampoline>` is a pass-through: drop the push, and
        // when the call hits the trampoline skip the whole round-trip.
        if ins.mnemonic() == Mnemonic::Call
            && ins.op0_kind() == OpKind::NearBranch64
            && Some(ins.near_branch_target()) == trampoline
        {
            skipped += 1;
            pending_push = false;
            match di.next_rva() {
                Some(n) => {
                    // The trampoline returns to the next FP op past any junk pad.
                    rva = next_sse_anchor(pe, n, 64);
                    continue;
                }
                None => break,
            }
        }
        if ins.mnemonic() == Mnemonic::Push {
            // Hold the push; it is the trampoline's encrypted continuation.
            pending_push = true;
            match di.next_rva() {
                Some(n) => {
                    rva = n;
                    continue;
                }
                None => break,
            }
        }
        pending_push = false;

        match m.step(&ins) {
            Ok(stop) => {
                modeled += 1;
                if stop {
                    break;
                }
            }
            Err(why) => {
                refused = Some((va, why));
                break;
            }
        }
        match di.next_rva() {
            Some(n) => rva = n,
            None => break,
        }
    }
    let _ = pending_push;

    let stores: Vec<(String, Rc<V>)> = m.stores.clone();
    let c_source = emit_c(start, &stores, &m.compares);

    Ok(IslandLift {
        start,
        trampoline,
        modeled,
        skipped_roundtrips: skipped,
        refused,
        c_source,
    })
}

// ---- C emission with pointer-identity CSE ----

fn count_uses(v: &Rc<V>, counts: &mut BTreeMap<usize, usize>) {
    let key = Rc::as_ptr(v) as usize;
    let seen = counts.entry(key).or_insert(0);
    *seen += 1;
    if *seen > 1 {
        return; // already walked its children
    }
    match &**v {
        V::FBin(_, a, b) | V::Bit(_, a, b) | V::IBin(_, a, b) | V::CmpMask(_, a, b) => {
            count_uses(a, counts);
            count_uses(b, counts);
        }
        V::FSqrt(a) | V::FNeg(a) => count_uses(a, counts),
        V::Select(c, a, b) => {
            count_uses(c, counts);
            count_uses(a, counts);
            count_uses(b, counts);
        }
        V::In(_) | V::Const(_) | V::Load(_) => {}
    }
}

fn fmt_const(bits: u64) -> String {
    let d = f64::from_bits(bits);
    if d.is_finite() && (d == 0.0 || (1e-12..1e18).contains(&d.abs())) {
        // Print a tidy decimal when it round-trips.
        let s = format!("{d}");
        if s.parse::<f64>().map(f64::to_bits) == Ok(bits) {
            return s;
        }
    }
    format!("f64::from_bits({bits:#018x})")
}

struct Emitter {
    names: BTreeMap<usize, String>,
    counts: BTreeMap<usize, usize>,
    body: String,
    next: usize,
}

impl Emitter {
    fn expr(&mut self, v: &Rc<V>) -> String {
        let key = Rc::as_ptr(v) as usize;
        if let Some(n) = self.names.get(&key) {
            return n.clone();
        }
        let s = self.render(v);
        // Hoist shared non-leaf nodes to a temp.
        let shared = self.counts.get(&key).copied().unwrap_or(0) > 1;
        let leaf = matches!(&**v, V::In(_) | V::Const(_) | V::Load(_));
        if shared && !leaf {
            let name = format!("t{}", self.next);
            self.next += 1;
            self.body.push_str(&format!("    double {name} = {s};\n"));
            self.names.insert(key, name.clone());
            name
        } else {
            s
        }
    }

    fn render(&mut self, v: &Rc<V>) -> String {
        match &**v {
            V::In(n) => n.clone(),
            V::Const(c) => fmt_const(*c),
            V::Load(l) => cell_name(l),
            V::FNeg(a) => format!("-{}", self.paren(a)),
            V::FSqrt(a) => format!("sqrt({})", self.expr(a)),
            V::FBin(op, a, b) => {
                let (x, y) = (self.expr(a), self.expr(b));
                match op {
                    FOp::Add => format!("({x} + {y})"),
                    FOp::Sub => format!("({x} - {y})"),
                    FOp::Mul => format!("({x} * {y})"),
                    FOp::Div => format!("({x} / {y})"),
                    FOp::Min => format!("fmin({x}, {y})"),
                    FOp::Max => format!("fmax({x}, {y})"),
                }
            }
            V::Select(c, a, b) => {
                let (cc, x, y) = (self.cond(c), self.expr(a), self.expr(b));
                format!("({cc} ? {x} : {y})")
            }
            V::CmpMask(p, a, b) => {
                let (x, y) = (self.expr(a), self.expr(b));
                format!("mask({}, {x}, {y})", cmp_name(*p))
            }
            V::Bit(op, a, b) => {
                let (x, y) = (self.expr(a), self.expr(b));
                format!("bits_{:?}({x}, {y})", op).to_lowercase()
            }
            V::IBin(op, a, b) => {
                let (x, y) = (self.expr(a), self.expr(b));
                let s = match op {
                    IOp::Add => "+",
                    IOp::Sub => "-",
                    IOp::And => "&",
                    IOp::Or => "|",
                    IOp::Xor => "^",
                };
                format!("({x} {s} {y})")
            }
        }
    }

    fn paren(&mut self, v: &Rc<V>) -> String {
        let s = self.expr(v);
        if s.starts_with('(') || !s.contains(' ') {
            s
        } else {
            format!("({s})")
        }
    }

    fn cond(&mut self, v: &Rc<V>) -> String {
        if let V::CmpMask(p, a, b) = &**v {
            // `cmpunordsd x,x` is the canonical isnan test.
            if *p == 3 && Rc::ptr_eq(a, b) {
                return format!("isnan({})", self.expr(a));
            }
            let (x, y) = (self.expr(a), self.expr(b));
            return format!("{} {} {}", x, cmp_op(*p), y);
        }
        format!("{} != 0", self.expr(v))
    }
}

/// A readable C-ish identifier for a register-relative memory cell: `rdi+0x0`
/// -> `m_rdi`, `rsp+0x140` -> `m_rsp_140`, `rsi+0x8` -> `m_rsi_8`.
fn cell_name(label: &str) -> String {
    let (reg, off) = label.split_once(['+', '-']).unwrap_or((label, ""));
    let off = off.trim_start_matches("0x");
    if off.is_empty() || off == "0" {
        format!("m_{reg}")
    } else {
        format!("m_{reg}_{off}")
    }
}

/// A store to the routine's own frame (`rsp`-relative) is a callee-save spill or
/// scratch, not an observable program output.
fn is_frame_spill(label: &str) -> bool {
    label.starts_with("rsp")
}

fn cmp_name(p: u8) -> &'static str {
    ["eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord"][usize::from(p) & 7]
}
fn cmp_op(p: u8) -> &'static str {
    // Printable relation for the ordered predicates; unordered falls back to a call.
    ["==", "<", "<=", "isunordered", "!=", ">=", ">", "isordered"][usize::from(p) & 7]
}

fn emit_c(start: Rva, stores: &[(String, Rc<V>)], compares: &[(Rc<V>, Rc<V>)]) -> String {
    let mut counts = BTreeMap::new();
    for (_, v) in stores {
        count_uses(v, &mut counts);
    }
    let mut em = Emitter {
        names: BTreeMap::new(),
        counts,
        body: String::new(),
        next: 0,
    };
    let mut out = String::new();
    out.push_str(&format!("// devirtualized FP island @ {:#x}\n", start.0));
    out.push_str("void fp_island(void)\n{\n");
    let mut tail = String::new();
    for (addr, v) in stores {
        // Frame-internal spills (callee-save, scratch) are not program outputs.
        if is_frame_spill(addr) {
            continue;
        }
        let e = em.expr(v);
        tail.push_str(&format!("    {} = {e};\n", cell_name(addr)));
    }
    out.push_str(&em.body);
    out.push_str(&tail);
    if !compares.is_empty() {
        out.push_str(&format!(
            "    // {} VM-decided compare(s) (branch guards): ",
            compares.len()
        ));
        out.push_str("recovered but arm selection is VM-driven\n");
    }
    out.push_str("}\n");
    out
}
