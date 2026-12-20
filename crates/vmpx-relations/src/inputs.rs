//! Input reconstruction (M1): derive a non-faulting [`InputModel`] for running a
//! function in isolation, so the trace generator produces *clean* evidence
//! instead of a run that thrashes on garbage arguments.
//!
//! M1a (this file) is **shape inference**: decode the function's own entry code
//! and classify each argument register by how it is *used* -- a register that is
//! dereferenced (`[rcx+off]`) is a pointer and gets a mapped scratch region sized
//! to the largest offset touched; a register only read as a value is a scalar and
//! gets a sane default. No ground-truth value is needed, because VMProtect-style
//! dispatch is data-independent -- a correctly *shaped* buffer is enough to carry
//! the function to its real exit. M1b wires the model into the detonation; the
//! xref/arg-slice and fault-grow refinements layer on top.

use std::collections::BTreeMap;

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};

use crate::evidence::gpr_index;

/// The Win64 integer argument registers, in order (RCX, RDX, R8, R9).
pub const ARG_REGS: [Register; 4] = [Register::RCX, Register::RDX, Register::R8, Register::R9];

/// A memory region to map (zero-filled) before the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemRegion {
    pub base: u64,
    pub size: u64,
}

/// How to seed a function's inputs so it runs without faulting: register values
/// (in [`crate::evidence::GPR64`] order) and scratch regions to map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InputModel {
    pub reg_seeds: [Option<u64>; 16],
    pub regions: Vec<MemRegion>,
}

impl InputModel {
    /// Overlay concrete argument values recovered from a real call site. A
    /// recovered value replaces the shape-inferred seed, and any scratch region
    /// that is no longer the target of a seed is dropped -- a recovered pointer
    /// aims into the *real* image data (the caller's `.rdata` blob), which is
    /// already mapped, so the synthetic buffer is redundant.
    pub fn apply_recovered(&mut self, recovered: &RecoveredArgs) {
        for (idx, v) in recovered.reg_values.iter().enumerate() {
            if let Some(val) = v {
                self.reg_seeds[idx] = Some(*val);
            }
        }
        let seeds = self.reg_seeds;
        self.regions
            .retain(|r| seeds.iter().any(|s| *s == Some(r.base)));
    }
}

/// Default sane value for a scalar argument (a small length/count that exercises
/// at least one loop iteration without running unboundedly).
const SCALAR_DEFAULT: u64 = 0x20;

/// Slack added past the largest observed offset when sizing a pointer's region.
const REGION_SLACK: u64 = 0x1000;

/// Per-pointer scratch-region stride, so distinct pointer args never overlap.
const REGION_STRIDE: u64 = 0x0001_0000;

/// Infer an [`InputModel`] for a function by shape-analyzing its entry code.
///
/// `code` is the bytes at `entry_va`; scratch regions are laid out from
/// `scratch_base`. Bounded to the first block / a cap of instructions.
#[must_use]
pub fn infer_shapes(code: &[u8], entry_va: u64, scratch_base: u64) -> InputModel {
    const MAX_INSNS: usize = 256;
    // alias[reg] = the argument register `reg` currently carries a copy of.
    let mut alias: BTreeMap<Register, Register> = BTreeMap::new();
    for &a in &ARG_REGS {
        alias.insert(a, a);
    }
    let mut max_off: BTreeMap<Register, u64> = BTreeMap::new();
    let mut scalar: BTreeMap<Register, bool> = BTreeMap::new();

    let mut dec = Decoder::with_ip(64, code, entry_va, DecoderOptions::NONE);
    let mut n = 0;
    while dec.can_decode() && n < MAX_INSNS {
        let ins = dec.decode();
        n += 1;
        if ins.is_invalid() {
            break;
        }
        note_uses(&ins, &alias, &mut max_off, &mut scalar);
        update_alias(&ins, &mut alias);
        if matches!(
            ins.flow_control(),
            FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
        ) {
            break;
        }
    }

    let mut model = InputModel::default();
    let mut slot = 0u64;
    for &arg in &ARG_REGS {
        let Some(idx) = gpr_index(arg) else { continue };
        if let Some(&mo) = max_off.get(&arg) {
            let base = scratch_base + slot * REGION_STRIDE;
            model.regions.push(MemRegion { base, size: mo + REGION_SLACK });
            model.reg_seeds[idx] = Some(base);
            slot += 1;
        } else if scalar.get(&arg).copied().unwrap_or(false) {
            model.reg_seeds[idx] = Some(SCALAR_DEFAULT);
        }
    }
    model
}

/// Record how this instruction uses the tracked argument registers: as a memory
/// base (pointer, with an offset) or as a plain value (scalar).
fn note_uses(
    ins: &Instruction,
    alias: &BTreeMap<Register, Register>,
    max_off: &mut BTreeMap<Register, u64>,
    scalar: &mut BTreeMap<Register, bool>,
) {
    for i in 0..ins.op_count() {
        match ins.op_kind(i) {
            OpKind::Memory => {
                let base = ins.memory_base().full_register();
                if let Some(&arg) = alias.get(&base) {
                    let off = ins.memory_displacement64();
                    let e = max_off.entry(arg).or_insert(0);
                    *e = (*e).max(off);
                }
            }
            OpKind::Register => {
                let r = ins.op_register(i).full_register();
                if let Some(&arg) = alias.get(&r) {
                    scalar.entry(arg).or_insert(true);
                }
            }
            _ => {}
        }
    }
}

/// Propagate the arg-alias set across `mov reg, reg`, and drop a register's alias
/// when it is overwritten by anything else.
fn update_alias(ins: &Instruction, alias: &mut BTreeMap<Register, Register>) {
    use iced_x86::Mnemonic;
    if ins.op_count() == 0 || ins.op0_kind() != OpKind::Register {
        return;
    }
    let dst = ins.op0_register().full_register();
    if ins.mnemonic() == Mnemonic::Mov && ins.op1_kind() == OpKind::Register {
        let src = ins.op1_register().full_register();
        match alias.get(&src).copied() {
            Some(arg) => {
                alias.insert(dst, arg);
            }
            None => {
                alias.remove(&dst);
            }
        }
    } else {
        // Any other write clobbers the register's carried arg value.
        alias.remove(&dst);
    }
}

/// Where code and functions live in the (RVA-layout) image, so the call-site
/// scanner can decode functions aligned to their real boundaries.
#[derive(Clone, Debug, Default)]
pub struct ImageLayout {
    pub image_base: u64,
    /// `(rva_begin, rva_end)` of each function, from the exception table.
    pub functions: Vec<(u64, u64)>,
}

/// Concrete argument values recovered by slicing a real call to the function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredArgs {
    /// VA of the `call` whose arguments these are.
    pub site_va: u64,
    /// Resolved value per argument register (in [`crate::evidence::GPR64`] order);
    /// `None` where the value could not be proven constant.
    pub reg_values: [Option<u64>; 16],
}

/// Recover the arguments passed to `target_rva` at its first static call site.
///
/// This is **value** recovery (vs [`infer_shapes`]' *shape* recovery): it finds a
/// `call` to the function, replays the calling block's constant/pointer writes,
/// and resolves each argument register to a concrete value -- crucially a
/// `lea rcx, [rip+blob]` yields the *real* `.rdata` pointer, so a data-dependent
/// function (one whose control flow branches on its input bytes) runs its true
/// path instead of a garbage path driven by a zeroed buffer.
///
/// `mapped` is the RVA-layout image (file offset == RVA). Returns `None` if no
/// static call to the function is found.
#[must_use]
pub fn recover_args_from_callsite(
    mapped: &[u8],
    layout: &ImageLayout,
    target_rva: u64,
) -> Option<RecoveredArgs> {
    let target_va = layout.image_base.wrapping_add(target_rva);
    for &(begin, end) in &layout.functions {
        if end <= begin {
            continue;
        }
        let (Ok(b), Ok(e)) = (usize::try_from(begin), usize::try_from(end)) else {
            continue;
        };
        let Some(window) = mapped.get(b..e.min(mapped.len())) else {
            continue;
        };
        if let Some(r) = scan_block_for_call(window, layout.image_base + begin, target_va, mapped, layout.image_base) {
            return Some(r);
        }
    }
    None
}

/// Decode one function forward, tracking the concrete value of every GPR, and
/// return the argument snapshot at the first `call target_va`.
fn scan_block_for_call(
    window: &[u8],
    start_va: u64,
    target_va: u64,
    image: &[u8],
    image_base: u64,
) -> Option<RecoveredArgs> {
    let mut map: [Option<u64>; 16] = [None; 16];
    let mut factory = InstructionInfoFactory::new();
    let mut dec = Decoder::with_ip(64, window, start_va, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        if ins.is_invalid() {
            break;
        }
        if ins.flow_control() == FlowControl::Call && ins.near_branch_target() == target_va {
            let mut reg_values = [None; 16];
            for &a in &ARG_REGS {
                if let Some(i) = gpr_index(a) {
                    reg_values[i] = map[i];
                }
            }
            return Some(RecoveredArgs { site_va: ins.ip(), reg_values });
        }
        let resolved = classify_const(&ins, &map, image, image_base);
        let info = factory.info(&ins);
        for ur in info.used_registers() {
            if matches!(
                ur.access(),
                OpAccess::Write | OpAccess::ReadWrite | OpAccess::CondWrite
            ) {
                if let Some(i) = gpr_index(ur.register().full_register()) {
                    map[i] = None;
                }
            }
        }
        // A call to anything else clobbers the Win64 volatile registers (return +
        // argument scratch): a value set before an intervening call is stale. The
        // architectural "written registers" above do not include this ABI clobber.
        if ins.flow_control() == FlowControl::Call {
            for &i in &VOLATILE_GPRS {
                map[i] = None;
            }
        }
        if let Some((i, v)) = resolved {
            map[i] = Some(v);
        }
    }
    None
}

/// Win64 volatile GPR indices (into [`crate::evidence::GPR64`]): RAX, RCX, RDX,
/// R8, R9, R10, R11 -- the registers a `call` may freely destroy.
const VOLATILE_GPRS: [usize; 7] = [0, 1, 2, 8, 9, 10, 11];

/// The absolute address of a static memory operand (`[rip+d]` or a bare `[disp]`),
/// or `None` if it has a base/index register.
fn static_mem_addr(ins: &Instruction) -> Option<u64> {
    if ins.is_ip_rel_memory_operand() {
        return Some(ins.ip_rel_memory_address());
    }
    if ins.memory_base() == Register::None && ins.memory_index() == Register::None {
        return Some(ins.memory_displacement64());
    }
    None
}

/// Classify an instruction that writes a *provable constant* into a GPR, and
/// return `(gpr index, value)`. Handles `lea reg,[rip+d]`, `mov reg,imm`,
/// `mov reg,reg2` (copy), `mov reg,[rip+d]` (load a global), and `xor/sub reg,reg`
/// (zero). Anything else is not a constant and returns `None` (the caller has
/// already marked the written register unknown).
fn classify_const(
    ins: &Instruction,
    map: &[Option<u64>; 16],
    image: &[u8],
    image_base: u64,
) -> Option<(usize, u64)> {
    if ins.op0_kind() != OpKind::Register {
        return None;
    }
    let dreg = ins.op0_register();
    let di = gpr_index(dreg.full_register())?;
    // Only full-width (64) and 32-bit (zero-extending) dest writes are modeled; an
    // 8/16-bit write preserves upper bits, which this flat tracker cannot represent.
    let fit = |v: u64| match dreg.size() {
        8 => Some(v),
        4 => Some(v & 0xffff_ffff),
        _ => None,
    };
    match ins.mnemonic() {
        Mnemonic::Lea => fit(static_mem_addr(ins)?).map(|v| (di, v)),
        Mnemonic::Mov => {
            if ins.op1_kind() == OpKind::Register {
                let si = gpr_index(ins.op1_register().full_register())?;
                return fit(map[si]?).map(|v| (di, v));
            }
            if is_immediate(ins.op1_kind()) {
                return fit(ins.immediate(1)).map(|v| (di, v));
            }
            if ins.op1_kind() == OpKind::Memory && dreg.size() == 8 {
                let off = usize::try_from(static_mem_addr(ins)?.checked_sub(image_base)?).ok()?;
                let b = image.get(off..off + 8)?;
                return Some((di, u64::from_le_bytes(b.try_into().ok()?)));
            }
            None
        }
        Mnemonic::Xor | Mnemonic::Sub => {
            if ins.op1_kind() == OpKind::Register
                && ins.op1_register().full_register() == dreg.full_register()
            {
                return Some((di, 0));
            }
            None
        }
        _ => None,
    }
}

fn is_immediate(k: OpKind) -> bool {
    matches!(
        k,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::gpr_index;
    use iced_x86::code_asm::*;

    fn assemble(f: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        f(&mut a);
        a.assemble(0x1000).unwrap()
    }

    #[test]
    fn classifies_pointer_and_scalar_args() {
        // rcx is dereferenced at +0x10 and +0x20 (a pointer, needs >= 0x20 bytes);
        // rdx is only compared (a scalar); r8/r9 untouched.
        let code = assemble(|a| {
            a.mov(eax, dword_ptr(rcx + 0x10)).unwrap();
            a.movzx(r9d, byte_ptr(rcx + 0x20)).unwrap();
            a.cmp(rdx, 5).unwrap();
            a.ret().unwrap();
        });
        let m = infer_shapes(&code, 0x1000, 0x5000_0000);

        let rcx_i = gpr_index(Register::RCX).unwrap();
        let rdx_i = gpr_index(Register::RDX).unwrap();
        let r8_i = gpr_index(Register::R8).unwrap();

        // rcx -> a mapped pointer sized past the largest offset.
        let base = m.reg_seeds[rcx_i].expect("rcx should be a pointer");
        let region = m.regions.iter().find(|r| r.base == base).expect("rcx region");
        assert!(region.size >= 0x20, "region must cover the +0x20 access, got {:#x}", region.size);

        // rdx -> a scalar default; r8 untouched -> no seed.
        assert_eq!(m.reg_seeds[rdx_i], Some(SCALAR_DEFAULT));
        assert_eq!(m.reg_seeds[r8_i], None);
    }

    #[test]
    fn follows_a_pointer_copied_into_another_register() {
        // mov r12, rcx; then [r12+0x40] -- the pointer is still rcx's.
        let code = assemble(|a| {
            a.mov(r12, rcx).unwrap();
            a.mov(rax, qword_ptr(r12 + 0x40)).unwrap();
            a.ret().unwrap();
        });
        let m = infer_shapes(&code, 0x1000, 0x5000_0000);
        let rcx_i = gpr_index(Register::RCX).unwrap();
        let base = m.reg_seeds[rcx_i].expect("rcx should be a pointer via the r12 copy");
        let region = m.regions.iter().find(|r| r.base == base).unwrap();
        assert!(region.size >= 0x40);
    }

    // A low base so iced can encode the test's absolute `[disp32]` operands (a
    // 64-bit absolute displacement is not encodable); the resolver handles both
    // the absolute and the rip-relative encodings via `static_mem_addr`.
    const BASE: u64 = 0;
    const BEGIN_RVA: u64 = 0x100;
    const TARGET_RVA: u64 = 0x500;
    const BLOB_RVA: u64 = 0x800;
    const PTR_SLOT_RVA: u64 = 0x900;

    /// Place a block of code at `BEGIN_RVA` in an RVA-layout image and return the
    /// image plus a one-function layout, so the call-site scanner can run on it.
    fn image_with_block(f: impl FnOnce(&mut CodeAssembler)) -> (Vec<u8>, ImageLayout) {
        let mut a = CodeAssembler::new(64).unwrap();
        f(&mut a);
        let code = a.assemble(BASE + BEGIN_RVA).unwrap();
        let mut img = vec![0u8; 0x2000];
        let at = BEGIN_RVA as usize;
        img[at..at + code.len()].copy_from_slice(&code);
        let layout = ImageLayout {
            image_base: BASE,
            functions: vec![(BEGIN_RVA, BEGIN_RVA + code.len() as u64)],
        };
        (img, layout)
    }

    #[test]
    fn recovers_rip_relative_pointer_and_immediate() {
        // lea rcx,[rip+blob]; mov edx,0x1234; xor r8,r8; call target
        let (img, layout) = image_with_block(|a| {
            a.lea(rcx, qword_ptr(BASE + BLOB_RVA)).unwrap();
            a.mov(edx, 0x1234u32).unwrap();
            a.xor(r8, r8).unwrap();
            a.call(BASE + TARGET_RVA).unwrap();
            a.ret().unwrap();
        });
        let r = recover_args_from_callsite(&img, &layout, TARGET_RVA).expect("call site found");
        let rcx_i = gpr_index(Register::RCX).unwrap();
        let rdx_i = gpr_index(Register::RDX).unwrap();
        let r8_i = gpr_index(Register::R8).unwrap();
        let r9_i = gpr_index(Register::R9).unwrap();
        assert_eq!(r.reg_values[rcx_i], Some(BASE + BLOB_RVA), "rcx = real .rdata blob pointer");
        assert_eq!(r.reg_values[rdx_i], Some(0x1234), "rdx = immediate (32-bit zero-extended)");
        assert_eq!(r.reg_values[r8_i], Some(0), "r8 = xor-zeroed");
        assert_eq!(r.reg_values[r9_i], None, "r9 never written -> unknown");
    }

    #[test]
    fn recovers_global_pointer_load() {
        // A pointer stored in .data, loaded into the arg: mov rcx,[rip+slot]; call.
        let (mut img, layout) = image_with_block(|a| {
            a.mov(rcx, qword_ptr(BASE + PTR_SLOT_RVA)).unwrap();
            a.call(BASE + TARGET_RVA).unwrap();
            a.ret().unwrap();
        });
        let slot = PTR_SLOT_RVA as usize;
        img[slot..slot + 8].copy_from_slice(&0xCAFE_BABE_u64.to_le_bytes());
        let r = recover_args_from_callsite(&img, &layout, TARGET_RVA).expect("call site found");
        let rcx_i = gpr_index(Register::RCX).unwrap();
        assert_eq!(r.reg_values[rcx_i], Some(0xCAFE_BABE), "rcx = *global pointer slot");
    }

    #[test]
    fn stack_sourced_arg_is_unknown_and_intervening_call_clobbers() {
        // rcx from the stack is not constant; and a value set before an unrelated
        // call must not survive it (volatile clobber).
        let (img, layout) = image_with_block(|a| {
            a.mov(r9, 7u64).unwrap(); // set, then clobbered by the helper call below
            a.call(BASE + 0x1700).unwrap(); // some other helper
            a.mov(rcx, qword_ptr(rsp + 8)).unwrap();
            a.call(BASE + TARGET_RVA).unwrap();
            a.ret().unwrap();
        });
        let r = recover_args_from_callsite(&img, &layout, TARGET_RVA).expect("call site found");
        let rcx_i = gpr_index(Register::RCX).unwrap();
        let r9_i = gpr_index(Register::R9).unwrap();
        assert_eq!(r.reg_values[rcx_i], None, "stack-sourced arg is not constant");
        assert_eq!(r.reg_values[r9_i], None, "value set before the helper call is clobbered");
    }

    #[test]
    fn apply_recovered_replaces_scratch_with_real_pointer() {
        // Shape inference gives rcx a scratch region; value recovery proves rcx is
        // a real pointer -> the seed switches and the now-orphan region is dropped.
        let mut m = InputModel::default();
        let rcx_i = gpr_index(Register::RCX).unwrap();
        m.reg_seeds[rcx_i] = Some(0x5000_0000);
        m.regions.push(MemRegion { base: 0x5000_0000, size: 0x1000 });
        let mut rv = [None; 16];
        rv[rcx_i] = Some(BASE + BLOB_RVA);
        m.apply_recovered(&RecoveredArgs { site_va: 0, reg_values: rv });
        assert_eq!(m.reg_seeds[rcx_i], Some(BASE + BLOB_RVA));
        assert!(m.regions.is_empty(), "orphaned scratch region dropped");
    }
}
