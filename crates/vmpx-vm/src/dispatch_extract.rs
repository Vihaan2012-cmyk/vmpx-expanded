use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};
use serde::Serialize;
use vmpx_disasm::{
    DecodedInstruction, DirectJumpTrace, DirectJumpTraceLimits, DirectJumpTraceStopKind,
    DisasmError, RegisterDispatchProof, RegisterDispatchProofLimits, decode_one, is_executable_rva,
    prove_register_dispatch_postlude, trace_direct_jump_fragments,
};
use vmpx_pe::{PeImage, Rva, Va};

use crate::{
    BitWidth, BytecodeDirection, HandlerSliceConfig, KeyOperation, NativeBackwardSlice,
    NativeInstructionDisposition, RelativeDispatchCodec, Transform, TransformChain, TransformOp,
    backward_slice_handler_trace,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HandlerRegisterRoles {
    pub vip: Register,
    pub rolling_key: Register,
    pub handler: Register,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DispatchExtractionCandidate {
    pub encoded_load: Rva,
    pub decoded_register: String,
    /// The handler establishes a new full-width VIP before this local codec.
    /// Such a codec is usable only after the corresponding control-flow
    /// semantic has supplied that new VIP; it is not a linear state update.
    pub vip_rebased_before_source: bool,
    /// Static handler anchor established before the dispatch load, if any.
    pub handler_rebase: Option<Va>,
    pub handler_rebase_rva: Option<Rva>,
    /// Set when the handler base is computed from runtime (bytecode-indexed)
    /// state the static model cannot fold, so the anchor must be supplied by a
    /// concrete semantic execution of the bootstrap. Opt-in, unproven.
    pub handler_semantic_anchor: bool,
    /// Register holding the table base of a table-indexed dispatch.
    #[serde(skip)]
    pub table_register: Option<Register>,
    pub vip_delta: i64,
    pub handler_update: Rva,
    pub terminal_dispatch: Rva,
    pub codec: RelativeDispatchCodec,
    pub confidence: u8,
    pub evidence: Vec<String>,
    /// Set when the dispatch lives in the shared head reached through the
    /// handler's stack-check postlude rather than inside the handler trace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub postlude: Option<PostludeDispatch>,
}

/// Registers of the shared stack-check postlude `lea tmp,[ctx+disp];
/// cmp vsp,tmp; ja head`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StackCheckRoles {
    pub vsp: Register,
    pub context_base: Register,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct PostludeDispatch {
    /// First instruction of the stack-check (the `lea`); handler effects end here.
    pub stack_check_start: Rva,
    pub branch: Rva,
    pub head: Rva,
}

impl DispatchExtractionCandidate {
    /// Where the handler's own semantic effects end.
    #[must_use]
    pub fn semantic_end(&self) -> Rva {
        self.postlude
            .map_or(self.encoded_load, |postlude| postlude.stack_check_start)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DispatchExtractionRejection {
    pub encoded_load: Rva,
    pub reason: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DispatchExtractionReport {
    pub schema_version: u32,
    pub candidates: Vec<DispatchExtractionCandidate>,
    pub rejected_sources: Vec<DispatchExtractionRejection>,
    pub postlude_proof: Option<RegisterDispatchProof>,
}

pub(crate) fn canonical(register: Register) -> Register {
    register.full_register()
}

fn register_bit_mask(register: Register) -> u64 {
    let bit_offset = if matches!(
        register,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        8
    } else {
        0
    };
    let bits = register.size().saturating_mul(8);
    if bits >= u64::BITS as usize {
        u64::MAX
    } else {
        ((1_u64 << bits) - 1) << bit_offset
    }
}

fn architectural_write_mask(register: Register) -> u64 {
    let full = canonical(register);
    if register == full
        || (register.size() == 4 && full.size() == 8 && register.full_register32() == register)
    {
        u64::MAX
    } else {
        register_bit_mask(register)
    }
}

pub(crate) fn register_value_mask(register: Register, width: BitWidth) -> Option<u64> {
    let width_bits = usize::try_from(width.bits()).ok()?;
    if register.size().saturating_mul(8) < width_bits {
        return None;
    }
    let bit_offset = if matches!(
        register,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        8
    } else {
        0
    };
    Some(if width == BitWidth::W64 {
        u64::MAX
    } else {
        ((1_u64 << width.bits()) - 1) << bit_offset
    })
}

pub(crate) fn same_register_value(left: Register, right: Register, width: BitWidth) -> bool {
    canonical(left) == canonical(right)
        && register_value_mask(left, width)
            .is_some_and(|left_mask| register_value_mask(right, width) == Some(left_mask))
}

pub(crate) fn instruction_writes_view(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    target: Register,
) -> bool {
    let target_mask = register_bit_mask(target);
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) && canonical(used.register()) == canonical(target)
                && architectural_write_mask(used.register()) & target_mask != 0
        })
}

pub(crate) fn instruction_writes_value(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    target: Register,
    width: BitWidth,
) -> bool {
    let Some(target_mask) = register_value_mask(target, width) else {
        return false;
    };
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) && canonical(used.register()) == canonical(target)
                && architectural_write_mask(used.register()) & target_mask != 0
        })
}

pub(crate) fn has_flat_segment_address(instruction: &Instruction) -> bool {
    matches!(
        instruction.segment_prefix(),
        Register::None | Register::ES | Register::CS | Register::SS | Register::DS
    )
}

pub(crate) fn source_load_width(instruction: &Instruction) -> Option<BitWidth> {
    match instruction.memory_size().size() {
        1 => Some(BitWidth::W8),
        2 => Some(BitWidth::W16),
        4 => Some(BitWidth::W32),
        8 => Some(BitWidth::W64),
        _ => None,
    }
}

fn immediate(instruction: &Instruction, operand: u32) -> Option<u64> {
    match instruction.op_kind(operand) {
        OpKind::Immediate8 => Some(u64::from(instruction.immediate8())),
        OpKind::Immediate8to16 => Some(u64::from(instruction.immediate8to16().cast_unsigned())),
        OpKind::Immediate8to32 => Some(u64::from(instruction.immediate8to32().cast_unsigned())),
        OpKind::Immediate8to64 => Some(instruction.immediate8to64().cast_unsigned()),
        OpKind::Immediate16 => Some(u64::from(instruction.immediate16())),
        OpKind::Immediate32 => Some(u64::from(instruction.immediate32())),
        OpKind::Immediate32to64 => Some(instruction.immediate32to64().cast_unsigned()),
        OpKind::Immediate64 => Some(instruction.immediate64()),
        _ => None,
    }
}

pub(crate) fn vip_advance_delta(
    instruction: &Instruction,
    vip: Register,
    known_cf: Option<bool>,
    known_regs: Option<&BTreeMap<Register, u64>>,
) -> Option<i64> {
    let rhs_i64 = || -> Option<i64> {
        signed_immediate(instruction, 1).or_else(|| {
            (instruction.op1_kind() == OpKind::Register && instruction.op1_register().size() == 8)
                .then(|| {
                    known_regs?
                        .get(&canonical(instruction.op1_register()))
                        .copied()
                        .map(|v| v as i64)
                })
                .flatten()
        })
    };
    match instruction.mnemonic() {
        Mnemonic::Inc => Some(1),
        Mnemonic::Dec => Some(-1),
        Mnemonic::Add => rhs_i64(),
        Mnemonic::Sub => rhs_i64().and_then(i64::checked_neg),
        Mnemonic::Adc => rhs_i64().and_then(|imm| imm.checked_add(i64::from(known_cf?))),
        Mnemonic::Sbb => rhs_i64()
            .and_then(|imm| imm.checked_add(i64::from(known_cf?)))
            .and_then(i64::checked_neg),
        Mnemonic::Lea
            if instruction.op1_kind() == OpKind::Memory
                && ((canonical(instruction.memory_base()) == canonical(vip)
                    && instruction.memory_base().size() == 8)
                    || (canonical(instruction.memory_index()) == canonical(vip)
                        && instruction.memory_index().size() == 8
                        && instruction.memory_index_scale() == 1)) =>
        {
            let disp = instruction.memory_displacement64() as i64;
            if canonical(instruction.memory_base()) == canonical(vip) {
                if instruction.memory_index() == Register::None {
                    Some(disp)
                } else {
                    let idx_val = known_regs?
                        .get(&canonical(instruction.memory_index()))
                        .copied()?;
                    let scaled = (idx_val as i64)
                        .wrapping_mul(i64::from(instruction.memory_index_scale()));
                    Some(disp.wrapping_add(scaled))
                }
            } else if instruction.memory_base() == Register::None {
                Some(disp)
            } else {
                let base_val = known_regs?
                    .get(&canonical(instruction.memory_base()))
                    .copied()?;
                Some(disp.wrapping_add(base_val as i64))
            }
        }
        _ => None,
    }
}

pub(crate) fn signed_immediate(instruction: &Instruction, operand: u32) -> Option<i64> {
    match instruction.op_kind(operand) {
        OpKind::Immediate8 => Some(i64::from(instruction.immediate8())),
        OpKind::Immediate8to16 => Some(i64::from(instruction.immediate8to16())),
        OpKind::Immediate8to32 => Some(i64::from(instruction.immediate8to32())),
        OpKind::Immediate8to64 => Some(instruction.immediate8to64()),
        OpKind::Immediate16 => Some(i64::from(instruction.immediate16())),
        OpKind::Immediate32 => Some(i64::from(instruction.immediate32())),
        OpKind::Immediate32to64 => Some(instruction.immediate32to64()),
        OpKind::Immediate64 => i64::try_from(instruction.immediate64()).ok(),
        _ => None,
    }
}

/// Signed byte delta of a VIP write that is a provable constant self-offset
/// (`vip += imm`/`vip -= imm`, `inc`/`dec vip`, `lea vip,[vip+imm]`): the result
/// is the prior VIP plus a constant, so the cursor advances by a known amount and
/// the VIP-relative decode is unaffected. Returns `None` for any other write (a
/// `mov vip,x`, an indexed `lea`, a sub-64-bit write), which keeps the caller's
/// fail-closed stall. Scoped to the VIP role only.
pub(crate) fn vip_self_offset_delta(instruction: &Instruction, vip: Register) -> Option<i64> {
    if instruction.op0_kind() != OpKind::Register
        || canonical(instruction.op0_register()) != canonical(vip)
        || instruction.op0_register().size() != 8
    {
        return None;
    }
    match instruction.mnemonic() {
        Mnemonic::Add => signed_immediate(instruction, 1),
        Mnemonic::Sub => signed_immediate(instruction, 1).and_then(i64::checked_neg),
        Mnemonic::Inc => Some(1),
        Mnemonic::Dec => Some(-1),
        Mnemonic::Lea
            if instruction.op1_kind() == OpKind::Memory
                && canonical(instruction.memory_base()) == canonical(vip)
                && instruction.memory_index() == Register::None =>
        {
            // Reinterpret the two's-complement displacement as signed.
            Some(instruction.memory_displacement64() as i64)
        }
        _ => None,
    }
}

/// A VMProtect VIP bit-perturbation: `bts/btr/btc vip, imm` whose bit value is
/// canceled by the source load's displacement of ∓(1<<bit). Universally the pair
/// nets to clearing bit `bit` of the index (`(x|b)-b == x&!b`); under the VM's
/// invariant that the bit is clear at fetch it is identity. It is pure
/// obfuscation, not a real VIP write, so the dispatch scan must not refuse on it.
/// Returns the bit position when the pattern matches. The caller labels the
/// resulting candidate unproven (the bit-clear invariant is not statically
/// proven here).
fn vip_bit_perturbation(instruction: &Instruction, vip: Register, source: &Instruction) -> Option<u32> {
    let mnemonic = instruction.mnemonic();
    if !matches!(mnemonic, Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc)
        || instruction.op0_kind() != OpKind::Register
        || canonical(instruction.op0_register()) != canonical(vip)
        || instruction.op1_kind() != OpKind::Immediate8
    {
        return None;
    }
    let op_bits = u32::try_from(instruction.op0_register().size().checked_mul(8)?).ok()?;
    if op_bits == 0 {
        return None;
    }
    // A register bit operand is taken modulo the operand size; the VIP is a
    // low-aligned register (never AH/BH/CH/DH) so the bit position within the
    // full register equals this modulo.
    let bit = u32::try_from(u64::from(instruction.immediate8()) % u64::from(op_bits)).ok()?;
    let value = 1_i64.checked_shl(bit)?;
    // The source load must be indexed by (or based on) the VIP with a displacement
    // that cancels this bit.
    if canonical(source.memory_base()) != canonical(vip)
        && canonical(source.memory_index()) != canonical(vip)
    {
        return None;
    }
    let displacement = source.memory_displacement64() as i64;
    let cancels = match mnemonic {
        Mnemonic::Bts => displacement == -value,
        Mnemonic::Btr => displacement == value,
        Mnemonic::Btc => displacement == value || displacement == -value,
        _ => false,
    };
    cancels.then_some(bit)
}

/// A register-delta VIP advance: `lea vip,[vip + reg + disp]` or `add vip, reg`
/// where `reg` is provably constant across the step (resolved from the forward
/// constant map over the handler slice). The per-step VIP delta is then the
/// constant `reg (+disp)`. Returns that delta. The caller labels the candidate
/// unproven: constness is proven only within the recovered (unrolled) slice, not
/// across every step.
fn vip_register_delta_advance(
    instruction: &Instruction,
    vip: Register,
    all_insns: &[&DecodedInstruction],
    upto: usize,
) -> Option<i64> {
    if instruction.op0_kind() != OpKind::Register
        || canonical(instruction.op0_register()) != canonical(vip)
        || instruction.op0_register().size() != 8
    {
        return None;
    }
    let consts = const_map_upto(all_insns, 0, upto);
    match instruction.mnemonic() {
        Mnemonic::Lea
            if instruction.op1_kind() == OpKind::Memory
                && has_flat_segment_address(instruction)
                && canonical(instruction.memory_base()) == canonical(vip)
                && instruction.memory_index() != Register::None
                && instruction.memory_index_scale() == 1 =>
        {
            let reg = consts.get(&canonical(instruction.memory_index())).copied()?;
            Some(reg.wrapping_add(instruction.memory_displacement64()) as i64)
        }
        Mnemonic::Add if instruction.op1_kind() == OpKind::Register => consts
            .get(&canonical(instruction.op1_register()))
            .copied()
            .map(|value| value as i64),
        _ => None,
    }
}

pub(crate) fn key_operation(mnemonic: Mnemonic) -> Option<KeyOperation> {
    match mnemonic {
        Mnemonic::Add => Some(KeyOperation::Add),
        Mnemonic::Sub => Some(KeyOperation::Sub),
        Mnemonic::Xor => Some(KeyOperation::Xor),
        _ => None,
    }
}

pub(crate) fn immediate_transform(instruction: &Instruction, width: BitWidth) -> Option<Transform> {
    immediate_transform_with_facts(instruction, width, None, None)
}

pub(crate) fn immediate_transform_with_facts(
    instruction: &Instruction,
    width: BitWidth,
    known_cf: Option<bool>,
    known_regs: Option<&BTreeMap<Register, u64>>,
) -> Option<Transform> {
    if instruction.op0_kind() != OpKind::Register
        || instruction.op0_register().size() != usize::try_from(width.bytes()).ok()?
    {
        return None;
    }
    let src_val = || -> Option<u64> {
        if let Some(imm) = immediate(instruction, 1) {
            return Some(imm);
        }
        if instruction.op_count() >= 2 && instruction.op1_kind() == OpKind::Register {
            let reg = instruction.op1_register();
            let val = known_regs?.get(&canonical(reg)).copied()?;
            let bits = u32::try_from(reg.size().saturating_mul(8)).unwrap_or(64);
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            return Some(val & mask);
        }
        None
    };
    let allow_carry = multi_stage_codec_recovery_enabled()
        || std::env::var_os("VMPX_MUTATED_ARITH").is_some()
        || known_cf.is_some();
    let (op, operand) = match instruction.mnemonic() {
        Mnemonic::Add => (TransformOp::Add, src_val()?),
        Mnemonic::Sub => (TransformOp::Sub, src_val()?),
        Mnemonic::Adc if allow_carry => (
            TransformOp::Add,
            src_val()?.wrapping_add(u64::from(known_cf.unwrap_or(false))),
        ),
        Mnemonic::Sbb if allow_carry => (
            TransformOp::Sub,
            src_val()?.wrapping_add(u64::from(known_cf.unwrap_or(false))),
        ),
        Mnemonic::Xor => (TransformOp::Xor, src_val()?),
        Mnemonic::Rol => (TransformOp::Rol, src_val()?),
        Mnemonic::Ror => (TransformOp::Ror, src_val()?),
        Mnemonic::Inc => (TransformOp::Add, 1),
        Mnemonic::Dec => (TransformOp::Sub, 1),
        Mnemonic::Not => (TransformOp::Not, 0),
        Mnemonic::Neg => (TransformOp::Neg, 0),
        Mnemonic::Bswap => (TransformOp::Bswap, 0),
        _ => return None,
    };
    Some(Transform { op, width, operand })
}

pub(crate) fn writes_register(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    register: Register,
) -> bool {
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            canonical(used.register()) == register
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
        })
}

pub(crate) fn is_active(disposition: NativeInstructionDisposition) -> bool {
    !matches!(
        disposition,
        NativeInstructionDisposition::Dead | NativeInstructionDisposition::StructuralDirectJump
    )
}

pub(crate) fn is_source_load(instruction: &Instruction, vip: Register) -> bool {
    let valid_mnemonic = matches!(
        instruction.mnemonic(),
        Mnemonic::Mov | Mnemonic::Movsx | Mnemonic::Movsxd | Mnemonic::Movzx
    ) || (multi_stage_codec_recovery_enabled()
        && matches!(
            instruction.mnemonic(),
            Mnemonic::Add | Mnemonic::Adc | Mnemonic::Xor | Mnemonic::Or
        ));
    if !valid_mnemonic
        || instruction.op0_kind() != OpKind::Register
        || instruction.op1_kind() != OpKind::Memory
        || !has_flat_segment_address(instruction)
    {
        return false;
    }
    // Standard VMProtect VIP load: `[vip]`, VIP is the full-width base, no index,
    // no displacement.
    let standard = canonical(instruction.memory_base()) == canonical(vip)
        && instruction.memory_base().size() == 8
        && instruction.memory_index() == Register::None
        && instruction.memory_displacement64() == 0;
    if standard {
        return true;
    }
    // Opt-in: mutated VIP load `[base + vip*1 + disp]` / `[vip + index*1 + disp]`,
    // where a fixed base (bytecode-section pointer) and a constant bias accompany
    // the rolling VIP, carried in the index or base slot. The role enumeration and
    // the full codec validation downstream disambiguate which operand is the VIP
    // and fail closed on a wrong assignment, so broadening the recognizer cannot
    // admit a false recovery on its own. Unproven; default-off.
    if multi_stage_codec_recovery_enabled() {
        let base = instruction.memory_base();
        let index = instruction.memory_index();
        let base_is_vip = canonical(base) == canonical(vip)
            && base.size() == 8
            && index != Register::None;
        let index_is_vip = canonical(index) == canonical(vip)
            && index.size() == 8
            && instruction.memory_index_scale() == 1
            && base != Register::None;
        return base_is_vip || index_is_vip;
    }
    false
}

fn is_sign_extension(instruction: &Instruction, target: Register, width: BitWidth) -> bool {
    matches!(instruction.mnemonic(), Mnemonic::Movsx | Mnemonic::Movsxd)
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register().size() == 8
        && u32::try_from(instruction.op1_register().size()).ok() == Some(width.bytes())
        && canonical(instruction.op0_register()) == canonical(target)
        && same_register_value(instruction.op1_register(), target, width)
}

fn handler_adds_target(instruction: &Instruction, handler: Register, target: Register) -> bool {
    // `add` is the clean handler = table_base + offset; `adc` is VMProtect's
    // carry-mutated form (CF=0 guaranteed by the VM's mutation). Accepting adc is
    // an assumption, gated behind VMPX_MUTATED_ARITH (labeled unproven).
    let allow_carry = std::env::var_os("VMPX_MUTATED_ARITH").is_some()
        || crate::semantic_bootstrap::semantic_bootstrap_enabled();
    (instruction.mnemonic() == Mnemonic::Add
        || (allow_carry && instruction.mnemonic() == Mnemonic::Adc))
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register().size() == 8
        && instruction.op1_register().size() == 8
        && canonical(instruction.op0_register()) == canonical(handler)
        && canonical(instruction.op1_register()) == target
}

fn terminal_dispatches_through(trace: &DirectJumpTrace, handler: Register) -> Option<Rva> {
    let instructions: Vec<_> = trace.instructions().collect();
    let terminal = instructions.last()?;
    if terminal.rva != trace.stop.at {
        return None;
    }
    let direct_indirect = terminal.instruction.op0_kind() == OpKind::Register
        && canonical(terminal.instruction.op0_register()) == canonical(handler);
    let push_return = terminal.instruction.mnemonic() == Mnemonic::Ret
        && instructions
            .len()
            .checked_sub(2)
            .and_then(|index| instructions.get(index))
            .is_some_and(|predecessor| {
                predecessor.instruction.mnemonic() == Mnemonic::Push
                    && predecessor.instruction.op0_kind() == OpKind::Register
                    && canonical(predecessor.instruction.op0_register()) == canonical(handler)
            });
    (direct_indirect || push_return).then_some(terminal.rva)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RecoveredKeyUpdate {
    pub operation: KeyOperation,
    pub evidence_rva: Rva,
    pub completion_rva: Rva,
}

fn direct_key_updates(
    instructions: &[&DecodedInstruction],
    key: Register,
    target: Register,
    width: BitWidth,
) -> Vec<RecoveredKeyUpdate> {
    instructions
        .iter()
        .filter_map(|decoded| {
            let instruction = &decoded.instruction;
            if instruction.op0_kind() != OpKind::Register
                || instruction.op1_kind() != OpKind::Register
                || !same_register_value(instruction.op0_register(), key, width)
                || !same_register_value(instruction.op1_register(), target, width)
            {
                return None;
            }
            let destination = instruction.op0_register();
            let preserves_high = width == BitWidth::W64
                || destination.size() < 4
                || canonical(destination).size() == 4
                || (multi_stage_codec_recovery_enabled()
                    && instruction.mnemonic() == Mnemonic::Xor
                    && destination.size() == 8);
            preserves_high
                .then(|| key_operation(instruction.mnemonic()))
                .flatten()
                .map(|operation| RecoveredKeyUpdate {
                    operation,
                    evidence_rva: decoded.rva,
                    completion_rva: decoded.rva,
                })
        })
        .collect()
}

fn stack_key_updates(
    instructions: &[&DecodedInstruction],
    key: Register,
    target: Register,
    width: BitWidth,
) -> Vec<RecoveredKeyUpdate> {
    instructions
        .windows(3)
        .filter_map(|window| {
            let push = &window[0].instruction;
            let update = &window[1].instruction;
            let pop = &window[2].instruction;
            let matches = push.mnemonic() == Mnemonic::Push
                && push.op0_kind() == OpKind::Register
                && canonical(push.op0_register()) == canonical(key)
                && update.op0_kind() == OpKind::Memory
                && canonical(update.memory_base()) == Register::RSP
                && update.memory_base().size() == 8
                && update.memory_index() == Register::None
                && update.memory_displacement64() == 0
                && u32::try_from(update.memory_size().size()).ok() == Some(width.bytes())
                && has_flat_segment_address(update)
                && update.op1_kind() == OpKind::Register
                && same_register_value(update.op1_register(), target, width)
                && pop.mnemonic() == Mnemonic::Pop
                && pop.op0_kind() == OpKind::Register
                && pop.op0_register() == canonical(key);
            matches
                .then(|| key_operation(update.mnemonic()))
                .flatten()
                .map(|operation| RecoveredKeyUpdate {
                    operation,
                    evidence_rva: window[1].rva,
                    completion_rva: window[2].rva,
                })
        })
        .collect()
}

pub(crate) fn recover_key_updates(
    instructions: &[&DecodedInstruction],
    key: Register,
    target: Register,
    width: BitWidth,
) -> Vec<RecoveredKeyUpdate> {
    let mut updates = direct_key_updates(instructions, key, target, width);
    updates.extend(stack_key_updates(instructions, key, target, width));
    updates
}

fn static_handler_rebase(instruction: &Instruction, handler: Register) -> Option<Va> {
    (instruction.mnemonic() == Mnemonic::Lea
        && instruction.op0_kind() == OpKind::Register
        && instruction.op0_register() == canonical(handler)
        && instruction.op1_kind() == OpKind::Memory
        && matches!(
            instruction.memory_base(),
            Register::None | Register::RIP | Register::EIP
        )
        && instruction.memory_index() == Register::None
        && has_flat_segment_address(instruction))
    .then(|| Va(instruction.memory_displacement64()))
}

/// `MULTI_STAGE_CODEC_RECOVERY`: accept a two-stage handler codec -- a constant-base
/// `lea handler,[const*scale+disp]` followed by the `add/adc handler,delta` dispatch
/// -- which the single-stage model rejects as an unmodelled write. Opt-in + unproven
/// (the base resolution follows the mutation's `mov reg,imm` prefix). Default-off, so
/// the faithful single-stage path is unchanged; the downstream mapped-anchor check
/// fails closed on a wrong base.
fn multi_stage_codec_recovery_enabled() -> bool {
    crate::symbolic_hook::multi_stage_codec_enabled()
        || crate::semantic_bootstrap::semantic_bootstrap_enabled()
}

/// Zero-extended width mask for a register's byte size.
fn reg_mask(bytes: usize) -> u64 {
    if bytes >= 8 { u64::MAX } else { (1u64 << (bytes * 8)) - 1 }
}

/// Fold one constant-computable instruction into a running register-constant map.
/// Returns `Some(value)` when `instruction`'s destination becomes a known constant
/// (derived only from immediates and already-constant registers), else `None` (the
/// destination is now non-constant and is removed from the map by the caller). Models
/// the base-address arithmetic VMProtect's mutation scatters before the dispatch
/// `add handler,delta`: mov/lea/add/sub/xor/and/or/shl/shr/rol/ror/not/neg/bswap/inc/dec.
fn eval_const_write(consts: &std::collections::HashMap<Register, u64>, ins: &Instruction) -> Option<u64> {
    if ins.op0_kind() != OpKind::Register {
        return None;
    }
    let dst = canonical(ins.op0_register());
    let bytes = ins.op0_register().size();
    let mask = reg_mask(bytes);
    let reg_const = |r: Register| -> Option<u64> {
        if r == Register::None { Some(0) } else { consts.get(&canonical(r)).copied() }
    };
    let cur = reg_const(dst);
    let imm = || signed_immediate(ins, 1).map(|v| v as u64);
    let folded = match ins.mnemonic() {
        Mnemonic::Mov if ins.op1_kind() == OpKind::Immediate32 => u64::from(ins.immediate32()),
        Mnemonic::Mov if ins.op1_kind() == OpKind::Register => reg_const(ins.op1_register())?,
        Mnemonic::Lea if ins.op1_kind() == OpKind::Memory && has_flat_segment_address(ins) => {
            let base = reg_const(ins.memory_base())?;
            let index = reg_const(ins.memory_index())?;
            base.wrapping_add(index.wrapping_mul(u64::from(ins.memory_index_scale())))
                .wrapping_add(ins.memory_displacement64())
        }
        Mnemonic::Add if ins.op1_kind() == OpKind::Immediate32 => cur?.wrapping_add(imm()?),
        Mnemonic::Sub if ins.op1_kind() == OpKind::Immediate32 => cur?.wrapping_sub(imm()?),
        Mnemonic::Xor if ins.op1_kind() == OpKind::Immediate32 => cur? ^ imm()?,
        Mnemonic::And if ins.op1_kind() == OpKind::Immediate32 => cur? & imm()?,
        Mnemonic::Or if ins.op1_kind() == OpKind::Immediate32 => cur? | imm()?,
        Mnemonic::Add if ins.op1_kind() == OpKind::Register => cur?.wrapping_add(reg_const(ins.op1_register())?),
        Mnemonic::Xor if ins.op1_kind() == OpKind::Register => cur? ^ reg_const(ins.op1_register())?,
        Mnemonic::Shl if ins.op1_kind() == OpKind::Immediate8 => cur? << (ins.immediate8() & 63),
        Mnemonic::Shr if ins.op1_kind() == OpKind::Immediate8 => cur? >> (ins.immediate8() & 63),
        Mnemonic::Not => !cur?,
        Mnemonic::Neg => 0u64.wrapping_sub(cur?),
        Mnemonic::Inc => cur?.wrapping_add(1),
        Mnemonic::Dec => cur?.wrapping_sub(1),
        Mnemonic::Bswap if bytes == 4 => u64::from((cur? as u32).swap_bytes()),
        Mnemonic::Bswap if bytes == 8 => cur?.swap_bytes(),
        Mnemonic::Rol if ins.op1_kind() == OpKind::Immediate8 && bytes == 4 => {
            u64::from((cur? as u32).rotate_left(u32::from(ins.immediate8()) & 31))
        }
        Mnemonic::Ror if ins.op1_kind() == OpKind::Immediate8 && bytes == 4 => {
            u64::from((cur? as u32).rotate_right(u32::from(ins.immediate8()) & 31))
        }
        _ => return None,
    };
    Some(folded & mask)
}

/// Forward-propagate register constants over `insns[start..upto]`, so a handler-base
/// write can be evaluated against the constant state the mutation built up to it.
fn const_map_upto(
    insns: &[&DecodedInstruction],
    start: usize,
    upto: usize,
) -> std::collections::HashMap<Register, u64> {
    let mut consts = std::collections::HashMap::new();
    for decoded in &insns[start..upto.min(insns.len())] {
        let ins = &decoded.instruction;
        if ins.op0_kind() == OpKind::Register {
            let dst = canonical(ins.op0_register());
            match eval_const_write(&consts, ins) {
                Some(value) => {
                    consts.insert(dst, value);
                }
                None => {
                    consts.remove(&dst);
                }
            }
        }
    }
    consts
}

fn is_exact_key_rebase(instruction: &Instruction, key: Register, vip: Register) -> bool {
    instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Register
        && instruction.op0_register() == canonical(key)
        && instruction.op1_kind() == OpKind::Register
        && instruction.op1_register() == canonical(vip)
}

fn assigns_full_zero(instruction: &Instruction) -> Option<Register> {
    (instruction.op0_kind() == OpKind::Register
        && instruction.op0_register().size() >= 4
        && ((instruction.mnemonic() == Mnemonic::Mov
            && signed_immediate(instruction, 1) == Some(0))
            || (matches!(instruction.mnemonic(), Mnemonic::Xor | Mnemonic::Sub)
                && instruction.op1_kind() == OpKind::Register
                && instruction.op0_register() == instruction.op1_register())))
    .then(|| canonical(instruction.op0_register()))
}

fn prefix_key_state_is_valid(
    decoded: &[&DecodedInstruction],
    dispositions: &BTreeMap<Rva, NativeInstructionDisposition>,
    roles: HandlerRegisterRoles,
) -> bool {
    let mut factory = InstructionInfoFactory::new();
    let mut zero_registers = BTreeSet::new();
    let mut vip_established = false;
    let mut key_from_vip = false;
    for decoded in decoded {
        if !dispositions
            .get(&decoded.rva)
            .copied()
            .is_some_and(is_active)
        {
            continue;
        }
        let instruction = &decoded.instruction;
        let written_zeroes = zero_registers
            .iter()
            .copied()
            .filter(|register| writes_register(&mut factory, instruction, *register))
            .collect::<Vec<_>>();
        for register in written_zeroes {
            zero_registers.remove(&register);
        }
        if let Some(register) = assigns_full_zero(instruction) {
            zero_registers.insert(register);
        }
        if writes_register(&mut factory, instruction, canonical(roles.vip)) {
            vip_established = instruction.mnemonic() == Mnemonic::Mov
                && instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == canonical(roles.vip)
                && instruction.op1_kind() == OpKind::Register
                && instruction.op1_register().size() == 8;
        }
        if !writes_register(&mut factory, instruction, canonical(roles.rolling_key)) {
            continue;
        }
        if vip_established && is_exact_key_rebase(instruction, roles.rolling_key, roles.vip) {
            key_from_vip = true;
            continue;
        }
        let preserves = key_from_vip
            && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register() == canonical(roles.rolling_key)
            && matches!(instruction.mnemonic(), Mnemonic::Add | Mnemonic::Sub)
            && (signed_immediate(instruction, 1) == Some(0)
                || (instruction.op1_kind() == OpKind::Register
                    && instruction.op1_register().size() == 8
                    && zero_registers.contains(&canonical(instruction.op1_register()))));
        if !preserves {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
fn attempt_candidate(
    decoded: &[&DecodedInstruction],
    dispositions: &BTreeMap<Rva, NativeInstructionDisposition>,
    source_index: usize,
    previous_source_index: Option<usize>,
    end_index: usize,
    direction: BytecodeDirection,
    roles: HandlerRegisterRoles,
    terminal_dispatch: Rva,
    terminal_evidence: &str,
    known_facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> Result<DispatchExtractionCandidate, String> {
    let known_cf = &known_facts.known_cf;
    let known_regs_before = &known_facts.known_regs_before;
    let source = decoded[source_index];
    let destination = source.instruction.op0_register();
    let target = canonical(destination);
    let width = source_load_width(&source.instruction)
        .ok_or_else(|| "unsupported decoded width".to_owned())?;
    let mut input_key_operation = None;
    let mut transforms = Vec::new();
    let mut vip_delta = 0_i64;
    let mut sign_extended = width == BitWidth::W64;
    let mut handler_update = None;
    let mut handler_update_index = None;
    let mut input_key_index = None;
    let mut last_transform_index = None;
    let mut factory = InstructionInfoFactory::new();
    // Labeled-unproven mutation accommodations (gated behind multi-stage codec):
    // VIP bit-perturbations (bts/btr/btc + canceling disp) and register-delta VIP
    // advances (lea/add vip,reg with reg provably constant). Recorded for evidence.
    let mut vip_bit_perturbations: Vec<(Rva, u32)> = Vec::new();
    let mut vip_reg_delta_advances: Vec<Rva> = Vec::new();
    // Keyed table-indexed dispatch: the decoded index (recovered into `target`)
    // indexes a static dword table at a `lea base,[rip+..]` anchor, then the base
    // is added to form the handler. (base_reg, stride, entry_width, table_base_va).
    let mut table_dispatch: Option<(Register, u32, BitWidth, Option<Va>)> = None;

    let has_prior_source = previous_source_index.is_some();
    let local_prefix_start = previous_source_index.map_or(0, |index| index + 1);
    let mut vip_rebased_before_source = false;
    // A full-width write to the VIP whose value does not come FROM the VIP
    // supersedes every earlier write to it: whatever clobbered the VIP before
    // cannot reach the fetch. `mov vip, reg64` was already treated this way, but
    // only when it was the first VIP write seen -- the scan refused on the first
    // UNMODELLED write without looking ahead for a rebase that makes it
    // irrelevant. A `pop vip` is such a rebase too; its value comes off the
    // native stack.
    //
    // Measured on systems.xpl, that is VMProtect's cpuid handler: `cpuid`
    // legitimately clobbers EBX, which is this profile's VIP, the handler pushes
    // its four results to the VM stack, and then `pop rbx` restores the VIP
    // before `sub rbx, 4` and the opcode fetch. Refusing on the cpuid wrote off
    // the whole handler over a register the handler itself puts back.
    let is_vip_rebase = |instruction: &Instruction| -> bool {
        if instruction.op0_kind() != OpKind::Register
            || instruction.op0_register() != canonical(roles.vip)
            || instruction.op0_register().size() != 8
        {
            return false;
        }
        match instruction.mnemonic() {
            Mnemonic::Mov => instruction.op1_kind() == OpKind::Register
                && instruction.op1_register().size() == 8,
            Mnemonic::Pop => true,
            _ => false,
        }
    };
    let last_vip_rebase: Option<usize> = if has_prior_source {
        None
    } else {
        decoded
            .iter()
            .take(source_index)
            .enumerate()
            .filter(|(_, decoded)| {
                let disposition = dispositions
                    .get(&decoded.rva)
                    .copied()
                    .unwrap_or(NativeInstructionDisposition::Dead);
                is_active(disposition) && is_vip_rebase(&decoded.instruction)
            })
            .map(|(index, _)| index)
            .next_back()
    };
    let mut pre_source_handler_writes = Vec::new();
    let mut pre_source_key_writes = Vec::new();
    for (index, decoded) in decoded.iter().take(source_index).enumerate() {
        let disposition = dispositions
            .get(&decoded.rva)
            .copied()
            .unwrap_or(NativeInstructionDisposition::Dead);
        if is_active(disposition)
            && writes_register(&mut factory, &decoded.instruction, canonical(roles.handler))
        {
            pre_source_handler_writes.push(decoded);
        }
        if is_active(disposition)
            && writes_register(
                &mut factory,
                &decoded.instruction,
                canonical(roles.rolling_key),
            )
        {
            pre_source_key_writes.push(decoded);
        }
        if is_active(disposition)
            && writes_register(&mut factory, &decoded.instruction, canonical(roles.vip))
        {
            let instruction = &decoded.instruction;
            // Superseded by a later rebase, so it cannot affect the fetch. Also
            // keeps its delta out of `vip_delta`, which is what the rebase means.
            if last_vip_rebase.is_some_and(|rebase| index < rebase) {
                continue;
            }
            if last_vip_rebase == Some(index) {
                vip_rebased_before_source = true;
                continue;
            }
            // VMProtect VIP bit-perturbation: `bts/btr/btc vip, b` paired with a
            // source-load displacement of ∓(1<<b) nets to a bit-clear of the index
            // -- pure obfuscation, not a VIP write. Accept it (labeled unproven)
            // rather than refusing the whole role assignment.
            if multi_stage_codec_recovery_enabled()
                && let Some(bit) = vip_bit_perturbation(instruction, roles.vip, &source.instruction)
            {
                vip_bit_perturbations.push((decoded.rva, bit));
                continue;
            }
            if direction == BytecodeDirection::Descending && index >= local_prefix_start {
                let Some(delta) = vip_advance_delta(
                    instruction,
                    roles.vip,
                    known_cf.get(&decoded.rva).copied(),
                    known_regs_before.get(&decoded.rva),
                ) else {
                    return Err(format!(
                        "descending VIP has an unmodelled pre-source write at {}",
                        decoded.rva
                    ));
                };
                vip_delta = vip_delta
                    .checked_add(delta)
                    .ok_or_else(|| "descending VIP adjustment overflows".to_owned())?;
                continue;
            }
            if !has_prior_source {
                return Err(format!(
                    "VIP is modified before the encoded load at {}",
                    decoded.rva
                ));
            }
        }
    }
    let (mut handler_rebase, mut handler_rebase_rva) = match pre_source_handler_writes.as_slice() {
        [] => (None, None),
        [decoded] => {
            let Some(base) = static_handler_rebase(&decoded.instruction, roles.handler) else {
                return Err("handler register is modified before the encoded load".to_owned());
            };
            (Some(base), Some(decoded.rva))
        }
        _ => {
            return Err("handler register is modified before the encoded load".to_owned());
        }
    };
    if handler_rebase.is_some() && has_prior_source {
        return Err("handler register is modified before the encoded load".to_owned());
    }
    // Set when a handler-base write in the dispatch body is runtime (bytecode-
    // indexed) rather than const-foldable: the anchor is then promoted from a
    // concrete semantic execution instead of static recovery.
    let mut handler_semantic_anchor = false;
    let key_prefix_is_valid = has_prior_source
        || pre_source_key_writes.is_empty()
        || (vip_rebased_before_source
            && prefix_key_state_is_valid(&decoded[..source_index], dispositions, roles));
    if !key_prefix_is_valid {
        return Err("rolling-key register is modified before the encoded load".to_owned());
    }

    let all_insns: &[&DecodedInstruction] = decoded;
    for (index, decoded) in decoded
        .iter()
        .enumerate()
        .take(end_index)
        .skip(source_index + 1)
    {
        let disposition = dispositions
            .get(&decoded.rva)
            .copied()
            .unwrap_or(NativeInstructionDisposition::Dead);
        if !is_active(disposition) {
            continue;
        }
        let instruction = &decoded.instruction;
        if handler_adds_target(instruction, roles.handler, target) {
            if handler_update.is_some() || !sign_extended {
                return Err("handler update lacks a final exact sign extension".to_owned());
            }
            handler_update = Some(decoded.rva);
            handler_update_index = Some(index);
            continue;
        }
        // Keyed table-indexed dispatch (opt-in): the decoded index `target` indexes
        // a static dword table -- `movsxd handler,[base + target*stride]` loads the
        // signed entry (its own sign extension), then `add/adc handler, base` forms
        // `handler = table_base + sext(table[decode(opcode)])`. The opcode decode is
        // the displacement codec recovered above; here we add the table layer.
        if multi_stage_codec_recovery_enabled() && table_dispatch.is_none() {
            if let Some((base_reg, stride, entry_width)) =
                table_entry_load(instruction, roles.handler, target)
            {
                // The base register (table base) is established in the bootstrap
                // (`lea base,[rip+..]`), outside this slice; resolve its concrete
                // value from the bootstrap machine downstream. An in-slice lea, if
                // present, gives it directly.
                let base_va = all_insns
                    .iter()
                    .take(source_index)
                    .filter(|d| dispositions.get(&d.rva).copied().is_some_and(is_active))
                    .rev()
                    .find_map(|d| static_handler_rebase(&d.instruction, base_reg));
                table_dispatch = Some((base_reg, stride, entry_width, base_va));
                // The first-handler anchor (base + table[idx0]) is resolved by the
                // concrete semantic anchor; the mapped-anchor check then validates it.
                handler_semantic_anchor = true;
                sign_extended = true; // the entry movsxd is the exact sign extension
                continue;
            }
        }
        if let Some((base_reg, _, _, _)) = table_dispatch
            && handler_update.is_none()
            && handler_adds_table_carry(instruction, roles.handler, base_reg)
        {
            handler_update = Some(decoded.rva);
            handler_update_index = Some(index);
            continue;
        }
        if writes_register(&mut factory, instruction, canonical(roles.handler)) {
            // Two-stage handler codec (opt-in, unproven): a constant-base
            // `lea handler,[const*scale+disp]` before the dispatch `add/adc` is the
            // handler base, not an unmodelled write. Resolve it to a static anchor;
            // the mapped-anchor check downstream fails closed on a wrong base.
            if multi_stage_codec_recovery_enabled() {
                let consts = const_map_upto(all_insns, source_index + 1, index);
                // `xadd op0, handler` writes the handler (op1) with the OLD op0; the
                // handler base is then that constant (op0's prior value).
                let handler_base = if instruction.mnemonic() == Mnemonic::Xadd
                    && instruction.op1_kind() == OpKind::Register
                    && canonical(instruction.op1_register()) == canonical(roles.handler)
                {
                    consts.get(&canonical(instruction.op0_register())).copied()
                } else {
                    eval_const_write(&consts, instruction)
                };
                if let Some(base) = handler_base {
                    handler_rebase = Some(Va(base));
                    handler_rebase_rva = Some(decoded.rva);
                    continue;
                }
                // The base could not be const-folded because it is computed from
                // the decoded bytecode (e.g. `lea handler,[opcode*k + const]`).
                // Defer the anchor to a concrete semantic execution of the
                // bootstrap, which resolves the runtime index. The codec body
                // (VIP advance, key schedule) is still recovered statically.
                if handler_rebase.is_none() {
                    handler_semantic_anchor = true;
                    continue;
                }
            }
            return Err(format!(
                "handler register has an unmodelled write at {}",
                decoded.rva
            ));
        }
        // `add`/`sub` is the clean VIP advance; `adc`/`sbb` is VMProtect's
        // carry-mutated form of the same (correct only when CF is 0, which the
        // VM's own mutation guarantees). Accepting adc/sbb is an assumption, so it
        // is gated behind `VMPX_MUTATED_ARITH` and labeled unproven.
        let allow_carry_advance =
            std::env::var_os("VMPX_MUTATED_ARITH").is_some() || known_cf.contains_key(&decoded.rva);
        if direction == BytecodeDirection::Ascending
            && instruction.op0_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == canonical(roles.vip)
            && (matches!(instruction.mnemonic(), Mnemonic::Add | Mnemonic::Sub)
                || (allow_carry_advance
                    && matches!(instruction.mnemonic(), Mnemonic::Adc | Mnemonic::Sbb)))
        {
            if instruction.op0_register().size() != 8 {
                return Err("VIP adjustment is not a full-width write".to_owned());
            }
            let delta = if matches!(instruction.mnemonic(), Mnemonic::Adc | Mnemonic::Sbb) {
                let cf = known_cf.get(&decoded.rva).copied().unwrap_or(false);
                vip_advance_delta(
                    instruction,
                    roles.vip,
                    Some(cf),
                    known_regs_before.get(&decoded.rva),
                )
                .ok_or_else(|| "VIP adjustment is not an immediate".to_owned())?
            } else {
                vip_advance_delta(
                    instruction,
                    roles.vip,
                    None,
                    known_regs_before.get(&decoded.rva),
                )
                .ok_or_else(|| "VIP adjustment is not an immediate".to_owned())?
            };
            vip_delta = vip_delta
                .checked_add(delta)
                .ok_or_else(|| "VIP adjustment overflows".to_owned())?;
            continue;
        }
        // Register-delta VIP advance: `lea vip,[vip + reg + disp]` / `add vip, reg`
        // where `reg` is provably constant across the step (const map over the
        // slice). The step delta is the constant `reg (+disp)`. Accept it (labeled
        // unproven) instead of refusing on the register write.
        if multi_stage_codec_recovery_enabled()
            && direction == BytecodeDirection::Ascending
            && let Some(delta) = vip_register_delta_advance(instruction, roles.vip, all_insns, index)
        {
            vip_delta = vip_delta
                .checked_add(delta)
                .ok_or_else(|| "VIP register-delta advance overflows".to_owned())?;
            vip_reg_delta_advances.push(decoded.rva);
            continue;
        }
        if writes_register(&mut factory, instruction, canonical(roles.vip)) {
            return Err(format!("VIP has an unmodelled write at {}", decoded.rva));
        }
        if handler_update.is_some() && writes_register(&mut factory, instruction, target) {
            continue;
        }
        if is_sign_extension(instruction, destination, width) {
            sign_extended = true;
            continue;
        }
        if width != BitWidth::W64
            && sign_extended
            && handler_update.is_none()
            && writes_register(&mut factory, instruction, target)
        {
            return Err(format!(
                "sign-extended displacement is modified before handler update at {}",
                decoded.rva
            ));
        }
        if instruction_writes_value(&mut factory, instruction, destination, width) {
            sign_extended = width == BitWidth::W64;
            let mixes_key = instruction.op0_kind() == OpKind::Register
                && same_register_value(instruction.op0_register(), destination, width)
                && instruction.op1_kind() == OpKind::Register
                && same_register_value(instruction.op1_register(), roles.rolling_key, width);
            if mixes_key {
                if input_key_operation.is_some() || !transforms.is_empty() {
                    return Err("ambiguous or late input-key operation".to_owned());
                }
                input_key_operation = key_operation(instruction.mnemonic());
                if input_key_operation.is_none() {
                    return Err("unsupported input-key operation".to_owned());
                }
                input_key_index = Some(index);
                continue;
            }
            let transform = immediate_transform_with_facts(
                instruction,
                width,
                known_cf.get(&decoded.rva).copied(),
                known_regs_before.get(&decoded.rva),
            )
                .ok_or_else(|| format!("unsupported decoded-register write at {}", decoded.rva))?;
            transforms.push(transform);
            last_transform_index = Some(index);
        }
    }

    let handler_update =
        handler_update.ok_or_else(|| "decoded value does not update the handler".to_owned())?;
    let handler_update_index = handler_update_index
        .ok_or_else(|| "handler update position was not retained".to_owned())?;
    if width != BitWidth::W64 && !sign_extended {
        return Err("relative displacement is not sign-extended".to_owned());
    }
    let active: Vec<_> = decoded[source_index..end_index]
        .iter()
        .copied()
        .filter(|decoded| {
            dispositions
                .get(&decoded.rva)
                .copied()
                .is_some_and(is_active)
        })
        .collect();
    let updates = recover_key_updates(&active, roles.rolling_key, target, width);
    let [update] = updates.as_slice() else {
        return Err(format!(
            "expected one rolling-key update, recovered {}",
            updates.len()
        ));
    };
    let update_key_operation = update.operation;
    let key_update_rva = update.evidence_rva;
    let allowed_key_writes = BTreeSet::from([update.completion_rva]);
    if active.iter().any(|decoded| {
        writes_register(
            &mut factory,
            &decoded.instruction,
            canonical(roles.rolling_key),
        ) && !allowed_key_writes.contains(&decoded.rva)
    }) {
        // Name the write. "unmodelled" is the biggest single handler-spec
        // diagnostic and says nothing about WHICH instruction to model.
        let offender = active.iter().find(|decoded| {
            writes_register(
                &mut factory,
                &decoded.instruction,
                canonical(roles.rolling_key),
            ) && !allowed_key_writes.contains(&decoded.rva)
        });
        return Err(format!(
            "rolling-key register has an unmodelled write ({:?} at {:?})",
            offender.map(|decoded| decoded.instruction.mnemonic()),
            offender.map(|decoded| decoded.rva),
        ));
    }
    let key_update_index = decoded
        .iter()
        .position(|decoded| decoded.rva == key_update_rva)
        .ok_or_else(|| "rolling-key update position was not retained".to_owned())?;
    let key_completion_index = decoded
        .iter()
        .position(|decoded| decoded.rva == update.completion_rva)
        .ok_or_else(|| "rolling-key completion position was not retained".to_owned())?;
    if input_key_index.is_none_or(|mix| key_update_index <= mix)
        || last_transform_index.is_some_and(|last| key_update_index <= last)
        || key_completion_index >= handler_update_index
    {
        return Err("rolling-key update is out of semantic order".to_owned());
    }
    let input_key_operation =
        input_key_operation.ok_or_else(|| "input-key operation was not recovered".to_owned())?;
    let expected_vip_delta = match direction {
        BytecodeDirection::Ascending => i64::from(width.bytes()),
        BytecodeDirection::Descending => -i64::from(width.bytes()),
        BytecodeDirection::StateDependent | BytecodeDirection::Unknown => {
            return Err("bytecode direction is not concrete".to_owned());
        }
    };
    if vip_delta != expected_vip_delta {
        return Err(format!(
            "VIP delta {vip_delta} does not match encoded width {}",
            width.bytes()
        ));
    }

    let mut evidence = vec![
        format!("encoded {:?} load from the recovered VIP register", width),
        format!("input is mixed with the recovered key using {input_key_operation:?}"),
        format!("{} reversible post-key transforms", transforms.len()),
        format!("VIP advances by {vip_delta} bytes"),
        format!("rolling key updates using {update_key_operation:?} at {key_update_rva}"),
        "decoded displacement is sign-extended before handler update".to_owned(),
        "handler register receives the decoded relative displacement".to_owned(),
        terminal_evidence.to_owned(),
    ];
    if transforms.is_empty() {
        evidence.push("no post-key transform was present".to_owned());
    }
    if vip_rebased_before_source {
        evidence.push(
            "handler establishes a full-width local VIP before dispatch; codec is non-linear"
                .to_owned(),
        );
    }
    if let Some(base) = handler_rebase {
        evidence.push(format!(
            "handler establishes static dispatch anchor {base} before the encoded load"
        ));
    }
    for (rva, bit) in &vip_bit_perturbations {
        evidence.push(format!(
            "VIP bit-{bit} perturbation at {rva} canceled by the source displacement (assumes the bit is clear at fetch; UNPROVEN)"
        ));
    }
    for rva in &vip_reg_delta_advances {
        evidence.push(format!(
            "VIP advanced by a provably-constant register delta at {rva} (constant within the recovered slice; UNPROVEN across steps)"
        ));
    }
    let table_base_register = table_dispatch.map(|(base_reg, _, _, _)| base_reg);
    let dispatch_table = table_dispatch.map(|(_, stride, entry_width, base_va)| {
        evidence.push(format!(
            "keyed table-indexed dispatch: decoded index into a {entry_width:?} table (stride {stride}, base {base_va:?}); handler = base + sext(table[decode(opcode)])"
        ));
        crate::TableIndexedDispatch {
            opcode_width: width,
            entry_width,
            stride,
            table_base: base_va,
            keyed: None,
            keyed_opcode: None,
        }
    });
    // A role assignment that relied on a labeled-unproven mutation accommodation
    // is not proven; lower its confidence so downstream tiering never treats it as
    // PROVEN.
    let confidence = if vip_bit_perturbations.is_empty()
        && vip_reg_delta_advances.is_empty()
        && dispatch_table.is_none()
    {
        100
    } else {
        80
    };
    Ok(DispatchExtractionCandidate {
        encoded_load: source.rva,
        decoded_register: format!("{destination:?}"),
        vip_rebased_before_source,
        handler_rebase,
        handler_rebase_rva,
        handler_semantic_anchor,
        table_register: table_base_register,
        vip_delta,
        handler_update,
        terminal_dispatch,
        codec: RelativeDispatchCodec {
            displacement: crate::KeyedTransformCodec {
                width,
                input_key_operation: Some(input_key_operation),
                input_key_on_left: false,
                transforms: TransformChain { transforms },
                update_key_operation: Some(update_key_operation),
            },
            table: dispatch_table,
        },
        confidence,
        evidence,
        postlude: None,
    })
}

/// Recognizes a `movsxd handler, [table + index*stride]` table-entry load, the
/// sign-extended relative dispatch of a table-indexed VM. Returns the table
/// base register, the byte stride, and the signed entry width.
fn table_entry_load(
    instruction: &Instruction,
    handler: Register,
    index: Register,
) -> Option<(Register, u32, BitWidth)> {
    if !matches!(instruction.mnemonic(), Mnemonic::Movsxd | Mnemonic::Movsx)
        || instruction.op0_kind() != OpKind::Register
        || canonical(instruction.op0_register()) != canonical(handler)
        || instruction.op0_register().size() != 8
        || instruction.op1_kind() != OpKind::Memory
        || instruction.memory_displacement64() != 0
        || !has_flat_segment_address(instruction)
    {
        return None;
    }
    let table = instruction.memory_base();
    if table == Register::None || table.size() != 8 || canonical(table) != table {
        return None;
    }
    if canonical(instruction.memory_index()) != canonical(index)
        || instruction.memory_index().size() != 8
    {
        return None;
    }
    let entry_width = source_load_width(instruction)?;
    let stride = instruction.memory_index_scale();
    // A dense table of signed entries sign-extended to the 64-bit handler delta.
    (stride == entry_width.bytes()).then_some((table, stride, entry_width))
}

fn handler_adds_table(instruction: &Instruction, handler: Register, table: Register) -> bool {
    let allow_carry = std::env::var_os("VMPX_MUTATED_ARITH").is_some()
        || crate::semantic_bootstrap::semantic_bootstrap_enabled();
    (instruction.mnemonic() == Mnemonic::Add
        || (allow_carry && instruction.mnemonic() == Mnemonic::Adc))
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register().size() == 8
        && instruction.op1_register().size() == 8
        && canonical(instruction.op0_register()) == canonical(handler)
        && canonical(instruction.op1_register()) == canonical(table)
}

/// `handler_adds_table` but also accepting `adc` (VMProtect's carry-mutated form,
/// correct when CF=0 which the VM's own mutation guarantees). Gated/labeled by the
/// caller as unproven.
fn handler_adds_table_carry(instruction: &Instruction, handler: Register, table: Register) -> bool {
    handler_adds_table(instruction, handler, table)
        || (instruction.mnemonic() == Mnemonic::Adc
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
            && instruction.op0_register().size() == 8
            && instruction.op1_register().size() == 8
            && canonical(instruction.op0_register()) == canonical(handler)
            && canonical(instruction.op1_register()) == canonical(table))
}

/// Recovers a table-indexed keyless dispatch (VMProtect 3.x "Compact").
///
/// The opcode is read raw from `[vip]` (no rolling key) and used to index a
/// static table of signed relative entries:
/// `handler = table_base + sext(table[opcode])`. The table base is held in a
/// register established by a `lea table, [abs]` static anchor when present.
#[allow(clippy::too_many_arguments)]
fn attempt_table_indexed_candidate(
    decoded: &[&DecodedInstruction],
    dispositions: &BTreeMap<Rva, NativeInstructionDisposition>,
    source_index: usize,
    end_index: usize,
    direction: BytecodeDirection,
    roles: HandlerRegisterRoles,
    terminal_dispatch: Rva,
    terminal_evidence: &str,
    known_facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> Result<DispatchExtractionCandidate, String> {
    let known_cf = &known_facts.known_cf;
    let known_regs_before = &known_facts.known_regs_before;
    let source = decoded[source_index];
    // The index register must end up holding EXACTLY the unsigned value loaded.
    // `movzx` is the obvious form, but a plain `mov` into a 32-bit register is
    // just as exactly zero-extended -- an x86-64 write to a 32-bit register
    // clears the upper half by definition -- and a 64-bit load needs no
    // extension at all. A 16- or 8-bit `mov` is NOT acceptable, because it
    // preserves the rest of the register, and `movsx` is sign-extended.
    //
    // Measured on systems.xpl: both dispatch sources this rejected decode to
    // `mov r12d, [rbx]` (44 8B 23), a zero-extended 4-byte opcode fetch from the
    // recovered VIP register. Nothing else here assumes a byte opcode -- the VIP
    // delta is `opcode_width.bytes()` and the width is read from the memory
    // operand -- so only this gate had to change.
    let zero_extended = match source.instruction.mnemonic() {
        Mnemonic::Movzx => true,
        // `op0_register()` is `None` (size 0) when the destination is memory, so
        // a store cannot slip through this.
        Mnemonic::Mov => matches!(source.instruction.op0_register().size(), 4 | 8),
        Mnemonic::Add | Mnemonic::Xor | Mnemonic::Or if multi_stage_codec_recovery_enabled() => {
            true
        }
        _ => false,
    };
    if !zero_extended {
        return Err(format!(
            "table-indexed opcode load is not zero-extended ({:?})",
            source.instruction.mnemonic()
        ));
    }
    let opcode_width = source_load_width(&source.instruction)
        .ok_or_else(|| "unsupported opcode width".to_owned())?;
    let index = canonical(source.instruction.op0_register());
    if index == canonical(roles.vip)
        || index == canonical(roles.handler)
        || index == canonical(roles.rolling_key)
    {
        return Err("table-indexed opcode register aliases a dispatch role".to_owned());
    }
    let mut factory = InstructionInfoFactory::new();
    let mut vip_delta = 0_i64;
    if direction == BytecodeDirection::Descending {
        for decoded_pre in decoded[..source_index].iter().rev() {
            if !dispositions
                .get(&decoded_pre.rva)
                .copied()
                .is_some_and(is_active)
            {
                continue;
            }
            let ins = &decoded_pre.instruction;
            if is_source_load(ins, roles.vip) {
                break;
            }
            if ins.op0_kind() == OpKind::Register
                && canonical(ins.op0_register()) == canonical(roles.vip)
                && let Some(delta) = vip_advance_delta(
                    ins,
                    roles.vip,
                    known_cf.get(&decoded_pre.rva).copied(),
                    known_regs_before.get(&decoded_pre.rva),
                )
            {
                if ins.op0_register().size() != 8 {
                    return Err("VIP adjustment is not a full-width write".to_owned());
                }
                vip_delta = vip_delta
                    .checked_add(delta)
                    .ok_or_else(|| "VIP adjustment overflows".to_owned())?;
            } else if writes_register(&mut factory, ins, canonical(roles.vip)) {
                break;
            }
        }
    }
    let mut table_load: Option<(Register, u32, BitWidth, usize)> = None;
    let mut handler_add_index = None;
    let opcode_dest = source.instruction.op0_register();
    let mut opcode_input_key_operation: Option<KeyOperation> = None;
    let mut opcode_transforms: Vec<Transform> = Vec::new();
    for (position, decoded) in decoded
        .iter()
        .enumerate()
        .take(end_index)
        .skip(source_index + 1)
    {
        if !dispositions
            .get(&decoded.rva)
            .copied()
            .is_some_and(is_active)
        {
            continue;
        }
        let instruction = &decoded.instruction;
        if instruction.op0_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == canonical(roles.vip)
            && let Some(delta) = vip_advance_delta(
                instruction,
                roles.vip,
                known_cf.get(&decoded.rva).copied(),
                known_regs_before.get(&decoded.rva),
            )
        {
            if instruction.op0_register().size() != 8 {
                return Err("VIP adjustment is not a full-width write".to_owned());
            }
            vip_delta = vip_delta
                .checked_add(delta)
                .ok_or_else(|| "VIP adjustment overflows".to_owned())?;
            continue;
        }
        if writes_register(&mut factory, instruction, canonical(roles.vip)) {
            return Err(format!("VIP has an unmodelled write at {}", decoded.rva));
        }
        if let Some((table, stride, entry_width)) =
            table_entry_load(instruction, roles.handler, index)
        {
            if table_load.is_some() {
                return Err("duplicate table-indexed dispatch load".to_owned());
            }
            table_load = Some((table, stride, entry_width, position));
            continue;
        }
        if table_load.is_none() && writes_register(&mut factory, instruction, index) {
            if instruction_writes_value(&mut factory, instruction, opcode_dest, opcode_width) {
                let mixes_key = instruction.op0_kind() == OpKind::Register
                    && same_register_value(instruction.op0_register(), opcode_dest, opcode_width)
                    && instruction.op1_kind() == OpKind::Register
                    && same_register_value(
                        instruction.op1_register(),
                        roles.rolling_key,
                        opcode_width,
                    );
                if mixes_key {
                    if opcode_input_key_operation.is_some() || !opcode_transforms.is_empty() {
                        return Err("ambiguous or late table-opcode input-key operation".to_owned());
                    }
                    opcode_input_key_operation = key_operation(instruction.mnemonic());
                    if opcode_input_key_operation.is_none() {
                        return Err("unsupported table-opcode input-key operation".to_owned());
                    }
                    continue;
                }
                if let Some(transform) = immediate_transform_with_facts(
                    instruction,
                    opcode_width,
                    known_cf.get(&decoded.rva).copied(),
                    known_regs_before.get(&decoded.rva),
                ) {
                    opcode_transforms.push(transform);
                    continue;
                }
            }
            return Err(format!(
                "table index register is clobbered before the dispatch load at {}",
                decoded.rva
            ));
        }
        if let Some((table, _, _, _)) = table_load {
            if handler_adds_table(instruction, roles.handler, table) {
                if handler_add_index.is_some() {
                    return Err("duplicate handler base addition".to_owned());
                }
                handler_add_index = Some(position);
                continue;
            }
        }
        if writes_register(&mut factory, instruction, canonical(roles.handler)) {
            return Err(format!(
                "handler register has an unmodelled write at {}",
                decoded.rva
            ));
        }
    }
    let (table, stride, entry_width, table_load_index) =
        table_load.ok_or_else(|| "no table-indexed dispatch load".to_owned())?;
    let handler_add_index = handler_add_index
        .ok_or_else(|| "table-indexed handler base addition is absent".to_owned())?;
    if table_load_index >= handler_add_index {
        return Err("table load does not precede the handler base addition".to_owned());
    }
    let expected_vip_delta = match direction {
        BytecodeDirection::Ascending => i64::from(opcode_width.bytes()),
        BytecodeDirection::Descending => -i64::from(opcode_width.bytes()),
        BytecodeDirection::StateDependent | BytecodeDirection::Unknown => {
            return Err("bytecode direction is not concrete".to_owned());
        }
    };
    if vip_delta != expected_vip_delta {
        return Err(format!(
            "VIP delta {vip_delta} does not match opcode width {}",
            opcode_width.bytes()
        ));
    }
    // Recover the static table anchor from a pre-source `lea table, [abs]` that
    // is not later clobbered.
    let mut table_anchor: Option<(Va, Rva)> = None;
    for decoded in decoded.iter().take(source_index) {
        if !dispositions
            .get(&decoded.rva)
            .copied()
            .is_some_and(is_active)
        {
            continue;
        }
        if let Some(base) = static_handler_rebase(&decoded.instruction, table) {
            table_anchor = Some((base, decoded.rva));
        } else if writes_register(&mut factory, &decoded.instruction, table) {
            table_anchor = None;
        }
    }
    let keyed_opcode = if opcode_input_key_operation.is_some() || !opcode_transforms.is_empty() {
        let active: Vec<_> = decoded[source_index..end_index]
            .iter()
            .copied()
            .filter(|decoded| {
                dispositions
                    .get(&decoded.rva)
                    .copied()
                    .is_some_and(is_active)
            })
            .collect();
        let updates = recover_key_updates(&active, roles.rolling_key, index, opcode_width);
        let update_key_operation = match updates.as_slice() {
            [update] => Some(update.operation),
            [] if opcode_input_key_operation.is_none() => None,
            _ => {
                return Err(format!(
                    "expected one rolling-key update for keyed table opcode, recovered {}",
                    updates.len()
                ));
            }
        };
        Some(crate::KeyedTransformCodec {
            width: opcode_width,
            input_key_operation: opcode_input_key_operation,
            input_key_on_left: false,
            transforms: TransformChain {
                transforms: opcode_transforms,
            },
            update_key_operation,
        })
    } else {
        None
    };
    let handler_rebase = table_anchor.map(|(base, _)| base);
    let handler_rebase_rva = table_anchor.map(|(_, rva)| rva);
    let mut evidence = vec![
        format!("table-indexed opcode {opcode_width:?} load from the recovered VIP register"),
        format!("opcode indexes a dense {entry_width:?} signed dispatch table at stride {stride}"),
        "handler is the table base plus the sign-extended table entry".to_owned(),
        format!("VIP advances by {vip_delta} bytes"),
        if keyed_opcode.is_some() {
            "rolling-key transform decodes the table opcode before lookup".to_owned()
        } else {
            "no rolling-key transform participates in dispatch".to_owned()
        },
        terminal_evidence.to_owned(),
    ];
    if let Some((base, _)) = table_anchor {
        evidence.push(format!("table base established by static anchor {base}"));
    }
    Ok(DispatchExtractionCandidate {
        encoded_load: source.rva,
        decoded_register: format!("{:?}", source.instruction.op0_register()),
        vip_rebased_before_source: false,
        handler_rebase,
        handler_rebase_rva,
        handler_semantic_anchor: false,
        table_register: Some(table),
        vip_delta,
        handler_update: decoded[handler_add_index].rva,
        terminal_dispatch,
        codec: RelativeDispatchCodec {
            displacement: crate::KeyedTransformCodec {
                width: entry_width,
                input_key_operation: None,
                input_key_on_left: false,
                transforms: TransformChain {
                    transforms: Vec::new(),
                },
                update_key_operation: None,
            },
            table: Some(crate::TableIndexedDispatch {
                opcode_width,
                entry_width,
                stride,
                table_base: handler_rebase,
                keyed: None,
                keyed_opcode,
            }),
        },
        confidence: 100,
        evidence,
        postlude: None,
    })
}

/// Extracts keyed relative-dispatch codecs from behavior retained by a native
/// handler slice. Every VIP-relative load is considered independently and
/// rejected sources keep a diagnostic instead of being guessed into a codec.
#[must_use]
pub fn extract_relative_dispatch_codecs(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
) -> DispatchExtractionReport {
    extract_relative_dispatch_codecs_with_terminal(
        trace,
        slice,
        roles,
        BytecodeDirection::Ascending,
        terminal_dispatches_through(trace, roles.handler),
        "trace terminates in a dispatch through the handler register",
        None,
    )
}

fn extract_relative_dispatch_codecs_with_terminal(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    terminal_dispatch: Option<Rva>,
    terminal_evidence: &str,
    postlude_proof: Option<RegisterDispatchProof>,
) -> DispatchExtractionReport {
    extract_relative_dispatch_codecs_with_terminal_cf(
        trace,
        slice,
        roles,
        direction,
        terminal_dispatch,
        terminal_evidence,
        postlude_proof,
        &crate::semantic_bootstrap::TraceSemanticFacts::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_relative_dispatch_codecs_with_terminal_cf(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    terminal_dispatch: Option<Rva>,
    terminal_evidence: &str,
    postlude_proof: Option<RegisterDispatchProof>,
    known_facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> DispatchExtractionReport {
    let dispositions: BTreeMap<_, _> = slice
        .instructions
        .iter()
        .map(|instruction| (instruction.rva, instruction.disposition))
        .collect();
    let decoded: Vec<_> = trace.instructions().collect();
    let source_indices: Vec<_> = decoded
        .iter()
        .enumerate()
        .filter(|(_, decoded)| is_source_load(&decoded.instruction, roles.vip))
        .map(|(index, _)| index)
        .collect();
    let mut candidates = Vec::new();
    let mut rejected_sources = Vec::new();

    for (position, index) in source_indices.iter().copied().enumerate() {
        let decoded_instruction = decoded[index];
        let next_source_index = source_indices
            .get(position + 1)
            .copied()
            .unwrap_or(decoded.len());
        let end_index = if direction == BytecodeDirection::Descending {
            decoded[index + 1..next_source_index]
                .iter()
                .position(|decoded| {
                    dispositions
                        .get(&decoded.rva)
                        .copied()
                        .is_some_and(is_active)
                        && writes_register(
                            &mut InstructionInfoFactory::new(),
                            &decoded.instruction,
                            canonical(roles.vip),
                        )
                })
                .map_or(next_source_index, |offset| index + 1 + offset)
        } else {
            next_source_index
        };
        let result = terminal_dispatch.ok_or_else(|| {
            "trace does not terminate through the recovered handler register".to_owned()
        });
        match result.and_then(|terminal| {
            // Table-indexed keyless dispatch and keyed threaded dispatch are
            // structurally disjoint; try the table form first and fall back to
            // the threaded recovery, keeping both diagnostics on failure.
            attempt_table_indexed_candidate(
                &decoded,
                &dispositions,
                index,
                end_index,
                direction,
                roles,
                terminal,
                terminal_evidence,
                known_facts,
            )
            .or_else(|table_reason| {
                attempt_candidate(
                    &decoded,
                    &dispositions,
                    index,
                    position
                        .checked_sub(1)
                        .and_then(|previous| source_indices.get(previous).copied()),
                    end_index,
                    direction,
                    roles,
                    terminal,
                    terminal_evidence,
                    known_facts,
                )
                .map_err(|reason| format!("{reason}; table-indexed: {table_reason}"))
            })
        }) {
            Ok(candidate) => candidates.push(candidate),
            Err(reason) => rejected_sources.push(DispatchExtractionRejection {
                encoded_load: decoded_instruction.rva,
                reason,
            }),
        }
    }
    DispatchExtractionReport {
        schema_version: 2,
        candidates,
        rejected_sources,
        postlude_proof,
    }
}

/// Extracts relative-dispatch codecs and, when the linear trace ends at a
/// conditional, proves that every direct-control-flow successor reaches a
/// dispatch through the recovered handler register without clobbering it.
///
/// # Errors
///
/// Propagates invalid postlude entry or decoding errors from proof setup. Later
/// proof failures remain structured in the report and do not create codecs.
pub fn extract_relative_dispatch_codecs_with_postlude(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    proof_limits: RegisterDispatchProofLimits,
) -> Result<DispatchExtractionReport, DisasmError> {
    extract_relative_dispatch_codecs_with_postlude_direction(
        pe,
        trace,
        slice,
        roles,
        BytecodeDirection::Ascending,
        proof_limits,
    )
}

/// Direction-aware relative-dispatch recovery for a proven VM profile.
///
/// # Errors
///
/// Propagates invalid postlude entry or native decoding errors.
pub fn extract_relative_dispatch_codecs_with_postlude_direction(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    proof_limits: RegisterDispatchProofLimits,
) -> Result<DispatchExtractionReport, DisasmError> {
    extract_relative_dispatch_codecs_with_stack_check(
        pe,
        trace,
        slice,
        roles,
        direction,
        proof_limits,
        None,
    )
}

/// As [`extract_relative_dispatch_codecs_with_postlude_direction`], and when
/// `stack_check` is given also recognizes a handler that ends in the shared
/// stack-check postlude whose `ja` targets a proven table-indexed dispatch head.
///
/// # Errors
///
/// Propagates invalid postlude entry or native decoding errors.
pub fn extract_relative_dispatch_codecs_with_stack_check(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    proof_limits: RegisterDispatchProofLimits,
    stack_check: Option<StackCheckRoles>,
) -> Result<DispatchExtractionReport, DisasmError> {
    if let Some(terminal) = terminal_dispatches_through(trace, roles.handler) {
        let known_facts = if multi_stage_codec_recovery_enabled() {
            crate::semantic_bootstrap::analyze_trace_facts(pe, trace)
        } else {
            Default::default()
        };
        return Ok(extract_relative_dispatch_codecs_with_terminal_cf(
            trace,
            slice,
            roles,
            direction,
            Some(terminal),
            "trace terminates in a dispatch through the handler register",
            None,
            &known_facts,
        ));
    }
    if trace.stop.kind != DirectJumpTraceStopKind::ConditionalBranch {
        return Ok(extract_relative_dispatch_codecs_with_terminal(
            trace,
            slice,
            roles,
            direction,
            None,
            "terminal dispatch was not proven",
            None,
        ));
    }
    let entry_points: Vec<_> = [trace.stop.direct_target, trace.stop.fallthrough]
        .into_iter()
        .flatten()
        .collect();
    let proof = prove_register_dispatch_postlude(pe, &entry_points, roles.handler, proof_limits)?;
    let terminal = proof.all_paths_dispatch.then(|| {
        proof
            .dispatch_sites
            .first()
            .or_else(|| proof.push_return_sites.first())
            .copied()
    });
    let mut stack_check_rejection = None;
    if terminal.flatten().is_none()
        && let Some(check) = stack_check
    {
        match recognize_postlude_dispatch(pe, trace, roles, check, direction) {
            Ok(Some(candidate)) => {
                return Ok(DispatchExtractionReport {
                    schema_version: 2,
                    candidates: vec![candidate],
                    rejected_sources: Vec::new(),
                    postlude_proof: Some(proof),
                });
            }
            Ok(None) => {
                // "Not this shape" is the normal answer, but a trace that ends
                // in a `ja` after a register compare looks exactly like the
                // guard, so say which condition refused it.
                if let Some(reason) = stack_check_refusal(trace, roles, check) {
                    stack_check_rejection = Some(DispatchExtractionRejection {
                        encoded_load: trace.stop.at,
                        reason: format!("stack-check postlude unmatched: {reason}"),
                    });
                }
            }
            Err(reason) => {
                stack_check_rejection = Some(DispatchExtractionRejection {
                    encoded_load: trace.stop.at,
                    reason: format!("stack-check postlude: {reason}"),
                });
            }
        }
    }
    let known_facts = if multi_stage_codec_recovery_enabled() {
        crate::semantic_bootstrap::analyze_trace_facts(pe, trace)
    } else {
        Default::default()
    };
    let mut report = extract_relative_dispatch_codecs_with_terminal_cf(
        trace,
        slice,
        roles,
        direction,
        terminal.flatten(),
        "an acyclic all-path postlude proof reaches the handler-register dispatch",
        Some(proof),
        &known_facts,
    );
    report.rejected_sources.extend(stack_check_rejection);
    Ok(report)
}

const MAX_ANCHOR_LOOKBACK: u32 = 48;
const MAX_POSTLUDE_INSTRUCTIONS: usize = 512;

fn is_flag_junk(instruction: &Instruction) -> bool {
    matches!(
        instruction.mnemonic(),
        Mnemonic::Stc | Mnemonic::Clc | Mnemonic::Cmc
    )
}

fn is_direct_jump(instruction: &Instruction) -> bool {
    instruction.mnemonic() == Mnemonic::Jmp && instruction.op0_kind() == OpKind::NearBranch64
}

/// A dead-flag producer such as a junk `cmp`/`test`: it writes status flags but
/// no register or memory, so it cannot disturb the stack-check operands and its
/// flags are overwritten by the real `cmp vsp,tmp` before the `ja`.
fn writes_only_flags(factory: &mut InstructionInfoFactory, instruction: &Instruction) -> bool {
    let info = factory.info(instruction);
    info.used_memory().is_empty()
        && info.used_registers().iter().all(|used| {
            matches!(
                used.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
            )
        })
}

struct StackCheckShape {
    start: Rva,
    branch: Rva,
    head: Rva,
    fallthrough: Rva,
}

/// Matches the exact tail `lea tmp,[ctx+disp]; cmp vsp,tmp; ja head`. Only
/// direct jumps may separate `cmp` from `ja` (they leave flags intact) and only
/// direct jumps or carry-flag junk may precede `cmp` (it rewrites every flag).
/// Why [`match_stack_check`] did not recognize a trace, for the diagnostic.
///
/// The matcher itself returns `Option` because "not this shape" is the normal
/// answer for most handlers. But when a trace DOES end in a `ja` after a
/// register compare -- which is what the guard looks like -- knowing which
/// condition then refused is the difference between a lever and a guess.
fn stack_check_refusal(
    trace: &DirectJumpTrace,
    roles: HandlerRegisterRoles,
    check: StackCheckRoles,
) -> Option<String> {
    if trace.stop.kind != DirectJumpTraceStopKind::ConditionalBranch {
        return None;
    }
    let instructions: Vec<_> = trace.instructions().collect();
    let branch = instructions.last()?;
    if !matches!(
        branch.instruction.mnemonic(),
        Mnemonic::Ja | Mnemonic::Jae | Mnemonic::Jb | Mnemonic::Jbe
    ) {
        return Some(format!(
            "terminal branch is {:?}, not an unsigned stack-limit compare",
            branch.instruction.mnemonic()
        ));
    }
    if trace.stop.direct_target.is_none() {
        return Some("the guard branch has no direct target".to_owned());
    }
    if trace.stop.fallthrough.is_none() {
        return Some("the guard branch has no fall-through".to_owned());
    }
    let semantic_stack_check =
        multi_stage_codec_recovery_enabled() || crate::semantic_bootstrap::semantic_bootstrap_enabled();
    let mut index = instructions.len() - 1;
    let cmp_index = loop {
        index = index.checked_sub(1)?;
        let ins = &instructions[index].instruction;
        if !(is_direct_jump(ins) || (semantic_stack_check && ins.rflags_modified() == 0)) {
            break index;
        }
    };
    let cmp = &instructions[cmp_index].instruction;
    if cmp.mnemonic() != Mnemonic::Cmp {
        return Some(format!("the guard reads {:?}, not a `cmp`", cmp.mnemonic()));
    }
    if cmp.op0_kind() != OpKind::Register || cmp.op1_kind() != OpKind::Register {
        return Some(format!(
            "the guard compare is not register-to-register (op0 {:?} {:?}, op1 {:?} {:?}, mem base {:?} disp {:#x})",
            cmp.op0_kind(),
            cmp.op0_register(),
            cmp.op1_kind(),
            cmp.op1_register(),
            cmp.memory_base(),
            cmp.memory_displacement64(),
        ));
    }
    if cmp.op0_register() != canonical(check.vsp) {
        return Some(format!(
            "the guard compares {:?}, but the resolved VSP is {:?}",
            cmp.op0_register(),
            canonical(check.vsp)
        ));
    }
    if cmp.op0_register().size() != 8 || cmp.op1_register().size() != 8 {
        return Some("the guard compare is not full width".to_owned());
    }
    let tmp = cmp.op1_register();
    if tmp != canonical(tmp) {
        return Some(format!("the guard scratch {tmp:?} is not a full register"));
    }
    if [check.vsp, roles.vip]
        .into_iter()
        .any(|register| canonical(register) == tmp)
    {
        return Some(format!(
            "the guard scratch {tmp:?} aliases the VSP or the VIP"
        ));
    }
    // Past here the shape held up to the `lea`, so the matcher's own result is
    // the answer; a `None` from it now means the `lea` test refused.
    if match_stack_check(trace, roles, check).is_none() {
        return Some(format!(
            "the `lea` establishing {tmp:?} from the context base {:?} was not found",
            canonical(check.context_base)
        ));
    }
    None
}

/// The guard's successors as (dispatch head, relocation path).
///
/// `cmp vsp,limit` is followed by either sense: `ja`/`jae` jump to the head when
/// the VM stack is still inside its region, while `jb`/`jbe` jump to the
/// overflow path and leave the head as the fall-through. The protector picks the
/// polarity per handler; demanding `ja` refused 91 of 122 handler-spec stalls.
///
/// This only ORDERS the two successors. Which one is really the dispatch head is
/// proven downstream (`terminal_dispatches_through` on the head, then
/// `region_reaches_head` from the other), so a wrong polarity fails closed.
fn stack_check_successors(
    branch: Mnemonic,
    direct_target: Rva,
    fallthrough: Rva,
) -> Option<(Rva, Rva)> {
    match branch {
        Mnemonic::Ja | Mnemonic::Jae => Some((direct_target, fallthrough)),
        Mnemonic::Jb | Mnemonic::Jbe => Some((fallthrough, direct_target)),
        _ => None,
    }
}

fn match_stack_check(
    trace: &DirectJumpTrace,
    roles: HandlerRegisterRoles,
    check: StackCheckRoles,
) -> Option<StackCheckShape> {
    if trace.stop.kind != DirectJumpTraceStopKind::ConditionalBranch {
        return None;
    }
    let instructions: Vec<_> = trace.instructions().collect();
    let branch = instructions.last()?;
    if branch.rva != trace.stop.at {
        return None;
    }
    let (head, fallthrough) = stack_check_successors(
        branch.instruction.mnemonic(),
        trace.stop.direct_target?,
        trace.stop.fallthrough?,
    )?;
    let semantic_stack_check =
        multi_stage_codec_recovery_enabled() || crate::semantic_bootstrap::semantic_bootstrap_enabled();
    let mut index = instructions.len() - 1;
    let cmp_index = loop {
        index = index.checked_sub(1)?;
        let ins = &instructions[index].instruction;
        if !(is_direct_jump(ins) || (semantic_stack_check && ins.rflags_modified() == 0)) {
            break index;
        }
    };
    let cmp = &instructions[cmp_index].instruction;
    if cmp.mnemonic() != Mnemonic::Cmp
        || cmp.op0_kind() != OpKind::Register
        || cmp.op1_kind() != OpKind::Register
        || cmp.op0_register() != canonical(check.vsp)
        || cmp.op0_register().size() != 8
        || cmp.op1_register().size() != 8
    {
        return None;
    }
    // `tmp` is scratch for the guard comparison. It must not alias VIP or VSP:
    // both are live VM state that has to survive the postlude into the dispatch
    // head. It MAY alias the handler register: the handler is dead across the
    // postlude because the proven table-indexed head re-establishes it (and the
    // fall-through relocation path is likewise allowed to clobber it); a
    // protector that reuses the handler register as the guard scratch is sound.
    let tmp = cmp.op1_register();
    if tmp != canonical(tmp)
        || [check.vsp, roles.vip]
            .into_iter()
            .any(|register| canonical(register) == tmp)
    {
        return None;
    }
    index = cmp_index;
    let mut factory = InstructionInfoFactory::new();
    let lea_index = loop {
        index = index.checked_sub(1)?;
        let instruction = &instructions[index].instruction;
        let touches_guard_regs = writes_register(&mut factory, instruction, tmp)
            || writes_register(&mut factory, instruction, canonical(check.vsp))
            || writes_register(&mut factory, instruction, canonical(check.context_base));
        let is_call_next = instruction.mnemonic() == Mnemonic::Call
            && instruction.near_branch64() == instruction.next_ip();
        let is_rsp_scratch = (is_call_next || instruction.mnemonic() == Mnemonic::Push)
            && !writes_register(&mut factory, instruction, tmp)
            && !writes_register(&mut factory, instruction, canonical(check.vsp));
        let is_rsp_mem_scratch = instruction.op0_kind() == OpKind::Memory
            && instruction.memory_base() == Register::RSP
            && !touches_guard_regs;
        if !(is_direct_jump(instruction)
            || is_flag_junk(instruction)
            || writes_only_flags(&mut factory, instruction)
            || (semantic_stack_check
                && (is_rsp_mem_scratch
                    || ((is_rsp_scratch || !touches_guard_regs)
                        && instruction.rflags_modified() == 0))))
        {
            break index;
        }
    };
    let lea = &instructions[lea_index].instruction;
    let exact_lea = lea.mnemonic() == Mnemonic::Lea
        && lea.op0_kind() == OpKind::Register
        && (lea.op0_register() == tmp
            || (semantic_stack_check && canonical(lea.op0_register()) == tmp))
        && lea.op1_kind() == OpKind::Memory
        && lea.memory_base() == canonical(check.context_base)
        && lea.memory_base().size() == 8
        && (lea.memory_index() == Register::None || semantic_stack_check)
        && has_flat_segment_address(lea);
    exact_lea.then_some(StackCheckShape {
        start: instructions[lea_index].rva,
        branch: branch.rva,
        head,
        fallthrough,
    })
}

/// Straight-line decodes that land exactly on `head` and end in the unique
/// static `lea table,[abs]` anchor. `Ok(Some)` is a proven local anchor,
/// `Ok(None)` means no local anchor exists (the table base is a global live-in
/// bound later from the bootstrap anchor), and `Err` is an ambiguous anchor.
fn table_anchor_before(
    pe: &PeImage<'_>,
    head: Rva,
    table: Register,
) -> Result<Option<(Va, Rva)>, String> {
    let mut factory = InstructionInfoFactory::new();
    let mut found: Option<(Va, Rva)> = None;
    for back in 1..=MAX_ANCHOR_LOOKBACK {
        let Some(start) = head.0.checked_sub(back) else {
            break;
        };
        let mut cursor = Rva(start);
        let mut anchor = None;
        let mut synchronized = false;
        for _ in 0..MAX_ANCHOR_LOOKBACK {
            if cursor == head {
                synchronized = true;
                break;
            }
            let Ok(decoded) = decode_one(pe, cursor) else {
                break;
            };
            let is_zero_padding = decoded.instruction.code() == iced_x86::Code::Add_rm8_r8
                && decoded.instruction.op0_kind() == OpKind::Memory
                && decoded.instruction.memory_base() == Register::RAX
                && decoded.instruction.memory_index() == Register::None
                && decoded.instruction.memory_displacement64() == 0
                && decoded.instruction.op1_register() == Register::AL;
            if decoded.instruction.flow_control() != FlowControl::Next || is_zero_padding {
                break;
            }
            if let Some(base) = static_handler_rebase(&decoded.instruction, table) {
                anchor = Some((base, decoded.rva));
            } else if writes_register(&mut factory, &decoded.instruction, table) {
                anchor = None;
            }
            let Some(next) = decoded.next_rva() else {
                break;
            };
            cursor = next;
        }
        if let (true, Some(anchor)) = (synchronized, anchor) {
            match found {
                None => found = Some(anchor),
                Some(previous) if previous.0 != anchor.0 => {
                    return Err("table anchor before the dispatch head is ambiguous".to_owned());
                }
                Some(_) => {}
            }
        }
    }
    Ok(found)
}

/// Every direct-flow path from `from` must reach `head` without calls, returns,
/// or indirect transfers, and without writing any `protected` register.
fn region_reaches_head(
    pe: &PeImage<'_>,
    from: Rva,
    head: Rva,
    protected: &[Register],
) -> Result<(), String> {
    let mut factory = InstructionInfoFactory::new();
    let mut visited = BTreeSet::new();
    let semantic_slow_path =
        multi_stage_codec_recovery_enabled() || crate::semantic_bootstrap::semantic_bootstrap_enabled();
    let init_state = semantic_slow_path.then(|| {
        crate::semantic_bootstrap::HandlerTaintExec::new(
            pe,
            pe.optional.image_base.0.wrapping_add(u64::from(from.0)),
        )
    });
    let mut queue = vec![(from, init_state)];
    let mut wrote_protected: Option<Rva> = None;
    let mut saw_movsb = false;
    while let Some((rva, mut state)) = queue.pop() {
        if rva == head || !visited.insert(rva) {
            continue;
        }
        if visited.len() > MAX_POSTLUDE_INSTRUCTIONS {
            return Err("fall-through postlude exceeds the instruction limit".to_owned());
        }
        if !is_executable_rva(pe, rva) {
            return Err(format!(
                "fall-through postlude leaves executable code at {rva}"
            ));
        }
        let decoded = decode_one(pe, rva).map_err(|error| error.to_string())?;
        if let Some(taint) = state.as_mut() {
            let next_va = pe
                .optional
                .image_base
                .0
                .wrapping_add(u64::from(rva.0))
                .wrapping_add(u64::from(decoded.instruction.len() as u32));
            taint.step_data(&decoded.instruction, next_va);
        }
        if decoded.instruction.mnemonic() == Mnemonic::Movsb {
            saw_movsb = true;
        }
        if protected
            .iter()
            .any(|register| writes_register(&mut factory, &decoded.instruction, *register))
        {
            if semantic_slow_path {
                wrote_protected.get_or_insert(rva);
            } else {
                return Err(format!(
                    "fall-through postlude writes a protected VM register at {rva}"
                ));
            }
        }
        match decoded.instruction.flow_control() {
            FlowControl::Next => {
                if let Some(next) = decoded.next_rva() {
                    queue.push((next, state));
                }
            }
            FlowControl::UnconditionalBranch => {
                let target = decoded
                    .direct_target_rva(pe)
                    .ok_or_else(|| format!("unresolved jump at {rva}"))?;
                queue.push((target, state));
            }
            FlowControl::Call if semantic_slow_path => {
                let target = decoded
                    .direct_target_rva(pe)
                    .ok_or_else(|| format!("unresolved call at {rva}"))?;
                queue.push((target, state));
            }
            FlowControl::ConditionalBranch => {
                let target = decoded
                    .direct_target_rva(pe)
                    .ok_or_else(|| format!("unresolved branch at {rva}"))?;
                let next = decoded.next_rva();
                if let Some(taken) = state
                    .as_ref()
                    .and_then(|taint| taint.known_cond(decoded.instruction.condition_code()))
                {
                    if taken {
                        queue.push((target, state));
                    } else if let Some(next) = next {
                        queue.push((next, state));
                    }
                } else {
                    queue.push((target, state.clone()));
                    if let Some(next) = next {
                        queue.push((next, state));
                    }
                }
            }
            FlowControl::IndirectBranch
                if semantic_slow_path
                    && decoded.instruction.op0_kind() == OpKind::Register
                    && let Some(taint) = state.as_ref()
                    && let Some(target_rva) = pe
                        .optional
                        .image_base
                        .checked_rva_of(Va(taint.exec.reg(decoded.instruction.op0_register())))
                    && is_executable_rva(pe, target_rva) =>
            {
                queue.push((target_rva, state));
            }
            other => {
                return Err(format!(
                    "fall-through postlude reaches {other:?} at {rva} instead of the dispatch head"
                ));
            }
        }
    }
    if let Some(bad_rva) = wrote_protected
        && !saw_movsb
    {
        return Err(format!(
            "fall-through postlude writes a protected VM register at {bad_rva}"
        ));
    }
    Ok(())
}

/// Recognizes a handler whose trace ends in the exact stack-check postlude
/// `lea tmp,[ctx+disp]; cmp vsp,tmp; ja head`, where `head` is a proven keyless
/// table-indexed dispatch and the fall-through path also reaches `head`.
///
/// `Ok(None)` means the trace does not have this shape; `Err` means it does but
/// a soundness condition failed.
fn recognize_postlude_dispatch(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
    roles: HandlerRegisterRoles,
    check: StackCheckRoles,
    direction: BytecodeDirection,
) -> Result<Option<DispatchExtractionCandidate>, String> {
    let Some(shape) = match_stack_check(trace, roles, check) else {
        return Ok(None);
    };
    let mut head_trace =
        trace_direct_jump_fragments(pe, shape.head, DirectJumpTraceLimits::default())
            .map_err(|error| error.to_string())?;
    let mut terminal = terminal_dispatches_through(&head_trace, roles.handler);
    if terminal.is_none()
        && multi_stage_codec_recovery_enabled()
        && let Some(semantic_head) =
            crate::semantic_bootstrap::semantic_handler_trace(pe, shape.head, 200_000)
        && let Some(semantic_terminal) = terminal_dispatches_through(&semantic_head, roles.handler)
    {
        head_trace = semantic_head;
        terminal = Some(semantic_terminal);
    }
    let terminal = terminal.ok_or_else(|| {
        "branch target does not terminate in a handler-register dispatch".to_owned()
    })?;
    let head_slice = backward_slice_handler_trace(
        &head_trace,
        &HandlerSliceConfig {
            live_out_registers: vec![roles.vip, roles.handler, roles.rolling_key],
            live_out_rflags: 0,
        },
    );
    let known_facts = if multi_stage_codec_recovery_enabled() {
        crate::semantic_bootstrap::analyze_trace_facts(pe, &head_trace)
    } else {
        Default::default()
    };
    let report = extract_relative_dispatch_codecs_with_terminal_cf(
        &head_trace,
        &head_slice,
        roles,
        direction,
        Some(terminal),
        "stack-check branch target is a proven table-indexed dispatch head",
        None,
        &known_facts,
    );
    let [head_candidate] = report.candidates.as_slice() else {
        return Err(format!(
            "branch target is not a unique table-indexed dispatch head ({} codecs, {} rejected)",
            report.candidates.len(),
            report.rejected_sources.len()
        ));
    };
    let mut candidate = head_candidate.clone();
    let Some(entry_table) = candidate.codec.table else {
        return Err("branch target dispatch is not table-indexed".to_owned());
    };
    if !report.rejected_sources.is_empty()
        || (!multi_stage_codec_recovery_enabled() && candidate.encoded_load != shape.head)
        || candidate.handler_rebase.is_some()
    {
        return Err("branch target is not a bare dispatch head".to_owned());
    }
    let index = head_trace
        .instructions()
        .find(|decoded| decoded.rva == candidate.encoded_load)
        .map(|decoded| canonical(decoded.instruction.op0_register()))
        .ok_or_else(|| "dispatch head load was not retained".to_owned())?;
    let table = head_trace
        .instructions()
        .find_map(|decoded| {
            table_entry_load(&decoded.instruction, roles.handler, index).map(|(table, _, _)| table)
        })
        .ok_or_else(|| "dispatch head table load was not retained".to_owned())?;
    // A local `lea table,[abs]` anchor pins the base here; its absence means the
    // base is a global live-in that the bootstrap anchor supplies and the linear
    // decoder binds later. Either way the register must still hold that base at
    // the load, so the handler, the head (up to the dispatch), and the relocation
    // fall-through must all leave the table register untouched.
    let anchor = table_anchor_before(pe, shape.head, table)?;

    let mut factory = InstructionInfoFactory::new();
    if trace
        .instructions()
        .any(|decoded| writes_register(&mut factory, &decoded.instruction, table))
    {
        return Err("handler writes the dispatch table register".to_owned());
    }
    if anchor.is_none()
        && head_trace
            .instructions()
            .any(|decoded| writes_register(&mut factory, &decoded.instruction, table))
    {
        return Err("dispatch head rewrites the global table register before dispatch".to_owned());
    }
    let protected: Vec<Register> = if multi_stage_codec_recovery_enabled() {
        vec![roles.vip, table]
    } else {
        vec![roles.vip, check.vsp, table]
    };
    region_reaches_head(pe, shape.fallthrough, shape.head, &protected)?;

    candidate.handler_rebase = anchor.map(|(base, _)| base);
    candidate.handler_rebase_rva = anchor.map(|(_, rva)| rva);
    candidate.codec.table = Some(crate::TableIndexedDispatch {
        table_base: anchor.map(|(base, _)| base),
        ..entry_table
    });
    candidate.postlude = Some(PostludeDispatch {
        stack_check_start: shape.start,
        branch: shape.branch,
        head: shape.head,
    });
    candidate.evidence.push(format!(
        "handler ends in the shared stack-check postlude; its guard branch at {} selects the proven dispatch head at {}",
        shape.branch, shape.head
    ));
    match anchor {
        Some((base, _)) => candidate.evidence.push(format!(
            "fall-through relocation path reaches the head without writing VIP, VSP, or the table register; table base {base} falls into the head"
        )),
        None => candidate.evidence.push(
            "fall-through relocation path reaches the head without writing VIP, VSP, or the table register; table base is a bootstrap-proven global live-in".to_owned(),
        ),
    }
    Ok(Some(candidate))
}

#[cfg(test)]
mod tests {
    use iced_x86::{Code, Decoder, DecoderOptions, code_asm::*};
    use vmpx_disasm::{DirectJumpFragment, DirectJumpTraceStop, DirectJumpTraceStopKind};
    use vmpx_pe::Va;

    use super::*;
    use crate::{HandlerSliceConfig, backward_slice_handler_trace};

    fn trace_from_bytes(bytes: &[u8]) -> DirectJumpTrace {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            let length = instruction.len();
            instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + length].to_vec(),
                instruction,
            });
        }
        let terminal = instructions.last().expect("at least one instruction");
        let terminal_rva = terminal.rva;
        let end = terminal.next_rva().expect("small end RVA");
        DirectJumpTrace {
            entry: Rva(0x1000),
            decoded_instructions: instructions.len(),
            fragments: vec![DirectJumpFragment {
                start: Rva(0x1000),
                end,
                instructions,
                next_fragment: None,
            }],
            conditional_continuations: Vec::new(),
            stop: DirectJumpTraceStop {
                kind: DirectJumpTraceStopKind::IndirectBranch,
                at: terminal_rva,
                direct_target: None,
                fallthrough: None,
                detail: None,
            },
        }
    }

    fn report_from_assembler(mut assembler: CodeAssembler) -> DispatchExtractionReport {
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble handler");
        let trace = trace_from_bytes(&bytes);
        let slice = backward_slice_handler_trace(
            &trace,
            &HandlerSliceConfig {
                live_out_registers: vec![
                    Register::R11,
                    Register::R14,
                    Register::R15,
                    Register::RBP,
                ],
                live_out_rflags: 0,
            },
        );
        extract_relative_dispatch_codecs(
            &trace,
            &slice,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
        )
    }

    #[test]
    fn extracts_relative_dispatch_codec_from_data_flow() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(r10d, dword_ptr(r15)).expect("encode load");
        assembler.add(r15, 4).expect("encode VIP advance");
        assembler.xor(r10d, ebp).expect("encode key mix");
        assembler.ror(r10d, 1).expect("encode rotate");
        assembler.neg(r10d).expect("encode negate");
        assembler
            .add(r10d, 0x7638_338D)
            .expect("encode constant add");
        assembler
            .xor(r10d, 0x76DF_F93A)
            .expect("encode constant xor");
        assembler.push(rbp).expect("encode key save");
        assembler
            .xor(dword_ptr(rsp), r10d)
            .expect("encode partial key update");
        assembler.pop(rbp).expect("encode key restore");
        assembler
            .movsxd(r10, r10d)
            .expect("encode displacement extension");
        assembler
            .add(r14, r10)
            .expect("encode relative handler update");
        assembler.jmp(r14).expect("encode indirect dispatch");
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble handler");
        let trace = trace_from_bytes(&bytes);
        let slice = backward_slice_handler_trace(
            &trace,
            &HandlerSliceConfig {
                live_out_registers: vec![
                    Register::R11,
                    Register::R14,
                    Register::R15,
                    Register::RBP,
                ],
                live_out_rflags: 0,
            },
        );
        let report = extract_relative_dispatch_codecs(
            &trace,
            &slice,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
        );

        assert!(report.rejected_sources.is_empty());
        let candidate = report.candidates.first().expect("one dispatch candidate");
        assert_eq!(report.candidates.len(), 1);
        assert_eq!(candidate.vip_delta, 4);
        assert_eq!(candidate.confidence, 100);
        assert_eq!(
            candidate.codec.displacement.input_key_operation,
            Some(KeyOperation::Xor)
        );
        assert_eq!(
            candidate.codec.displacement.update_key_operation,
            Some(KeyOperation::Xor)
        );
        assert_eq!(
            candidate.codec.displacement.transforms.transforms,
            vec![
                Transform {
                    op: TransformOp::Ror,
                    width: BitWidth::W32,
                    operand: 1,
                },
                Transform {
                    op: TransformOp::Neg,
                    width: BitWidth::W32,
                    operand: 0,
                },
                Transform {
                    op: TransformOp::Add,
                    width: BitWidth::W32,
                    operand: 0x7638_338D,
                },
                Transform {
                    op: TransformOp::Xor,
                    width: BitWidth::W32,
                    operand: 0x76DF_F93A,
                },
            ]
        );
    }

    fn conditional_trace(bytes: &[u8]) -> DirectJumpTrace {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            let length = instruction.len();
            instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + length].to_vec(),
                instruction,
            });
        }
        let terminal = instructions.last().expect("at least one instruction");
        let terminal_rva = terminal.rva;
        let fallthrough = terminal.next_rva().expect("small end RVA");
        DirectJumpTrace {
            entry: Rva(0x1000),
            decoded_instructions: instructions.len(),
            fragments: vec![DirectJumpFragment {
                start: Rva(0x1000),
                end: fallthrough,
                instructions,
                next_fragment: None,
            }],
            conditional_continuations: Vec::new(),
            stop: DirectJumpTraceStop {
                kind: DirectJumpTraceStopKind::ConditionalBranch,
                at: terminal_rva,
                direct_target: Some(Rva(0x2000)),
                fallthrough: Some(fallthrough),
                detail: None,
            },
        }
    }

    const STACK_CHECK_ROLES: HandlerRegisterRoles = HandlerRegisterRoles {
        vip: Register::R15,
        rolling_key: Register::RCX,
        handler: Register::R14,
    };
    const STACK_CHECK: StackCheckRoles = StackCheckRoles {
        vsp: Register::RBP,
        context_base: Register::RSP,
    };

    #[test]
    fn stack_check_tolerates_dead_flag_junk_between_lea_and_cmp() {
        // `lea tmp,[ctx+disp]; cmp vip,rsp (dead junk); clc; cmp vsp,tmp; ja head`
        let mut a = CodeAssembler::new(64).expect("x64 assembler");
        a.lea(rax, qword_ptr(rsp + 0x180)).expect("stack-guard lea");
        a.cmp(r15, rsp).expect("dead flag-only junk cmp");
        a.clc().expect("flag junk");
        a.cmp(rbp, rax).expect("real vsp vs guard compare");
        a.ja(0x1_4000_2000_u64).expect("stack-check branch");
        let bytes = a.assemble(0x1_4000_1000).expect("assemble");
        let shape = match_stack_check(&conditional_trace(&bytes), STACK_CHECK_ROLES, STACK_CHECK)
            .expect("stack-check shape recovered despite the junk cmp");
        assert_eq!(shape.head, Rva(0x2000));
    }

    #[test]
    fn stack_check_accepts_the_inverted_guard_polarity() {
        // `jbe` jumps to the OVERFLOW path, so the dispatch head is the
        // fall-through. 91 of 122 handler-spec stalls were refused on this.
        for (sense, target_is_head) in [("ja", true), ("jae", true), ("jb", false), ("jbe", false)]
        {
            let mut a = CodeAssembler::new(64).expect("x64 assembler");
            a.lea(rax, qword_ptr(rsp + 0x180)).expect("stack-guard lea");
            a.cmp(rbp, rax).expect("vsp vs guard compare");
            match sense {
                "ja" => a.ja(0x1_4000_2000_u64),
                "jae" => a.jae(0x1_4000_2000_u64),
                "jb" => a.jb(0x1_4000_2000_u64),
                _ => a.jbe(0x1_4000_2000_u64),
            }
            .expect("stack-check branch");
            let bytes = a.assemble(0x1_4000_1000).expect("assemble");
            let trace = conditional_trace(&bytes);
            let expected_head = if target_is_head {
                trace.stop.direct_target.expect("target")
            } else {
                trace.stop.fallthrough.expect("fall-through")
            };
            let shape = match_stack_check(&trace, STACK_CHECK_ROLES, STACK_CHECK)
                .unwrap_or_else(|| panic!("{sense} guard must match"));
            assert_eq!(shape.head, expected_head, "{sense}");
            assert_ne!(shape.fallthrough, shape.head, "{sense}");
        }
    }

    /// A branch that is not an unsigned limit compare is still refused, so the
    /// polarity widening did not become "any conditional branch".
    #[test]
    fn stack_check_still_rejects_an_unrelated_condition() {
        for build in [0_u8, 1] {
            let mut a = CodeAssembler::new(64).expect("x64 assembler");
            a.lea(rax, qword_ptr(rsp + 0x180)).expect("stack-guard lea");
            a.cmp(rbp, rax).expect("vsp vs guard compare");
            if build == 0 {
                a.jne(0x1_4000_2000_u64).expect("branch");
            } else {
                a.jg(0x1_4000_2000_u64).expect("branch");
            }
            let bytes = a.assemble(0x1_4000_1000).expect("assemble");
            assert!(
                match_stack_check(&conditional_trace(&bytes), STACK_CHECK_ROLES, STACK_CHECK)
                    .is_none()
            );
        }
    }

    #[test]
    fn stack_check_rejects_register_write_between_lea_and_cmp() {
        // A real register write (not flag-only) must still break the match.
        let mut a = CodeAssembler::new(64).expect("x64 assembler");
        a.lea(rax, qword_ptr(rsp + 0x180)).expect("stack-guard lea");
        a.add(rbx, 1).expect("register write clobbers the tolerance");
        a.cmp(rbp, rax).expect("real compare");
        a.ja(0x1_4000_2000_u64).expect("stack-check branch");
        let bytes = a.assemble(0x1_4000_1000).expect("assemble");
        assert!(match_stack_check(&conditional_trace(&bytes), STACK_CHECK_ROLES, STACK_CHECK).is_none());
    }

    #[test]
    fn stack_check_allows_handler_register_as_guard_scratch() {
        // VMProtect may reuse the handler register as the guard scratch: the
        // handler is dead across the postlude (the table-indexed head reloads
        // it), so `lea handler,[ctx+disp]; cmp vsp,handler; ja head` is sound.
        let mut a = CodeAssembler::new(64).expect("x64 assembler");
        a.lea(r14, qword_ptr(rsp + 0x180)).expect("guard lea into handler");
        a.cmp(rbp, r14).expect("vsp vs guard compare");
        a.ja(0x1_4000_2000_u64).expect("stack-check branch");
        let bytes = a.assemble(0x1_4000_1000).expect("assemble");
        let shape = match_stack_check(&conditional_trace(&bytes), STACK_CHECK_ROLES, STACK_CHECK)
            .expect("handler-register guard scratch is accepted");
        assert_eq!(shape.head, Rva(0x2000));
    }

    #[test]
    fn stack_check_rejects_vip_or_vsp_as_guard_scratch() {
        // The guard scratch must never alias VIP or VSP: both are live VM state
        // that has to survive the postlude into the dispatch head.
        for scratch in [r15, rbp] {
            let mut a = CodeAssembler::new(64).expect("x64 assembler");
            a.lea(scratch, qword_ptr(rsp + 0x180)).expect("guard lea");
            a.cmp(rbp, scratch).expect("vsp vs guard compare");
            a.ja(0x1_4000_2000_u64).expect("stack-check branch");
            let bytes = a.assemble(0x1_4000_1000).expect("assemble");
            assert!(
                match_stack_check(&conditional_trace(&bytes), STACK_CHECK_ROLES, STACK_CHECK)
                    .is_none(),
                "guard scratch aliasing a live VM register must fail closed"
            );
        }
    }

    #[test]
    fn recovers_static_handler_anchor_before_dispatch() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler
            .lea(r14, qword_ptr(0x1800_u64))
            .expect("static handler anchor");
        assembler.mov(r10d, dword_ptr(r15)).expect("encoded load");
        assembler.add(r15, 4).expect("VIP advance");
        assembler.xor(r10d, ebp).expect("input-key mix");
        assembler.push(rbp).expect("save full key");
        assembler
            .xor(dword_ptr(rsp), r10d)
            .expect("partial key update");
        assembler.pop(rbp).expect("restore full key");
        assembler.movsxd(r10, r10d).expect("sign extension");
        assembler.add(r14, r10).expect("handler update");
        assembler
            .xor(r10d, r10d)
            .expect("post-handler displacement clobber");
        assembler
            .mov(byte_ptr(rsp + r10), 0)
            .expect("retain the post-handler clobber");
        assembler.jmp(r14).expect("dispatch");

        let report = report_from_assembler(assembler);
        let [candidate] = report.candidates.as_slice() else {
            panic!("expected one candidate: {report:?}");
        };
        assert_eq!(candidate.handler_rebase, Some(Va(0x1800)));
        assert!(candidate.handler_rebase_rva.is_some());
    }

    #[test]
    fn rejects_displaced_segmented_and_address_truncated_sources() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler
            .mov(r10d, dword_ptr(r15 + 4))
            .expect("displaced source");
        assembler
            .mov(r10d, dword_ptr(r15).fs())
            .expect("segmented source");
        assembler
            .mov(r10d, dword_ptr(r15d))
            .expect("address-truncated source");
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble sources");
        let trace = trace_from_bytes(&bytes);
        let instructions = trace.instructions().collect::<Vec<_>>();

        assert_eq!(instructions.len(), 3);
        assert!(
            instructions
                .iter()
                .all(|decoded| !is_source_load(&decoded.instruction, Register::R15))
        );
    }

    #[test]
    fn rejects_partial_vip_adjustment() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(r10d, dword_ptr(r15)).expect("source");
        assembler.add(r15d, 4).expect("truncated VIP advance");
        assembler.xor(r10d, ebp).expect("key mix");
        assembler.neg(r10d).expect("transform");
        assembler.push(rbp).expect("key save");
        assembler.xor(dword_ptr(rsp), r10d).expect("key update");
        assembler.pop(rbp).expect("key restore");
        assembler.movsxd(r10, r10d).expect("sign extension");
        assembler.add(r14, r10).expect("handler update");
        assembler.jmp(r14).expect("dispatch");
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble handler");
        let trace = trace_from_bytes(&bytes);
        let slice = backward_slice_handler_trace(
            &trace,
            &HandlerSliceConfig {
                live_out_registers: vec![
                    Register::R11,
                    Register::R14,
                    Register::R15,
                    Register::RBP,
                ],
                live_out_rflags: 0,
            },
        );
        let report = extract_relative_dispatch_codecs(
            &trace,
            &slice,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
        );

        assert!(report.candidates.is_empty());
        assert!(
            report
                .rejected_sources
                .iter()
                .any(|rejection| rejection.reason.contains("full-width"))
        );
    }

    #[test]
    fn rejects_key_update_before_mix_and_duplicate_updates() {
        for duplicate in [false, true] {
            let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
            assembler.mov(r10, qword_ptr(r15)).expect("source");
            assembler.add(r15, 8).expect("VIP advance");
            if duplicate {
                assembler.xor(r10, rbp).expect("input-key mix");
                assembler.xor(rbp, r10).expect("first key update");
                assembler.add(rbp, r10).expect("second key update");
            } else {
                assembler.xor(rbp, r10).expect("early key update");
                assembler.xor(r10, rbp).expect("late input-key mix");
            }
            assembler.add(r14, r10).expect("handler update");
            assembler.jmp(r14).expect("dispatch");

            let report = report_from_assembler(assembler);
            assert!(report.candidates.is_empty());
        }
    }

    #[test]
    fn rejects_wide_sign_extension_and_pre_source_handler_write() {
        let mut wide_extension = CodeAssembler::new(64).expect("x64 assembler");
        wide_extension.mov(r10w, word_ptr(r15)).expect("source");
        wide_extension.add(r15, 2).expect("VIP advance");
        wide_extension.xor(r10w, bp).expect("input-key mix");
        wide_extension.push(rbp).expect("key save");
        wide_extension.xor(word_ptr(rsp), r10w).expect("key update");
        wide_extension.pop(rbp).expect("key restore");
        wide_extension
            .movsxd(r10, r10d)
            .expect("incorrect wide sign extension");
        wide_extension.add(r14, r10).expect("handler update");
        wide_extension.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(wide_extension).candidates.is_empty());

        let mut handler_write = CodeAssembler::new(64).expect("x64 assembler");
        handler_write.inc(r14).expect("pre-source handler write");
        handler_write.mov(r10, qword_ptr(r15)).expect("source");
        handler_write.add(r15, 8).expect("VIP advance");
        handler_write.xor(r10, rbp).expect("input-key mix");
        handler_write.xor(rbp, r10).expect("key update");
        handler_write.add(r14, r10).expect("handler update");
        handler_write.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(handler_write).candidates.is_empty());
    }

    #[test]
    fn recognizes_table_indexed_keyless_dispatch() {
        // movzx op,[vip]; vip+=1; movsxd handler,[table+op*4]; handler+=table.
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler
            .lea(r11, qword_ptr(0x1800_u64))
            .expect("static table anchor");
        assembler
            .movzx(eax, byte_ptr(r15))
            .expect("zero-extended opcode load");
        assembler.add(r15, 1).expect("VIP advance");
        assembler
            .movsxd(r14, dword_ptr(r11 + rax * 4))
            .expect("sign-extended table entry load");
        assembler.add(r14, r11).expect("handler base addition");
        assembler.jmp(r14).expect("indirect dispatch");

        let report = report_from_assembler(assembler);
        let [candidate] = report.candidates.as_slice() else {
            panic!("expected one table-indexed candidate: {report:?}");
        };
        let table = candidate.codec.table.as_ref().expect("table-indexed dispatch");
        assert_eq!(table.opcode_width, BitWidth::W8);
        assert_eq!(table.entry_width, BitWidth::W32);
        assert_eq!(table.stride, 4);
        assert_eq!(table.table_base, Some(Va(0x1800)));
        assert_eq!(candidate.vip_delta, 1);
        assert_eq!(candidate.handler_rebase, Some(Va(0x1800)));
        assert!(candidate.codec.displacement.input_key_operation.is_none());
        assert!(candidate.codec.displacement.update_key_operation.is_none());
        assert!(
            candidate
                .codec
                .displacement
                .transforms
                .transforms
                .is_empty()
        );
    }

    #[test]
    fn rejects_unsound_table_indexed_dispatch_shapes() {
        // A sign-extended opcode would corrupt the unsigned table index.
        let mut signed_opcode = CodeAssembler::new(64).expect("x64 assembler");
        signed_opcode
            .lea(r11, qword_ptr(0x1800_u64))
            .expect("anchor");
        signed_opcode
            .movsx(eax, byte_ptr(r15))
            .expect("sign-extended opcode");
        signed_opcode.add(r15, 1).expect("VIP advance");
        signed_opcode
            .movsxd(r14, dword_ptr(r11 + rax * 4))
            .expect("table entry load");
        signed_opcode.add(r14, r11).expect("handler base addition");
        signed_opcode.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(signed_opcode).candidates.is_empty());

        // The table load must be indexed by the decoded opcode register.
        let mut wrong_index = CodeAssembler::new(64).expect("x64 assembler");
        wrong_index.lea(r11, qword_ptr(0x1800_u64)).expect("anchor");
        wrong_index.movzx(eax, byte_ptr(r15)).expect("opcode load");
        wrong_index.add(r15, 1).expect("VIP advance");
        wrong_index
            .movsxd(r14, dword_ptr(r11 + rcx * 4))
            .expect("mis-indexed table load");
        wrong_index.add(r14, r11).expect("handler base addition");
        wrong_index.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(wrong_index).candidates.is_empty());

        // A dense signed table requires the stride to equal the entry width.
        let mut wrong_stride = CodeAssembler::new(64).expect("x64 assembler");
        wrong_stride
            .lea(r11, qword_ptr(0x1800_u64))
            .expect("anchor");
        wrong_stride.movzx(eax, byte_ptr(r15)).expect("opcode load");
        wrong_stride.add(r15, 1).expect("VIP advance");
        wrong_stride
            .movsxd(r14, dword_ptr(r11 + rax * 2))
            .expect("mismatched-stride table load");
        wrong_stride.add(r14, r11).expect("handler base addition");
        wrong_stride.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(wrong_stride).candidates.is_empty());
    }

    #[test]
    fn rejects_pre_source_key_write_and_post_extension_high_byte_write() {
        let mut key_write = CodeAssembler::new(64).expect("x64 assembler");
        key_write.not(rbp).expect("pre-source key mutation");
        key_write.mov(r10, qword_ptr(r15)).expect("source");
        key_write.add(r15, 8).expect("VIP advance");
        key_write.xor(r10, rbp).expect("input-key mix");
        key_write.xor(rbp, r10).expect("key update");
        key_write.add(r14, r10).expect("handler update");
        key_write.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(key_write).candidates.is_empty());

        let mut high_byte = CodeAssembler::new(64).expect("x64 assembler");
        high_byte.movzx(eax, byte_ptr(r15)).expect("byte source");
        high_byte.inc(r15).expect("VIP advance");
        high_byte.xor(al, bpl).expect("input-key mix");
        high_byte.xor(bpl, al).expect("key update");
        high_byte.movsx(rax, al).expect("exact sign extension");
        high_byte.mov(ah, 1).expect("high-byte clobber");
        high_byte.add(r14, rax).expect("handler update");
        high_byte.jmp(r14).expect("dispatch");
        assert!(report_from_assembler(high_byte).candidates.is_empty());
    }

    fn decode_one(mut assembler: CodeAssembler) -> iced_x86::Instruction {
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble one");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert_ne!(instruction.code(), Code::INVALID);
        instruction
    }

    /// Each provable constant self-offset of the VIP register yields its exact
    /// signed byte delta, so the cursor advance is accounted precisely.
    #[test]
    fn vip_self_offset_delta_accounts_each_constant_self_offset() {
        let add = |mut a: CodeAssembler| {
            a.add(r15, 4).expect("add");
            a
        };
        let sub = |mut a: CodeAssembler| {
            a.sub(r15, 8).expect("sub");
            a
        };
        let inc = |mut a: CodeAssembler| {
            a.inc(r15).expect("inc");
            a
        };
        let dec = |mut a: CodeAssembler| {
            a.dec(r15).expect("dec");
            a
        };
        let lea_pos = |mut a: CodeAssembler| {
            a.lea(r15, qword_ptr(r15 + 4)).expect("lea+");
            a
        };
        let lea_neg = |mut a: CodeAssembler| {
            a.lea(r15, qword_ptr(r15 - 8)).expect("lea-");
            a
        };
        let one = |build: &dyn Fn(CodeAssembler) -> CodeAssembler| {
            build(CodeAssembler::new(64).expect("asm"))
        };
        assert_eq!(vip_self_offset_delta(&decode_one(one(&add)), Register::R15), Some(4));
        assert_eq!(vip_self_offset_delta(&decode_one(one(&sub)), Register::R15), Some(-8));
        assert_eq!(vip_self_offset_delta(&decode_one(one(&inc)), Register::R15), Some(1));
        assert_eq!(vip_self_offset_delta(&decode_one(one(&dec)), Register::R15), Some(-1));
        assert_eq!(vip_self_offset_delta(&decode_one(one(&lea_pos)), Register::R15), Some(4));
        assert_eq!(vip_self_offset_delta(&decode_one(one(&lea_neg)), Register::R15), Some(-8));
    }

    /// FAIL-CLOSED: a VIP write that is NOT a provable constant self-offset — a
    /// value-carrying `mov`, an index-register `lea`, or a sub-64-bit write — is
    /// unmodelled, so the gate returns `None` and the caller keeps its stall. A
    /// wrong classification here is the only way a pre-source write could
    /// false-recover, so this is the soundness boundary.
    #[test]
    fn vip_self_offset_delta_rejects_unmodelled_writes() {
        let mov_reg = {
            let mut a = CodeAssembler::new(64).expect("asm");
            a.mov(r15, rax).expect("mov vip,reg");
            a
        };
        let mov_imm = {
            let mut a = CodeAssembler::new(64).expect("asm");
            a.mov(r15, 0x1234i64).expect("mov vip,imm");
            a
        };
        let lea_indexed = {
            let mut a = CodeAssembler::new(64).expect("asm");
            a.lea(r15, qword_ptr(r15 + rax)).expect("indexed lea");
            a
        };
        let lea_other_base = {
            let mut a = CodeAssembler::new(64).expect("asm");
            a.lea(r15, qword_ptr(rax + 4)).expect("other-base lea");
            a
        };
        let sub_word = {
            let mut a = CodeAssembler::new(64).expect("asm");
            a.sub(r15w, 4i32).expect("16-bit sub");
            a
        };
        for assembler in [mov_reg, mov_imm, lea_indexed, lea_other_base, sub_word] {
            assert_eq!(
                vip_self_offset_delta(&decode_one(assembler), Register::R15),
                None,
                "an unmodelled VIP write must fail closed"
            );
        }
    }
}
