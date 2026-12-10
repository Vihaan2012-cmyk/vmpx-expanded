use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{InstructionInfoFactory, Mnemonic, OpAccess, OpKind};
use serde::Serialize;
use vmpx_disasm::DirectJumpTrace;
use vmpx_pe::Rva;

use crate::{
    BytecodeDirection, HandlerRegisterRoles, KeyedTransformCodec, NativeBackwardSlice,
    TransformChain,
    dispatch_extract::{
        canonical, instruction_writes_value, is_active, is_source_load,
        key_operation, recover_key_updates, same_register_value, signed_immediate,
        source_load_width, vip_self_offset_delta, writes_register,
    },
};

/// Sites inside `active` where `register` is written but the value written is
/// DEAD: a later instruction in the interval overwrites the whole register
/// before anything reads it.
///
/// VMProtect pads handlers with writes whose results never reach a consumer.
/// Refusing a codec because of one discards a handler that is otherwise fully
/// recovered, and the pad is identifiable rather than guessed at: the overwrite
/// has to be present in the same interval, and a read between the two -- which
/// includes a read-modify-write like `add key, imm` -- means the first value
/// did reach a consumer and the site is not dead.
///
/// A sub-32-bit destination is never a kill: writing `ax` or `al` preserves the
/// rest of the register, while any write of 32 bits or more fully defines the
/// 64-bit container on x86-64.
fn dead_write_sites(
    active: &[&vmpx_disasm::DecodedInstruction],
    register: iced_x86::Register,
    width: crate::BitWidth,
) -> BTreeSet<Rva> {
    let mut dead = BTreeSet::new();
    let mut factory = InstructionInfoFactory::new();
    for (index, decoded) in active.iter().enumerate() {
        if !writes_register(&mut factory, &decoded.instruction, register) {
            continue;
        }
        for later in active.iter().skip(index + 1) {
            // Checked BEFORE the overwrite test, so a read-modify-write stops
            // the walk instead of counting as a kill.
            if reads_register_value(&mut factory, &later.instruction, register, width) {
                break;
            }
            let kills = later.instruction.op0_kind() == OpKind::Register
                && canonical(later.instruction.op0_register()) == canonical(register)
                && later.instruction.op0_register().size() >= 4;
            if kills {
                dead.insert(decoded.rva);
                break;
            }
        }
    }
    dead
}

/// Sites inside `active` where `register` is written while SPILLED, and whose
/// writes therefore do not change its value.
///
/// VMProtect borrows a role register rather than finding a free one: it pushes
/// the register, uses it as scratch, and pops it back. Measured on handler
/// 0x37A9C5E85, which blocks more entries than any other:
///
/// ```text
///     xor bl,r11b     ; the real rolling-key update
///     push rbx        ; key spilled
///     mov ebx,r11d    ; register borrowed as scratch  <- refused here
///     cmp ebx,4
/// ```
///
/// The scratch write is real, but the pop restores the spilled value, so the
/// key is intact afterwards and the codec is still recoverable. Without this the
/// extractor refuses the whole handler over an obfuscation that changes nothing.
///
/// Two conditions make the bracket a proof rather than a guess, and both are
/// visible in the instruction list:
///
/// - The matching `pop` must be present at the same stack depth. A trace that
///   stops before the pop proves no restore, so nothing is allowed and the
///   original refusal stands.
///
///   MEASURED: on systems.xpl this is currently always the case, so the whole
///   check is worth +0 — N1 699/814 and every stall count identical, the
///   "unmodelled write" refusal still firing 80 times. The handler traces stop
///   at a `ConditionalBranch` (`DirectJumpTraceStopKind::ConditionalBranch`)
///   before reaching the pop. It is kept because it is the half of the fix that
///   is sound on its own; it pays nothing until the trace continues past a
///   conditional branch, which is the other half.
/// - Nothing between them may write memory. `push r8 / xor [rsp],r10d / pop r8`
///   is a VMProtect register update written through the stack slot: the pop
///   then restores a DIFFERENT value. Refusing on any intervening memory write
///   keeps that case out, at the cost of a few brackets that were in fact safe.
fn spilled_write_sites(
    active: &[&vmpx_disasm::DecodedInstruction],
    register: iced_x86::Register,
) -> BTreeSet<Rva> {
    let mut allowed = BTreeSet::new();
    let mut factory = InstructionInfoFactory::new();
    // Stack depth in pushed slots, and the depth each unmatched `push <register>`
    // was taken at, so a nested spill of another register cannot close ours.
    let mut depth: i64 = 0;
    let mut open: Vec<(usize, i64)> = Vec::new();
    let mut wrote_memory_since: Vec<bool> = Vec::new();
    for (index, decoded) in active.iter().enumerate() {
        let instruction = &decoded.instruction;
        let is_register_operand = instruction.op0_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == register;
        // A nested `push` cannot reach our slot: it writes at a stack depth
        // BELOW the one we are holding, by construction. Excluding the two
        // stack mnemonics from the dirty test is therefore exact, not a
        // relaxation -- and without it a spill that merely has another register
        // saved inside it is rejected.
        let stack_op = matches!(instruction.mnemonic(), Mnemonic::Push | Mnemonic::Pop);
        if !stack_op && instruction_writes_memory(&mut factory, instruction) {
            for flag in &mut wrote_memory_since {
                *flag = true;
            }
        }
        match instruction.mnemonic() {
            Mnemonic::Push => {
                depth += 1;
                if is_register_operand {
                    open.push((index, depth));
                    wrote_memory_since.push(false);
                }
            }
            Mnemonic::Pop => {
                if is_register_operand && open.last().is_some_and(|(_, at)| *at == depth) {
                    let (start, _) = open.pop().expect("checked above");
                    let dirty = wrote_memory_since.pop().expect("paired with open");
                    if !dirty {
                        for site in &active[start + 1..index] {
                            allowed.insert(site.rva);
                        }
                    }
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    allowed
}

/// Whether the instruction writes to any memory operand.
fn instruction_writes_memory(
    factory: &mut InstructionInfoFactory,
    instruction: &iced_x86::Instruction,
) -> bool {
    factory
        .info(instruction)
        .used_memory()
        .iter()
        .any(|memory| {
            matches!(
                memory.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            )
        })
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct KeyedOperandCodecCandidate {
    pub encoded_load: Rva,
    pub decoded_register: String,
    #[serde(skip)]
    pub decoded_register_id: iced_x86::Register,
    pub full_register_value_proven: bool,
    pub vip_delta: i64,
    pub key_update: Rva,
    pub first_consumer: Option<Rva>,
    pub codec: KeyedTransformCodec,
    pub confidence: u8,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct KeyedOperandCodecRejection {
    pub encoded_load: Rva,
    pub reason: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct KeyedOperandCodecReport {
    pub schema_version: u32,
    pub candidates: Vec<KeyedOperandCodecCandidate>,
    pub rejected_sources: Vec<KeyedOperandCodecRejection>,
}

fn reads_register_value(
    factory: &mut InstructionInfoFactory,
    instruction: &iced_x86::Instruction,
    register: iced_x86::Register,
    width: crate::BitWidth,
) -> bool {
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            same_register_value(used.register(), register, width)
                && matches!(
                    used.access(),
                    OpAccess::Read
                        | OpAccess::CondRead
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
        })
}

/// Keyless operand: a raw `mov`/`movzx` of `[vip]` whose register is never
/// written before its first consumer and whose VIP advance equals its width.
fn register_is_zero_before(
    prefix: &[&vmpx_disasm::DecodedInstruction],
    register: iced_x86::Register,
) -> bool {
    let target = canonical(register);
    let mut const_regs: BTreeMap<iced_x86::Register, u64> = BTreeMap::new();
    let mut factory = InstructionInfoFactory::new();
    for decoded in prefix {
        let instruction = &decoded.instruction;
        match instruction.mnemonic() {
            Mnemonic::Mov
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() >= 4 =>
            {
                if let Some(imm) = signed_immediate(instruction, 1) {
                    let val = if instruction.op0_register().size() == 4 {
                        u64::from(u32::try_from(imm.cast_unsigned() & u64::from(u32::MAX)).unwrap_or(0))
                    } else {
                        imm.cast_unsigned()
                    };
                    const_regs.insert(canonical(instruction.op0_register()), val);
                    continue;
                }
            }
            Mnemonic::Bswap
                if instruction.op0_kind() == OpKind::Register
                    && let Some(&val) = const_regs.get(&canonical(instruction.op0_register())) =>
            {
                let swapped = if instruction.op0_register().size() == 4 {
                    u64::from((val as u32).swap_bytes())
                } else {
                    val.swap_bytes()
                };
                const_regs.insert(canonical(instruction.op0_register()), swapped);
                continue;
            }
            Mnemonic::Cdqe => {
                if let Some(&val) = const_regs.get(&iced_x86::Register::RAX) {
                    const_regs.insert(iced_x86::Register::RAX, ((val as u32) as i32) as i64 as u64);
                } else {
                    const_regs.remove(&iced_x86::Register::RAX);
                }
                continue;
            }
            Mnemonic::Xor | Mnemonic::Sub
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op0_register() == instruction.op1_register()
                    && instruction.op0_register().size() >= 4 =>
            {
                const_regs.insert(canonical(instruction.op0_register()), 0);
                continue;
            }
            _ => {}
        }
        for used in factory.info(instruction).used_registers() {
            if matches!(
                used.access(),
                iced_x86::OpAccess::Write
                    | iced_x86::OpAccess::CondWrite
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            ) {
                const_regs.remove(&canonical(used.register()));
            }
        }
    }
    const_regs.get(&target) == Some(&0)
}

fn attempt_keyless_operand(
    active: &[&vmpx_disasm::DecodedInstruction],
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    mut vip_delta: i64,
    zeroed_before_source: bool,
    facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> Result<KeyedOperandCodecCandidate, String> {
    let source = active
        .first()
        .copied()
        .ok_or_else(|| "empty VIP-load interval".to_owned())?;
    let zero_accum = zeroed_before_source
        && (matches!(
            source.instruction.mnemonic(),
            Mnemonic::Add | Mnemonic::Xor | Mnemonic::Or
        ) || (source.instruction.mnemonic() == Mnemonic::Adc
            && facts.known_cf.get(&source.rva) == Some(&false)));
    if !zero_accum
        && !matches!(
            source.instruction.mnemonic(),
            Mnemonic::Mov | Mnemonic::Movzx
        )
    {
        return Err("keyless operand load is not a raw mov/movzx".to_owned());
    }
    let destination = source.instruction.op0_register();
    let width = source_load_width(&source.instruction)
        .ok_or_else(|| "unsupported operand width".to_owned())?;
    let full_register_value_proven = if zero_accum {
        true
    } else {
        match source.instruction.mnemonic() {
            Mnemonic::Movzx => destination.size() >= 4,
            _ => {
                destination.size() == 8 && width == crate::BitWidth::W64
                    || destination.size() == 4 && width == crate::BitWidth::W32
            }
        }
    };
    let mut factory = InstructionInfoFactory::new();
    let mut first_consumer = None;
    for decoded in active.iter().skip(1) {
        let instruction = &decoded.instruction;
        if instruction.op0_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == canonical(roles.vip)
            && let Some(delta) = crate::dispatch_extract::vip_advance_delta(
                instruction,
                roles.vip,
                facts.known_cf.get(&decoded.rva).copied(),
                facts.known_regs_before.get(&decoded.rva),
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
        if first_consumer.is_none() {
            if reads_register_value(&mut factory, instruction, destination, width) {
                first_consumer = Some(decoded.rva);
            } else if instruction_writes_value(&mut factory, instruction, destination, width) {
                return Err(format!(
                    "raw operand is overwritten before its first consumer at {}",
                    decoded.rva
                ));
            }
        }
    }
    if first_consumer.is_none() {
        return Err("raw operand has no live consumer".to_owned());
    }
    // The only thing the direction changes is which way the VIP then moves;
    // the keyed extractor below computes exactly this and always has.
    let expected_vip_delta = match direction {
        BytecodeDirection::Ascending => i64::from(width.bytes()),
        BytecodeDirection::Descending => -i64::from(width.bytes()),
        BytecodeDirection::StateDependent | BytecodeDirection::Unknown => {
            return Err("bytecode direction is not concrete".to_owned());
        }
    };
    if vip_delta != expected_vip_delta {
        return Err(format!(
            "VIP delta {vip_delta} does not match raw width {} for a {direction:?} stream",
            width.bytes()
        ));
    }
    Ok(KeyedOperandCodecCandidate {
        encoded_load: source.rva,
        decoded_register: format!("{destination:?}"),
        decoded_register_id: destination,
        full_register_value_proven,
        vip_delta,
        key_update: source.rva,
        first_consumer,
        codec: KeyedTransformCodec {
            width,
            input_key_operation: None,
            input_key_on_left: false,
            transforms: TransformChain {
                transforms: Vec::new(),
            },
            update_key_operation: None,
        },
        confidence: 100,
        evidence: vec![
            format!("raw {width:?} load from the recovered VIP register"),
            "operand register is untouched until its first consumer".to_owned(),
            format!("VIP advances by {vip_delta} bytes"),
            "keyless dispatch: no rolling key participates in the operand".to_owned(),
        ],
    })
}

#[allow(clippy::too_many_lines)]
fn attempt_operand(
    active: &[&vmpx_disasm::DecodedInstruction],
    roles: HandlerRegisterRoles,
    direction: BytecodeDirection,
    mut vip_delta: i64,
    zeroed_before_source: bool,
    facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> Result<KeyedOperandCodecCandidate, String> {
    let source = active
        .first()
        .copied()
        .ok_or_else(|| "empty VIP-load interval".to_owned())?;
    let destination = source.instruction.op0_register();
    let target = canonical(destination);
    let width = source_load_width(&source.instruction)
        .ok_or_else(|| "unsupported operand width".to_owned())?;
    let updates = recover_key_updates(active, roles.rolling_key, target, width);
    let [update] = updates.as_slice() else {
        return Err(format!(
            "expected one rolling-key update in the load interval, recovered {}",
            updates.len()
        ));
    };
    let update_key_operation = update.operation;
    let key_update = update.evidence_rva;
    let update_index = active
        .iter()
        .position(|decoded| decoded.rva == key_update)
        .ok_or_else(|| "rolling-key update is outside its load interval".to_owned())?;
    let mut input_key_operation = None;
    let mut input_key_index = None;
    let mut transforms = Vec::new();
    let mut last_transform_index = None;
    let mut factory = InstructionInfoFactory::new();
    let zero_accum = zeroed_before_source
        && (matches!(
            source.instruction.mnemonic(),
            Mnemonic::Add | Mnemonic::Xor | Mnemonic::Or
        ) || (source.instruction.mnemonic() == Mnemonic::Adc
            && facts.known_cf.get(&source.rva) == Some(&false)));
    if !zero_accum
        && matches!(
            source.instruction.mnemonic(),
            Mnemonic::Add | Mnemonic::Xor | Mnemonic::Or
        )
    {
        return Err("mutated operand load destination is not proven zero".to_owned());
    }
    let mut full_register_value_proven = if zero_accum {
        true
    } else {
        match source.instruction.mnemonic() {
            Mnemonic::Movzx => destination.size() >= 4,
            Mnemonic::Mov => {
                destination.size() == 8 && width == crate::BitWidth::W64
                    || destination.size() == 4 && width == crate::BitWidth::W32
            }
            _ => false,
        }
    };

    for (index, decoded) in active.iter().enumerate().take(update_index + 1).skip(1) {
        let instruction = &decoded.instruction;
        if direction == BytecodeDirection::Ascending
            && instruction.op0_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == canonical(roles.vip)
            && let Some(delta) = crate::dispatch_extract::vip_advance_delta(
                instruction,
                roles.vip,
                facts.known_cf.get(&decoded.rva).copied(),
                facts.known_regs_before.get(&decoded.rva),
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
        if instruction_writes_value(&mut factory, instruction, destination, width) {
            if instruction.op0_kind() != OpKind::Register
                || instruction.op0_register().size()
                    != usize::try_from(width.bytes()).unwrap_or(usize::MAX)
            {
                full_register_value_proven = false;
            }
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
            let transform = crate::dispatch_extract::immediate_transform_with_facts(
                instruction,
                width,
                facts.known_cf.get(&decoded.rva).copied(),
                facts.known_regs_before.get(&decoded.rva),
            )
            .ok_or_else(|| format!("unsupported operand-register write at {}", decoded.rva))?;
            transforms.push(transform);
            last_transform_index = Some(index);
        }
    }
    let completion_index = active
        .iter()
        .position(|decoded| decoded.rva == update.completion_rva)
        .ok_or_else(|| "rolling-key completion is outside its load interval".to_owned())?;
    if input_key_index.is_none_or(|mix| update_index <= mix)
        || last_transform_index.is_some_and(|last| update_index <= last)
    {
        return Err("rolling-key update is out of semantic order".to_owned());
    }
    let mut allowed_key_writes = BTreeSet::from([update.completion_rva]);
    allowed_key_writes.extend(spilled_write_sites(active, canonical(roles.rolling_key)));
    // A write whose value never reaches a consumer changes nothing about the
    // key, so it cannot disqualify the codec.
    allowed_key_writes.extend(dead_write_sites(
        active,
        canonical(roles.rolling_key),
        width,
    ));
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
    let mut first_consumer = None;
    for decoded in active.iter().skip(completion_index + 1) {
        let instruction = &decoded.instruction;
        if writes_register(&mut factory, instruction, canonical(roles.vip)) {
            return Err(format!(
                "VIP is modified after operand decoding at {}",
                decoded.rva
            ));
        }
        if first_consumer.is_none()
            && reads_register_value(&mut factory, instruction, destination, width)
        {
            first_consumer = Some(decoded.rva);
        }
        if first_consumer.is_none()
            && instruction_writes_value(&mut factory, instruction, destination, width)
        {
            return Err(format!(
                "decoded operand is overwritten before its first consumer at {}",
                decoded.rva
            ));
        }
    }
    Ok(KeyedOperandCodecCandidate {
        encoded_load: source.rva,
        decoded_register: format!("{destination:?}"),
        decoded_register_id: destination,
        full_register_value_proven,
        vip_delta,
        key_update,
        first_consumer,
        codec: KeyedTransformCodec {
            width,
            input_key_operation: Some(input_key_operation),
            input_key_on_left: false,
            transforms: TransformChain { transforms },
            update_key_operation: Some(update_key_operation),
        },
        confidence: 100,
        evidence: vec![
            format!("encoded {:?} load from the recovered VIP register", width),
            format!("input is mixed with the recovered key using {input_key_operation:?}"),
            format!("VIP advances by {vip_delta} bytes"),
            format!("rolling key updates using {update_key_operation:?} at {key_update}"),
            "source interval ends at the next VIP-relative load".to_owned(),
        ],
    })
}

/// Recovers keyed operand codecs from VIP-relative load intervals, excluding
/// sources already proven to decode handler dispatches.
#[must_use]
pub fn extract_keyed_operand_codecs(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    dispatch_sources: &BTreeSet<Rva>,
) -> KeyedOperandCodecReport {
    extract_keyed_operand_codecs_direction(
        trace,
        slice,
        roles,
        dispatch_sources,
        BytecodeDirection::Ascending,
    )
}

/// Recovers operand codecs using the cursor timing of a proven VM profile.
#[must_use]
pub fn extract_keyed_operand_codecs_direction(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    dispatch_sources: &BTreeSet<Rva>,
    direction: BytecodeDirection,
) -> KeyedOperandCodecReport {
    extract_operand_codecs_mode(trace, slice, roles, dispatch_sources, direction, false)
}

/// As [`extract_keyed_operand_codecs_direction`]; `keyless` selects raw
/// operands for VMs whose dispatch is proven to carry no rolling key.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_operand_codecs_mode(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    dispatch_sources: &BTreeSet<Rva>,
    direction: BytecodeDirection,
    keyless: bool,
) -> KeyedOperandCodecReport {
    extract_operand_codecs_with_facts(
        trace,
        slice,
        roles,
        dispatch_sources,
        direction,
        keyless,
        &crate::semantic_bootstrap::TraceSemanticFacts::default(),
    )
}

pub(crate) fn extract_operand_codecs_with_facts(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    roles: HandlerRegisterRoles,
    dispatch_sources: &BTreeSet<Rva>,
    direction: BytecodeDirection,
    keyless: bool,
    facts: &crate::semantic_bootstrap::TraceSemanticFacts,
) -> KeyedOperandCodecReport {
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
    for (position, source_index) in source_indices.iter().copied().enumerate() {
        let source = decoded[source_index];
        if dispatch_sources.contains(&source.rva) {
            continue;
        }
        let mut factory = InstructionInfoFactory::new();
        if position == 0
            && !keyless
            && decoded[..source_index].iter().any(|decoded| {
                dispositions
                    .get(&decoded.rva)
                    .copied()
                    .is_some_and(is_active)
                    && writes_register(
                        &mut factory,
                        &decoded.instruction,
                        canonical(roles.rolling_key),
                    )
            })
        {
            rejected_sources.push(KeyedOperandCodecRejection {
                encoded_load: source.rva,
                reason: "rolling key is modified before the encoded operand load".to_owned(),
            });
            continue;
        }
        let next_source = source_indices
            .get(position + 1)
            .copied()
            .unwrap_or(decoded.len());
        let end = if direction == BytecodeDirection::Descending {
            decoded[source_index + 1..next_source]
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
                .map_or(next_source, |offset| source_index + 1 + offset)
        } else {
            next_source
        };
        let previous_source = position
            .checked_sub(1)
            .and_then(|previous| source_indices.get(previous).copied());
        let prefix_start = previous_source.map_or(0, |index| index + 1);
        // Fold every pre-source VIP write into the starting delta when each is a
        // provable constant self-offset (the descending predecrement, or an
        // ascending pre-increment). The net is validated against the operand
        // width downstream, so a wrong fold stalls there; any non-self-offset
        // write fails closed here. Scoped to the VIP role only.
        let mut prefix_vip_delta = 0_i64;
        let mut prefix_error = None;
        for decoded in &decoded[prefix_start..source_index] {
            if !dispositions
                .get(&decoded.rva)
                .copied()
                .is_some_and(is_active)
                || !writes_register(
                    &mut InstructionInfoFactory::new(),
                    &decoded.instruction,
                    canonical(roles.vip),
                )
            {
                continue;
            }
            let Some(delta) = crate::dispatch_extract::vip_advance_delta(
                &decoded.instruction,
                roles.vip,
                facts.known_cf.get(&decoded.rva).copied(),
                facts.known_regs_before.get(&decoded.rva),
            ) else {
                prefix_error = Some(format!(
                    "{} VIP has an unmodelled pre-source write at {}",
                    if direction == BytecodeDirection::Descending {
                        "descending"
                    } else {
                        "ascending"
                    },
                    decoded.rva
                ));
                break;
            };
            prefix_vip_delta = prefix_vip_delta.checked_add(delta).unwrap_or(i64::MAX);
        }
        if let Some(reason) = prefix_error {
            rejected_sources.push(KeyedOperandCodecRejection {
                encoded_load: source.rva,
                reason,
            });
            continue;
        }
        let active: Vec<_> = decoded[source_index..end]
            .iter()
            .copied()
            .filter(|decoded| {
                dispositions
                    .get(&decoded.rva)
                    .copied()
                    .is_some_and(is_active)
            })
            .collect();
        let zeroed_before_source = facts
            .known_regs_before
            .get(&source.rva)
            .and_then(|regs| {
                regs.get(&canonical(source.instruction.op0_register()))
                    .copied()
            })
            == Some(0)
            || register_is_zero_before(
                &decoded[..source_index],
                source.instruction.op0_register(),
            );
        let attempt = if keyless {
            attempt_keyless_operand(
                &active,
                roles,
                direction,
                prefix_vip_delta,
                zeroed_before_source,
                facts,
            )
        } else {
            attempt_operand(
                &active,
                roles,
                direction,
                prefix_vip_delta,
                zeroed_before_source,
                facts,
            )
        };
        match attempt {
            Ok(candidate) => candidates.push(candidate),
            Err(reason) => rejected_sources.push(KeyedOperandCodecRejection {
                encoded_load: source.rva,
                reason,
            }),
        }
    }
    KeyedOperandCodecReport {
        schema_version: 1,
        candidates,
        rejected_sources,
    }
}

#[cfg(test)]
mod tests {
    use iced_x86::{Code, Decoder, DecoderOptions, Register, code_asm::*};
    use vmpx_disasm::DecodedInstruction;
    use vmpx_pe::{Rva, Va};

    use super::*;
    use crate::{BitWidth, KeyOperation, Transform, TransformOp};

    #[test]
    fn extracts_byte_operand_codec_from_assembled_effects() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler
            .movzx(ecx, byte_ptr(r15))
            .expect("encode operand load");
        assembler.inc(r15).expect("encode VIP advance");
        assembler.xor(cl, bpl).expect("encode key mix");
        assembler.sub(cl, 0x6D).expect("encode subtract");
        assembler.rol(cl, 1).expect("encode rotate");
        assembler.inc(cl).expect("encode increment");
        assembler.neg(cl).expect("encode negate");
        assembler.push(rbp).expect("encode key save");
        assembler
            .xor(byte_ptr(rsp), cl)
            .expect("encode partial key update");
        assembler.pop(rbp).expect("encode key restore");
        assembler
            .mov(byte_ptr(r11), cl)
            .expect("encode first consumer");
        let bytes = assembler
            .assemble(0x1_4000_1000)
            .expect("assemble operand decoder");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut decoded_instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            let length = instruction.len();
            decoded_instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + length].to_vec(),
                instruction,
            });
        }
        let active: Vec<_> = decoded_instructions.iter().collect();
        let candidate = attempt_operand(
            &active,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
            BytecodeDirection::Ascending,
            0,
            false,
            &crate::semantic_bootstrap::TraceSemanticFacts::default(),
        )
        .expect("assembled codec must be recovered");

        assert_eq!(candidate.vip_delta, 1);
        assert!(candidate.first_consumer.is_some());
        assert!(candidate.full_register_value_proven);
        assert_eq!(candidate.codec.width, BitWidth::W8);
        assert_eq!(candidate.codec.input_key_operation, Some(KeyOperation::Xor));
        assert_eq!(
            candidate.codec.update_key_operation,
            Some(KeyOperation::Xor)
        );
        assert_eq!(
            candidate.codec.transforms.transforms,
            vec![
                Transform {
                    op: TransformOp::Sub,
                    width: BitWidth::W8,
                    operand: 0x6D,
                },
                Transform {
                    op: TransformOp::Rol,
                    width: BitWidth::W8,
                    operand: 1,
                },
                Transform {
                    op: TransformOp::Add,
                    width: BitWidth::W8,
                    operand: 1,
                },
                Transform {
                    op: TransformOp::Neg,
                    width: BitWidth::W8,
                    operand: 0,
                },
            ]
        );
    }

    #[test]
    fn rejects_operand_overwritten_before_first_consumer() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler
            .movzx(ecx, byte_ptr(r15))
            .expect("encode operand load");
        assembler.inc(r15).expect("encode VIP advance");
        assembler.xor(cl, bpl).expect("encode key mix");
        assembler.push(rbp).expect("encode key save");
        assembler
            .xor(byte_ptr(rsp), cl)
            .expect("encode partial key update");
        assembler.pop(rbp).expect("encode key restore");
        assembler.mov(ecx, 7).expect("overwrite decoded value");
        assembler.mov(byte_ptr(r11), cl).expect("encode later read");
        let bytes = assembler
            .assemble(0x1_4000_1000)
            .expect("assemble operand decoder");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut decoded_instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            let length = instruction.len();
            decoded_instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + length].to_vec(),
                instruction,
            });
        }
        let active = decoded_instructions.iter().collect::<Vec<_>>();
        let error = attempt_operand(
            &active,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
            BytecodeDirection::Ascending,
            0,
            false,
            &crate::semantic_bootstrap::TraceSemanticFacts::default(),
        )
        .expect_err("overwritten decoded operands must be rejected");

        assert!(error.contains("overwritten before its first consumer"));
    }

    #[test]
    fn rejects_wrong_lane_key_mix_and_widened_transform() {
        for wrong_lane in [true, false] {
            let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
            assembler.movzx(ecx, byte_ptr(r15)).expect("operand load");
            assembler.inc(r15).expect("VIP advance");
            if wrong_lane {
                assembler.xor(ch, bl).expect("wrong-lane key mix");
            } else {
                assembler.xor(cl, bl).expect("key mix");
                assembler.sub(ecx, 0x6D).expect("widened transform");
            }
            assembler.push(rbx).expect("key save");
            assembler
                .xor(byte_ptr(rsp), cl)
                .expect("partial key update");
            assembler.pop(rbx).expect("key restore");
            assembler.mov(byte_ptr(r11), cl).expect("consumer");
            let bytes = assembler.assemble(0x1_4000_1000).expect("assemble");
            let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
            let mut instructions = Vec::new();
            while decoder.can_decode() {
                let instruction = decoder.decode();
                assert_ne!(instruction.code(), Code::INVALID);
                let offset =
                    usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
                instructions.push(DecodedInstruction {
                    rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                    va: Va(instruction.ip()),
                    bytes: bytes[offset..offset + instruction.len()].to_vec(),
                    instruction,
                });
            }
            let active = instructions.iter().collect::<Vec<_>>();
            assert!(
                attempt_operand(
                    &active,
                    HandlerRegisterRoles {
                        vip: Register::R15,
                        rolling_key: Register::RBX,
                        handler: Register::R14,
                    },
                    BytecodeDirection::Ascending,
                    0,
                    false,
                    &crate::semantic_bootstrap::TraceSemanticFacts::default(),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn rejects_vip_write_after_operand_consumer() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.movzx(ecx, byte_ptr(r15)).expect("operand load");
        assembler.inc(r15).expect("VIP advance");
        assembler.xor(cl, bl).expect("key mix");
        assembler.push(rbx).expect("key save");
        assembler
            .xor(byte_ptr(rsp), cl)
            .expect("partial key update");
        assembler.pop(rbx).expect("key restore");
        assembler.mov(byte_ptr(r11), cl).expect("first consumer");
        assembler.add(r15, 7).expect("unmodelled late VIP change");
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + instruction.len()].to_vec(),
                instruction,
            });
        }
        let active = instructions.iter().collect::<Vec<_>>();
        let error = attempt_operand(
            &active,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBX,
                handler: Register::R14,
            },
            BytecodeDirection::Ascending,
            0,
            false,
            &crate::semantic_bootstrap::TraceSemanticFacts::default(),
        )
        .expect_err("late VIP changes must invalidate the operand interval");

        assert!(error.contains("after operand decoding"));
    }

    #[test]
    fn byte_load_without_extension_does_not_prove_full_index_value() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(cl, byte_ptr(r15)).expect("operand load");
        assembler.inc(r15).expect("VIP advance");
        assembler.xor(cl, bpl).expect("key mix");
        assembler.push(rbp).expect("key save");
        assembler
            .xor(byte_ptr(rsp), cl)
            .expect("partial key update");
        assembler.pop(rbp).expect("key restore");
        assembler
            .mov(rax, qword_ptr(rsp + rcx))
            .expect("full-width index consumer");
        let bytes = assembler
            .assemble(0x1_4000_1000)
            .expect("assemble operand decoder");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut decoded_instructions = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            let length = instruction.len();
            decoded_instructions.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + length].to_vec(),
                instruction,
            });
        }
        let active = decoded_instructions.iter().collect::<Vec<_>>();
        let candidate = attempt_operand(
            &active,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
            BytecodeDirection::Ascending,
            0,
            false,
            &crate::semantic_bootstrap::TraceSemanticFacts::default(),
        )
        .expect("low-byte codec remains valid as a byte value");

        assert!(!candidate.full_register_value_proven);
    }

    fn decode_for_test(mut assembler: CodeAssembler) -> Vec<DecodedInstruction> {
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
        let mut decoded = Vec::new();
        while decoder.can_decode() {
            let instruction = decoder.decode();
            assert_ne!(instruction.code(), Code::INVALID);
            let offset = usize::try_from(instruction.ip() - 0x1_4000_1000).expect("small offset");
            decoded.push(DecodedInstruction {
                rva: Rva(0x1000 + u32::try_from(offset).expect("small RVA")),
                va: Va(instruction.ip()),
                bytes: bytes[offset..offset + instruction.len()].to_vec(),
                instruction,
            });
        }
        decoded
    }

    fn descending_prefix_rejections(assembler: CodeAssembler) -> Vec<String> {
        use vmpx_disasm::{DirectJumpFragment, DirectJumpTraceStop, DirectJumpTraceStopKind};
        use crate::{HandlerSliceConfig, backward_slice_handler_trace};
        let instructions = decode_for_test(assembler);
        let terminal = instructions.last().expect("at least one instruction");
        let (terminal_rva, end) = (terminal.rva, terminal.next_rva().expect("end rva"));
        let trace = DirectJumpTrace {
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
        };
        let roles = HandlerRegisterRoles {
            vip: Register::R15,
            rolling_key: Register::RBP,
            handler: Register::R14,
        };
        let slice = backward_slice_handler_trace(
            &trace,
            &HandlerSliceConfig {
                live_out_registers: vec![Register::R11, Register::R14, Register::R15, Register::RBP],
                live_out_rflags: 0,
            },
        );
        extract_operand_codecs_mode(
            &trace,
            &slice,
            roles,
            &BTreeSet::new(),
            BytecodeDirection::Descending,
            false,
        )
        .rejected_sources
        .into_iter()
        .map(|rejection| rejection.reason)
        .collect()
    }

    /// A descending `lea vip,[vip-w]` predecrement is a provable constant
    /// self-offset, so the pre-source gate folds it instead of rejecting the
    /// operand; FAIL-CLOSED: a value-carrying `mov vip,reg` predecrement stays an
    /// unmodelled pre-source write and the source is rejected.
    #[test]
    fn descending_prefix_folds_self_offset_and_rejects_unmodelled_write() {
        let mut folded = CodeAssembler::new(64).expect("x64 assembler");
        folded.lea(r15, qword_ptr(r15 - 1)).expect("lea predecrement");
        folded.movzx(ecx, byte_ptr(r15)).expect("operand load");
        folded.xor(cl, bpl).expect("key mix");
        folded.add(r14, rcx).expect("handler update");
        folded.jmp(r14).expect("dispatch");
        assert!(
            !descending_prefix_rejections(folded)
                .iter()
                .any(|reason| reason.contains("unmodelled pre-source write")),
            "a lea predecrement is a constant self-offset and must be folded"
        );

        let mut unmodelled = CodeAssembler::new(64).expect("x64 assembler");
        unmodelled.mov(r15, rax).expect("value-carrying VIP write");
        unmodelled.movzx(ecx, byte_ptr(r15)).expect("operand load");
        unmodelled.xor(cl, bpl).expect("key mix");
        unmodelled.add(r14, rcx).expect("handler update");
        unmodelled.jmp(r14).expect("dispatch");
        assert!(
            descending_prefix_rejections(unmodelled)
                .iter()
                .any(|reason| reason.contains("unmodelled pre-source write")),
            "a mov vip,reg predecrement must fail closed"
        );
    }

    fn keyless_candidate(assembler: CodeAssembler) -> Result<KeyedOperandCodecCandidate, String> {
        let decoded = decode_for_test(assembler);
        let active: Vec<_> = decoded.iter().collect();
        attempt_keyless_operand(
            &active,
            HandlerRegisterRoles {
                vip: Register::R15,
                rolling_key: Register::RBP,
                handler: Register::R14,
            },
            BytecodeDirection::Ascending,
            0,
            false,
            &crate::semantic_bootstrap::TraceSemanticFacts::default(),
        )
    }

    #[test]
    fn keyless_operand_is_a_raw_vip_read_with_no_key_interaction() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.movzx(ebx, word_ptr(r15)).expect("raw load");
        assembler.add(r15, 2).expect("VIP advance");
        assembler.mov(byte_ptr(rsp + rbx), dl).expect("consumer");
        let candidate = keyless_candidate(assembler).expect("raw operand");

        assert_eq!(candidate.codec.width, BitWidth::W16);
        assert_eq!(candidate.vip_delta, 2);
        assert!(candidate.full_register_value_proven);
        assert!(candidate.first_consumer.is_some());
        assert_eq!(candidate.codec.input_key_operation, None);
        assert_eq!(candidate.codec.update_key_operation, None);
        assert!(candidate.codec.transforms.transforms.is_empty());
        assert_eq!(
            candidate
                .codec
                .decode(0xBEEF, 0x1234)
                .expect("decode")
                .decoded,
            0xBEEF
        );
    }

    #[test]
    fn keyless_operand_rejects_modified_or_mismatched_reads() {
        let mut overwritten = CodeAssembler::new(64).expect("x64 assembler");
        overwritten.movzx(ebx, byte_ptr(r15)).expect("raw load");
        overwritten.inc(r15).expect("VIP advance");
        overwritten.mov(ebx, edx).expect("operand replaced");
        overwritten.mov(byte_ptr(rsp + rbx), dl).expect("consumer");
        assert!(keyless_candidate(overwritten).is_err());

        let mut width_mismatch = CodeAssembler::new(64).expect("x64 assembler");
        width_mismatch.movzx(ebx, word_ptr(r15)).expect("raw load");
        width_mismatch.add(r15, 1).expect("short VIP advance");
        width_mismatch
            .mov(byte_ptr(rsp + rbx), dl)
            .expect("consumer");
        assert!(keyless_candidate(width_mismatch).is_err());

        let mut signed = CodeAssembler::new(64).expect("x64 assembler");
        signed
            .movsx(ebx, byte_ptr(r15))
            .expect("sign-extending load");
        signed.inc(r15).expect("VIP advance");
        signed.mov(byte_ptr(rsp + rbx), dl).expect("consumer");
        assert!(keyless_candidate(signed).is_err());

        let mut unused = CodeAssembler::new(64).expect("x64 assembler");
        unused.movzx(ebx, byte_ptr(r15)).expect("raw load");
        unused.inc(r15).expect("VIP advance");
        assert!(keyless_candidate(unused).is_err());
    }
}
