use iced_x86::{Instruction, InstructionInfoFactory, Mnemonic, OpKind, Register};
use serde::Serialize;
use vmpx_disasm::{DecodedInstruction, DirectJumpTrace};
use vmpx_pe::Rva;

use crate::{
    BitWidth, HandlerEffectSummary, HandlerMemoryRegion, NativeBackwardSlice, VmHandlerAnalysis,
    VmHandlerSemantic,
    dispatch_extract::{
        canonical, has_flat_segment_address, instruction_writes_view, is_active,
        same_register_value, signed_immediate, writes_register,
    },
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HandlerValueFlowProof {
    pub schema_version: u32,
    pub semantic: VmHandlerSemantic,
    pub proven: bool,
    pub producer: Option<Rva>,
    pub consumer: Option<Rva>,
    pub evidence: Vec<String>,
}

fn active_prefix<'a>(
    trace: &'a DirectJumpTrace,
    slice: &NativeBackwardSlice,
    semantic_end: Rva,
) -> Vec<&'a DecodedInstruction> {
    let dispositions = slice
        .instructions
        .iter()
        .map(|instruction| (instruction.rva, instruction.disposition))
        .collect::<std::collections::BTreeMap<_, _>>();
    trace
        .instructions()
        .take_while(|instruction| instruction.rva != semantic_end)
        .filter(|instruction| {
            dispositions
                .get(&instruction.rva)
                .copied()
                .is_some_and(is_active)
        })
        .collect()
}

fn unique_effect_rva(
    summary: &HandlerEffectSummary,
    region: HandlerMemoryRegion,
    displacement: i64,
    width: BitWidth,
    reads: bool,
    writes: bool,
) -> Option<Rva> {
    let matches = summary
        .memory
        .iter()
        .filter(|effect| {
            effect.region == region
                && effect.displacement == displacement
                && effect.width_bytes == width.bytes()
                && effect.reads == reads
                && effect.writes == writes
                && match region {
                    HandlerMemoryRegion::NativeContext => effect.index.is_some(),
                    HandlerMemoryRegion::VmStack
                    | HandlerMemoryRegion::NativeStackScratch
                    | HandlerMemoryRegion::Bytecode
                    | HandlerMemoryRegion::Other => effect.index.is_none(),
                }
        })
        .map(|effect| effect.rva)
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [rva] => Some(*rva),
        _ => None,
    }
}

fn effect_has_entry_displacement(summary: &HandlerEffectSummary, rva: Rva, expected: i64) -> bool {
    summary.memory.iter().any(|effect| {
        effect.rva == rva
            && effect.region == HandlerMemoryRegion::VmStack
            && effect.entry_displacement == Some(expected)
    })
}

fn instruction_index(active: &[&DecodedInstruction], rva: Rva) -> Option<usize> {
    active.iter().position(|instruction| instruction.rva == rva)
}

fn latest_definition(
    active: &[&DecodedInstruction],
    before: usize,
    register: Register,
) -> Option<usize> {
    let mut factory = InstructionInfoFactory::new();
    (0..before)
        .rev()
        .find(|index| instruction_writes_view(&mut factory, &active[*index].instruction, register))
}

fn load_destination(instruction: &Instruction) -> Option<Register> {
    (matches!(
        instruction.mnemonic(),
        Mnemonic::Mov
            | Mnemonic::Movsx
            | Mnemonic::Movsxd
            | Mnemonic::Movzx
            | Mnemonic::Add
            | Mnemonic::Xor
            | Mnemonic::Or
    ) && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Memory)
        .then(|| instruction.op0_register())
}

fn store_source(instruction: &Instruction) -> Option<Register> {
    (instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Memory
        && instruction.op1_kind() == OpKind::Register)
        .then(|| instruction.op1_register())
}

fn register_has_width(register: Register, width: BitWidth) -> bool {
    u32::try_from(register.size()).ok() == Some(width.bytes())
}

fn has_plain_memory_address(instruction: &Instruction) -> bool {
    instruction.memory_base() != Register::None
        && instruction.memory_base().size() == 8
        && instruction.memory_index() == Register::None
        && has_flat_segment_address(instruction)
}

fn context_base_is_stable(
    active: &[&DecodedInstruction],
    before: usize,
    base: Register,
    displacement: i64,
) -> bool {
    let mut delta = 0_i64;
    let mut factory = InstructionInfoFactory::new();
    for decoded in active.iter().take(before) {
        let instruction = &decoded.instruction;
        if !writes_register(&mut factory, instruction, canonical(base)) {
            continue;
        }
        let adjustment = match instruction.mnemonic() {
            Mnemonic::Push | Mnemonic::Pushfq | Mnemonic::Call => Some(-8),
            Mnemonic::Pop
                if !(instruction.op0_kind() == OpKind::Register
                    && canonical(instruction.op0_register()) == canonical(base)) =>
            {
                Some(8)
            }
            Mnemonic::Popfq => Some(8),
            Mnemonic::Inc
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8
                    && canonical(instruction.op0_register()) == canonical(base) =>
            {
                Some(1)
            }
            Mnemonic::Dec
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8
                    && canonical(instruction.op0_register()) == canonical(base) =>
            {
                Some(-1)
            }
            Mnemonic::Add | Mnemonic::Sub
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8
                    && canonical(instruction.op0_register()) == canonical(base) =>
            {
                signed_immediate(instruction, 1).map(|value| {
                    if instruction.mnemonic() == Mnemonic::Sub {
                        value.saturating_neg()
                    } else {
                        value
                    }
                })
            }
            Mnemonic::Lea
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8
                    && canonical(instruction.op0_register()) == canonical(base)
                    && instruction.op1_kind() == OpKind::Memory
                    && instruction.memory_base().size() == 8
                    && canonical(instruction.memory_base()) == canonical(base)
                    && instruction.memory_index() == Register::None =>
            {
                Some(i64::from_ne_bytes(
                    instruction.memory_displacement64().to_ne_bytes(),
                ))
            }
            _ => None,
        };
        let Some(adjustment) = adjustment else {
            return false;
        };
        let Some(next) = delta.checked_add(adjustment) else {
            return false;
        };
        delta = next;
    }
    delta.checked_add(displacement) == Some(0)
}

fn context_address_source(
    active: &[&DecodedInstruction],
    index: usize,
    operand_register: Register,
    operand_width: BitWidth,
) -> Option<Rva> {
    let instruction = &active[index].instruction;
    if instruction.memory_base() != Register::None
        && instruction.memory_base().size() == 8
        && instruction.memory_index() != Register::None
        && instruction.memory_index().size() == 8
        && instruction.memory_index_scale() == 1
        && has_flat_segment_address(instruction)
        && same_register_value(operand_register, instruction.memory_index(), operand_width)
        && context_base_is_stable(
            active,
            index,
            instruction.memory_base(),
            i64::from_ne_bytes(instruction.memory_displacement64().to_ne_bytes()),
        )
    {
        return Some(active[index].rva);
    }
    if instruction.memory_base() != Register::None
        && instruction.memory_base().size() == 8
        && instruction.memory_index() == Register::None
        && has_flat_segment_address(instruction)
        && let Some(lea_index) = latest_definition(active, index, instruction.memory_base())
    {
        let lea = &active[lea_index].instruction;
        if lea.mnemonic() == Mnemonic::Lea
            && lea.memory_base() != Register::None
            && lea.memory_base().size() == 8
            && lea.memory_index() != Register::None
            && lea.memory_index().size() == 8
            && lea.memory_index_scale() == 1
            && same_register_value(operand_register, lea.memory_index(), operand_width)
            && context_base_is_stable(
                active,
                lea_index,
                lea.memory_base(),
                i64::from_ne_bytes(lea.memory_displacement64().to_ne_bytes())
                    .saturating_add(i64::from_ne_bytes(instruction.memory_displacement64().to_ne_bytes())),
            )
        {
            return Some(active[lea_index].rva);
        }
    }
    None
}

fn definition_is_load(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    index: usize,
    expected_register: Register,
    region: HandlerMemoryRegion,
    displacement: i64,
    width: BitWidth,
) -> bool {
    let instruction = &active[index].instruction;
    load_destination(instruction)
        .is_some_and(|destination| same_register_value(destination, expected_register, width))
        && match region {
            HandlerMemoryRegion::VmStack | HandlerMemoryRegion::Other => {
                has_plain_memory_address(instruction)
                    || summary.memory.iter().any(|m| {
                        m.rva == active[index].rva
                            && m.region == region
                            && m.displacement == displacement
                            && m.reads
                            && m.width_bytes == width.bytes()
                    })
            }
            HandlerMemoryRegion::NativeContext => {
                instruction.memory_base().size() == 8
                    && instruction.memory_index().size() == 8
                    && has_flat_segment_address(instruction)
            }
            HandlerMemoryRegion::NativeStackScratch | HandlerMemoryRegion::Bytecode => true,
        }
        && unique_effect_rva(summary, region, displacement, width, true, false)
            == Some(active[index].rva)
        && (region != HandlerMemoryRegion::VmStack
            || effect_has_entry_displacement(summary, active[index].rva, displacement))
}

fn source_reaches_store_from_load(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    store_rva: Rva,
    load_rva: Rva,
    load_region: HandlerMemoryRegion,
    load_displacement: i64,
    width: BitWidth,
) -> bool {
    let Some(store_index) = instruction_index(active, store_rva) else {
        return false;
    };
    let Some(source) = store_source(&active[store_index].instruction) else {
        return false;
    };
    register_has_width(source, width)
        && unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)
            == Some(store_rva)
        && latest_definition(active, store_index, source).is_some_and(|definition| {
            active[definition].rva == load_rva
                && definition_is_load(
                    active,
                    summary,
                    definition,
                    source,
                    load_region,
                    load_displacement,
                    width,
                )
        })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn operand_flow(
    semantic: VmHandlerSemantic,
    width: BitWidth,
    input_width: Option<BitWidth>,
    resize: Option<crate::ResizeOp>,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    operand_consumer: Option<Rva>,
    operand_register: Option<Register>,
    operand_full_register_value_proven: bool,
    operand_width: Option<BitWidth>,
) -> Option<(Option<Rva>, Rva, String)> {
    match semantic {
        VmHandlerSemantic::ConstantPush => {
            let store =
                unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)?;
            let store_index = instruction_index(active, store)?;
            let source = store_source(&active[store_index].instruction)?;
            let operand = operand_register?;
            let width_relation_proven = match (input_width, resize) {
                (Some(input_width), None) if input_width == width => {
                    same_register_value(operand, source, width)
                }
                (Some(input_width), Some(resize)) if input_width.bits() < width.bits() => {
                    let matching_resizes = summary
                        .resize_operations
                        .iter()
                        .filter(|effect| {
                            effect.operation == resize
                                && effect.input_width == input_width
                                && effect.output_width.bits() >= width.bits()
                                && summary.memory.iter().any(|memory| {
                                    memory.rva == effect.rva
                                        && memory.region == HandlerMemoryRegion::Bytecode
                                        && memory.width_bytes == input_width.bytes()
                                        && memory.reads
                                        && !memory.writes
                                })
                        })
                        .collect::<Vec<_>>();
                    let [resize_effect] = matching_resizes.as_slice() else {
                        return None;
                    };
                    let resize_index = instruction_index(active, resize_effect.rva)?;
                    let instruction = &active[resize_index].instruction;
                    let (mnemonic_ok, min_dest_bytes) = match resize {
                        crate::ResizeOp::ZeroExtend => {
                            if input_width == BitWidth::W32
                                && width == BitWidth::W64
                                && instruction.mnemonic() == Mnemonic::Mov
                                && instruction.op0_kind() == OpKind::Register
                                && instruction.op0_register().size() == 4
                            {
                                (true, 4)
                            } else {
                                (
                                    instruction.mnemonic() == Mnemonic::Movzx,
                                    usize::try_from(width.bytes()).unwrap_or(usize::MAX),
                                )
                            }
                        }
                        crate::ResizeOp::SignExtend => {
                            let expected = if input_width == BitWidth::W32 && width == BitWidth::W64 {
                                Mnemonic::Movsxd
                            } else {
                                Mnemonic::Movsx
                            };
                            (
                                instruction.mnemonic() == expected,
                                usize::try_from(width.bytes()).unwrap_or(usize::MAX),
                            )
                        }
                        crate::ResizeOp::Truncate => return None,
                    };
                    mnemonic_ok
                        && instruction.op0_kind() == OpKind::Register
                        && instruction.op0_register().size() >= min_dest_bytes
                        && same_register_value(instruction.op0_register(), operand, input_width)
                        && same_register_value(operand, source, input_width)
                        && operand_full_register_value_proven
                }
                _ => false,
            };
            (operand_consumer == Some(store)
                && width_relation_proven
                && register_has_width(source, width)
                && summary.vsp_delta.is_some_and(|delta| {
                    effect_has_entry_displacement(summary, store, i64::from(delta))
                }))
            .then(|| {
                (
                    operand_consumer,
                    store,
                    if resize.is_some() {
                        "decoded operand's proven resize reaches the wider VM-stack store"
                            .to_owned()
                    } else {
                        "decoded operand's first consumer is the VM-stack store".to_owned()
                    },
                )
            })
        }
        VmHandlerSemantic::VirtualRegisterRead => {
            let input_width = input_width.unwrap_or(width);
            let context_load = unique_effect_rva(
                summary,
                HandlerMemoryRegion::NativeContext,
                0,
                input_width,
                true,
                false,
            )?;
            let stack_store =
                unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)?;
            let context_index = instruction_index(active, context_load)?;
            let context_destination = load_destination(&active[context_index].instruction)?;
            let stack_index = instruction_index(active, stack_store)?;
            let stack_source = store_source(&active[stack_index].instruction)?;
            let width_relation_proven = match resize {
                None if input_width == width => {
                    definition_is_load(
                        active,
                        summary,
                        context_index,
                        context_destination,
                        HandlerMemoryRegion::NativeContext,
                        0,
                        width,
                    ) && register_has_width(context_destination, width)
                }
                Some(resize) if input_width.bits() < width.bits() => {
                    let expected_mnemonic = match resize {
                        crate::ResizeOp::ZeroExtend => Mnemonic::Movzx,
                        crate::ResizeOp::SignExtend => {
                            if input_width == BitWidth::W32 && width == BitWidth::W64 {
                                Mnemonic::Movsxd
                            } else {
                                Mnemonic::Movsx
                            }
                        }
                        crate::ResizeOp::Truncate => return None,
                    };
                    summary.resize_operations.iter().any(|effect| {
                        effect.rva == context_load
                            && effect.operation == resize
                            && effect.input_width == input_width
                            && effect.output_width.bits() >= width.bits()
                    }) && active[context_index].instruction.mnemonic() == expected_mnemonic
                        && register_has_width(context_destination, width)
                }
                _ => false,
            };
            (operand_consumer.is_some()
                && operand_full_register_value_proven
                && operand_register
                    .zip(operand_width)
                    .and_then(|(operand, operand_width)| {
                        context_address_source(active, context_index, operand, operand_width)
                    })
                    == operand_consumer
                && width_relation_proven
                && same_register_value(context_destination, stack_source, width)
                && register_has_width(stack_source, width)
                && latest_definition(active, stack_index, stack_source) == Some(context_index)
                && summary.vsp_delta.is_some_and(|delta| {
                    effect_has_entry_displacement(summary, stack_store, i64::from(delta))
                }))
            .then(|| {
                (
                    Some(context_load),
                    stack_store,
                    if resize.is_some() {
                        "decoded slot selects a context load whose proven resize reaches the wider VM-stack store"
                            .to_owned()
                    } else {
                        "decoded slot selects the context load whose value reaches the VM stack"
                            .to_owned()
                    },
                )
            })
        }
        VmHandlerSemantic::VirtualRegisterWrite => {
            let input_width = input_width.unwrap_or(width);
            let stack_load = unique_effect_rva(
                summary,
                HandlerMemoryRegion::VmStack,
                0,
                input_width,
                true,
                false,
            )?;
            let context_store = unique_effect_rva(
                summary,
                HandlerMemoryRegion::NativeContext,
                0,
                width,
                false,
                true,
            )?;
            let context_index = instruction_index(active, context_store)?;
            let context_instruction = &active[context_index].instruction;
            let context_source = store_source(context_instruction)?;
            let stack_load_index = instruction_index(active, stack_load)?;
            let stack_destination = load_destination(&active[stack_load_index].instruction)?;
            let width_relation_proven = match resize {
                None if input_width == width => {
                    same_register_value(stack_destination, context_source, width)
                        && register_has_width(stack_destination, width)
                }
                Some(crate::ResizeOp::Truncate) if input_width.bits() > width.bits() => {
                    register_has_width(stack_destination, input_width)
                        && same_register_value(stack_destination, context_source, width)
                }
                _ => false,
            };
            (operand_consumer.is_some()
                && operand_full_register_value_proven
                && operand_register
                    .zip(operand_width)
                    .and_then(|(operand, operand_width)| {
                        context_address_source(active, context_index, operand, operand_width)
                    })
                    == operand_consumer
                && register_has_width(context_source, width)
                && width_relation_proven
                && latest_definition(active, context_index, context_source)
                    == Some(stack_load_index)
                && definition_is_load(
                    active,
                    summary,
                    stack_load_index,
                    stack_destination,
                    HandlerMemoryRegion::VmStack,
                    0,
                    input_width,
                )
                && effect_has_entry_displacement(summary, stack_load, 0))
            .then(|| {
                (
                    Some(stack_load),
                    context_store,
                    "VM-stack value reaches the context store selected by the decoded slot"
                        .to_owned(),
                )
            })
        }
        _ => None,
    }
}

fn binary_input_definition(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    operation_index: usize,
    operand: u32,
    displacement: i64,
    width: BitWidth,
) -> bool {
    let instruction = &active[operation_index].instruction;
    match instruction.op_kind(operand) {
        OpKind::Memory => {
            has_plain_memory_address(instruction)
                && unique_effect_rva(
                    summary,
                    HandlerMemoryRegion::VmStack,
                    displacement,
                    width,
                    true,
                    false,
                ) == Some(active[operation_index].rva)
                && effect_has_entry_displacement(summary, active[operation_index].rva, displacement)
        }
        OpKind::Register => {
            latest_definition(active, operation_index, instruction.op_register(operand))
                .is_some_and(|definition| {
                    definition_is_load(
                        active,
                        summary,
                        definition,
                        instruction.op_register(operand),
                        HandlerMemoryRegion::VmStack,
                        displacement,
                        width,
                    )
                })
        }
        _ => false,
    }
}

fn not_input_definition(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    operation_index: usize,
    register: Register,
    displacement: i64,
    width: BitWidth,
) -> bool {
    let Some(not_index) = latest_definition(active, operation_index, register) else {
        return false;
    };
    let not = &active[not_index].instruction;
    not.mnemonic() == Mnemonic::Not
        && not.op0_kind() == OpKind::Register
        && same_register_value(not.op0_register(), register, width)
        && register_has_width(not.op0_register(), width)
        && latest_definition(active, not_index, register).is_some_and(|definition| {
            definition_is_load(
                active,
                summary,
                definition,
                register,
                HandlerMemoryRegion::VmStack,
                displacement,
                width,
            )
        })
}

#[allow(clippy::too_many_lines)]
fn arithmetic_flow(
    semantic: VmHandlerSemantic,
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let result_disp = if summary.captures_native_flags_to_vsp { 8 } else { 0 };
    let result_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        result_disp,
        width,
        false,
        true,
    )?;
    let expected_result_entry = match semantic {
        VmHandlerSemantic::ShiftLeft
        | VmHandlerSemantic::ShiftRightLogical
        | VmHandlerSemantic::ShiftRightArithmetic
        | VmHandlerSemantic::RotateLeft
        | VmHandlerSemantic::RotateRight => i64::from(summary.vsp_delta?).checked_add(result_disp)?,
        _ => i64::from(width.bytes()),
    };
    if !effect_has_entry_displacement(summary, result_store, expected_result_entry) {
        return None;
    }
    let store_index = instruction_index(active, result_store)?;
    let result_register = store_source(&active[store_index].instruction)?;
    if !register_has_width(result_register, width) {
        return None;
    }
    let operation_index = latest_definition(active, store_index, result_register)?;
    let operation = &active[operation_index].instruction;
    if operation.op0_kind() != OpKind::Register
        || !same_register_value(operation.op0_register(), result_register, width)
        || !register_has_width(operation.op0_register(), width)
    {
        return None;
    }
    let width_displacement = i64::from(width.bytes());
    let input_flow = match semantic {
        VmHandlerSemantic::Add | VmHandlerSemantic::Sub
            if operation.mnemonic()
                == if semantic == VmHandlerSemantic::Add {
                    Mnemonic::Add
                } else {
                    Mnemonic::Sub
                } =>
        {
            latest_definition(active, operation_index, result_register).is_some_and(|definition| {
                definition_is_load(
                    active,
                    summary,
                    definition,
                    result_register,
                    HandlerMemoryRegion::VmStack,
                    0,
                    width,
                )
            }) && (operation.op1_kind() != OpKind::Register
                || register_has_width(operation.op1_register(), width))
                && binary_input_definition(
                    active,
                    summary,
                    operation_index,
                    1,
                    width_displacement,
                    width,
                )
        }
        VmHandlerSemantic::Nor if operation.mnemonic() == Mnemonic::Not => {
            latest_definition(active, operation_index, result_register).is_some_and(|or_index| {
                let or_ins = &active[or_index].instruction;
                or_ins.mnemonic() == Mnemonic::Or
                    && or_ins.op0_kind() == OpKind::Register
                    && same_register_value(or_ins.op0_register(), result_register, width)
                    && register_has_width(or_ins.op0_register(), width)
                    && or_ins.op1_kind() == OpKind::Register
                    && register_has_width(or_ins.op1_register(), width)
                    && binary_input_definition(active, summary, or_index, 0, 0, width)
                    && binary_input_definition(
                        active,
                        summary,
                        or_index,
                        1,
                        width_displacement,
                        width,
                    )
            })
        }
        VmHandlerSemantic::Nand if operation.mnemonic() == Mnemonic::Not => {
            latest_definition(active, operation_index, result_register).is_some_and(|and_index| {
                let and_ins = &active[and_index].instruction;
                and_ins.mnemonic() == Mnemonic::And
                    && and_ins.op0_kind() == OpKind::Register
                    && same_register_value(and_ins.op0_register(), result_register, width)
                    && register_has_width(and_ins.op0_register(), width)
                    && and_ins.op1_kind() == OpKind::Register
                    && register_has_width(and_ins.op1_register(), width)
                    && binary_input_definition(active, summary, and_index, 0, 0, width)
                    && binary_input_definition(
                        active,
                        summary,
                        and_index,
                        1,
                        width_displacement,
                        width,
                    )
            })
        }
        VmHandlerSemantic::Nor if operation.mnemonic() == Mnemonic::And => {
            not_input_definition(active, summary, operation_index, result_register, 0, width)
                && operation.op1_kind() == OpKind::Register
                && register_has_width(operation.op1_register(), width)
                && not_input_definition(
                    active,
                    summary,
                    operation_index,
                    operation.op1_register(),
                    width_displacement,
                    width,
                )
        }
        VmHandlerSemantic::Nand if operation.mnemonic() == Mnemonic::Or => {
            not_input_definition(active, summary, operation_index, result_register, 0, width)
                && operation.op1_kind() == OpKind::Register
                && register_has_width(operation.op1_register(), width)
                && not_input_definition(
                    active,
                    summary,
                    operation_index,
                    operation.op1_register(),
                    width_displacement,
                    width,
                )
        }
        VmHandlerSemantic::ShiftLeft
        | VmHandlerSemantic::ShiftRightLogical
        | VmHandlerSemantic::ShiftRightArithmetic
        | VmHandlerSemantic::RotateLeft
        | VmHandlerSemantic::RotateRight => {
            let expected = match semantic {
                VmHandlerSemantic::ShiftLeft => Mnemonic::Shl,
                VmHandlerSemantic::ShiftRightLogical => Mnemonic::Shr,
                VmHandlerSemantic::ShiftRightArithmetic => Mnemonic::Sar,
                VmHandlerSemantic::RotateLeft => Mnemonic::Rol,
                VmHandlerSemantic::RotateRight => Mnemonic::Ror,
                _ => unreachable!(),
            };
            latest_definition(active, operation_index, result_register).is_some_and(|definition| {
                definition_is_load(
                    active,
                    summary,
                    definition,
                    result_register,
                    HandlerMemoryRegion::VmStack,
                    0,
                    width,
                )
            }) && operation.mnemonic() == expected
                && operation.op1_kind() == OpKind::Register
                && latest_definition(active, operation_index, operation.op1_register()).is_some_and(
                    |definition| {
                        let count_slot_bytes = summary
                            .vsp_delta
                            .and_then(|delta| delta.checked_add(8))
                            .and_then(|bytes| u32::try_from(bytes).ok());
                        let instruction = &active[definition].instruction;
                        let destination = load_destination(instruction);
                        count_slot_bytes.is_some_and(|slot_width| {
                            slot_width > 0
                                && summary.memory.iter().any(|effect| {
                                    effect.rva == active[definition].rva
                                        && effect.region == HandlerMemoryRegion::VmStack
                                        && effect.displacement == width_displacement
                                        && effect.entry_displacement == Some(width_displacement)
                                        && effect.reads
                                        && !effect.writes
                                        && effect.index.is_none()
                                        && effect.width_bytes > 0
                                        && effect.width_bytes <= slot_width
                                })
                        }) && destination.is_some_and(|destination| {
                            same_register_value(destination, operation.op1_register(), BitWidth::W8)
                        })
                    },
                )
        }
        _ => false,
    };
    let flags_ok = if summary.captures_native_flags_to_vsp {
        let flags_store = unique_effect_rva(
            summary,
            HandlerMemoryRegion::VmStack,
            0,
            BitWidth::W64,
            false,
            true,
        );
        let flags_position = flags_store.is_some_and(|store| {
            summary
                .vsp_delta
                .is_some_and(|delta| effect_has_entry_displacement(summary, store, i64::from(delta)))
        });
        flags_position && summary.captured_flags_source == Some(active[operation_index].rva)
    } else {
        true
    };
    (input_flow && flags_ok).then(|| {
        (
            active[operation_index].rva,
            result_store,
            "stack operands reach the native operation and its result/flags reach the VM stack"
                .to_owned(),
        )
    })
}

#[allow(clippy::too_many_lines)]
fn resized_binary_flow(
    semantic: VmHandlerSemantic,
    input_width: BitWidth,
    output_width: BitWidth,
    resize: crate::ResizeOp,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    if resize != crate::ResizeOp::ZeroExtend || input_width.bits() >= output_width.bits() {
        return None;
    }
    let result_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        8,
        output_width,
        false,
        true,
    )?;
    if !effect_has_entry_displacement(summary, result_store, i64::from(output_width.bytes())) {
        return None;
    }
    let store_index = instruction_index(active, result_store)?;
    let result_register = store_source(&active[store_index].instruction)?;
    if !register_has_width(result_register, output_width) {
        return None;
    }
    let operation_rva = summary.captured_flags_source?;
    let operation_index = instruction_index(active, operation_rva)?;
    let operation = &active[operation_index].instruction;
    let expected_mnemonic = match semantic {
        VmHandlerSemantic::Add => Mnemonic::Add,
        VmHandlerSemantic::Sub => Mnemonic::Sub,
        VmHandlerSemantic::Nor => Mnemonic::And,
        VmHandlerSemantic::Nand => Mnemonic::Or,
        _ => return None,
    };
    if operation.mnemonic() != expected_mnemonic
        || operation.op0_kind() != OpKind::Register
        || operation.op1_kind() != OpKind::Register
        || !register_has_width(operation.op0_register(), input_width)
        || !register_has_width(operation.op1_register(), input_width)
        || !same_register_value(operation.op0_register(), result_register, input_width)
    {
        return None;
    }
    let first_definition = latest_definition(active, operation_index, operation.op0_register())?;
    let first_load = if matches!(semantic, VmHandlerSemantic::Add | VmHandlerSemantic::Sub) {
        first_definition
    } else {
        let not = &active[first_definition].instruction;
        if not.mnemonic() != Mnemonic::Not
            || not.op0_kind() != OpKind::Register
            || !same_register_value(not.op0_register(), operation.op0_register(), input_width)
            || !register_has_width(not.op0_register(), input_width)
        {
            return None;
        }
        latest_definition(active, first_definition, operation.op0_register())?
    };
    let first_instruction = &active[first_load].instruction;
    let first_input_proven = first_instruction.mnemonic() == Mnemonic::Movzx
        && first_instruction.op0_kind() == OpKind::Register
        && first_instruction.op0_register().size()
            >= usize::try_from(output_width.bytes()).unwrap_or(usize::MAX)
        && definition_is_load(
            active,
            summary,
            first_load,
            operation.op0_register(),
            HandlerMemoryRegion::VmStack,
            0,
            input_width,
        )
        && summary.resize_operations.iter().any(|effect| {
            effect.rva == active[first_load].rva
                && effect.operation == resize
                && effect.input_width == input_width
                && effect.output_width.bits() >= output_width.bits()
        });
    let second_input_proven = if matches!(semantic, VmHandlerSemantic::Add | VmHandlerSemantic::Sub)
    {
        binary_input_definition(
            active,
            summary,
            operation_index,
            1,
            i64::from(output_width.bytes()),
            input_width,
        )
    } else {
        not_input_definition(
            active,
            summary,
            operation_index,
            operation.op1_register(),
            i64::from(output_width.bytes()),
            input_width,
        )
    };
    let result_flow_proven =
        latest_definition(active, store_index, result_register) == Some(operation_index);
    let flags_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        0,
        BitWidth::W64,
        false,
        true,
    )?;
    let flags_position = summary
        .vsp_delta
        .is_some_and(|delta| effect_has_entry_displacement(summary, flags_store, i64::from(delta)));
    (first_input_proven && second_input_proven && result_flow_proven && flags_position).then(|| {
        (
            operation_rva,
            result_store,
            "narrow stack operands reach the native operation; its zero-extended result and flags reach the VM stack"
                .to_owned(),
        )
    })
}

fn timestamp_counter_flow(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let [source] = summary.timestamp_counter_reads.as_slice() else {
        return None;
    };
    let source_index = instruction_index(active, *source)?;
    if active[source_index].instruction.mnemonic() != Mnemonic::Rdtsc {
        return None;
    }
    let high_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        0,
        BitWidth::W32,
        false,
        true,
    )?;
    let low_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        4,
        BitWidth::W32,
        false,
        true,
    )?;
    let high_index = instruction_index(active, high_store)?;
    let low_index = instruction_index(active, low_store)?;
    let high_source = store_source(&active[high_index].instruction)?;
    let low_source = store_source(&active[low_index].instruction)?;
    let high_flow = same_register_value(high_source, Register::EDX, BitWidth::W32)
        && register_has_width(high_source, BitWidth::W32)
        && latest_definition(active, high_index, high_source) == Some(source_index)
        && effect_has_entry_displacement(summary, high_store, -8);
    let low_flow = same_register_value(low_source, Register::EAX, BitWidth::W32)
        && register_has_width(low_source, BitWidth::W32)
        && latest_definition(active, low_index, low_source) == Some(source_index)
        && effect_has_entry_displacement(summary, low_store, -4);
    (high_flow && low_flow).then(|| {
        (
            *source,
            low_store,
            "RDTSC's EDX:EAX outputs reach two ordered dword VM-stack stores".to_owned(),
        )
    })
}

fn unsigned_divide_registers(width: BitWidth) -> Option<(Register, Register, Register, Register)> {
    match width {
        BitWidth::W16 => Some((Register::DX, Register::AX, Register::DX, Register::AX)),
        BitWidth::W32 => Some((Register::EDX, Register::EAX, Register::EDX, Register::EAX)),
        BitWidth::W64 => Some((Register::RDX, Register::RAX, Register::RDX, Register::RAX)),
        BitWidth::W8 => None,
    }
}

#[allow(clippy::too_many_lines)]
fn unsigned_divide_flow(
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let (high_input, low_input, remainder, quotient) = unsigned_divide_registers(width)?;
    let flagged = summary.captured_flags_source.is_some();
    let operation_index = if let Some(rva) = summary.captured_flags_source {
        instruction_index(active, rva)?
    } else {
        // Unflagged divide: a single DIV, at any VMProtect divide width. Which
        // stored cell is the quotient and which is the remainder is still proven
        // below from the DIV's result registers, so admitting 16/32-bit here
        // never relaxes the soundness of the result mapping.
        let mut divides = (0..active.len())
            .filter(|index| active[*index].instruction.mnemonic() == Mnemonic::Div);
        let only = divides.next()?;
        if divides.next().is_some() {
            return None;
        }
        only
    };
    let operation_rva = active[operation_index].rva;
    let operation = &active[operation_index].instruction;
    if operation.mnemonic() != Mnemonic::Div
        || operation.op_count() != 1
        || operation.op0_kind() != OpKind::Register
        || !register_has_width(operation.op0_register(), width)
    {
        return None;
    }
    let remainder_displacement = if flagged { 8 } else { 0 };
    let bytes = width.bytes();
    let high_definition = latest_definition(active, operation_index, high_input)?;
    let low_definition = latest_definition(active, operation_index, low_input)?;
    let high_input_proven = definition_is_load(
        active,
        summary,
        high_definition,
        high_input,
        HandlerMemoryRegion::VmStack,
        0,
        width,
    );
    let low_input_proven = definition_is_load(
        active,
        summary,
        low_definition,
        low_input,
        HandlerMemoryRegion::VmStack,
        i64::from(bytes),
        width,
    );
    let divisor_proven = binary_input_definition(
        active,
        summary,
        operation_index,
        0,
        i64::from(bytes.saturating_mul(2)),
        width,
    );
    let remainder_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        remainder_displacement,
        width,
        false,
        true,
    )?;
    let quotient_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        remainder_displacement.checked_add(i64::from(bytes))?,
        width,
        false,
        true,
    )?;
    let remainder_index = instruction_index(active, remainder_store)?;
    let quotient_index = instruction_index(active, quotient_store)?;
    let remainder_source = store_source(&active[remainder_index].instruction)?;
    let quotient_source = store_source(&active[quotient_index].instruction)?;
    let result_flow = same_register_value(remainder_source, remainder, width)
        && same_register_value(quotient_source, quotient, width)
        && register_has_width(remainder_source, width)
        && register_has_width(quotient_source, width)
        && latest_definition(active, remainder_index, remainder_source) == Some(operation_index)
        && latest_definition(active, quotient_index, quotient_source) == Some(operation_index)
        && effect_has_entry_displacement(summary, remainder_store, i64::from(bytes))
        && effect_has_entry_displacement(
            summary,
            quotient_store,
            i64::from(bytes.saturating_mul(2)),
        );
    let flags_flow = !flagged || {
        let flags_store = unique_effect_rva(
            summary,
            HandlerMemoryRegion::VmStack,
            0,
            BitWidth::W64,
            false,
            true,
        )?;
        summary.vsp_delta.is_some_and(|delta| {
            effect_has_entry_displacement(summary, flags_store, i64::from(delta))
        })
    };
    (high_input_proven && low_input_proven && divisor_proven && result_flow && flags_flow).then(
        || {
            (
                operation_rva,
                quotient_store,
                "three stack operands reach DIV; quotient, remainder, and captured flags reach ordered VM-stack cells"
                    .to_owned(),
            )
        },
    )
}

#[allow(clippy::too_many_lines)]
fn multiply_flow(
    semantic: VmHandlerSemantic,
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let (_, accumulator, high_result, low_result) = unsigned_divide_registers(width)?;
    let expected = if semantic == VmHandlerSemantic::SignedMultiply {
        Mnemonic::Imul
    } else {
        Mnemonic::Mul
    };
    let (operation_rva, operation_index) = if summary.captures_native_flags_to_vsp {
        let rva = summary.captured_flags_source?;
        let idx = instruction_index(active, rva)?;
        (rva, idx)
    } else {
        let matches: Vec<_> = active
            .iter()
            .enumerate()
            .filter(|(_, d)| d.instruction.mnemonic() == expected)
            .map(|(i, d)| (d.rva, i))
            .collect();
        match matches.as_slice() {
            &[pair] => pair,
            _ => return None,
        }
    };
    let operation = &active[operation_index].instruction;
    if operation.mnemonic() != expected
        || operation.op_count() != 1
        || operation.op0_kind() != OpKind::Register
        || !register_has_width(operation.op0_register(), width)
        || canonical(operation.op0_register()) == Register::RAX
    {
        return None;
    }
    let multiplier = operation.op0_register();
    let bytes = width.bytes();
    let multiplier_definition = latest_definition(active, operation_index, multiplier)?;
    let accumulator_definition = latest_definition(active, operation_index, accumulator)?;
    let inputs_proven = definition_is_load(
        active,
        summary,
        multiplier_definition,
        multiplier,
        HandlerMemoryRegion::VmStack,
        0,
        width,
    ) && definition_is_load(
        active,
        summary,
        accumulator_definition,
        accumulator,
        HandlerMemoryRegion::VmStack,
        i64::from(bytes),
        width,
    );
    let store_base = if summary.captures_native_flags_to_vsp { 8 } else { 0 };
    let high_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        store_base,
        width,
        false,
        true,
    )?;
    let low_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        store_base.saturating_add(i64::from(bytes)),
        width,
        false,
        true,
    )?;
    let high_index = instruction_index(active, high_store)?;
    let low_index = instruction_index(active, low_store)?;
    let high_source = store_source(&active[high_index].instruction)?;
    let low_source = store_source(&active[low_index].instruction)?;
    let results_proven = same_register_value(high_source, high_result, width)
        && same_register_value(low_source, low_result, width)
        && register_has_width(high_source, width)
        && register_has_width(low_source, width)
        && latest_definition(active, high_index, high_source) == Some(operation_index)
        && latest_definition(active, low_index, low_source) == Some(operation_index)
        && effect_has_entry_displacement(summary, high_store, 0)
        && effect_has_entry_displacement(summary, low_store, i64::from(bytes));
    let flags_proven = if summary.captures_native_flags_to_vsp {
        let flags_store = unique_effect_rva(
            summary,
            HandlerMemoryRegion::VmStack,
            0,
            BitWidth::W64,
            false,
            true,
        )?;
        effect_has_entry_displacement(summary, flags_store, -8)
    } else {
        true
    };
    (inputs_proven && results_proven && flags_proven).then(|| {
        (
            operation_rva,
            low_store,
            "two stack operands reach MUL; high/low product and captured flags reach ordered VM-stack cells"
                .to_owned(),
        )
    })
}

fn narrow_vsp_push_flow(width: BitWidth, summary: &HandlerEffectSummary) -> Option<Rva> {
    let [push] = summary.narrow_vsp_pushes.as_slice() else {
        return None;
    };
    let store = unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)?;
    let delta = i64::from(width.bytes()).checked_neg()?;
    (push.rva == store
        && push.width_bytes == width.bytes()
        && summary.vsp_delta == i32::try_from(delta).ok()
        && effect_has_entry_displacement(summary, store, delta))
    .then_some(store)
}

fn narrow_vsp_load_flow(width: BitWidth, summary: &HandlerEffectSummary) -> Option<Rva> {
    let [load] = summary.narrow_vsp_loads.as_slice() else {
        return None;
    };
    let read = unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, true, false)?;
    (load.rva == read
        && load.width_bytes == width.bytes()
        && effect_has_entry_displacement(summary, read, 0))
    .then_some(read)
}

fn no_other_writes_between(
    active: &[&DecodedInstruction],
    from: usize,
    to: usize,
    register: Register,
    except: usize,
) -> bool {
    let mut factory = InstructionInfoFactory::new();
    ((from + 1)..to).all(|index| {
        index == except
            || !writes_register(
                &mut factory,
                &active[index].instruction,
                canonical(register),
            )
    })
}

#[allow(clippy::too_many_lines)]
fn resized_shift_flow(
    semantic: VmHandlerSemantic,
    input_width: BitWidth,
    output_width: BitWidth,
    resize: crate::ResizeOp,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    if resize != crate::ResizeOp::ZeroExtend || input_width.bits() >= output_width.bits() {
        return None;
    }
    let expected = match semantic {
        VmHandlerSemantic::ShiftLeft => Mnemonic::Shl,
        VmHandlerSemantic::ShiftRightLogical => Mnemonic::Shr,
        VmHandlerSemantic::ShiftRightArithmetic => Mnemonic::Sar,
        VmHandlerSemantic::RotateLeft => Mnemonic::Rol,
        VmHandlerSemantic::RotateRight => Mnemonic::Ror,
        _ => return None,
    };
    let delta = i64::from(summary.vsp_delta?);
    let result_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        8,
        output_width,
        false,
        true,
    )?;
    if !effect_has_entry_displacement(summary, result_store, delta.checked_add(8)?) {
        return None;
    }
    let store_index = instruction_index(active, result_store)?;
    let result_register = store_source(&active[store_index].instruction)?;
    if !register_has_width(result_register, output_width) {
        return None;
    }
    let operation_rva = summary.captured_flags_source?;
    let operation_index = instruction_index(active, operation_rva)?;
    let operation = &active[operation_index].instruction;
    if operation.mnemonic() != expected
        || operation.op0_kind() != OpKind::Register
        || operation.op1_kind() != OpKind::Register
        || !register_has_width(operation.op0_register(), input_width)
        || !same_register_value(operation.op0_register(), result_register, input_width)
        || latest_definition(active, store_index, result_register) != Some(operation_index)
    {
        return None;
    }
    let value_register = operation.op0_register();
    let first_load = latest_definition(active, operation_index, value_register)?;
    let first_instruction = &active[first_load].instruction;
    let value_proven = first_instruction.mnemonic() == Mnemonic::Movzx
        && first_instruction.op0_kind() == OpKind::Register
        && first_instruction.op0_register().size()
            >= usize::try_from(output_width.bytes()).unwrap_or(usize::MAX)
        && definition_is_load(
            active,
            summary,
            first_load,
            value_register,
            HandlerMemoryRegion::VmStack,
            0,
            input_width,
        )
        && summary.resize_operations.iter().any(|effect| {
            effect.rva == active[first_load].rva
                && effect.operation == resize
                && effect.input_width == input_width
                && effect.output_width.bits() >= output_width.bits()
        })
        && no_other_writes_between(
            active,
            first_load,
            store_index,
            value_register,
            operation_index,
        );
    let count_register = operation.op1_register();
    let count_proven = canonical(count_register) != canonical(value_register)
        && latest_definition(active, operation_index, count_register).is_some_and(|definition| {
            definition_is_load(
                active,
                summary,
                definition,
                count_register,
                HandlerMemoryRegion::VmStack,
                i64::from(output_width.bytes()),
                BitWidth::W8,
            )
        });
    let flags_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        0,
        BitWidth::W64,
        false,
        true,
    )?;
    (value_proven && count_proven && effect_has_entry_displacement(summary, flags_store, delta))
        .then(|| {
            (
                operation_rva,
                result_store,
                "narrow shift value and count reach the native operation; its zero-extended result and flags reach the VM stack"
                    .to_owned(),
            )
        })
}

fn double_shift_flow(
    semantic: VmHandlerSemantic,
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let expected = match semantic {
        VmHandlerSemantic::ShiftLeftDouble => Mnemonic::Shld,
        VmHandlerSemantic::ShiftRightDouble => Mnemonic::Shrd,
        _ => return None,
    };
    let bytes = width.bytes();
    let delta = i64::from(summary.vsp_delta?);
    let (operation_rva, operation_index) = if summary.captures_native_flags_to_vsp {
        let rva = summary.captured_flags_source?;
        let idx = instruction_index(active, rva)?;
        (rva, idx)
    } else {
        let matches: Vec<_> = active
            .iter()
            .enumerate()
            .filter(|(_, d)| d.instruction.mnemonic() == expected)
            .map(|(i, d)| (d.rva, i))
            .collect();
        match matches.as_slice() {
            &[pair] => pair,
            _ => return None,
        }
    };
    let operation = &active[operation_index].instruction;
    if operation.mnemonic() != expected
        || operation.op_count() != 3
        || operation.op0_kind() != OpKind::Register
        || operation.op1_kind() != OpKind::Register
        || operation.op2_kind() != OpKind::Register
        || !register_has_width(operation.op0_register(), width)
        || !register_has_width(operation.op1_register(), width)
    {
        return None;
    }
    let destination = operation.op0_register();
    let source = operation.op1_register();
    let count = operation.op2_register();
    if canonical(destination) == canonical(source)
        || canonical(count) == canonical(destination)
        || canonical(count) == canonical(source)
    {
        return None;
    }
    let loaded = |register: Register, displacement: i64, load_width: BitWidth| {
        latest_definition(active, operation_index, register).is_some_and(|definition| {
            definition_is_load(
                active,
                summary,
                definition,
                register,
                HandlerMemoryRegion::VmStack,
                displacement,
                load_width,
            )
        })
    };
    let inputs_proven = loaded(destination, 0, width)
        && loaded(source, i64::from(bytes), width)
        && loaded(count, i64::from(bytes.saturating_mul(2)), BitWidth::W8)
        && same_register_value(count, Register::CL, BitWidth::W8);
    let result_disp = if summary.captures_native_flags_to_vsp { 8 } else { 0 };
    let result_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        result_disp,
        width,
        false,
        true,
    )?;
    let store_index = instruction_index(active, result_store)?;
    let result_register = store_source(&active[store_index].instruction)?;
    let result_proven = register_has_width(result_register, width)
        && same_register_value(result_register, destination, width)
        && latest_definition(active, store_index, result_register) == Some(operation_index)
        && effect_has_entry_displacement(summary, result_store, delta.checked_add(result_disp)?);
    let flags_ok = if summary.captures_native_flags_to_vsp {
        let flags_store = unique_effect_rva(
            summary,
            HandlerMemoryRegion::VmStack,
            0,
            BitWidth::W64,
            false,
            true,
        )?;
        effect_has_entry_displacement(summary, flags_store, delta)
    } else {
        true
    };
    (inputs_proven && result_proven && flags_ok).then(|| {
        (
            operation_rva,
            result_store,
            "destination, source and count stack operands reach the double shift; its result and flags reach the VM stack"
                .to_owned(),
        )
    })
}

fn cpuid_flow(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let [operation_rva] = summary.cpuid_reads.as_slice() else {
        return None;
    };
    let operation_index = instruction_index(active, *operation_rva)?;
    if active[operation_index].instruction.mnemonic() != Mnemonic::Cpuid {
        return None;
    }
    // Two proven layouts, distinguished by the net VSP delta:
    //   -8  : two-operand form, a leaf at stack[0] and a subleaf at stack[4];
    //   -12 : leaf-only form, a single leaf at stack[0] (the CPUID subleaf is the
    //         native ECX on entry, an environment value, not a stack operand).
    // In both, EAX/EBX/ECX/EDX land in four ordered dword cells. The output
    // entry displacements shift with the VSP delta.
    let leaf_only = match summary.vsp_delta {
        Some(-8) => false,
        Some(-12) => true,
        _ => return None,
    };
    let leaf_proven =
        latest_definition(active, operation_index, Register::EAX).is_some_and(|definition| {
            definition_is_load(
                active,
                summary,
                definition,
                Register::EAX,
                HandlerMemoryRegion::VmStack,
                0,
                BitWidth::W32,
            )
        });
    // The leaf-only form has no stack subleaf to prove; its subleaf is the
    // unconstrained entry ECX, modelled as an environment value downstream.
    let subleaf_proven = leaf_only
        || latest_definition(active, operation_index, Register::ECX).is_some_and(|definition| {
            definition_is_load(
                active,
                summary,
                definition,
                Register::ECX,
                HandlerMemoryRegion::VmStack,
                4,
                BitWidth::W32,
            )
        });
    let mut last_store = None;
    let output_layout = if leaf_only {
        [
            (12, 0, Register::EAX),
            (8, -4, Register::EBX),
            (4, -8, Register::ECX),
            (0, -12, Register::EDX),
        ]
    } else {
        [
            (12, 4, Register::EAX),
            (8, 0, Register::EBX),
            (4, -4, Register::ECX),
            (0, -8, Register::EDX),
        ]
    };
    let outputs = output_layout
    .into_iter()
    .all(|(displacement, entry, register)| {
        let Some(store) = unique_effect_rva(
            summary,
            HandlerMemoryRegion::VmStack,
            displacement,
            BitWidth::W32,
            false,
            true,
        ) else {
            return false;
        };
        last_store = Some(store);
        let Some(index) = instruction_index(active, store) else {
            return false;
        };
        store_source(&active[index].instruction).is_some_and(|source| {
            register_has_width(source, BitWidth::W32)
                && same_register_value(source, register, BitWidth::W32)
                && latest_definition(active, index, source) == Some(operation_index)
        }) && effect_has_entry_displacement(summary, store, entry)
    });
    (leaf_proven && subleaf_proven && outputs).then(|| {
        (
            *operation_rva,
            last_store.unwrap_or(*operation_rva),
            "leaf and sub-leaf stack operands reach CPUID; EAX/EBX/ECX/EDX reach ordered VM-stack cells"
                .to_owned(),
        )
    })
}

fn pop_flags_flow(
    trace: &DirectJumpTrace,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let [restore] = summary.native_flag_restores.as_slice() else {
        return None;
    };
    let restore_index = instruction_index(active, *restore)?;
    if active[restore_index].instruction.mnemonic() != Mnemonic::Popfq {
        return None;
    }
    let push_index = restore_index.checked_sub(1)?;
    let push = &active[push_index].instruction;
    if push.mnemonic() != Mnemonic::Push
        || push.op0_kind() != OpKind::Register
        || push.op0_register().size() != 8
    {
        return pop_flags_memory_push_flow(trace, active, summary, restore_index);
    }
    let register = push.op0_register();
    let definition = latest_definition(active, push_index, register)?;
    definition_is_load(
        active,
        summary,
        definition,
        register,
        HandlerMemoryRegion::VmStack,
        0,
        BitWidth::W64,
    )
    .then(|| {
        (
            *restore,
            active[definition].rva,
            "the qword popped from the VM stack reaches POPFQ through a native push".to_owned(),
        )
    })
}

/// `push qword ptr [vsp]` straight onto the native stack, then `popfq`: the
/// popped VM-stack qword reaches the flags with no register in between. VSP
/// adjustments may sit between the push and the `popfq`; nothing else active may.
fn pop_flags_memory_push_flow(
    trace: &DirectJumpTrace,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    restore_index: usize,
) -> Option<(Rva, Rva, String)> {
    let restore = active[restore_index].rva;
    let mut push_index = restore_index;
    let push_index = loop {
        push_index = push_index.checked_sub(1)?;
        let rva = active[push_index].rva;
        if !summary.vsp_adjustments.iter().any(|adjustment| adjustment.rva == rva) {
            break push_index;
        }
    };
    let push = &active[push_index];
    let instruction = &push.instruction;
    if instruction.mnemonic() != Mnemonic::Push
        || instruction.op0_kind() != OpKind::Memory
        || instruction.memory_size().size() != 8
        || !has_plain_memory_address(instruction)
        || instruction.memory_displacement64() != 0
        || canonical(instruction.memory_base()) == Register::RSP
        || unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, BitWidth::W64, true, false)
            != Some(push.rva)
        || !effect_has_entry_displacement(summary, push.rva, 0)
    {
        return None;
    }
    // Every raw instruction between the push and the popfq (dead ones included)
    // must leave the native stack top untouched: no memory write, no stack-pointer
    // change.
    let mut factory = InstructionInfoFactory::new();
    let mut between = trace
        .instructions()
        .skip_while(|decoded| decoded.rva != push.rva)
        .skip(1)
        .take_while(|decoded| decoded.rva != restore);
    let clean = between.all(|decoded| {
        let instruction = &decoded.instruction;
        instruction.stack_pointer_increment() == 0
            && !writes_register(&mut factory, instruction, Register::RSP)
            && !factory.info(instruction).used_memory().iter().any(|used| {
                matches!(
                    used.access(),
                    iced_x86::OpAccess::Write
                        | iced_x86::OpAccess::CondWrite
                        | iced_x86::OpAccess::ReadWrite
                        | iced_x86::OpAccess::ReadCondWrite
                )
            })
    });
    clean.then(|| {
        (
            restore,
            push.rva,
            "the top VM-stack qword reaches POPFQ through a memory-operand native push".to_owned(),
        )
    })
}

fn gs_load_flow(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let width = BitWidth::W64;
    let external_load =
        unique_effect_rva(summary, HandlerMemoryRegion::Other, 0, width, true, false)?;
    let result_store =
        unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)?;
    let load_index = instruction_index(active, external_load)?;
    let store_index = instruction_index(active, result_store)?;
    let load = &active[load_index].instruction;
    let destination = load_destination(load)?;
    let source = store_source(&active[store_index].instruction)?;
    if load.mnemonic() != Mnemonic::Mov
        || load.segment_prefix() != Register::GS
        || load.memory_base().size() != 8
        || load.memory_index() != Register::None
        || !register_has_width(destination, width)
        || !register_has_width(source, width)
        || !same_register_value(destination, source, width)
        || latest_definition(active, store_index, source) != Some(load_index)
        || summary.vsp_delta != Some(0)
        || !effect_has_entry_displacement(summary, result_store, 0)
    {
        return None;
    }
    let pointer_definition = latest_definition(active, load_index, load.memory_base())?;
    definition_is_load(
        active,
        summary,
        pointer_definition,
        load.memory_base(),
        HandlerMemoryRegion::VmStack,
        0,
        width,
    )
    .then(|| {
        (
            external_load,
            result_store,
            "VM-stack pointer reaches the GS-relative load and its value reaches the VM stack"
                .to_owned(),
        )
    })
}

fn external_pointer_definition(
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
    index: usize,
    instruction: &Instruction,
    region: HandlerMemoryRegion,
    width: BitWidth,
) -> Option<usize> {
    let summary_ok = summary.memory.iter().any(|m| {
        m.rva == active[index].rva
            && m.region == region
            && m.displacement == 0
            && m.index.is_none()
            && m.width_bytes == width.bytes()
    });
    if !has_flat_segment_address(instruction)
        || (!has_plain_memory_address(instruction) && !summary_ok)
    {
        return None;
    }
    let mut candidates = Vec::new();
    if instruction.memory_base() != Register::None && instruction.memory_base().size() == 8 {
        candidates.push(instruction.memory_base());
    }
    if instruction.memory_index() != Register::None
        && instruction.memory_index().size() == 8
        && instruction.memory_index_scale() == 1
    {
        candidates.push(instruction.memory_index());
    }
    candidates.into_iter().find_map(|reg| {
        let def = latest_definition(active, index, reg)?;
        definition_is_load(
            active,
            summary,
            def,
            reg,
            HandlerMemoryRegion::VmStack,
            0,
            BitWidth::W64,
        )
        .then_some(def)
    })
}

fn memory_load_flow(
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let external_load =
        unique_effect_rva(summary, HandlerMemoryRegion::Other, 0, width, true, false)?;
    let result_store =
        unique_effect_rva(summary, HandlerMemoryRegion::VmStack, 0, width, false, true)?;
    if !source_reaches_store_from_load(
        active,
        summary,
        result_store,
        external_load,
        HandlerMemoryRegion::Other,
        0,
        width,
    ) {
        return None;
    }
    if !summary
        .vsp_delta
        .is_some_and(|delta| effect_has_entry_displacement(summary, result_store, i64::from(delta)))
    {
        return None;
    }
    let load_index = instruction_index(active, external_load)?;
    let load_instruction = &active[load_index].instruction;
    external_pointer_definition(
        active,
        summary,
        load_index,
        load_instruction,
        HandlerMemoryRegion::Other,
        width,
    )
    .is_some()
    .then(|| {
        (
            external_load,
            result_store,
            "VM-stack pointer reaches the external load and its value reaches the VM stack"
                .to_owned(),
        )
    })
}

fn resized_memory_load_flow(
    input_width: BitWidth,
    output_width: BitWidth,
    resize: crate::ResizeOp,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let resize_effects = summary
        .resize_operations
        .iter()
        .filter(|effect| {
            effect.operation == resize
                && effect.input_width == input_width
                && effect.output_width == output_width
        })
        .collect::<Vec<_>>();
    let [resize_effect] = resize_effects.as_slice() else {
        return None;
    };
    let external_load = unique_effect_rva(
        summary,
        HandlerMemoryRegion::Other,
        0,
        input_width,
        true,
        false,
    )?;
    if external_load != resize_effect.rva {
        return None;
    }
    let result_store = unique_effect_rva(
        summary,
        HandlerMemoryRegion::VmStack,
        0,
        output_width,
        false,
        true,
    )?;
    let load_index = instruction_index(active, external_load)?;
    let store_index = instruction_index(active, result_store)?;
    let load = &active[load_index].instruction;
    let store = &active[store_index].instruction;
    let destination = load_destination(load)?;
    let source = store_source(store)?;
    let expected_mnemonic = match resize {
        crate::ResizeOp::ZeroExtend => load.mnemonic() == Mnemonic::Movzx,
        crate::ResizeOp::SignExtend => {
            matches!(load.mnemonic(), Mnemonic::Movsx | Mnemonic::Movsxd)
        }
        crate::ResizeOp::Truncate => false,
    };
    if !expected_mnemonic
        || !register_has_width(destination, output_width)
        || !same_register_value(destination, source, output_width)
        || latest_definition(active, store_index, source) != Some(load_index)
        || !summary.vsp_delta.is_some_and(|delta| {
            effect_has_entry_displacement(summary, result_store, i64::from(delta))
        })
    {
        return None;
    }
    external_pointer_definition(
        active,
        summary,
        load_index,
        load,
        HandlerMemoryRegion::Other,
        input_width,
    )
    .is_some()
    .then(|| {
        (
            external_load,
            result_store,
            format!(
                "VM-stack pointer reaches an external {input_width:?} load whose value is {resize:?} to {output_width:?} and reaches the VM stack"
            ),
        )
    })
}

fn memory_store_flow(
    width: BitWidth,
    active: &[&DecodedInstruction],
    summary: &HandlerEffectSummary,
) -> Option<(Rva, Rva, String)> {
    let external_store =
        unique_effect_rva(summary, HandlerMemoryRegion::Other, 0, width, false, true)?;
    let store_index = instruction_index(active, external_store)?;
    let instruction = &active[store_index].instruction;
    let source = store_source(instruction)?;
    if !register_has_width(source, width) {
        return None;
    }
    let pointer_definition = external_pointer_definition(
        active,
        summary,
        store_index,
        instruction,
        HandlerMemoryRegion::Other,
        width,
    )?;
    let value_definition = latest_definition(active, store_index, source)?;
    definition_is_load(
        active,
        summary,
        value_definition,
        source,
        HandlerMemoryRegion::VmStack,
        8,
        width,
    )
    .then(|| {
        (
            active[pointer_definition].rva,
            external_store,
            "VM-stack pointer and value reach the external store".to_owned(),
        )
    })
}

/// Proves the minimal register def-use links required by a structural handler
/// classification. Shape agreement alone is not sufficient for execution.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn prove_handler_value_flow(
    trace: &DirectJumpTrace,
    slice: &NativeBackwardSlice,
    summary: &HandlerEffectSummary,
    analysis: &VmHandlerAnalysis,
    operand_consumer: Option<Rva>,
    operand_register: Option<Register>,
    operand_full_register_value_proven: bool,
) -> HandlerValueFlowProof {
    let active = active_prefix(trace, slice, summary.semantic_end);
    let flow = analysis
        .operation_width
        .and_then(|width| match analysis.semantic {
            VmHandlerSemantic::ConstantPush
            | VmHandlerSemantic::VirtualRegisterRead
            | VmHandlerSemantic::VirtualRegisterWrite => operand_flow(
                analysis.semantic,
                width,
                analysis.input_width,
                analysis.resize,
                &active,
                summary,
                operand_consumer,
                operand_register,
                operand_full_register_value_proven,
                analysis.operand_width,
            ),
            VmHandlerSemantic::Add
            | VmHandlerSemantic::Sub
            | VmHandlerSemantic::Nor
            | VmHandlerSemantic::Nand
            | VmHandlerSemantic::ShiftLeft
            | VmHandlerSemantic::ShiftRightLogical
            | VmHandlerSemantic::ShiftRightArithmetic
            | VmHandlerSemantic::RotateLeft
            | VmHandlerSemantic::RotateRight => {
                let flow = match (analysis.semantic, analysis.input_width, analysis.resize) {
                    (
                        VmHandlerSemantic::Add
                        | VmHandlerSemantic::Sub
                        | VmHandlerSemantic::Nor
                        | VmHandlerSemantic::Nand,
                        Some(input_width),
                        Some(resize),
                    ) => resized_binary_flow(
                        analysis.semantic,
                        input_width,
                        width,
                        resize,
                        &active,
                        summary,
                    ),
                    (
                        VmHandlerSemantic::ShiftLeft
                        | VmHandlerSemantic::ShiftRightLogical
                        | VmHandlerSemantic::ShiftRightArithmetic
                        | VmHandlerSemantic::RotateLeft
                        | VmHandlerSemantic::RotateRight,
                        Some(input_width),
                        Some(resize),
                    ) => resized_shift_flow(
                        analysis.semantic,
                        input_width,
                        width,
                        resize,
                        &active,
                        summary,
                    ),
                    (_, None, None) => arithmetic_flow(analysis.semantic, width, &active, summary),
                    _ => None,
                };
                flow.map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence))
            }
            VmHandlerSemantic::MemoryLoad => match (analysis.input_width, analysis.resize) {
                (Some(input_width), Some(resize)) => {
                    resized_memory_load_flow(input_width, width, resize, &active, summary)
                }
                (Some(input_width), None) if input_width == width => {
                    memory_load_flow(width, &active, summary)
                }
                _ => None,
            }
            .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::MemoryStore => memory_store_flow(width, &active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::ReadTimestampCounter => timestamp_counter_flow(&active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::UnsignedDivide => unsigned_divide_flow(width, &active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::Mul | VmHandlerSemantic::SignedMultiply => {
                multiply_flow(analysis.semantic, width, &active, summary)
                    .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence))
            }
            VmHandlerSemantic::ShiftLeftDouble | VmHandlerSemantic::ShiftRightDouble => {
                double_shift_flow(analysis.semantic, width, &active, summary)
                    .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence))
            }
            VmHandlerSemantic::GsRelativeLoad => gs_load_flow(&active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::Cpuid => cpuid_flow(&active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::PopFlags => pop_flags_flow(trace, &active, summary)
                .map(|(producer, consumer, evidence)| (Some(producer), consumer, evidence)),
            VmHandlerSemantic::Push if width != BitWidth::W64 => {
                narrow_vsp_push_flow(width, summary).map(|consumer| {
                    (
                        None,
                        consumer,
                        "low bytes of the pre-adjustment VSP reach the unique narrow stack store"
                            .to_owned(),
                    )
                })
            }
            VmHandlerSemantic::Pop if width != BitWidth::W64 => {
                narrow_vsp_load_flow(width, summary).map(|consumer| {
                    (
                        None,
                        consumer,
                        "low VSP bytes are defined by the unique narrow load from the stack top"
                            .to_owned(),
                    )
                })
            }
            VmHandlerSemantic::Push
                if summary.pushes_pre_adjustment_vsp && summary.vsp_delta == Some(-8) =>
            {
                unique_effect_rva(
                    summary,
                    HandlerMemoryRegion::VmStack,
                    0,
                    BitWidth::W64,
                    false,
                    true,
                )
                .filter(|consumer| effect_has_entry_displacement(summary, *consumer, -8))
                .map(|consumer| {
                    (
                        None,
                        consumer,
                        "pre-adjustment VSP reaches its unique stack store".to_owned(),
                    )
                })
            }
            VmHandlerSemantic::Pop if summary.loads_vsp_from_top => unique_effect_rva(
                summary,
                HandlerMemoryRegion::VmStack,
                0,
                BitWidth::W64,
                true,
                false,
            )
            .filter(|consumer| effect_has_entry_displacement(summary, *consumer, 0))
            .map(|consumer| {
                (
                    None,
                    consumer,
                    "VSP is defined by the unique qword load from its current top".to_owned(),
                )
            }),
            VmHandlerSemantic::UnconditionalBranch
                if summary.loads_vip_from_vsp
                    && summary.resets_key_from_vip
                    && summary.reinitializes_handler_base =>
            {
                unique_effect_rva(
                    summary,
                    HandlerMemoryRegion::VmStack,
                    0,
                    BitWidth::W64,
                    true,
                    false,
                )
                .filter(|consumer| effect_has_entry_displacement(summary, *consumer, 0))
                .map(|consumer| {
                    (
                        None,
                        consumer,
                        "final VIP and key alias the popped target and the handler base is static"
                            .to_owned(),
                    )
                })
            }
            _ => None,
        });
    let proven = flow.is_some();
    let (producer, consumer, evidence) = flow.map_or_else(
        || {
            (
                None,
                None,
                vec!["required register def-use links were not proven".to_owned()],
            )
        },
        |(producer, consumer, evidence)| (producer, Some(consumer), vec![evidence]),
    );
    HandlerValueFlowProof {
        schema_version: 1,
        semantic: analysis.semantic,
        proven,
        producer,
        consumer,
        evidence,
    }
}

#[cfg(test)]
mod tests {
    use iced_x86::{Code, Decoder, DecoderOptions, code_asm::*};
    use vmpx_disasm::DecodedInstruction;
    use vmpx_pe::{Rva, Va};

    use super::*;

    fn decode(mut assembler: CodeAssembler) -> Vec<DecodedInstruction> {
        let bytes = assembler.assemble(0x1_4000_1000).expect("assemble");
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1_4000_1000, DecoderOptions::NONE);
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
        instructions
    }

    #[test]
    fn distinguishes_high_and_low_byte_register_lanes() {
        assert!(!same_register_value(
            Register::AH,
            Register::AL,
            BitWidth::W8
        ));
        assert!(!same_register_value(
            Register::CH,
            Register::CL,
            BitWidth::W8
        ));
        assert!(same_register_value(
            Register::EAX,
            Register::AL,
            BitWidth::W8
        ));

        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(ch, byte_ptr(rbx)).expect("high-byte load");
        assembler.shr(al, cl).expect("low-byte shift count");
        let decoded = decode(assembler);
        let active = decoded.iter().collect::<Vec<_>>();
        assert_eq!(latest_definition(&active, 1, Register::CL), None);
    }

    #[test]
    fn rejects_truncated_or_fs_gs_external_addresses() {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(rax, qword_ptr(eax)).expect("32-bit address");
        assembler
            .mov(rbx, qword_ptr(rcx).fs())
            .expect("FS-relative address");
        assembler
            .mov(rcx, qword_ptr(rdx).ss())
            .expect("flat SS override");
        let decoded = decode(assembler);

        assert!(!has_plain_memory_address(&decoded[0].instruction));
        assert!(!has_plain_memory_address(&decoded[1].instruction));
        assert!(has_plain_memory_address(&decoded[2].instruction));
    }

    #[test]
    fn rejects_partial_or_value_replacing_context_base_updates() {
        let mut partial = CodeAssembler::new(64).expect("x64 assembler");
        partial.add(esp, 8).expect("partial adjustment");
        partial.sub(esp, 8).expect("partial inverse adjustment");
        let partial = decode(partial);
        let partial_active = partial.iter().collect::<Vec<_>>();
        assert!(!context_base_is_stable(
            &partial_active,
            partial_active.len(),
            Register::RSP,
            0,
        ));

        let mut replacement = CodeAssembler::new(64).expect("x64 assembler");
        replacement.pop(rsp).expect("replace stack pointer");
        let replacement = decode(replacement);
        let replacement_active = replacement.iter().collect::<Vec<_>>();
        assert!(!context_base_is_stable(
            &replacement_active,
            replacement_active.len(),
            Register::RSP,
            0,
        ));
    }
}
