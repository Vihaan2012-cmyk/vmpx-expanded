use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};
use serde::Serialize;
use vmpx_disasm::{
    DirectJumpTraceLimits, DirectJumpTraceStopKind, DisasmError, trace_direct_jump_fragments,
};
use vmpx_pe::{PeImage, Rva};

use crate::{RecoveryStatus, X64NativeRegister};

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VmExitRestoreSlot {
    pub register: X64NativeRegister,
    pub stack_offset: u32,
    pub pop: Rva,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VmExitReport {
    pub schema_version: u32,
    pub entry: Rva,
    pub status: RecoveryStatus,
    pub stack_switch: Option<Rva>,
    pub restored_registers: Vec<String>,
    pub restore_slots: Vec<VmExitRestoreSlot>,
    pub flags_restore: Option<Rva>,
    pub flags_stack_offset: Option<u32>,
    pub native_return: Option<Rva>,
    pub return_stack_offset: Option<u32>,
    pub frame_size: Option<u32>,
    pub confidence: u8,
    pub evidence: Vec<String>,
    pub diagnostics: Vec<String>,
}

fn canonical(register: Register) -> Register {
    register.full_register()
}

fn writes_register(
    factory: &mut InstructionInfoFactory,
    instruction: &iced_x86::Instruction,
    register: Register,
) -> bool {
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            canonical(used.register()) == canonical(register)
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                        | OpAccess::NoMemAccess
                )
        })
}

fn defines_flags(instruction: &iced_x86::Instruction) -> bool {
    instruction.rflags_written()
        | instruction.rflags_cleared()
        | instruction.rflags_set()
        | instruction.rflags_undefined()
        != 0
}

fn failure(entry: Rva, diagnostics: Vec<String>) -> VmExitReport {
    VmExitReport {
        schema_version: 2,
        entry,
        status: RecoveryStatus::Failed,
        stack_switch: None,
        restored_registers: Vec::new(),
        restore_slots: Vec::new(),
        flags_restore: None,
        flags_stack_offset: None,
        native_return: None,
        return_stack_offset: None,
        frame_size: None,
        confidence: 0,
        evidence: Vec::new(),
        diagnostics,
    }
}

/// Proves an x64 VM-exit epilogue by requiring a VSP-to-native-RSP switch,
/// stack restoration of every non-RSP general-purpose register, a final
/// POPFQ, no non-stack memory access, and a native RET. Register mutation junk
/// is accepted only when the final definition of each architectural register
/// is its corresponding POP.
///
/// # Errors
///
/// Returns native decode/mapping failures. Semantic mismatches are retained as
/// a failed structured report.
#[allow(clippy::too_many_lines)]
pub fn analyze_vm_exit(
    pe: &PeImage<'_>,
    entry: Rva,
    vsp: Register,
    limits: DirectJumpTraceLimits,
) -> Result<VmExitReport, DisasmError> {
    let mut trace = trace_direct_jump_fragments(pe, entry, limits)?;
    if trace.stop.kind != DirectJumpTraceStopKind::Return
        && crate::semantic_bootstrap::semantic_bootstrap_enabled()
        && let Some(semantic_trace) =
            crate::semantic_bootstrap::semantic_handler_trace(pe, entry, limits.max_instructions)
    {
        trace = semantic_trace;
    }
    if trace.stop.kind != DirectJumpTraceStopKind::Return {
        if std::env::var_os("VMPX_VMEXIT_DEBUG").is_some() {
            eprintln!("[vmexit-debug] entry={} stop={:?}", entry, trace.stop);
        }
        return Ok(failure(
            entry,
            vec!["native handler does not terminate in RET".to_owned()],
        ));
    }
    let syntactic = analyze_vm_exit_syntactic(entry, vsp, &trace);
    if syntactic.status == RecoveryStatus::Recovered
        || !crate::semantic_bootstrap::semantic_bootstrap_enabled()
    {
        return Ok(syntactic);
    }
    let sem = analyze_vm_exit_semantic(entry, vsp, &trace);
    if sem.is_none() && std::env::var_os("VMPX_VMEXIT_DEBUG").is_some() {
        eprintln!("[vmexit-debug] entry={} semantic returned None (vsp={:?}, insns={})", entry, vsp, trace.instructions().count());
    }
    Ok(sem.unwrap_or(syntactic))
}

fn analyze_vm_exit_syntactic(
    entry: Rva,
    vsp: Register,
    trace: &vmpx_disasm::DirectJumpTrace,
) -> VmExitReport {
    let instructions = trace.instructions().collect::<Vec<_>>();
    let stack_switch = instructions.iter().find(|decoded| {
        let instruction = &decoded.instruction;
        instruction.mnemonic() == Mnemonic::Mov
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
            && canonical(instruction.op0_register()) == Register::RSP
            && canonical(instruction.op1_register()) == canonical(vsp)
    });
    let Some(stack_switch) = stack_switch else {
        return failure(
            entry,
            vec!["VM exit does not switch native RSP to the recovered VSP".to_owned()],
        );
    };

    let required = [
        Register::RAX,
        Register::RBX,
        Register::RCX,
        Register::RDX,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    let mut factory = InstructionInfoFactory::new();
    let mut final_definitions = BTreeMap::new();
    for register in required {
        for decoded in &instructions {
            if writes_register(&mut factory, &decoded.instruction, register) {
                final_definitions.insert(register, *decoded);
            }
        }
    }
    let mut restored = BTreeSet::new();
    for register in required {
        let Some(decoded) = final_definitions.get(&register) else {
            return failure(
                entry,
                vec![format!("VM exit never restores {register:?}")],
            );
        };
        let instruction = &decoded.instruction;
        if instruction.mnemonic() != Mnemonic::Pop
            || instruction.op0_kind() != OpKind::Register
            || canonical(instruction.op0_register()) != register
        {
            return failure(
                entry,
                vec![format!(
                    "final definition of {register:?} at {} is not its stack POP",
                    decoded.rva
                )],
            );
        }
        restored.insert(register);
    }

    let flags_restore = instructions
        .iter()
        .rfind(|decoded| defines_flags(&decoded.instruction));
    let Some(flags_restore) = flags_restore else {
        return failure(
            entry,
            vec!["VM exit does not restore native flags".to_owned()],
        );
    };
    if flags_restore.instruction.mnemonic() != Mnemonic::Popfq {
        return failure(
            entry,
            vec![format!(
                "final native flags definition at {} is not POPFQ",
                flags_restore.rva
            )],
        );
    }

    let return_instruction = instructions
        .last()
        .filter(|decoded| decoded.instruction.mnemonic() == Mnemonic::Ret);
    let Some(return_instruction) = return_instruction else {
        return failure(
            entry,
            vec!["trace return stop is not a terminal near RET".to_owned()],
        );
    };
    if return_instruction.instruction.op_count() != 0 {
        return failure(
            entry,
            vec!["VM exit RET has an unsupported immediate stack adjustment".to_owned()],
        );
    }

    let stack_switch_index = instructions
        .iter()
        .position(|decoded| decoded.rva == stack_switch.rva)
        .unwrap_or(usize::MAX);
    let mut stack_offset = 0_u32;
    let mut pop_offsets = BTreeMap::new();
    let mut flags_stack_offset = None;
    let mut return_stack_offset = None;
    for decoded in instructions
        .iter()
        .skip(stack_switch_index.saturating_add(1))
    {
        let instruction = &decoded.instruction;
        match instruction.mnemonic() {
            Mnemonic::Pop if instruction.op0_kind() == OpKind::Register => {
                pop_offsets.insert(decoded.rva, stack_offset);
                stack_offset = stack_offset.saturating_add(8);
            }
            Mnemonic::Popfq => {
                flags_stack_offset = Some(stack_offset);
                stack_offset = stack_offset.saturating_add(8);
            }
            Mnemonic::Ret => {
                return_stack_offset = Some(stack_offset);
                stack_offset = stack_offset.saturating_add(8);
            }
            _ if writes_register(&mut factory, instruction, Register::RSP) => {
                return failure(
                    entry,
                    vec![format!(
                        "VM exit changes RSP outside proven POP/POPFQ/RET consumption at {}",
                        decoded.rva
                    )],
                );
            }
            _ => {}
        }
        if stack_offset == u32::MAX {
            return failure(
                entry,
                vec!["VM exit restore-frame size overflows".to_owned()],
            );
        }
    }

    let mut restore_slots = Vec::with_capacity(required.len());
    for register in required {
        let Some(decoded) = final_definitions.get(&register) else {
            return failure(
                entry,
                vec![format!(
                    "restored register {register:?} lost its proven final definition"
                )],
            );
        };
        let Some(stack_offset) = pop_offsets.get(&decoded.rva).copied() else {
            return failure(
                entry,
                vec![format!(
                    "final POP restoring {register:?} has no proven stack offset"
                )],
            );
        };
        let Some(register) = X64NativeRegister::from_iced(register) else {
            return failure(
                entry,
                vec!["restored register has no x64 architectural identity".to_owned()],
            );
        };
        restore_slots.push(VmExitRestoreSlot {
            register,
            stack_offset,
            pop: decoded.rva,
        });
    }
    restore_slots.sort_by_key(|slot| slot.stack_offset);

    let expected_flags_offset = flags_stack_offset;
    if expected_flags_offset.is_none() || return_stack_offset.is_none() {
        return failure(
            entry,
            vec!["VM exit has no exact flags/return stack consumption".to_owned()],
        );
    }

    for decoded in &instructions {
        let instruction = &decoded.instruction;
        let info = factory.info(instruction);
        if !info.used_memory().is_empty()
            && !matches!(
                instruction.mnemonic(),
                Mnemonic::Pop | Mnemonic::Popfq | Mnemonic::Ret
            )
        {
            return failure(
                entry,
                vec![format!(
                    "VM exit performs non-restore memory access at {}",
                    decoded.rva
                )],
            );
        }
    }

    let first_pop_index = instructions
        .iter()
        .position(|decoded| decoded.instruction.mnemonic() == Mnemonic::Pop)
        .unwrap_or(0);
    if stack_switch_index >= first_pop_index {
        return failure(
            entry,
            vec!["native RSP switch does not dominate register restoration".to_owned()],
        );
    }

    let restored_registers = restored
        .into_iter()
        .map(|register| format!("{register:?}"))
        .collect::<Vec<_>>();
    VmExitReport {
        schema_version: 2,
        entry,
        status: RecoveryStatus::Recovered,
        stack_switch: Some(stack_switch.rva),
        restored_registers,
        restore_slots,
        flags_restore: Some(flags_restore.rva),
        flags_stack_offset,
        native_return: Some(return_instruction.rva),
        return_stack_offset,
        frame_size: Some(stack_offset),
        confidence: 100,
        evidence: vec![
            "native RSP is restored from the proven VM stack pointer".to_owned(),
            "all fifteen non-RSP x64 general-purpose registers have final definitions from POP"
                .to_owned(),
            "POPFQ is the final native-flags definition".to_owned(),
            "epilogue performs no non-restore memory access".to_owned(),
            "restored native stack supplies the terminal RET continuation".to_owned(),
        ],
        diagnostics: Vec::new(),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ExitVal {
    VspOffset(i64),
    VspLoad { offset: i64, at: Rva },
    Const(u64),
    Unknown,
}

fn exit_reg_mask(bits: usize) -> u64 {
    match bits {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

fn exit_sext(val: u64, from_bytes: usize) -> u64 {
    match from_bytes {
        1 => (val as i8) as i64 as u64,
        2 => (val as i16) as i64 as u64,
        4 => (val as i32) as i64 as u64,
        _ => val,
    }
}

fn analyze_vm_exit_semantic(
    entry: Rva,
    vsp: Register,
    trace: &vmpx_disasm::DirectJumpTrace,
) -> Option<VmExitReport> {
    let instructions: Vec<_> = trace.instructions().collect();
    let return_instruction = instructions
        .last()
        .filter(|decoded| decoded.instruction.mnemonic() == Mnemonic::Ret && decoded.instruction.op_count() == 0)?;

    let mut regs: BTreeMap<Register, ExitVal> = BTreeMap::new();
    regs.insert(canonical(vsp), ExitVal::VspOffset(0));
    let mut stack_slots: BTreeMap<i64, ExitVal> = BTreeMap::new();
    let mut stack_bytes: BTreeMap<i64, u8> = BTreeMap::new();
    let mut flags_val: Option<(ExitVal, Rva)> = None;
    let mut stack_switch: Option<Rva> = None;
    let mut cf = false;
    let mut zf = false;
    let mut sf = false;
    let mut of = false;

    let write_stack = |stack_slots: &mut BTreeMap<i64, ExitVal>,
                       stack_bytes: &mut BTreeMap<i64, u8>,
                       off: i64,
                       size: usize,
                       val: ExitVal| {
        for b in 0..size {
            stack_bytes.remove(&off.wrapping_add(b as i64));
        }
        if size == 8 {
            stack_slots.insert(off, val.clone());
        } else {
            stack_slots.remove(&off);
        }
        if let ExitVal::Const(v) = val {
            for b in 0..size.min(8) {
                stack_bytes.insert(off.wrapping_add(b as i64), ((v >> (b * 8)) & 0xff) as u8);
            }
        }
    };

    let read_stack = |stack_slots: &BTreeMap<i64, ExitVal>,
                      stack_bytes: &BTreeMap<i64, u8>,
                      off: i64,
                      size: usize,
                      at: Rva|
     -> ExitVal {
        if size == 8
            && let Some(val) = stack_slots.get(&off)
        {
            return val.clone();
        }
        if (1..=8).contains(&size) {
            let mut acc = 0_u64;
            let mut all_const = true;
            for b in 0..size {
                if let Some(&byte) = stack_bytes.get(&off.wrapping_add(b as i64)) {
                    acc |= u64::from(byte) << (b * 8);
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const {
                return ExitVal::Const(acc);
            }
        }
        if size == 8 {
            ExitVal::VspLoad { offset: off, at }
        } else {
            ExitVal::Unknown
        }
    };

    let read_reg = |regs: &BTreeMap<Register, ExitVal>, r: Register| -> ExitVal {
        if r == Register::None {
            return ExitVal::Const(0);
        }
        let canon = canonical(r);
        let Some(val) = regs.get(&canon) else {
            return ExitVal::Unknown;
        };
        if r == canon {
            return val.clone();
        }
        match val {
            ExitVal::Const(v) => {
                let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH) {
                    8
                } else {
                    0
                };
                ExitVal::Const((v >> shift) & exit_reg_mask(r.size()))
            }
            _ => ExitVal::Unknown,
        }
    };

    let write_reg = |regs: &mut BTreeMap<Register, ExitVal>, r: Register, val: ExitVal| {
        if r == Register::None {
            return;
        }
        let canon = canonical(r);
        let sz = r.size();
        if sz == 8 {
            regs.insert(canon, val);
        } else if sz == 4 {
            match val {
                ExitVal::Const(v) => {
                    regs.insert(canon, ExitVal::Const(v & 0xffff_ffff));
                }
                _ => {
                    regs.insert(canon, ExitVal::Unknown);
                }
            }
        } else {
            let prev = match regs.get(&canon) {
                Some(ExitVal::Const(v)) => *v,
                _ => {
                    regs.insert(canon, ExitVal::Unknown);
                    return;
                }
            };
            let ExitVal::Const(v) = val else {
                regs.insert(canon, ExitVal::Unknown);
                return;
            };
            let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH) {
                8
            } else {
                0
            };
            let m = exit_reg_mask(sz) << shift;
            regs.insert(canon, ExitVal::Const((prev & !m) | ((v << shift) & m)));
        }
    };

    let eval_ea = |regs: &BTreeMap<Register, ExitVal>, ins: &iced_x86::Instruction| -> Option<ExitVal> {
        if ins.is_ip_rel_memory_operand() {
            return Some(ExitVal::Const(ins.ip_rel_memory_address()));
        }
        let base = read_reg(regs, ins.memory_base());
        let idx_val = read_reg(regs, ins.memory_index());
        let scale = i64::from(ins.memory_index_scale());
        let disp = ins.memory_displacement64() as i64;
        match (base, idx_val) {
            (ExitVal::VspOffset(b), ExitVal::Const(i)) => {
                Some(ExitVal::VspOffset(b.wrapping_add((i as i64).wrapping_mul(scale)).wrapping_add(disp)))
            }
            (ExitVal::Const(b), ExitVal::VspOffset(i)) if scale == 1 => {
                Some(ExitVal::VspOffset(i.wrapping_add(b as i64).wrapping_add(disp)))
            }
            (ExitVal::Const(b), ExitVal::Const(i)) => Some(ExitVal::Const(
                (b as i64)
                    .wrapping_add((i as i64).wrapping_mul(scale))
                    .wrapping_add(disp) as u64,
            )),
            _ => None,
        }
    };

    let read_op = |regs: &BTreeMap<Register, ExitVal>,
                   stack_slots: &BTreeMap<i64, ExitVal>,
                   stack_bytes: &BTreeMap<i64, u8>,
                   ins: &iced_x86::Instruction,
                   op: u32,
                   at: Rva|
     -> ExitVal {
        match ins.op_kind(op) {
            OpKind::Register => read_reg(regs, ins.op_register(op)),
            OpKind::Immediate8 | OpKind::Immediate8_2nd | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32to64 | OpKind::Immediate64 => {
                ExitVal::Const(ins.immediate(op))
            }
            OpKind::Memory => match eval_ea(regs, ins) {
                Some(ExitVal::VspOffset(off)) => {
                    read_stack(stack_slots, stack_bytes, off, ins.memory_size().size(), at)
                }
                _ => ExitVal::Unknown,
            },
            _ => ExitVal::Unknown,
        }
    };

    for decoded in &instructions {
        let ins = &decoded.instruction;
        match ins.mnemonic() {
            Mnemonic::Mov => {
                let val = read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva);
                match ins.op0_kind() {
                    OpKind::Register => {
                        let dst = ins.op0_register();
                        if canonical(dst) == Register::RSP && matches!(val, ExitVal::VspOffset(_)) {
                            stack_switch.get_or_insert(decoded.rva);
                        }
                        write_reg(&mut regs, dst, val);
                    }
                    OpKind::Memory => {
                        if let Some(ExitVal::VspOffset(off)) = eval_ea(&regs, ins) {
                            write_stack(
                                &mut stack_slots,
                                &mut stack_bytes,
                                off,
                                ins.memory_size().size(),
                                val,
                            );
                        }
                    }
                    _ => {}
                }
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let src_sz = match ins.op1_kind() {
                    OpKind::Register => ins.op1_register().size(),
                    OpKind::Memory => ins.memory_size().size(),
                    _ => 0,
                };
                if src_sz > 0
                    && let ExitVal::Const(v) =
                        read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva)
                    && ins.op0_kind() == OpKind::Register
                {
                    let dst = ins.op0_register();
                    let ext = exit_sext(v, src_sz) & exit_reg_mask(dst.size());
                    write_reg(&mut regs, dst, ExitVal::Const(ext));
                } else if ins.op0_kind() == OpKind::Register {
                    write_reg(&mut regs, ins.op0_register(), ExitVal::Unknown);
                }
            }
            Mnemonic::Movzx => {
                if ins.op0_kind() == OpKind::Register {
                    let val = read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva);
                    write_reg(&mut regs, ins.op0_register(), val);
                }
            }
            Mnemonic::Cdqe => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::EAX) {
                    write_reg(&mut regs, Register::RAX, ExitVal::Const(exit_sext(v, 4)));
                } else {
                    write_reg(&mut regs, Register::RAX, ExitVal::Unknown);
                }
            }
            Mnemonic::Cwde => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::AX) {
                    write_reg(&mut regs, Register::EAX, ExitVal::Const(exit_sext(v, 2) & 0xffff_ffff));
                } else {
                    write_reg(&mut regs, Register::EAX, ExitVal::Unknown);
                }
            }
            Mnemonic::Cbw => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::AL) {
                    write_reg(&mut regs, Register::AX, ExitVal::Const(exit_sext(v, 1) & 0xffff));
                } else {
                    write_reg(&mut regs, Register::AX, ExitVal::Unknown);
                }
            }
            Mnemonic::Cwd => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::AX) {
                    let dx = if (v & 0x8000) != 0 { 0xffff } else { 0 };
                    write_reg(&mut regs, Register::DX, ExitVal::Const(dx));
                } else {
                    write_reg(&mut regs, Register::DX, ExitVal::Unknown);
                }
            }
            Mnemonic::Cdq => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::EAX) {
                    let edx = if (v & 0x8000_0000) != 0 { 0xffff_ffff } else { 0 };
                    write_reg(&mut regs, Register::EDX, ExitVal::Const(edx));
                } else {
                    write_reg(&mut regs, Register::EDX, ExitVal::Unknown);
                }
            }
            Mnemonic::Cqo => {
                if let ExitVal::Const(v) = read_reg(&regs, Register::RAX) {
                    let rdx = if (v & 0x8000_0000_0000_0000) != 0 {
                        u64::MAX
                    } else {
                        0
                    };
                    write_reg(&mut regs, Register::RDX, ExitVal::Const(rdx));
                } else {
                    write_reg(&mut regs, Register::RDX, ExitVal::Unknown);
                }
            }
            Mnemonic::Lea => {
                if ins.op0_kind() == OpKind::Register {
                    let val = eval_ea(&regs, ins).unwrap_or(ExitVal::Unknown);
                    write_reg(&mut regs, ins.op0_register(), val);
                }
            }
            Mnemonic::Push => {
                let val = read_op(&regs, &stack_slots, &stack_bytes, ins, 0, decoded.rva);
                if let ExitVal::VspOffset(off) = read_reg(&regs, Register::RSP) {
                    let new_off = off.wrapping_sub(8);
                    write_reg(&mut regs, Register::RSP, ExitVal::VspOffset(new_off));
                    write_stack(&mut stack_slots, &mut stack_bytes, new_off, 8, val);
                }
            }
            Mnemonic::Pop => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    if let ExitVal::VspOffset(off) = read_reg(&regs, Register::RSP) {
                        let val = read_stack(&stack_slots, &stack_bytes, off, 8, decoded.rva);
                        write_reg(&mut regs, Register::RSP, ExitVal::VspOffset(off.wrapping_add(8)));
                        write_reg(&mut regs, dst, val);
                    } else {
                        write_reg(&mut regs, dst, ExitVal::Unknown);
                    }
                }
            }
            Mnemonic::Popfq => {
                if let ExitVal::VspOffset(off) = read_reg(&regs, Register::RSP) {
                    let val = read_stack(&stack_slots, &stack_bytes, off, 8, decoded.rva);
                    write_reg(&mut regs, Register::RSP, ExitVal::VspOffset(off.wrapping_add(8)));
                    flags_val = Some((val, decoded.rva));
                }
            }
            Mnemonic::Call => {
                if let ExitVal::VspOffset(off) = read_reg(&regs, Register::RSP) {
                    let new_off = off.wrapping_sub(8);
                    write_reg(&mut regs, Register::RSP, ExitVal::VspOffset(new_off));
                    write_stack(
                        &mut stack_slots,
                        &mut stack_bytes,
                        new_off,
                        8,
                        ExitVal::Const(ins.next_ip()),
                    );
                }
            }
            Mnemonic::Xadd => {
                if ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Register {
                    let r0 = ins.op0_register();
                    let r1 = ins.op1_register();
                    let v0 = read_reg(&regs, r0);
                    let v1 = read_reg(&regs, r1);
                    let m = exit_reg_mask(r0.size());
                    let bits = u32::try_from(r0.size() * 8).unwrap_or(64);
                    let sum = match (&v0, &v1) {
                        (ExitVal::Const(a), ExitVal::Const(b)) => {
                            let a = a & m;
                            let b = b & m;
                            let total = u128::from(a) + u128::from(b);
                            cf = (total >> bits) != 0;
                            ExitVal::Const((total as u64) & m)
                        }
                        _ => ExitVal::Unknown,
                    };
                    write_reg(&mut regs, r1, v0);
                    write_reg(&mut regs, r0, sum);
                }
            }
            Mnemonic::Btr | Mnemonic::Bts | Mnemonic::Btc => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    let bits = u32::try_from(dst.size() * 8).unwrap_or(64);
                    let m = exit_reg_mask(dst.size());
                    let out = match (
                        read_reg(&regs, dst),
                        read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva),
                    ) {
                        (ExitVal::Const(a), ExitVal::Const(bit)) => {
                            let b = (bit as u32) & (bits - 1);
                            let mask = 1_u64 << b;
                            cf = (a & mask) != 0;
                            let res = match ins.mnemonic() {
                                Mnemonic::Btr => a & !mask,
                                Mnemonic::Bts => a | mask,
                                Mnemonic::Btc => a ^ mask,
                                _ => a,
                            };
                            ExitVal::Const(res & m)
                        }
                        _ => ExitVal::Unknown,
                    };
                    write_reg(&mut regs, dst, out);
                }
            }
            Mnemonic::Xchg => {
                if ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Register {
                    let r0 = ins.op0_register();
                    let r1 = ins.op1_register();
                    let v0 = read_reg(&regs, r0);
                    let v1 = read_reg(&regs, r1);
                    write_reg(&mut regs, r0, v1);
                    write_reg(&mut regs, r1, v0);
                } else if ins.op0_kind() == OpKind::Memory && ins.op1_kind() == OpKind::Register {
                    let r1 = ins.op1_register();
                    let v1 = read_reg(&regs, r1);
                    let mem_val = read_op(&regs, &stack_slots, &stack_bytes, ins, 0, decoded.rva);
                    if let Some(ExitVal::VspOffset(off)) = eval_ea(&regs, ins) {
                        write_stack(&mut stack_slots, &mut stack_bytes, off, ins.memory_size().size(), v1);
                    }
                    write_reg(&mut regs, r1, mem_val);
                } else if ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Memory {
                    let r0 = ins.op0_register();
                    let v0 = read_reg(&regs, r0);
                    let mem_val = read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva);
                    if let Some(ExitVal::VspOffset(off)) = eval_ea(&regs, ins) {
                        write_stack(&mut stack_slots, &mut stack_bytes, off, ins.memory_size().size(), v0);
                    }
                    write_reg(&mut regs, r0, mem_val);
                }
            }
            Mnemonic::Add | Mnemonic::Adc | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Xor | Mnemonic::Or | Mnemonic::And => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    let lhs = read_reg(&regs, dst);
                    let rhs = read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva);
                    let m = exit_reg_mask(dst.size());
                    let bits = u32::try_from(dst.size() * 8).unwrap_or(64);
                    let out = match (ins.mnemonic(), lhs, rhs) {
                        (Mnemonic::Add, ExitVal::VspOffset(b), ExitVal::Const(c)) => {
                            ExitVal::VspOffset(b.wrapping_add(c as i64))
                        }
                        (Mnemonic::Sub, ExitVal::VspOffset(b), ExitVal::Const(c)) => {
                            ExitVal::VspOffset(b.wrapping_sub(c as i64))
                        }
                        (Mnemonic::Add | Mnemonic::Adc, ExitVal::Const(a), ExitVal::Const(b)) => {
                            let c_in = u64::from(ins.mnemonic() == Mnemonic::Adc && cf);
                            let a = a & m;
                            let b = b & m;
                            let sum = u128::from(a) + u128::from(b) + u128::from(c_in);
                            cf = (sum >> bits) != 0;
                            ExitVal::Const((sum as u64) & m)
                        }
                        (Mnemonic::Sub | Mnemonic::Sbb, ExitVal::Const(a), ExitVal::Const(b)) => {
                            let c_in = u64::from(ins.mnemonic() == Mnemonic::Sbb && cf);
                            let a = a & m;
                            let b = b & m;
                            cf = u128::from(a) < u128::from(b) + u128::from(c_in);
                            ExitVal::Const(a.wrapping_sub(b).wrapping_sub(c_in) & m)
                        }
                        (Mnemonic::Xor, ExitVal::Const(a), ExitVal::Const(b)) => {
                            let res = (a ^ b) & m;
                            cf = false;
                            of = false;
                            zf = res == 0;
                            sf = ((res >> (bits - 1)) & 1) != 0;
                            ExitVal::Const(res)
                        }
                        (Mnemonic::Or, ExitVal::Const(a), ExitVal::Const(b)) => {
                            let res = (a | b) & m;
                            cf = false;
                            of = false;
                            zf = res == 0;
                            sf = ((res >> (bits - 1)) & 1) != 0;
                            ExitVal::Const(res)
                        }
                        (Mnemonic::And, ExitVal::Const(a), ExitVal::Const(b)) => {
                            let res = (a & b) & m;
                            cf = false;
                            of = false;
                            zf = res == 0;
                            sf = ((res >> (bits - 1)) & 1) != 0;
                            ExitVal::Const(res)
                        }
                        _ => ExitVal::Unknown,
                    };
                    write_reg(&mut regs, dst, out);
                }
            }
            Mnemonic::Not | Mnemonic::Neg | Mnemonic::Inc | Mnemonic::Dec | Mnemonic::Bswap => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    let m = exit_reg_mask(dst.size());
                    let out = match (ins.mnemonic(), read_reg(&regs, dst)) {
                        (Mnemonic::Not, ExitVal::Const(a)) => ExitVal::Const((!a) & m),
                        (Mnemonic::Neg, ExitVal::Const(a)) => ExitVal::Const(a.wrapping_neg() & m),
                        (Mnemonic::Inc, ExitVal::Const(a)) => ExitVal::Const(a.wrapping_add(1) & m),
                        (Mnemonic::Dec, ExitVal::Const(a)) => ExitVal::Const(a.wrapping_sub(1) & m),
                        (Mnemonic::Bswap, ExitVal::Const(a)) if dst.size() == 8 => ExitVal::Const(a.swap_bytes()),
                        (Mnemonic::Bswap, ExitVal::Const(a)) if dst.size() == 4 => ExitVal::Const(u64::from((a as u32).swap_bytes())),
                        _ => ExitVal::Unknown,
                    };
                    write_reg(&mut regs, dst, out);
                } else if ins.op0_kind() == OpKind::Memory
                    && let Some(ExitVal::VspOffset(off)) = eval_ea(&regs, ins)
                {
                    let sz = ins.memory_size().size();
                    let m = exit_reg_mask(sz);
                    let cur = read_stack(&stack_slots, &stack_bytes, off, sz, decoded.rva);
                    let out = match (ins.mnemonic(), cur) {
                        (Mnemonic::Not, ExitVal::Const(a)) => ExitVal::Const((!a) & m),
                        (Mnemonic::Neg, ExitVal::Const(a)) => {
                            cf = (a & m) != 0;
                            ExitVal::Const(a.wrapping_neg() & m)
                        }
                        (Mnemonic::Inc, ExitVal::Const(a)) => ExitVal::Const(a.wrapping_add(1) & m),
                        (Mnemonic::Dec, ExitVal::Const(a)) => ExitVal::Const(a.wrapping_sub(1) & m),
                        _ => ExitVal::Unknown,
                    };
                    write_stack(&mut stack_slots, &mut stack_bytes, off, sz, out);
                }
            }
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    let bits = u32::try_from(dst.size() * 8).unwrap_or(64);
                    let m = exit_reg_mask(dst.size());
                    let out = match (read_reg(&regs, dst), read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva)) {
                        (ExitVal::Const(a), ExitVal::Const(cnt)) => {
                            let n = (cnt as u32) & if bits == 64 { 63 } else { 31 };
                            let a = a & m;
                            let msb = 1_u64 << (bits - 1);
                            let res = match ins.mnemonic() {
                                Mnemonic::Shl | Mnemonic::Sal => {
                                    if n > 0 && n <= bits {
                                        cf = ((a >> (bits - n)) & 1) != 0;
                                    }
                                    (a << n) & m
                                }
                                Mnemonic::Shr => {
                                    if n > 0 && n <= bits {
                                        cf = ((a >> (n - 1)) & 1) != 0;
                                    }
                                    a >> n
                                }
                                Mnemonic::Sar => {
                                    if n > 0 && n <= bits {
                                        cf = ((exit_sext(a, dst.size()) as i64 >> (n - 1)) & 1) != 0;
                                    }
                                    ((exit_sext(a, dst.size()) as i64) >> n) as u64 & m
                                }
                                Mnemonic::Rol => {
                                    let r = match bits {
                                        8 => u64::from((a as u8).rotate_left(n)),
                                        16 => u64::from((a as u16).rotate_left(n)),
                                        32 => u64::from((a as u32).rotate_left(n)),
                                        _ => a.rotate_left(n),
                                    };
                                    if n > 0 {
                                        cf = (r & 1) != 0;
                                    }
                                    r
                                }
                                Mnemonic::Ror => {
                                    let r = match bits {
                                        8 => u64::from((a as u8).rotate_right(n)),
                                        16 => u64::from((a as u16).rotate_right(n)),
                                        32 => u64::from((a as u32).rotate_right(n)),
                                        _ => a.rotate_right(n),
                                    };
                                    if n > 0 {
                                        cf = (r & msb) != 0;
                                    }
                                    r
                                }
                                _ => 0,
                            };
                            ExitVal::Const(res)
                        }
                        _ => ExitVal::Unknown,
                    };
                    write_reg(&mut regs, dst, out);
                } else if ins.op0_kind() == OpKind::Memory
                    && let Some(ExitVal::VspOffset(off)) = eval_ea(&regs, ins)
                    && let ExitVal::Const(cnt) =
                        read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva)
                {
                    let sz = ins.memory_size().size();
                    let bits = u32::try_from(sz * 8).unwrap_or(64);
                    let m = exit_reg_mask(sz);
                    let n = (cnt as u32) & if bits == 64 { 63 } else { 31 };
                    let cur = read_stack(&stack_slots, &stack_bytes, off, sz, decoded.rva);
                    if let ExitVal::Const(a) = cur {
                        let a = a & m;
                        let msb = 1_u64 << (bits - 1);
                        let res = match ins.mnemonic() {
                            Mnemonic::Shl | Mnemonic::Sal => {
                                if n > 0 && n <= bits {
                                    cf = ((a >> (bits - n)) & 1) != 0;
                                }
                                (a << n) & m
                            }
                            Mnemonic::Shr => {
                                if n > 0 && n <= bits {
                                    cf = ((a >> (n - 1)) & 1) != 0;
                                }
                                a >> n
                            }
                            Mnemonic::Sar => {
                                if n > 0 && n <= bits {
                                    cf = ((exit_sext(a, sz) as i64 >> (n - 1)) & 1) != 0;
                                }
                                ((exit_sext(a, sz) as i64) >> n) as u64 & m
                            }
                            Mnemonic::Rol => {
                                let r = match bits {
                                    8 => u64::from((a as u8).rotate_left(n)),
                                    16 => u64::from((a as u16).rotate_left(n)),
                                    32 => u64::from((a as u32).rotate_left(n)),
                                    _ => a.rotate_left(n),
                                };
                                if n > 0 {
                                    cf = (r & 1) != 0;
                                }
                                r
                            }
                            Mnemonic::Ror => {
                                let r = match bits {
                                    8 => u64::from((a as u8).rotate_right(n)),
                                    16 => u64::from((a as u16).rotate_right(n)),
                                    32 => u64::from((a as u32).rotate_right(n)),
                                    _ => a.rotate_right(n),
                                };
                                if n > 0 {
                                    cf = (r & msb) != 0;
                                }
                                r
                            }
                            _ => 0,
                        };
                        write_stack(&mut stack_slots, &mut stack_bytes, off, sz, ExitVal::Const(res));
                    } else if matches!(ins.mnemonic(), Mnemonic::Shl | Mnemonic::Sal) && n > 0 && n < 8 {
                        let old: Vec<Option<u8>> = (0..sz)
                            .map(|b| stack_bytes.get(&off.wrapping_add(b as i64)).copied())
                            .collect();
                        write_stack(&mut stack_slots, &mut stack_bytes, off, sz, ExitVal::Unknown);
                        if let Some(b0) = old.first().and_then(|v| *v) {
                            stack_bytes.insert(off, (b0 << n) & 0xff);
                        }
                        for i in 1..sz {
                            if let (Some(hi), Some(lo)) = (old[i], old[i - 1]) {
                                stack_bytes.insert(
                                    off.wrapping_add(i as i64),
                                    ((hi << n) | (lo >> (8 - n))) & 0xff,
                                );
                            }
                        }
                    } else {
                        write_stack(&mut stack_slots, &mut stack_bytes, off, sz, ExitVal::Unknown);
                    }
                }
            }
            Mnemonic::Cmovae | Mnemonic::Cmovb => {
                if ins.op0_kind() == OpKind::Register {
                    let take = if ins.mnemonic() == Mnemonic::Cmovae { !cf } else { cf };
                    if take {
                        let val = read_op(&regs, &stack_slots, &stack_bytes, ins, 1, decoded.rva);
                        write_reg(&mut regs, ins.op0_register(), val);
                    }
                }
            }
            Mnemonic::Setne | Mnemonic::Sete | Mnemonic::Setl | Mnemonic::Setge | Mnemonic::Setb | Mnemonic::Setae => {
                if ins.op0_kind() == OpKind::Register {
                    let cond = match ins.mnemonic() {
                        Mnemonic::Setne => !zf,
                        Mnemonic::Sete => zf,
                        Mnemonic::Setl => sf != of,
                        Mnemonic::Setge => sf == of,
                        Mnemonic::Setb => cf,
                        Mnemonic::Setae => !cf,
                        _ => false,
                    };
                    write_reg(&mut regs, ins.op0_register(), ExitVal::Const(u64::from(cond)));
                }
            }
            Mnemonic::Ret | Mnemonic::Jmp => {}
            _ => {
                let info = InstructionInfoFactory::new().info(ins).clone();
                for used in info.used_registers() {
                    if matches!(used.access(), iced_x86::OpAccess::Write | iced_x86::OpAccess::CondWrite | iced_x86::OpAccess::ReadWrite | iced_x86::OpAccess::ReadCondWrite) {
                        write_reg(&mut regs, used.register(), ExitVal::Unknown);
                    }
                }
            }
        }
    }

    let ExitVal::VspOffset(ret_off) = read_reg(&regs, Register::RSP) else {
        return None;
    };
    let return_stack_offset = u32::try_from(ret_off).ok()?;
    let frame_size = return_stack_offset.checked_add(8)?;
    let (ExitVal::VspLoad { offset: flags_off, .. }, flags_rva) = flags_val? else {
        return None;
    };
    let flags_stack_offset = u32::try_from(flags_off).ok()?;

    let required = [
        Register::RAX, Register::RBX, Register::RCX, Register::RDX,
        Register::RBP, Register::RSI, Register::RDI, Register::R8,
        Register::R9, Register::R10, Register::R11, Register::R12,
        Register::R13, Register::R14, Register::R15,
    ];
    let mut restore_slots = Vec::with_capacity(required.len());
    let mut restored_registers = Vec::with_capacity(required.len());
    for reg in required {
        let ExitVal::VspLoad { offset, at } = read_reg(&regs, reg) else {
            return None;
        };
        let stack_offset = u32::try_from(offset).ok()?;
        let arch = X64NativeRegister::from_iced(reg)?;
        restore_slots.push(VmExitRestoreSlot {
            register: arch,
            stack_offset,
            pop: at,
        });
        restored_registers.push(format!("{reg:?}"));
    }
    restore_slots.sort_by_key(|slot| slot.stack_offset);

    Some(VmExitReport {
        schema_version: 2,
        entry,
        status: RecoveryStatus::Recovered,
        stack_switch,
        restored_registers,
        restore_slots,
        flags_restore: Some(flags_rva),
        flags_stack_offset: Some(flags_stack_offset),
        native_return: Some(return_instruction.rva),
        return_stack_offset: Some(return_stack_offset),
        frame_size: Some(frame_size),
        confidence: 95,
        evidence: vec![
            "semantic VM exit tracker proved native RSP switches to VSP".to_owned(),
            "all fifteen non-RSP x64 GPRs and RFLAGS restore from proven VSP offsets".to_owned(),
            "restored native stack supplies the terminal RET continuation".to_owned(),
        ],
        diagnostics: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use iced_x86::code_asm::*;

    use super::*;

    fn executable_pe64(code: &[u8]) -> Vec<u8> {
        let mut data = vec![0_u8; 0x400];
        data[0..2].copy_from_slice(&0x5A4D_u16.to_le_bytes());
        data[0x3C..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        data[0x80..0x84].copy_from_slice(&0x0000_4550_u32.to_le_bytes());
        let coff = 0x84;
        data[coff..coff + 2].copy_from_slice(&0x8664_u16.to_le_bytes());
        data[coff + 2..coff + 4].copy_from_slice(&1_u16.to_le_bytes());
        data[coff + 16..coff + 18].copy_from_slice(&0xF0_u16.to_le_bytes());
        data[coff + 18..coff + 20].copy_from_slice(&0x2022_u16.to_le_bytes());
        let optional = coff + 20;
        data[optional..optional + 2].copy_from_slice(&0x20B_u16.to_le_bytes());
        data[optional + 16..optional + 20].copy_from_slice(&0x1000_u32.to_le_bytes());
        data[optional + 20..optional + 24].copy_from_slice(&0x1000_u32.to_le_bytes());
        data[optional + 24..optional + 32].copy_from_slice(&0x1_4000_0000_u64.to_le_bytes());
        data[optional + 32..optional + 36].copy_from_slice(&0x1000_u32.to_le_bytes());
        data[optional + 36..optional + 40].copy_from_slice(&0x200_u32.to_le_bytes());
        data[optional + 56..optional + 60].copy_from_slice(&0x2000_u32.to_le_bytes());
        data[optional + 60..optional + 64].copy_from_slice(&0x200_u32.to_le_bytes());
        data[optional + 68..optional + 70].copy_from_slice(&3_u16.to_le_bytes());
        data[optional + 108..optional + 112].copy_from_slice(&16_u32.to_le_bytes());
        let section = optional + 0xF0;
        data[section..section + 5].copy_from_slice(b".text");
        data[section + 8..section + 12].copy_from_slice(&0x200_u32.to_le_bytes());
        data[section + 12..section + 16].copy_from_slice(&0x1000_u32.to_le_bytes());
        data[section + 16..section + 20].copy_from_slice(&0x200_u32.to_le_bytes());
        data[section + 20..section + 24].copy_from_slice(&0x200_u32.to_le_bytes());
        data[section + 36..section + 40].copy_from_slice(&0x6000_0020_u32.to_le_bytes());
        data[0x200..0x200 + code.len()].copy_from_slice(code);
        data
    }

    fn exit_code(clobber_rax_after_restore: bool) -> Vec<u8> {
        let mut assembler = CodeAssembler::new(64).expect("x64 assembler");
        assembler.mov(rsp, rbp).expect("restore native stack");
        assembler.pop(rax).expect("restore RAX");
        if clobber_rax_after_restore {
            assembler.inc(rax).expect("unsafe post-restore clobber");
        }
        for register in [
            rbx, rcx, rdx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15,
        ] {
            assembler.pop(register).expect("restore GPR");
        }
        assembler.popfq().expect("restore flags");
        assembler.ret().expect("native continuation");
        assembler.assemble(0x1_4000_1000).expect("assemble exit")
    }

    fn analyze(code: &[u8]) -> VmExitReport {
        let bytes = executable_pe64(code);
        let pe = PeImage::parse(&bytes).expect("valid synthetic PE");
        analyze_vm_exit(
            &pe,
            Rva(0x1000),
            Register::RBP,
            DirectJumpTraceLimits::default(),
        )
        .expect("synthetic exit must decode")
    }

    #[test]
    fn proves_complete_x64_native_state_restoration() {
        let report = analyze(&exit_code(false));
        assert_eq!(report.status, RecoveryStatus::Recovered, "{report:#?}");
        assert_eq!(report.restored_registers.len(), 15);
        assert_eq!(report.restore_slots.len(), 15);
        assert_eq!(report.restore_slots[0].register, X64NativeRegister::Rax);
        assert_eq!(report.restore_slots[0].stack_offset, 0);
        assert_eq!(report.restore_slots[14].register, X64NativeRegister::R15);
        assert_eq!(report.restore_slots[14].stack_offset, 112);
        assert!(report.flags_restore.is_some());
        assert_eq!(report.flags_stack_offset, Some(120));
        assert!(report.native_return.is_some());
        assert_eq!(report.return_stack_offset, Some(128));
        assert_eq!(report.frame_size, Some(136));
    }

    #[test]
    fn rejects_register_clobber_after_restore() {
        let report = analyze(&exit_code(true));
        assert_eq!(report.status, RecoveryStatus::Failed);
        assert!(
            report
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.contains("RAX"))
        );
    }
}
