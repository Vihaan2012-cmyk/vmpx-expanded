use std::collections::BTreeMap;

use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};
use serde::Serialize;
use thiserror::Error;
use vmpx_disasm::{
    DirectJumpTraceLimits, DisasmError, RegisterDispatchProofLimits, trace_direct_jump_fragments,
};
use vmpx_pe::{ImageBase, PeImage, Rva, Section, Va};

use crate::{
    BytecodeDirection, HandlerRegisterRoles, HandlerSliceConfig, NativeBackwardSlice,
    RelativeDispatchCodec, RelativeDispatchState, VmEntryCandidate, backward_slice_handler_trace,
    extract_relative_dispatch_codecs_with_postlude_direction,
};

const X64_GPRS: [Register; 15] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BootstrapDispatchRecovery {
    pub roles: HandlerRegisterRoles,
    pub bytecode_direction: BytecodeDirection,
    pub codec: RelativeDispatchCodec,
    pub slice: NativeBackwardSlice,
    pub encoded_load: Rva,
    pub initial_state: RelativeDispatchState,
    /// Register that held the statically anchored table base at dispatch.
    pub table_register: Option<Register>,
    pub confidence: u8,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct BootstrapDispatchCandidateReport {
    pub vip_register: String,
    pub rolling_key_register: String,
    pub handler_register: String,
    pub bytecode_direction: BytecodeDirection,
    pub encoded_load: Rva,
    pub initial_vip: Va,
    pub initial_rolling_key: u64,
    pub handler_anchor: Va,
    pub confidence: u8,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct BootstrapDispatchReport {
    pub schema_version: u32,
    pub entry: Rva,
    pub call_target: Option<Rva>,
    pub dispatch_trace_start: Rva,
    pub candidates: Vec<BootstrapDispatchCandidateReport>,
    pub rejected_role_assignments: usize,
    pub rejection_samples: Vec<String>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Error)]
pub enum BootstrapRecoveryError {
    #[error("VM entry has no direct call target")]
    MissingCallTarget,
    #[error("native bootstrap trace failed: {0}")]
    Disasm(#[from] DisasmError),
    #[error("VM entry has no concrete immediate seed")]
    MissingSeed,
    #[error("bootstrap initial state could not be evaluated: {message}")]
    InitialState { message: String },
}

#[derive(Default)]
struct ConcreteBootstrapMachine {
    registers: BTreeMap<Register, u64>,
    stack: BTreeMap<i64, u64>,
    rsp_offset: i64,
}

fn bit_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn register_shift(register: Register) -> u32 {
    if matches!(
        register,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        8
    } else {
        0
    }
}

impl ConcreteBootstrapMachine {
    fn new(seed: u64) -> Self {
        let mut machine = Self::default();
        // At the direct call target, [RSP] is the call continuation and the
        // entry stub's immediately preceding PUSH is the qword at [RSP+8].
        machine.stack.insert(8, seed);
        machine
    }

    fn read_register(&self, register: Register) -> Option<u64> {
        if register.full_register() == Register::RSP {
            return Some(u64::from_ne_bytes(self.rsp_offset.to_ne_bytes()));
        }
        let value = *self.registers.get(&register.full_register())?;
        let bits = u32::try_from(register.size().checked_mul(8)?).ok()?;
        Some((value >> register_shift(register)) & bit_mask(bits))
    }

    fn write_register(&mut self, register: Register, value: u64) {
        let full = register.full_register();
        if full == Register::RSP {
            self.rsp_offset = i64::from_ne_bytes(value.to_ne_bytes());
            return;
        }
        let bits = u32::try_from(register.size().saturating_mul(8)).unwrap_or(64);
        if register == full {
            self.registers.insert(full, value);
        } else if bits == 32 && full.size() == 8 {
            self.registers.insert(full, value & bit_mask(32));
        } else if let Some(previous) = self.registers.get(&full).copied() {
            let shift = register_shift(register);
            let lane = bit_mask(bits) << shift;
            self.registers
                .insert(full, (previous & !lane) | ((value << shift) & lane));
        } else {
            self.registers.remove(&full);
        }
    }

    fn invalidate_register(&mut self, register: Register) {
        let full = register.full_register();
        if full == Register::RSP {
            self.stack.clear();
        } else {
            self.registers.remove(&full);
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

    fn stack_address(&self, instruction: &Instruction) -> Option<i64> {
        if instruction.memory_base().full_register() != Register::RSP {
            return None;
        }
        let index_offset = if instruction.memory_index() == Register::None {
            0_i64
        } else {
            let idx = i64::from_ne_bytes(
                self.read_register(instruction.memory_index())?.to_ne_bytes(),
            );
            idx.checked_mul(i64::from(instruction.memory_index_scale()))?
        };
        let displacement = i64::from_ne_bytes(instruction.memory_displacement64().to_ne_bytes());
        self.rsp_offset
            .checked_add(index_offset)?
            .checked_add(displacement)
    }

    fn operand(&self, instruction: &Instruction, operand: u32) -> Option<u64> {
        match instruction.op_kind(operand) {
            OpKind::Register => self.read_register(instruction.op_register(operand)),
            OpKind::Memory => {
                // Stack slots are stored as aligned qwords; a narrower read
                // (e.g. the VIP setup `mov esi,[rsp+80h]`) takes its low bytes.
                let size = u32::try_from(instruction.memory_size().size()).ok()?;
                if size == 0 || size > 8 {
                    return None;
                }
                let address = self.stack_address(instruction)?;
                let value = self.stack.get(&address).copied()?;
                Some(value & bit_mask(size.saturating_mul(8)))
            }
            _ => Self::immediate(instruction, operand),
        }
    }

    fn effective_address(&self, instruction: &Instruction) -> Option<u64> {
        if instruction.is_ip_rel_memory_operand() {
            return Some(instruction.ip_rel_memory_address());
        }
        let base = match instruction.memory_base() {
            Register::None => 0,
            register => self.read_register(register)?,
        };
        let index = match instruction.memory_index() {
            Register::None => 0,
            register => self
                .read_register(register)?
                .checked_mul(u64::from(instruction.memory_index_scale()))?,
        };
        base.checked_add(index)?
            .checked_add(instruction.memory_displacement64())
    }

    fn execute_binary(&mut self, instruction: &Instruction) {
        let destination = instruction.op0_register();
        let value = self
            .read_register(destination)
            .zip(self.operand(instruction, 1))
            .map(|(left, right)| match instruction.mnemonic() {
                // adc/sbb are VMProtect's carry-mutated add/sub; the VM's own
                // mutation guarantees CF=0, so they compute as add/sub here.
                Mnemonic::Add | Mnemonic::Adc => left.wrapping_add(right),
                Mnemonic::Sub | Mnemonic::Sbb => left.wrapping_sub(right),
                Mnemonic::Xor => left ^ right,
                Mnemonic::And => left & right,
                Mnemonic::Or => left | right,
                _ => unreachable!(),
            });
        if let Some(value) = value {
            self.write_register(destination, value);
        } else {
            self.invalidate_register(destination);
        }
    }

    fn execute_unary(&mut self, instruction: &Instruction) {
        let destination = instruction.op0_register();
        if let Some(value) = self.read_register(destination) {
            let value = match instruction.mnemonic() {
                Mnemonic::Neg => value.wrapping_neg(),
                Mnemonic::Not => !value,
                Mnemonic::Inc => value.wrapping_add(1),
                Mnemonic::Dec => value.wrapping_sub(1),
                _ => unreachable!(),
            };
            self.write_register(destination, value);
        } else {
            self.invalidate_register(destination);
        }
    }

    fn execute_rotate(&mut self, instruction: &Instruction) {
        let destination = instruction.op0_register();
        let bits = u32::try_from(destination.size().saturating_mul(8)).unwrap_or(64);
        let value = self
            .read_register(destination)
            .zip(self.operand(instruction, 1));
        if let Some((value, count)) = value {
            let count_mask = if bits == 64 { 63 } else { 31 };
            let count = u32::try_from(count & count_mask).unwrap_or(0);
            // x86 masks the count to 5 bits for 8/16/32-bit operands, so a narrow
            // rotate can carry a count wider than the operand. Rather than underflow
            // `bits - count` and fabricate a value, refuse: drop the destination so
            // recovery fails closed instead of guessing.
            if count > bits {
                self.invalidate_register(destination);
                return;
            }
            let truncated = value & bit_mask(bits);
            let value = match instruction.mnemonic() {
                Mnemonic::Rol | Mnemonic::Ror if count == 0 => truncated,
                Mnemonic::Rol => {
                    ((truncated << count) | (truncated >> (bits - count))) & bit_mask(bits)
                }
                Mnemonic::Ror => {
                    ((truncated >> count) | (truncated << (bits - count))) & bit_mask(bits)
                }
                _ => unreachable!(),
            };
            self.write_register(destination, value);
        } else {
            self.invalidate_register(destination);
        }
    }

    /// Bit-width of a register/memory operand, in bits.
    fn operand_bits(instruction: &Instruction, operand: u32) -> Option<u32> {
        match instruction.op_kind(operand) {
            OpKind::Register => {
                u32::try_from(instruction.op_register(operand).size().checked_mul(8)?).ok()
            }
            OpKind::Memory => {
                let size = instruction.memory_size().size();
                if size == 0 {
                    None
                } else {
                    u32::try_from(size.checked_mul(8)?).ok()
                }
            }
            _ => None,
        }
    }

    /// Sign-extend the low `bits` of `value` to a full 64-bit two's-complement.
    fn sign_extend(value: u64, bits: u32) -> u64 {
        if bits == 0 || bits >= 64 {
            return value;
        }
        let mask = bit_mask(bits);
        let truncated = value & mask;
        if (truncated >> (bits - 1)) & 1 == 1 {
            truncated | !mask
        } else {
            truncated
        }
    }

    /// `xchg`: swap two register operands. A memory operand or a non-concrete
    /// side yields invalidation of the register operand(s) (fail closed).
    fn execute_xchg(&mut self, instruction: &Instruction) {
        if instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
        {
            let a = instruction.op0_register();
            let b = instruction.op1_register();
            match (self.read_register(a), self.read_register(b)) {
                (Some(va), Some(vb)) => {
                    self.write_register(a, vb);
                    self.write_register(b, va);
                }
                _ => {
                    self.invalidate_register(a);
                    self.invalidate_register(b);
                }
            }
            return;
        }
        if instruction.op0_kind() == OpKind::Register {
            self.invalidate_register(instruction.op0_register());
        }
        if instruction.op1_kind() == OpKind::Register {
            self.invalidate_register(instruction.op1_register());
        }
    }

    /// `movzx` (`signed == false`) / `movsx` / `movsxd` (`signed == true`).
    fn execute_extend(&mut self, instruction: &Instruction, signed: bool) {
        let destination = instruction.op0_register();
        let Some(source) = self.operand(instruction, 1) else {
            self.invalidate_register(destination);
            return;
        };
        // `operand` already masks a register/memory read to its own width, so an
        // unsigned extend is the value as-is; a signed extend fills from the
        // source's sign bit.
        let value = if signed {
            let bits = Self::operand_bits(instruction, 1).unwrap_or(64);
            Self::sign_extend(source, bits)
        } else {
            source
        };
        self.write_register(destination, value);
    }

    /// `shl` / `shr` / `sar` with a register destination.
    fn execute_shift(&mut self, instruction: &Instruction) {
        let destination = instruction.op0_register();
        let bits = u32::try_from(destination.size().saturating_mul(8)).unwrap_or(64);
        let Some((value, raw_count)) = self
            .read_register(destination)
            .zip(self.operand(instruction, 1))
        else {
            self.invalidate_register(destination);
            return;
        };
        let count_mask = if bits == 64 { 63 } else { 31 };
        let count = u32::try_from(raw_count & count_mask).unwrap_or(0);
        let truncated = value & bit_mask(bits);
        let result = if count == 0 {
            truncated
        } else {
            match instruction.mnemonic() {
                Mnemonic::Shl => (truncated << count) & bit_mask(bits),
                Mnemonic::Shr => truncated >> count,
                Mnemonic::Sar => {
                    let extended = Self::sign_extend(truncated, bits);
                    ((extended as i64) >> count.min(63)) as u64
                }
                _ => unreachable!(),
            }
        };
        self.write_register(destination, result & bit_mask(bits));
    }

    /// `bt` (test only, no write) / `bts` / `btr` / `btc` with a register
    /// destination. Flags (CF) are not modelled; only the register write is.
    fn execute_bit(&mut self, instruction: &Instruction) {
        let mnemonic = instruction.mnemonic();
        if mnemonic == Mnemonic::Bt || instruction.op0_kind() != OpKind::Register {
            // `bt` writes no register; a memory-dest bit op writes no register
            // we track. Either way, leave register state untouched.
            return;
        }
        let destination = instruction.op0_register();
        let bits = u32::try_from(destination.size().saturating_mul(8)).unwrap_or(64);
        let Some((value, raw_index)) = self
            .read_register(destination)
            .zip(self.operand(instruction, 1))
        else {
            self.invalidate_register(destination);
            return;
        };
        // For a register destination the bit index is taken modulo the operand
        // size.
        let index = u32::try_from(raw_index % u64::from(bits)).unwrap_or(0);
        let bit = 1_u64 << index;
        let truncated = value & bit_mask(bits);
        let result = match mnemonic {
            Mnemonic::Bts => truncated | bit,
            Mnemonic::Btr => truncated & !bit,
            Mnemonic::Btc => truncated ^ bit,
            _ => unreachable!(),
        };
        self.write_register(destination, result & bit_mask(bits));
    }

    fn execute_supported(&mut self, instruction: &Instruction) -> bool {
        match instruction.mnemonic() {
            Mnemonic::Pushfq => {
                self.rsp_offset = self.rsp_offset.saturating_sub(8);
                self.stack.remove(&self.rsp_offset);
                true
            }
            Mnemonic::Popfq => {
                self.rsp_offset = self.rsp_offset.saturating_add(8);
                true
            }
            Mnemonic::Call => {
                self.rsp_offset = self.rsp_offset.saturating_sub(8);
                self.stack.insert(self.rsp_offset, instruction.next_ip());
                true
            }
            Mnemonic::Push => {
                self.rsp_offset = self.rsp_offset.saturating_sub(8);
                if let Some(value) = self.operand(instruction, 0) {
                    self.stack.insert(self.rsp_offset, value);
                } else {
                    self.stack.remove(&self.rsp_offset);
                }
                true
            }
            Mnemonic::Pop if instruction.op0_kind() == OpKind::Register => {
                let destination = instruction.op0_register();
                if let Some(value) = self.stack.get(&self.rsp_offset).copied() {
                    self.write_register(destination, value);
                } else {
                    self.invalidate_register(destination);
                }
                self.rsp_offset = self.rsp_offset.saturating_add(8);
                true
            }
            Mnemonic::Mov if instruction.op0_kind() == OpKind::Memory => {
                if let Some(addr) = self.stack_address(instruction) {
                    if instruction.memory_size() == iced_x86::MemorySize::UInt64
                        && let Some(value) = self.operand(instruction, 1)
                    {
                        self.stack.insert(addr, value);
                    } else {
                        self.stack.remove(&addr);
                    }
                }
                true
            }
            Mnemonic::Mov if instruction.op0_kind() == OpKind::Register => {
                let destination = instruction.op0_register();
                if let Some(value) = self.operand(instruction, 1) {
                    self.write_register(destination, value);
                } else {
                    self.invalidate_register(destination);
                }
                true
            }
            Mnemonic::Lea if instruction.op0_kind() == OpKind::Register => {
                let destination = instruction.op0_register();
                if let Some(value) = self.effective_address(instruction) {
                    self.write_register(destination, value);
                } else {
                    self.invalidate_register(destination);
                }
                true
            }
            Mnemonic::Add
            | Mnemonic::Adc
            | Mnemonic::Sub
            | Mnemonic::Sbb
            | Mnemonic::Xor
            | Mnemonic::And
            | Mnemonic::Or
                if instruction.op0_kind() == OpKind::Register =>
            {
                self.execute_binary(instruction);
                true
            }
            Mnemonic::Neg | Mnemonic::Not | Mnemonic::Inc | Mnemonic::Dec
                if instruction.op0_kind() == OpKind::Register =>
            {
                self.execute_unary(instruction);
                true
            }
            Mnemonic::Rol | Mnemonic::Ror if instruction.op0_kind() == OpKind::Register => {
                self.execute_rotate(instruction);
                true
            }
            Mnemonic::Bswap if instruction.op0_kind() == OpKind::Register => {
                let destination = instruction.op0_register();
                if let Some(value) = self.read_register(destination) {
                    let value = match destination.size() {
                        4 => u64::from(
                            u32::try_from(value & u64::from(u32::MAX))
                                .unwrap_or(0)
                                .swap_bytes(),
                        ),
                        8 => value.swap_bytes(),
                        _ => {
                            self.invalidate_register(destination);
                            return true;
                        }
                    };
                    self.write_register(destination, value);
                } else {
                    self.invalidate_register(destination);
                }
                true
            }
            // Pure-data mutation ops: flag-independent, so modelled exactly. They
            // only turn an otherwise-dropped register into its correct concrete
            // value; they never fabricate one (flag-carrying ops such as adc/sbb/
            // cmovcc/rcl/rcr stay unmodelled and fail closed via `execute`).
            Mnemonic::Xchg => {
                self.execute_xchg(instruction);
                true
            }
            Mnemonic::Movzx if instruction.op0_kind() == OpKind::Register => {
                self.execute_extend(instruction, false);
                true
            }
            Mnemonic::Movsx | Mnemonic::Movsxd if instruction.op0_kind() == OpKind::Register => {
                self.execute_extend(instruction, true);
                true
            }
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
                if instruction.op0_kind() == OpKind::Register =>
            {
                self.execute_shift(instruction);
                true
            }
            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                self.execute_bit(instruction);
                true
            }
            _ => false,
        }
    }

    fn execute(&mut self, instruction: &Instruction) {
        if self.execute_supported(instruction) {
            return;
        }
        let mut factory = InstructionInfoFactory::new();
        for used in factory.info(instruction).used_registers() {
            if matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) {
                self.invalidate_register(used.register());
            }
        }
    }
}

/// Builds a bootstrap trace, preferring the linear direct-jump trace. When it
/// stalls before a register-indirect dispatch (a data-dependent decode loop the
/// linear walker cannot execute) and the semantic fallback is enabled, run the
/// loop semantically to the dispatch instead. The semantic trace follows computed
/// arms and breaks loops after one iteration, so it is a labelled fallback.
fn bootstrap_trace(
    pe: &PeImage<'_>,
    start: Rva,
    limits: DirectJumpTraceLimits,
) -> Result<vmpx_disasm::DirectJumpTrace, BootstrapRecoveryError> {
    let linear = trace_direct_jump_fragments(pe, start, limits)?;
    if terminal_handler_register(&linear).is_none()
        && crate::semantic_bootstrap::semantic_bootstrap_enabled()
        && let Some(semantic) = crate::semantic_bootstrap::semantic_bootstrap_trace(pe, start, 200_000)
        && terminal_handler_register(&semantic).is_some()
    {
        return Ok(semantic);
    }
    Ok(linear)
}

/// Recognizes the terminal dispatch of a bootstrap trace.
///
/// Protector bootstraps dispatch either with an indirect branch through a
/// register or with the equivalent `push reg; ret` tail, which transfers to the
/// same register value. Both forms must be accepted, because which one a given
/// VM instance uses is a mutation, not a semantic difference.
fn terminal_handler_register(trace: &vmpx_disasm::DirectJumpTrace) -> Option<Register> {
    let decoded = trace.instructions().collect::<Vec<_>>();
    let terminal = decoded.last()?.instruction;
    if terminal.flow_control() == FlowControl::IndirectBranch
        && terminal.op0_kind() == OpKind::Register
    {
        return Some(terminal.op0_register().full_register());
    }
    // `push reg; ret` is an indirect jump through that register.
    if terminal.mnemonic() == Mnemonic::Ret && terminal.op_count() == 0 {
        let previous = decoded.get(decoded.len().checked_sub(2)?)?.instruction;
        if previous.mnemonic() == Mnemonic::Push && previous.op0_kind() == OpKind::Register {
            return Some(previous.op0_register().full_register());
        }
    }
    None
}

fn writes_full_register(
    factory: &mut InstructionInfoFactory,
    instruction: &iced_x86::Instruction,
    target: Register,
) -> bool {
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite)
                && used.register().full_register() == target
                && (used.register() == target
                    || (target.size() == 8
                        && used.register().size() == 4
                        && used.register().full_register32() == used.register()))
        })
}

fn role_trace_start(
    trace: &vmpx_disasm::DirectJumpTrace,
    vip: Register,
    rolling_key: Register,
    direction: BytecodeDirection,
) -> Rva {
    let decoded = trace.instructions().collect::<Vec<_>>();
    // The dispatch window begins after VIP setup: the VIP-relative token load is
    // the real dispatch source, not an earlier `lea vip,[vip + const]` that
    // establishes the full-width VIP (its address base is also the VIP).
    let source_index = decoded
        .iter()
        .position(|decoded| crate::dispatch_extract::is_source_load(&decoded.instruction, vip));
    let Some(source_index) = source_index else {
        return trace.entry;
    };
    let mut factory = InstructionInfoFactory::new();
    let writes = decoded[..source_index]
        .iter()
        .enumerate()
        .filter(|(_, decoded)| {
            writes_full_register(&mut factory, &decoded.instruction, vip)
                || writes_full_register(&mut factory, &decoded.instruction, rolling_key)
        })
        .collect::<Vec<_>>();
    let start_after = if direction == BytecodeDirection::Descending
        && let Some((last_index, last)) = writes.last().copied()
        && last.instruction.op0_kind() == OpKind::Register
        && last.instruction.op0_register().full_register() == vip
        && last.instruction.op0_register().size() == 8
        && (last.instruction.mnemonic() == Mnemonic::Lea
            || matches!(last.instruction.mnemonic(), Mnemonic::Inc | Mnemonic::Dec)
            || (matches!(
                last.instruction.mnemonic(),
                Mnemonic::Add | Mnemonic::Sub | Mnemonic::Adc | Mnemonic::Sbb
            ) && ConcreteBootstrapMachine::immediate(&last.instruction, 1).is_some()))
    {
        writes
            .iter()
            .rev()
            .find(|(index, _)| *index < last_index)
            .map(|(_, decoded)| *decoded)
    } else {
        writes.last().map(|(_, decoded)| *decoded)
    };
    start_after
        .and_then(|decoded| decoded.next_rva())
        .unwrap_or(trace.entry)
}

fn evaluate_initial_state(
    pe: &PeImage<'_>,
    entry: &VmEntryCandidate,
    roles: HandlerRegisterRoles,
    encoded_load: Rva,
    limits: DirectJumpTraceLimits,
    handler_override: Option<Va>,
    keyless: bool,
) -> Result<RelativeDispatchState, BootstrapRecoveryError> {
    let (trace, seed) = match (entry.seed, entry.call_target) {
        (Some(seed), Some(call_target)) => (bootstrap_trace(pe, call_target, limits)?, seed),
        _ if crate::semantic_bootstrap::semantic_bootstrap_enabled() => (
            crate::semantic_bootstrap::semantic_bootstrap_trace(pe, entry.rva, 200_000)
                .ok_or(BootstrapRecoveryError::MissingCallTarget)?,
            0,
        ),
        _ => (bootstrap_trace(pe, entry.rva, limits)?, 0),
    };
    let mut machine = ConcreteBootstrapMachine::new(seed);
    let mut reached_load = false;
    for decoded in trace.instructions() {
        if decoded.rva == encoded_load {
            reached_load = true;
            break;
        }
        machine.execute(&decoded.instruction);
    }
    if !reached_load {
        return Err(BootstrapRecoveryError::InitialState {
            message: format!("encoded dispatch load {encoded_load} is absent from entry trace"),
        });
    }
    let semantic_fallback = || -> Option<RelativeDispatchState> {
        let entry_trace = if entry.seed.is_some() {
            bootstrap_trace(pe, entry.rva, limits).ok()?
        } else {
            trace.clone()
        };
        let vals = crate::semantic_bootstrap::evaluate_trace_registers(
            pe,
            &entry_trace,
            encoded_load,
            &[roles.vip, roles.rolling_key, roles.handler],
        )?;
        let handler = match handler_override {
            Some(base) => base,
            None => Va(vals[2]),
        };
        Some(RelativeDispatchState {
            vip: Va(vals[0]),
            rolling_key: vals[1],
            handler,
        })
    };
    if entry.seed.is_none()
        && let Some(state) = semantic_fallback()
    {
        if std::env::var_os("VMPX_BOOTSTRAP_DEBUG").is_some() {
            eprintln!("[init-state] semantic_fallback -> {state:?}");
        }
        return Ok(state);
    }
    let semantic_fallback_map: BTreeMap<Register, u64> = if crate::symbolic_hook::multi_stage_codec_enabled()
    {
        crate::semantic_bootstrap::semantic_register_values(
            pe,
            entry.rva,
            encoded_load,
            &[roles.vip, roles.rolling_key, roles.handler],
            200_000,
        )
        .map(|values| values.into_iter().collect())
        .unwrap_or_default()
    } else {
        BTreeMap::new()
    };
    let value = |register, description| {
        machine
            .read_register(register)
            .or_else(|| semantic_fallback_map.get(&register).copied())
            .ok_or_else(|| BootstrapRecoveryError::InitialState {
                message: format!("{description} register {register:?} is not concrete"),
            })
    };
    // A keyless VM never consults the rolling key, so a non-concrete key
    // register is immaterial; a table-indexed dispatch anchors on the recovered
    // table base rather than a rolling handler register.
    let rolling_key = if keyless {
        machine.read_register(roles.rolling_key).unwrap_or(0)
    } else {
        match value(roles.rolling_key, "rolling key") {
            Ok(v) => v,
            Err(err) => {
                if let Some(state) = semantic_fallback() {
                    return Ok(state);
                }
                return Err(err);
            }
        }
    };
    let handler = match handler_override {
        Some(base) => base,
        None => match value(roles.handler, "handler anchor") {
            Ok(v) => Va(v),
            Err(err) => {
                if let Some(state) = semantic_fallback() {
                    return Ok(state);
                }
                return Err(err);
            }
        },
    };
    let vip = match value(roles.vip, "VIP") {
        Ok(v) => Va(v),
        Err(err) => {
            if let Some(state) = semantic_fallback() {
                return Ok(state);
            }
            return Err(err);
        }
    };
    Ok(RelativeDispatchState {
        vip,
        rolling_key,
        handler,
    })
}

/// True when `anchor` resolves to a byte that the image maps.
///
/// The bootstrap dispatch anchor is the first handler's code address (inline
/// threaded dispatch) or the dispatch table's base (table-indexed dispatch).
/// Either way a real anchor is a static address inside the image; a null or
/// out-of-image anchor cannot be dispatched from or indexed, so the role
/// assignment that produced it is not a real VM.
fn anchor_maps_into(sections: &[Section], image_base: ImageBase, anchor: Va) -> bool {
    image_base
        .checked_rva_of(anchor)
        .is_some_and(|rva| sections.iter().any(|section| section.contains_mapped_rva(rva)))
}

fn anchor_is_mapped(pe: &PeImage<'_>, anchor: Va) -> bool {
    anchor_maps_into(&pe.sections, pe.optional.image_base, anchor)
}

/// Indices of the behaviorally valid assignments whose dispatch anchor maps
/// into the image. When exactly one survives, the caller selects it; when two
/// or more survive the anchor evidence is inconclusive and the caller still
/// fails closed.
fn mapped_anchor_indices(anchors: &[Va], is_mapped: impl Fn(Va) -> bool) -> Vec<usize> {
    anchors
        .iter()
        .enumerate()
        .filter(|(_, anchor)| is_mapped(**anchor))
        .map(|(index, _)| index)
        .collect()
}

/// Recovers a VM entry bootstrap's dispatch register roles and keyed relative
/// transform by enumerating architectural role assignments and accepting only
/// behaviorally valid dispatch slices. No handler bytes, addresses, or fixed
/// register allocation are assumed.
///
/// # Errors
///
/// Returns a structured error only when the entry lacks a call target or its
/// native direct-jump trace cannot be decoded. Ambiguity is retained in the
/// report and yields no recovered candidate.
#[allow(clippy::too_many_lines)]
pub fn recover_bootstrap_dispatch(
    pe: &PeImage<'_>,
    entry: &VmEntryCandidate,
    limits: DirectJumpTraceLimits,
) -> Result<(BootstrapDispatchReport, Option<BootstrapDispatchRecovery>), BootstrapRecoveryError> {
    let (dispatch_trace_start, mut trace, mut tried_semantic) = if let Some(call_target) = entry.call_target {
        let start = entry.bootstrap_rva.unwrap_or(call_target);
        let mut t = bootstrap_trace(pe, start, limits)?;
        let mut tried_sem = false;
        if terminal_handler_register(&t).is_none()
            && crate::semantic_bootstrap::semantic_bootstrap_enabled()
            && let Some(sem_t) = crate::semantic_bootstrap::semantic_bootstrap_trace(pe, start, 200_000)
        {
            t = sem_t;
            tried_sem = true;
        }
        (start, t, tried_sem)
    } else if crate::semantic_bootstrap::semantic_bootstrap_enabled() {
        let sem_t = crate::semantic_bootstrap::semantic_bootstrap_trace(pe, entry.rva, 200_000)
            .ok_or(BootstrapRecoveryError::MissingCallTarget)?;
        (entry.rva, sem_t, true)
    } else {
        return Err(BootstrapRecoveryError::MissingCallTarget);
    };
    loop {
    let Some(handler) = terminal_handler_register(&trace) else {
        return Ok((
            BootstrapDispatchReport {
                schema_version: 1,
                entry: entry.rva,
                call_target: entry.call_target,
                dispatch_trace_start,
                candidates: Vec::new(),
                rejected_role_assignments: 0,
                rejection_samples: Vec::new(),
                diagnostics: vec![
                    "bootstrap trace does not terminate in a register-indirect branch".to_owned(),
                ],
            },
            None,
        ));
    };

    // Concrete dispatch anchor for a bytecode-indexed handler base the static
    // model cannot fold. The jump target is independent of the (VIP, key) role
    // labelling, so it is resolved once. Opt-in; see `MULTI_STAGE_CODEC_RECOVERY`.
    let semantic_anchor = if crate::symbolic_hook::multi_stage_codec_enabled()
        && crate::semantic_bootstrap::semantic_bootstrap_enabled()
    {
        crate::semantic_bootstrap::semantic_dispatch_anchor(pe, dispatch_trace_start, 200_000)
    } else {
        None
    };

    let mut recovered = Vec::new();
    let mut rejected = 0_usize;
    let mut rejection_samples = Vec::new();
    for vip in X64_GPRS.into_iter().filter(|register| *register != handler) {
        for rolling_key in X64_GPRS
            .into_iter()
            .filter(|register| *register != handler && *register != vip)
        {
            let roles = HandlerRegisterRoles {
                vip,
                rolling_key,
                handler,
            };
            for bytecode_direction in [BytecodeDirection::Ascending, BytecodeDirection::Descending]
            {
                let candidate_start =
                    role_trace_start(&trace, vip, rolling_key, bytecode_direction);
                let candidate_trace = bootstrap_trace(pe, candidate_start, limits)?;
                let slice = backward_slice_handler_trace(
                    &candidate_trace,
                    &HandlerSliceConfig {
                        live_out_registers: vec![vip, rolling_key, handler],
                        live_out_rflags: 0,
                    },
                );
                let extraction = extract_relative_dispatch_codecs_with_postlude_direction(
                    pe,
                    &candidate_trace,
                    &slice,
                    roles,
                    bytecode_direction,
                    RegisterDispatchProofLimits::default(),
                )?;
                for candidate in extraction.candidates {
                    let table = candidate.codec.table.as_ref();
                    let handler_override = table.and_then(|table| table.table_base).or_else(|| {
                        // Two-stage handler codec (opt-in): the relative dispatch's
                        // constant-base `lea` anchor acts as the handler base so the
                        // anchor evaluates to base + delta. When the base is instead
                        // bytecode-indexed (not const-foldable), the executed
                        // semantic anchor supplies the concrete first-handler VA.
                        if crate::symbolic_hook::multi_stage_codec_enabled() {
                            candidate.handler_rebase.or(if candidate.handler_semantic_anchor {
                                semantic_anchor
                            } else {
                                None
                            })
                        } else {
                            None
                        }
                    });
                    let keyless_table = table
                        .is_some_and(|t| t.keyed.is_none() && t.keyed_opcode.is_none());
                    let mut initial_state = match evaluate_initial_state(
                        pe,
                        entry,
                        roles,
                        candidate.encoded_load,
                        limits,
                        handler_override,
                        keyless_table,
                    ) {
                        Ok(state) => state,
                        Err(error) => {
                            rejected = rejected.saturating_add(1);
                            if rejection_samples.len() < 512 {
                                rejection_samples.push(format!(
                                    "VIP {vip:?}, key {rolling_key:?}, handler {handler:?}, direction {bytecode_direction:?}: {error}"
                                ));
                            }
                            continue;
                        }
                    };
                    if bytecode_direction == BytecodeDirection::Descending {
                        let fetch_bytes = candidate
                            .codec
                            .table
                            .as_ref()
                            .map_or(candidate.codec.displacement.width.bytes(), |t| {
                                t.opcode_width.bytes()
                            });
                        initial_state.vip = initial_state
                            .vip
                            .checked_add(u64::from(fetch_bytes))
                            .ok_or_else(|| BootstrapRecoveryError::InitialState {
                                message: "descending pre-fetch VIP adjustment overflows".to_owned(),
                            })?;
                    }
                    // A keyless (table-indexed) dispatch does not consult the
                    // rolling-key register, so every rolling-key role assignment
                    // yields the same VM; collapse them to one candidate by
                    // ignoring the rolling-key role in the identity.
                    if !recovered
                        .iter()
                        .any(|existing: &BootstrapDispatchRecovery| {
                            let keyless_table = table
                                .is_some_and(|t| t.keyed.is_none() && t.keyed_opcode.is_none());
                            existing.roles.vip == roles.vip
                                && existing.roles.handler == roles.handler
                                && (keyless_table
                                    || existing.roles.rolling_key == roles.rolling_key)
                                && existing.bytecode_direction == bytecode_direction
                                && existing.encoded_load == candidate.encoded_load
                                && existing.codec == candidate.codec
                        })
                    {
                        if std::env::var_os("VMPX_BOOTSTRAP_DEBUG").is_some() {
                            eprintln!(
                                "[boot-rec] vip={:?} key={:?} h={:?} dir={bytecode_direction:?} init={initial_state:?} codec={:?}",
                                roles.vip, roles.rolling_key, roles.handler, candidate.codec
                            );
                        }
                        recovered.push(BootstrapDispatchRecovery {
                            roles,
                            bytecode_direction,
                            codec: candidate.codec,
                            slice: slice.clone(),
                            encoded_load: candidate.encoded_load,
                            initial_state,
                            table_register: candidate.table_register,
                            confidence: candidate.confidence,
                        });
                    }
                }
                rejected = rejected.saturating_add(extraction.rejected_sources.len());
                for rejection in extraction.rejected_sources {
                    if rejection_samples.len() < 512 {
                        rejection_samples.push(format!(
                            "VIP {vip:?}, key {rolling_key:?}, handler {handler:?}, direction {bytecode_direction:?}, load {}: {}",
                            rejection.encoded_load, rejection.reason
                        ));
                    }
                }
            }
        }
    }
    // Some role enumerations survive the behavioral dispatch checks yet produce
    // a dispatch anchor the image does not map (e.g. the rolling-key role lands
    // on the register that actually holds the table base, so the handler falls
    // back to an uninitialized register and the anchor collapses to null). Such
    // an assignment cannot be a real VM; drop it. This is sound because a true
    // anchor is always a static in-image address, so a mapped candidate is
    // never discarded. If two or more mapped anchors remain the evidence is
    // inconclusive and recovery still fails closed below.
    {
        let anchors: Vec<Va> = recovered
            .iter()
            .map(|candidate| candidate.initial_state.handler)
            .collect();
        let keep = mapped_anchor_indices(&anchors, |anchor| anchor_is_mapped(pe, anchor));
        if keep.len() < recovered.len() {
            let dropped = recovered.len() - keep.len();
            for index in (0..recovered.len()).rev() {
                if !keep.contains(&index) {
                    let candidate = &recovered[index];
                    if rejection_samples.len() < 512 {
                        rejection_samples.push(format!(
                            "VIP {:?}, key {:?}, handler {:?}, direction {:?}: dispatch anchor {} is not a mapped image address",
                            candidate.roles.vip,
                            candidate.roles.rolling_key,
                            candidate.roles.handler,
                            candidate.bytecode_direction,
                            candidate.initial_state.handler
                        ));
                    }
                    recovered.remove(index);
                }
            }
            rejected = rejected.saturating_add(dropped);
        }
    }
    recovered.sort_by_key(|candidate| {
        (
            format!("{:?}", candidate.roles.vip),
            format!("{:?}", candidate.roles.rolling_key),
            format!("{:?}", candidate.bytecode_direction),
            candidate.encoded_load,
        )
    });
    let report_candidates = recovered
        .iter()
        .map(|candidate| BootstrapDispatchCandidateReport {
            vip_register: format!("{:?}", candidate.roles.vip),
            rolling_key_register: format!("{:?}", candidate.roles.rolling_key),
            handler_register: format!("{:?}", candidate.roles.handler),
            bytecode_direction: candidate.bytecode_direction,
            encoded_load: candidate.encoded_load,
            initial_vip: candidate.initial_state.vip,
            initial_rolling_key: candidate.initial_state.rolling_key,
            handler_anchor: candidate.initial_state.handler,
            confidence: candidate.confidence,
        })
        .collect::<Vec<_>>();
    let mut diagnostics = match recovered.len() {
        0 => vec!["no role assignment produced a valid bootstrap dispatch".to_owned()],
        1 => Vec::new(),
        count => vec![format!(
            "{count} role assignments remain behaviorally valid; bootstrap is ambiguous"
        )],
    };
    // Opt-in symbolic-decode fallback: when the pattern-matcher rejects every role
    // assignment (VMProtect's mutation-saturated decode), consult the installed
    // symbolic recovery to surface the MBA-folded decode codec for the operator.
    // Unproven (follows opaque-predicate arms); a diagnostic only, never a proof.
    // Semantic-codec diagnostic: when the pattern-matcher models no codec for a
    // recognized dispatch (e.g. this self-VM's keyed self-indexed table load),
    // report the executed decode so the operator sees the real codec shape.
    if recovered.is_empty() && crate::semantic_bootstrap::semantic_bootstrap_enabled() {
        if let Some(summary) = crate::semantic_bootstrap::semantic_codec_summary(&trace, handler) {
            diagnostics.push(format!("semantic-codec (executed decode): {summary}"));
        }
    }
    if recovered.is_empty() && crate::symbolic_hook::symbolic_decode_enabled() {
        let key_candidates: Vec<Register> =
            X64_GPRS.into_iter().filter(|register| *register != handler).collect();
        if let Some(codec) =
            crate::symbolic_hook::symbolic_codec(pe, entry.rva, handler, &key_candidates)
        {
            diagnostics.push(format!(
                "symbolic-decode fallback recovered a candidate decode codec (unproven): {codec:?}"
            ));
        }
    }
    if recovered.is_empty()
        && !tried_semantic
        && entry.call_target.is_some()
        && crate::semantic_bootstrap::semantic_bootstrap_enabled()
    {
        tried_semantic = true;
        if let Some(sem_t) =
            crate::semantic_bootstrap::semantic_bootstrap_trace(pe, dispatch_trace_start, 200_000)
            && sem_t.stop.at != trace.stop.at
        {
            trace = sem_t;
            continue;
        }
    }
    if std::env::var_os("VMPX_BOOTSTRAP_DEBUG").is_some() {
        eprintln!(
            "[bootstrap-debug] handler={handler:?} recovered={} rejected={rejected}",
            recovered.len()
        );
        for s in rejection_samples.iter() {
            eprintln!("[bootstrap-debug] reject: {s}");
        }
    }
    let selected = (recovered.len() == 1).then(|| recovered.remove(0));
    return Ok((
        BootstrapDispatchReport {
            schema_version: 1,
            entry: entry.rva,
            call_target: entry.call_target,
            dispatch_trace_start,
            candidates: report_candidates,
            rejected_role_assignments: rejected,
            rejection_samples,
            diagnostics,
        },
        selected,
    ));
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransitionBootstrapRecovery {
    pub roles: HandlerRegisterRoles,
    pub bytecode_direction: BytecodeDirection,
    pub codec: RelativeDispatchCodec,
    pub initial_state: RelativeDispatchState,
    pub new_vsp_candidates: Vec<Register>,
    pub global_table: Option<crate::GlobalTableBase>,
}

pub fn recover_transition_bootstrap(
    pe: &PeImage<'_>,
    entry: Rva,
    old_vsp: Register,
    popped_target: u64,
    limits: DirectJumpTraceLimits,
    proof_limits: RegisterDispatchProofLimits,
) -> Result<Option<TransitionBootstrapRecovery>, BootstrapRecoveryError> {
    let mut trace = bootstrap_trace(pe, entry, limits)?;
    if crate::semantic_bootstrap::semantic_bootstrap_enabled()
        && let Some(sem_trace) =
            crate::semantic_bootstrap::semantic_handler_trace(pe, entry, limits.max_instructions)
        && (terminal_handler_register(&trace).is_none() || sem_trace.stop.at != trace.stop.at)
    {
        trace = sem_trace;
    }
    let Some(handler) = terminal_handler_register(&trace) else {
        return Ok(None);
    };
    let eval = crate::semantic_bootstrap::evaluate_transition_trace(
        pe,
        entry,
        &trace,
        old_vsp,
        popped_target,
    );
    let debug = std::env::var_os("VMPX_BOOTSTRAP_DEBUG").is_some();
    if eval.new_vsp_candidates.is_empty() {
        if debug {
            eprintln!("[tr-boot] {entry:?}: no new_vsp_candidates (old_vsp={old_vsp:?})");
        }
        return Ok(None);
    }
    let Some(&expected_handler) = eval.regs.get(&handler) else {
        if debug {
            eprintln!("[tr-boot] {entry:?}: handler {handler:?} not in eval.regs (new_vsp={:?})", eval.new_vsp_candidates);
        }
        return Ok(None);
    };
    if !anchor_is_mapped(pe, Va(expected_handler)) {
        if debug {
            eprintln!("[tr-boot] {entry:?}: expected_handler={expected_handler:#x} not mapped (handler={handler:?})");
        }
        return Ok(None);
    }
    let mut recovered = Vec::new();
    for vip in X64_GPRS {
        if vip == handler {
            continue;
        }
        for rolling_key in X64_GPRS {
            if rolling_key == handler || rolling_key == vip {
                continue;
            }
            let roles = HandlerRegisterRoles {
                vip,
                rolling_key,
                handler,
            };
            let slice = backward_slice_handler_trace(
                &trace,
                &HandlerSliceConfig {
                    live_out_registers: vec![vip, rolling_key, handler],
                    live_out_rflags: 0,
                },
            );
            for direction in [BytecodeDirection::Ascending, BytecodeDirection::Descending] {
                let extraction = match extract_relative_dispatch_codecs_with_postlude_direction(
                    pe,
                    &trace,
                    &slice,
                    roles,
                    direction,
                    proof_limits,
                ) {
                    Ok(ext) => ext,
                    Err(err) => {
                        if debug
                            && ((vip == Register::R10 && rolling_key == Register::RDI)
                                || (vip == Register::R11 && rolling_key == Register::RDI))
                        {
                            eprintln!("[tr-boot-err] {entry:?} dir={direction:?}: {err}");
                        }
                        continue;
                    }
                };
                if debug
                    && ((vip == Register::R10 && rolling_key == Register::RDI)
                        || (vip == Register::R9 && rolling_key == Register::R11)
                        || (vip == Register::RBP && rolling_key == Register::RSI)
                        || (vip == Register::R11 && rolling_key == Register::RBX)
                        || (vip == Register::R11 && rolling_key == Register::RDI))
                {
                    eprintln!(
                        "[tr-boot-cand] {entry:?} vip={vip:?} key={rolling_key:?} dir={direction:?} cands={} rejected={:?}",
                        extraction.candidates.len(),
                        extraction.rejected_sources
                    );
                }
                for candidate in extraction.candidates {
                    let codec = candidate.codec;
                    let mut matched = None;
                    for seed_key in [popped_target, popped_target.wrapping_sub(1)] {
                        let seed_state = RelativeDispatchState {
                            vip: Va(popped_target),
                            rolling_key: seed_key,
                            handler: Va(0),
                        };
                        match codec.decode_direction(pe, seed_state, direction) {
                            Ok(decoded) => {
                                if debug {
                                    eprintln!(
                                        "[tr-boot-cmp] {entry:?} seed={seed_key:#x} dec_h={:#x} exp_h={expected_handler:#x} dec_vip={:#x} exp_vip={:#?}",
                                        decoded.state_after.handler.0,
                                        decoded.state_after.vip.0,
                                        eval.regs.get(&vip).map(|v| format!("{v:#x}"))
                                    );
                                }
                                if decoded.state_after.handler == Va(expected_handler)
                                    && eval.regs.get(&vip).copied() == Some(decoded.state_after.vip.0)
                                {
                                    matched = Some(decoded.state_after);
                                    break;
                                }
                            }
                            Err(err) => {
                                if debug {
                                    eprintln!("[tr-boot-dec-err] {entry:?} seed={seed_key:#x} err={err}");
                                }
                            }
                        }
                    }
                    if let Some(initial_state) = matched {
                        let global_table = codec
                            .table
                            .as_ref()
                            .and_then(|table| table.table_base)
                            .and_then(|base| {
                                eval.regs
                                    .iter()
                                    .find(|&(&reg, &val)| reg != Register::RSP && val == base.0)
                                    .map(|(&register, _)| crate::GlobalTableBase { register, base })
                            });
                        recovered.push(TransitionBootstrapRecovery {
                            roles,
                            bytecode_direction: direction,
                            codec,
                            initial_state,
                            new_vsp_candidates: eval.new_vsp_candidates.clone(),
                            global_table,
                        });
                    }
                }
            }
        }
    }
    if debug {
        eprintln!("[tr-boot] {entry:?}: recovered={} handler={handler:?} expected_handler={expected_handler:#x}", recovered.len());
    }
    if recovered.len() == 1 {
        Ok(recovered.pop())
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::Decoder;
    use vmpx_pe::FileOffset;

    fn decode(bytes: &[u8]) -> Instruction {
        Decoder::new(64, bytes, 0).decode()
    }

    fn section(virtual_address: u32, span: u32, characteristics: u32) -> Section {
        Section {
            index: 0,
            name: String::new(),
            name_bytes: [0; 8],
            virtual_size: span,
            virtual_address: Rva(virtual_address),
            size_of_raw_data: span,
            pointer_to_raw_data: FileOffset(0),
            pointer_to_relocations: FileOffset(0),
            pointer_to_linenumbers: FileOffset(0),
            number_of_relocations: 0,
            number_of_linenumbers: 0,
            characteristics,
        }
    }

    #[test]
    fn anchor_mapping_separates_in_image_from_null_or_out_of_image() {
        let base = ImageBase(0x1_8000_0000);
        let sections = [section(0x3000, 0xf5e76, 0x6000_0020)];
        // A static in-image handler/table base maps.
        assert!(anchor_maps_into(&sections, base, Va(0x1_8006_7B30)));
        // The spurious null anchor does not map.
        assert!(!anchor_maps_into(&sections, base, Va(0x0)));
        // Below the image base and past the last section also fail.
        assert!(!anchor_maps_into(&sections, base, Va(0x1000)));
        assert!(!anchor_maps_into(&sections, base, Va(0x1_8020_0000)));
    }

    #[test]
    fn two_assignments_with_one_mapped_anchor_select_that_one() {
        // Models the observed mba/hfnv stall: both role assignments pass the
        // behavioral dispatch checks, but only one has a mapped dispatch anchor.
        let anchors = [Va(0x0), Va(0x1_8006_7B30)];
        let mapped = |anchor: Va| anchor != Va(0x0);
        assert_eq!(mapped_anchor_indices(&anchors, mapped), vec![1]);
    }

    #[test]
    fn two_mapped_anchors_stay_ambiguous_and_fail_closed() {
        // When the anchor evidence cannot distinguish the assignments, both are
        // retained; the caller selects only when exactly one survives, so this
        // keeps failing closed rather than guessing.
        let anchors = [Va(0x1_8006_7B30), Va(0x1_8007_0000)];
        let mapped = |_: Va| true;
        assert_eq!(mapped_anchor_indices(&anchors, mapped), vec![0, 1]);
    }

    #[test]
    fn no_mapped_anchor_retains_nothing() {
        let anchors = [Va(0x0), Va(0x10)];
        let mapped = |anchor: Va| anchor.0 >= 0x1_8000_0000;
        assert!(mapped_anchor_indices(&anchors, mapped).is_empty());
    }

    #[test]
    fn narrow_rotate_count_wider_than_operand_fails_closed() {
        // `rol ax, 0x14`: 16-bit operand, count masked to 5 bits is 20 > 16. This
        // previously underflowed `bits - count` and panicked; now the destination
        // is dropped so recovery refuses the entry rather than fabricating a value.
        let instruction = decode(&[0x66, 0xC1, 0xC0, 0x14]);
        assert_eq!(instruction.mnemonic(), Mnemonic::Rol);
        let mut machine = ConcreteBootstrapMachine::default();
        machine.write_register(Register::RAX, 0x1234_5678_9abc_def0);
        machine.execute(&instruction);
        assert_eq!(machine.read_register(Register::RAX), None);
    }

    #[test]
    fn narrow_rotate_count_within_operand_is_unchanged() {
        // `rol ax, 4`: count 4 <= 16 bits stays on the concrete path (byte-identical).
        let instruction = decode(&[0x66, 0xC1, 0xC0, 0x04]);
        assert_eq!(instruction.mnemonic(), Mnemonic::Rol);
        let mut machine = ConcreteBootstrapMachine::default();
        machine.write_register(Register::RAX, 0x0000_0000_0000_1234);
        machine.execute(&instruction);
        assert_eq!(machine.read_register(Register::AX), Some(0x2341));
    }
}
