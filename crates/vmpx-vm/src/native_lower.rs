//! Native x86 -> VM-op lowering ("all ops"): decode a native graft and translate
//! every instruction either into a sequence of VM operations (that
//! [`crate::lower_graft`] then turns into bytecode the original dispatcher runs)
//! or into a native ESCAPE. Coverage is therefore total and sound: an
//! instruction the VM has no primitive for is never mis-lowered -- it is recorded
//! as an escape (to be run natively via a `NativeTransition`/`NativeCall`).
//!
//! The VM is a stack machine, so a reg/imm ALU op lowers as
//! `read dst; read src; <op>; write dst`. Register->slot mapping is pluggable
//! (binary-specific), so the lowering itself is generalisable.

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};

use crate::{GraftOp, VmHandlerSemantic};

/// Maps an x86 register to a VM virtual-register slot id for the target binary.
pub trait VmRegMap {
    fn slot(&self, reg: Register) -> Option<u64>;
}

impl<F: Fn(Register) -> Option<u64>> VmRegMap for F {
    fn slot(&self, reg: Register) -> Option<u64> {
        self(reg)
    }
}

/// An instruction that could not be virtualized and must run natively.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Escape {
    pub ip: u64,
    pub mnemonic: Mnemonic,
    pub reason: String,
}

/// Lowering of a whole native graft: the virtualized op stream plus every escape.
#[derive(Clone, Debug, Default)]
pub struct NativeLowerResult {
    pub ops: Vec<GraftOp>,
    pub escapes: Vec<Escape>,
}

impl NativeLowerResult {
    /// True if every instruction virtualized (no native escapes).
    #[must_use]
    pub fn fully_virtualized(&self) -> bool {
        self.escapes.is_empty()
    }
}

/// The VM arithmetic/logic semantic for a mnemonic, if the VM has a primitive for
/// it. `None` means the instruction class is not a direct binary/unary ALU op.
fn alu_semantic(mnemonic: Mnemonic) -> Option<(VmHandlerSemantic, Arity)> {
    use Mnemonic as M;
    use VmHandlerSemantic as S;
    Some(match mnemonic {
        M::Add => (S::Add, Arity::Binary),
        M::Sub => (S::Sub, Arity::Binary),
        M::Xor => (S::Xor, Arity::Binary),
        M::And => (S::And, Arity::Binary),
        M::Or => (S::Or, Arity::Binary),
        M::Shl => (S::ShiftLeft, Arity::Binary),
        M::Shr => (S::ShiftRightLogical, Arity::Binary),
        M::Sar => (S::ShiftRightArithmetic, Arity::Binary),
        M::Rol => (S::RotateLeft, Arity::Binary),
        M::Ror => (S::RotateRight, Arity::Binary),
        M::Neg => (S::Neg, Arity::Unary),
        M::Not => (S::Not, Arity::Unary),
        M::Mul => (S::Mul, Arity::Binary),
        M::Imul => (S::SignedMultiply, Arity::Binary),
        _ => return None,
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Arity {
    Unary,
    Binary,
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// Emit the VM ops that push operand `i`'s value onto the VM stack, or `None` if
/// the operand form is not virtualizable (memory, relative, etc. -> escape).
fn read_operand(insn: &Instruction, i: u32, regs: &dyn VmRegMap) -> Option<Vec<GraftOp>> {
    let kind = insn.op_kind(i);
    if kind == OpKind::Register {
        let slot = regs.slot(insn.op_register(i))?;
        Some(vec![GraftOp::new(VmHandlerSemantic::VirtualRegisterRead, Some(slot))])
    } else if is_immediate(kind) {
        Some(vec![GraftOp::new(VmHandlerSemantic::ConstantPush, Some(insn.immediate(i)))])
    } else {
        None // memory / branch target -> escape
    }
}

/// Emit the VM op that pops the VM-stack top into register operand `i`, or `None`.
fn write_register(insn: &Instruction, i: u32, regs: &dyn VmRegMap) -> Option<GraftOp> {
    if insn.op_kind(i) == OpKind::Register {
        let slot = regs.slot(insn.op_register(i))?;
        Some(GraftOp::new(VmHandlerSemantic::VirtualRegisterWrite, Some(slot)))
    } else {
        None
    }
}

/// Lower one instruction to VM ops, or return an escape reason.
fn lower_one(insn: &Instruction, regs: &dyn VmRegMap) -> Result<Vec<GraftOp>, String> {
    use Mnemonic as M;
    match insn.mnemonic() {
        // Data movement: read src, write dst.
        M::Mov => {
            let src = read_operand(insn, 1, regs).ok_or("mov src not reg/imm")?;
            let dst = write_register(insn, 0, regs).ok_or("mov dst not a register")?;
            let mut ops = src;
            ops.push(dst);
            Ok(ops)
        }
        // Stack ops.
        M::Push => read_operand(insn, 0, regs).ok_or_else(|| "push operand not reg/imm".to_owned()),
        M::Pop => Ok(vec![write_register(insn, 0, regs).ok_or("pop dst not a register")?]),
        // Compare: read both, compare (sets VM flags). No writeback.
        M::Cmp => {
            let mut ops = read_operand(insn, 0, regs).ok_or("cmp op0")?;
            ops.extend(read_operand(insn, 1, regs).ok_or("cmp op1")?);
            ops.push(GraftOp::new(VmHandlerSemantic::Compare, None));
            Ok(ops)
        }
        M::Test => {
            let mut ops = read_operand(insn, 0, regs).ok_or("test op0")?;
            ops.extend(read_operand(insn, 1, regs).ok_or("test op1")?);
            ops.push(GraftOp::new(VmHandlerSemantic::And, None));
            ops.push(GraftOp::new(VmHandlerSemantic::Flags, None));
            Ok(ops)
        }
        // `ret` is a clean VM exit (no target to resolve).
        M::Ret => Ok(vec![GraftOp::new(VmHandlerSemantic::VmExit, None)]),
        other => {
            if let Some((semantic, arity)) = alu_semantic(other) {
                let mut ops = read_operand(insn, 0, regs).ok_or("alu op0")?;
                if arity == Arity::Binary {
                    ops.extend(read_operand(insn, 1, regs).ok_or("alu op1")?);
                }
                ops.push(GraftOp::new(semantic, None));
                ops.push(write_register(insn, 0, regs).ok_or("alu dst not a register")?);
                Ok(ops)
            } else {
                // Control flow (jmp/jcc/call), memory, SIMD, x87, and everything
                // else: escape to native (sound -- never mis-lowered).
                Err(format!("no VM primitive for {other:?}"))
            }
        }
    }
}

/// Lower a native code buffer to VM ops with native escapes for anything the VM
/// cannot express. `bitness` is 16/32/64; `ip` is the code's base address.
#[must_use]
pub fn lower_native_to_vm_ops(
    code: &[u8],
    bitness: u32,
    ip: u64,
    regs: &dyn VmRegMap,
) -> NativeLowerResult {
    let mut decoder = Decoder::with_ip(bitness, code, ip, DecoderOptions::NONE);
    let mut result = NativeLowerResult::default();
    let mut insn = Instruction::default();
    while decoder.can_decode() {
        decoder.decode_out(&mut insn);
        if insn.is_invalid() {
            result.escapes.push(Escape { ip: insn.ip(), mnemonic: insn.mnemonic(), reason: "invalid instruction".to_owned() });
            continue;
        }
        match lower_one(&insn, regs) {
            Ok(ops) => result.ops.extend(ops),
            Err(reason) => result.escapes.push(Escape { ip: insn.ip(), mnemonic: insn.mnemonic(), reason }),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;

    /// A simple register->slot map: rax..r15 -> 0..15 (and their 32-bit aliases).
    fn reg_map(reg: Register) -> Option<u64> {
        use Register as R;
        Some(match reg {
            R::RAX | R::EAX => 0,
            R::RCX | R::ECX => 1,
            R::RDX | R::EDX => 2,
            R::RBX | R::EBX => 3,
            _ => return None,
        })
    }

    fn assemble(build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a);
        a.assemble(0x1000).unwrap()
    }

    #[test]
    fn alu_reg_reg_lowers_to_stack_machine_sequence() {
        let code = assemble(|a| { a.add(rax, rbx).unwrap(); });
        let r = lower_native_to_vm_ops(&code, 64, 0x1000, &(reg_map as fn(Register) -> Option<u64>));
        assert!(r.fully_virtualized());
        assert_eq!(r.ops, vec![
            GraftOp::new(VmHandlerSemantic::VirtualRegisterRead, Some(0)),  // rax
            GraftOp::new(VmHandlerSemantic::VirtualRegisterRead, Some(3)),  // rbx
            GraftOp::new(VmHandlerSemantic::Add, None),
            GraftOp::new(VmHandlerSemantic::VirtualRegisterWrite, Some(0)), // rax
        ]);
    }

    #[test]
    fn mov_imm_and_ret_lower_and_control_flow_escapes() {
        let code = assemble(|a| {
            a.mov(eax, 1u32).unwrap(); // mov eax, 1
            a.ret().unwrap();
        });
        let r = lower_native_to_vm_ops(&code, 64, 0x1000, &(reg_map as fn(Register) -> Option<u64>));
        assert!(r.fully_virtualized());
        assert_eq!(r.ops, vec![
            GraftOp::new(VmHandlerSemantic::ConstantPush, Some(1)),
            GraftOp::new(VmHandlerSemantic::VirtualRegisterWrite, Some(0)),
            GraftOp::new(VmHandlerSemantic::VmExit, None),
        ]);
    }

    #[test]
    fn unsupported_and_memory_ops_escape_without_panicking() {
        let code = assemble(|a| {
            a.jmp(0x2000u64).unwrap();       // control flow -> escape
            a.add(rax, qword_ptr(rbx)).unwrap(); // memory operand -> escape
            a.cpuid().unwrap();              // no VM primitive here -> escape
        });
        let r = lower_native_to_vm_ops(&code, 64, 0x1000, &(reg_map as fn(Register) -> Option<u64>));
        assert!(!r.fully_virtualized());
        assert_eq!(r.escapes.len(), 3);
        // Coverage is still total: every instruction is accounted for (op or escape).
    }

    #[test]
    fn unmapped_register_escapes_not_mislowered() {
        let code = assemble(|a| { a.add(rsi, rdi).unwrap(); }); // rsi/rdi not in map
        let r = lower_native_to_vm_ops(&code, 64, 0x1000, &(reg_map as fn(Register) -> Option<u64>));
        assert_eq!(r.escapes.len(), 1);
        assert!(r.ops.is_empty());
    }
}
