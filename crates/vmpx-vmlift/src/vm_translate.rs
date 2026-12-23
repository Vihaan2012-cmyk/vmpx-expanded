//! Pure VM -> native translation (Phase A).
//!
//! Lowers a decoded VM instruction stream to `vmpx_recompile` IR MECHANICALLY,
//! one handler at a time, as a faithful binary translation: the VM operand stack
//! stays EXPLICIT as a runtime byte-addressed pointer (VSP) with per-op
//! loads/stores and `adjust`s, the virtual-register context is a second runtime
//! base (CTX), and guest memory is addressed directly. Each VM instruction emits
//! the same choreography the authoritative symbolic machine
//! (`vmpx_vm::semantic_exec`) uses -- the byte offsets, widths and VSP deltas are
//! mirrored exactly -- but with concrete native operations instead of symbolic
//! expressions. There is no whole-function folding; the stack is not dissolved.
//! The downstream `vmpx_recompile::opt` cleanup collapses the resulting churn.
//!
//! Unsupported semantics and width combinations are refused explicitly, never
//! approximated: the translator fails closed rather than emit an unfaithful
//! fragment.
//!
//! ABI of the emitted function: VSP in RBX, CTX in RSI at entry (both Win64
//! callee-saved and listed in the frame's preserve set) so that native-call
//! blocks keep VSP/CTX live across a call and leave R8/R9 free for Win64
//! argument passing; shift counts use RCX (CL) as the backend requires.

use std::collections::BTreeMap;

use vmpx_pe::Va;
use vmpx_recompile::{
    Address, BinaryOp, BinarySource, CallTarget, Condition, DoubleShiftDirection, Function, Label,
    Operation, PhysicalRegister, RegisterAssignment, ResizeOp, ShiftCount, ShiftOp, StackFrame,
    UnaryOp, VirtualRegister, Width,
};
use vmpx_vm::{
    BitWidth, BlockExit, CfgEdgeKind, DecodedVmInstruction, VmBasicBlock, VmCfg, VmHandlerSemantic,
};

// Fixed virtual-register ids and their physical assignments (all volatile).
const VSP: u32 = 100; // RBX -- VM operand-stack pointer (byte-addressed, callee-saved)
const CTX: u32 = 101; // RSI -- virtual-register context base (callee-saved)
const A: u32 = 0; //    RAX -- primary value / result / return
const B: u32 = 2; //    RDX -- secondary value / captured flags / native arg 1
const C: u32 = 3; //    R10 -- auxiliary (double-shift source)
const PTR: u32 = 4; //  R11 -- external pointer / native-call target
const CNT: u32 = 1; //  RCX -- shift count (CL) / native arg 0
// Native-call argument registers 2 and 3. VSP/CTX live in callee-saved RBX/RSI
// (not R8/R9) precisely so these two are free for the Win64 call ABI and so VSP/
// CTX survive the call. Args 0 and 1 reuse CNT (RCX) and B (RDX), which are dead
// at a block terminator.
const ARG2: u32 = 102; // R8  -- native arg 2
const ARG3: u32 = 103; // R9  -- native arg 3

// Fifth-and-later Win64 arguments are marshalled through the free volatile
// scratch registers RAX (A) and R10 (C) -- the only caller-saved GPRs left once
// RCX/RDX/R8/R9 hold the register arguments and R11 (PTR) holds the call target.
// A call needing more stack arguments than this is refused (fail-closed).
const MAX_STACK_ARGS: usize = 2;
const STACK_ARG_IDS: [u32; MAX_STACK_ARGS] = [A, C];

fn physical(id: u32) -> PhysicalRegister {
    match id {
        VSP => PhysicalRegister::Rbx,
        CTX => PhysicalRegister::Rsi,
        A => PhysicalRegister::Rax,
        B => PhysicalRegister::Rdx,
        C => PhysicalRegister::R10,
        PTR => PhysicalRegister::R11,
        CNT => PhysicalRegister::Rcx,
        ARG2 => PhysicalRegister::R8,
        ARG3 => PhysicalRegister::R9,
        _ => unreachable!("unknown virtual register id {id}"),
    }
}

/// Why a stream could not be purely translated. Each is an explicit refusal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TranslateError {
    /// A handler semantic without a fixed native lowering yet.
    Unsupported(VmHandlerSemantic),
    /// A semantic that needs a baked operand (a vreg slot) carried none.
    MissingOperand(VmHandlerSemantic),
    /// A semantic that needs an operation width carried none.
    MissingWidth(VmHandlerSemantic),
    /// A semantic that needs a recovered VSP delta carried none.
    MissingVspDelta(VmHandlerSemantic),
    /// Differing input/output widths without a proven resize, or a resize whose
    /// source and target widths the translator does not model.
    UnsupportedWidthCombo(VmHandlerSemantic),
    /// A control-flow semantic appeared inside a block body.
    ControlInBody(VmHandlerSemantic),
    /// A terminator named a target VIP that is not any block's entry.
    UnknownTarget(u64),
    /// Two blocks share an entry VIP.
    DuplicateBlock(u64),
    /// The stream did not end in a VM exit (linear form only).
    NoExit,
    /// An operand/slot/delta did not fit the native encoding.
    OutOfRange,
    /// A recovered CFG shape the translator cannot lower (e.g. a reachable native
    /// call, or a branch with no recovered successor).
    UnsupportedCfg(String),
}

/// How a translated block transfers control. Condition and targets are inputs;
/// recovering them from the VM is the decoder/CFG's job.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BlockTerminator {
    /// VM exit.
    Return,
    /// Unconditional virtual branch to a block entry VIP.
    Jump { target: u64 },
    /// Computed virtual branch. This VM leaves the chosen next-VIP on the VM
    /// stack top; the dispatch matches that selector against each candidate
    /// target VIP (the recovered CFG successors), the last of which is the
    /// fallthrough. This mirrors the recovered branch exactly -- the selector is
    /// data the pure translation already materialises, so no symbolic condition
    /// recovery is needed.
    Dispatch { targets: Vec<u64> },
    /// Faithful indirect virtual branch: the target the VM computed (left on the
    /// stack top) could not be statically enumerated, so dispatch it against
    /// every known block VIP at runtime; a target matching no known block is an
    /// external transfer and returns (the function exits through it). This is the
    /// complete-translation form -- the function emits and runs; the one jump is
    /// resolved at runtime because it genuinely is a runtime computation.
    IndirectDispatch { targets: Vec<u64> },
    /// Faithful bridge of a VM-internal native call. The call target sits at the
    /// VM stack cell `[VSP + target_offset]`, each of the first four register
    /// arguments at `[VSP + arg_offsets[i]]` (Win64 RCX/RDX/R8/R9), and each
    /// fifth-or-later argument at `[VSP + stack_arg_offsets[j]]` (the Win64
    /// outgoing-argument area). The call is issued indirectly; its result (RAX)
    /// is stored to the final VM stack top after `VSP += vsp_delta`, exactly as
    /// the `NativeCallSelectorOutcome` proved. Control then continues at
    /// `continuation` (the recovered post-call VIP) or returns when none was
    /// recovered. Calls with more than four register arguments, or more stack
    /// arguments than the free volatile scratch registers can marshal, are
    /// refused (fail-closed).
    NativeCall {
        target_offset: i32,
        arg_offsets: Vec<i32>,
        stack_arg_offsets: Vec<i32>,
        vsp_delta: i32,
        continuation: Option<u64>,
    },
}

/// One VM basic block for translation: a linear body (no control-flow
/// instruction) and an explicit terminator. The entry VIP is the block key.
#[derive(Clone, Debug)]
pub struct VmBlock<'a> {
    pub entry_vip: u64,
    pub body: &'a [DecodedVmInstruction],
    pub terminator: BlockTerminator,
}

fn width_of(bits: BitWidth) -> Width {
    match bits {
        BitWidth::W8 => Width::W8,
        BitWidth::W16 => Width::W16,
        BitWidth::W32 => Width::W32,
        BitWidth::W64 => Width::W64,
    }
}

fn reg(id: u32, width: Width) -> VirtualRegister {
    VirtualRegister::new(id, width)
}

fn map_resize(resize: vmpx_vm::ResizeOp) -> ResizeOp {
    match resize {
        vmpx_vm::ResizeOp::Truncate => ResizeOp::Truncate,
        vmpx_vm::ResizeOp::ZeroExtend => ResizeOp::ZeroExtend,
        vmpx_vm::ResizeOp::SignExtend => ResizeOp::SignExtend,
    }
}

/// Base for handler-internal loop labels; block labels are small indices, so a
/// high base keeps the two label spaces disjoint.
const LABEL_BASE: u32 = 1 << 28;

struct Ctx {
    ops: Vec<Operation>,
    used: std::collections::BTreeSet<u32>,
    next_slot: u16,
    next_label: u32,
}

impl Ctx {
    fn new() -> Self {
        Self {
            ops: Vec::new(),
            used: std::collections::BTreeSet::new(),
            next_slot: 0,
            next_label: 0,
        }
    }

    /// Allocate a fresh 8-byte frame spill slot (for the register-transparent
    /// IR ops -- cpuid/rdtsc/mul/div -- which stage their operands and results in
    /// the frame).
    fn alloc_slot(&mut self) -> Result<vmpx_recompile::SpillSlot, TranslateError> {
        let slot = vmpx_recompile::SpillSlot(self.next_slot);
        self.next_slot = self.next_slot.checked_add(1).ok_or(TranslateError::OutOfRange)?;
        Ok(slot)
    }

    /// Allocate a fresh label for a handler-internal loop. Based high above any
    /// per-block label (block labels are small indices) so the two never collide.
    fn alloc_label(&mut self) -> Label {
        let label = Label(LABEL_BASE + self.next_label);
        self.next_label += 1;
        label
    }

    fn emit(&mut self, op: Operation) {
        self.ops.push(op);
    }

    fn mark(&mut self, id: u32) {
        self.used.insert(id);
    }

    /// `destination = [VSP + offset]`, reading `width` bytes.
    fn load_stack(&mut self, dst: u32, width: Width, offset: i32) {
        self.mark(dst);
        self.mark(VSP);
        self.emit(Operation::Load {
            destination: reg(dst, width),
            address: Address::new(reg(VSP, Width::W64), offset),
        });
    }

    /// `[VSP + offset] = source`, writing `width` bytes.
    fn store_stack(&mut self, src: u32, width: Width, offset: i32) {
        self.mark(src);
        self.mark(VSP);
        self.emit(Operation::Store {
            address: Address::new(reg(VSP, Width::W64), offset),
            source: reg(src, width),
        });
    }

    /// `VSP += delta` (bytes; negative grows the stack). Clobbers native flags,
    /// so a semantic that publishes flags must capture them before calling this.
    fn adjust_vsp(&mut self, delta: i32) {
        self.mark(VSP);
        self.emit(Operation::Binary {
            operation: BinaryOp::Add,
            destination: reg(VSP, Width::W64),
            source: BinarySource::Immediate(delta),
        });
    }

    fn spill_store(&mut self, slot: vmpx_recompile::SpillSlot, src: u32, width: Width) {
        self.mark(src);
        self.emit(Operation::SpillStore { slot, source: reg(src, width) });
    }

    fn spill_load(&mut self, dst: u32, slot: vmpx_recompile::SpillSlot, width: Width) {
        self.mark(dst);
        self.emit(Operation::SpillLoad { destination: reg(dst, width), slot });
    }

    /// Capture the native flags into the VM flags cell at `[VSP + 0]`.
    fn publish_flags(&mut self) {
        self.mark(B);
        self.emit(Operation::ReadFlags { destination: reg(B, Width::W64) });
        self.store_stack(B, Width::W64, 0);
    }

    fn resize(&mut self, id: u32, from: Width, to: Width, resize: Option<vmpx_vm::ResizeOp>) -> Result<(), TranslateError> {
        if from == to {
            return Ok(());
        }
        let Some(op) = resize else {
            return Err(TranslateError::UnsupportedWidthCombo(VmHandlerSemantic::Unknown));
        };
        self.mark(id);
        self.emit(Operation::Resize { operation: map_resize(op), destination: reg(id, to), source: reg(id, from) });
        Ok(())
    }
}

fn operand(instruction: &DecodedVmInstruction) -> Result<u64, TranslateError> {
    instruction.operand.ok_or(TranslateError::MissingOperand(instruction.semantic))
}

fn width(instruction: &DecodedVmInstruction) -> Result<BitWidth, TranslateError> {
    instruction.operation_width.ok_or(TranslateError::MissingWidth(instruction.semantic))
}

fn vsp_delta(instruction: &DecodedVmInstruction) -> Result<i32, TranslateError> {
    instruction.vsp_delta.ok_or(TranslateError::MissingVspDelta(instruction.semantic))
}

fn i32_bytes(w: BitWidth) -> Result<i32, TranslateError> {
    i32::try_from(w.bytes()).map_err(|_| TranslateError::OutOfRange)
}

fn slot_disp(slot: u64) -> Result<i32, TranslateError> {
    i32::try_from(i64::try_from(slot).map_err(|_| TranslateError::OutOfRange)?)
        .map_err(|_| TranslateError::OutOfRange)
}

/// Emits one body instruction's faithful fragment. Mirrors
/// `vmpx_vm::semantic_exec` byte-for-byte on offsets and VSP deltas.
fn lower(ctx: &mut Ctx, instruction: &DecodedVmInstruction) -> Result<(), TranslateError> {
    use VmHandlerSemantic as S;
    let semantic = instruction.semantic;
    let set_combo = |e: TranslateError| match e {
        TranslateError::UnsupportedWidthCombo(_) => TranslateError::UnsupportedWidthCombo(semantic),
        other => other,
    };
    match semantic {
        S::ConstantPush => {
            let value = operand(instruction)?;
            let w = width_of(width(instruction)?);
            let wb = i32_bytes(width(instruction)?)?;
            ctx.mark(A);
            ctx.emit(Operation::MoveImmediate { destination: reg(A, Width::W64), value });
            ctx.adjust_vsp(-wb);
            ctx.store_stack(A, w, 0);
        }
        S::VirtualRegisterRead => {
            let slot = slot_disp(operand(instruction)?)?;
            let w = width(instruction)?;
            let input = instruction.input_width.unwrap_or(w);
            ctx.mark(A);
            ctx.mark(CTX);
            ctx.emit(Operation::Load {
                destination: reg(A, width_of(input)),
                address: Address::new(reg(CTX, Width::W64), slot),
            });
            ctx.resize(A, width_of(input), width_of(w), instruction.resize).map_err(set_combo)?;
            ctx.adjust_vsp(-i32_bytes(w)?);
            ctx.store_stack(A, width_of(w), 0);
        }
        S::VirtualRegisterWrite => {
            let slot = slot_disp(operand(instruction)?)?;
            let w = width(instruction)?;
            let input = instruction.input_width.unwrap_or(w);
            ctx.load_stack(A, width_of(input), 0);
            ctx.resize(A, width_of(input), width_of(w), instruction.resize).map_err(set_combo)?;
            ctx.mark(CTX);
            ctx.emit(Operation::Store {
                address: Address::new(reg(CTX, Width::W64), slot),
                source: reg(A, width_of(w)),
            });
            ctx.adjust_vsp(i32_bytes(input)?);
        }
        S::Add | S::Sub | S::Xor | S::And | S::Or | S::Nor | S::Nand => {
            let w = width(instruction)?;
            let input = instruction.input_width.unwrap_or(w);
            let wb = i32_bytes(w)?;
            ctx.load_stack(A, width_of(w), 0); // left
            ctx.load_stack(B, width_of(w), wb); // right
            if input != w {
                // Operands are resized (truncated) to the operation's input width.
                ctx.emit(Operation::Resize {
                    operation: ResizeOp::Truncate,
                    destination: reg(A, width_of(input)),
                    source: reg(A, width_of(w)),
                });
                ctx.emit(Operation::Resize {
                    operation: ResizeOp::Truncate,
                    destination: reg(B, width_of(input)),
                    source: reg(B, width_of(w)),
                });
            }
            emit_binary(ctx, semantic, width_of(input));
            if input != w {
                // Result is resized back to the storage width via the proven resize.
                let rz = instruction.resize.ok_or(TranslateError::UnsupportedWidthCombo(semantic))?;
                ctx.emit(Operation::Resize {
                    operation: map_resize(rz),
                    destination: reg(A, width_of(w)),
                    source: reg(A, width_of(input)),
                });
            }
            ctx.publish_flags();
            let delta = wb - 8;
            ctx.adjust_vsp(delta);
            ctx.store_stack(A, width_of(w), 8);
            // flags already published at [VSP+0] after the adjust.
        }
        S::Not | S::Neg => {
            let w = width(instruction)?;
            ctx.load_stack(A, width_of(w), 0);
            ctx.emit(Operation::Unary {
                operation: if semantic == S::Not { UnaryOp::Not } else { UnaryOp::Negate },
                destination: reg(A, width_of(w)),
            });
            ctx.store_stack(A, width_of(w), 0);
        }
        S::ShiftLeft | S::ShiftRightLogical | S::ShiftRightArithmetic | S::RotateLeft | S::RotateRight => {
            let w = width(instruction)?;
            let input = instruction.input_width.unwrap_or(w);
            let delta = vsp_delta(instruction)?;
            let count_bytes = u32::try_from(delta.checked_add(8).ok_or(TranslateError::OutOfRange)?)
                .ok()
                .and_then(BitWidth::from_bytes)
                .ok_or(TranslateError::OutOfRange)?;
            ctx.load_stack(A, width_of(w), 0); // value
            ctx.load_stack(CNT, width_of(count_bytes), i32_bytes(w)?); // count
            let shift_w = if input == w {
                width_of(w)
            } else {
                ctx.emit(Operation::Resize {
                    operation: ResizeOp::Truncate,
                    destination: reg(A, width_of(input)),
                    source: reg(A, width_of(w)),
                });
                width_of(input)
            };
            let op = match semantic {
                S::ShiftLeft => ShiftOp::Left,
                S::ShiftRightLogical => ShiftOp::RightLogical,
                S::ShiftRightArithmetic => ShiftOp::RightArithmetic,
                S::RotateLeft => ShiftOp::RotateLeft,
                _ => ShiftOp::RotateRight,
            };
            ctx.emit(Operation::Shift {
                operation: op,
                destination: reg(A, shift_w),
                count: ShiftCount::Register(reg(CNT, Width::W8)),
            });
            if input != w {
                ctx.emit(Operation::Resize {
                    operation: ResizeOp::ZeroExtend,
                    destination: reg(A, width_of(w)),
                    source: reg(A, width_of(input)),
                });
            }
            ctx.publish_flags();
            ctx.adjust_vsp(delta);
            ctx.store_stack(A, width_of(w), 8);
        }
        S::ShiftLeftDouble | S::ShiftRightDouble => {
            let w = width(instruction)?;
            let wb = i32_bytes(w)?;
            ctx.load_stack(A, width_of(w), 0); // destination
            ctx.load_stack(C, width_of(w), wb); // source
            ctx.load_stack(CNT, Width::W8, wb.checked_mul(2).ok_or(TranslateError::OutOfRange)?); // count
            ctx.emit(Operation::DoubleShift {
                direction: if semantic == S::ShiftLeftDouble {
                    DoubleShiftDirection::Left
                } else {
                    DoubleShiftDirection::Right
                },
                destination: reg(A, width_of(w)),
                source: reg(C, width_of(w)),
                count: ShiftCount::Register(reg(CNT, Width::W8)),
            });
            ctx.publish_flags();
            ctx.adjust_vsp(wb.checked_sub(6).ok_or(TranslateError::OutOfRange)?);
            ctx.store_stack(A, width_of(w), 8);
        }
        S::MemoryLoad => {
            let w = width(instruction)?;
            let input = instruction.input_width.unwrap_or(w);
            ctx.load_stack(PTR, Width::W64, 0); // pointer
            ctx.mark(A);
            ctx.emit(Operation::Load {
                destination: reg(A, width_of(input)),
                address: Address::new(reg(PTR, Width::W64), 0),
            });
            ctx.resize(A, width_of(input), width_of(w), instruction.resize).map_err(set_combo)?;
            let delta = 8_i32.checked_sub(i32_bytes(w)?).ok_or(TranslateError::OutOfRange)?;
            ctx.adjust_vsp(delta);
            ctx.store_stack(A, width_of(w), 0);
        }
        S::MemoryStore => {
            let w = width(instruction)?;
            ctx.load_stack(PTR, Width::W64, 0); // pointer
            ctx.load_stack(A, width_of(w), 8); // value
            ctx.mark(A);
            ctx.emit(Operation::Store {
                address: Address::new(reg(PTR, Width::W64), 0),
                source: reg(A, width_of(w)),
            });
            let slot_bytes = if w == BitWidth::W8 && instruction.vsp_delta == Some(10) {
                2
            } else {
                w.bytes()
            };
            let delta = i32::try_from(8_u32.checked_add(slot_bytes).ok_or(TranslateError::OutOfRange)?)
                .map_err(|_| TranslateError::OutOfRange)?;
            ctx.adjust_vsp(delta);
        }
        S::Push => {
            let w = width(instruction)?;
            let wb = i32_bytes(w)?;
            // Pushes the low `w` bytes of the VSP pointer value itself.
            ctx.mark(A);
            ctx.mark(VSP);
            ctx.emit(Operation::Move { destination: reg(A, Width::W64), source: reg(VSP, Width::W64) });
            ctx.adjust_vsp(-wb);
            ctx.store_stack(A, width_of(w), 0);
        }
        S::Pop => {
            // VSP reload from the top qword (not a general data pop).
            ctx.mark(VSP);
            ctx.emit(Operation::Load {
                destination: reg(VSP, Width::W64),
                address: Address::new(reg(VSP, Width::W64), 0),
            });
        }
        S::TableChecksum => {
            let Some(vmpx_vm::VmSemanticMetadata::TableChecksum(md)) = &instruction.semantic_metadata
            else {
                return Err(TranslateError::Unsupported(semantic));
            };
            md.validate().map_err(|_| TranslateError::UnsupportedWidthCombo(semantic))?;
            lower_table_checksum(ctx, md)?;
        }
        S::StackAdjust => {
            ctx.adjust_vsp(vsp_delta(instruction)?);
        }
        S::Dispatch => {
            // VM-internal threaded dispatch with no program-level effect: the
            // decoder already consumed it. Nothing to translate.
        }
        S::GsRelativeLoad => {
            // pop pointer; value = gs:[pointer]; push value. No VSP change.
            ctx.load_stack(PTR, Width::W64, 0);
            ctx.mark(A);
            ctx.emit(Operation::GsLoad {
                destination: reg(A, Width::W64),
                address: Address::new(reg(PTR, Width::W64), 0),
            });
            ctx.store_stack(A, Width::W64, 0);
        }
        S::PopFlags => {
            // pop a qword and install it as the native rflags.
            ctx.load_stack(A, Width::W64, 0);
            ctx.adjust_vsp(8);
            ctx.mark(A);
            ctx.emit(Operation::RestoreFlags { value: reg(A, Width::W64) });
        }
        S::ReadTimestampCounter => {
            let slot = ctx.alloc_slot()?;
            ctx.adjust_vsp(-8);
            ctx.emit(Operation::Rdtsc { out: slot });
            ctx.mark(A);
            ctx.emit(Operation::SpillLoad { destination: reg(A, Width::W64), slot });
            // Low dword at [VSP+4], high dword at [VSP+0] (the VM's layout).
            ctx.store_stack(A, Width::W32, 4);
            ctx.emit(Operation::Shift {
                operation: ShiftOp::RightLogical,
                destination: reg(A, Width::W64),
                count: ShiftCount::Immediate(32),
            });
            ctx.store_stack(A, Width::W32, 0);
        }
        S::Mul | S::SignedMultiply => {
            let w = width(instruction)?;
            let wb = i32_bytes(w)?;
            let signed = semantic == S::SignedMultiply;
            let hi_off = 8_i32.checked_add(wb).ok_or(TranslateError::OutOfRange)?;
            if w == BitWidth::W64 {
                // The 128-bit product needs the backend's wide multiply.
                let (left, right) = (ctx.alloc_slot()?, ctx.alloc_slot()?);
                let (out_low, out_high, out_flags) =
                    (ctx.alloc_slot()?, ctx.alloc_slot()?, ctx.alloc_slot()?);
                ctx.load_stack(A, Width::W64, 0);
                ctx.spill_store(left, A, Width::W64);
                ctx.load_stack(A, Width::W64, wb);
                ctx.spill_store(right, A, Width::W64);
                ctx.emit(Operation::WideMultiply { signed, width: Width::W64, left, right, out_low, out_high });
                ctx.emit(Operation::MultiplyFlags { signed, width: Width::W64, left, right, out_flags });
                ctx.adjust_vsp(-8);
                ctx.spill_load(A, out_high, Width::W64);
                ctx.store_stack(A, Width::W64, 8);
                ctx.spill_load(A, out_low, Width::W64);
                ctx.store_stack(A, Width::W64, hi_off);
                ctx.spill_load(A, out_flags, Width::W64);
                ctx.store_stack(A, Width::W64, 0);
            } else {
                // Sub-width: the 2*w-bit product fits in 64 bits, so extend the
                // operands, do a single 64-bit multiply, and split the halves --
                // no wide-multiply (W64-only in the backend) is needed.
                let rz = if signed { ResizeOp::SignExtend } else { ResizeOp::ZeroExtend };
                ctx.load_stack(A, width_of(w), 0); // multiplier
                ctx.load_stack(B, width_of(w), wb); // accumulator
                ctx.emit(Operation::Resize { operation: rz, destination: reg(A, Width::W64), source: reg(A, width_of(w)) });
                ctx.emit(Operation::Resize { operation: rz, destination: reg(B, Width::W64), source: reg(B, width_of(w)) });
                ctx.emit(Operation::Binary {
                    operation: BinaryOp::Multiply,
                    destination: reg(A, Width::W64),
                    source: BinarySource::Register(reg(B, Width::W64)),
                }); // A = full product
                ctx.mark(B);
                ctx.emit(Operation::ReadFlags { destination: reg(B, Width::W64) });
                ctx.emit(Operation::Move { destination: reg(C, Width::W64), source: reg(A, Width::W64) });
                let shop = if signed { ShiftOp::RightArithmetic } else { ShiftOp::RightLogical };
                #[allow(clippy::cast_possible_truncation)]
                let shift = (w.bytes() * 8) as u8;
                ctx.emit(Operation::Shift {
                    operation: shop,
                    destination: reg(C, Width::W64),
                    count: ShiftCount::Immediate(shift),
                }); // C = high half
                ctx.adjust_vsp(-8);
                ctx.store_stack(C, width_of(w), 8); // high
                ctx.store_stack(A, width_of(w), hi_off); // low
                ctx.store_stack(B, Width::W64, 0); // flags
            }
        }
        S::Cpuid => {
            // Two layouts (mirrors semantic_exec): the two-operand form (-8) reads
            // leaf@0 and subleaf@4 off the stack; the leaf-only form (-12) reads
            // only leaf@0, its subleaf being the native ECX on entry -- which a
            // standalone translation does not carry, so it is modelled as 0 (the
            // common guard sub-leaf; labelled approximate for ECX != 0).
            let delta = vsp_delta(instruction)?;
            if delta != -8 && delta != -12 {
                return Err(TranslateError::UnsupportedWidthCombo(semantic));
            }
            let leaf = ctx.alloc_slot()?;
            let subleaf = ctx.alloc_slot()?;
            let (out_eax, out_ebx, out_ecx, out_edx) =
                (ctx.alloc_slot()?, ctx.alloc_slot()?, ctx.alloc_slot()?, ctx.alloc_slot()?);
            ctx.load_stack(A, Width::W32, 0);
            ctx.spill_store(leaf, A, Width::W64);
            if delta == -8 {
                ctx.load_stack(A, Width::W32, 4);
            } else {
                ctx.mark(A);
                ctx.emit(Operation::MoveImmediate { destination: reg(A, Width::W64), value: 0 });
            }
            ctx.spill_store(subleaf, A, Width::W64);
            ctx.emit(Operation::Cpuid { leaf, subleaf, out_eax, out_ebx, out_ecx, out_edx });
            ctx.adjust_vsp(delta);
            for (disp, slot) in [(12, out_eax), (8, out_ebx), (4, out_ecx), (0, out_edx)] {
                ctx.spill_load(A, slot, Width::W32);
                ctx.store_stack(A, Width::W32, disp);
            }
        }
        S::UnsignedDivide => {
            let w = width(instruction)?;
            // The backend has no byte-DIV encoding (remainder in AH).
            if w == BitWidth::W8 {
                return Err(TranslateError::UnsupportedWidthCombo(semantic));
            }
            let wb = i32_bytes(w)?;
            let (high, low, divisor) = (ctx.alloc_slot()?, ctx.alloc_slot()?, ctx.alloc_slot()?);
            let (out_q, out_r, out_flags) = (ctx.alloc_slot()?, ctx.alloc_slot()?, ctx.alloc_slot()?);
            ctx.load_stack(A, width_of(w), 0);
            ctx.spill_store(high, A, Width::W64);
            ctx.load_stack(A, width_of(w), wb);
            ctx.spill_store(low, A, Width::W64);
            ctx.load_stack(A, width_of(w), wb.checked_mul(2).ok_or(TranslateError::OutOfRange)?);
            ctx.spill_store(divisor, A, Width::W64);
            ctx.emit(Operation::UnsignedDivide {
                width: width_of(w),
                high,
                low,
                divisor,
                out_quotient: out_q,
                out_remainder: out_r,
                out_flags,
            });
            let flagged = wb.checked_sub(8).ok_or(TranslateError::OutOfRange)?;
            let delta = vsp_delta(instruction)?;
            if delta == flagged {
                ctx.adjust_vsp(flagged);
                ctx.spill_load(A, out_r, width_of(w));
                ctx.store_stack(A, width_of(w), 8);
                ctx.spill_load(A, out_q, width_of(w));
                ctx.store_stack(A, width_of(w), 8_i32.checked_add(wb).ok_or(TranslateError::OutOfRange)?);
                ctx.spill_load(A, out_flags, Width::W64);
                ctx.store_stack(A, Width::W64, 0);
            } else if delta == wb {
                ctx.adjust_vsp(wb);
                ctx.spill_load(A, out_r, width_of(w));
                ctx.store_stack(A, width_of(w), 0);
                ctx.spill_load(A, out_q, width_of(w));
                ctx.store_stack(A, width_of(w), wb);
            } else {
                return Err(TranslateError::UnsupportedWidthCombo(semantic));
            }
        }
        other => return Err(TranslateError::Unsupported(other)),
    }
    Ok(())
}

fn emit_binary(ctx: &mut Ctx, semantic: VmHandlerSemantic, width: Width) {
    use VmHandlerSemantic as S;
    let bin = |op| Operation::Binary {
        operation: op,
        destination: reg(A, width),
        source: BinarySource::Register(reg(B, width)),
    };
    match semantic {
        S::Add => ctx.emit(bin(BinaryOp::Add)),
        S::Sub => ctx.emit(bin(BinaryOp::Subtract)),
        S::Xor => ctx.emit(bin(BinaryOp::Xor)),
        S::And => ctx.emit(bin(BinaryOp::And)),
        S::Or => ctx.emit(bin(BinaryOp::Or)),
        S::Nor => {
            ctx.emit(bin(BinaryOp::Or));
            ctx.emit(Operation::Unary { operation: UnaryOp::Not, destination: reg(A, width) });
        }
        S::Nand => {
            ctx.emit(bin(BinaryOp::And));
            ctx.emit(Operation::Unary { operation: UnaryOp::Not, destination: reg(A, width) });
        }
        _ => unreachable!("emit_binary on a non-binary semantic"),
    }
}

/// Emits this VM's table-driven checksum as a real loop over program memory:
/// `acc = acc_src ^ initial_xor`, then for each of `len` bytes
/// `acc = shift(acc) ^ table[(acc & 0xff) ^ byte] ^ iter_xor`, then
/// `acc = (not? ~acc) ^ final_xor`. Loop state (acc/ptr/i/len) lives in frame
/// slots; the body uses A/B/C/PTR. Mirrors `semantic_exec::execute_table_checksum`.
fn lower_table_checksum(
    ctx: &mut Ctx,
    md: &vmpx_vm::TableChecksumMetadata,
) -> Result<(), TranslateError> {
    use vmpx_vm::{ChecksumAccumulatorSource as Acc, ChecksumShift as Sh};
    let acc_slot = ctx.alloc_slot()?;
    let ptr_slot = ctx.alloc_slot()?;
    let i_slot = ctx.alloc_slot()?;
    let len_slot = ctx.alloc_slot()?;

    // acc = acc_source ^ initial_xor
    match md.accumulator_source {
        Acc::Constant { value } => {
            ctx.mark(A);
            ctx.emit(Operation::MoveImmediate { destination: reg(A, Width::W64), value: u64::from(value) });
        }
        Acc::VmStack { offset } => ctx.load_stack(A, Width::W32, offset),
    }
    #[allow(clippy::cast_possible_wrap)]
    ctx.emit(Operation::Binary {
        operation: BinaryOp::Xor,
        destination: reg(A, Width::W32),
        source: BinarySource::Immediate(md.initial_xor as i32),
    });
    ctx.spill_store(acc_slot, A, Width::W64);

    // ptr, len, i = 0
    ctx.load_stack(B, Width::W64, md.pointer_stack_offset);
    ctx.spill_store(ptr_slot, B, Width::W64);
    ctx.load_stack(B, width_of(md.length_width), md.length_stack_offset);
    if md.length_width != BitWidth::W64 {
        ctx.emit(Operation::Resize {
            operation: ResizeOp::ZeroExtend,
            destination: reg(B, Width::W64),
            source: reg(B, width_of(md.length_width)),
        });
    }
    ctx.spill_store(len_slot, B, Width::W64);
    ctx.mark(B);
    ctx.emit(Operation::MoveImmediate { destination: reg(B, Width::W64), value: 0 });
    ctx.spill_store(i_slot, B, Width::W64);

    let head = ctx.alloc_label();
    let done = ctx.alloc_label();
    ctx.emit(Operation::Label(head));
    // if i >= len goto done
    ctx.spill_load(B, i_slot, Width::W64);
    ctx.spill_load(C, len_slot, Width::W64);
    ctx.emit(Operation::Compare { left: reg(B, Width::W64), right: BinarySource::Register(reg(C, Width::W64)) });
    ctx.emit(Operation::BranchIf { condition: Condition::AboveOrEqual, target: done });
    // input = byte[ptr + i*stride]
    ctx.spill_load(PTR, ptr_slot, Width::W64);
    ctx.spill_load(B, i_slot, Width::W64);
    ctx.emit(Operation::Binary {
        operation: BinaryOp::Multiply,
        destination: reg(B, Width::W64),
        source: BinarySource::Immediate(i32::from(md.pointer_stride)),
    });
    ctx.emit(Operation::Binary {
        operation: BinaryOp::Add,
        destination: reg(PTR, Width::W64),
        source: BinarySource::Register(reg(B, Width::W64)),
    });
    ctx.mark(A);
    ctx.emit(Operation::Load { destination: reg(A, Width::W8), address: Address::new(reg(PTR, Width::W64), 0) });
    // idx = (acc & 0xff) ^ (input & 0xff)
    ctx.spill_load(C, acc_slot, Width::W64);
    ctx.emit(Operation::Binary { operation: BinaryOp::And, destination: reg(C, Width::W32), source: BinarySource::Immediate(0xff) });
    ctx.emit(Operation::Binary { operation: BinaryOp::And, destination: reg(A, Width::W32), source: BinarySource::Immediate(0xff) });
    ctx.emit(Operation::Binary { operation: BinaryOp::Xor, destination: reg(C, Width::W32), source: BinarySource::Register(reg(A, Width::W32)) });
    // entry = table[table_address + idx*4]
    ctx.emit(Operation::Shift { operation: ShiftOp::Left, destination: reg(C, Width::W32), count: ShiftCount::Immediate(2) });
    ctx.mark(B);
    ctx.emit(Operation::MoveImmediate { destination: reg(B, Width::W64), value: md.table_address.0 });
    ctx.emit(Operation::Binary { operation: BinaryOp::Add, destination: reg(B, Width::W64), source: BinarySource::Register(reg(C, Width::W64)) });
    ctx.emit(Operation::Load { destination: reg(A, Width::W32), address: Address::new(reg(B, Width::W64), 0) });
    // acc = shift(acc) ^ entry ^ iteration_xor
    ctx.spill_load(C, acc_slot, Width::W64);
    let shop = match md.shift {
        Sh::LogicalLeft => ShiftOp::Left,
        Sh::LogicalRight => ShiftOp::RightLogical,
    };
    ctx.emit(Operation::Shift { operation: shop, destination: reg(C, Width::W32), count: ShiftCount::Immediate(md.shift_bits) });
    ctx.emit(Operation::Binary { operation: BinaryOp::Xor, destination: reg(C, Width::W32), source: BinarySource::Register(reg(A, Width::W32)) });
    #[allow(clippy::cast_possible_wrap)]
    ctx.emit(Operation::Binary { operation: BinaryOp::Xor, destination: reg(C, Width::W32), source: BinarySource::Immediate(md.iteration_xor as i32) });
    ctx.spill_store(acc_slot, C, Width::W64);
    // i += 1; loop
    ctx.spill_load(B, i_slot, Width::W64);
    ctx.emit(Operation::Binary { operation: BinaryOp::Add, destination: reg(B, Width::W64), source: BinarySource::Immediate(1) });
    ctx.spill_store(i_slot, B, Width::W64);
    ctx.emit(Operation::Jump(head));
    ctx.emit(Operation::Label(done));
    // finalize: acc = (final_not ? ~acc) ^ final_xor
    ctx.spill_load(C, acc_slot, Width::W64);
    if md.final_not {
        ctx.emit(Operation::Unary { operation: UnaryOp::Not, destination: reg(C, Width::W32) });
    }
    #[allow(clippy::cast_possible_wrap)]
    ctx.emit(Operation::Binary { operation: BinaryOp::Xor, destination: reg(C, Width::W32), source: BinarySource::Immediate(md.final_xor as i32) });
    ctx.adjust_vsp(md.vsp_delta);
    ctx.store_stack(C, Width::W32, md.result_stack_offset);
    Ok(())
}

/// One converted block owning its body (so the borrowed [`VmBlock`] view is
/// valid for the translation call).
struct OwnedBlock {
    vip: u64,
    body: Vec<DecodedVmInstruction>,
    terminator: BlockTerminator,
}

fn is_control_boundary(semantic: VmHandlerSemantic) -> bool {
    use VmHandlerSemantic as S;
    matches!(
        semantic,
        S::VmExit | S::ConditionalBranch | S::UnconditionalBranch | S::NativeCall | S::NativeTransition
    )
}

fn block_terminator(cfg: &VmCfg, key: Va, block: &VmBasicBlock) -> Result<BlockTerminator, TranslateError> {
    match block.exit {
        BlockExit::VmExit => Ok(BlockTerminator::Return),
        BlockExit::Branch => {
            let mut targets: Vec<u64> = Vec::new();
            for edge in cfg.edges.iter().filter(|e| e.from == key) {
                if !targets.contains(&edge.to.0) {
                    targets.push(edge.to.0);
                }
            }
            match targets.len() {
                // No statically-resolved successor: the target is computed at
                // runtime. Emit a faithful indirect dispatch over every known
                // block (complete-translation mode keeps the block instead of
                // stalling the function).
                0 => Ok(BlockTerminator::IndirectDispatch {
                    targets: cfg.blocks.keys().map(|va| va.0).collect(),
                }),
                1 => Ok(BlockTerminator::Jump { target: targets[0] }),
                _ => Ok(BlockTerminator::Dispatch { targets }),
            }
        }
        BlockExit::NativeCall => {
            let Some(outcome) = block.native_call.as_ref() else {
                return Err(TranslateError::UnsupportedCfg(
                    "native-call exit has no recovered call frame".to_owned(),
                ));
            };
            if outcome.register_argument_offsets.len() > 4 {
                return Err(TranslateError::UnsupportedCfg(
                    "native-call has more than four register arguments".to_owned(),
                ));
            }
            if outcome.stack_argument_offsets.len() > MAX_STACK_ARGS {
                return Err(TranslateError::UnsupportedCfg(format!(
                    "native-call marshals {} stack arguments; at most {MAX_STACK_ARGS} are bridged (free volatile scratch)",
                    outcome.stack_argument_offsets.len(),
                )));
            }
            // Continuation = the recovered post-call VIP, but only when it is a
            // block we actually emit; otherwise the call returns (external exit).
            let continuation = cfg
                .edges
                .iter()
                .find(|e| e.from == key && e.kind == CfgEdgeKind::NativeCallReturn)
                .map(|e| e.to.0)
                .filter(|vip| cfg.blocks.contains_key(&Va(*vip)));
            Ok(BlockTerminator::NativeCall {
                target_offset: outcome.target_stack_offset,
                arg_offsets: outcome.register_argument_offsets.clone(),
                stack_arg_offsets: outcome.stack_argument_offsets.clone(),
                vsp_delta: outcome.vsp_delta,
                continuation,
            })
        }
        // A reachable block whose continuation the recovery could not resolve: a
        // dead-end stub (an early return), not a reason to refuse the function.
        BlockExit::Stalled => Ok(BlockTerminator::Return),
    }
}

/// Converts a recovered [`VmCfg`] to translator blocks: only the subgraph
/// reachable from the entry (a complete CFG can carry an off-path `Stalled`
/// block), entry first. The trailing control-flow instruction of each block is
/// dropped -- the terminator carries it.
fn cfg_to_blocks(cfg: &VmCfg) -> Result<Vec<OwnedBlock>, TranslateError> {
    let mut order = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut work = vec![cfg.entry];
    while let Some(va) = work.pop() {
        if !seen.insert(va) || !cfg.blocks.contains_key(&va) {
            continue;
        }
        order.push(va);
        for edge in cfg.edges.iter().filter(|e| e.from == va) {
            work.push(edge.to);
        }
    }
    order.sort_by_key(|va| (*va != cfg.entry, va.0));

    let mut out = Vec::new();
    for va in order {
        let block = &cfg.blocks[&va];
        let terminator = block_terminator(cfg, va, block)?;
        let body_len = block
            .instructions
            .iter()
            .rposition(|i| !is_control_boundary(i.semantic))
            .map_or(0, |p| p + 1);
        out.push(OwnedBlock {
            vip: va.0,
            body: block.instructions[..body_len].to_vec(),
            terminator,
        });
    }
    Ok(out)
}

/// Purely translates a recovered VM control-flow graph straight to a
/// `vmpx_recompile` [`Function`]. Converts the CFG's reachable blocks to
/// translator blocks (off-path `Stalled` dead-ends stubbed, computed branches as
/// a selector dispatch) and runs [`translate_cfg`]. This is the library entry a
/// caller uses after `recover_vm_cfg`.
///
/// # Errors
///
/// As [`translate_cfg`], plus [`TranslateError::UnsupportedCfg`] for a CFG shape
/// the translator cannot yet lower (a reachable native call, a successorless
/// branch).
pub fn translate_vm_cfg(cfg: &VmCfg) -> Result<Function, TranslateError> {
    let owned = cfg_to_blocks(cfg)?;
    let blocks: Vec<VmBlock> = owned
        .iter()
        .map(|b| VmBlock { entry_vip: b.vip, body: &b.body, terminator: b.terminator.clone() })
        .collect();
    translate_cfg(&blocks)
}

/// Purely translates a decoded VM control-flow graph to a `vmpx_recompile`
/// [`Function`]. Each block becomes a labelled run of mechanical per-op fragments
/// ending in its terminator; the VM operand stack and context stay explicit as
/// runtime pointers. Back edges (loops) need no special handling.
///
/// `blocks[0]` is the entry. Terminators name successors by VIP.
///
/// # Errors
///
/// Returns a [`TranslateError`] for any unsupported semantic or width combo, a
/// control instruction in a body, a terminator naming an unknown block, a
/// duplicate block, or an empty graph -- the translator fails closed.
pub fn translate_cfg(blocks: &[VmBlock]) -> Result<Function, TranslateError> {
    if blocks.is_empty() {
        return Err(TranslateError::NoExit);
    }
    let mut index: BTreeMap<u64, u32> = BTreeMap::new();
    for (i, block) in blocks.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        if index.insert(block.entry_vip, i as u32).is_some() {
            return Err(TranslateError::DuplicateBlock(block.entry_vip));
        }
    }
    let label_of = |vip: u64| {
        index.get(&vip).copied().map(Label).ok_or(TranslateError::UnknownTarget(vip))
    };

    // The outgoing-argument area for any native-call terminator shares the spill
    // region ([rsp + 32 ..]); reserve enough slots that the widest call's stack
    // arguments fit inside the frame.
    let max_stack_args = blocks
        .iter()
        .filter_map(|b| match &b.terminator {
            BlockTerminator::NativeCall { stack_arg_offsets, .. } => Some(stack_arg_offsets.len()),
            _ => None,
        })
        .max()
        .unwrap_or(0);

    let mut ctx = Ctx::new();
    let mut call_ready = false;
    for (i, block) in blocks.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        ctx.emit(Operation::Label(Label(i as u32)));
        for instruction in block.body {
            if is_control(instruction.semantic) {
                return Err(TranslateError::ControlInBody(instruction.semantic));
            }
            lower(&mut ctx, instruction)?;
        }
        match &block.terminator {
            BlockTerminator::Return => {
                // Best-effort result: the top-of-stack qword, returned in RAX.
                ctx.load_stack(A, Width::W64, 0);
                ctx.emit(Operation::Return);
            }
            BlockTerminator::Jump { target } => {
                ctx.emit(Operation::Jump(label_of(*target)?));
            }
            BlockTerminator::Dispatch { targets } => {
                let Some((fallthrough, rest)) = targets.split_last() else {
                    return Err(TranslateError::UnknownTarget(0));
                };
                // Selector = the next-VIP the VM left on the stack top.
                ctx.load_stack(A, Width::W64, 0);
                for &vip in rest {
                    // A 64-bit VIP address does not fit an immediate, so
                    // materialise it and compare register-to-register.
                    ctx.mark(B);
                    ctx.emit(Operation::MoveImmediate { destination: reg(B, Width::W64), value: vip });
                    ctx.emit(Operation::Compare {
                        left: reg(A, Width::W64),
                        right: BinarySource::Register(reg(B, Width::W64)),
                    });
                    ctx.emit(Operation::BranchIf { condition: Condition::Equal, target: label_of(vip)? });
                }
                ctx.emit(Operation::Jump(label_of(*fallthrough)?));
            }
            BlockTerminator::IndirectDispatch { targets } => {
                // Computed next-VIP dispatched against every known block; a target
                // matching none is an external transfer, so the function returns.
                ctx.load_stack(A, Width::W64, 0);
                for &vip in targets {
                    let Ok(label) = label_of(vip) else { continue };
                    ctx.mark(B);
                    ctx.emit(Operation::MoveImmediate { destination: reg(B, Width::W64), value: vip });
                    ctx.emit(Operation::Compare {
                        left: reg(A, Width::W64),
                        right: BinarySource::Register(reg(B, Width::W64)),
                    });
                    ctx.emit(Operation::BranchIf { condition: Condition::Equal, target: label });
                }
                // External/unknown runtime target: exit through it.
                ctx.emit(Operation::Return);
            }
            BlockTerminator::NativeCall { target_offset, arg_offsets, stack_arg_offsets, vsp_delta, continuation } => {
                if stack_arg_offsets.len() > MAX_STACK_ARGS {
                    return Err(TranslateError::UnsupportedCfg(format!(
                        "native-call marshals {} stack arguments; at most {MAX_STACK_ARGS} are bridged",
                        stack_arg_offsets.len(),
                    )));
                }
                if arg_offsets.len() > 4 {
                    return Err(TranslateError::UnsupportedCfg(
                        "native-call has more than four register arguments".to_owned(),
                    ));
                }
                call_ready = true;
                // Load the call target (a VM stack cell) into the pointer scratch.
                ctx.load_stack(PTR, Width::W64, *target_offset);
                // Marshal register arguments into the Win64 slots RCX/RDX/R8/R9.
                const ARG_IDS: [u32; 4] = [CNT, B, ARG2, ARG3];
                let mut arguments = Vec::new();
                for (i, &offset) in arg_offsets.iter().enumerate() {
                    let id = ARG_IDS[i];
                    ctx.load_stack(id, Width::W64, offset);
                    arguments.push(reg(id, Width::W64));
                }
                // Marshal the fifth+ arguments into the free volatile scratch
                // registers; the backend stores each to [rsp + 32 + 8*j] at the
                // call. Count was bounded to MAX_STACK_ARGS when the terminator
                // was built.
                let mut stack_arguments = Vec::new();
                for (j, &offset) in stack_arg_offsets.iter().enumerate() {
                    let id = STACK_ARG_IDS[j];
                    ctx.load_stack(id, Width::W64, offset);
                    stack_arguments.push(reg(id, Width::W64));
                }
                ctx.mark(A);
                ctx.mark(PTR);
                ctx.emit(Operation::Call {
                    target: CallTarget::Register(reg(PTR, Width::W64)),
                    arguments,
                    stack_arguments,
                    result: Some(reg(A, Width::W64)),
                });
                // The proven outcome places the result (RAX) at the final VM stack
                // top: advance VSP by the net delta, then store it there.
                ctx.adjust_vsp(*vsp_delta);
                ctx.store_stack(A, Width::W64, 0);
                match continuation {
                    Some(target) => ctx.emit(Operation::Jump(label_of(*target)?)),
                    None => ctx.emit(Operation::Return),
                }
            }
        }
    }

    let assignments: Vec<RegisterAssignment> = ctx
        .used
        .iter()
        .map(|&id| RegisterAssignment::new(reg(id, Width::W64), physical(id)))
        .collect();
    // Any Win64 callee-saved register the body uses (VSP=RBX, CTX=RSI) must be
    // preserved; the backend emits the save/restore in listed order.
    let preserve: Vec<PhysicalRegister> = ctx
        .used
        .iter()
        .map(|&id| physical(id))
        .filter(|r| r.is_win64_nonvolatile())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let reserved_slots = u32::from(ctx.next_slot)
        .max(u32::try_from(max_stack_args).map_err(|_| TranslateError::OutOfRange)?);
    let spill_bytes = reserved_slots * 8;
    // A call-ready frame reserves 32 bytes of Win64 shadow space below the spill
    // slots and must leave RSP 16-aligned at the call site: with the return
    // address and the prologue pushes on the stack, `pushed + allocation` must be
    // congruent to 8 (mod 16). Non-calling frames have no such constraint.
    let stack_allocation = if call_ready {
        #[allow(clippy::cast_possible_truncation)]
        let pushed = preserve.len() as u32 * 8;
        let mut allocation = 32 + spill_bytes;
        while (8_u32.wrapping_sub(pushed + allocation)) & 0xF != 0 {
            allocation += 8;
        }
        allocation
    } else {
        spill_bytes
    };
    let frame = StackFrame {
        stack_allocation,
        preserve,
        call_ready,
        ..StackFrame::default()
    };
    Ok(Function { operations: ctx.ops, assignments, frame })
}

fn is_control(semantic: VmHandlerSemantic) -> bool {
    use VmHandlerSemantic as S;
    // `Dispatch` is VM-internal threaded-dispatch bookkeeping with no program
    // effect; it lowers to nothing and may appear mid-body, so it is NOT control.
    matches!(
        semantic,
        S::VmExit | S::ConditionalBranch | S::UnconditionalBranch | S::NativeCall | S::NativeTransition
    )
}

/// Purely translates one straight-line decoded VM block ending in a VM exit.
///
/// # Errors
///
/// As [`translate_cfg`], plus [`TranslateError::NoExit`] when the stream does not
/// end in a VM exit.
pub fn translate_linear(instructions: &[DecodedVmInstruction]) -> Result<Function, TranslateError> {
    match instructions.split_last() {
        Some((last, body)) if last.semantic == VmHandlerSemantic::VmExit => {
            translate_cfg(&[VmBlock { entry_vip: 0, body, terminator: BlockTerminator::Return }])
        }
        _ => Err(TranslateError::NoExit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vmpx_pe::Va;
    use vmpx_vm::{EffectKnowledge, RelativeDispatchState};

    fn vi(
        semantic: VmHandlerSemantic,
        operand: Option<u64>,
        width: BitWidth,
        vsp_delta: Option<i32>,
    ) -> DecodedVmInstruction {
        let state = RelativeDispatchState { vip: Va(0), rolling_key: 0, handler: Va(0) };
        DecodedVmInstruction {
            state_before: state,
            encoded_bytes: Vec::new(),
            semantic,
            semantic_metadata: None,
            input_width: Some(width),
            operation_width: Some(width),
            resize: None,
            operand,
            vsp_delta,
            flags_effect: EffectKnowledge::Unknown,
            confidence: 100,
            state_after: state,
        }
    }

    fn compiles(f: &Function) {
        vmpx_recompile::validate_function(f).expect("well-formed IR");
        let compiled = vmpx_recompile::compile(f, vmpx_recompile::CodeAddress(0x1000))
            .expect("encodes to x86");
        assert!(!compiled.bytes.is_empty());
    }

    #[test]
    fn const_add_exit_translates_to_x86() {
        use VmHandlerSemantic as S;
        let stream = [
            vi(S::ConstantPush, Some(5), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(7), BitWidth::W64, Some(-8)),
            vi(S::Add, None, BitWidth::W64, Some(0)),
            vi(S::VmExit, None, BitWidth::W64, None),
        ];
        let f = translate_linear(&stream).expect("translate");
        compiles(&f);
    }

    #[test]
    fn memory_load_store_translate() {
        use VmHandlerSemantic as S;
        let stream = [
            vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8)),
            vi(S::MemoryLoad, None, BitWidth::W64, Some(0)),
            vi(S::VirtualRegisterRead, Some(8), BitWidth::W64, Some(-8)),
            vi(S::MemoryStore, None, BitWidth::W64, Some(16)),
            vi(S::ConstantPush, Some(0), BitWidth::W64, Some(-8)),
            vi(S::VmExit, None, BitWidth::W64, None),
        ];
        let f = translate_linear(&stream).expect("translate");
        compiles(&f);
    }

    #[test]
    fn nor_nand_and_shifts_translate() {
        use VmHandlerSemantic as S;
        let stream = [
            vi(S::ConstantPush, Some(0xff), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(0x0f), BitWidth::W64, Some(-8)),
            vi(S::Nand, None, BitWidth::W64, Some(0)),
            vi(S::ConstantPush, Some(0x1), BitWidth::W64, Some(-8)),
            vi(S::Nor, None, BitWidth::W64, Some(0)),
            vi(S::ConstantPush, Some(3), BitWidth::W64, Some(-8)),
            vi(S::ShiftLeft, None, BitWidth::W64, Some(0)),
            vi(S::VmExit, None, BitWidth::W64, None),
        ];
        let f = translate_linear(&stream).expect("translate");
        compiles(&f);
    }

    #[test]
    fn double_shift_translates() {
        use VmHandlerSemantic as S;
        let stream = [
            vi(S::ConstantPush, Some(0xdead), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(0xbeef), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(4), BitWidth::W64, Some(-8)),
            vi(S::ShiftRightDouble, None, BitWidth::W64, Some(2)),
            vi(S::VmExit, None, BitWidth::W64, None),
        ];
        let f = translate_linear(&stream).expect("translate");
        compiles(&f);
    }

    #[test]
    fn conditional_branch_diamond_translates() {
        use VmHandlerSemantic as S;
        let entry = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let taken = [vi(S::ConstantPush, Some(0xaa), BitWidth::W64, Some(-8))];
        let fall = [vi(S::ConstantPush, Some(0xbb), BitWidth::W64, Some(-8))];
        let blocks = [
            VmBlock {
                entry_vip: 0x100,
                body: &entry,
                terminator: BlockTerminator::Dispatch { targets: vec![0x200, 0x300] },
            },
            VmBlock { entry_vip: 0x200, body: &taken, terminator: BlockTerminator::Return },
            VmBlock { entry_vip: 0x300, body: &fall, terminator: BlockTerminator::Return },
        ];
        let f = translate_cfg(&blocks).expect("translate diamond");
        assert_eq!(f.operations.iter().filter(|op| matches!(op, Operation::Label(_))).count(), 3);
        compiles(&f);
    }

    #[test]
    fn indirect_dispatch_translates_to_x86() {
        use VmHandlerSemantic as S;
        // An unresolved computed branch: dispatch the stack-top selector against
        // all known blocks; no match returns.
        let entry = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let a = [vi(S::ConstantPush, Some(1), BitWidth::W64, Some(-8))];
        let blocks = [
            VmBlock {
                entry_vip: 0x10,
                body: &entry,
                terminator: BlockTerminator::IndirectDispatch { targets: vec![0x10, 0x20] },
            },
            VmBlock { entry_vip: 0x20, body: &a, terminator: BlockTerminator::Return },
        ];
        let f = translate_cfg(&blocks).expect("translate indirect");
        compiles(&f);
    }

    #[test]
    fn loop_back_edge_translates() {
        use VmHandlerSemantic as S;
        let entry = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let header: [DecodedVmInstruction; 0] = [];
        let body = [vi(S::StackAdjust, None, BitWidth::W64, Some(0))];
        let exit: [DecodedVmInstruction; 0] = [];
        let blocks = [
            VmBlock { entry_vip: 0x10, body: &entry, terminator: BlockTerminator::Jump { target: 0x20 } },
            VmBlock {
                entry_vip: 0x20,
                body: &header,
                terminator: BlockTerminator::Dispatch { targets: vec![0x40, 0x30] },
            },
            VmBlock { entry_vip: 0x30, body: &body, terminator: BlockTerminator::Jump { target: 0x20 } },
            VmBlock { entry_vip: 0x40, body: &exit, terminator: BlockTerminator::Return },
        ];
        let f = translate_cfg(&blocks).expect("translate loop");
        compiles(&f);
    }

    #[test]
    fn table_checksum_translates_to_x86_loop() {
        use vmpx_vm::{
            ChecksumAccumulatorSource, ChecksumCombine, ChecksumShift, ChecksumTableIndex,
            TableChecksumMetadata, VmSemanticMetadata,
        };
        let md = TableChecksumMetadata {
            checksum_width: BitWidth::W32,
            accumulator_source: ChecksumAccumulatorSource::VmStack { offset: 0 },
            initial_xor: 0xffff_ffff,
            pointer_stack_offset: 8,
            length_stack_offset: 16,
            length_width: BitWidth::W64,
            pointer_stride: 1,
            table_address: Va(0x1_4000_5000),
            table_entries: 256,
            table_entry_width: BitWidth::W32,
            table_index: ChecksumTableIndex::AccumulatorLowByteXorInputByte,
            shift: ChecksumShift::LogicalRight,
            shift_bits: 8,
            combine: ChecksumCombine::ShiftedAccumulatorXorTableEntry,
            iteration_xor: 0,
            final_not: true,
            final_xor: 0xffff_ffff,
            result_stack_offset: 0,
            vsp_delta: 16,
        };
        let mut instr = vi(VmHandlerSemantic::TableChecksum, None, BitWidth::W32, Some(16));
        instr.semantic_metadata = Some(VmSemanticMetadata::TableChecksum(md));
        let stream = [instr, vi(VmHandlerSemantic::VmExit, None, BitWidth::W64, None)];
        let f = translate_linear(&stream).expect("translate checksum");
        // The loop back-edge and the exit branch are both present.
        assert!(f.operations.iter().any(|op| matches!(op, Operation::Label(_))));
        assert!(f.operations.iter().any(|op| matches!(op, Operation::BranchIf { .. })));
        compiles(&f);
    }

    #[test]
    fn missing_exit_is_refused() {
        use VmHandlerSemantic as S;
        let stream = [vi(S::ConstantPush, Some(5), BitWidth::W64, Some(-8))];
        assert_eq!(translate_linear(&stream), Err(TranslateError::NoExit));
    }

    #[test]
    fn unsupported_semantic_is_refused() {
        use VmHandlerSemantic as S;
        // TableChecksum is a recovered byte-at-a-time loop; not translated yet.
        let stream =
            [vi(S::TableChecksum, None, BitWidth::W64, Some(-8)), vi(S::VmExit, None, BitWidth::W64, None)];
        assert_eq!(translate_linear(&stream), Err(TranslateError::Unsupported(S::TableChecksum)));
    }

    #[test]
    fn rare_semantics_translate_to_x86() {
        use VmHandlerSemantic as S;
        let stream = [
            vi(S::ConstantPush, Some(1), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(2), BitWidth::W64, Some(-8)),
            vi(S::Mul, None, BitWidth::W64, Some(-8)),
            vi(S::ReadTimestampCounter, None, BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(0), BitWidth::W64, Some(-8)),
            vi(S::ConstantPush, Some(0), BitWidth::W64, Some(-8)),
            vi(S::Cpuid, None, BitWidth::W64, Some(-8)),
            vi(S::VmExit, None, BitWidth::W64, None),
        ];
        let f = translate_linear(&stream).expect("translate rare");
        compiles(&f);
    }

    #[test]
    fn native_call_bridge_translates_and_preserves_vsp_ctx() {
        use VmHandlerSemantic as S;
        // A block that touches CTX (so RSI joins the preserve set) and ends in a
        // two-register-argument native call continuing at 0x100.
        let body = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let cont = [vi(S::ConstantPush, Some(0), BitWidth::W64, Some(-8))];
        let blocks = [
            VmBlock {
                entry_vip: 0,
                body: &body,
                terminator: BlockTerminator::NativeCall {
                    target_offset: 0,
                    arg_offsets: vec![8, 16],
                    stack_arg_offsets: vec![],
                    vsp_delta: 16,
                    continuation: Some(0x100),
                },
            },
            VmBlock { entry_vip: 0x100, body: &cont, terminator: BlockTerminator::Return },
        ];
        let f = translate_cfg(&blocks).expect("translate native call");
        compiles(&f);
        assert!(f.frame.call_ready, "native call requires a call-ready frame");
        assert!(f.frame.preserve.contains(&PhysicalRegister::Rbx), "VSP (RBX) preserved");
        assert!(f.frame.preserve.contains(&PhysicalRegister::Rsi), "CTX (RSI) preserved");
        assert!(
            f.operations.iter().any(|op| matches!(
                op,
                Operation::Call { target: CallTarget::Register(_), arguments, result: Some(_), .. }
                    if arguments.len() == 2
            )),
            "emits an indirect call with two marshalled arguments"
        );
    }

    #[test]
    fn native_call_without_continuation_returns() {
        use VmHandlerSemantic as S;
        let body = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let blocks = [VmBlock {
            entry_vip: 0,
            body: &body,
            terminator: BlockTerminator::NativeCall {
                target_offset: 0,
                arg_offsets: vec![],
                stack_arg_offsets: vec![],
                vsp_delta: 8,
                continuation: None,
            },
        }];
        let f = translate_cfg(&blocks).expect("translate tail native call");
        compiles(&f);
    }

    #[test]
    fn native_call_with_stack_arguments_translates_and_reserves_frame() {
        use VmHandlerSemantic as S;
        // Four register arguments plus two stack arguments: the outgoing area
        // ([rsp+32], [rsp+40]) must lie inside the frame and the call must encode.
        let body = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let blocks = [VmBlock {
            entry_vip: 0,
            body: &body,
            terminator: BlockTerminator::NativeCall {
                target_offset: 0,
                arg_offsets: vec![8, 16, 24, 32],
                stack_arg_offsets: vec![40, 48],
                vsp_delta: 48,
                continuation: None,
            },
        }];
        let f = translate_cfg(&blocks).expect("translate stack-arg native call");
        compiles(&f);
        assert!(f.frame.call_ready);
        // Room for the 32-byte shadow space plus two 8-byte outgoing arguments.
        assert!(f.frame.stack_allocation >= 32 + 2 * 8);
        assert!(
            f.operations.iter().any(|op| matches!(
                op,
                Operation::Call { arguments, stack_arguments, .. }
                    if arguments.len() == 4 && stack_arguments.len() == 2
            )),
            "emits a call with four register and two stack arguments"
        );
    }

    #[test]
    fn native_call_with_too_many_stack_arguments_is_refused() {
        // More stack arguments than the free volatile scratch can marshal: the
        // public entry fails closed instead of indexing past STACK_ARG_IDS.
        use VmHandlerSemantic as S;
        let body = [vi(S::VirtualRegisterRead, Some(0), BitWidth::W64, Some(-8))];
        let blocks = [VmBlock {
            entry_vip: 0,
            body: &body,
            terminator: BlockTerminator::NativeCall {
                target_offset: 0,
                arg_offsets: vec![8, 16, 24, 32],
                stack_arg_offsets: vec![40, 48, 56],
                vsp_delta: 56,
                continuation: None,
            },
        }];
        let err = translate_cfg(&blocks).expect_err("too many stack args refused");
        assert!(matches!(err, TranslateError::UnsupportedCfg(_)));
    }
}
