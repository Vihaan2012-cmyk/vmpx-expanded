use crate::abi::{RegisterAssignment, StackFrame};

/// Width of one operation's view of a lowered virtual-register family.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Width {
    W8,
    W16,
    W32,
    W64,
}

impl Width {
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::W8 => 8,
            Self::W16 => 16,
            Self::W32 => 32,
            Self::W64 => 64,
        }
    }
}

/// A register in lowered IR, before physical register assignment.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VirtualRegister {
    /// Storage identity. Registers with the same ID are width-specific views
    /// of the same allocated physical register.
    pub id: u32,
    pub width: Width,
}

impl VirtualRegister {
    #[must_use]
    pub const fn new(id: u32, width: Width) -> Self {
        Self { id, width }
    }

    #[must_use]
    pub const fn qword(id: u32) -> Self {
        Self::new(id, Width::W64)
    }
}

/// Symbolic branch destination within one function.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Label(pub u32);

/// One eight-byte slot in the function's private stack frame.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SpillSlot(pub u16);

/// Absolute native address used only while resolving placement-dependent
/// relative call encodings.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NativeAddress(pub u64);

/// Native integer-call destination. Import calls name the address of the IAT
/// slot, not the function pointer currently stored in that slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CallTarget {
    Direct(NativeAddress),
    ImportAddressTable(NativeAddress),
    Register(VirtualRegister),
}

/// Allocatable general-purpose AMD64 registers. `RSP` is intentionally absent.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PhysicalRegister {
    Rax,
    Rcx,
    Rdx,
    Rbx,
    Rbp,
    Rsi,
    Rdi,
    R8,
    R9,
    R10,
    R11,
    R12,
    R13,
    R14,
    R15,
}

impl PhysicalRegister {
    #[must_use]
    pub const fn is_win64_nonvolatile(self) -> bool {
        matches!(
            self,
            Self::Rbx
                | Self::Rbp
                | Self::Rsi
                | Self::Rdi
                | Self::R12
                | Self::R13
                | Self::R14
                | Self::R15
        )
    }
}

/// Qword memory operand `[base + displacement]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Address {
    pub base: VirtualRegister,
    pub displacement: i32,
}

impl Address {
    #[must_use]
    pub const fn new(base: VirtualRegister, displacement: i32) -> Self {
        Self { base, displacement }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Xor,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnaryOp {
    Not,
    Negate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShiftOp {
    Left,
    RightLogical,
    RightArithmetic,
    RotateLeft,
    RotateRight,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DoubleShiftDirection {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShiftCount {
    Immediate(u8),
    Register(VirtualRegister),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResizeOp {
    Truncate,
    ZeroExtend,
    SignExtend,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinarySource {
    Register(VirtualRegister),
    Immediate(i32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Condition {
    Equal,
    NotEqual,
    Below,
    BelowOrEqual,
    Above,
    AboveOrEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Overflow,
    NotOverflow,
    Sign,
    NotSign,
    Parity,
    NotParity,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Operation {
    Label(Label),
    MoveImmediate {
        destination: VirtualRegister,
        value: u64,
    },
    Move {
        destination: VirtualRegister,
        source: VirtualRegister,
    },
    Binary {
        operation: BinaryOp,
        destination: VirtualRegister,
        source: BinarySource,
    },
    Unary {
        operation: UnaryOp,
        destination: VirtualRegister,
    },
    Shift {
        operation: ShiftOp,
        destination: VirtualRegister,
        count: ShiftCount,
    },
    Resize {
        operation: ResizeOp,
        destination: VirtualRegister,
        source: VirtualRegister,
    },
    Load {
        destination: VirtualRegister,
        address: Address,
    },
    Store {
        address: Address,
        source: VirtualRegister,
    },
    SpillLoad {
        destination: VirtualRegister,
        slot: SpillSlot,
    },
    SpillStore {
        slot: SpillSlot,
        source: VirtualRegister,
    },
    /// Win64 integer call. `arguments` are the at-most-four register arguments,
    /// already materialised in RCX/RDX/R8/R9 (listed for liveness only; the
    /// backend emits no marshalling for them). `stack_arguments` are the fifth
    /// and later Win64 arguments: the backend stores each to the outgoing-
    /// argument area `[rsp + 32 + 8*j]` immediately before the `call`, so they
    /// must be live registers at the call site. The result, when present, is the
    /// value returned in RAX.
    Call {
        target: CallTarget,
        arguments: Vec<VirtualRegister>,
        stack_arguments: Vec<VirtualRegister>,
        result: Option<VirtualRegister>,
    },
    Compare {
        left: VirtualRegister,
        right: BinarySource,
    },
    Jump(Label),
    /// Tail transfer to an absolute native address. The current frame must
    /// already be torn down; nothing is pushed, so this is a real `jmp`.
    JumpToAddress(NativeAddress),
    BranchIf {
        condition: Condition,
        target: Label,
    },
    Return,
    /// Materialises `rflags` from `value` without disturbing the stack. Used to
    /// hand a caller the exact condition state a virtualized routine produced.
    RestoreFlags {
        value: VirtualRegister,
    },
    /// Releases the frame, then discards `bytes` further stack bytes and returns
    /// through the qword now at the stack pointer. This is a return that unwinds
    /// extra caller-owned stack, as a virtualized epilogue does.
    ReturnPopping {
        bytes: u32,
    },
    /// Releases the frame except its top `bytes` bytes, which the body staged as
    /// the continuation's stack, then returns through the qword now at the stack
    /// pointer. The adjustment is a `lea`, so flags are untouched. The retained
    /// bytes must lie within the frame.
    ReturnRetaining {
        bytes: u32,
    },
    /// Loads the stack pointer the function was entered with (its return-address
    /// slot), undoing the prologue's pushes and allocation.
    EntryStackPointer {
        destination: VirtualRegister,
    },
    /// Reads `rflags` into a qword register without disturbing the stack.
    ReadFlags {
        destination: VirtualRegister,
    },
    /// `SHLD`/`SHRD destination, source, count` at 16, 32 or 64 bits. A register
    /// count must be the byte view of `RCX`.
    DoubleShift {
        direction: DoubleShiftDirection,
        destination: VirtualRegister,
        source: VirtualRegister,
        count: ShiftCount,
    },
    /// `mov destination, gs:[address]`.
    GsLoad {
        destination: VirtualRegister,
        address: Address,
    },
    /// `RDTSC` with the 64-bit counter written to a qword frame slot. It is
    /// register-transparent in the same sense as [`Operation::Cpuid`]: `RAX` and
    /// `RDX` carry the counter halves and are saved and restored around the
    /// instruction.
    Rdtsc {
        out: SpillSlot,
    },
    /// `CPUID` with the dword leaf and subleaf read from frame slots and the four
    /// dword results written to frame slots. It is register-transparent: every
    /// register it touches is saved and restored around the instruction.
    Cpuid {
        leaf: SpillSlot,
        subleaf: SpillSlot,
        out_eax: SpillSlot,
        out_ebx: SpillSlot,
        out_ecx: SpillSlot,
        out_edx: SpillSlot,
    },
    /// One-operand `MUL`/`IMUL` of two width-sized frame slots, writing the raw
    /// `RFLAGS` the multiply left into `out_flags` (a qword slot). It is
    /// register-transparent: `RAX` and `RDX` hold the double-width product during
    /// the instruction and are saved and restored around it. Only the captured
    /// flags are kept; the product itself is discarded.
    MultiplyFlags {
        signed: bool,
        width: Width,
        left: SpillSlot,
        right: SpillSlot,
        out_flags: SpillSlot,
    },
    /// Unsigned one-operand `DIV` of the double-width dividend `high:low` by
    /// `divisor` (all width-sized frame slots), writing the quotient, the
    /// remainder and the raw `RFLAGS` to frame slots. It is register-transparent:
    /// `RAX` and `RDX` are saved and restored around the instruction. A zero
    /// divisor or a quotient that overflows the width raises `#DE`, exactly as the
    /// virtualized `DIV` on the same inputs would. Width must be 16/32/64; the
    /// byte form (remainder in `AH`) has no lowering.
    UnsignedDivide {
        width: Width,
        high: SpillSlot,
        low: SpillSlot,
        divisor: SpillSlot,
        out_quotient: SpillSlot,
        out_remainder: SpillSlot,
        out_flags: SpillSlot,
    },
    /// One-operand `MUL`/`IMUL` of two width-sized frame slots, writing the
    /// double-width product's low and high halves (`RAX` and `RDX` after the
    /// instruction) to two qword frame slots. Register-transparent: `RAX`/`RDX`
    /// are saved and restored around it. The flags it leaves are discarded (a VM
    /// that needs them emits a separate `MultiplyFlags`).
    WideMultiply {
        signed: bool,
        width: Width,
        left: SpillSlot,
        right: SpillSlot,
        out_low: SpillSlot,
        out_high: SpillSlot,
    },
}

/// One lowered function and the allocation/frame facts required to emit it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Function {
    pub operations: Vec<Operation>,
    pub assignments: Vec<RegisterAssignment>,
    pub frame: StackFrame,
}
