//! Straight-line native x64 symbolic lifter.
//!
//! Executes a branch-free block over symbolic 64-bit GPR inputs (`rax_in`, ...)
//! and recovers each register as an expression of those inputs. The expression
//! domain is abstracted by [`Algebra`] (this crate cannot depend on `vmpx-vm`,
//! which depends on it); [`crate::NativeAlgebra`] is the built-in domain.
//!
//! Anything not explicitly modeled fails closed with [`LiftError`].
//!
//! A flag that is read (`adc`/`sbb`/`cmovcc`/`setcc`) before the block sets it is
//! the 8-bit 0/1 input `cf_in`/`zf_in`/... ; a flag the block left unmodeled
//! (`Clobbered`) makes the reader fail closed. `rsp` is tracked as `rsp_in + k`
//! across push/pop and constant `add`/`sub rsp`; any other write to `rsp` makes
//! later push/pop fail closed. `div`/`idiv` are undefined where hardware raises #DE;
//! `bsf`/`bsr` are undefined (the `bsf`/`bsr` intrinsic does not evaluate) for a zero source.
//!
//! A load reads block-entry memory only when every earlier store is provably disjoint
//! from it (same symbolic base, non-overlapping ranges) and otherwise fails closed.
//! [`LiftOptions::assume_stack_disjoint`] additionally treats a store into the frame
//! below block-entry `rsp` and an access through a pointer not derived from `rsp` as
//! disjoint; the result is then labeled [`BlockSemantics::assumes_stack_disjoint`].

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    ConditionCode, Decoder, DecoderOptions, Formatter, Instruction, InstructionInfoFactory,
    IntelFormatter, Mnemonic, OpAccess, OpKind, Register, RflagsBits,
};
use thiserror::Error;

mod sse;
mod x87;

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

    #[must_use]
    pub const fn bytes(self) -> u32 {
        self.bits() / 8
    }

    #[must_use]
    pub const fn mask(self) -> u64 {
        match self {
            Self::W64 => u64::MAX,
            _ => (1u64 << self.bits()) - 1,
        }
    }

    #[must_use]
    pub const fn truncate(self, value: u64) -> u64 {
        value & self.mask()
    }

    /// Sign-extends a width-bit value to 64 bits.
    #[must_use]
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    pub const fn sign_extend(self, value: u64) -> u64 {
        let shift = 64 - self.bits();
        (((value << shift) as i64) >> shift) as u64
    }

    #[must_use]
    pub const fn from_bytes(bytes: usize) -> Option<Self> {
        match bytes {
            1 => Some(Self::W8),
            2 => Some(Self::W16),
            4 => Some(Self::W32),
            8 => Some(Self::W64),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UnOp {
    Not,
    Neg,
}

/// Same-width binary operators. Shift/rotate counts are the same width as the
/// value and the lifter only ever passes counts strictly below the width.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Resize {
    Truncate,
    ZeroExtend,
    SignExtend,
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[error("{0}")]
pub struct AlgebraError(pub String);

/// Expression domain the lifter builds into.
pub trait Algebra {
    type Expr: Clone + Eq;

    fn constant(&self, width: Width, value: u64) -> Self::Expr;
    fn input(&self, width: Width, name: &str) -> Self::Expr;
    /// A read of block-entry memory at `address`.
    fn load(&self, width: Width, address: Self::Expr) -> Self::Expr;
    /// # Errors
    /// Domain-specific construction failure.
    fn unary(&self, op: UnOp, value: Self::Expr) -> Result<Self::Expr, AlgebraError>;
    /// Operands always have equal widths.
    /// # Errors
    /// Domain-specific construction failure.
    fn binary(
        &self,
        op: BinOp,
        left: Self::Expr,
        right: Self::Expr,
    ) -> Result<Self::Expr, AlgebraError>;
    /// # Errors
    /// Domain-specific construction failure.
    fn resize(
        &self,
        kind: Resize,
        target: Width,
        value: Self::Expr,
    ) -> Result<Self::Expr, AlgebraError>;
    fn intrinsic(&self, width: Width, name: &str, args: Vec<Self::Expr>) -> Self::Expr;
    fn width(&self, expr: &Self::Expr) -> Width;
    fn as_const(&self, expr: &Self::Expr) -> Option<u64>;
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Gpr {
    Rax,
    Rcx,
    Rdx,
    Rbx,
    Rsp,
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

impl Gpr {
    pub const ALL: [Self; 16] = [
        Self::Rax,
        Self::Rcx,
        Self::Rdx,
        Self::Rbx,
        Self::Rsp,
        Self::Rbp,
        Self::Rsi,
        Self::Rdi,
        Self::R8,
        Self::R9,
        Self::R10,
        Self::R11,
        Self::R12,
        Self::R13,
        Self::R14,
        Self::R15,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rax => "rax",
            Self::Rcx => "rcx",
            Self::Rdx => "rdx",
            Self::Rbx => "rbx",
            Self::Rsp => "rsp",
            Self::Rbp => "rbp",
            Self::Rsi => "rsi",
            Self::Rdi => "rdi",
            Self::R8 => "r8",
            Self::R9 => "r9",
            Self::R10 => "r10",
            Self::R11 => "r11",
            Self::R12 => "r12",
            Self::R13 => "r13",
            Self::R14 => "r14",
            Self::R15 => "r15",
        }
    }

    /// Name of the symbolic block-entry value, e.g. `rax_in`.
    #[must_use]
    pub fn input_name(self) -> String {
        format!("{}_in", self.name())
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Flag {
    Cf,
    Pf,
    Af,
    Zf,
    Sf,
    Of,
}

impl Flag {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cf => "cf",
            Self::Pf => "pf",
            Self::Af => "af",
            Self::Zf => "zf",
            Self::Sf => "sf",
            Self::Of => "of",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlagState<E> {
    /// 0/1 value (8-bit). Built from the intrinsics `zf`, `sf`, `pf` (of the
    /// result) and `cf_add`/`of_add`/`af_add`/`cf_sub`/`of_sub`/`af_sub` (of the operands;
    /// `*_adc`/`*_sbb` take the carry-in as a third argument).
    Value(E),
    /// Possibly changed by the block; value not modeled (undefined or not tracked).
    Clobbered,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryWrite<E> {
    pub address: E,
    pub value: E,
    pub width: Width,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryRead<E> {
    pub address: E,
    pub width: Width,
}

/// A load treated as disjoint from an earlier frame store (or the reverse) only if the
/// consumer proves it: with both addresses over the block-entry inputs, one must be
/// the function's fresh frame below entry `rsp` and the other a pointer that existed
/// at function entry. Only emitted under [`LiftOptions::defer_frame_alias`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeferredAlias<E> {
    pub load_address: E,
    pub load_width: Width,
    pub store_address: E,
    pub store_width: Width,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockSemantics<E> {
    /// Final value of all 16 GPRs as full 64-bit expressions of the `*_in` inputs.
    pub regs: BTreeMap<Gpr, E>,
    /// GPRs (including partial writes) the block wrote.
    pub written: BTreeSet<Gpr>,
    /// Only flags the block may have changed; absent flags keep their entry value.
    pub flags: BTreeMap<Flag, FlagState<E>>,
    /// Stores in program order.
    pub writes: Vec<MemoryWrite<E>>,
    /// Distinct reads of block-entry memory (`Algebra::load` leaves).
    pub reads: Vec<MemoryRead<E>>,
    /// The lift skipped a store on the strength of
    /// [`LiftOptions::assume_stack_disjoint`]; never set by the default options.
    pub assumes_stack_disjoint: bool,
    pub instruction_count: usize,
    /// Final `(low, high)` 64-bit lanes of all 16 XMM registers over the
    /// `xmm<n>_lo_in`/`xmm<n>_hi_in` inputs. Unwritten registers are those inputs.
    pub xmm: BTreeMap<u8, (E, E)>,
    /// XMM registers the block wrote.
    pub xmm_written: BTreeSet<u8>,
    /// Frame-versus-pointer pairs the consumer must discharge; always empty unless
    /// [`LiftOptions::defer_frame_alias`] is set.
    pub deferred_alias: Vec<DeferredAlias<E>>,
}

/// Opt-in modeling assumptions; the default is assumption-free.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LiftOptions {
    /// Memory below block-entry `rsp` (the function's own frame) is not addressed
    /// through any pointer that is not derived from `rsp` in this block.
    pub assume_stack_disjoint: bool,
    /// A load from a constant absolute address (e.g. a loaded-image slot) does not
    /// alias any store addressed `rsp_in + k`: the thread stack is not image memory.
    pub absolute_disjoint_from_frame: bool,
    /// Model the SSE/SSE2 scalar floating-point slice (see `sse`). Off by default so
    /// consumers that compare only GPR/flag/store state keep failing closed on SSE.
    pub model_xmm: bool,
    /// Skip a store whose base differs from the load's when exactly one of the two is a
    /// tracked `rsp` frame slot, recording a [`DeferredAlias`] the consumer must prove.
    pub defer_frame_alias: bool,
    /// The block is the first block of a function that nothing branches back to, so
    /// each of `rcx`/`rdx`/`r8`/`r9` at block entry is the caller's incoming argument.
    /// An address based directly on such an unmodified argument value is then
    /// disjoint from every slot of the function's own frame below block-entry `rsp`
    /// (Win64: the callee frame is allocated after the call, so no incoming pointer
    /// names it). The relaxation is labeled: a block that used it carries
    /// [`BlockSemantics::assumes_stack_disjoint`].
    pub entry_args_disjoint_from_frame: bool,
    /// Graceful degradation: a load that may alias an earlier store yields an honest
    /// `unmodeled_aliased_load(addr, ip)` opaque value instead of failing the block.
    /// The aliasing load's own value is then unknown (honest), but every independent
    /// register/flag the block computes stays exact — so a block whose `cmp`/`test`
    /// does not touch the aliasing memory still gets a real branch condition. Never
    /// for a consumer that must prove x86 equivalence (it loses that load's value);
    /// only for the readable decompile, whose roundtrip check compares IR to IR.
    pub opaque_unprovable_load: bool,
    /// Stronger than `opaque_unprovable_load`: a may-alias load emits the REAL load
    /// (`*(address)`) rather than an opaque placeholder. Runtime-faithful for
    /// recompilable output -- the emitted C reads current memory at `address`,
    /// exactly as the original did after the same store in program order -- while
    /// the IR-to-IR roundtrip still holds (both sides model the load identically).
    /// For the readable/recompilable decompile only, never for an x86-equivalence
    /// proof against ground truth.
    pub plain_unprovable_load: bool,
    /// Serve GS/FS (TEB/PEB) accesses from a synthetic thread-environment base
    /// (`SYNTHETIC_TEB_BASE`) instead of ignoring the segment. VMProtect's VM is
    /// woven with TEB-relative anti-analysis reads; serving a synthetic (mostly
    /// zero) TEB lets them resolve so the follow proceeds. A devirt modeling
    /// assumption, off by default.
    pub serve_teb: bool,
}

/// Synthetic thread-environment (TEB) base for `serve_teb`: below the modeled
/// stack region (0x7f00…) and above the image, so a GS/FS read lands in its own
/// zone where unmodeled fields read 0 (e.g. PEB.BeingDebugged = 0 → "not
/// debugged", the pass path for VMProtect's anti-debug probes).
pub const SYNTHETIC_TEB_BASE: u64 = 0x7E00_0000_0000;

/// Dynamic-assist: instruction VAs of loads a detonation observed to always read
/// image memory (never the stack frame). Set once before a bulk decompile from a
/// `.loadobs` sidecar; read-only across worker threads. A load whose VA is here is
/// taken to be disjoint from `rsp`-relative frame stores, so it resolves to a real
/// load instead of degrading to an opaque `unmodeled_aliased_load`. OBSERVED over
/// the exercised paths, not proven -- used only for the readable decompile.
static OBSERVED_IMAGE_LOADS: std::sync::OnceLock<std::collections::HashSet<u64>> =
    std::sync::OnceLock::new();

/// Install the observed image-disjoint load VAs (from a `.loadobs` sidecar). No-op
/// if already set this process.
pub fn set_observed_image_loads(vas: std::collections::HashSet<u64>) {
    let _ = OBSERVED_IMAGE_LOADS.set(vas);
}

fn observed_image_load(ip: u64) -> bool {
    OBSERVED_IMAGE_LOADS.get().is_some_and(|s| s.contains(&ip))
}

thread_local! {
    /// Read-only image VA ranges `[lo, hi)` of the image currently being lifted
    /// on this thread. Installed per-image by [`install_readonly_ranges`].
    static READONLY_IMAGE_RANGES: std::cell::RefCell<Vec<(u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// RAII guard that installs the read-only image VA ranges for the lifts that run
/// on this thread while it is alive, restoring the previous set on drop.
///
/// A load from a *constant absolute address* inside one of these ranges is then
/// proven disjoint from every store: the program never writes read-only memory
/// (a store there faults), so no earlier store can have changed it and the load
/// reads the image's own constant. This is a proof, not a modeling assumption,
/// so a block that uses it is not marked as using an assumption.
///
/// Ranges are per-thread and per-image: lift a different image (or none) under
/// its own guard (or no guard) and the rule stays conservative there, so one
/// image's section permissions never leak into another's lift.
#[must_use]
pub struct ReadonlyRangesGuard(Vec<(u64, u64)>);

/// Install `ranges` as the current thread's read-only image ranges until the
/// returned guard is dropped. See [`ReadonlyRangesGuard`].
pub fn install_readonly_ranges(ranges: Vec<(u64, u64)>) -> ReadonlyRangesGuard {
    let prev = READONLY_IMAGE_RANGES.with(|r| r.replace(ranges));
    ReadonlyRangesGuard(prev)
}

impl Drop for ReadonlyRangesGuard {
    fn drop(&mut self) {
        READONLY_IMAGE_RANGES.with(|r| *r.borrow_mut() = std::mem::take(&mut self.0));
    }
}

fn in_readonly_image(addr: u64) -> bool {
    READONLY_IMAGE_RANGES
        .with(|r| r.borrow().iter().any(|&(lo, hi)| addr >= lo && addr < hi))
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum LiftError {
    #[error("unsupported instruction #{index} `{instruction}`: {reason}")]
    Unsupported {
        index: usize,
        instruction: String,
        reason: String,
    },
    #[error("memory aliasing not provable at instruction #{index} `{instruction}`: {reason}")]
    MemoryAliasing {
        index: usize,
        instruction: String,
        reason: String,
    },
    #[error("expression construction failed at instruction #{index} `{instruction}`: {reason}")]
    Algebra {
        index: usize,
        instruction: String,
        reason: String,
    },
    #[error("invalid instruction encoding at byte offset {offset}")]
    Decode { offset: usize },
}

enum Reason {
    Unsupported(String),
    Aliasing(String),
    Algebra(String),
}

type R<T> = Result<T, Reason>;

fn unsupported<T>(message: impl Into<String>) -> R<T> {
    Err(Reason::Unsupported(message.into()))
}

/// Lifts a branch-free sequence of decoded instructions.
///
/// # Errors
/// Fails closed on any instruction, operand form or memory-aliasing situation
/// that is not modeled.
pub fn lift_block<A: Algebra>(
    algebra: &A,
    instructions: &[Instruction],
) -> Result<BlockSemantics<A::Expr>, LiftError> {
    lift_block_with(algebra, instructions, LiftOptions::default())
}

/// [`lift_block`] with explicit [`LiftOptions`].
///
/// # Errors
/// As [`lift_block`].
pub fn lift_block_with<A: Algebra>(
    algebra: &A,
    instructions: &[Instruction],
    options: LiftOptions,
) -> Result<BlockSemantics<A::Expr>, LiftError> {
    let mut lifter = Lifter::new(algebra, options);
    for (index, instruction) in instructions.iter().enumerate() {
        lifter.exec(instruction).map_err(|reason| {
            let instruction = format_instruction(instruction);
            match reason {
                Reason::Unsupported(reason) => LiftError::Unsupported {
                    index,
                    instruction,
                    reason,
                },
                Reason::Aliasing(reason) => LiftError::MemoryAliasing {
                    index,
                    instruction,
                    reason,
                },
                Reason::Algebra(reason) => LiftError::Algebra {
                    index,
                    instruction,
                    reason,
                },
            }
        })?;
    }
    Ok(lifter.finish(instructions.len()))
}

/// Decodes `bytes` as 64-bit code at `ip` and lifts the whole buffer as one block.
///
/// # Errors
/// [`LiftError::Decode`] on an invalid encoding, otherwise as [`lift_block`].
pub fn lift_bytes<A: Algebra>(
    algebra: &A,
    bytes: &[u8],
    ip: u64,
) -> Result<BlockSemantics<A::Expr>, LiftError> {
    lift_bytes_with(algebra, bytes, ip, LiftOptions::default())
}

/// [`lift_bytes`] with explicit [`LiftOptions`].
///
/// # Errors
/// As [`lift_bytes`].
pub fn lift_bytes_with<A: Algebra>(
    algebra: &A,
    bytes: &[u8],
    ip: u64,
    options: LiftOptions,
) -> Result<BlockSemantics<A::Expr>, LiftError> {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut instructions = Vec::new();
    while decoder.can_decode() {
        let offset = decoder.position();
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return Err(LiftError::Decode { offset });
        }
        instructions.push(instruction);
    }
    lift_block_with(algebra, &instructions, options)
}

fn format_instruction(instruction: &Instruction) -> String {
    let mut text = String::new();
    IntelFormatter::new().format(instruction, &mut text);
    text
}

struct MemKey<E> {
    sym: Option<E>,
    disp: i64,
    /// `rsp_in + disp` with `rsp` still tracked.
    frame: bool,
    /// Built only from constants and registers not derived from `rsp`.
    clean: bool,
    /// Exactly the block-entry value of `rcx`/`rdx`/`r8`/`r9` plus a displacement.
    arg_in: bool,
}

struct StoreRec<E> {
    key: MemKey<E>,
    write: MemoryWrite<E>,
    /// The stored value may be derived from `rsp`.
    derived: bool,
    /// A bulk write of symbolic length (`rep stos`/`movs`): it may cover any
    /// address, so a later load reaching it cannot be proven disjoint.
    region: bool,
}

enum Rel {
    Disjoint,
    Exact,
    /// The load lies wholly inside the store, `shift` bytes above its start.
    Within(i64),
    Unknown,
}

/// The family of a string instruction, independent of element width.
#[derive(Clone, Copy)]
enum StrKind {
    Stos,
    Movs,
    Lods,
    Scas,
    Cmps,
    Ins,
    Outs,
}

fn relate<E: Eq>(a: &MemKey<E>, aw: Width, b: &MemKey<E>, bw: Width) -> Rel {
    if a.sym != b.sym {
        return Rel::Unknown;
    }
    let Some(diff) = a.disp.checked_sub(b.disp) else {
        return Rel::Unknown;
    };
    let Some(neg) = diff.checked_neg() else {
        return Rel::Unknown;
    };
    let (aw, bw) = (i64::from(aw.bytes()), i64::from(bw.bytes()));
    if diff >= bw || neg >= aw {
        Rel::Disjoint
    } else if diff == 0 && aw == bw {
        Rel::Exact
    } else if diff >= 0 && diff + aw <= bw {
        Rel::Within(diff)
    } else {
        Rel::Unknown
    }
}

/// Entirely inside the frame below block-entry `rsp`.
fn below_entry_rsp<E>(key: &MemKey<E>, width: Width) -> bool {
    key.frame
        && key
            .disp
            .checked_add(i64::from(width.bytes()))
            .is_some_and(|end| end <= 0)
}

/// Own-frame slot versus an address based on an unmodified incoming argument.
fn frame_vs_entry_arg<E>(a: &MemKey<E>, aw: Width, b: &MemKey<E>, bw: Width) -> bool {
    (below_entry_rsp(a, aw) && b.arg_in) || (below_entry_rsp(b, bw) && a.arg_in)
}

/// Stack-frame slot versus a pointer not derived from `rsp`.
fn frame_vs_clean<E>(a: &MemKey<E>, aw: Width, b: &MemKey<E>, bw: Width) -> bool {
    (below_entry_rsp(a, aw) && b.clean) || (below_entry_rsp(b, bw) && a.clean)
}

fn gpr_info(reg: Register) -> R<(Gpr, Width, bool)> {
    let (width, high) = match reg {
        Register::AH | Register::CH | Register::DH | Register::BH => (Width::W8, true),
        r if r.is_gpr8() => (Width::W8, false),
        r if r.is_gpr16() => (Width::W16, false),
        r if r.is_gpr32() => (Width::W32, false),
        r if r.is_gpr64() => (Width::W64, false),
        _ => {
            return unsupported(format!(
                "register {reg:?} is not a general-purpose register"
            ));
        }
    };
    let gpr = match reg.full_register() {
        Register::RAX => Gpr::Rax,
        Register::RCX => Gpr::Rcx,
        Register::RDX => Gpr::Rdx,
        Register::RBX => Gpr::Rbx,
        Register::RSP => Gpr::Rsp,
        Register::RBP => Gpr::Rbp,
        Register::RSI => Gpr::Rsi,
        Register::RDI => Gpr::Rdi,
        Register::R8 => Gpr::R8,
        Register::R9 => Gpr::R9,
        Register::R10 => Gpr::R10,
        Register::R11 => Gpr::R11,
        Register::R12 => Gpr::R12,
        Register::R13 => Gpr::R13,
        Register::R14 => Gpr::R14,
        Register::R15 => Gpr::R15,
        other => return unsupported(format!("register {other:?}")),
    };
    Ok((gpr, width, high))
}

#[derive(Clone, Copy, PartialEq)]
enum Arith {
    Add,
    Sub,
    Logic,
}

struct Lifter<'a, A: Algebra> {
    alg: &'a A,
    regs: Vec<A::Expr>,
    written: BTreeSet<Gpr>,
    flags: BTreeMap<Flag, FlagState<A::Expr>>,
    stores: Vec<StoreRec<A::Expr>>,
    reads: Vec<MemoryRead<A::Expr>>,
    /// `Some(k)` while `regs[rsp] == stack_base + k`.
    rsp_off: Option<i64>,
    /// The base `rsp_off` is measured from. Starts at the block-entry `rsp_in`;
    /// a `mov rsp, reg` / `lea rsp, [reg+d]` from an untracked register rebases it
    /// to that register's value, so a frame torn down through a saved pointer in a
    /// later block still tracks (`rsp` then literally equals `reg+d`).
    stack_base: A::Expr,
    /// `Some(k)` while `regs[gpr] == rsp_in + k` for a non-rsp GPR used as a
    /// frame pointer (`mov rbp, rsp` / `lea rbp, [rsp+k]`). Lets the epilogue
    /// restore `rsp` through the frame pointer and makes `[rbp±N]` locals real
    /// frame slots. Any other write to the register clears its entry.
    frame_off: [Option<i64>; 16],
    options: LiftOptions,
    used_assumption: bool,
    deferred: Vec<DeferredAlias<A::Expr>>,
    /// GPRs whose value may be derived from `rsp` (only tracked under the assumption).
    tainted: [bool; 16],
    /// The instruction being executed reads `rsp` or a tainted register.
    inst_derived: bool,
    /// IP of the instruction being executed, so an opaque term can be keyed to
    /// its site: distinct between sites, equal to itself across a
    /// recovered/recompiled pair.
    current_ip: u64,
    /// While set, reading a CLOBBERED flag yields a free term instead of
    /// refusing. Enabled only for `cmovcc`/`setcc`, which merely SELECT on the
    /// flag -- a branch still refuses, so control-flow recovery is unchanged.
    free_clobbered_flags: bool,
    info: InstructionInfoFactory,
    xmm: Vec<(A::Expr, A::Expr)>,
    xmm_written: BTreeSet<u8>,
    /// x87 register stack: 8 physical slots holding f64 bit-patterns, with
    /// `x87_top` the index of ST(0). `fld`/`fild` push (top -= 1 mod 8), `fstp`/`f…p`
    /// pop (top += 1). Entry values are the symbolic `st<n>_in` inputs. The
    /// observable effect of FP code -- its stores to real memory -- flows out
    /// through `stores`; the stack itself is internal so FPU code lifts instead of
    /// refusing.
    x87: Vec<A::Expr>,
    x87_top: usize,
}

impl<'a, A: Algebra> Lifter<'a, A> {
    fn new(alg: &'a A, options: LiftOptions) -> Self {
        let regs = Gpr::ALL
            .iter()
            .map(|g| alg.input(Width::W64, &g.input_name()))
            .collect();
        Self {
            alg,
            regs,
            written: BTreeSet::new(),
            flags: BTreeMap::new(),
            stores: Vec::new(),
            reads: Vec::new(),
            rsp_off: Some(0),
            stack_base: alg.input(Width::W64, &Gpr::Rsp.input_name()),
            frame_off: [None; 16],
            options,
            used_assumption: false,
            deferred: Vec::new(),
            tainted: [false; 16],
            inst_derived: false,
            current_ip: 0,
            free_clobbered_flags: false,
            info: InstructionInfoFactory::new(),
            xmm: (0..16)
                .map(|n| {
                    (
                        alg.input(Width::W64, &format!("xmm{n}_lo_in")),
                        alg.input(Width::W64, &format!("xmm{n}_hi_in")),
                    )
                })
                .collect(),
            xmm_written: BTreeSet::new(),
            x87: (0..8).map(|n| alg.input(Width::W64, &format!("st{n}_in"))).collect(),
            x87_top: 0,
        }
    }

    /// Read ST(i) (f64 bit-pattern).
    fn fp_st(&self, i: usize) -> A::Expr {
        self.x87[(self.x87_top + i) % 8].clone()
    }
    /// Overwrite ST(i).
    fn fp_set(&mut self, i: usize, v: A::Expr) {
        let idx = (self.x87_top + i) % 8;
        self.x87[idx] = v;
    }
    /// Push a new ST(0).
    fn fp_push(&mut self, v: A::Expr) {
        self.x87_top = (self.x87_top + 7) % 8;
        self.x87[self.x87_top] = v;
    }
    /// Pop ST(0), returning it.
    fn fp_pop(&mut self) -> A::Expr {
        let v = self.x87[self.x87_top].clone();
        self.x87_top = (self.x87_top + 1) % 8;
        v
    }

    fn finish(self, instruction_count: usize) -> BlockSemantics<A::Expr> {
        BlockSemantics {
            regs: Gpr::ALL.into_iter().zip(self.regs).collect(),
            written: self.written,
            flags: self.flags,
            writes: self.stores.into_iter().map(|s| s.write).collect(),
            reads: self.reads,
            assumes_stack_disjoint: self.used_assumption,
            instruction_count,
            xmm: (0u8..).zip(self.xmm).collect(),
            xmm_written: self.xmm_written,
            deferred_alias: self.deferred,
        }
    }

    fn k(&self, width: Width, value: u64) -> A::Expr {
        self.alg.constant(width, value)
    }

    fn bin(&self, op: BinOp, left: A::Expr, right: A::Expr) -> R<A::Expr> {
        self.alg
            .binary(op, left, right)
            .map_err(|e| Reason::Algebra(e.0))
    }

    fn un(&self, op: UnOp, value: A::Expr) -> R<A::Expr> {
        self.alg.unary(op, value).map_err(|e| Reason::Algebra(e.0))
    }

    fn resize(&self, kind: Resize, target: Width, value: A::Expr) -> R<A::Expr> {
        if self.alg.width(&value) == target {
            return Ok(value);
        }
        self.alg
            .resize(kind, target, value)
            .map_err(|e| Reason::Algebra(e.0))
    }

    fn read_reg(&self, reg: Register) -> R<A::Expr> {
        // Segment registers hold a 16-bit SELECTOR we don't model (the segment BASE
        // used for addressing is handled in `mem_address`). Return an opaque selector
        // intrinsic so `mov [mem],fs` etc. lift instead of refusing the block.
        if matches!(
            reg,
            Register::FS | Register::GS | Register::CS | Register::DS | Register::ES | Register::SS
        ) {
            return Ok(self
                .alg
                .intrinsic(Width::W16, &format!("segment_selector_{reg:?}"), Vec::new()));
        }
        // Control/debug registers (`mov rax, cr8` etc.) hold unknown-but-
        // deterministic system state we do not model. An opaque 64-bit term lets
        // kernel code lift instead of refusing the block; two reads of the same
        // register are the same term.
        if reg.is_cr() || reg.is_dr() || reg.is_tr() {
            return Ok(self
                .alg
                .intrinsic(Width::W64, &format!("sysreg_{reg:?}"), Vec::new()));
        }
        let (gpr, width, high) = gpr_info(reg)?;
        let full = self.regs[gpr as usize].clone();
        if high {
            let shifted = self.bin(BinOp::Shr, full, self.k(Width::W64, 8))?;
            return self.resize(Resize::Truncate, Width::W8, shifted);
        }
        self.resize(Resize::Truncate, width, full)
    }

    fn write_reg(&mut self, reg: Register, value: A::Expr) -> R<()> {
        // A write to a control/debug/task register changes no modeled GPR or
        // memory value, so it lifts as a sink rather than refusing the block.
        if reg.is_cr() || reg.is_dr() || reg.is_tr() {
            return Ok(());
        }
        let (gpr, width, high) = gpr_info(reg)?;
        if self.alg.width(&value) != width {
            return Err(Reason::Algebra(format!(
                "write width {:?} to {reg:?}",
                self.alg.width(&value)
            )));
        }
        let new = match width {
            Width::W64 => value,
            Width::W32 => self.resize(Resize::ZeroExtend, Width::W64, value)?,
            Width::W16 | Width::W8 => {
                let keep = if high { !0xFF00 } else { !width.mask() };
                let old = self.regs[gpr as usize].clone();
                let kept = self.bin(BinOp::And, old, self.k(Width::W64, keep))?;
                let mut insert = self.resize(Resize::ZeroExtend, Width::W64, value)?;
                if high {
                    insert = self.bin(BinOp::Shl, insert, self.k(Width::W64, 8))?;
                }
                self.bin(BinOp::Or, kept, insert)?
            }
        };
        self.regs[gpr as usize] = new;
        self.written.insert(gpr);
        let partial = matches!(width, Width::W8 | Width::W16);
        self.tainted[gpr as usize] = self.inst_derived || (partial && self.tainted[gpr as usize]);
        if gpr == Gpr::Rsp {
            self.rsp_off = None;
        }
        // Any generic write to a frame-pointer register drops its tracked
        // offset; a recognised frame idiom re-establishes it afterwards.
        self.frame_off[gpr as usize] = None;
        Ok(())
    }

    fn operand_width(inst: &Instruction, index: u32) -> R<Width> {
        match inst.op_kind(index) {
            OpKind::Register => {
                let reg = inst.op_register(index);
                if reg.is_cr() || reg.is_dr() || reg.is_tr() {
                    return Ok(Width::W64);
                }
                Ok(gpr_info(reg)?.1)
            }
            OpKind::Memory => {
                let size = inst.memory_size().size();
                Width::from_bytes(size).map_or_else(
                    || unsupported(format!("memory operand size {size} bytes")),
                    Ok,
                )
            }
            kind => unsupported(format!("operand {index} kind {kind:?} has no width")),
        }
    }

    /// Returns the symbolic address plus the (symbolic base, displacement) key.
    fn mem_address(&self, inst: &Instruction, deref: bool) -> R<(A::Expr, MemKey<A::Expr>)> {
        let seg = if deref {
            match inst.segment_prefix() {
                Register::GS => Some("segment_base_gs"),
                Register::FS => Some("segment_base_fs"),
                _ => None,
            }
        } else {
            None
        };
        let mut sym: Option<A::Expr> = None;
        let mut disp = inst.memory_displacement64().cast_signed();
        let mut clean = true;
        let mut frame = false;
        match inst.memory_base() {
            Register::None | Register::RIP | Register::EIP => {}
            // Accept 32-bit bases (x86, or a `0x67` override): read the full
            // 64-bit container so address arithmetic stays uniformly W64. A
            // 32-bit process's pointers are below 4 GiB, so no 32-bit wrap is
            // lost in practice.
            base if base.is_gpr64() || base.is_gpr32() => {
                let reg = if base.is_gpr32() { base.full_register() } else { base };
                sym = Some(self.read_reg(reg)?);
                clean &= !self.derived_reg(reg);
                // A base tracked as `rsp_in + k` (rsp itself, or a frame
                // pointer such as rbp) resolves to an entry-relative frame
                // slot, so locals spilled to `[rbp-N]` forward like `[rsp+N]`.
                if let Some(off) = self.reg_frame_off(reg) {
                    sym = Some(self.stack_base.clone());
                    disp = disp.wrapping_add(off);
                    frame = inst.memory_index() == Register::None;
                }
            }
            other => return unsupported(format!("address base register {other:?}")),
        }
        match inst.memory_index() {
            Register::None => {}
            index if index.is_gpr64() || index.is_gpr32() => {
                let reg = if index.is_gpr32() { index.full_register() } else { index };
                let mut value = self.read_reg(reg)?;
                clean &= !self.derived_reg(reg);
                let scale = inst.memory_index_scale();
                if scale != 1 {
                    value = self.bin(BinOp::Mul, value, self.k(Width::W64, u64::from(scale)))?;
                }
                sym = Some(match sym {
                    Some(base) => self.bin(BinOp::Add, base, value)?,
                    None => value,
                });
            }
            other => return unsupported(format!("address index register {other:?}")),
        }
        // Serve GS/FS (TEB/PEB) accesses from a synthetic base so VMProtect's
        // TEB-relative anti-analysis reads resolve instead of aborting.
        if self.options.serve_teb
            && matches!(inst.memory_segment(), Register::GS | Register::FS)
        {
            disp = disp.wrapping_add(SYNTHETIC_TEB_BASE.cast_signed());
        }
        if let Some(constant) = sym.as_ref().and_then(|s| self.alg.as_const(s)) {
            disp = disp.wrapping_add(constant.cast_signed());
            sym = None;
        }
        let mut address = match &sym {
            Some(base) if disp == 0 => base.clone(),
            Some(base) => self.bin(
                BinOp::Add,
                base.clone(),
                self.k(Width::W64, disp.cast_unsigned()),
            )?,
            None => self.k(Width::W64, disp.cast_unsigned()),
        };
        // FS/GS: add a segment-base intrinsic so the access is modeled faithfully
        // (the evaluator binds segment_base_gs/_fs to the thread's TEB base) instead
        // of being refused. The base makes the address derived, never a stack frame.
        let mut frame = frame;
        if let Some(name) = seg {
            let base = self.alg.intrinsic(Width::W64, name, Vec::new());
            address = self.bin(BinOp::Add, address, base)?;
            clean = false;
            frame = false;
        }
        let frame = frame && sym.is_some();
        let arg_in = !frame
            && inst.memory_index() == Register::None
            && sym.as_ref().is_some_and(|s| {
                [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9]
                    .iter()
                    .any(|g| *s == self.alg.input(Width::W64, &g.input_name()))
            });
        Ok((
            address,
            MemKey {
                sym,
                disp,
                frame,
                clean,
                arg_in,
            },
        ))
    }

    /// `reg` is `rsp` or may hold a value derived from it.
    fn derived_reg(&self, reg: Register) -> bool {
        gpr_info(reg).is_ok_and(|(gpr, ..)| gpr == Gpr::Rsp || self.tainted[gpr as usize])
    }

    fn tracked_rsp(&self) -> R<i64> {
        self.rsp_off
            .map_or_else(|| unsupported("rsp is not entry rsp plus a constant"), Ok)
    }

    fn stack_slot(&self, off: i64) -> R<(A::Expr, MemKey<A::Expr>)> {
        let base = self.stack_base.clone();
        let address = if off == 0 {
            base.clone()
        } else {
            self.bin(
                BinOp::Add,
                base.clone(),
                self.k(Width::W64, off.cast_unsigned()),
            )?
        };
        Ok((
            address,
            MemKey {
                sym: Some(base),
                disp: off,
                frame: true,
                clean: false,
                arg_in: false,
            },
        ))
    }

    fn set_rsp(&mut self, off: i64) -> R<()> {
        let base = self.stack_base.clone();
        self.regs[Gpr::Rsp as usize] = if off == 0 {
            base
        } else {
            self.bin(BinOp::Add, base, self.k(Width::W64, off.cast_unsigned()))?
        };
        self.rsp_off = Some(off);
        self.written.insert(Gpr::Rsp);
        Ok(())
    }

    /// The offset `k` such that `reg == rsp_in + k`, if currently tracked.
    fn reg_frame_off(&self, reg: Register) -> Option<i64> {
        let gpr = gpr_info(reg).ok()?.0;
        if gpr == Gpr::Rsp {
            self.rsp_off
        } else {
            self.frame_off[gpr as usize]
        }
    }

    /// Record `reg == rsp_in + off` (or clear it with `None`). `rsp` routes to
    /// [`Self::set_rsp`] so its symbolic value stays in step with the offset.
    fn set_reg_frame_off(&mut self, reg: Register, off: Option<i64>) -> R<()> {
        let gpr = gpr_info(reg).ok().map(|i| i.0);
        match (gpr, off) {
            (Some(Gpr::Rsp), Some(o)) => self.set_rsp(o)?,
            (Some(Gpr::Rsp), None) => self.rsp_off = None,
            (Some(g), v) => self.frame_off[g as usize] = v,
            (None, _) => {}
        }
        Ok(())
    }

    /// After a `mov`/`lea`/`add`/`sub` with register destination, propagate
    /// frame-pointer tracking: a value copied from a tracked register, or a
    /// tracked register adjusted by a constant, stays `rsp_in + k`.
    fn track_frame_reg(&mut self, inst: &Instruction, mnemonic: Mnemonic) -> R<()> {
        if inst.op_kind(0) != OpKind::Register {
            return Ok(());
        }
        let dst = inst.op_register(0);
        if !dst.is_gpr64() {
            return Ok(());
        }
        // The source base register and the constant added to it.
        let (src, disp) = match mnemonic {
            Mnemonic::Mov if inst.op_kind(1) == OpKind::Register => (inst.op_register(1), 0i64),
            Mnemonic::Lea
                if inst.op_kind(1) == OpKind::Memory
                    && inst.memory_index() == Register::None
                    && inst.memory_base().is_gpr64() =>
            {
                (inst.memory_base(), inst.memory_displacement64().cast_signed())
            }
            _ => return Ok(()),
        };
        // Source already tracked (`rsp_in + k`): the destination stays tracked.
        if let Some(off) = self.reg_frame_off(src).and_then(|o| o.checked_add(disp)) {
            return self.set_reg_frame_off(dst, Some(off));
        }
        // rsp set from an UNTRACKED register: rebase the stack onto that
        // register's value. `rsp` now literally equals `src + disp`, so stack
        // slots are `src + disp + off` -- a frame torn down through a saved
        // pointer (`lea rsp, [rbp+8]`) in a block that did not itself set the
        // pointer still tracks. Sound: it is exactly what rsp holds.
        if dst == Register::RSP
            && let Ok((g, ..)) = gpr_info(src)
            && g != Gpr::Rsp
        {
            self.stack_base = self.regs[g as usize].clone();
            self.rsp_off = Some(disp);
            return Ok(());
        }
        self.set_reg_frame_off(dst, None)
    }

    fn stack_width(inst: &Instruction, push: bool) -> R<Width> {
        let inc = inst.stack_pointer_increment();
        if (inc < 0) != push {
            return unsupported("unexpected stack pointer direction");
        }
        // W64 for x64, W32 for x86 (long mode never pushes 32-bit, so widening
        // this does not change 64-bit lifting), W16 for an operand-size prefix.
        match Width::from_bytes(inc.unsigned_abs() as usize) {
            Some(width @ (Width::W16 | Width::W32 | Width::W64)) => Ok(width),
            _ => unsupported(format!("stack operand size {inc}")),
        }
    }

    fn load_mem(&mut self, inst: &Instruction, width: Width) -> R<A::Expr> {
        let (address, key) = self.mem_address(inst, true)?;
        self.load_at(address, &key, width)
    }

    fn load_at(&mut self, address: A::Expr, key: &MemKey<A::Expr>, width: Width) -> R<A::Expr> {
        // A load from a constant absolute address in read-only image memory
        // cannot alias ANY store: read-only memory is never written (a store
        // there faults), so no earlier store reached it and the load reads the
        // image's own constant. Sound (a proof, not an assumption), so it does
        // not set `used_assumption`; scoped per-image by the caller via
        // `install_readonly_ranges`. Unblocks f64/constant-pool loads
        // (`movsd xmm, [rip+const]`) that otherwise refuse against a prior
        // store through a pointer whose base cannot be related.
        if key.sym.is_none() && key.clean && in_readonly_image(key.disp.cast_unsigned()) {
            let read = MemoryRead {
                address: address.clone(),
                width,
            };
            if !self.reads.contains(&read) {
                self.reads.push(read);
            }
            return Ok(self.alg.load(width, address));
        }
        let assume = self.options.assume_stack_disjoint;
        let mut skipped_by_assumption = false;
        let mut deferred: Vec<DeferredAlias<A::Expr>> = Vec::new();
        let mut forwarded: Option<(A::Expr, Rel, bool)> = None;
        for store in self.stores.iter().rev() {
            // A bulk region write of symbolic length may cover this load; once
            // reached (no newer store satisfied it) the value is unprovable.
            if store.region {
                if self.options.opaque_unprovable_load {
                    return Ok(self.alg.intrinsic(
                        width,
                        "unmodeled_aliased_load",
                        vec![self.k(Width::W64, self.current_ip)],
                    ));
                }
                if self.options.plain_unprovable_load {
                    return Ok(self.alg.load(width, address));
                }
                return Err(Reason::Aliasing(
                    "load may alias a bulk region write".into(),
                ));
            }
            let rel = match relate(key, width, &store.key, store.write.width) {
                Rel::Unknown
                    if assume && frame_vs_clean(key, width, &store.key, store.write.width) =>
                {
                    skipped_by_assumption = true;
                    Rel::Disjoint
                }
                Rel::Unknown
                    if self.options.entry_args_disjoint_from_frame
                        && frame_vs_entry_arg(key, width, &store.key, store.write.width) =>
                {
                    skipped_by_assumption = true;
                    Rel::Disjoint
                }
                Rel::Unknown
                    if self.options.absolute_disjoint_from_frame
                        && key.sym.is_none()
                        && store.key.frame =>
                {
                    skipped_by_assumption = true;
                    Rel::Disjoint
                }
                // Dynamic-assist: a detonation observed this load always reads
                // image memory, so it does not alias an rsp-relative frame store.
                // Resolves the frame-derived pointer chases that dominate the
                // opaque-load count. Observed (labeled), not proven.
                Rel::Unknown if store.key.frame && observed_image_load(self.current_ip) => {
                    skipped_by_assumption = true;
                    Rel::Disjoint
                }
                Rel::Unknown
                    if self.options.defer_frame_alias
                        && key.sym != store.key.sym
                        && key.frame != store.key.frame =>
                {
                    deferred.push(DeferredAlias {
                        load_address: address.clone(),
                        load_width: width,
                        store_address: store.write.address.clone(),
                        store_width: store.write.width,
                    });
                    Rel::Disjoint
                }
                rel => rel,
            };
            match rel {
                Rel::Disjoint => {}
                Rel::Unknown => {
                    // A load that CONTAINS an earlier store has no `Rel`
                    // variant: its bytes come from several writes. That is
                    // VMProtect's `push r; xor [rsp],e32; pop r` idiom, where an
                    // 8-byte load sits over a 4-byte store, and it is fully
                    // determined -- so compose it byte-range by byte-range
                    // instead of refusing. Only same-base overlaps are
                    // computable; a different base stays a genuine refusal.
                    if key.sym == store.key.sym
                        && let Some(value) = self.compose_overlapping_load(&address, key, width)?
                    {
                        return Ok(value);
                    }
                    if self.options.plain_unprovable_load {
                        // Emit the real load over `address`: runtime-faithful for
                        // recompilable output (the C reads current memory, as the
                        // original did after this store in program order).
                        return Ok(self.alg.load(width, address));
                    }
                    if self.options.opaque_unprovable_load {
                        // Honest-opaque: this load's value is unknown, but the rest
                        // of the block (flags, independent regs) stays exact. Keyed
                        // ONLY by the instruction IP (a stable constant) — including
                        // the address expression would give the differential check's
                        // `intrinsic_key` two different hashes once a transform
                        // rewrites that address, seeding the unknown twice and
                        // inventing a mismatch. The IP uniquely names the load.
                        return Ok(self.alg.intrinsic(
                            width,
                            "unmodeled_aliased_load",
                            vec![self.k(Width::W64, self.current_ip)],
                        ));
                    }
                    return Err(Reason::Aliasing(
                        "load may alias or partially overlap an earlier store".into(),
                    ));
                }
                rel @ (Rel::Exact | Rel::Within(_)) => {
                    forwarded = Some((store.write.value.clone(), rel, store.derived));
                    break;
                }
            }
        }
        self.used_assumption |= skipped_by_assumption;
        for d in deferred {
            if !self.deferred.contains(&d) {
                self.deferred.push(d);
            }
        }
        if let Some((value, rel, derived)) = forwarded {
            self.inst_derived |= derived;
            let Rel::Within(shift) = rel else {
                return Ok(value);
            };
            let store_width = self.alg.width(&value);
            let bits = shift.cast_unsigned() * 8;
            let shifted = self.bin(BinOp::Shr, value, self.k(store_width, bits))?;
            return self.resize(Resize::Truncate, width, shifted);
        }
        let read = MemoryRead {
            address: address.clone(),
            width,
        };
        if !self.reads.contains(&read) {
            self.reads.push(read);
        }
        Ok(self.alg.load(width, address))
    }

    /// Resolves a load whose bytes come from more than one earlier store at the
    /// same base, newest store first. Returns `None` when any piece is not a
    /// whole power-of-two-sized field (so it has no `Width`), or when a store
    /// with an unrelatable base could reach the load -- both stay refusals.
    fn compose_overlapping_load(
        &mut self,
        address: &A::Expr,
        key: &MemKey<A::Expr>,
        width: Width,
    ) -> R<Option<A::Expr>> {
        let span = i64::from(width.bytes());
        // Byte ranges of the load, relative to its own start, still unaccounted.
        let mut open: Vec<(i64, i64)> = vec![(0, span)];
        // (offset in the load, length, source expression already shifted down)
        let mut pieces: Vec<(i64, i64, A::Expr)> = Vec::new();
        let mut derived = false;
        // Snapshot what the walk needs, so the composer can call `&mut self`
        // helpers (shift, resize) while iterating.
        let snapshot: Vec<(bool, i64, Width, A::Expr, bool)> = self
            .stores
            .iter()
            .map(|store| {
                (
                    key.sym == store.key.sym,
                    store.key.disp,
                    store.write.width,
                    store.write.value.clone(),
                    store.derived,
                )
            })
            .collect();
        for (same_base, disp, store_width, store_value, store_derived) in snapshot.iter().rev() {
            if open.is_empty() {
                break;
            }
            if !*same_base {
                // Cannot place it, so it might overlap anything still open.
                return Ok(None);
            }
            let (store_width, store_value) = (*store_width, store_value.clone());
            let lo = disp - key.disp;
            let hi = lo + i64::from(store_width.bytes());
            let mut next_open = Vec::new();
            for (begin, end) in open.drain(..) {
                let (cut_lo, cut_hi) = (begin.max(lo), end.min(hi));
                if cut_lo >= cut_hi {
                    next_open.push((begin, end));
                    continue;
                }
                // The covered slice must be a whole field to have a Width.
                let len = cut_hi - cut_lo;
                let Ok(bytes) = usize::try_from(len) else {
                    return Ok(None);
                };
                let Some(piece_width) = Width::from_bytes(bytes) else {
                    return Ok(None);
                };
                let shift = (cut_lo - lo).cast_unsigned() * 8;
                let value = if shift == 0 {
                    store_value.clone()
                } else {
                    self.bin(BinOp::Shr, store_value.clone(), self.k(store_width, shift))?
                };
                let value = self.resize(Resize::Truncate, piece_width, value)?;
                pieces.push((cut_lo, len, value));
                derived |= *store_derived;
                if begin < cut_lo {
                    next_open.push((begin, cut_lo));
                }
                if cut_hi < end {
                    next_open.push((cut_hi, end));
                }
            }
            open = next_open;
        }
        // Anything no store touched is block-entry memory: read it.
        for (begin, end) in std::mem::take(&mut open) {
            let len = end - begin;
            let Ok(bytes) = usize::try_from(len) else {
                return Ok(None);
            };
            let Some(piece_width) = Width::from_bytes(bytes) else {
                return Ok(None);
            };
            let at = if begin == 0 {
                address.clone()
            } else {
                self.bin(BinOp::Add, address.clone(), self.k(Width::W64, begin.cast_unsigned()))?
            };
            let read = MemoryRead {
                address: at.clone(),
                width: piece_width,
            };
            if !self.reads.contains(&read) {
                self.reads.push(read);
            }
            pieces.push((begin, len, self.alg.load(piece_width, at)));
        }
        // Place each piece at its bit offset and OR them together.
        let mut result: Option<A::Expr> = None;
        for (offset, _, value) in pieces {
            let wide = self.resize(Resize::ZeroExtend, width, value)?;
            let placed = if offset == 0 {
                wide
            } else {
                self.bin(BinOp::Shl, wide, self.k(width, offset.cast_unsigned() * 8))?
            };
            result = Some(match result {
                Some(acc) => self.bin(BinOp::Or, acc, placed)?,
                None => placed,
            });
        }
        self.inst_derived |= derived;
        Ok(result)
    }

    fn store_mem(&mut self, inst: &Instruction, value: A::Expr) -> R<()> {
        let (address, key) = self.mem_address(inst, true)?;
        self.store_at(address, key, value);
        Ok(())
    }

    fn store_at(&mut self, address: A::Expr, key: MemKey<A::Expr>, value: A::Expr) {
        let width = self.alg.width(&value);
        let derived = self.inst_derived;
        self.stores.push(StoreRec {
            key,
            derived,
            region: false,
            write: MemoryWrite {
                address,
                value,
                width,
            },
        });
    }

    /// Record a bulk write of symbolic length (`rep stos`/`movs`): a barrier that
    /// makes any later overlapping load unprovable, so stale stores under it never
    /// forward. Sound over-approximation of a region whose extent we do not track.
    fn clobber_region(&mut self, address: A::Expr, key: MemKey<A::Expr>) {
        let derived = self.inst_derived;
        let value = self
            .alg
            .intrinsic(Width::W8, "bulk_region_write", vec![self.k(Width::W64, self.current_ip)]);
        self.stores.push(StoreRec {
            key,
            derived,
            region: true,
            write: MemoryWrite {
                address,
                value,
                width: Width::W8,
            },
        });
    }

    /// Branch-free select: `cond` (an 8-bit 0/1) picks `if_true`, else `if_false`.
    /// Folds when `cond` is constant; otherwise the `xor`/`and`/`neg` mask idiom.
    fn select(
        &self,
        cond: A::Expr,
        if_true: A::Expr,
        if_false: A::Expr,
        width: Width,
    ) -> R<A::Expr> {
        if let Some(taken) = self.alg.as_const(&cond) {
            return Ok(if taken & 1 == 1 { if_true } else { if_false });
        }
        let wide = self.resize(Resize::ZeroExtend, width, cond)?;
        let mask = self.un(UnOp::Neg, wide)?;
        let diff = self.bin(BinOp::Xor, if_false.clone(), if_true)?;
        let picked = self.bin(BinOp::And, diff, mask)?;
        self.bin(BinOp::Xor, if_false, picked)
    }

    /// Address + alias key for an implicit pointer register (`[rdi]`/`[rsi]` in
    /// string ops), tracking a frame-pointer base as an entry-relative slot.
    fn reg_pointer(&self, reg: Register) -> R<(A::Expr, MemKey<A::Expr>)> {
        if let Some(off) = self.reg_frame_off(reg) {
            return self.stack_slot(off);
        }
        let base = self.read_reg(reg)?;
        let clean = !self.derived_reg(reg);
        Ok((
            base.clone(),
            MemKey {
                sym: Some(base),
                disp: 0,
                frame: false,
                clean,
                arg_in: false,
            },
        ))
    }

    /// All string ops (`stos`/`movs`/`lods`/`scas`/`cmps`/`ins`/`outs`), with or
    /// without a `rep`/`repe`/`repne` prefix. DF is assumed 0 (forward) — the ABI
    /// guarantee for compiler-emitted string ops. A *counted* rep (stos/movs/
    /// lods/ins/outs) runs exactly rcx times: writes become sound region
    /// clobbers and registers advance by `rcx*size`. A *conditional* rep
    /// (repe/repne scas/cmps) stops on a data value, so its pointers, rcx and
    /// flags become opaque. Port I/O (`ins`/`outs`) is a primitive: the value is
    /// opaque and the output is a sink.
    fn exec_string(&mut self, inst: &Instruction) -> R<()> {
        use StrKind::{Cmps, Ins, Lods, Movs, Outs, Scas, Stos};
        let mnem = inst.mnemonic();
        let (kind, size) = match mnem {
            Mnemonic::Stosb => (Stos, 1u64),
            Mnemonic::Stosw => (Stos, 2),
            Mnemonic::Stosd => (Stos, 4),
            Mnemonic::Stosq => (Stos, 8),
            Mnemonic::Movsb => (Movs, 1),
            Mnemonic::Movsw => (Movs, 2),
            Mnemonic::Movsd => (Movs, 4),
            Mnemonic::Movsq => (Movs, 8),
            Mnemonic::Lodsb => (Lods, 1),
            Mnemonic::Lodsw => (Lods, 2),
            Mnemonic::Lodsd => (Lods, 4),
            Mnemonic::Lodsq => (Lods, 8),
            Mnemonic::Scasb => (Scas, 1),
            Mnemonic::Scasw => (Scas, 2),
            Mnemonic::Scasd => (Scas, 4),
            Mnemonic::Scasq => (Scas, 8),
            Mnemonic::Cmpsb => (Cmps, 1),
            Mnemonic::Cmpsw => (Cmps, 2),
            Mnemonic::Cmpsd => (Cmps, 4),
            Mnemonic::Cmpsq => (Cmps, 8),
            Mnemonic::Insb => (Ins, 1),
            Mnemonic::Insw => (Ins, 2),
            Mnemonic::Insd => (Ins, 4),
            Mnemonic::Outsb => (Outs, 1),
            Mnemonic::Outsw => (Outs, 2),
            Mnemonic::Outsd => (Outs, 4),
            _ => return unsupported(format!("string op {mnem:?}")),
        };
        let width = Width::from_bytes(size as usize)
            .map_or_else(|| unsupported("string element width"), Ok)?;
        let rep = inst.has_rep_prefix() || inst.has_repe_prefix() || inst.has_repne_prefix();
        let acc = match width {
            Width::W8 => Register::AL,
            Width::W16 => Register::AX,
            Width::W32 => Register::EAX,
            Width::W64 => Register::RAX,
        };
        // A rep scas/cmps stops on a compare, so its post-state is data-dependent.
        let conditional = rep && matches!(kind, Scas | Cmps);

        // Memory effects and flags (per single element; rep writes clobber regions).
        match kind {
            Stos => {
                let (di, dik) = self.reg_pointer(Register::RDI)?;
                if rep {
                    self.clobber_region(di, dik);
                } else {
                    let v = self.read_reg(acc)?;
                    self.store_at(di, dik, v);
                }
            }
            Movs => {
                let (si, sik) = self.reg_pointer(Register::RSI)?;
                let (di, dik) = self.reg_pointer(Register::RDI)?;
                if rep {
                    self.clobber_region(di, dik);
                } else {
                    let v = self.load_at(si, &sik, width)?;
                    self.store_at(di, dik, v);
                }
            }
            Lods => {
                let (si, sik) = self.reg_pointer(Register::RSI)?;
                let v = if rep {
                    self.opaque(width, "rep_lods")
                } else {
                    self.load_at(si, &sik, width)?
                };
                self.write_reg(acc, v)?;
            }
            Ins => {
                // Value read from an I/O port (a primitive); write to [rdi].
                let (di, dik) = self.reg_pointer(Register::RDI)?;
                if rep {
                    self.clobber_region(di, dik);
                } else {
                    let v = self.opaque(width, "port_in");
                    self.store_at(di, dik, v);
                }
            }
            Outs => {
                // Read [rsi]; write to an I/O port (a sink -- no modeled effect).
                if !rep {
                    let (si, sik) = self.reg_pointer(Register::RSI)?;
                    let _ = self.load_at(si, &sik, width)?;
                }
            }
            Scas => {
                let (di, dik) = self.reg_pointer(Register::RDI)?;
                if conditional {
                    let _ = self.load_at(di, &dik, width)?;
                    self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
                } else {
                    let a = self.read_reg(acc)?;
                    let b = self.load_at(di, &dik, width)?;
                    let diff = self.bin(BinOp::Sub, a.clone(), b.clone())?;
                    self.set_flags(Arith::Sub, &a, &b, &diff, false);
                }
            }
            Cmps => {
                let (si, sik) = self.reg_pointer(Register::RSI)?;
                let (di, dik) = self.reg_pointer(Register::RDI)?;
                let a = self.load_at(si, &sik, width)?;
                let b = self.load_at(di, &dik, width)?;
                if conditional {
                    self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
                } else {
                    let diff = self.bin(BinOp::Sub, a.clone(), b.clone())?;
                    self.set_flags(Arith::Sub, &a, &b, &diff, false);
                }
            }
        }

        // Register post-state. rsi is advanced by lods/movs/cmps/outs; rdi by
        // stos/movs/scas/cmps/ins.
        let uses_si = matches!(kind, Movs | Lods | Cmps | Outs);
        let uses_di = matches!(kind, Stos | Movs | Scas | Cmps | Ins);
        let size_k = self.k(Width::W64, size);
        if conditional {
            // Data-dependent stop: pointers, rcx and flags are not statically known.
            if uses_si {
                let v = self.opaque(Width::W64, "rep_str_rsi");
                self.write_reg(Register::RSI, v)?;
            }
            if uses_di {
                let v = self.opaque(Width::W64, "rep_str_rdi");
                self.write_reg(Register::RDI, v)?;
            }
            let v = self.opaque(Width::W64, "rep_str_rcx");
            self.write_reg(Register::RCX, v)?;
        } else {
            if uses_si {
                self.advance_ptr(Register::RSI, rep, &size_k)?;
            }
            if uses_di {
                self.advance_ptr(Register::RDI, rep, &size_k)?;
            }
            if rep {
                self.write_reg(Register::RCX, self.k(Width::W64, 0))?;
            }
        }
        if rep {
            self.used_assumption = true; // DF=0 assumed
        }
        Ok(())
    }

    /// An opaque value keyed to the current instruction site (stable across a
    /// recovered/recompiled pair, distinct between sites).
    fn opaque(&self, width: Width, tag: &str) -> A::Expr {
        self.alg
            .intrinsic(width, tag, vec![self.k(Width::W64, self.current_ip)])
    }

    /// Advance a string pointer forward: by `rcx * size` for a `rep`, else `size`.
    fn advance_ptr(&mut self, reg: Register, rep: bool, size_k: &A::Expr) -> R<()> {
        let base = self.read_reg(reg)?;
        let delta = if rep {
            let rcx = self.read_reg(Register::RCX)?;
            self.bin(BinOp::Mul, rcx, size_k.clone())?
        } else {
            size_k.clone()
        };
        let next = self.bin(BinOp::Add, base, delta)?;
        self.write_reg(reg, next)
    }

    fn read_operand(&mut self, inst: &Instruction, index: u32, width: Width) -> R<A::Expr> {
        match inst.op_kind(index) {
            OpKind::Register => {
                let value = self.read_reg(inst.op_register(index))?;
                if self.alg.width(&value) != width {
                    return unsupported("operand width mismatch");
                }
                Ok(value)
            }
            OpKind::Memory => self.load_mem(inst, width),
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => Ok(self.k(width, inst.immediate(index))),
            kind => unsupported(format!("operand {index} kind {kind:?}")),
        }
    }

    fn write_operand(&mut self, inst: &Instruction, index: u32, value: A::Expr) -> R<()> {
        match inst.op_kind(index) {
            OpKind::Register => self.write_reg(inst.op_register(index), value),
            OpKind::Memory => self.store_mem(inst, value),
            kind => unsupported(format!("destination operand {index} kind {kind:?}")),
        }
    }

    fn set_flag(&mut self, flag: Flag, value: A::Expr) {
        self.flags.insert(flag, FlagState::Value(value));
    }

    fn clobber(&mut self, flags: &[Flag]) {
        for flag in flags {
            self.flags.insert(*flag, FlagState::Clobbered);
        }
    }

    /// The architectural bit position of each modeled flag in the rflags word.
    const RFLAGS_BITS: [(Flag, u8); 6] = [
        (Flag::Cf, 0),
        (Flag::Pf, 2),
        (Flag::Af, 4),
        (Flag::Zf, 6),
        (Flag::Sf, 7),
        (Flag::Of, 11),
    ];

    /// Pack the live modeled flags into an rflags word at their bit positions.
    /// Used by `pushf`. The constant base is bit 1 (reserved, always 1) PLUS bit 9
    /// (IF, the interrupt flag): user-mode code cannot clear IF, so on real silicon
    /// a pushf always has IF=1 (rflags base 0x202). VMProtect folds the pushf'd word
    /// into its VM key/decode, so a missing IF bit corrupts every downstream value.
    fn pack_rflags(&mut self) -> R<A::Expr> {
        let mut acc = self.k(Width::W64, 0x202);
        for (flag, bit) in Self::RFLAGS_BITS {
            let fv = self.flag_value(flag)?;
            let fv64 = self.resize(Resize::ZeroExtend, Width::W64, fv)?;
            let shifted = self.bin(BinOp::Shl, fv64, self.k(Width::W64, u64::from(bit)))?;
            acc = self.bin(BinOp::Or, acc, shifted)?;
        }
        Ok(acc)
    }

    /// Restore each modeled flag from its bit of `word`. Used by `popf`.
    fn unpack_rflags(&mut self, word: &A::Expr) -> R<()> {
        for (flag, bit) in Self::RFLAGS_BITS {
            let shifted = self.bin(BinOp::Shr, word.clone(), self.k(Width::W64, u64::from(bit)))?;
            let masked = self.bin(BinOp::And, shifted, self.k(Width::W64, 1))?;
            let flag8 = self.resize(Resize::Truncate, Width::W8, masked)?;
            self.set_flag(flag, flag8);
        }
        Ok(())
    }

    fn flag_value(&self, flag: Flag) -> R<A::Expr> {
        match self.flags.get(&flag) {
            Some(FlagState::Value(value)) => Ok(value.clone()),
            Some(FlagState::Clobbered) if self.free_clobbered_flags => {
                // The flag's computation was not modeled, so its value is
                // unknown -- a free term over-approximates it, which is sound
                // for a selection and strictly better than refusing the block.
                Ok(self.alg.intrinsic(
                    Width::W8,
                    &format!("unmodeled_flag_{}", flag.name()),
                    vec![self.k(Width::W64, self.current_ip)],
                ))
            }
            Some(FlagState::Clobbered) => {
                unsupported(format!("{flag:?} is not modeled at this point"))
            }
            None => Ok(self.alg.input(Width::W8, &format!("{}_in", flag.name()))),
        }
    }

    fn condition(&self, cc: ConditionCode) -> R<A::Expr> {
        let one = self.k(Width::W8, 1);
        let not = |e: A::Expr| self.bin(BinOp::Xor, e, one.clone());
        let or = |a: A::Expr, b: A::Expr| self.bin(BinOp::Or, a, b);
        let lt = || {
            self.bin(
                BinOp::Xor,
                self.flag_value(Flag::Sf)?,
                self.flag_value(Flag::Of)?,
            )
        };
        let f = |flag: Flag| self.flag_value(flag);
        match cc {
            ConditionCode::o => f(Flag::Of),
            ConditionCode::no => not(f(Flag::Of)?),
            ConditionCode::b => f(Flag::Cf),
            ConditionCode::ae => not(f(Flag::Cf)?),
            ConditionCode::e => f(Flag::Zf),
            ConditionCode::ne => not(f(Flag::Zf)?),
            ConditionCode::be => or(f(Flag::Cf)?, f(Flag::Zf)?),
            ConditionCode::a => not(or(f(Flag::Cf)?, f(Flag::Zf)?)?),
            ConditionCode::s => f(Flag::Sf),
            ConditionCode::ns => not(f(Flag::Sf)?),
            ConditionCode::p => f(Flag::Pf),
            ConditionCode::np => not(f(Flag::Pf)?),
            ConditionCode::l => lt(),
            ConditionCode::ge => not(lt()?),
            ConditionCode::le => or(f(Flag::Zf)?, lt()?),
            ConditionCode::g => not(or(f(Flag::Zf)?, lt()?)?),
            ConditionCode::None => unsupported("no condition code"),
        }
    }

    fn set_carry_flags(
        &mut self,
        tag: &str,
        a: &A::Expr,
        b: &A::Expr,
        cin: &A::Expr,
        result: &A::Expr,
    ) {
        let w8 = Width::W8;
        let ops = || vec![a.clone(), b.clone(), cin.clone()];
        let zf = self.alg.intrinsic(w8, "zf", vec![result.clone()]);
        let sf = self.alg.intrinsic(w8, "sf", vec![result.clone()]);
        let pf = self.alg.intrinsic(w8, "pf", vec![result.clone()]);
        let cf = self.alg.intrinsic(w8, &format!("cf_{tag}"), ops());
        let of = self.alg.intrinsic(w8, &format!("of_{tag}"), ops());
        let af = self.alg.intrinsic(w8, &format!("af_{tag}"), ops());
        for (flag, value) in [
            (Flag::Zf, zf),
            (Flag::Sf, sf),
            (Flag::Pf, pf),
            (Flag::Cf, cf),
            (Flag::Of, of),
            (Flag::Af, af),
        ] {
            self.set_flag(flag, value);
        }
    }

    fn set_flags(
        &mut self,
        kind: Arith,
        a: &A::Expr,
        b: &A::Expr,
        result: &A::Expr,
        keep_cf: bool,
    ) {
        let w8 = Width::W8;
        let res = || vec![result.clone()];
        let flag = |name: &str, args: Vec<A::Expr>| self.alg.intrinsic(w8, name, args);
        let zf = flag("zf", res());
        let sf = flag("sf", res());
        let pf = flag("pf", res());
        let ops = || vec![a.clone(), b.clone()];
        let (cf, of, af) = match kind {
            Arith::Add => (
                Some(flag("cf_add", ops())),
                flag("of_add", ops()),
                Some(flag("af_add", ops())),
            ),
            Arith::Sub => (
                Some(flag("cf_sub", ops())),
                flag("of_sub", ops()),
                Some(flag("af_sub", ops())),
            ),
            Arith::Logic => (Some(self.k(w8, 0)), self.k(w8, 0), None),
        };
        self.set_flag(Flag::Zf, zf);
        self.set_flag(Flag::Sf, sf);
        self.set_flag(Flag::Pf, pf);
        self.set_flag(Flag::Of, of);
        if !keep_cf && let Some(cf) = cf {
            self.set_flag(Flag::Cf, cf);
        }
        match af {
            Some(af) => self.set_flag(Flag::Af, af),
            None => self.clobber(&[Flag::Af]),
        }
    }

    #[allow(clippy::too_many_lines)]
    /// Graceful degradation for an instruction the lifter does not model: mark
    /// exactly the state it writes (the EFLAGS in `rflags_modified`, and its
    /// written registers) as honestly opaque, and preserve everything else —
    /// so a `cmp`/`test` whose flag the instruction does not touch (e.g. any
    /// SSE/x87 op, `cli`) survives, and the block lifts instead of being refused.
    /// Writes are read from iced's authoritative instruction info, so this is a
    /// faithful over-approximation. Refuses only when the instruction writes
    /// memory (an opaque store to an unknown address would desync the memory
    /// model) or the stack pointer. Opt-in; never on a proof path.
    fn degrade_unmodeled(&mut self, inst: &Instruction) -> R<()> {
        let writes = |a: OpAccess| {
            matches!(
                a,
                OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            )
        };
        let (mem_write, regs) = {
            let info = self.info.info(inst);
            let mem_write = info.used_memory().iter().any(|m| writes(m.access()));
            let regs: Vec<Register> = info
                .used_registers()
                .iter()
                .filter(|u| writes(u.access()))
                .map(iced_x86::UsedRegister::register)
                .collect();
            (mem_write, regs)
        };
        if mem_write {
            // The instruction WRITES memory but we don't model its value. Emit an
            // OPAQUE store (`unmodeled_store(ip)`) to the destination instead of
            // refusing the whole block: the write happens, its value is honestly
            // unknown. If the destination address itself can't be formed (e.g. a
            // segment base), fall back to refusing.
            let ip_v = self.k(Width::W64, self.current_ip);
            let width = match inst.memory_size().size() {
                1 => Width::W8,
                2 => Width::W16,
                4 => Width::W32,
                _ => Width::W64,
            };
            let v = self.alg.intrinsic(width, "unmodeled_store", vec![ip_v]);
            if self.store_mem(inst, v).is_err() {
                return unsupported(format!("unmodeled `{:?}` writes memory", inst.mnemonic()));
            }
        }
        let modified = inst.rflags_modified();
        for (bit, flag) in [
            (RflagsBits::CF, Flag::Cf),
            (RflagsBits::PF, Flag::Pf),
            (RflagsBits::AF, Flag::Af),
            (RflagsBits::ZF, Flag::Zf),
            (RflagsBits::SF, Flag::Sf),
            (RflagsBits::OF, Flag::Of),
        ] {
            if modified & bit != 0 {
                self.clobber(&[flag]);
            }
        }
        let ip = self.k(Width::W64, self.current_ip);
        for reg in regs {
            if reg == Register::RSP {
                return unsupported(format!("unmodeled `{:?}` writes rsp", inst.mnemonic()));
            }
            if let Ok((_, width, _)) = gpr_info(reg) {
                let v = self
                    .alg
                    .intrinsic(width, &format!("unmodeled_{reg:?}"), vec![ip.clone()]);
                self.write_reg(reg, v)?;
            } else if reg.is_xmm() && self.options.model_xmm {
                let idx = (reg as usize).wrapping_sub(Register::XMM0 as usize);
                if idx < 16 {
                    let lo = self.alg.intrinsic(Width::W64, "unmodeled_xmm_lo", vec![ip.clone()]);
                    let hi = self.alg.intrinsic(Width::W64, "unmodeled_xmm_hi", vec![ip.clone()]);
                    self.set_xmm(idx, lo, hi);
                }
            }
        }
        Ok(())
    }

    fn exec(&mut self, inst: &Instruction) -> R<()> {
        // A `lock` prefix only guarantees atomicity; the data effect equals the
        // unprefixed read-modify-write in this straight-line lift, so lift the
        // base operation. `rep`/`repne` are handled in the string-op arms below;
        // any other prefixed form still falls through to its base arm or the
        // default refusal.
        let mnemonic = inst.mnemonic();
        if self.options.assume_stack_disjoint {
            self.inst_derived = self.reads_derived(inst, mnemonic);
        }
        self.current_ip = inst.ip();
        // String ops (`stos`/`movs`, with or without `rep`) are dispatched here
        // because iced shares `Movsd` with the SSE scalar form; the string-ness
        // check disambiguates before the mnemonic match.
        if inst.is_string_instruction() {
            return self.exec_string(inst);
        }
        match mnemonic {
            Mnemonic::Nop => Ok(()),
            // AH = the low FLAGS byte: SF ZF 0 AF 0 PF 1 CF (bit 7..0). Composed
            // from the modeled flags (matching the emulator) so the flag image a
            // protector folds into its key stays concrete, not an opaque term.
            Mnemonic::Lahf => {
                let w8 = Width::W8;
                let bit = |s: &Self, f: Flag, pos: u64| -> R<A::Expr> {
                    let v = s.flag_value(f)?;
                    s.bin(BinOp::Shl, v, s.k(w8, pos))
                };
                let sf = bit(self, Flag::Sf, 7)?;
                let zf = bit(self, Flag::Zf, 6)?;
                let af = bit(self, Flag::Af, 4)?;
                let pf = bit(self, Flag::Pf, 2)?;
                let cf = self.flag_value(Flag::Cf)?;
                let one = self.alg.constant(w8, 2); // bit 1 is always set
                let mut value = cf;
                for part in [one, pf, af, zf, sf] {
                    value = self.bin(BinOp::Or, value, part)?;
                }
                self.write_reg(Register::AH, value)
            }
            // DF is not modeled; `exec_string` assumes DF=0 (the ABI default for
            // compiler-emitted string ops) and flags the block as assumption-using.
            // `cld` is therefore a no-op; `std` (backward) is refused rather than
            // silently mis-advancing a pointer under the DF=0 assumption.
            Mnemonic::Cld => Ok(()),
            Mnemonic::Std => unsupported("std: backward string direction not modeled"),
            Mnemonic::Mov => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let value = self.read_operand(inst, 1, width)?;
                self.write_operand(inst, 0, value)?;
                if width == Width::W64 {
                    self.track_frame_reg(inst, Mnemonic::Mov)?;
                }
                Ok(())
            }
            Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd => {
                Self::expect_ops(inst, 2)?;
                let dst = Self::operand_width(inst, 0)?;
                let src = Self::operand_width(inst, 1)?;
                if src.bits() > dst.bits() {
                    return unsupported("source wider than destination");
                }
                let value = self.read_operand(inst, 1, src)?;
                let kind = if mnemonic == Mnemonic::Movzx {
                    Resize::ZeroExtend
                } else {
                    Resize::SignExtend
                };
                let value = self.resize(kind, dst, value)?;
                self.write_operand(inst, 0, value)
            }
            Mnemonic::Lea => {
                Self::expect_ops(inst, 2)?;
                if inst.op_kind(1) != OpKind::Memory {
                    return unsupported("lea without memory operand");
                }
                let dst = Self::operand_width(inst, 0)?;
                let (address, _) = self.mem_address(inst, false)?;
                let value = self.resize(Resize::Truncate, dst, address)?;
                self.write_operand(inst, 0, value)?;
                if dst == Width::W64 {
                    self.track_frame_reg(inst, Mnemonic::Lea)?;
                }
                Ok(())
            }
            Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Cmp
            | Mnemonic::Test => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let a = self.read_operand(inst, 0, width)?;
                let b = self.read_operand(inst, 1, width)?;
                let (op, kind) = match mnemonic {
                    Mnemonic::Add => (BinOp::Add, Arith::Add),
                    Mnemonic::Sub | Mnemonic::Cmp => (BinOp::Sub, Arith::Sub),
                    Mnemonic::And | Mnemonic::Test => (BinOp::And, Arith::Logic),
                    Mnemonic::Or => (BinOp::Or, Arith::Logic),
                    _ => (BinOp::Xor, Arith::Logic),
                };
                let result = self.bin(op, a.clone(), b.clone())?;
                self.set_flags(kind, &a, &b, &result, false);
                if matches!(mnemonic, Mnemonic::Cmp | Mnemonic::Test) {
                    return Ok(());
                }
                let prev_rsp = self.rsp_off;
                self.write_operand(inst, 0, result)?;
                let adjusts_rsp = matches!(mnemonic, Mnemonic::Add | Mnemonic::Sub)
                    && inst.op_kind(0) == OpKind::Register
                    && inst.op_register(0) == Register::RSP
                    && matches!(
                        inst.op_kind(1),
                        OpKind::Immediate8to64 | OpKind::Immediate32to64
                    );
                if adjusts_rsp && let Some(prev) = prev_rsp {
                    let imm = inst.immediate(1).cast_signed();
                    let delta = if mnemonic == Mnemonic::Add {
                        Some(imm)
                    } else {
                        imm.checked_neg()
                    };
                    if let Some(off) = delta.and_then(|d| prev.checked_add(d)) {
                        self.set_rsp(off)?;
                    }
                }
                Ok(())
            }
            Mnemonic::Adc | Mnemonic::Sbb => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let a = self.read_operand(inst, 0, width)?;
                let b = self.read_operand(inst, 1, width)?;
                let cin = self.flag_value(Flag::Cf)?;
                let carry = self.resize(Resize::ZeroExtend, width, cin.clone())?;
                let (op, tag) = if mnemonic == Mnemonic::Adc {
                    (BinOp::Add, "adc")
                } else {
                    (BinOp::Sub, "sbb")
                };
                let partial = self.bin(op, a.clone(), b.clone())?;
                let result = self.bin(op, partial, carry)?;
                self.set_carry_flags(tag, &a, &b, &cin, &result);
                self.write_operand(inst, 0, result)
            }
            // RFLAGS holds bits this lifter does not model (TF, IF, DF and the
            // reserved ones), so the pushed value is not a function of the six
            // flags it does track. Pushing a free term asserts nothing about it,
            // which keeps DF unobservable and `cld`/`std` sound no-ops above.
            // The site's IP is an argument so two `pushfq` sites are distinct
            // terms while the same site is equal to itself across a recovered /
            // recompiled pair.
            // Store a FAITHFUL rflags word (the live flag bits packed at their
            // architectural positions) rather than an opaque term, so a matching
            // `popf` can restore the exact flags — VMProtect brackets junk that
            // clobbers flags with `pushf`/`popf`, and this round-trips them.
            Mnemonic::Pushfq => {
                let width = Width::W64;
                let value = self.pack_rflags()?;
                let off = self
                    .tracked_rsp()?
                    .checked_sub(i64::from(width.bytes()))
                    .map_or_else(|| unsupported("rsp offset overflow"), Ok)?;
                let (address, key) = self.stack_slot(off)?;
                self.set_rsp(off)?;
                self.store_at(address, key, value);
                Ok(())
            }
            // Restore each modeled flag from its bit of the loaded word. When the
            // word is the one a prior `pushf` stored (store-to-load forwarded),
            // the flags are recovered exactly; otherwise each bit is an honest
            // function of whatever value the stack slot holds.
            Mnemonic::Popfq => {
                let width = Width::W64;
                let off = self.tracked_rsp()?;
                let (address, key) = self.stack_slot(off)?;
                let word = self.load_at(address, &key, width)?;
                let new = off
                    .checked_add(i64::from(width.bytes()))
                    .map_or_else(|| unsupported("rsp offset overflow"), Ok)?;
                self.set_rsp(new)?;
                self.unpack_rflags(&word)?;
                Ok(())
            }
            Mnemonic::Push => {
                Self::expect_ops(inst, 1)?;
                let width = Self::stack_width(inst, true)?;
                let value = self.read_operand(inst, 0, width)?;
                let off = self
                    .tracked_rsp()?
                    .checked_sub(i64::from(width.bytes()))
                    .map_or_else(|| unsupported("rsp offset overflow"), Ok)?;
                let (address, key) = self.stack_slot(off)?;
                self.set_rsp(off)?;
                self.store_at(address, key, value);
                Ok(())
            }
            Mnemonic::Pop => {
                Self::expect_ops(inst, 1)?;
                let width = Self::stack_width(inst, false)?;
                if Self::operand_width(inst, 0)? != width {
                    return unsupported("pop operand width mismatch");
                }
                let off = self.tracked_rsp()?;
                let (address, key) = self.stack_slot(off)?;
                let value = self.load_at(address, &key, width)?;
                let new = off
                    .checked_add(i64::from(width.bytes()))
                    .map_or_else(|| unsupported("rsp offset overflow"), Ok)?;
                self.set_rsp(new)?;
                self.write_operand(inst, 0, value)
            }
            // `leave` == `mov rsp, rbp; pop rbp`. Restoring rsp needs the frame
            // pointer to be tracked; the pop then reads the saved rbp.
            Mnemonic::Leave => {
                let off = self
                    .reg_frame_off(Register::RBP)
                    .map_or_else(|| unsupported("leave: rbp is not a tracked frame pointer"), Ok)?;
                self.set_rsp(off)?;
                let (address, key) = self.stack_slot(off)?;
                let value = self.load_at(address, &key, Width::W64)?;
                let new = off
                    .checked_add(8)
                    .map_or_else(|| unsupported("rsp offset overflow"), Ok)?;
                self.set_rsp(new)?;
                self.write_reg(Register::RBP, value)
            }
            m if Self::is_cmov(m) => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                // Only the condition read may use a free term for a clobbered
                // flag; everything after it is back to the strict rule.
                self.free_clobbered_flags = true;
                let cond = self.condition(inst.condition_code());
                self.free_clobbered_flags = false;
                let cond = cond?;
                let src = self.read_operand(inst, 1, width)?;
                let dst = self.read_operand(inst, 0, width)?;
                let result = if let Some(taken) = self.alg.as_const(&cond) {
                    if taken & 1 == 1 { src } else { dst }
                } else {
                    let wide = self.resize(Resize::ZeroExtend, width, cond)?;
                    let mask = self.un(UnOp::Neg, wide)?;
                    let diff = self.bin(BinOp::Xor, dst.clone(), src)?;
                    let picked = self.bin(BinOp::And, diff, mask)?;
                    self.bin(BinOp::Xor, dst, picked)?
                };
                self.write_operand(inst, 0, result)
            }
            m if Self::is_setcc(m) => {
                Self::expect_ops(inst, 1)?;
                self.free_clobbered_flags = true;
                let cond = self.condition(inst.condition_code());
                self.free_clobbered_flags = false;
                self.write_operand(inst, 0, cond?)
            }
            Mnemonic::Mul | Mnemonic::Div | Mnemonic::Idiv => self.exec_wide(inst, mnemonic),
            Mnemonic::Imul => {
                let (a, b) = match inst.op_count() {
                    2 => {
                        let width = Self::operand_width(inst, 0)?;
                        (
                            self.read_operand(inst, 0, width)?,
                            self.read_operand(inst, 1, width)?,
                        )
                    }
                    3 => {
                        let width = Self::operand_width(inst, 0)?;
                        (
                            self.read_operand(inst, 1, width)?,
                            self.read_operand(inst, 2, width)?,
                        )
                    }
                    1 => return self.exec_wide(inst, mnemonic),
                    _ => return unsupported("imul operand count"),
                };
                let result = self.bin(BinOp::Mul, a, b)?;
                self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Not => {
                Self::expect_ops(inst, 1)?;
                let width = Self::operand_width(inst, 0)?;
                let value = self.read_operand(inst, 0, width)?;
                let result = self.un(UnOp::Not, value)?;
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Neg => {
                Self::expect_ops(inst, 1)?;
                let width = Self::operand_width(inst, 0)?;
                let value = self.read_operand(inst, 0, width)?;
                let result = self.un(UnOp::Neg, value.clone())?;
                let zero = self.k(width, 0);
                self.set_flags(Arith::Sub, &zero, &value, &result, false);
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Inc | Mnemonic::Dec => {
                Self::expect_ops(inst, 1)?;
                let width = Self::operand_width(inst, 0)?;
                let value = self.read_operand(inst, 0, width)?;
                let one = self.k(width, 1);
                let (op, kind) = if mnemonic == Mnemonic::Inc {
                    (BinOp::Add, Arith::Add)
                } else {
                    (BinOp::Sub, Arith::Sub)
                };
                let result = self.bin(op, value.clone(), one.clone())?;
                self.set_flags(kind, &value, &one, &result, true);
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Shl
            | Mnemonic::Sal
            | Mnemonic::Shr
            | Mnemonic::Sar
            | Mnemonic::Rol
            | Mnemonic::Ror => self.exec_shift(inst, mnemonic),
            Mnemonic::Xchg => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let a = self.read_operand(inst, 0, width)?;
                let b = self.read_operand(inst, 1, width)?;
                if inst.op_kind(0) == OpKind::Memory {
                    self.write_operand(inst, 0, b)?;
                    self.write_operand(inst, 1, a)
                } else {
                    self.write_operand(inst, 1, a)?;
                    self.write_operand(inst, 0, b)
                }
            }
            Mnemonic::Cbw | Mnemonic::Cwde | Mnemonic::Cdqe => {
                Self::expect_ops(inst, 0)?;
                let (src, dst) = match mnemonic {
                    Mnemonic::Cbw => (Register::AL, Register::AX),
                    Mnemonic::Cwde => (Register::AX, Register::EAX),
                    _ => (Register::EAX, Register::RAX),
                };
                let width = gpr_info(dst)?.1;
                let value = self.read_reg(src)?;
                let value = self.resize(Resize::SignExtend, width, value)?;
                self.write_reg(dst, value)
            }
            Mnemonic::Cwd | Mnemonic::Cdq | Mnemonic::Cqo => {
                Self::expect_ops(inst, 0)?;
                let (src, dst) = match mnemonic {
                    Mnemonic::Cwd => (Register::AX, Register::DX),
                    Mnemonic::Cdq => (Register::EAX, Register::EDX),
                    _ => (Register::RAX, Register::RDX),
                };
                let width = gpr_info(src)?.1;
                let value = self.read_reg(src)?;
                let fill = self.bin(
                    BinOp::Sar,
                    value,
                    self.k(width, u64::from(width.bits() - 1)),
                )?;
                self.write_reg(dst, fill)
            }
            Mnemonic::Cpuid => {
                // Anti-analysis / integrity probe inside VMProtect's VM. Model a
                // fixed CPU identity (zeros) so the obfuscation wrapping it folds and
                // the follow proceeds; a protected computation does not depend on the
                // host CPUID. Writing a 32-bit reg zero-extends to the full 64.
                Self::expect_ops(inst, 0)?;
                for r in [Register::EAX, Register::EBX, Register::ECX, Register::EDX] {
                    self.write_reg(r, self.k(Width::W32, 0))?;
                }
                Ok(())
            }
            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                self.exec_bit_test(inst, mnemonic)
            }
            Mnemonic::Bsf | Mnemonic::Bsr => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                if width == Width::W8 || inst.op_kind(0) != OpKind::Register {
                    return unsupported("bsf/bsr destination form");
                }
                let src = self.read_operand(inst, 1, width)?;
                // The destination is left UNCHANGED when the source is zero (ZF=1),
                // per silicon convention (the "undefined" result is the old value).
                // Model it as `src==0 ? old_dest : bsf/bsr(src)` so a concrete zero
                // source folds to the prior value instead of an opaque intrinsic.
                let old = self.read_operand(inst, 0, width)?;
                let name = if mnemonic == Mnemonic::Bsf {
                    "bsf"
                } else {
                    "bsr"
                };
                let index = self.alg.intrinsic(width, name, vec![src.clone()]);
                let zf = self.alg.intrinsic(Width::W8, "zf", vec![src]);
                let result = self.select(zf.clone(), old, index.clone(), width)?;
                // Silicon flag image (native probe), matching the emulator: after
                // BSF/BSR, CF/OF/AF/SF are cleared and, for a NON-ZERO source, PF =
                // parity of the bit-index result. For a ZERO source every status bit
                // but ZF is undefined and resolves to 0 (so PF=0, not parity of the
                // preserved destination). VMProtect folds the pushf'd flags into its
                // key, so these must be defined (not clobbered) or it goes opaque.
                let zero8 = self.alg.constant(Width::W8, 0);
                let pf_idx = self.alg.intrinsic(Width::W8, "pf", vec![index.clone()]);
                let pf = self.select(zf.clone(), zero8.clone(), pf_idx, Width::W8)?;
                self.set_flag(Flag::Cf, zero8.clone());
                self.set_flag(Flag::Of, zero8.clone());
                self.set_flag(Flag::Af, zero8.clone());
                self.set_flag(Flag::Sf, zero8);
                self.set_flag(Flag::Pf, pf);
                self.set_flag(Flag::Zf, zf.clone());
                // A zero source leaves the destination UNCHANGED. For a 32-bit
                // destination an ordinary write zero-extends to 64 bits, which
                // would clobber the upper half the silicon preserves; so apply
                // the select across the FULL 64-bit parent register instead.
                if width == Width::W32 {
                    let dst64 = inst.op_register(0).full_register();
                    let full_old = self.read_reg(dst64)?;
                    let zext = self.resize(Resize::ZeroExtend, Width::W64, index)?;
                    let full = self.select(zf, full_old, zext, Width::W64)?;
                    self.write_reg(dst64, full)
                } else {
                    self.write_operand(inst, 0, result)
                }
            }
            Mnemonic::Shld | Mnemonic::Shrd => {
                self.exec_double_shift(inst, mnemonic == Mnemonic::Shld)
            }
            Mnemonic::Rcl | Mnemonic::Rcr => {
                self.exec_rotate_carry(inst, mnemonic == Mnemonic::Rcl)
            }
            Mnemonic::Bswap => {
                Self::expect_ops(inst, 1)?;
                if inst.op_kind(0) != OpKind::Register {
                    return unsupported("bswap non-register operand");
                }
                let width = Self::operand_width(inst, 0)?;
                let value = self.read_operand(inst, 0, width)?;
                // 16-bit `bswap` has an architecturally UNDEFINED result. An
                // unknown function of the operand is the exact model: the
                // hardware's result is some deterministic function of it, and a
                // free intrinsic over-approximates every such function. The
                // protector's mutation engine emits these as junk, where
                // nothing reads the destination -- but a reader is served a
                // free value rather than a wrong one, so this is sound either
                // way, and strictly more permissive than refusing the block.
                let result = if matches!(width, Width::W32 | Width::W64) {
                    self.byte_reverse(width, value)?
                } else {
                    self.alg.intrinsic(width, "undefined_bswap16", vec![value])
                };
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Xadd => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let dst = self.read_operand(inst, 0, width)?;
                let src = self.read_operand(inst, 1, width)?;
                let sum = self.bin(BinOp::Add, dst.clone(), src.clone())?;
                self.set_flags(Arith::Add, &dst, &src, &sum, false);
                // src (always a register) takes the old destination; dest takes the sum.
                // When dest is memory its address is formed from pre-write registers, so
                // store first; a register dest may alias src, so write src first.
                if inst.op_kind(0) == OpKind::Memory {
                    self.write_operand(inst, 0, sum)?;
                    self.write_operand(inst, 1, dst)
                } else {
                    self.write_operand(inst, 1, dst)?;
                    self.write_operand(inst, 0, sum)
                }
            }
            // cmpxchg DEST, SRC: compare the accumulator with DEST; equal ->
            // DEST=SRC, else accumulator=DEST. Flags set as (acc - DEST). Modeled
            // branch-free with `select` on ZF.
            Mnemonic::Cmpxchg => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let acc_reg = match width {
                    Width::W8 => Register::AL,
                    Width::W16 => Register::AX,
                    Width::W32 => Register::EAX,
                    Width::W64 => Register::RAX,
                };
                let temp = self.read_operand(inst, 0, width)?;
                let acc = self.read_reg(acc_reg)?;
                let src = self.read_operand(inst, 1, width)?;
                let diff = self.bin(BinOp::Sub, acc.clone(), temp.clone())?;
                self.set_flags(Arith::Sub, &acc, &temp, &diff, false);
                let eq = self.flag_value(Flag::Zf)?;
                let new_dst = self.select(eq.clone(), src, temp.clone(), width)?;
                let new_acc = self.select(eq, acc, temp, width)?;
                // Memory dest: its address uses pre-write registers, so store it
                // first. Register dest: write the accumulator first so a dest that
                // IS the accumulator ends with the destination value.
                if inst.op_kind(0) == OpKind::Memory {
                    self.write_operand(inst, 0, new_dst)?;
                    self.write_reg(acc_reg, new_acc)
                } else {
                    self.write_reg(acc_reg, new_acc)?;
                    self.write_operand(inst, 0, new_dst)
                }
            }
            // cmpxchg16b [m]: compare rdx:rax with the 128-bit [m]; equal ->
            // [m]=rcx:rbx, else rdx:rax=[m]. Modeled as two 64-bit halves.
            Mnemonic::Cmpxchg16b => {
                Self::expect_ops(inst, 1)?;
                if inst.op_kind(0) != OpKind::Memory {
                    return unsupported("cmpxchg16b non-memory operand");
                }
                let (addr, key) = self.mem_address(inst, true)?;
                let lo = self.load_at(addr.clone(), &key, Width::W64)?;
                let hi_addr = self.bin(BinOp::Add, addr.clone(), self.k(Width::W64, 8))?;
                let hi_key = MemKey {
                    sym: key.sym.clone(),
                    disp: key.disp.wrapping_add(8),
                    frame: key.frame,
                    clean: key.clean,
                    arg_in: false,
                };
                let hi = self.load_at(hi_addr.clone(), &hi_key, Width::W64)?;
                let (rax, rdx) = (self.read_reg(Register::RAX)?, self.read_reg(Register::RDX)?);
                let (rbx, rcx) = (self.read_reg(Register::RBX)?, self.read_reg(Register::RCX)?);
                // eq = (lo == rax) & (hi == rdx)
                let xlo = self.bin(BinOp::Xor, lo.clone(), rax.clone())?;
                let xhi = self.bin(BinOp::Xor, hi.clone(), rdx.clone())?;
                let zlo = self.alg.intrinsic(Width::W8, "zf", vec![xlo]);
                let zhi = self.alg.intrinsic(Width::W8, "zf", vec![xhi]);
                let eq = self.bin(BinOp::And, zlo, zhi)?;
                let new_lo = self.select(eq.clone(), rbx, lo.clone(), Width::W64)?;
                let new_hi = self.select(eq.clone(), rcx, hi.clone(), Width::W64)?;
                let new_rax = self.select(eq.clone(), rax, lo, Width::W64)?;
                let new_rdx = self.select(eq.clone(), rdx, hi, Width::W64)?;
                self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Sf, Flag::Of]);
                self.set_flag(Flag::Zf, eq);
                // Memory first (address from pre-write registers), then the regs.
                self.store_at(addr, key, new_lo);
                self.store_at(hi_addr, hi_key, new_hi);
                self.write_reg(Register::RAX, new_rax)?;
                self.write_reg(Register::RDX, new_rdx)
            }
            Mnemonic::Stc | Mnemonic::Clc | Mnemonic::Cmc => {
                Self::expect_ops(inst, 0)?;
                let cf = match mnemonic {
                    Mnemonic::Stc => self.k(Width::W8, 1),
                    Mnemonic::Clc => self.k(Width::W8, 0),
                    // cmc complements the entry/current carry; fails closed if CF is clobbered.
                    _ => {
                        let cur = self.flag_value(Flag::Cf)?;
                        self.bin(BinOp::Xor, cur, self.k(Width::W8, 1))?
                    }
                };
                self.set_flag(Flag::Cf, cf);
                Ok(())
            }
            // BMI2 variable shifts/rotate (VEX, 32/64-bit, flags UNAFFECTED).
            // `shlx/shrx/sarx dst, src, cnt` with cnt masked to the operand width;
            // `rorx dst, src, imm8`.
            Mnemonic::Shlx | Mnemonic::Shrx | Mnemonic::Sarx => {
                Self::expect_ops(inst, 3)?;
                let width = Self::operand_width(inst, 0)?;
                let bits = u64::from(width.bits());
                let src = self.read_operand(inst, 1, width)?;
                let count = self.read_operand(inst, 2, width)?;
                let count = self.bin(BinOp::And, count, self.k(width, bits - 1))?;
                let op = match mnemonic {
                    Mnemonic::Shlx => BinOp::Shl,
                    Mnemonic::Shrx => BinOp::Shr,
                    _ => BinOp::Sar,
                };
                let result = self.bin(op, src, count)?;
                self.write_operand(inst, 0, result)
            }
            Mnemonic::Rorx => {
                Self::expect_ops(inst, 3)?;
                let width = Self::operand_width(inst, 0)?;
                let bits = u64::from(width.bits());
                let src = self.read_operand(inst, 1, width)?;
                let imm = self.read_operand(inst, 2, Width::W8)?;
                let eff = self.alg.as_const(&imm).unwrap_or(0) & (bits - 1);
                let result = if eff == 0 {
                    src
                } else {
                    self.bin(BinOp::Ror, src, self.k(width, eff))?
                };
                self.write_operand(inst, 0, result)
            }
            // BMI1 `andn dst, src1, src2` = (~src1) & src2; SF/ZF from result, CF=OF=0.
            Mnemonic::Andn => {
                Self::expect_ops(inst, 3)?;
                let width = Self::operand_width(inst, 0)?;
                let s1 = self.read_operand(inst, 1, width)?;
                let s2 = self.read_operand(inst, 2, width)?;
                let notn = self.un(UnOp::Not, s1)?;
                let result = self.bin(BinOp::And, notn, s2.clone())?;
                self.set_flags(Arith::Logic, &result, &s2, &result, false);
                self.write_operand(inst, 0, result)
            }
            // Bit-count ops as defined intrinsics. tzcnt/lzcnt: CF=(src==0),
            // ZF=(result==0); popcnt: ZF=(src==0), CF=0; others undefined (clobbered).
            Mnemonic::Tzcnt | Mnemonic::Lzcnt | Mnemonic::Popcnt => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let src = self.read_operand(inst, 1, width)?;
                let name = match mnemonic {
                    Mnemonic::Tzcnt => "tzcnt",
                    Mnemonic::Lzcnt => "lzcnt",
                    _ => "popcnt",
                };
                let result = self.alg.intrinsic(width, name, vec![src.clone()]);
                let src_zero = self.alg.intrinsic(Width::W8, "zf", vec![src]);
                let res_zero = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
                self.clobber(&[Flag::Pf, Flag::Af, Flag::Sf, Flag::Of]);
                if mnemonic == Mnemonic::Popcnt {
                    self.clobber(&[Flag::Cf]);
                    self.set_flag(Flag::Zf, src_zero);
                } else {
                    self.set_flag(Flag::Cf, src_zero);
                    self.set_flag(Flag::Zf, res_zero);
                }
                self.write_operand(inst, 0, result)
            }
            // BMI1 lowest-set-bit ops. blsi = src & -src; blsr = src & (src-1);
            // blsmsk = src ^ (src-1). SF/ZF/CF defined, OF=0, AF/PF undefined.
            Mnemonic::Blsi | Mnemonic::Blsr | Mnemonic::Blsmsk => {
                Self::expect_ops(inst, 2)?;
                let width = Self::operand_width(inst, 0)?;
                let bits = u64::from(width.bits());
                let src = self.read_operand(inst, 1, width)?;
                let result = match mnemonic {
                    Mnemonic::Blsi => {
                        let neg = self.un(UnOp::Neg, src.clone())?;
                        self.bin(BinOp::And, src.clone(), neg)?
                    }
                    Mnemonic::Blsr => {
                        let one = self.k(width, 1);
                        let m1 = self.bin(BinOp::Sub, src.clone(), one)?;
                        self.bin(BinOp::And, src.clone(), m1)?
                    }
                    _ => {
                        let one = self.k(width, 1);
                        let m1 = self.bin(BinOp::Sub, src.clone(), one)?;
                        self.bin(BinOp::Xor, src.clone(), m1)?
                    }
                };
                let src_zero = self.alg.intrinsic(Width::W8, "zf", vec![src]);
                let res_zero = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
                let sf = self.flag_bit(&result, bits - 1, width)?;
                let zero_of = self.k(Width::W8, 0);
                self.clobber(&[Flag::Pf, Flag::Af]);
                self.set_flag(Flag::Of, zero_of);
                self.set_flag(Flag::Sf, sf);
                self.set_flag(Flag::Zf, res_zero);
                let cf = if mnemonic == Mnemonic::Blsi {
                    let one = self.k(Width::W8, 1);
                    self.bin(BinOp::Xor, src_zero, one)? // CF = src != 0
                } else {
                    src_zero // CF = src == 0
                };
                self.set_flag(Flag::Cf, cf);
                self.write_operand(inst, 0, result)
            }
            // BMI2 mulx dst_hi, dst_lo, src = {rdx * src}; flags UNAFFECTED.
            Mnemonic::Mulx => {
                Self::expect_ops(inst, 3)?;
                let width = Self::operand_width(inst, 0)?;
                let dreg = if width == Width::W64 { Register::RDX } else { Register::EDX };
                let a = self.read_reg(dreg)?;
                let b = self.read_operand(inst, 2, width)?;
                let (lo, hi) = if width == Width::W64 {
                    let hi = self.alg.intrinsic(width, "mulhi_u", vec![a.clone(), b.clone()]);
                    (self.bin(BinOp::Mul, a, b)?, hi)
                } else {
                    let aa = self.resize(Resize::ZeroExtend, Width::W64, a)?;
                    let bb = self.resize(Resize::ZeroExtend, Width::W64, b)?;
                    let p = self.bin(BinOp::Mul, aa, bb)?;
                    let sh = self.k(Width::W64, u64::from(width.bits()));
                    let high = self.bin(BinOp::Shr, p.clone(), sh)?;
                    (
                        self.resize(Resize::Truncate, width, p)?,
                        self.resize(Resize::Truncate, width, high)?,
                    )
                };
                // op0=hi, op1=lo; write lo first so hi wins when the two name the
                // same register (spec: only the high half is kept then).
                self.write_operand(inst, 1, lo)?;
                self.write_operand(inst, 0, hi)
            }
            m if self.options.model_xmm && sse::handles(inst, m) => self.exec_sse(inst, m),
            m if x87::handles(inst, m) => self.exec_x87(inst, m),
            _ if self.options.opaque_unprovable_load => self.degrade_unmodeled(inst),
            other => unsupported(format!("mnemonic {other:?} is not modeled")),
        }
    }

    /// `bt`/`bts`/`btr`/`btc` with a register or in-operand bit offset: CF is the old
    /// bit; a register operand with a register offset reduces it modulo the width.
    fn exec_bit_test(&mut self, inst: &Instruction, mnemonic: Mnemonic) -> R<()> {
        Self::expect_ops(inst, 2)?;
        let width = Self::operand_width(inst, 0)?;
        // `bt{,s,r,c} [mem], reg`: the register bit offset is NOT masked to the
        // operand -- it selects a byte at `base + (offset sar 3)` and a bit
        // `offset & 7` within it. Model that byte directly.
        if inst.op_kind(0) == OpKind::Memory && inst.op_kind(1) == OpKind::Register {
            let (base, _) = self.mem_address(inst, true)?;
            let raw = self.read_operand(inst, 1, width)?;
            let byte_off = self.bin(BinOp::Sar, raw.clone(), self.k(width, 3))?;
            let byte_off = self.resize(Resize::SignExtend, Width::W64, byte_off)?;
            let addr = self.bin(BinOp::Add, base, byte_off)?;
            let bit = self.bin(BinOp::And, raw, self.k(width, 7))?;
            let bit = self.resize(Resize::Truncate, Width::W8, bit)?;
            let key = MemKey {
                sym: Some(addr.clone()),
                disp: 0,
                frame: false,
                clean: false,
                arg_in: false,
            };
            let byte = self.load_at(addr.clone(), &key, Width::W8)?;
            let shifted = self.bin(BinOp::Shr, byte.clone(), bit.clone())?;
            let carry = self.bin(BinOp::And, shifted, self.k(Width::W8, 1))?;
            // bt/bts/btr/btc define CF only; on real silicon PF/AF/SF/OF are LEFT
            // UNCHANGED (SDM says "undefined", hardware retains them). VMProtect
            // folds those retained bits into its VM key, so clobbering them here
            // diverges from the CPU. Leave them as-is.
            self.set_flag(Flag::Cf, carry);
            if mnemonic == Mnemonic::Bt {
                return Ok(());
            }
            let mask = self.bin(BinOp::Shl, self.k(Width::W8, 1), bit)?;
            let new = match mnemonic {
                Mnemonic::Bts => self.bin(BinOp::Or, byte, mask)?,
                Mnemonic::Btr => {
                    let inv = self.un(UnOp::Not, mask)?;
                    self.bin(BinOp::And, byte, inv)?
                }
                _ => self.bin(BinOp::Xor, byte, mask)?,
            };
            self.store_at(addr, key, new);
            return Ok(());
        }
        let value = self.read_operand(inst, 0, width)?;
        let raw = self.read_operand(inst, 1, width)?;
        let offset = self.bin(BinOp::And, raw, self.k(width, u64::from(width.bits() - 1)))?;
        let shifted = self.bin(BinOp::Shr, value.clone(), offset.clone())?;
        let bit = self.bin(BinOp::And, shifted, self.k(width, 1))?;
        let carry = self.resize(Resize::Truncate, Width::W8, bit)?;
        // CF only; PF/AF/SF/OF left unchanged (see the memory-operand arm above).
        self.set_flag(Flag::Cf, carry);
        if mnemonic == Mnemonic::Bt {
            return Ok(());
        }
        let mask = self.bin(BinOp::Shl, self.k(width, 1), offset)?;
        let result = match mnemonic {
            Mnemonic::Bts => self.bin(BinOp::Or, value, mask)?,
            Mnemonic::Btr => {
                let inverted = self.un(UnOp::Not, mask)?;
                self.bin(BinOp::And, value, inverted)?
            }
            _ => self.bin(BinOp::Xor, value, mask)?,
        };
        self.write_operand(inst, 0, result)
    }

    /// Whether the instruction reads `rsp` or a tainted register as data. The implicit
    /// `rsp` of a register/immediate push or pop is stack bookkeeping, not data.
    fn reads_derived(&mut self, inst: &Instruction, mnemonic: Mnemonic) -> bool {
        let bookkeeping =
            matches!(mnemonic, Mnemonic::Push | Mnemonic::Pop) && inst.op_kind(0) != OpKind::Memory;
        let regs: Vec<Register> = self
            .info
            .info(inst)
            .used_registers()
            .iter()
            .filter(|used| {
                matches!(
                    used.access(),
                    OpAccess::Read
                        | OpAccess::CondRead
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
            })
            .map(iced_x86::UsedRegister::register)
            .collect();
        regs.into_iter().any(|reg| {
            if bookkeeping && reg.full_register() == Register::RSP {
                return false;
            }
            self.derived_reg(reg)
        })
    }

    fn is_cmov(m: Mnemonic) -> bool {
        matches!(
            m,
            Mnemonic::Cmovo
                | Mnemonic::Cmovno
                | Mnemonic::Cmovb
                | Mnemonic::Cmovae
                | Mnemonic::Cmove
                | Mnemonic::Cmovne
                | Mnemonic::Cmovbe
                | Mnemonic::Cmova
                | Mnemonic::Cmovs
                | Mnemonic::Cmovns
                | Mnemonic::Cmovp
                | Mnemonic::Cmovnp
                | Mnemonic::Cmovl
                | Mnemonic::Cmovge
                | Mnemonic::Cmovle
                | Mnemonic::Cmovg
        )
    }

    fn is_setcc(m: Mnemonic) -> bool {
        matches!(
            m,
            Mnemonic::Seto
                | Mnemonic::Setno
                | Mnemonic::Setb
                | Mnemonic::Setae
                | Mnemonic::Sete
                | Mnemonic::Setne
                | Mnemonic::Setbe
                | Mnemonic::Seta
                | Mnemonic::Sets
                | Mnemonic::Setns
                | Mnemonic::Setp
                | Mnemonic::Setnp
                | Mnemonic::Setl
                | Mnemonic::Setge
                | Mnemonic::Setle
                | Mnemonic::Setg
        )
    }

    /// One-operand mul/imul (`DX:AX = AX * src`, AH:AL for 8-bit) and div/idiv.
    fn exec_wide(&mut self, inst: &Instruction, mnemonic: Mnemonic) -> R<()> {
        Self::expect_ops(inst, 1)?;
        let width = Self::operand_width(inst, 0)?;
        let (lo_reg, hi_reg) = match width {
            Width::W8 => (Register::AL, Register::AH),
            Width::W16 => (Register::AX, Register::DX),
            Width::W32 => (Register::EAX, Register::EDX),
            Width::W64 => (Register::RAX, Register::RDX),
        };
        let src = self.read_operand(inst, 0, width)?;
        let signed = matches!(mnemonic, Mnemonic::Imul | Mnemonic::Idiv);
        let (lo, hi) = if matches!(mnemonic, Mnemonic::Mul | Mnemonic::Imul) {
            let a = self.read_reg(lo_reg)?;
            if width == Width::W64 {
                let name = if signed { "mulhi_s" } else { "mulhi_u" };
                let hi = self
                    .alg
                    .intrinsic(width, name, vec![a.clone(), src.clone()]);
                (self.bin(BinOp::Mul, a, src)?, hi)
            } else {
                let ext = if signed {
                    Resize::SignExtend
                } else {
                    Resize::ZeroExtend
                };
                let a = self.resize(ext, Width::W64, a)?;
                let b = self.resize(ext, Width::W64, src)?;
                let product = self.bin(BinOp::Mul, a, b)?;
                let shift = self.k(Width::W64, u64::from(width.bits()));
                let high = self.bin(BinOp::Shr, product.clone(), shift)?;
                (
                    self.resize(Resize::Truncate, width, product)?,
                    self.resize(Resize::Truncate, width, high)?,
                )
            }
        } else {
            let hi = self.read_reg(hi_reg)?;
            let lo = self.read_reg(lo_reg)?;
            let args = vec![hi, lo, src];
            let prefix = if signed { "sdiv" } else { "udiv" };
            (
                self.alg
                    .intrinsic(width, &format!("{prefix}_q"), args.clone()),
                self.alg.intrinsic(width, &format!("{prefix}_r"), args),
            )
        };
        self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
        self.write_reg(lo_reg, lo)?;
        self.write_reg(hi_reg, hi)
    }

    fn expect_ops(inst: &Instruction, count: u32) -> R<()> {
        if inst.op_count() == count {
            Ok(())
        } else {
            unsupported(format!(
                "expected {count} operands, found {}",
                inst.op_count()
            ))
        }
    }

    fn exec_shift(&mut self, inst: &Instruction, mnemonic: Mnemonic) -> R<()> {
        Self::expect_ops(inst, 2)?;
        let width = Self::operand_width(inst, 0)?;
        let value = self.read_operand(inst, 0, width)?;
        let count = self.read_operand(inst, 1, Width::W8)?;
        let Some(raw) = self.alg.as_const(&count) else {
            return self.exec_variable_shift(inst, mnemonic, width, value, count);
        };
        let bits = u64::from(width.bits());
        let masked = raw & if width == Width::W64 { 63 } else { 31 };
        if masked == 0 {
            if width == Width::W32 && inst.op_kind(0) == OpKind::Register {
                // A 32-bit shift whose count masks to 0 performs no shift and leaves
                // the flags untouched, but STILL writes the 32-bit destination --
                // which zero-extends and clears the upper 32 bits on x86-64. Model
                // that write rather than treating the whole instruction as opaque.
                return self.write_operand(inst, 0, value);
            }
            return Ok(());
        }
        let rotate = matches!(mnemonic, Mnemonic::Rol | Mnemonic::Ror);
        let value0 = value.clone();
        let result = match mnemonic {
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr if masked >= bits => self.k(width, 0),
            // `sal` is encodingwise identical to `shl`.
            Mnemonic::Shl | Mnemonic::Sal => self.bin(BinOp::Shl, value, self.k(width, masked))?,
            Mnemonic::Shr => self.bin(BinOp::Shr, value, self.k(width, masked))?,
            Mnemonic::Sar => self.bin(BinOp::Sar, value, self.k(width, masked.min(bits - 1)))?,
            _ => {
                let eff = masked % bits;
                if eff == 0 {
                    value
                } else {
                    let op = if mnemonic == Mnemonic::Rol {
                        BinOp::Rol
                    } else {
                        BinOp::Ror
                    };
                    self.bin(op, value, self.k(width, eff))?
                }
            }
        };
        // CF is the last bit shifted/rotated out -- exact for a constant count, so
        // model it (a later `adc`/`sbb` in a mutation carry-chain reads it). SHL:
        // bit (bits-n) of the source; SHR/SAR: bit (n-1); ROL: LSB of the result;
        // ROR: MSB of the result. Other flags stay clobbered (OF is defined only at
        // count 1; PF/AF/ZF/SF are value-derived and not needed by the carry-chain).
        let cf = match mnemonic {
            // SHL CF is bit (bits-masked) of the source -- but a masked count can exceed
            // the operand width (small operand, count masked to 31), where the result
            // and CF are architecturally undefined, so clobber CF rather than underflow.
            // CF matches silicon for counts up to and past the operand width --
            // VMProtect's mutator folds these architecturally-"undefined" carries
            // into its VM key. SHL = bit(bits-c) for c<=bits else 0; SHR = bit(c-1)
            // for c<=bits else 0; SAR = the sign bit once c reaches the width
            // (bit of (c-1) clamped to bits-1), since it shifts the sign in.
            Mnemonic::Shl | Mnemonic::Sal if masked <= bits => {
                Some(self.flag_bit(&value0, bits - masked, width)?)
            }
            Mnemonic::Shl | Mnemonic::Sal => Some(self.k(Width::W8, 0)),
            Mnemonic::Shr if masked <= bits => Some(self.flag_bit(&value0, masked - 1, width)?),
            Mnemonic::Shr => Some(self.k(Width::W8, 0)),
            Mnemonic::Sar => Some(self.flag_bit(&value0, (masked - 1).min(bits - 1), width)?),
            Mnemonic::Rol => Some(self.flag_bit(&result, 0, width)?),
            Mnemonic::Ror => Some(self.flag_bit(&result, bits - 1, width)?),
            _ => None,
        };
        match cf {
            Some(cf) => self.set_flag(Flag::Cf, cf),
            None => self.clobber(&[Flag::Cf]),
        }
        if rotate {
            // rotates leave ZF/SF/PF unchanged; OF is defined only for a masked count
            // of 1 (undefined otherwise, but real CPUs produce a deterministic value
            // VMProtect branches on, e.g. `ror r,imm; cmovno`). ROL: OF = MSB(result)
            // XOR LSB(result) (= MSB XOR CF). ROR: OF = MSB(result) XOR bit(MSB-1).
            if masked == 1 {
                let msb = self.flag_bit(&result, bits - 1, width)?;
                let other = match mnemonic {
                    Mnemonic::Rol => self.flag_bit(&result, 0, width)?,
                    _ => self.flag_bit(&result, bits - 2, width)?,
                };
                let of = self.bin(BinOp::Xor, msb, other)?;
                self.set_flag(Flag::Of, of);
            }
            // A multi-bit rotate leaves OF UNCHANGED on real silicon (native probe:
            // neither defined nor undefined) -- do NOT clobber it; VMProtect reads
            // the retained OF (e.g. `ror r,n; cmovno`).
        } else {
            // shifts with a non-zero count DEFINE ZF/SF/PF from the result (same as
            // any value-derived flag); only AF is undefined and OF is count-1-only.
            let zf = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
            let sf = self.alg.intrinsic(Width::W8, "sf", vec![result.clone()]);
            let pf = self.alg.intrinsic(Width::W8, "pf", vec![result.clone()]);
            self.set_flag(Flag::Zf, zf);
            self.set_flag(Flag::Sf, sf);
            self.set_flag(Flag::Pf, pf);
            // OF is architecturally DEFINED only for a count of 1, but real silicon
            // produces a deterministic value for any count that VMProtect reads
            // (`shl r,n; jno`): SHL = msb(result) XOR CF; SHR = msb of the original;
            // SAR = 0. Model it for every non-zero count to match the emulator's
            // resolved OF (AF alone stays undefined).
            let of = match mnemonic {
                Mnemonic::Shl | Mnemonic::Sal => {
                    let cf_bit = if masked <= bits {
                        self.flag_bit(&value0, bits - masked, width)?
                    } else {
                        self.k(Width::W8, 0)
                    };
                    let msb_res = self.flag_bit(&result, bits - 1, width)?;
                    self.bin(BinOp::Xor, cf_bit, msb_res)?
                }
                Mnemonic::Shr => self.flag_bit(&value0, bits - 1, width)?,
                _ => self.k(Width::W8, 0), // Sar: OF = 0
            };
            self.set_flag(Flag::Of, of);
            self.clobber(&[Flag::Af]);
        }
        self.write_operand(inst, 0, result)
    }

    /// Bit `idx` of `value` as a W8 flag expression (`(value >> idx) & 1`).
    fn flag_bit(&self, value: &A::Expr, idx: u64, width: Width) -> R<A::Expr> {
        let shifted = self.bin(BinOp::Shr, value.clone(), self.k(width, idx))?;
        let masked = self.bin(BinOp::And, shifted, self.k(width, 1))?;
        self.resize(Resize::Truncate, Width::W8, masked)
    }

    /// Count unknown at lift time. x86 masks it to 5 bits (6 for 64-bit); the lifted
    /// count is always below the operand width. Flags are unchanged for a zero count
    /// and set otherwise, so they are marked clobbered.
    fn exec_variable_shift(
        &mut self,
        inst: &Instruction,
        mnemonic: Mnemonic,
        width: Width,
        value: A::Expr,
        count: A::Expr,
    ) -> R<()> {
        let rotate = matches!(mnemonic, Mnemonic::Rol | Mnemonic::Ror);
        // 8/16-bit shifts reach counts at or past the width, so run them in 32 bits.
        let work = if rotate || width.bits() >= 32 {
            width
        } else {
            Width::W32
        };
        // x86 masks a shift/rotate count to 5 bits (6 for a 64-bit operand). The
        // BinOp amount additionally reduces mod the operand width (bits-1), but the
        // FLAG-UPDATE CONDITION is the full 5/6-bit mask: an 8/16-bit `rol r,0x10`
        // has amount 0 yet a nonzero masked count, so it DOES update the flags
        // (CF = LSB of the unchanged value) rather than acting as a no-op. The two
        // masks coincide for 32/64-bit operands and for shifts (run in a W32 work
        // width), and differ only for an 8/16-bit rotate.
        let arch_mask = if width == Width::W64 { 63 } else { 31 };
        let amount_mask =
            if rotate { u64::from(width.bits() - 1) } else { u64::from(work.bits() - 1) };
        let count_w = self.resize(Resize::ZeroExtend, work, count)?;
        let cond_count = self.bin(BinOp::And, count_w.clone(), self.k(work, arch_mask))?;
        let count = self.bin(BinOp::And, count_w, self.k(work, amount_mask))?;
        let count_c = count.clone();
        let value0 = value.clone();
        let result = if work == width {
            let op = match mnemonic {
                Mnemonic::Shl | Mnemonic::Sal => BinOp::Shl,
                Mnemonic::Shr => BinOp::Shr,
                Mnemonic::Sar => BinOp::Sar,
                Mnemonic::Rol => BinOp::Rol,
                _ => BinOp::Ror,
            };
            self.bin(op, value, count.clone())?
        } else {
            let (op, ext) = match mnemonic {
                Mnemonic::Shl | Mnemonic::Sal => (BinOp::Shl, Resize::ZeroExtend),
                Mnemonic::Shr => (BinOp::Shr, Resize::ZeroExtend),
                _ => (BinOp::Sar, Resize::SignExtend),
            };
            let wide = self.resize(ext, work, value)?;
            let shifted = self.bin(op, wide, count.clone())?;
            self.resize(Resize::Truncate, width, shifted)?
        };
        // x86 DEFINES the affected flags from the result when the (masked) count
        // is nonzero and leaves them UNCHANGED when it is zero. The lift cannot
        // prove which at build time, so model each defined flag as a select on
        // `count != 0`: sound for a symbolic count, and -- crucially -- it folds
        // to the exact hardware flag once a concrete count is substituted (the
        // self-VM shifts/rotates by concrete runtime counts).
        // cond = (count != 0) as a W8 0/1: (count | -count) carries the sign bit
        // iff count is nonzero.
        let negc = self.un(UnOp::Neg, cond_count.clone())?;
        let orc = self.bin(BinOp::Or, cond_count.clone(), negc)?;
        let top = self.bin(BinOp::Shr, orc, self.k(work, u64::from(work.bits() - 1)))?;
        let cond = self.resize(Resize::Truncate, Width::W8, top)?;
        let mask = self.un(UnOp::Neg, cond)?; // 0xFF if count!=0 else 0x00
        let select_into = |slf: &mut Self, fl: Flag, new: A::Expr| -> R<()> {
            slf.free_clobbered_flags = true;
            let old = slf.flag_value(fl)?;
            slf.free_clobbered_flags = false;
            let diff = slf.bin(BinOp::Xor, old.clone(), new)?;
            let picked = slf.bin(BinOp::And, diff, mask.clone())?;
            let val = slf.bin(BinOp::Xor, old, picked)?;
            slf.set_flag(fl, val);
            Ok(())
        };
        if rotate {
            // ROL: CF = LSB of the result; ROR: CF = MSB. Modeling CF matters:
            // VMProtect feeds a variable rotate's carry straight into a following
            // adc/sbb.
            let bitsu = u64::from(width.bits());
            let cf_new = match mnemonic {
                Mnemonic::Rol => self.flag_bit(&result, 0, width)?,
                _ => self.flag_bit(&result, bitsu - 1, width)?,
            };
            select_into(self, Flag::Cf, cf_new.clone())?;
            // OF is DEFINED only when the (5/6-bit-masked) count is exactly 1
            // (ROL: msb(result)^CF; ROR: msb(result)^bit(result,msb-1)); a count of
            // 0 is a no-op and a multi-bit rotate retains OF -- both leave it
            // unchanged. Blend the 1-bit value in only when cond_count == 1.
            let msb = self.flag_bit(&result, bitsu - 1, width)?;
            let of_formula = match mnemonic {
                Mnemonic::Rol => self.bin(BinOp::Xor, msb, cf_new)?,
                _ => {
                    let nx = self.flag_bit(&result, bitsu - 2, width)?;
                    self.bin(BinOp::Xor, msb, nx)?
                }
            };
            // one_mask = 0xFF if cond_count == 1 else 0x00.
            let d = self.bin(BinOp::Xor, cond_count, self.k(work, 1))?;
            let negd = self.un(UnOp::Neg, d.clone())?;
            let ord = self.bin(BinOp::Or, d, negd)?;
            let topd = self.bin(BinOp::Shr, ord, self.k(work, u64::from(work.bits() - 1)))?;
            let not_one = self.resize(Resize::Truncate, Width::W8, topd)?;
            let is_one = self.bin(BinOp::Xor, not_one, self.k(Width::W8, 1))?;
            let one_mask = self.un(UnOp::Neg, is_one)?;
            self.free_clobbered_flags = true;
            let of_old = self.flag_value(Flag::Of)?;
            self.free_clobbered_flags = false;
            let diff = self.bin(BinOp::Xor, of_old.clone(), of_formula)?;
            let picked = self.bin(BinOp::And, diff, one_mask)?;
            let of_val = self.bin(BinOp::Xor, of_old, picked)?;
            self.set_flag(Flag::Of, of_val);
        } else {
            let zf_new = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
            let sf_new = self.alg.intrinsic(Width::W8, "sf", vec![result.clone()]);
            let pf_new = self.alg.intrinsic(Width::W8, "pf", vec![result.clone()]);
            select_into(self, Flag::Zf, zf_new)?;
            select_into(self, Flag::Sf, sf_new)?;
            select_into(self, Flag::Pf, pf_new)?;
            // CF = the last bit shifted out -- VMProtect feeds a variable shift's carry
            // into a following adc/sbb (e.g. `sar r,cl; adc rip,0` or `sar cx,cl; sbb`).
            // SHL: bit (width-count) of the source; SHR/SAR: bit (count-1). Modeled at
            // every width now. For an 8/16-bit operand the shift runs in a W32 work
            // width; SHL/SHR ZERO-extend value0 (an index >= width then reads 0 = CF 0,
            // matching hardware when count >= width); SAR SIGN-extends value0 so a
            // count > width reads the replicated sign bit = the hardware CF. AF/OF stay
            // clobbered.
            let model_cf = true;
            if model_cf {
                let bits = u64::from(width.bits());
                let src = if work == width {
                    value0.clone()
                } else if mnemonic == Mnemonic::Sar {
                    self.resize(Resize::SignExtend, work, value0.clone())?
                } else {
                    self.resize(Resize::ZeroExtend, work, value0.clone())?
                };
                let idx = match mnemonic {
                    Mnemonic::Shl | Mnemonic::Sal => {
                        self.bin(BinOp::Sub, self.k(work, bits), count_c.clone())?
                    }
                    _ => self.bin(BinOp::Sub, count_c.clone(), self.k(work, 1))?,
                };
                let sh = self.bin(BinOp::Shr, src, idx)?;
                let bit = self.bin(BinOp::And, sh, self.k(work, 1))?;
                let cf_new = self.resize(Resize::Truncate, Width::W8, bit)?;
                select_into(self, Flag::Cf, cf_new.clone())?;
                // A nonzero count resolves AF to 0 and OF to its silicon value
                // (SHL: msb(result)^CF; SHR: msb(source); SAR: 0); a zero count is
                // a no-op that leaves both unchanged -- so select on count!=0
                // rather than clobbering (which corrupted a following `seta`/`jo`).
                let zero8 = self.k(Width::W8, 0);
                select_into(self, Flag::Af, zero8.clone())?;
                let of_new = match mnemonic {
                    Mnemonic::Shl | Mnemonic::Sal => {
                        let msb_res = self.flag_bit(&result, bits - 1, width)?;
                        self.bin(BinOp::Xor, msb_res, cf_new)?
                    }
                    Mnemonic::Shr => self.flag_bit(&value0, bits - 1, width)?,
                    _ => zero8, // Sar: OF = 0
                };
                select_into(self, Flag::Of, of_new)?;
            } else {
                self.clobber(&[Flag::Cf, Flag::Af, Flag::Of]);
            }
        }
        self.write_operand(inst, 0, result)
    }

    /// Byte-reverses a W32/W64 value using width-correct shifts and masks.
    fn byte_reverse(&self, width: Width, value: A::Expr) -> R<A::Expr> {
        let n = width.bytes();
        let byte = self.k(width, 0xFF);
        let mut acc: Option<A::Expr> = None;
        for i in 0..n {
            let src_shift = 8 * i;
            let dst_shift = 8 * (n - 1 - i);
            let extracted = if src_shift == 0 {
                value.clone()
            } else {
                self.bin(BinOp::Shr, value.clone(), self.k(width, u64::from(src_shift)))?
            };
            let mut piece = self.bin(BinOp::And, extracted, byte.clone())?;
            if dst_shift != 0 {
                piece = self.bin(BinOp::Shl, piece, self.k(width, u64::from(dst_shift)))?;
            }
            acc = Some(match acc {
                Some(prev) => self.bin(BinOp::Or, prev, piece)?,
                None => piece,
            });
        }
        acc.ok_or(Reason::Unsupported("bswap zero-width operand".into()))
    }

    /// `shld`/`shrd dst, src, count`: `dst` shifts in the open direction while the
    /// vacated bits are filled from `src` shifted the other way. The count is masked
    /// (5 bits, 6 for 64-bit) exactly as hardware does. A count of 0 is a true no-op
    /// (flags unchanged). A masked count at or beyond the operand size is undefined on
    /// hardware (only reachable for a 16-bit operand, whose mask is 5 bits) and fails
    /// closed. The result flags are always marked clobbered: at count 0 the flags are
    /// untouched and otherwise they are set, and the two cases are indistinguishable for
    /// a symbolic count, so the conservative (clobbered) state is the only sound one.
    fn exec_double_shift(&mut self, inst: &Instruction, left: bool) -> R<()> {
        Self::expect_ops(inst, 3)?;
        let width = Self::operand_width(inst, 0)?;
        let dst = self.read_operand(inst, 0, width)?;
        let src = self.read_operand(inst, 1, width)?;
        let count = self.read_operand(inst, 2, Width::W8)?;
        let bits = u64::from(width.bits());
        let mask = if width == Width::W64 { 63 } else { 31 };
        let (main_op, fill_op) = if left {
            (BinOp::Shl, BinOp::Shr)
        } else {
            (BinOp::Shr, BinOp::Shl)
        };
        let result = if let Some(raw) = self.alg.as_const(&count) {
            let n = raw & mask;
            if n == 0 {
                return Ok(());
            }
            if n >= bits {
                // Undefined per the ISA, as for 16-bit `bswap` above: model the
                // result as an unknown function of the three operands instead of
                // refusing (simplify folds it with the native-probed barrel
                // formula for a concrete operand).
                let name = if left {
                    "undefined_shld_overshift"
                } else {
                    "undefined_shrd_overshift"
                };
                let result =
                    self.alg.intrinsic(width, name, vec![dst, src.clone(), self.k(width, n)]);
                if left {
                    // SHLD overshift: no sample defines it; leave flags opaque.
                    self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
                } else {
                    // SHRD overshift has a silicon-deterministic flag image that
                    // VMProtect folds into its VM key (native-probed, matching the
                    // emulator): CF = bit(src, C-17) for C>=17 (0 at C==16);
                    // OF = bit15(res) ^ bit14(res); SF = bit15(res); ZF = res==0;
                    // PF = parity(res low byte); AF undefined.
                    let cf = if n >= 17 {
                        let sh = self.bin(BinOp::Shr, src, self.k(width, n - 17))?;
                        let bit = self.bin(BinOp::And, sh, self.k(width, 1))?;
                        self.resize(Resize::Truncate, Width::W8, bit)?
                    } else {
                        self.k(Width::W8, 0)
                    };
                    let hi = self.bin(BinOp::Shr, result.clone(), self.k(width, 15))?;
                    let hi = self.bin(BinOp::And, hi, self.k(width, 1))?;
                    let sf = self.resize(Resize::Truncate, Width::W8, hi)?;
                    let nx = self.bin(BinOp::Shr, result.clone(), self.k(width, 14))?;
                    let nx = self.bin(BinOp::And, nx, self.k(width, 1))?;
                    let nx = self.resize(Resize::Truncate, Width::W8, nx)?;
                    let of = self.bin(BinOp::Xor, sf.clone(), nx)?;
                    let zf = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
                    let pf = self.alg.intrinsic(Width::W8, "pf", vec![result.clone()]);
                    self.set_flag(Flag::Cf, cf);
                    self.set_flag(Flag::Of, of);
                    self.set_flag(Flag::Sf, sf);
                    self.set_flag(Flag::Zf, zf);
                    self.set_flag(Flag::Pf, pf);
                    self.clobber(&[Flag::Af]);
                }
                return self.write_operand(inst, 0, result);
            }
            let main = self.bin(main_op, dst.clone(), self.k(width, n))?;
            let fill = self.bin(fill_op, src, self.k(width, bits - n))?;
            let result = self.bin(BinOp::Or, main, fill)?;
            // Exact flags for a normal (0<n<bits) double shift, matching the
            // emulator's alu::dshift (VMProtect folds the pushf'd image into its
            // VM key): CF = last bit shifted out of dst; SF/ZF/PF from the result;
            // OF = msb(dst) ^ msb(result) (silicon value, matches detonation's
            // resolved undefined bit); AF undefined.
            let cf = if left {
                self.flag_bit(&dst, bits - n, width)?
            } else {
                self.flag_bit(&dst, n - 1, width)?
            };
            let sf = self.flag_bit(&result, bits - 1, width)?;
            let msb_dst = self.flag_bit(&dst, bits - 1, width)?;
            let of = self.bin(BinOp::Xor, msb_dst, sf.clone())?;
            let zf = self.alg.intrinsic(Width::W8, "zf", vec![result.clone()]);
            let pf = self.alg.intrinsic(Width::W8, "pf", vec![result.clone()]);
            self.set_flag(Flag::Cf, cf);
            self.set_flag(Flag::Sf, sf);
            self.set_flag(Flag::Of, of);
            self.set_flag(Flag::Zf, zf);
            self.set_flag(Flag::Pf, pf);
            self.clobber(&[Flag::Af]);
            return self.write_operand(inst, 0, result);
        } else {
            if width == Width::W16 {
                // The 5-bit mask admits counts 16..=31, which are undefined on a
                // 16-bit operand, and a symbolic count cannot be proven to avoid
                // them. The whole result is therefore an unknown function of the
                // operands -- including the defined counts, which it
                // over-approximates.
                let name = if left {
                    "undefined_shld_w16"
                } else {
                    "undefined_shrd_w16"
                };
                let result = self.alg.intrinsic(width, name, vec![dst, src, count]);
                self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
                return self.write_operand(inst, 0, result);
            }
            // For 32/64-bit the masked count is strictly below the width, so the fill
            // shift `bits - n` lands in `1..=bits`; a shift equal to the width yields 0,
            // which is exactly the "nothing shifted in" behavior at count 0.
            let n = self.resize(Resize::ZeroExtend, width, count)?;
            let n = self.bin(BinOp::And, n, self.k(width, mask))?;
            let comp = self.bin(BinOp::Sub, self.k(width, bits), n.clone())?;
            let main = self.bin(main_op, dst, n)?;
            let fill = self.bin(fill_op, src, comp)?;
            self.bin(BinOp::Or, main, fill)?
        };
        self.clobber(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
        self.write_operand(inst, 0, result)
    }

    /// `rcl`/`rcr dst, count`: rotate the `(width + 1)`-bit value `CF:dst` through carry.
    /// The carry-in must be a modelable `Expr` (fails closed if CF was clobbered). Only a
    /// constant count is modeled, in a scratch width one step up so the carry bit fits;
    /// a 64-bit operand has no wider native width for the carry bit and fails closed, as
    /// does a variable count. OF is defined only for a 1-bit rotate, so it is clobbered;
    /// SF/ZF/AF/PF are architecturally unaffected.
    /// `rcl`/`rcr` in the shapes the exact path cannot express: a variable
    /// count (the modulus is width+1, so the count cannot be masked) and a
    /// 64-bit operand (the rotated value needs 65 bits). The operation IS
    /// defined, so this is an over-approximation rather than undefined
    /// behaviour: an unknown function of the three inputs, which is sound in the
    /// UNSAT direction and lets the block lift instead of refusing.
    fn rotate_carry_opaque(
        &mut self,
        inst: &Instruction,
        left: bool,
        width: Width,
        count: A::Expr,
    ) -> R<()> {
        let cin = self.flag_value(Flag::Cf)?;
        let value = self.read_operand(inst, 0, width)?;
        let name = if left { "unmodeled_rcl" } else { "unmodeled_rcr" };
        let result = self.alg.intrinsic(width, name, vec![value.clone(), cin.clone(), count.clone()]);
        // The carry intrinsic takes the ORIGINAL value (not the result) so it folds
        // to a concrete carry when the operands are concrete.
        let carry = self.alg.intrinsic(
            Width::W8,
            if left { "unmodeled_rcl_cf" } else { "unmodeled_rcr_cf" },
            vec![value, cin, count.clone()],
        );
        self.set_flag(Flag::Cf, carry.clone());
        // OF is defined only when the 5/6-bit-masked count is exactly 1 (RCL:
        // msb(result)^CF-out; RCR: msb(result)^bit(result,msb-1)); any other count
        // -- including 0 (a no-op) or a multi-bit rotate -- LEAVES OF UNCHANGED on
        // real silicon. The count folds concretely in the engine, so build a select
        // on `masked==1` that collapses to the right branch at run time.
        let bits = u64::from(width.bits());
        let arch_mask = if width == Width::W64 { 63 } else { 31 };
        let masked = self.bin(BinOp::And, count, self.k(Width::W8, arch_mask))?;
        let d = self.bin(BinOp::Xor, masked, self.k(Width::W8, 1))?;
        let negd = self.un(UnOp::Neg, d.clone())?;
        let ord = self.bin(BinOp::Or, d, negd)?;
        let topd = self.bin(BinOp::Shr, ord, self.k(Width::W8, 7))?;
        let not_one = self.bin(BinOp::And, topd, self.k(Width::W8, 1))?;
        let is_one = self.bin(BinOp::Xor, not_one, self.k(Width::W8, 1))?;
        let msb = self.flag_bit(&result, bits - 1, width)?;
        let of_formula = if left {
            self.bin(BinOp::Xor, msb, carry)?
        } else {
            let nx = self.flag_bit(&result, bits - 2, width)?;
            self.bin(BinOp::Xor, msb, nx)?
        };
        self.free_clobbered_flags = true;
        let of_old = self.flag_value(Flag::Of)?;
        self.free_clobbered_flags = false;
        let of = self.select(is_one, of_formula, of_old, Width::W8)?;
        self.set_flag(Flag::Of, of);
        self.write_operand(inst, 0, result)
    }

    /// `v << n` (W64) with a constant count; a count >= 64 folds to 0 (the bits
    /// leave the lane), since a hardware shift would mask the count to 63.
    fn shl_const64(&mut self, v: A::Expr, n: u64) -> R<A::Expr> {
        if n >= 64 {
            Ok(self.k(Width::W64, 0))
        } else {
            let c = self.k(Width::W64, n);
            self.bin(BinOp::Shl, v, c)
        }
    }

    /// `v >> n` (W64) with a constant count; a count >= 64 folds to 0.
    fn shr_const64(&mut self, v: A::Expr, n: u64) -> R<A::Expr> {
        if n >= 64 {
            Ok(self.k(Width::W64, 0))
        } else {
            let c = self.k(Width::W64, n);
            self.bin(BinOp::Shr, v, c)
        }
    }

    fn exec_rotate_carry(&mut self, inst: &Instruction, left: bool) -> R<()> {
        Self::expect_ops(inst, 2)?;
        let width = Self::operand_width(inst, 0)?;
        let count = self.read_operand(inst, 1, Width::W8)?;
        let Some(raw) = self.alg.as_const(&count) else {
            return self.rotate_carry_opaque(inst, left, width, count);
        };
        let bits = width.bits();
        let mask = if bits == 64 { 63 } else { 31 };
        let modulus = bits + 1;
        let masked = (raw & mask) as u32;
        let k = masked % modulus;
        if k == 0 {
            return Ok(());
        }
        let wide = match width {
            Width::W8 => Width::W16,
            Width::W16 => Width::W32,
            Width::W32 => Width::W64,
            Width::W64 => {
                // 64-bit RCR/RCL with a constant count k in 1..=64: the 65-bit rotate
                // of [CF:value] expressed directly over 64-bit ops (no wider host type).
                // The old opaque punt here was the root of VMProtect's VIP growth, since
                // its MBA leans on `rcr r64, imm`.
                let value = self.read_operand(inst, 0, width)?;
                let cin = self.flag_value(Flag::Cf)?;
                let cin64 = self.resize(Resize::ZeroExtend, Width::W64, cin)?;
                let k = u64::from(k);
                let (main, wrap, carry, cf_sh);
                if left {
                    // RCL: (v<<k) | (v>>(65-k)) | (cin<<(k-1)); CF' = bit (64-k).
                    main = self.shl_const64(value.clone(), k)?;
                    wrap = self.shr_const64(value.clone(), 65 - k)?;
                    carry = self.shl_const64(cin64, k - 1)?;
                    cf_sh = self.shr_const64(value.clone(), 64 - k)?;
                } else {
                    // RCR: (v>>k) | (v<<(65-k)) | (cin<<(64-k)); CF' = bit (k-1).
                    main = self.shr_const64(value.clone(), k)?;
                    wrap = self.shl_const64(value.clone(), 65 - k)?;
                    carry = self.shl_const64(cin64, 64 - k)?;
                    cf_sh = self.shr_const64(value.clone(), k - 1)?;
                }
                let nv = self.bin(BinOp::Or, main, wrap)?;
                let nv = self.bin(BinOp::Or, nv, carry)?;
                self.write_operand(inst, 0, nv)?;
                let one = self.k(Width::W64, 1);
                let cf_bit = self.bin(BinOp::And, cf_sh, one)?;
                let cf_out = self.resize(Resize::Truncate, Width::W8, cf_bit)?;
                self.set_flag(Flag::Cf, cf_out);
                return Ok(());
            }
        };
        let cin = self.flag_value(Flag::Cf)?;
        let value = self.read_operand(inst, 0, width)?;
        let dst_wide = self.resize(Resize::ZeroExtend, wide, value)?;
        let cin_wide = self.resize(Resize::ZeroExtend, wide, cin)?;
        let carry_bit = self.bin(BinOp::Shl, cin_wide, self.k(wide, u64::from(bits)))?;
        let v = self.bin(BinOp::Or, dst_wide, carry_bit)?;
        let (a_op, b_op) = if left {
            (BinOp::Shl, BinOp::Shr)
        } else {
            (BinOp::Shr, BinOp::Shl)
        };
        let hi = self.bin(a_op, v.clone(), self.k(wide, u64::from(k)))?;
        let lo = self.bin(b_op, v, self.k(wide, u64::from(modulus - k)))?;
        let rotated = self.bin(BinOp::Or, hi, lo)?;
        let full_mask = (1u64 << modulus) - 1;
        let rotated = self.bin(BinOp::And, rotated, self.k(wide, full_mask))?;
        let result = self.resize(Resize::Truncate, width, rotated.clone())?;
        let cf_shifted = self.bin(BinOp::Shr, rotated, self.k(wide, u64::from(bits)))?;
        let cf_bit = self.bin(BinOp::And, cf_shifted, self.k(wide, 1))?;
        let cf_out = self.resize(Resize::Truncate, Width::W8, cf_bit)?;
        self.set_flag(Flag::Cf, cf_out.clone());
        // OF is defined only when the 5/6-bit-masked count is exactly 1 (RCL:
        // msb(result)^CF; RCR: msb(result)^bit(result,msb-1)); any other count --
        // including one whose effective rotation (mod width+1) is 1 but whose masked
        // count is not -- LEAVES OF UNCHANGED on real silicon. VMProtect reads it.
        if masked == 1 {
            let msb = self.flag_bit(&result, u64::from(bits - 1), width)?;
            let of = if left {
                self.bin(BinOp::Xor, msb, cf_out)?
            } else {
                let nx = self.flag_bit(&result, u64::from(bits - 2), width)?;
                self.bin(BinOp::Xor, msb, nx)?
            };
            self.set_flag(Flag::Of, of);
        }
        self.write_operand(inst, 0, result)
    }
}
