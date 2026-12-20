//! The data contract: the evidence a method is discovered from.
//!
//! Everything downstream (detectors, synthesis) consumes [`Evidence`] only, so
//! the crate is a pure-analysis island -- the caller produces the traces by
//! driving the emulator, keeping this crate free of an emulator dependency.

use iced_x86::Register;

/// The 16 general-purpose 64-bit registers in encoding order. `regs[i]` in a
/// [`StateSnapshot`] is the value of `GPR64[i]`.
pub const GPR64: [Register; 16] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::RSP,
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

/// Index of RSP in [`GPR64`] / [`StateSnapshot::regs`].
pub const RSP_IDX: usize = 4;

/// The index of `reg` in [`GPR64`], if it is a tracked GPR.
#[must_use]
pub fn gpr_index(reg: Register) -> Option<usize> {
    GPR64.iter().position(|&g| g == reg)
}

/// Machine state captured at one VM dispatch point.
#[derive(Clone, Debug, Default)]
pub struct StateSnapshot {
    /// GPR values, indexed by [`GPR64`].
    pub regs: [u64; 16],
    /// Native RIP at this dispatch point.
    pub rip: u64,
    /// The register the indirect dispatch transferred through, when known.
    pub dispatch_reg: Option<Register>,
}

impl StateSnapshot {
    /// Value of `reg` in this snapshot.
    #[must_use]
    pub fn reg(&self, reg: Register) -> Option<u64> {
        gpr_index(reg).map(|i| self.regs[i])
    }
}

/// One concrete run's observations: the per-dispatch states and the dispatch
/// edges it took.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub snapshots: Vec<StateSnapshot>,
    /// Observed `(dispatch-site VA, target VA)` edges.
    pub edges: Vec<(u64, u64)>,
    /// Per-transfer dispatch observations (how each handler target was obtained),
    /// for dispatch-model classification. Empty when not recorded.
    pub dispatch: Vec<crate::dispatch::DispatchObservation>,
}

/// Several runs with varied inputs: identical structure, different data, which
/// is what separates invariant (key/structure) from data-dependent (operands).
pub type TraceSet = Vec<Trace>;

/// Everything a method is discovered from. (M0: dynamic traces only; static
/// facts join at M1.)
#[derive(Clone, Debug, Default)]
pub struct Evidence {
    pub traces: TraceSet,
}
