//! vmpx general static-recovery engine -- core.
//!
//! The foundation of a protection-agnostic static recovery engine: recover a
//! function's *semantics* (its input->output form as IR), not its syntax, so
//! the result is invariant under any semantics-preserving transform
//! (virtualisation, mutation, flattening, packing). This crate holds the three
//! pieces the rest of the engine (ISA transfer functions, whole-program
//! symex<->CFG fixpoint, mutable-code memory) is built on:
//!
//! - [`ir`]: an interned (hash-consed) expression DAG -- O(1) structural
//!   equality, `Ref`-memoisable passes.
//! - [`simplify`]: the strong symex simplifier -- constant folding, algebraic
//!   identities, MBA cancellation, and reversible-permutation cancellation,
//!   all memoised so the pass is linear in DAG size.
//! - [`provenance`]: the value lattice and the frontier of true primitives.

pub mod bridge;
pub mod engine;
pub mod format;
pub mod ir;
pub mod mem;
pub mod provenance;
pub mod simplify;
#[cfg(feature = "smt")]
pub mod solver;
pub mod state;

#[cfg(test)]
mod tests;
