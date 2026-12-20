//! The relation primitive: a scored fact about how a register behaves, mined by
//! a [`Detector`]. Roles are synthesized from these, so adding a protection
//! family is adding a detector -- never a new subsystem.

use iced_x86::Register;

use crate::evidence::Evidence;

/// The kind of relationship a [`Relation`] asserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelationKind {
    /// Steps by small, consistent, non-zero deltas across dispatches -> VIP.
    Monotonic,
    /// Stays within a stack window of RSP and moves -> VSP (VM stack pointer).
    TracksStackPointer,
    /// The register the indirect dispatch transfers through -> handler / VM-RIP.
    FeedsIndirectBranch,
}

/// One mined fact: `actor` has relationship `kind`, with `confidence` in 0..=1.
#[derive(Clone, Debug)]
pub struct Relation {
    pub kind: RelationKind,
    pub actor: Register,
    pub confidence: f64,
    pub evidence: String,
}

/// A detector turns evidence into scored relations. The library of detectors is
/// the whole extensibility surface of the engine.
pub trait Detector {
    fn detect(&self, evidence: &Evidence) -> Vec<Relation>;
}

/// Run a detector set over the evidence and collect every relation found.
#[must_use]
pub fn mine(evidence: &Evidence, detectors: &[&dyn Detector]) -> Vec<Relation> {
    detectors.iter().flat_map(|d| d.detect(evidence)).collect()
}
