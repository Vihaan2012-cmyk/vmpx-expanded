//! `vmpx-relations` -- the autonomous method builder.
//!
//! The thesis: every software protection is a set of *relationships* among
//! registers, memory and control flow. Instead of hand-coding one recognizer per
//! protection family, this crate mines those relationships from evidence (static
//! facts + concrete traces) and *synthesizes* the devirtualization method -- the
//! register roles, and later the decode transform and dispatch model. A "method"
//! becomes discovered data, not hand-written code, so a new family is a new
//! detector rather than a new subsystem.
//!
//! Milestones (all complete):
//! * **M0** -- data contract + the three dynamic detectors (`Monotonic`,
//!   `TracksStackPointer`, `FeedsIndirectBranch`) recovering VIP / VSP / handler.
//! * **M1** -- input reconstruction ([`inputs`]) and static-fact fusion
//!   ([`statik`] + [`detectors::StaticHints`]): cold code and hot traces vote
//!   into one relation graph.
//! * **M2** -- decode-[`transform`] synthesis (affine over GF(2)) and
//!   [`dispatch`]-model classification.
//! * **M3** -- [`role`] synthesis as an exact weighted constraint solve over the
//!   whole graph, with global mutual exclusion.

pub mod detectors;
pub mod dispatch;
pub mod evidence;
pub mod inputs;
pub mod relation;
pub mod role;
pub mod statik;
pub mod transform;

use detectors::{FeedsIndirectBranch, Monotonic, StaticHints, TracksStackPointer};
use dispatch::DispatchModel;
use evidence::Evidence;
use relation::{Detector, Relation};
use role::RoleAssignment;

/// The output of a discovery run: the register roles and the relations that
/// justify them (M0), plus the classified dispatch mechanism (M2).
#[derive(Clone, Debug, Default)]
pub struct DiscoveredMethod {
    pub roles: RoleAssignment,
    pub relations: Vec<Relation>,
    /// How the VM computes its next handler, when dispatch observations are
    /// present in the evidence (else [`DispatchModel::Unknown`]).
    pub dispatch: DispatchModel,
}

/// The default detector set: the three dynamic primitives plus the static-fact
/// hinter (a no-op unless [`Evidence::static_facts`] is present).
#[must_use]
pub fn default_detectors() -> Vec<Box<dyn Detector>> {
    vec![
        Box::new(Monotonic),
        Box::new(TracksStackPointer),
        Box::new(FeedsIndirectBranch),
        Box::new(StaticHints),
    ]
}

/// Discover a method from evidence: mine relations, then synthesize roles.
#[must_use]
pub fn discover(evidence: &Evidence) -> DiscoveredMethod {
    let detectors = default_detectors();
    let refs: Vec<&dyn Detector> = detectors.iter().map(AsRef::as_ref).collect();
    let relations = relation::mine(evidence, &refs);
    let roles = role::synthesize(&relations);
    let dispatch = dispatch::classify(evidence);
    DiscoveredMethod { roles, relations, dispatch }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::{StateSnapshot, Trace};
    use iced_x86::Register;

    /// A synthetic trace with a known answer: RBX is the stepping VIP, R9 is a
    /// stack-region VSP (also steps, so it tests the VIP/VSP disambiguation), R14
    /// is the dispatch register. The engine must recover all three with no
    /// protection-specific code.
    fn synthetic_trace() -> Trace {
        let rsp = 0x9000u64;
        let mut snaps = Vec::new();
        for k in 0..8u64 {
            let mut regs = [0u64; 16];
            regs[4] = rsp; // RSP, stable
            regs[3] = 0x0040_1000 + k * 4; // RBX: VIP, steps +4, far from RSP
            regs[9] = rsp - 0x100 - k * 8; // R9: VSP, near RSP, steps -8
            // R14: handler target -- scattered across the handler table, as real
            // dispatch targets are (not a smooth sequence).
            let target = 0x0050_0000 + (k.wrapping_mul(0x9e37_79b9) & 0xf_fff0);
            regs[14] = target;
            regs[0] = 0xdead_0000 ^ (k * 0x9e37); // RAX: noise
            snaps.push(StateSnapshot {
                regs,
                rip: target,
                dispatch_reg: Some(Register::R14),
            });
        }
        Trace { snapshots: snaps, edges: Vec::new(), dispatch: Vec::new() }
    }

    #[test]
    fn recovers_vip_vsp_handler_with_no_handcoding() {
        let ev = Evidence { traces: vec![synthetic_trace()], static_facts: None };
        let m = discover(&ev);
        assert_eq!(m.roles.vip, Some(Register::RBX), "VIP should be the stepping, off-stack register");
        assert_eq!(m.roles.vsp, Some(Register::R9), "VSP should be the stack-tracking register");
        assert_eq!(m.roles.handler, Some(Register::R14), "handler should be the dispatch register");
    }

    #[test]
    fn vip_is_not_the_vsp_even_though_both_step() {
        // The whole point of the cross-constraint: R9 steps too, but it is pinned
        // as VSP by its stack relationship, so the VIP must be RBX, not R9.
        let ev = Evidence { traces: vec![synthetic_trace()], static_facts: None };
        let m = discover(&ev);
        assert_ne!(m.roles.vip, m.roles.vsp);
        assert_ne!(m.roles.vip, Some(Register::R9));
    }

    #[test]
    fn empty_evidence_yields_no_roles() {
        let m = discover(&Evidence::default());
        assert_eq!(m.roles, RoleAssignment::default());
        assert!(m.relations.is_empty());
    }
}
