//! Role synthesis: assign the architectural roles from the mined relations.
//!
//! M3 (this file): a weighted constraint solve over the whole relation graph.
//! Each role scores every candidate register by the summed confidence of the
//! relations that support it; the solve then picks the distinct-register
//! assignment of maximum total score, so the mutual-exclusion constraints (VIP,
//! VSP and handler are three different registers, even though a VSP also steps
//! and a handler table can be laid out to step) are resolved *globally* rather
//! than by the earlier greedy order-of-operations. The search is exact: three
//! roles over sixteen registers is a few thousand combinations.

use iced_x86::Register;

use crate::evidence::GPR64;
use crate::relation::{Relation, RelationKind};

/// The recovered VM register roles. `None` where no relation supported it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleAssignment {
    pub vip: Option<Register>,
    pub vsp: Option<Register>,
    pub handler: Option<Register>,
}

/// The three roles, each scored from the relation kind that evidences it.
const ROLES: [RelationKind; 3] =
    [RelationKind::Monotonic, RelationKind::TracksStackPointer, RelationKind::FeedsIndirectBranch];

/// Summed confidence that `reg` plays the role evidenced by `kind`. Multiple
/// relations of the same kind for one register (e.g. a static prior plus a
/// dynamic observation) add, so corroborating evidence wins -- this is what
/// makes the solve a graph solve and not a single-relation pick.
fn score(relations: &[Relation], kind: RelationKind, reg: Register) -> f64 {
    relations
        .iter()
        .filter(|r| r.kind == kind && r.actor == reg)
        .map(|r| r.confidence)
        .sum()
}

/// Synthesize the role assignment by an exact weighted constraint solve.
///
/// Maximises `score(vip=VIP) + score(vsp=VSP) + score(handler=handler)` over all
/// assignments where the three chosen registers are distinct, allowing a role to
/// be left unassigned (contributing 0) when every candidate is better spent
/// elsewhere or unsupported.
#[must_use]
pub fn synthesize(relations: &[Relation]) -> RoleAssignment {
    // Candidate list per role: registers with positive support, plus `None`.
    let candidates: Vec<Vec<(Option<Register>, f64)>> = ROLES
        .iter()
        .map(|&kind| {
            let mut v: Vec<(Option<Register>, f64)> = GPR64
                .iter()
                .filter_map(|&reg| {
                    let s = score(relations, kind, reg);
                    (s > 0.0).then_some((Some(reg), s))
                })
                .collect();
            v.push((None, 0.0)); // the role may stay unassigned
            v
        })
        .collect();

    let mut best: (f64, [Option<Register>; 3]) = (-1.0, [None; 3]);
    for &(vip, sv) in &candidates[0] {
        for &(vsp, ss) in &candidates[1] {
            if vsp.is_some() && vsp == vip {
                continue;
            }
            for &(handler, sh) in &candidates[2] {
                if handler.is_some() && (handler == vip || handler == vsp) {
                    continue;
                }
                let total = sv + ss + sh;
                // Prefer higher total; on a tie, prefer the assignment that fills
                // more roles (deterministic, and a filled role beats a gap).
                let filled = usize::from(vip.is_some())
                    + usize::from(vsp.is_some())
                    + usize::from(handler.is_some());
                let best_filled = best.1.iter().filter(|r| r.is_some()).count();
                if total > best.0 + 1e-9
                    || ((total - best.0).abs() <= 1e-9 && filled > best_filled)
                {
                    best = (total, [vip, vsp, handler]);
                }
            }
        }
    }

    RoleAssignment { vip: best.1[0], vsp: best.1[1], handler: best.1[2] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(kind: RelationKind, actor: Register, confidence: f64) -> Relation {
        Relation { kind, actor, confidence, evidence: String::new() }
    }

    #[test]
    fn simple_disjoint_roles_assign_directly() {
        let rels = vec![
            rel(RelationKind::Monotonic, Register::RBX, 0.9),
            rel(RelationKind::TracksStackPointer, Register::R9, 0.95),
            rel(RelationKind::FeedsIndirectBranch, Register::RSI, 0.8),
        ];
        let roles = synthesize(&rels);
        assert_eq!(roles.vip, Some(Register::RBX));
        assert_eq!(roles.vsp, Some(Register::R9));
        assert_eq!(roles.handler, Some(Register::RSI));
    }

    #[test]
    fn mutual_exclusion_is_enforced() {
        // RBX is the best (only) VSP and also monotonic; a second register (RSI)
        // is monotonic. The solve must give VSP=RBX and VIP=RSI -- never RBX twice.
        let rels = vec![
            rel(RelationKind::Monotonic, Register::RBX, 0.9),
            rel(RelationKind::TracksStackPointer, Register::RBX, 0.85),
            rel(RelationKind::Monotonic, Register::RSI, 0.7),
        ];
        let roles = synthesize(&rels);
        assert_eq!(roles.vsp, Some(Register::RBX));
        assert_eq!(roles.vip, Some(Register::RSI));
        assert_ne!(roles.vip, roles.vsp);
    }

    #[test]
    fn weighted_solve_beats_greedy_on_a_contested_register() {
        // RSI both feeds the branch (0.9) and steps (0.9); RDI weakly feeds the
        // branch (0.6); RBX weakly steps (0.5). A greedy "assign handler first"
        // grabs RSI for handler and leaves VIP=RBX (total 1.4). The global solve
        // sees handler=RDI + VIP=RSI (total 1.5) is better and takes it.
        let rels = vec![
            rel(RelationKind::FeedsIndirectBranch, Register::RSI, 0.9),
            rel(RelationKind::Monotonic, Register::RSI, 0.9),
            rel(RelationKind::FeedsIndirectBranch, Register::RDI, 0.6),
            rel(RelationKind::Monotonic, Register::RBX, 0.5),
        ];
        let roles = synthesize(&rels);
        assert_eq!(roles.vip, Some(Register::RSI), "VIP should claim the strong monotonic register");
        assert_eq!(roles.handler, Some(Register::RDI), "handler takes the second-best to maximise total");
    }

    #[test]
    fn corroborating_relations_sum() {
        // A static prior (0.5) plus a dynamic observation (0.5) on the same
        // register for the same role outweighs a lone 0.9 competitor.
        let rels = vec![
            rel(RelationKind::Monotonic, Register::R12, 0.5),
            rel(RelationKind::Monotonic, Register::R12, 0.5),
            rel(RelationKind::Monotonic, Register::RBX, 0.9),
        ];
        let roles = synthesize(&rels);
        assert_eq!(roles.vip, Some(Register::R12), "0.5+0.5 summed support beats a single 0.9");
    }

    #[test]
    fn no_relations_yields_no_roles() {
        assert_eq!(synthesize(&[]), RoleAssignment::default());
    }
}
