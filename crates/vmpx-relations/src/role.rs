//! Role synthesis: assign the architectural roles from the mined relations.
//!
//! M0 is a greedy pass with the one cross-constraint that actually matters: the
//! VIP and the VSP both step (both are `Monotonic`), so the VSP is pinned first
//! by its stack relationship and the VIP is the best *other* monotonic register.
//! M3 upgrades this to a weighted constraint solve over the whole graph.

use iced_x86::Register;

use crate::relation::{Relation, RelationKind};

/// The recovered VM register roles. `None` where no relation supported it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleAssignment {
    pub vip: Option<Register>,
    pub vsp: Option<Register>,
    pub handler: Option<Register>,
}

fn best(relations: &[Relation], kind: RelationKind) -> Option<&Relation> {
    relations
        .iter()
        .filter(|r| r.kind == kind)
        .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
}

/// Synthesize the role assignment from a relation graph.
#[must_use]
pub fn synthesize(relations: &[Relation]) -> RoleAssignment {
    let vsp = best(relations, RelationKind::TracksStackPointer).map(|r| r.actor);
    let handler = best(relations, RelationKind::FeedsIndirectBranch).map(|r| r.actor);
    // The VIP is the highest-confidence monotonic register that is NOT already
    // the VSP or the handler. Both of those can also step (the VSP walks the VM
    // stack; a handler table can be laid out so its targets advance), so an
    // unconstrained pick could grab one -- the roles are mutually exclusive.
    let vip = relations
        .iter()
        .filter(|r| {
            r.kind == RelationKind::Monotonic && Some(r.actor) != vsp && Some(r.actor) != handler
        })
        .max_by(|a, b| a.confidence.total_cmp(&b.confidence))
        .map(|r| r.actor);
    RoleAssignment { vip, vsp, handler }
}
