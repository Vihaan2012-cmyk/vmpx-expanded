//! The M0 detector library: three primitives that recover VIP, VSP and the
//! handler/dispatch register from a trace set -- the relational equivalents of
//! the hand-coded `pick_vip`, `detect_vsp_register`, and handler-role recovery.

use std::collections::HashMap;

use iced_x86::Register;

use crate::evidence::{Evidence, GPR64, RSP_IDX};
use crate::relation::{Detector, Relation, RelationKind};

/// A confidence ratio of two event tallies. The counts are small (bounded by the
/// trace length), so the `f64` conversion is exact in practice.
#[allow(clippy::cast_precision_loss)]
fn ratio(num: usize, den: usize) -> f64 {
    num as f64 / den as f64
}

/// A GPR whose value steps by small, consistent, non-zero deltas between
/// consecutive dispatches: the VM instruction pointer walking the bytecode.
pub struct Monotonic;

/// Largest absolute delta still counted as a "step" (a VIP advances by a handful
/// of bytes per instruction; a data value jumps by arbitrary amounts).
const STEP_BOUND: u64 = 0x40;

impl Detector for Monotonic {
    fn detect(&self, evidence: &Evidence) -> Vec<Relation> {
        let mut out = Vec::new();
        for (i, &reg) in GPR64.iter().enumerate() {
            if i == RSP_IDX {
                continue;
            }
            let (mut stepped, mut total) = (0usize, 0usize);
            for trace in &evidence.traces {
                for w in trace.snapshots.windows(2) {
                    let delta = w[1].regs[i].wrapping_sub(w[0].regs[i]);
                    // Signed magnitude of a wrapping delta, without an i64 cast.
                    let mag = delta.min(delta.wrapping_neg());
                    total += 1;
                    if mag != 0 && mag <= STEP_BOUND {
                        stepped += 1;
                    }
                }
            }
            if total == 0 {
                continue;
            }
            let frac = ratio(stepped, total);
            if frac >= 0.6 {
                out.push(Relation {
                    kind: RelationKind::Monotonic,
                    actor: reg,
                    confidence: frac,
                    evidence: format!("{stepped}/{total} transitions are small non-zero steps"),
                });
            }
        }
        out
    }
}

/// A GPR that stays inside a stack window of RSP and moves over time: a pointer
/// into the VM stack region (distinct from the bytecode-region VIP, which also
/// steps but lives far from RSP).
pub struct TracksStackPointer;

/// How close to RSP a value must stay to count as a stack-region pointer.
const STACK_WINDOW: u64 = 0x10000;

impl Detector for TracksStackPointer {
    fn detect(&self, evidence: &Evidence) -> Vec<Relation> {
        let mut out = Vec::new();
        for (i, &reg) in GPR64.iter().enumerate() {
            if i == RSP_IDX {
                continue;
            }
            let (mut in_window, mut total) = (0usize, 0usize);
            let mut first: Option<u64> = None;
            let mut moved = false;
            for trace in &evidence.traces {
                for s in &trace.snapshots {
                    let rsp = s.regs[RSP_IDX];
                    let v = s.regs[i];
                    total += 1;
                    if v.abs_diff(rsp) <= STACK_WINDOW {
                        in_window += 1;
                    }
                    match first {
                        None => first = Some(v),
                        Some(f) if f != v => moved = true,
                        _ => {}
                    }
                }
            }
            if total == 0 {
                continue;
            }
            let frac = ratio(in_window, total);
            if frac >= 0.8 && moved {
                out.push(Relation {
                    kind: RelationKind::TracksStackPointer,
                    actor: reg,
                    confidence: frac,
                    evidence: format!("{in_window}/{total} snapshots within a stack window of RSP, value moves"),
                });
            }
        }
        out
    }
}

/// The register the indirect dispatch transfers through: taken from the recorded
/// `dispatch_reg` when present, else inferred as the GPR that most often already
/// holds the next dispatch's RIP.
pub struct FeedsIndirectBranch;

impl Detector for FeedsIndirectBranch {
    fn detect(&self, evidence: &Evidence) -> Vec<Relation> {
        let mut votes: HashMap<Register, usize> = HashMap::new();
        let mut total = 0usize;
        for trace in &evidence.traces {
            for s in &trace.snapshots {
                if let Some(r) = s.dispatch_reg {
                    *votes.entry(r).or_default() += 1;
                    total += 1;
                }
            }
            // Structural fallback: a register already holding the *next* snapshot's
            // RIP is the handler the dispatch jumps through.
            for w in trace.snapshots.windows(2) {
                if w[0].dispatch_reg.is_some() {
                    continue;
                }
                let next_rip = w[1].rip;
                for (i, &v) in w[0].regs.iter().enumerate() {
                    if i != RSP_IDX && v == next_rip && next_rip != 0 {
                        *votes.entry(GPR64[i]).or_default() += 1;
                        total += 1;
                    }
                }
            }
        }
        if total == 0 {
            return Vec::new();
        }
        votes
            .into_iter()
            .map(|(actor, n)| Relation {
                kind: RelationKind::FeedsIndirectBranch,
                actor,
                confidence: ratio(n, total),
                evidence: format!("{n}/{total} dispatches transfer through it"),
            })
            .collect()
    }
}

/// Mines relations from the *static* facts in [`Evidence::static_facts`], so a
/// cold-code signal votes into the same graph as the dynamic detectors. A no-op
/// when no static facts are present. Static confidences are deliberately modest
/// priors (0.5) -- strong enough to break a dynamic tie or seed a role a trace
/// never exercised, never strong enough to override agreeing dynamic evidence.
pub struct StaticHints;

/// The prior weight of a single static fact, below any confident dynamic
/// relation (which approach 1.0) but able to decide an otherwise-even graph.
const STATIC_PRIOR: f64 = 0.5;

impl Detector for StaticHints {
    fn detect(&self, evidence: &Evidence) -> Vec<Relation> {
        let Some(facts) = &evidence.static_facts else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &(reg, delta) in &facts.advance_sites {
            out.push(Relation {
                kind: RelationKind::Monotonic,
                actor: reg,
                confidence: STATIC_PRIOR,
                evidence: format!("static: advanced by small immediate {delta:#x}"),
            });
        }
        if let Some(reg) = facts.dispatch_reg {
            out.push(Relation {
                kind: RelationKind::FeedsIndirectBranch,
                actor: reg,
                confidence: STATIC_PRIOR,
                evidence: "static: terminal indirect branch transfers through it".to_owned(),
            });
        }
        for &reg in &facts.stack_trackers {
            out.push(Relation {
                kind: RelationKind::TracksStackPointer,
                actor: reg,
                confidence: STATIC_PRIOR,
                evidence: "static: seeded from RSP (mov/lea) -- VM-stack-pointer init".to_owned(),
            });
        }
        out
    }
}
