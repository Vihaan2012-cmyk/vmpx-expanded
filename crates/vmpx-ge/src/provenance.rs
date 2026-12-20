//! The provenance value lattice.
//!
//! Every value the engine tracks carries where it ultimately comes from. A
//! value is *closed* when it bottoms out in the image, the frame, or a callee
//! summary -- i.e. it is a known static function of inputs. Only a genuine
//! environment primitive (`rdrand`, a live `rdtsc`, a syscall reading live
//! OS/hardware state) stays open; those become the explicit frontier that the
//! engine reports instead of failing.

use crate::ir::Ref;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prov {
    /// A known number.
    Concrete(u64),
    /// A read of immutable image memory at this (closed) address expression.
    Image(Ref),
    /// `entry_rsp + k` -- a stack-frame slot.
    Frame(i64),
    /// The return of a callee, to be resolved by that function's summary.
    Summary { func: u32, args: Vec<Ref> },
    /// A true environment leaf: unknowable statically. Named for the frontier.
    Primitive(u32),
    /// No information.
    Top,
}

impl Prov {
    /// A value whose form is recoverable statically (everything but a true
    /// primitive and `Top`).
    #[must_use]
    pub fn is_closed(&self) -> bool {
        matches!(
            self,
            Prov::Concrete(_) | Prov::Image(_) | Prov::Frame(_) | Prov::Summary { .. }
        )
    }

    /// Conservative join for a dataflow merge: equal facts survive, anything
    /// else widens to `Top`.
    #[must_use]
    pub fn join(&self, other: &Prov) -> Prov {
        if self == other { self.clone() } else { Prov::Top }
    }
}

/// The residual the engine reports when closure is incomplete: the minimal set
/// of true-primitive leaves that, if supplied, would concretise the rest.
#[derive(Clone, Debug, Default)]
pub struct Frontier {
    pub leaves: Vec<u32>,
}

impl Frontier {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    pub fn add(&mut self, leaf: u32) {
        if !self.leaves.contains(&leaf) {
            self.leaves.push(leaf);
        }
    }
}
