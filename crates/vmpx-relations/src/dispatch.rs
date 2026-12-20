//! Dispatch-model detection (M2): classify HOW a VM computes its next handler,
//! from observations of each indirect transfer. This is the mechanism that sets
//! the hard walls apart -- a static keyed table is statically recoverable, a
//! stack-relative runtime table is not (it needs a concrete `rsp`), an add-delta
//! chain advances a pointer, a direct jump holds the target in a register.

use crate::evidence::Evidence;

/// How the handler register obtained the value it dispatched through, for one
/// observed indirect transfer. The caller (emulator) fills this from the
/// provenance of the dispatch operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandlerSource {
    /// Target came straight from a register or an immediate (`jmp reg`).
    Register,
    /// Target was loaded from memory -- a dispatch table. `stack_relative` marks
    /// a table addressed off `rsp`/the VM frame (built per call) vs a static or
    /// image-relative base.
    TableLoad { stack_relative: bool },
    /// Target was computed by advancing a pointer (VIP/handler) by a decoded
    /// delta -- the `add; jmp` inline-advance dispatch.
    AddDelta,
    /// Provenance not established.
    Unknown,
}

/// One observed indirect dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchObservation {
    pub site: u64,
    pub target: u64,
    pub source: HandlerSource,
}

/// The classified dispatch mechanism of a VM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DispatchModel {
    /// `jmp reg` / immediate -- target held directly.
    Direct,
    /// Static or image-relative handler table: statically recoverable.
    KeyedTable,
    /// Table addressed off the runtime stack/VM frame: needs a concrete `rsp`,
    /// not statically recoverable (the vmp312 / voices38 / cl650 wall).
    StackRelativeTable,
    /// Inline pointer-advance dispatch (`add; jmp`).
    AddDelta,
    /// Observations disagree -- more than one mechanism in the same VM.
    Mixed,
    #[default]
    Unknown,
}

/// Classify the dispatch model from the dominant [`HandlerSource`] across all
/// observed transfers. A clear majority (all agreeing, ignoring `Unknown`) gives
/// that model; genuine disagreement is reported as [`DispatchModel::Mixed`]
/// rather than guessed.
#[must_use]
pub fn classify(evidence: &Evidence) -> DispatchModel {
    let (mut direct, mut keyed, mut stack, mut delta) = (0u32, 0u32, 0u32, 0u32);
    for t in &evidence.traces {
        for o in &t.dispatch {
            match o.source {
                HandlerSource::Register => direct += 1,
                HandlerSource::TableLoad { stack_relative: true } => stack += 1,
                HandlerSource::TableLoad { stack_relative: false } => keyed += 1,
                HandlerSource::AddDelta => delta += 1,
                HandlerSource::Unknown => {}
            }
        }
    }
    let kinds = [
        (direct, DispatchModel::Direct),
        (keyed, DispatchModel::KeyedTable),
        (stack, DispatchModel::StackRelativeTable),
        (delta, DispatchModel::AddDelta),
    ];
    let present: Vec<DispatchModel> = kinds.iter().filter(|(n, _)| *n > 0).map(|(_, m)| *m).collect();
    match present.as_slice() {
        [] => DispatchModel::Unknown,
        [m] => *m,
        _ => DispatchModel::Mixed,
    }
}

/// Whether this dispatch model can be resolved by static analysis alone. A
/// stack-relative table and an unknown model need a concrete run; the rest are
/// statically recoverable.
#[must_use]
pub fn is_statically_recoverable(model: DispatchModel) -> bool {
    matches!(
        model,
        DispatchModel::Direct | DispatchModel::KeyedTable | DispatchModel::AddDelta
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::Trace;

    fn ev(sources: &[HandlerSource]) -> Evidence {
        let dispatch = sources
            .iter()
            .enumerate()
            .map(|(i, &source)| DispatchObservation { site: i as u64, target: 0x1000 + i as u64, source })
            .collect();
        Evidence { traces: vec![Trace { dispatch, ..Trace::default() }], static_facts: None }
    }

    #[test]
    fn keyed_table_is_recognised_and_static() {
        let m = classify(&ev(&[HandlerSource::TableLoad { stack_relative: false }; 6]));
        assert_eq!(m, DispatchModel::KeyedTable);
        assert!(is_statically_recoverable(m));
    }

    #[test]
    fn stack_relative_table_is_the_non_static_wall() {
        let m = classify(&ev(&[HandlerSource::TableLoad { stack_relative: true }; 6]));
        assert_eq!(m, DispatchModel::StackRelativeTable);
        assert!(!is_statically_recoverable(m), "the runtime-table wall needs a concrete run");
    }

    #[test]
    fn add_delta_and_direct_are_distinguished() {
        assert_eq!(classify(&ev(&[HandlerSource::AddDelta; 4])), DispatchModel::AddDelta);
        assert_eq!(classify(&ev(&[HandlerSource::Register; 4])), DispatchModel::Direct);
    }

    #[test]
    fn disagreement_is_mixed_not_guessed() {
        let m = classify(&ev(&[
            HandlerSource::Register,
            HandlerSource::TableLoad { stack_relative: true },
        ]));
        assert_eq!(m, DispatchModel::Mixed);
    }

    #[test]
    fn unknown_only_yields_unknown() {
        assert_eq!(classify(&ev(&[HandlerSource::Unknown; 3])), DispatchModel::Unknown);
    }
}
