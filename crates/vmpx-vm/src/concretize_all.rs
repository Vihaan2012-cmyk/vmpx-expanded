//! Concretise-all: make every guard independent of the mutable image region so
//! editing `.vmp2` (to seat re-virtualised graft bytecode) cannot change any
//! guard's result.
//!
//! It composes two individually-tested primitives:
//!   * [`crate::neutralize`] forces recognized boolean anti-debug / integrity
//!     pass/fail guards onto their clean path (Class A).
//!   * [`crate::concretize_with_immutable_image`] folds checksum / image-load
//!     *values* (the load-bearing Class B key material) to the constants they
//!     take over the INTACT image.
//!
//! A guard still carrying an unresolved image/checksum intrinsic after both runs
//! is surfaced as a residual -- honestly, rather than silently "handled". Those
//! are the known coverage frontier (guards whose checksum address is not a proven
//! constant), not pretended-solved.

use std::collections::BTreeMap;

use serde::Serialize;
use vmpx_pe::PeImage;

use crate::image_concretize::{
    ImageConcretizationError, ImageConcretizationLimits, concretize_with_immutable_image,
};
use crate::neutralize::{NeutralizeOptions, RecoveredGuard, neutralize};
use crate::Expr;

/// Summary of a concretise-all pass.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ConcretizeAllReport {
    pub guards_total: usize,
    /// Boolean guards forced to pass (Class A).
    pub neutralized: usize,
    /// Guards whose checksum / image loads fully folded to constants.
    pub concretized: usize,
    /// Total image/checksum intrinsics resolved across all guards.
    pub resolved_intrinsics: usize,
    /// (guard site RVA, unresolved intrinsics) -- the residual frontier.
    pub residual: Vec<(u32, Vec<String>)>,
}

impl ConcretizeAllReport {
    /// True when no guard still depends on an unresolved image/checksum intrinsic.
    #[must_use]
    pub fn fully_concretized(&self) -> bool {
        self.residual.is_empty()
    }
}

/// Concretise every guard against the intact image. Returns the rewritten guards
/// (boolean guards neutralized, checksum values folded) and a report naming any
/// residuals.
///
/// # Errors
/// Propagates [`ImageConcretizationError`] (expression too large, assignment
/// width mismatch, reconstruction failure).
pub fn concretize_all_guards(
    pe: &PeImage<'_>,
    guards: &[RecoveredGuard],
    intrinsic_assignments: &BTreeMap<String, Expr>,
    imports: &BTreeMap<String, String>,
    limits: ImageConcretizationLimits,
) -> Result<(Vec<RecoveredGuard>, ConcretizeAllReport), ImageConcretizationError> {
    let mut report = ConcretizeAllReport { guards_total: guards.len(), ..Default::default() };

    // 1. Neutralize recognized boolean guards (incl. integrity-checksum pass/fail).
    let (neutralized_guards, actions) = neutralize(guards, imports, NeutralizeOptions { enabled: true });
    report.neutralized = actions.len();

    // 2. Fold each guard's remaining image/checksum VALUES to intact constants.
    let mut out = Vec::with_capacity(neutralized_guards.len());
    for guard in neutralized_guards {
        let folded = concretize_with_immutable_image(pe, &guard.condition, intrinsic_assignments, limits)?;
        report.resolved_intrinsics += folded.resolved_intrinsics;
        if folded.complete && folded.unresolved_intrinsics.is_empty() {
            report.concretized += 1;
        } else {
            report
                .residual
                .push((guard.site.0, folded.unresolved_intrinsics.iter().cloned().collect()));
        }
        out.push(RecoveredGuard { condition: folded.expression, ..guard });
    }
    Ok((out, report))
}
