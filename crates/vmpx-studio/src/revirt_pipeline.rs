//! End-to-end re-virtualization pipeline: compose the proven stages into one
//! call -- lower a graft program to bytecode the ORIGINAL dispatcher runs, place
//! it in `.vmp2`, and repack the result back into the packed PE.
//!
//! Every stage this composes is individually tested:
//!   * `vmpx_vm::lower_graft`           (graft ops -> key-threaded bytecode)
//!   * placement into the mapped `.vmp2` region (here)
//!   * `vmpx_unpack::repack_in_place`   (recompress + reinsert; `.vmp2` edit survives)
//!
//! It operates on the *virtualised original* image: nothing is devirtualised for
//! the build (devirt C is inspection-only). The handler specs and placement are
//! supplied by recovery for the target binary, so this is generalisable.

use std::collections::BTreeMap;

use vmpx_pe::{PeImage, Va};
use vmpx_unpack::{UnpackLimits, repack_in_place, unpack_to_mapped_image};
use vmpx_vm::{GraftOp, HandlerEmitTable, RelativeDispatchState, VmHandlerDecodeSpec};

/// Where and how the re-virtualised bytecode is seeded into `.vmp2`.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// RVA of the `.vmp2` section in the image.
    pub vmp2_rva: u32,
    /// Byte offset within `.vmp2` to place the bytecode.
    pub byte_offset: u32,
    /// Seed rolling key the VM-entry stub establishes before the first handler.
    pub seed_key: u64,
    /// The first handler the entry jumps to (the graft's first op's handler).
    pub first_handler: Va,
    /// Where the final op routes (e.g. the recovered `VmExit` handler).
    pub exit_handler: Va,
}

/// What the pipeline produced.
#[derive(Clone, Debug)]
pub struct RevirtReport {
    pub bytecode_len: usize,
    pub placed_at_rva: u32,
    /// Sections that overflowed their slot during repack (left original, not
    /// rewritten). `.vmp2` fitting is what matters and is checked by the caller.
    pub overflowed: Vec<String>,
}

/// Lower `graft` into VM bytecode, place it in `.vmp2`, and repack into the PE.
///
/// `original_pe` is the virtualised, packed original. `specs` is the recovered
/// `handler VA -> decode spec` map for this binary. Returns the new packed PE and
/// a report.
///
/// # Errors
/// If unpack/parse fails, a graft op has no inline-emittable handler, the
/// bytecode does not fit the chosen `.vmp2` window, or repack fails.
pub fn revirt_graft_into_pe(
    original_pe: &[u8],
    specs: &BTreeMap<Va, VmHandlerDecodeSpec>,
    graft: &[GraftOp],
    placement: &Placement,
) -> Result<(Vec<u8>, RevirtReport), String> {
    let base = PeImage::parse(original_pe).map_err(|e| e.to_string())?.optional.image_base.0;
    let unpacked =
        unpack_to_mapped_image(original_pe, UnpackLimits::default()).map_err(|e| e.to_string())?;
    let mut image = unpacked.image;

    // Lower the graft to bytecode starting at its placement VIP.
    let table = HandlerEmitTable::from_specs(specs);
    let placed_rva = placement.vmp2_rva.checked_add(placement.byte_offset).ok_or("placement rva overflow")?;
    let vip = Va(base + u64::from(placed_rva));
    let start = RelativeDispatchState { vip, rolling_key: placement.seed_key, handler: placement.first_handler };
    let (bytecode, _final) = vmpx_vm::lower_graft(&table, start, graft, placement.exit_handler)?;

    // Place the bytecode into the mapped .vmp2 region.
    let at = placed_rva as usize;
    image
        .get_mut(at..at + bytecode.len())
        .ok_or("bytecode does not fit the chosen .vmp2 window")?
        .copy_from_slice(&bytecode);

    // Recompress + reinsert every opened stream; .vmp2 fits (proven).
    let (new_pe, repack) = repack_in_place(original_pe, &image)?;
    let overflowed = repack.overflowed.iter().map(|(name, ..)| name.clone()).collect();
    Ok((
        new_pe,
        RevirtReport { bytecode_len: bytecode.len(), placed_at_rva: placed_rva, overflowed },
    ))
}
