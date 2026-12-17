//! Image-level guard-site neutralisation (reusable form of the `vmpx auto` pass).
//!
//! Given the RVAs of integrity/anti-debug guards, overwrite every 5-byte
//! `call`/`jmp` that reaches one with a pass stub, directly in the mapped image
//! bytes. This is what lets a native graft edit a checksummed code region without
//! the guard over it firing -- no devirtualisation, no expression recovery, just
//! the site patch. It is generalisable: the guard RVA list is the only input.

use std::collections::BTreeSet;

use iced_x86::{Decoder, DecoderOptions, FlowControl};
use vmpx_pe::PeImage;

use crate::{VmDiscoveryLimits, discover_vm_entries};

/// A VM entry classified as a protector guard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuardEntry {
    pub rva: u32,
    pub confidence: u8,
}

/// Collect the subset of `candidate_vas` that are the target of a direct 5-byte
/// near `call`/`jmp` anywhere in `code` (addressed at `code_base`).
fn reached_by_native_branch(
    code: &[u8],
    code_base: u64,
    candidate_vas: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    let mut reached = BTreeSet::new();
    let mut decoder = Decoder::with_ip(64, code, code_base, DecoderOptions::NONE);
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        if matches!(insn.flow_control(), FlowControl::Call | FlowControl::UnconditionalBranch)
            && insn.len() == 5
            && insn.near_branch64() != 0
            && candidate_vas.contains(&insn.near_branch64())
        {
            reached.insert(insn.near_branch64());
        }
    }
    reached
}

/// Classify the protector guards in a mapped image.
///
/// Tightened signal: a guard is a high-confidence VM entry that is **reached by a
/// direct native `call`/`jmp`** -- the protector's own native integrity/anti-debug
/// code invokes its guards directly, whereas the user's virtualised functions are
/// entered only through VM dispatch. This separates true guards from ordinary
/// virtualised functions (which `confidence >= 80` alone does not), collapsing the
/// candidate set to the real guards whose sites [`neutralize_guard_sites`] patches.
#[must_use]
pub fn classify_guard_entries(pe: &PeImage<'_>) -> Vec<GuardEntry> {
    let Ok(report) = discover_vm_entries(pe, VmDiscoveryLimits::default()) else {
        return Vec::new();
    };
    let base = pe.optional.image_base.0;
    // High-confidence VM entries are the candidates.
    let candidates: Vec<GuardEntry> = report
        .entries
        .iter()
        .filter(|e| e.confidence >= 80)
        .map(|e| GuardEntry { rva: e.rva.0, confidence: e.confidence })
        .collect();
    let candidate_vas: BTreeSet<u64> = candidates.iter().map(|g| base + u64::from(g.rva)).collect();

    // Keep only those reached by a direct native branch (the protector's own
    // code calling its guards).
    let mut reached: BTreeSet<u64> = BTreeSet::new();
    for section in &pe.sections {
        if section.characteristics & IMAGE_SCN_MEM_EXECUTE == 0 {
            continue;
        }
        let Ok(off) = pe.rva_to_file_offset(section.virtual_address) else { continue };
        let from = off.0 as usize;
        let len = (section.size_of_raw_data as usize).min(pe.data().len().saturating_sub(from));
        if let Some(code) = pe.data().get(from..from + len) {
            let va = base + u64::from(section.virtual_address.0);
            reached.extend(reached_by_native_branch(code, va, &candidate_vas));
        }
    }
    candidates
        .into_iter()
        .filter(|g| reached.contains(&(base + u64::from(g.rva))))
        .collect()
}

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// `mov eax, 1` -- replaces a 5-byte `call <guard>` so the call site yields 1.
const MOV_EAX_1: [u8; 5] = [0xB8, 0x01, 0x00, 0x00, 0x00];
/// `xor eax,eax; inc eax; ret` -- replaces a 5-byte `jmp <guard>` (tail call) with
/// a return-1.
const RETURN_TRUE: [u8; 5] = [0x31, 0xC0, 0xFF, 0xC0, 0xC3];

/// One neutralised guard site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuardSitePatch {
    pub guard_va: u64,
    pub site_va: u64,
    pub is_call: bool,
}

/// Scan a code slice (addressed at `code_base`) for 5-byte near `call`/`jmp`
/// branches to any `guard_vas`, and patch each to its pass stub in place. Returns
/// the patches applied.
#[must_use]
pub fn neutralize_guard_sites_in_code(
    code: &mut [u8],
    code_base: u64,
    guard_vas: &BTreeSet<u64>,
) -> Vec<GuardSitePatch> {
    // Collect hits first (decoder borrows `code` immutably), then patch.
    let mut hits: Vec<(usize, bool, u64)> = Vec::new();
    {
        let mut decoder = Decoder::with_ip(64, code, code_base, DecoderOptions::NONE);
        while decoder.can_decode() {
            let at = decoder.position();
            let insn = decoder.decode();
            if insn.is_invalid() {
                break;
            }
            if matches!(insn.flow_control(), FlowControl::Call | FlowControl::UnconditionalBranch)
                && insn.near_branch64() != 0
                && insn.len() == 5
                && guard_vas.contains(&insn.near_branch64())
            {
                hits.push((at, insn.flow_control() == FlowControl::Call, insn.near_branch64()));
            }
        }
    }
    let mut patched = Vec::new();
    for (at, is_call, guard_va) in hits {
        if let Some(slot) = code.get_mut(at..at + 5) {
            slot.copy_from_slice(if is_call { &MOV_EAX_1 } else { &RETURN_TRUE });
            patched.push(GuardSitePatch { guard_va, site_va: code_base + at as u64, is_call });
        }
    }
    patched
}

/// Neutralise every call/jmp site reaching one of `guard_rvas`, across all
/// executable sections of the mapped `image`.
///
/// # Errors
/// If the image is not a parseable PE.
pub fn neutralize_guard_sites(
    image: &mut [u8],
    guard_rvas: &[u32],
) -> Result<Vec<GuardSitePatch>, String> {
    if guard_rvas.is_empty() {
        return Ok(Vec::new());
    }
    // Resolve the executable section windows (immutable borrow) before mutating.
    let (base, windows) = {
        let pe = PeImage::parse(image).map_err(|e| e.to_string())?;
        let base = pe.optional.image_base.0;
        let windows: Vec<(usize, usize, u64)> = pe
            .sections
            .iter()
            .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
            .filter_map(|s| {
                let off = pe.rva_to_file_offset(s.virtual_address).ok()?.0 as usize;
                let len = (s.size_of_raw_data as usize).min(image.len().saturating_sub(off));
                (len >= 5).then_some((off, len, base + u64::from(s.virtual_address.0)))
            })
            .collect();
        (base, windows)
    };
    let guard_vas: BTreeSet<u64> = guard_rvas.iter().map(|r| base + u64::from(*r)).collect();
    let mut patched = Vec::new();
    for (off, len, va) in windows {
        if let Some(code) = image.get_mut(off..off + len) {
            patched.extend(neutralize_guard_sites_in_code(code, va, &guard_vas));
        }
    }
    Ok(patched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::code_asm::*;

    #[test]
    fn call_and_jmp_to_guard_are_patched_to_pass() {
        // call <guard@0x5000> ; jmp <guard2@0x6000> ; a non-guard call stays.
        let base = 0x1_4000_0000u64;
        let guard = base + 0x5000;
        let guard2 = base + 0x6000;
        let other = base + 0x7000;
        let mut a = CodeAssembler::new(64).unwrap();
        a.call(guard).unwrap();
        a.jmp(guard2).unwrap();
        a.call(other).unwrap();
        let mut code = a.assemble(base).unwrap();
        let before = code.clone();

        let guards: BTreeSet<u64> = [guard, guard2].into_iter().collect();
        let patched = neutralize_guard_sites_in_code(&mut code, base, &guards);
        assert_eq!(patched.len(), 2);
        // First 5 bytes -> mov eax,1 (was a call).
        assert_eq!(&code[0..5], &MOV_EAX_1);
        // Next 5 -> return-true (was a jmp).
        assert_eq!(&code[5..10], &RETURN_TRUE);
        // The non-guard call is untouched.
        assert_eq!(&code[10..], &before[10..]);
    }

    #[test]
    fn empty_guard_list_patches_nothing() {
        let mut code = vec![0x90u8; 16];
        let patched = neutralize_guard_sites_in_code(&mut code, 0x1000, &BTreeSet::new());
        assert!(patched.is_empty());
        assert_eq!(code, vec![0x90u8; 16]);
    }
}
