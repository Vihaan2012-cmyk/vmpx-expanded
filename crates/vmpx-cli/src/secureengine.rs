//! Oreans SecureEngine (Themida / WinLicense / Code Virtualizer) recovery lane
//! for `auto`. The on-disk image is packed (a `.boot` unpacker decrypts the real
//! sections and fills a RWX `.winlice` region at run time), so the static
//! VMProtect unpacker does not apply. Instead we emulated-detonate the image to
//! its OEP in the sandbox — validated byte-exact against a native dump — then
//! flatten the mapped image, rebuild a clean PE, and census the VM entry stubs
//! (calls into `.winlice`), which are the devirtualization targets.

use std::collections::BTreeSet;

use vmpx_emulate::{
    DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, DetonateOptions, SysDllDb, detonate,
    export_reference_from_imports, rebuild_module_pe,
};
use vmpx_pe::PeImage;

/// Section names that mark an Oreans SecureEngine image.
const MARKER_SECTIONS: &[&str] = &[".winlice", ".themida", ".vm_sec"];
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// Does this PE carry Oreans SecureEngine marker sections?
#[must_use]
pub fn is_secureengine(pe: &PeImage) -> bool {
    pe.sections
        .iter()
        .any(|s| MARKER_SECTIONS.iter().any(|m| s.name.eq_ignore_ascii_case(m)))
}

/// Outcome of a SecureEngine recovery run.
pub struct Recovered {
    /// Mapped analysis image (file offset == RVA, length == `SizeOfImage`).
    pub image: Vec<u8>,
    /// Clean rebuilt PE, when an OEP was reached.
    pub rebuilt_pe: Option<Vec<u8>>,
    /// Recovered original entry point (RVA), when reached.
    pub oep_rva: Option<u64>,
    /// `.winlice` VM region as `[lo, hi)` RVA, if present.
    pub vm_region: Option<(u64, u64)>,
    /// Distinct VM entry stubs (call/jmp sites into `.winlice`) — devirt targets.
    pub vm_entries: usize,
    /// Why the detonation ended (for the caller's log).
    pub stop: String,
    /// Retired instruction count.
    pub steps: usize,
}

/// Emulated-unpack a SecureEngine image to OEP and recover what matters.
pub fn recover(pe: &PeImage, max_steps: u64) -> Result<Recovered, String> {
    let base = pe.optional.image_base.0;
    let soi = u64::from(pe.optional.size_of_image);

    // Offline export reference so an import resolver walking the loaded modules'
    // export tables finds real names (identical to the cc_dump recovery path).
    let mut export_reference = export_reference_from_imports(pe);
    let db = SysDllDb::new();
    let mut mods: BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let opts = DetonateOptions { max_steps, export_reference, dump: true, ..Default::default() };
    let r = detonate(pe, &opts).map_err(|e| format!("detonate: {e:?}"))?;
    let dump = r.dump.as_ref().ok_or("detonation produced no dump")?;

    // Flatten every in-image region into a mapped buffer (offset == RVA).
    let mut image = vec![0u8; soi as usize];
    for reg in &dump.regions {
        if reg.va >= base && reg.va < base + soi {
            let off = (reg.va - base) as usize;
            let n = reg.bytes.len().min(image.len().saturating_sub(off));
            image[off..off + n].copy_from_slice(&reg.bytes[..n]);
        }
    }

    let rebuilt_pe = if r.observed.oep.is_some() { rebuild_module_pe(dump, soi).ok() } else { None };

    let vm_region = pe
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".winlice"))
        .map(|s| {
            let lo = u64::from(s.virtual_address.0);
            (lo, lo + u64::from(s.virtual_size))
        });

    let vm_entries = vm_region.map_or(0, |(lo, hi)| census_vm_entries(&image, pe, lo, hi));

    Ok(Recovered {
        image,
        rebuilt_pe,
        oep_rva: r.observed.oep.map(|o| o - base),
        vm_region,
        vm_entries,
        stop: format!("{:?}", r.stop),
        steps: r.steps,
    })
}

/// Count distinct VM entry stubs: direct `call`/`jmp rel32` sites in the native
/// executable sections whose target lands in the `.winlice` VM region. (First-
/// order census — misses indirect `call reg` entries.) RVAs in `[vm_lo, vm_hi)`.
fn census_vm_entries(image: &[u8], pe: &PeImage, vm_lo: u64, vm_hi: u64) -> usize {
    let mut targets = BTreeSet::new();
    for s in &pe.sections {
        let is_x = s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0;
        if !is_x
            || s.name.eq_ignore_ascii_case(".winlice")
            || s.name.eq_ignore_ascii_case(".boot")
        {
            continue;
        }
        let start = s.virtual_address.0 as usize;
        let vs = s.virtual_size as usize;
        if start >= image.len() {
            continue;
        }
        let end = (start + vs).min(image.len());
        let seg = &image[start..end];
        let va = u64::from(s.virtual_address.0);
        let mut i = 0usize;
        while i + 5 <= seg.len() {
            if seg[i] == 0xE8 || seg[i] == 0xE9 {
                let rel = i32::from_le_bytes([seg[i + 1], seg[i + 2], seg[i + 3], seg[i + 4]]);
                let tgt = va
                    .wrapping_add(i as u64 + 5)
                    .wrapping_add(rel as i64 as u64);
                if tgt >= vm_lo && tgt < vm_hi {
                    targets.insert(tgt);
                    i += 5;
                    continue;
                }
            }
            i += 1;
        }
    }
    targets.len()
}
