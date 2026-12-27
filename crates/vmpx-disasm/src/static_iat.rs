//! Fully-static import recovery.
//!
//! VMProtect (and its MinGW loader) keep import/DLL names as plaintext strings and
//! build the import descriptor in NATIVE code that `lea`s each name. This module
//! recovers the import names with no VM and no runtime: it collects identifier /
//! `*.dll`-shaped strings from read-only sections, then finds the IP-relative code
//! references into them (the descriptor builder / resolver). The referenced names,
//! in instruction order, are the import list. Exact DLL<->API pairing and IAT-slot
//! binding are a further native-RE step; this gives the names and the DLLs.

use std::collections::{BTreeMap, BTreeSet};

use vmpx_pe::{PeImage, Rva};

use crate::find_ip_relative_references_resync;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// One statically recovered import-name reference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecoveredImport {
    pub name: String,
    pub is_dll: bool,
    /// RVA of the name string.
    pub name_rva: Rva,
    /// RVA of the instruction that references it (descriptor/build order).
    pub ref_rva: Rva,
}

/// Result of fully-static import recovery.
#[derive(Clone, Debug, Default)]
pub struct StaticImportReport {
    /// Code-referenced names, in instruction order (DLL names included, flagged).
    pub imports: Vec<RecoveredImport>,
    /// Distinct `*.dll` names referenced.
    pub dlls: Vec<String>,
    pub candidate_strings: usize,
    pub decodes: usize,
}

impl StaticImportReport {
    /// API (non-DLL) import names, de-duplicated, in first-reference order.
    #[must_use]
    pub fn api_names(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        self.imports
            .iter()
            .filter(|i| !i.is_dll)
            .filter(|i| seen.insert(i.name.clone()))
            .map(|i| i.name.clone())
            .collect()
    }
}

/// A rebuilt import module: a DLL and its bound imports with assigned IAT slots.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundModule {
    pub dll: String,
    /// `(api_name, iat_slot_rva)`, slots assigned sequentially (8 bytes each).
    pub entries: Vec<(String, u32)>,
}

/// Groups DLL-bound imports into a rebuilt import directory, assigning a coherent
/// fresh IAT layout from `iat_base_rva` (8-byte 64-bit slots, a null terminator
/// between modules). This is the loadable import-table skeleton; a loader fills
/// the slots at load time. (The ORIGINAL VM-consumed slots, where they exist, are
/// a separate recovery via the follower's stub->slot resolution.)
#[must_use]
pub fn rebuild_import_table(bound: &[(String, Option<String>)], iat_base_rva: u32) -> Vec<BoundModule> {
    let mut by_dll: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, dll) in bound {
        if let Some(d) = dll {
            by_dll.entry(d.clone()).or_default().push(name.clone());
        }
    }
    let mut modules = Vec::new();
    let mut slot = iat_base_rva;
    for (dll, names) in by_dll {
        let mut entries = Vec::new();
        for n in names {
            entries.push((n, slot));
            slot = slot.saturating_add(8);
        }
        slot = slot.saturating_add(8); // module IAT null terminator
        modules.push(BoundModule { dll, entries });
    }
    modules
}

/// Binds recovered import names to the DLL that exports each, using on-disk
/// export tables as static reference data (no execution). `exports_by_dll` maps a
/// DLL name to its exported-symbol set. A name exported by none is left unbound
/// (`None`) -- honestly, e.g. a statically-linked runtime symbol or a DLL not
/// provided. First matching DLL wins (pass more-specific DLLs first).
#[must_use]
pub fn bind_names(
    names: &[String],
    exports_by_dll: &[(String, BTreeSet<String>)],
) -> Vec<(String, Option<String>)> {
    names
        .iter()
        .map(|n| {
            let dll = exports_by_dll.iter().find(|(_, set)| set.contains(n)).map(|(d, _)| d.clone());
            (n.clone(), dll)
        })
        .collect()
}

/// An identifier- or `*.dll`-shaped name (import-name heuristic).
fn name_like(s: &str) -> bool {
    if !(3..=96).contains(&s.len()) {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    if lower.ends_with(".dll") || lower.ends_with(".sys") {
        return true;
    }
    let first = s.as_bytes()[0];
    if !(first.is_ascii_alphabetic() || matches!(first, b'_' | b'?' | b'@')) {
        return false;
    }
    // Mangled C++ / ordinary identifiers; no spaces (excludes English/format text).
    s.bytes()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'?' | b'@' | b'$' | b'.' | b'<' | b'>' | b'~'))
}

/// Collects `rva -> name` for name-shaped NUL-terminated ASCII strings in
/// non-executable, file-backed sections.
fn candidate_names(pe: &PeImage<'_>, data: &[u8]) -> BTreeMap<u32, String> {
    let mut out = BTreeMap::new();
    for s in &pe.sections {
        if s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0 || s.pointer_to_raw_data.0 == 0 {
            continue;
        }
        let start = s.pointer_to_raw_data.0 as usize;
        let size = (s.size_of_raw_data as usize).min(data.len().saturating_sub(start));
        let bytes = &data[start..start + size];
        let mut i = 0;
        while i < bytes.len() {
            if (0x20..0x7f).contains(&bytes[i]) {
                let begin = i;
                while i < bytes.len() && (0x20..0x7f).contains(&bytes[i]) {
                    i += 1;
                }
                if i < bytes.len()
                    && bytes[i] == 0
                    && let Ok(text) = std::str::from_utf8(&bytes[begin..i])
                    && name_like(text)
                    && let Ok(section_off) = u32::try_from(begin)
                    && let Some(rva) = s.virtual_address.0.checked_add(section_off)
                {
                    out.insert(rva, text.to_string());
                }
            }
            i += 1;
        }
    }
    out
}

/// Recovers import/DLL names fully statically (no VM, no runtime). Never panics.
#[must_use]
pub fn recover_static_imports(pe: &PeImage<'_>, data: &[u8]) -> StaticImportReport {
    let cands = candidate_names(pe, data);
    let candidate_strings = cands.len();
    let targets: BTreeSet<Rva> = cands.keys().map(|&r| Rva(r)).collect();
    if targets.is_empty() {
        return StaticImportReport::default();
    }
    let Ok(refs) = find_ip_relative_references_resync(pe, &targets, &[], 300_000_000) else {
        return StaticImportReport { candidate_strings, ..Default::default() };
    };
    let is_dll = |n: &str| {
        let l = n.to_ascii_lowercase();
        l.ends_with(".dll") || l.ends_with(".sys")
    };
    let mut sorted: Vec<_> =
        refs.references.iter().filter(|r| cands.contains_key(&r.target_rva.0)).collect();
    sorted.sort_by_key(|r| r.instruction_rva.0);

    // The native descriptor builder references names in a DENSE, contiguous run.
    // Scattered UI/resource-string leas are sparse singletons. Cluster by code
    // proximity; keep only dense clusters anchored by a DLL name -- that isolates
    // the import resolver(s) from the thousands of unrelated string references.
    const GAP: u32 = 0x800;
    const MIN_REFS: usize = 10;
    let mut clusters: Vec<Vec<&crate::IpRelativeReference>> = Vec::new();
    for r in sorted {
        match clusters.last_mut() {
            Some(c) if r.instruction_rva.0.saturating_sub(c.last().unwrap().instruction_rva.0) <= GAP => {
                c.push(r);
            }
            _ => clusters.push(vec![r]),
        }
    }

    let mut seen_ref = BTreeSet::new();
    let mut imports = Vec::new();
    let mut dlls = BTreeSet::new();
    for cluster in &clusters {
        let has_dll = cluster.iter().any(|r| cands.get(&r.target_rva.0).is_some_and(|n| is_dll(n)));
        if cluster.len() < MIN_REFS || !has_dll {
            continue;
        }
        for r in cluster {
            let Some(name) = cands.get(&r.target_rva.0) else { continue };
            if !seen_ref.insert(r.instruction_rva.0) {
                continue;
            }
            let dll = is_dll(name);
            if dll {
                dlls.insert(name.clone());
            }
            imports.push(RecoveredImport {
                name: name.clone(),
                is_dll: dll,
                name_rva: r.target_rva,
                ref_rva: r.instruction_rva,
            });
        }
    }
    StaticImportReport {
        imports,
        dlls: dlls.into_iter().collect(),
        candidate_strings,
        decodes: refs.candidate_decodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_import_table_groups_and_assigns_slots() {
        let bound = vec![
            ("ExitProcess".to_string(), Some("kernel32.dll".to_string())),
            ("ZwClose".to_string(), Some("ntdll.dll".to_string())),
            ("GetVersion".to_string(), Some("kernel32.dll".to_string())),
            ("__vbaError".to_string(), None),
        ];
        let modules = rebuild_import_table(&bound, 0x5000);
        assert_eq!(modules.len(), 2); // kernel32, ntdll (unbound dropped)
        let k = modules.iter().find(|m| m.dll == "kernel32.dll").unwrap();
        assert_eq!(k.entries.len(), 2);
        assert_eq!(k.entries[0].1, 0x5000); // first slot at the base
        assert_eq!(k.entries[1].1, 0x5008); // sequential 8-byte slots
        // distinct slots across all modules
        let slots: BTreeSet<u32> = modules.iter().flat_map(|m| m.entries.iter().map(|(_, s)| *s)).collect();
        assert_eq!(slots.len(), 3);
    }

    #[test]
    fn bind_names_matches_exporting_dll() {
        let k32: BTreeSet<String> = ["ExitProcess", "GetVersion"].iter().map(|s| (*s).to_string()).collect();
        let nt: BTreeSet<String> = ["ZwQueryObject"].iter().map(|s| (*s).to_string()).collect();
        let exports = vec![("kernel32.dll".to_string(), k32), ("ntdll.dll".to_string(), nt)];
        let names = ["ExitProcess".to_string(), "ZwQueryObject".to_string(), "__vbaError".to_string()];
        let bound = bind_names(&names, &exports);
        assert_eq!(bound[0], ("ExitProcess".to_string(), Some("kernel32.dll".to_string())));
        assert_eq!(bound[1], ("ZwQueryObject".to_string(), Some("ntdll.dll".to_string())));
        assert_eq!(bound[2], ("__vbaError".to_string(), None)); // msvbvm not provided -> honest unbound
    }

    #[test]
    fn name_like_accepts_imports_rejects_text() {
        assert!(name_like("ExitProcess"));
        assert!(name_like("__vbaError"));
        assert!(name_like("_ZSt9terminatev"));
        assert!(name_like("kernel32.dll"));
        assert!(name_like("?terminate@@YAXXZ"));
        assert!(!name_like("Invalid relocation flags")); // has spaces
        assert!(!name_like("ab")); // too short
        assert!(!name_like("Ordinal: 0064")); // space + colon
    }
}
