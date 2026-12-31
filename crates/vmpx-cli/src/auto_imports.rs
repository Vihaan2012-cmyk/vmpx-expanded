//! Import recovery for `vmpx auto`: name the application's encrypted `.idata`
//! slots from a post-init snapshot and bind them in place with a real import
//! directory (the loader fills `FirstThunk`, so the encrypted bytes are
//! overwritten).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use vmpx_disasm::{bind_names, rebuild_import_table};
use vmpx_emulate::snapshot;
use vmpx_pe::PeImage;
use vmpx_rebuild::{AppendSection, append_section, serialize_import_table};
use vmpx_rebuild::{ImportModuleSpec, ImportTarget, clear_security_directory, emit_bound_import_section};

use crate::logkit::Log;

const STUB_REGION: u64 = 0x0000_0020_0000_0000;
const IMPORT_DIRECTORY: usize = 1;
const IAT_DIRECTORY: usize = 12;
const DESCRIPTOR_SIZE: usize = 20;
const FIRST_THUNK_FIELD: usize = 16;

/// Bind imports named from a post-init snapshot: read each `.idata` slot's
/// sentinel and name it by the loader's flattened import order.
pub fn bind(
    log: &Log,
    intact: &PeImage<'_>,
    intact_bytes: &[u8],
    stripped: &[u8],
    snapshot_path: &std::path::Path,
) -> Result<Vec<u8>, String> {
    let base = intact.optional.image_base.0;
    let (_cpu, mem) = snapshot::load(snapshot_path).map_err(|e| format!("snapshot: {e}"))?;
    let names = flattened_import_names(intact);
    let Some(idata) = intact.sections.iter().find(|s| s.name.as_str() == ".idata") else {
        return Err("no .idata section".to_owned());
    };
    let start = idata.virtual_address.0;
    let size = idata.virtual_size.max(idata.size_of_raw_data);
    let mut slots: Vec<(u32, String, String)> = Vec::new();
    for offset in (0..size).step_by(8) {
        let rva = start + offset;
        if let Ok(value) = mem.read_uint(base + u64::from(rva), 8)
            && let Some(index) = value
                .checked_sub(STUB_REGION)
                .filter(|d| d % 8 == 0)
                .map(|d| (d / 8) as usize)
                .filter(|i| *i < names.len())
        {
            let (module, func) = &names[index];
            slots.push((rva, module.clone(), func.clone()));
        }
    }
    bind_slots(log, intact, intact_bytes, stripped, slots)
}

/// The import entry a recovered symbol denotes. `#N` is the sentinel both
/// recovery paths (`flattened_import_names`, `detonate_imports`) use for a
/// name-less by-ordinal import, so it becomes a real ordinal entry the loader
/// resolves by ordinal; a literal `#N` NAME would never resolve to an export.
/// Anything else, including a `#` not followed by a `u16`, stays a by-name
/// import.
fn import_target(name: &str) -> ImportTarget {
    match name.strip_prefix('#').and_then(|n| n.parse::<u16>().ok()) {
        Some(ordinal) => ImportTarget::Ordinal(ordinal),
        None => ImportTarget::Name {
            name: name.to_owned(),
            hint: 0,
        },
    }
}

/// The loader's flattened import order, which assigns each symbol its sentinel.
fn flattened_import_names(intact: &PeImage<'_>) -> Vec<(String, String)> {
    let mut names = Vec::new();
    for module in &intact.report().imports {
        for sym in &module.entries {
            names.push((
                module.name.clone(),
                sym.name
                    .clone()
                    .unwrap_or_else(|| format!("#{}", sym.ordinal.unwrap_or(0))),
            ));
        }
    }
    names
}

/// The import-slot sidecar beside a saved snapshot (`<snapshot>.imports`). It
/// carries the detonation's observed IAT fill so a later `--snapshot` reuse can
/// `bind_slots` without re-detonating -- and, unlike the `.idata`-reading path,
/// it works for samples with no `.idata` section (e.g. win.xpl, whose imports
/// live in a protector-custom table).
pub fn slots_sidecar(snapshot: &Path) -> PathBuf {
    let mut s = snapshot.as_os_str().to_owned();
    s.push(".imports");
    PathBuf::from(s)
}

/// Serialize `(slot_rva, module, symbol)` triples one-per-line as
/// `<rva_hex>\t<module>\t<symbol>`.
pub fn save_import_slots(path: &Path, slots: &[(u32, String, String)]) -> std::io::Result<()> {
    let mut out = String::with_capacity(slots.len() * 48);
    for (rva, module, name) in slots {
        out.push_str(&format!("{rva:08x}\t{module}\t{name}\n"));
    }
    std::fs::write(path, out)
}

/// Inverse of [`save_import_slots`]; malformed lines are skipped.
pub fn load_import_slots(path: &Path) -> std::io::Result<Vec<(u32, String, String)>> {
    let text = std::fs::read_to_string(path)?;
    let mut slots = Vec::new();
    for line in text.lines() {
        let mut it = line.splitn(3, '\t');
        if let (Some(r), Some(m), Some(n)) = (it.next(), it.next(), it.next()) {
            if let Ok(rva) = u32::from_str_radix(r.trim(), 16) {
                slots.push((rva, m.to_owned(), n.to_owned()));
            }
        }
    }
    Ok(slots)
}

/// Bind a set of `(slot_rva, module, symbol)` triples -- from a snapshot or a
/// live detonation -- into a real import directory whose `FirstThunk`s point at
/// the existing `.idata` runs, so the loader fills the slots the code reads.
pub fn bind_slots(
    log: &Log,
    intact: &PeImage<'_>,
    intact_bytes: &[u8],
    stripped: &[u8],
    slots: Vec<(u32, String, String)>,
) -> Result<Vec<u8>, String> {
    let mut by_module: BTreeMap<String, Vec<(u32, String)>> = BTreeMap::new();
    for (rva, module, func) in slots {
        by_module.entry(module).or_default().push((rva, func));
    }
    let total: usize = by_module.values().map(Vec::len).sum();
    if total == 0 {
        return Err("no import slot resolved".to_owned());
    }

    // One descriptor per contiguous run of slots.
    let mut runs: Vec<(String, u32, Vec<String>)> = Vec::new();
    for (module, slots) in &by_module {
        let mut sorted = slots.clone();
        sorted.sort_by_key(|(rva, _)| *rva);
        for (rva, func) in sorted {
            match runs.last_mut() {
                Some((m, start, funcs))
                    if *m == *module
                        && *start + 8 * u32::try_from(funcs.len()).unwrap_or(u32::MAX) == rva =>
                {
                    funcs.push(func);
                }
                _ => runs.push((module.clone(), rva, vec![func])),
            }
        }
    }

    let specs: Vec<ImportModuleSpec> = runs
        .iter()
        .map(|(module, _, funcs)| ImportModuleSpec {
            name: module.clone(),
            symbols: funcs.iter().map(|name| import_target(name)).collect(),
        })
        .collect();
    let section_rva = vmpx_rebuild::next_section_rva(stripped).map_err(|e| e.to_string())?;
    let table = serialize_import_table(intact.optional.kind, section_rva, &specs)
        .map_err(|e| format!("serialize: {e}"))?;

    // Point each descriptor's FirstThunk at its existing .idata run.
    let mut payload = table.bytes.clone();
    for (index, (_, start, _)) in runs.iter().enumerate() {
        let at = index * DESCRIPTOR_SIZE + FIRST_THUNK_FIELD;
        payload
            .get_mut(at..at + 4)
            .ok_or("descriptor past payload")?
            .copy_from_slice(&start.to_le_bytes());
    }
    let rebuilt = append_section(
        stripped,
        AppendSection {
            name: *b".vmpximp",
            data: &payload,
            characteristics: 0xC000_0040,
        },
    )
    .map_err(|e| e.to_string())?;
    let mut image = rebuilt.bytes;

    // Install directory 1 and point the IAT directory at the .idata span.
    let pe_off = u32::from_le_bytes(image[0x3c..0x40].try_into().expect("4")) as usize;
    let dirs = pe_off + 24 + 112;
    let put = |image: &mut Vec<u8>, index: usize, rva: u32, sz: u32| {
        let at = dirs + index * 8;
        image[at..at + 4].copy_from_slice(&rva.to_le_bytes());
        image[at + 4..at + 8].copy_from_slice(&sz.to_le_bytes());
    };
    put(
        &mut image,
        IMPORT_DIRECTORY,
        table.import_directory.rva.0,
        table.import_directory.size,
    );
    let low = runs.iter().map(|(_, s, _)| *s).min().unwrap_or(0);
    let high = runs
        .iter()
        .map(|(_, s, f)| s + 8 * u32::try_from(f.len()).unwrap_or(0))
        .max()
        .unwrap_or(0);
    put(&mut image, IAT_DIRECTORY, low, high.saturating_sub(low));

    let _ = intact_bytes;
    log.step(
        "imports bound",
        &format!(
            "{total} symbol(s) in {} descriptor(s) over {} module(s)",
            runs.len(),
            by_module.len()
        ),
    );
    Ok(image)
}

/// Reference exports used to name recovered imports: an explicit static export
/// catalog when `VMPX_EXPORT_CATALOG` points at one (host-independent -- no host
/// DLLs, no execution), otherwise the host's System32. The catalog lets import
/// naming work when analysing a Windows binary on a non-Windows host, or when the
/// host lacks the target's DLLs.
fn reference_exports(log: &Log) -> Vec<(String, BTreeSet<String>)> {
    if let Some(path) = std::env::var_os("VMPX_EXPORT_CATALOG") {
        match std::fs::read(Path::new(&path)).map_err(|e| e.to_string()).and_then(|d| parse_export_catalog(&d)) {
            Ok(catalog) if !catalog.is_empty() => {
                log.trace("imports", &format!("export catalog: {} modules", catalog.len()));
                return catalog;
            }
            Ok(_) => log.warn("VMPX_EXPORT_CATALOG is empty; falling back to host System32"),
            Err(error) => {
                log.warn(&format!("VMPX_EXPORT_CATALOG load failed ({error}); falling back to host System32"));
            }
        }
    }
    system_dll_exports()
}

/// Parse an export catalog JSON. Accepts either a flat `{ "dll": ["Sym", ...] }`
/// map or the richer `{ "modules": { "dll": { "exports": [ { "name": "Sym" } ] } } }`
/// shape (so an unthemidator-style catalog can be reused directly). A `<guid>_`
/// prefix some catalogs put on apiset module keys is stripped.
fn parse_export_catalog(data: &[u8]) -> Result<Vec<(String, BTreeSet<String>)>, String> {
    let value: serde_json::Value = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    let modules = value.get("modules").unwrap_or(&value);
    let object = modules.as_object().ok_or("catalog is not a JSON object")?;
    let mut out = Vec::new();
    for (key, entry) in object {
        let mut names = BTreeSet::new();
        if let Some(array) = entry.as_array() {
            names.extend(array.iter().filter_map(|n| n.as_str().map(str::to_owned)));
        } else if let Some(exports) = entry.get("exports").and_then(serde_json::Value::as_array) {
            names.extend(
                exports
                    .iter()
                    .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str).map(str::to_owned)),
            );
        }
        if !names.is_empty() {
            out.push((catalog_module_name(key), names));
        }
    }
    Ok(out)
}

/// Strip a leading `<guid>_` prefix some catalogs put on apiset module keys,
/// leaving the real DLL name.
fn catalog_module_name(key: &str) -> String {
    if let Some((prefix, rest)) = key.split_once('_') {
        if prefix.len() == 36 && prefix.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
            return rest.to_owned();
        }
    }
    key.to_owned()
}

/// Load on-disk export tables for the common System32 DLLs (static reference
/// data; no execution). A DLL that cannot be read or parsed is skipped.
fn system_dll_exports() -> Vec<(String, BTreeSet<String>)> {
    const COMMON: &[&str] = &[
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll",
        "shell32.dll", "ole32.dll", "oleaut32.dll", "msvcrt.dll", "ucrtbase.dll", "ws2_32.dll",
    ];
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:/Windows".to_owned());
    let mut out = Vec::new();
    for dll in COMMON {
        let Ok(data) = std::fs::read(format!("{root}/System32/{dll}")) else {
            continue;
        };
        let Ok(pe) = PeImage::parse(&data) else { continue };
        if let Some(exports) = pe.report().exports {
            let set: BTreeSet<String> = exports.symbols.iter().filter_map(|s| s.name.clone()).collect();
            out.push(((*dll).to_owned(), set));
        }
    }
    out
}

/// Bind statically recovered import `names` to their exporting DLL and EMIT a
/// fresh, descriptive import directory into `image` (a `.vmpsimp` section plus
/// installed directory entries). Returns the new image and the bound
/// `(module_count, symbol_count)`, or `None` when nothing was recovered, no name
/// bound to a reference DLL, or emission failed. This is descriptive: for a
/// fully-virtualized host it names the imports and makes them parser-valid, but
/// does not rewire the VM call sites. Never used when imports are already bound.
pub fn emit_static_imports(
    log: &Log,
    image: &[u8],
    names: &[String],
) -> Option<(Vec<u8>, usize, usize)> {
    if names.is_empty() {
        return None;
    }
    let exports = reference_exports(log);
    if exports.is_empty() {
        log.warn("no reference DLLs available to bind imports; skipping static import emit");
        return None;
    }
    let bound = bind_names(names, &exports);
    let modules = rebuild_import_table(&bound, 0x1000);
    if modules.is_empty() {
        log.info("no recovered name bound to a reference DLL; no import directory emitted");
        return None;
    }
    let image = match clear_security_directory(image) {
        Ok((bytes, true)) => {
            log.trace("emit imports", "cleared stale certificate-table directory (image is unsigned)");
            bytes
        }
        Ok((bytes, false)) => bytes,
        Err(error) => {
            log.warn(&format!("could not clear security directory: {error}"));
            return None;
        }
    };
    match emit_bound_import_section(&image, &modules, *b".vmpsimp") {
        Ok(emitted) => Some((emitted.bytes, emitted.module_count, emitted.symbol_count)),
        Err(error) => {
            log.warn(&format!("static import emit failed: {error}"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{import_target, parse_export_catalog};
    use vmpx_rebuild::ImportTarget;

    #[test]
    fn export_catalog_parses_flat_and_rich_schemas() {
        // Flat `{ dll: [names] }`.
        let flat = br#"{ "kernel32.dll": ["ExitProcess", "GetProcAddress"] }"#;
        let parsed = parse_export_catalog(flat).expect("flat catalog parses");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "kernel32.dll");
        assert!(parsed[0].1.contains("ExitProcess"));

        // Rich `{ modules: { dll: { exports: [ { name } ] } } }` with a guid-prefixed key.
        let rich = br#"{ "modules": {
            "user32.dll": { "exports": [ { "name": "MessageBoxW", "ordinal": 1 } ] },
            "07409496-a423-4a3e-b620-2cfb01a9318d_hyperv-computenetwork.dll": { "exports": [ { "name": "HcnOpenNetwork" } ] }
        } }"#;
        let parsed = parse_export_catalog(rich).expect("rich catalog parses");
        let by_module: std::collections::BTreeMap<_, _> =
            parsed.iter().map(|(m, s)| (m.as_str(), s)).collect();
        assert!(by_module["user32.dll"].contains("MessageBoxW"));
        // The guid prefix is stripped, leaving the real DLL name.
        assert!(by_module["hyperv-computenetwork.dll"].contains("HcnOpenNetwork"));
    }

    #[test]
    fn ordinal_sentinel_becomes_a_by_ordinal_import() {
        assert_eq!(import_target("#123"), ImportTarget::Ordinal(123));
        assert_eq!(import_target("#0"), ImportTarget::Ordinal(0));
        assert_eq!(import_target("#65535"), ImportTarget::Ordinal(65535));
    }

    #[test]
    fn real_names_stay_by_name() {
        assert_eq!(
            import_target("MessageBoxW"),
            ImportTarget::Name {
                name: "MessageBoxW".to_owned(),
                hint: 0
            }
        );
    }

    #[test]
    fn non_numeric_or_overflowing_hash_stays_a_name() {
        // A `#` not followed by a u16 is not an ordinal sentinel.
        assert_eq!(
            import_target("#notanumber"),
            ImportTarget::Name {
                name: "#notanumber".to_owned(),
                hint: 0
            }
        );
        assert_eq!(
            import_target("#99999"),
            ImportTarget::Name {
                name: "#99999".to_owned(),
                hint: 0
            }
        );
    }
}
