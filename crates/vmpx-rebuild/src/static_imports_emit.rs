//! Emit a fresh, loadable import directory from statically recovered + bound
//! imports (`vmpx_disasm::{recover_static_imports, bind_names, rebuild_import_table}`).
//!
//! The in-place rebind path (`examples/bindimports.rs`, `auto_imports::bind_slots`)
//! repoints each descriptor's `FirstThunk` at an EXISTING `.idata` run the native
//! loader already reads -- correct for an image whose IAT the code dereferences
//! directly. A fully-virtualized `VMProtect` host (e.g. its `con`) has NO conventional
//! IAT: imports are consumed through the VM, nothing native reads a thunk. For
//! that case the honest artifact is a brand-new import directory with its own IAT,
//! installed in optional-header entries 1 and 12. It makes the binary's import
//! requirement explicit and parser-/loader-valid; it does not redirect any call
//! site (the VM dispatch is unchanged), so it is descriptive, not a patch.
//!
//! This reuses the tested serialize -> append -> install transaction unchanged.

use thiserror::Error;
use vmpx_disasm::BoundModule;
use vmpx_pe::{PeError, PeImage, Rva};

use crate::import_table::{
    ImportModuleSpec, ImportTableError, ImportTarget, SerializedDirectoryRange,
    install_import_directories, serialize_import_table,
};
use crate::{AppendSection, RebuildError, append_section, next_section_rva};

/// `INITIALIZED_DATA` | READ | WRITE: a loader fills the IAT, so it must be writable.
const RW_INITIALIZED_DATA: u32 = 0xC000_0040;

/// The emitted image and a parser-equivalent description of what was installed.
#[derive(Clone, Debug)]
pub struct EmittedImportTable {
    /// The reparsed PE carrying the new import directory.
    pub bytes: Vec<u8>,
    pub section_name: [u8; 8],
    pub section_rva: Rva,
    pub import_directory: SerializedDirectoryRange,
    pub iat_directory: SerializedDirectoryRange,
    pub module_count: usize,
    pub symbol_count: usize,
}

#[derive(Debug, Error)]
pub enum EmitImportsError {
    #[error("no bound imports to emit")]
    NoBoundImports,

    #[error("failed to parse input PE: {0}")]
    Pe(#[source] PeError),

    #[error(transparent)]
    Rebuild(#[from] RebuildError),

    #[error(transparent)]
    ImportTable(#[from] ImportTableError),

    #[error("appended import section landed at {actual:?}, expected {expected:?}")]
    SectionMoved { expected: Rva, actual: Rva },
}

/// Emits a fresh import directory for `modules` into `pe_bytes`, returning the
/// reparsed image.
///
/// Each module's names become by-name imports (hint 0). The serializer assigns
/// the authoritative fresh IAT, so a `BoundModule`'s preview slot RVAs are not
/// used here; the emitted slots are reported in [`EmittedImportTable`]. Modules
/// with no entries (or an empty DLL name) are skipped; at least one named import
/// must remain.
///
/// # Errors
///
/// Returns [`EmitImportsError::NoBoundImports`] when nothing survives, and
/// propagates PE-parse, section-append, and import-serialization/installation
/// errors. The output is reparse-validated by `install_import_directories`.
pub fn emit_bound_import_section(
    pe_bytes: &[u8],
    modules: &[BoundModule],
    section_name: [u8; 8],
) -> Result<EmittedImportTable, EmitImportsError> {
    let kind = PeImage::parse(pe_bytes).map_err(EmitImportsError::Pe)?.optional.kind;

    let specs: Vec<ImportModuleSpec> = modules
        .iter()
        .filter(|module| !module.dll.is_empty() && !module.entries.is_empty())
        .map(|module| ImportModuleSpec {
            name: module.dll.clone(),
            symbols: module
                .entries
                .iter()
                .map(|(name, _slot)| ImportTarget::Name {
                    name: name.clone(),
                    hint: 0,
                })
                .collect(),
        })
        .collect();
    if specs.is_empty() {
        return Err(EmitImportsError::NoBoundImports);
    }
    let module_count = specs.len();
    let symbol_count = specs.iter().map(|spec| spec.symbols.len()).sum();

    let section_rva = next_section_rva(pe_bytes)?;
    let table = serialize_import_table(kind, section_rva, &specs)?;
    let rebuilt = append_section(
        pe_bytes,
        AppendSection {
            name: section_name,
            data: &table.bytes,
            characteristics: RW_INITIALIZED_DATA,
        },
    )?;
    // The table's RVAs were serialized against `section_rva`; a moved section
    // would misplace every descriptor. `append_section` uses the same placement
    // calculation, so this only trips if a header-capacity grow relaid the image.
    if rebuilt.section.rva != section_rva {
        return Err(EmitImportsError::SectionMoved {
            expected: section_rva,
            actual: rebuilt.section.rva,
        });
    }
    let bytes = install_import_directories(&rebuilt.bytes, &table)?;

    Ok(EmittedImportTable {
        bytes,
        section_name,
        section_rva,
        import_directory: table.import_directory,
        iat_directory: table.iat_directory,
        module_count,
        symbol_count,
    })
}

#[cfg(test)]
mod tests {
    use vmpx_pe::IMAGE_DIRECTORY_ENTRY_IMPORT;

    use super::*;

    const NT_OFFSET: usize = 0x80;
    const OPTIONAL_OFFSET: usize = NT_OFFSET + 4 + 20;
    const SECTION_TABLE_OFFSET: usize = OPTIONAL_OFFSET + 0xF0;

    fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// A minimal appendable PE32+ with one `.text` section, 16 data directories,
    /// and a 40-byte zero header slack slot (so `append_section` fits a header).
    fn minimal_pe() -> Vec<u8> {
        let mut bytes = vec![0_u8; 0x400];
        put_u16(&mut bytes, 0, 0x5A4D);
        put_u32(&mut bytes, 0x3C, u32::try_from(NT_OFFSET).expect("small NT offset"));
        put_u32(&mut bytes, NT_OFFSET, 0x0000_4550);
        let coff = NT_OFFSET + 4;
        put_u16(&mut bytes, coff, 0x8664);
        put_u16(&mut bytes, coff + 2, 1);
        put_u16(&mut bytes, coff + 16, 0xF0);
        put_u16(&mut bytes, coff + 18, 0x2022);
        put_u16(&mut bytes, OPTIONAL_OFFSET, 0x020B);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 16, 0x1000);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 20, 0x1000);
        put_u64(&mut bytes, OPTIONAL_OFFSET + 24, 0x1_4000_0000);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 32, 0x1000);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 36, 0x200);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 56, 0x2000);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 60, 0x200);
        put_u16(&mut bytes, OPTIONAL_OFFSET + 68, 3);
        put_u32(&mut bytes, OPTIONAL_OFFSET + 108, 16);
        let section = SECTION_TABLE_OFFSET;
        bytes[section..section + 8].copy_from_slice(b".text\0\0\0");
        put_u32(&mut bytes, section + 8, 0x100);
        put_u32(&mut bytes, section + 12, 0x1000);
        put_u32(&mut bytes, section + 16, 0x200);
        put_u32(&mut bytes, section + 20, 0x200);
        put_u32(&mut bytes, section + 36, 0x6000_0020);
        bytes[0x200] = 0xC3;
        bytes
    }

    fn bound(dll: &str, names: &[&str]) -> BoundModule {
        BoundModule {
            dll: dll.to_owned(),
            entries: names
                .iter()
                .enumerate()
                .map(|(i, n)| ((*n).to_owned(), u32::try_from(i * 8).unwrap()))
                .collect(),
        }
    }

    #[test]
    fn emits_fresh_import_directory_that_round_trips_through_the_parser() {
        let input = minimal_pe();
        let modules = vec![
            bound("kernel32.dll", &["ExitProcess", "GetVersion"]),
            bound("ntdll.dll", &["ZwClose"]),
        ];
        let emitted =
            emit_bound_import_section(&input, &modules, *b".vmpsimp").expect("emit import section");

        assert_eq!(emitted.module_count, 2);
        assert_eq!(emitted.symbol_count, 3);
        assert!(emitted.bytes.len() > input.len());

        let pe = PeImage::parse(&emitted.bytes).expect("reparse emitted image");
        let report = pe.report();
        let got: Vec<(String, Vec<String>)> = report
            .imports
            .iter()
            .map(|module| {
                (
                    module.name.clone(),
                    module.entries.iter().filter_map(|e| e.name.clone()).collect(),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                ("kernel32.dll".to_owned(), vec!["ExitProcess".to_owned(), "GetVersion".to_owned()]),
                ("ntdll.dll".to_owned(), vec!["ZwClose".to_owned()]),
            ]
        );

        let directory = pe.directory(IMAGE_DIRECTORY_ENTRY_IMPORT).expect("import directory");
        assert_eq!(directory.address, emitted.import_directory.rva.0);
        assert!(
            pe.sections.iter().any(|s| s.name.as_str().starts_with(".vmpsimp")),
            "the emitted import section must be present"
        );
    }

    #[test]
    fn rejects_an_empty_import_set() {
        let input = minimal_pe();
        assert!(matches!(
            emit_bound_import_section(&input, &[], *b".vmpsimp"),
            Err(EmitImportsError::NoBoundImports)
        ));
        let only_empty = vec![bound("kernel32.dll", &[])];
        assert!(matches!(
            emit_bound_import_section(&input, &only_empty, *b".vmpsimp"),
            Err(EmitImportsError::NoBoundImports)
        ));
    }
}
