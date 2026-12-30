//! vmpx-studio: the headless backend for the standalone RE workbench.
//!
//! `program_model` aggregates a VMProtect binary into ONE structured model the UI
//! (a native Ghidra-style Code Browser), the Ghidra bridge, and the relink/repack
//! engine all read: sections, recovered packed streams (with compressed budgets),
//! and discovered VM entries. Everything runs vmpx in-process -- no CLI shelling.

use std::collections::HashMap;
use std::path::Path;

use serde::Serialize;
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, decode_lzma1, unpack_to_mapped_image};
use vmpx_vm::{VmDiscoveryLimits, discover_vm_entries};

pub mod engine;
pub mod graft;
pub mod mcp;
pub mod native_pipeline;
pub mod revirt_pipeline;

#[derive(Clone, Debug, Serialize)]
pub struct SectionInfo {
    pub name: String,
    pub rva: u32,
    pub virtual_size: u32,
    pub characteristics: u32,
    pub executable: bool,
    pub writable: bool,
}

/// One recovered packed stream: where it lives, where it lands, and its byte
/// budget (`compressed_size`) -- the headroom a Tier-1 in-place edit must fit.
#[derive(Clone, Debug, Serialize)]
pub struct StreamInfo {
    pub section: String,
    pub source_rva: u32,
    pub dest_rva: u32,
    pub decompressed_size: u32,
    pub compressed_size: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct VmEntryInfo {
    pub rva: u32,
    pub seed: Option<u64>,
    pub call_target: Option<u32>,
    pub bootstrap_rva: Option<u32>,
    /// VM-entry discovery confidence (0-100). >= 80 is the authoritative guard
    /// signal (see `ProgramModel::guard_rvas`).
    pub confidence: u8,
}

/// The unified program model the workbench renders.
#[derive(Clone, Debug, Serialize)]
pub struct ProgramModel {
    pub image_base: u64,
    pub size_of_image: u32,
    pub packer_kind: String,
    pub lzma_props: [u8; 5],
    pub sections: Vec<SectionInfo>,
    pub streams: Vec<StreamInfo>,
    pub vm_entries: Vec<VmEntryInfo>,
    pub warnings: Vec<String>,
}

impl ProgramModel {
    /// The classified protector guard RVAs: VM entries at confidence >= 80 (the
    /// authoritative export-seeded guard signal). These are what
    /// `neutralize_guard_sites` patches to pass before a graft edits their region.
    #[must_use]
    pub fn guard_rvas(&self) -> Vec<u32> {
        self.vm_entries.iter().filter(|e| e.confidence >= 80).map(|e| e.rva).collect()
    }
}

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;

/// A clean (already-devirtualized / unpacked) PE's layout, parsed directly with
/// no unpack step -- used to open the devirt image (`*_acf.bin`) for inspection.
#[derive(Clone, Debug, Serialize)]
pub struct CleanImage {
    pub image_base: u64,
    pub size_of_image: u32,
    pub sections: Vec<SectionInfo>,
}

/// Parse a clean PE (the devirtualized output image) without unpacking.
///
/// # Errors
/// If the bytes are not a parseable PE.
pub fn clean_image(bytes: &[u8]) -> Result<CleanImage, String> {
    let pe = PeImage::parse(bytes).map_err(|e| e.to_string())?;
    let sections = pe
        .sections
        .iter()
        .map(|s| SectionInfo {
            name: s.name.clone(),
            rva: s.virtual_address.0,
            virtual_size: s.virtual_size,
            characteristics: s.characteristics,
            executable: s.characteristics & SCN_MEM_EXECUTE != 0,
            writable: s.characteristics & SCN_MEM_WRITE != 0,
        })
        .collect();
    Ok(CleanImage {
        image_base: pe.optional.image_base.0,
        size_of_image: pe.optional.size_of_image,
        sections,
    })
}

/// One devirtualized function recovered from the C corpus.
#[derive(Clone, Debug)]
pub struct CorpusFn {
    pub rva: u32,
    pub category: String,
    pub lines: usize,
}

/// The devirtualized-C corpus: per-RVA source text plus a browsable index.
#[derive(Clone, Debug, Default)]
pub struct Corpus {
    pub code: HashMap<u32, String>,
    pub funcs: Vec<CorpusFn>,
}

/// If `line` is a function-header comment, return its RVA. Two header styles are
/// accepted: the prepared grouped corpus (`// ==== native_bb4770 [0xbb4770]`, RVA
/// in brackets) and vmpx's own `auto`/decompile output (`// payload @ 0xc4394a5
/// [tag]` / `// guard @ 0x1234`, RVA after `@`).
fn header_rva(line: &str) -> Option<u32> {
    let line = line.trim_start();
    if !line.starts_with("//") {
        return None;
    }
    // Style A: RVA inside brackets, e.g. `[0xbb4770]`.
    if let Some(rva) = line
        .split('[')
        .nth(1)
        .and_then(|h| h.trim().trim_end_matches(']').strip_prefix("0x"))
        .and_then(|h| u32::from_str_radix(h, 16).ok())
    {
        return Some(rva);
    }
    // Style B: RVA right after ` @ `, e.g. `// payload @ 0xc4394a5  [symbolic]`.
    line.split(" @ ")
        .nth(1)
        .and_then(|rest| rest.trim().split_whitespace().next())
        .and_then(|tok| tok.strip_prefix("0x"))
        .and_then(|h| u32::from_str_radix(h, 16).ok())
}

/// Split one grouped `.c` file into per-function blocks keyed by RVA.
fn parse_corpus_file(text: &str, category: &str, out: &mut Corpus) {
    // Byte offsets of each function-header line, with its RVA.
    let mut heads: Vec<(usize, u32)> = Vec::new();
    let mut off = 0usize;
    for line in text.split_inclusive('\n') {
        if let Some(rva) = header_rva(line) {
            heads.push((off, rva));
        }
        off += line.len();
    }
    for (k, &(start, rva)) in heads.iter().enumerate() {
        let end = heads.get(k + 1).map_or(text.len(), |&(s, _)| s);
        let block = &text[start..end];
        out.funcs.push(CorpusFn { rva, category: category.to_owned(), lines: block.lines().count() });
        out.code.insert(rva, block.to_owned());
    }
}

/// Load a grouped devirt corpus: every `*.c` at `dir`, plus one level of
/// subdirectories (e.g. `other/part_000.c`, `runtime/part_001.c`). The category
/// is the file stem for top-level files, or the subdirectory name.
#[must_use]
pub fn load_corpus(dir: &Path) -> Corpus {
    let mut out = Corpus::default();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("c") {
            let cat = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if let Ok(text) = std::fs::read_to_string(&path) {
                parse_corpus_file(&text, &cat, &mut out);
            }
        } else if path.is_dir() {
            let cat = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if let Ok(rd2) = std::fs::read_dir(&path) {
                for e2 in rd2.flatten() {
                    let p2 = e2.path();
                    if p2.extension().and_then(|e| e.to_str()) == Some("c")
                        && let Ok(text) = std::fs::read_to_string(&p2)
                    {
                        parse_corpus_file(&text, &cat, &mut out);
                    }
                }
            }
        }
    }
    out.funcs.sort_by_key(|f| f.rva);
    out
}

/// Build the program model for a packed VMProtect image: unpack to recover the
/// streams (and decode each to get its compressed budget), then parse the mapped
/// image for sections and discover its VM entries.
///
/// # Errors
/// If the input is not a parseable PE or static unpack fails.
pub fn program_model(bytes: &[u8]) -> Result<ProgramModel, String> {
    let packed = PeImage::parse(bytes).map_err(|e| e.to_string())?;
    let unpacked = unpack_to_mapped_image(bytes, UnpackLimits::default()).map_err(|e| e.to_string())?;

    let mut streams = Vec::new();
    for b in &unpacked.report.blocks {
        let compressed_size = packed
            .rva_to_file_offset(b.source_rva)
            .ok()
            .and_then(|fo| {
                decode_lzma1(bytes.get(fo.0 as usize..)?, b.decompressed_size as usize, 3, 0, 2).ok()
            })
            .map_or(0, |(_, consumed)| u32::try_from(consumed).unwrap_or(0));
        streams.push(StreamInfo {
            section: b.section_name.clone(),
            source_rva: b.source_rva.0,
            dest_rva: b.destination_rva.0,
            decompressed_size: b.decompressed_size,
            compressed_size,
        });
    }

    let mapped = PeImage::parse(&unpacked.image).map_err(|e| e.to_string())?;
    let sections = mapped
        .sections
        .iter()
        .map(|s| SectionInfo {
            name: s.name.clone(),
            rva: s.virtual_address.0,
            virtual_size: s.virtual_size,
            characteristics: s.characteristics,
            executable: s.characteristics & SCN_MEM_EXECUTE != 0,
            writable: s.characteristics & SCN_MEM_WRITE != 0,
        })
        .collect();
    let vm_entries = discover_vm_entries(&mapped, VmDiscoveryLimits::default())
        .map(|d| {
            d.entries
                .iter()
                .map(|e| VmEntryInfo {
                    rva: e.rva.0,
                    seed: e.seed,
                    call_target: e.call_target.map(|r| r.0),
                    bootstrap_rva: e.bootstrap_rva.map(|r| r.0),
                    confidence: e.confidence,
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(ProgramModel {
        image_base: mapped.optional.image_base.0,
        size_of_image: mapped.optional.size_of_image,
        packer_kind: format!("{:?}", unpacked.report.packer_table.kind),
        lzma_props: unpacked.report.packer_table.lzma_properties,
        sections,
        streams,
        vm_entries,
        warnings: unpacked.report.warnings.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_rva_accepts_both_styles() {
        // Style A: grouped corpus, RVA in brackets.
        assert_eq!(header_rva("// ==== native_bb4770 [0xbb4770]"), Some(0x00bb_4770));
        // Style B: vmpx auto/decompile output, RVA after `@`.
        assert_eq!(header_rva("// payload @ 0xc4394a5  [symbolic f(inputs)]"), Some(0x0c43_94a5));
        assert_eq!(header_rva("// guard @ 0x1234"), Some(0x1234));
        // Non-headers.
        assert_eq!(header_rva("u64 payload_c4394a5(void) {"), None);
        assert_eq!(header_rva("    return a0 + 1;"), None);
    }

    #[test]
    fn corpus_splits_vmpx_auto_output() {
        let text = "// header\n\
            // payload @ 0xc4394a5  [symbolic f(inputs)]\n\
            u64 payload_c4394a5(void) { return 1; }\n\
            // payload @ 0xc43d80e  [constant]\n\
            u64 payload_c43d80e(void) { return 0x5; }\n";
        let mut c = Corpus::default();
        parse_corpus_file(text, "reconstructed", &mut c);
        assert_eq!(c.funcs.len(), 2);
        assert!(c.code.contains_key(&0x0c43_94a5));
        assert!(c.code.get(&0x0c43_d80e).unwrap().contains("return 0x5"));
    }
}
