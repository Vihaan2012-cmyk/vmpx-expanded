//! Repack round-trip + edit-budget census for ANY VMProtect-packed sample.
//! For each recovered section stream it: decodes to get the ORIGINAL compressed
//! length (the edit budget), recompresses the decompressed bytes as raw LZMA1
//! (lc3/lp0/pb2, header stripped), verifies our stream decodes byte-identical,
//! and reports whether the recompressed stream fits the original budget (Tier-1
//! repack feasibility). usage: repack_roundtrip <image>
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, decode_lzma1, encode_lzma1, lzma_dict_size, lzma_lclppb, unpack_to_mapped_image};

fn main() {
    let path = std::env::args().nth(1).expect("usage: repack_roundtrip <image>");
    let bytes = std::fs::read(&path).expect("read");
    let result = unpack_to_mapped_image(&bytes, UnpackLimits::default()).expect("unpack");
    let pe = PeImage::parse(&bytes).expect("parse");
    let props = result.report.packer_table.lzma_properties;
    let (lc, lp, pb) = lzma_lclppb(props);
    let dict = lzma_dict_size(props);

    println!("{:<10} {:>12} {:>12} {:>12} {:>7} {:>6}", "section", "decompressed", "orig_comp", "our_comp", "fit%", "ident");
    let (mut fits, mut idents, mut total) = (0usize, 0usize, 0usize);
    for b in &result.blocks() {
        total += 1;
        // Raw compressed stream at source_rva -> file offset.
        let Ok(fo) = pe.rva_to_file_offset(b.source_rva) else { continue };
        let raw = &bytes[fo.0 as usize..];
        // Decode to recover original compressed length (input consumed) + the bytes.
        let (decoded, orig_comp) = match decode_lzma1(raw, b.decompressed_size as usize, 3, 0, 2) {
            Ok(v) => v,
            Err(e) => { println!("{:<10} decode-fail: {e}", b.section_name); continue; }
        };
        // Recompress the decoded bytes (reference-ratio) and check byte-identity + budget fit.
        let our = encode_lzma1(&decoded, lc, lp, pb, dict).expect("encode");
        let (our2, _) = decode_lzma1(&our, b.decompressed_size as usize, lc, lp, pb).unwrap_or((vec![], 0));
        let ident = our2 == decoded;
        let fit = orig_comp > 0 && our.len() <= orig_comp;
        if fit { fits += 1; }
        if ident { idents += 1; }
        println!(
            "{:<10} {:>12} {:>12} {:>12} {:>6.0}% {:>6}",
            b.section_name, b.decompressed_size, orig_comp, our.len(),
            if orig_comp > 0 { our.len() as f64 * 100.0 / orig_comp as f64 } else { 0.0 },
            if ident { "yes" } else { "NO" }
        );
    }
    println!("\nsections={total}  recompress-identical={idents}  fit-original-budget={fits}");
    println!("(fit = our raw stream <= original compressed; Tier-1 in-place repack works for those)");
}

// Thin accessor: UnpackReport.blocks is public; expose via a local helper so the
// example reads `result.blocks()` symmetrically with the report fields.
trait Blocks { fn blocks(&self) -> Vec<vmpx_unpack::UnpackedBlock>; }
impl Blocks for vmpx_unpack::UnpackResult {
    fn blocks(&self) -> Vec<vmpx_unpack::UnpackedBlock> { self.report.blocks.clone() }
}
