//! Byte-fidelity of our LZMA re-encoder vs VMProtect's original compressed
//! streams: for each recovered stream, decode it, re-encode (no EOS), and report
//! whether the bytes are IDENTICAL, and if not, the first differing offset.
//! usage: encode_fidelity <packed.exe>
use vmpx_unpack::{UnpackLimits, decode_lzma1, encode_lzma1_opt, lzma_dict_size, lzma_lclppb, unpack_to_mapped_image};
use vmpx_pe::PeImage;

fn main() {
    let path = std::env::args().nth(1).expect("usage: encode_fidelity <packed.exe>");
    let original = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&original).expect("parse");
    let unpacked = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let props = unpacked.report.packer_table.lzma_properties;
    let (lc, lp, pb) = lzma_lclppb(props);
    let dict = lzma_dict_size(props);

    for b in &unpacked.report.blocks {
        let dlen = b.decompressed_size as usize;
        let fo = pe.rva_to_file_offset(b.source_rva).expect("fo").0 as usize;
        let (decoded, slot) = decode_lzma1(&original[fo..], dlen, lc, lp, pb).expect("decode");
        let orig_stream = &original[fo..fo + slot];
        let ours = encode_lzma1_opt(&decoded, lc, lp, pb, dict, false).expect("encode");
        let first_diff = orig_stream.iter().zip(ours.iter()).position(|(a, b)| a != b);
        let identical = ours.len() == orig_stream.len() && first_diff.is_none();
        println!(
            "  {:8} our_len={:#06x} orig_len={:#06x} {}  first_diff={}",
            b.section_name,
            ours.len(),
            orig_stream.len(),
            if identical { "IDENTICAL" } else { "differ" },
            first_diff.map_or_else(|| "-".to_string(), |o| format!("{o:#x}"))
        );
        if let Some(fd) = first_diff {
            let s = fd.saturating_sub(2);
            let dump = |label: &str, buf: &[u8]| {
                let end = (s + 12).min(buf.len());
                let hex: String = buf[s..end].iter().map(|x| format!("{x:02x} ")).collect();
                println!("      {label} [{s:#x}..]: {hex}");
            };
            dump("orig", orig_stream);
            dump("ours", &ours);
        }
    }
}
