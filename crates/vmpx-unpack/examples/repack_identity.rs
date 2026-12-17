//! Identity repack: unpack then repack_in_place with NO edits, write the result.
//! Discriminates loader-CRC-of-repack from edit-detection.
//! usage: repack_identity <packed.exe> <out.exe>
use vmpx_unpack::{UnpackLimits, repack_in_place, unpack_to_mapped_image};

fn main() {
    let path = std::env::args().nth(1).expect("usage: repack_identity <in> <out>");
    let out = std::env::args().nth(2).expect("out path");
    let original = std::fs::read(&path).expect("read");
    let unpacked = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let (pe, report) = repack_in_place(&original, &unpacked.image).expect("repack");
    println!("rewritten {} stream(s), overflow {}", report.rewritten.len(), report.overflowed.len());
    std::fs::write(&out, &pe).expect("write");
    println!("wrote {out}");
}
