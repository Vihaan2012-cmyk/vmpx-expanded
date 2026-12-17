//! Per-section repack fit census on a clean (unedited) round-trip:
//! for every recovered stream, our recompressed length vs the original slot.
//! usage: repack_census <packed.exe>
use vmpx_unpack::{UnpackLimits, repack_in_place, unpack_to_mapped_image};

fn main() {
    let path = std::env::args().nth(1).expect("usage: repack_census <packed.exe>");
    let original = std::fs::read(&path).expect("read");
    let unpacked = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    // Clean round-trip: feed back the unedited image.
    let (_, report) = repack_in_place(&original, &unpacked.image).expect("repack");
    println!("== rewritten (fit) ==");
    for (n, rva, len) in &report.rewritten {
        println!("  {n:8} rva={rva:#010x} our={len:#x}");
    }
    println!("== overflowed (too big) ==");
    for (n, rva, our, slot) in &report.overflowed {
        println!("  {n:8} rva={rva:#010x} our={our:#x} slot={slot:#x} over_by={}", *our as i64 - *slot as i64);
    }
}
