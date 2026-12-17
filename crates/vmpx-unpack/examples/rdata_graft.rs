//! Minimal graft: flip the decompressed "TOKEN=A" byte to 'B' in the mapped image
//! and recompress ONLY the stream that owns it, leaving every other compressed
//! stream byte-identical to the original. Prints which section owns the string,
//! the recompressed-vs-slot fit, and the exact changed file-byte ranges.
//! usage: rdata_graft <packed.exe> <out.exe>
use vmpx_unpack::{UnpackLimits, repack_in_place, unpack_to_mapped_image};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let out_path = &a[1];
    let original = std::fs::read(path).expect("read");
    let mut unpacked = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");

    // Locate "TOKEN=A" in the mapped image.
    let needle = b"TOKEN=A";
    let pos = unpacked
        .image
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("TOKEN=A not found in image");
    println!("TOKEN=A at image rva {:#x}", pos);
    // Which block/section owns this rva?
    let owner = unpacked
        .report
        .blocks
        .iter()
        .find(|b| {
            let d = b.destination_rva.0 as usize;
            pos >= d && pos < d + b.decompressed_size as usize
        })
        .expect("no block owns the string rva");
    println!(
        "owned by section {:?} dest_rva={:#x} dsize={:#x}",
        owner.section_name, owner.destination_rva.0, owner.decompressed_size
    );
    let only = owner.section_name.clone();

    // Flip 'A' (0x41) -> 'B' (0x42) at the end of the needle.
    let a_off = pos + needle.len() - 1;
    assert_eq!(unpacked.image[a_off], b'A');
    unpacked.image[a_off] = b'B';

    // Recompress ONLY the owning stream (set VMPX_REPACK_ONLY=<section> in env).
    match std::env::var("VMPX_REPACK_ONLY") {
        Ok(v) if v == only => {}
        _ => panic!("set VMPX_REPACK_ONLY={only} in the environment and re-run"),
    }
    let (out, report) = repack_in_place(&original, &unpacked.image).expect("repack");
    println!("rewritten: {:?}", report.rewritten);
    println!("overflowed: {:?}", report.overflowed);
    assert!(report.overflowed.is_empty(), "stream overflowed slot");

    // Diff out vs original.
    assert_eq!(out.len(), original.len(), "length changed");
    let mut ranges: Vec<(usize, usize)> = vec![];
    let mut i = 0;
    while i < out.len() {
        if out[i] != original[i] {
            let s = i;
            while i < out.len() && out[i] != original[i] {
                i += 1;
            }
            ranges.push((s, i));
        } else {
            i += 1;
        }
    }
    let total: usize = ranges.iter().map(|(s, e)| e - s).sum();
    println!("changed byte ranges ({} bytes total):", total);
    for (s, e) in &ranges {
        println!("  [{:#x}, {:#x}) len {:#x}", s, e, e - s);
    }
    std::fs::write(out_path, &out).expect("write out");
    println!("wrote {out_path}");
}
