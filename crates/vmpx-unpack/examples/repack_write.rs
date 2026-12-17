//! Repack-writer verification for a VMProtect-packed sample.
//!
//! Proves `repack_in_place` is sound WITHOUT running the binary:
//!  1. unpack the original to its mapped image,
//!  2. repack unchanged -> re-unpack the output -> assert every rewritten
//!     section's bytes are byte-identical (in-place rewrite is faithful),
//!  3. edit one byte inside `.vmp2` -> repack -> re-unpack -> assert the edit is
//!     present (our change actually lands in the packed PE).
//!
//! usage: repack_write <image>
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, repack_in_place, unpack_to_mapped_image};

fn main() {
    let path = std::env::args().nth(1).expect("usage: repack_write <image>");
    let original = std::fs::read(&path).expect("read");
    let unpacked = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let image = unpacked.image.clone();

    // (1) Repack unchanged.
    let (out, report) = repack_in_place(&original, &image).expect("repack");
    println!(
        "rewritten {} section(s) in place, {} overflowed",
        report.rewritten.len(),
        report.overflowed.len()
    );
    for (name, rva, our, slot) in &report.overflowed {
        println!("  overflow {name:<9} dst={rva:#x} our={our} slot={slot}");
    }

    // (2) Re-unpack the rewritten PE and compare the rewritten sections.
    let re = unpack_to_mapped_image(&out, UnpackLimits::default()).expect("re-unpack");
    let mut verified = 0usize;
    for (name, rva, _len) in &report.rewritten {
        let start = *rva as usize;
        // Find the block to get the decompressed length.
        let block = unpacked
            .report
            .blocks
            .iter()
            .find(|b| b.destination_rva.0 == *rva)
            .expect("block");
        let end = start + block.decompressed_size as usize;
        assert_eq!(
            &re.image[start..end],
            &image[start..end],
            "section {name} at {rva:#x} did not round-trip",
        );
        verified += 1;
    }
    println!("verified {verified} rewritten section(s) re-unpack byte-identical");

    // (3) Edit one byte inside .vmp2, repack, and confirm the edit survives.
    let pe = PeImage::parse(&original).expect("parse");
    if let Some(vmp2) = pe.sections.iter().find(|s| s.name == ".vmp2") {
        let at = vmp2.virtual_address.0 as usize + 16;
        let mut edited = image.clone();
        let old = edited[at];
        edited[at] ^= 0xFF;
        let (out2, report2) = repack_in_place(&original, &edited).expect("repack edited");
        let present = report2.rewritten.iter().any(|(n, _, _)| n == ".vmp2");
        assert!(present, ".vmp2 must be a rewritten (fitting) section");
        let re2 = unpack_to_mapped_image(&out2, UnpackLimits::default()).expect("re-unpack edited");
        assert_eq!(re2.image[at], old ^ 0xFF, ".vmp2 edit did not land");
        assert_ne!(re2.image[at], old);
        println!("verified: a .vmp2 byte edit survives repack -> re-unpack ({:#x} {old:#x}->{:#x})", at, old ^ 0xFF);
    } else {
        println!("(no .vmp2 section in this sample; skipped edit check)");
    }
    println!("OK");
}
