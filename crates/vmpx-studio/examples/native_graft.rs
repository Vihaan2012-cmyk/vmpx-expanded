//! End-to-end native-graft-into-packed-PE proof (no run of the target).
//!
//! unpack -> native graft stub in .vmp2 + detour the site -> repack -> RE-UNPACK
//! and assert the stub bytes and the `jmp` detour are present in the re-unpacked
//! image. This proves a native change lands in the original packed PE and
//! survives the pack round-trip. usage: native_graft <image> [site_rva_hex]
use vmpx_pe::PeImage;
use vmpx_studio::graft::GraftMode;
use vmpx_studio::native_pipeline::{NativeGraft, graft_natives_into_packed_pe};
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};
use vmpx_vm::classify_guard_entries;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: native_graft <image> [site_rva_hex]");
    let site_rva = args
        .next()
        .map_or(0x1200u32, |s| u32::from_str_radix(s.trim_start_matches("0x"), 16).expect("site rva"));
    let original = std::fs::read(&path).expect("read");

    // Locate .vmp2 for the stub's home.
    let vmp2_rva = {
        let pe = PeImage::parse(&original).expect("parse");
        pe.sections.iter().find(|s| s.name == ".vmp2").expect(".vmp2 section").virtual_address.0
    };

    // Classify the protector guards from the mapped image.
    let guard_rvas: Vec<u32> = {
        let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
        let pe = PeImage::parse(&mapped.image).expect("mapped parse");
        let guards = classify_guard_entries(&pe);
        println!("classified {} guard(s) (confidence >= 80)", guards.len());
        guards.iter().map(|g| g.rva).collect()
    };

    // Replace the function at `site_rva` with `xor eax,eax; ret` (return 0).
    let payload = vec![0x31u8, 0xC0, 0xC3];
    let grafts = [NativeGraft { site_rva, payload: payload.clone(), mode: GraftMode::Replace }];
    let (new_pe, report) =
        graft_natives_into_packed_pe(&original, &grafts, &guard_rvas, vmp2_rva, 0x100).expect("native graft");

    println!(
        "neutralized {} guard site(s); placed {}; {} stream overflow",
        report.neutralized_sites,
        report.placed.len(),
        report.overflowed.len()
    );

    // Re-unpack the grafted packed PE and verify both edits survived.
    let re = unpack_to_mapped_image(&new_pe, UnpackLimits::default()).expect("re-unpack grafted PE");
    let (site, stub_rva) = *report.placed.first().expect("a graft was placed");
    let stub_at = stub_rva as usize;
    assert_eq!(&re.image[stub_at..stub_at + payload.len()], &payload[..], "stub did not survive repack");
    assert_eq!(re.image[site as usize], 0xE9, "detour jmp (E9) not present at the site");
    println!("verified: native stub + jmp detour survive repack -> re-unpack. OK");
}
