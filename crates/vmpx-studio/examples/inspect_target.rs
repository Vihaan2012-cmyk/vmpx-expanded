//! Inspect a packed PE for the native-detour graft: sections, entry, guard
//! count, and where an ASCII needle (e.g. "TOKEN=") sits in the mapped image.
//! usage: inspect_target <image> [needle]
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};
use vmpx_vm::classify_guard_entries;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: inspect_target <image> [needle]");
    let needle = args.next().unwrap_or_else(|| "TOKEN=".to_owned());
    let original = std::fs::read(&path).expect("read");

    let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let pe = PeImage::parse(&mapped.image).expect("parse");
    let base = pe.optional.image_base.0;
    println!("image_base = {base:#x}");
    println!("entry_rva  = {:#x}", pe.optional.address_of_entry_point.0);
    println!("mapped_len = {:#x}", mapped.image.len());
    println!("-- sections --");
    for s in &pe.sections {
        println!(
            "  {:8} rva={:#010x} vsize={:#010x} raw={:#010x} chars={:#010x}",
            s.name, s.virtual_address.0, s.virtual_size, s.size_of_raw_data, s.characteristics
        );
    }

    let guards = classify_guard_entries(&pe);
    println!("-- guards: {} (confidence>=80) --", guards.len());
    for g in guards.iter().take(20) {
        println!("  guard rva={:#010x} conf={}", g.rva, g.confidence);
    }

    let hay = &mapped.image;
    let pat = needle.as_bytes();
    let mut hits = Vec::new();
    let mut i = 0usize;
    while i + pat.len() <= hay.len() {
        if &hay[i..i + pat.len()] == pat {
            hits.push(i);
        }
        i += 1;
    }
    println!("-- needle {:?}: {} hit(s) --", needle, hits.len());
    for &h in hits.iter().take(10) {
        let end = (h + 24).min(hay.len());
        let bytes: String = hay[h..end].iter().map(|b| format!("{b:02x} ")).collect();
        let ascii: String =
            hay[h..end].iter().map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '.' }).collect();
        println!("  rva={:#010x}  {bytes}  |{ascii}|", h as u32);
    }
}
