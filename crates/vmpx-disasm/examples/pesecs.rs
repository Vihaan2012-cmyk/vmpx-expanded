//! Dumps a PE's image extent and sections, and tests whether a VA is in-image.
//! usage: pesecs <image> [test_va_hex ...]

use vmpx_pe::{PeImage, Rva};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let base = pe.optional.image_base.0;
    println!(
        "image_base={base:#x} size_of_image={:#x} (virtual end {:#x}) file_len={:#x} entry_rva={:#x}",
        pe.optional.size_of_image,
        base + u64::from(pe.optional.size_of_image),
        data.len(),
        pe.optional.address_of_entry_point.0
    );
    for s in &pe.sections {
        println!(
            "  {:<10} rva={:#010x} vsize={:#x} rawptr={:#x} rawsize={:#x}",
            s.name, s.virtual_address.0, s.virtual_size, s.pointer_to_raw_data.0, s.size_of_raw_data
        );
    }
    for va in args.iter().skip(2) {
        let v = u64::from_str_radix(va.trim_start_matches("0x"), 16).unwrap();
        let rva = v.wrapping_sub(base);
        let sect = u32::try_from(rva)
            .ok()
            .and_then(|r| pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(r))));
        println!(
            "test {v:#x} -> rva {rva:#x}: {}",
            sect.map_or("OUT OF IMAGE".to_string(), |s| format!(
                "in {} (file-backed={})",
                s.name,
                s.pointer_to_raw_data.0 != 0
            ))
        );
    }
}
