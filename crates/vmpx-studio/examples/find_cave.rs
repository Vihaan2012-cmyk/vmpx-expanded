//! Find zero-byte code caves inside executable sections of the unpacked image.
//! usage: find_cave <image> [min_len_dec]
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: find_cave <image> [min_len]");
    let min: usize = args.next().map_or(64, |s| s.parse().expect("min_len"));
    let original = std::fs::read(&path).expect("read");
    let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let pe = PeImage::parse(&mapped.image).expect("parse");
    const EXEC: u32 = 0x2000_0000;
    for s in &pe.sections {
        if s.characteristics & EXEC == 0 {
            continue;
        }
        let start = s.virtual_address.0 as usize;
        let end = (start + s.virtual_size as usize).min(mapped.image.len());
        let bytes = &mapped.image[start..end];
        let mut run = 0usize;
        let mut best: Vec<(usize, usize)> = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 {
                run += 1;
            } else {
                if run >= min {
                    best.push((start + i - run, run));
                }
                run = 0;
            }
        }
        if run >= min {
            best.push((start + bytes.len() - run, run));
        }
        println!("{} [{:#x}..{:#x}] caves>= {}: {}", s.name, start, end, min, best.len());
        for (off, len) in best.iter().take(6) {
            println!("   cave rva={:#010x} len={:#x} ({})", *off as u32, len, len);
        }
    }
}
