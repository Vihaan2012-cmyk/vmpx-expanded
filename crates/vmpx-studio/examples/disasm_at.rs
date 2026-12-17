//! Disassemble N bytes at one or more RVAs in the unpacked mapped image.
//! usage: disasm_at <image> <rva_hex> [rva_hex ...]
use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, NasmFormatter};
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: disasm_at <image> <rva_hex> ...");
    let rvas: Vec<u32> =
        args.map(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).expect("rva")).collect();
    let original = std::fs::read(&path).expect("read");
    let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let base = PeImage::parse(&mapped.image).expect("parse").optional.image_base.0;
    let mut fmt = NasmFormatter::new();
    for rva in rvas {
        println!("== rva {rva:#010x} ==");
        let start = rva as usize;
        let end = (start + 48).min(mapped.image.len());
        let mut dec =
            Decoder::with_ip(64, &mapped.image[start..end], base + u64::from(rva), DecoderOptions::NONE);
        let mut insn = Instruction::default();
        while dec.can_decode() {
            dec.decode_out(&mut insn);
            let mut out = String::new();
            fmt.format(&insn, &mut out);
            let off = (insn.ip() - base) as u32;
            print!("  {off:#010x}  ");
            let b = &mapped.image[(off as usize)..(off as usize + insn.len())];
            for x in b {
                print!("{x:02x} ");
            }
            println!(" {out}");
            if insn.is_invalid() {
                break;
            }
        }
    }
}
