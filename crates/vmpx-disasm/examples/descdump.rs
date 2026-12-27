//! Decodes the native import-descriptor builder: walks instructions from a start
//! rva and, for every `lea reg,[rip+name]` into the name pool, reads the string.
//! Output is the statically-recovered import name list.
//! usage: descdump <image> <start_rva_hex> [instr_count] [lo_rva_hex hi_rva_hex]

use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use vmpx_pe::{PeImage, Rva};

fn read_cstr(pe: &PeImage<'_>, data: &[u8], base: u64, va: u64) -> Option<String> {
    let rva = u32::try_from(va.checked_sub(base)?).ok()?;
    let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
    if s.pointer_to_raw_data.0 == 0 {
        return None;
    }
    let mut off = usize::try_from(
        u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0)),
    )
    .ok()?;
    let mut out = String::new();
    while let Some(&b) = data.get(off) {
        if b == 0 || out.len() > 128 {
            break;
        }
        if !(0x20..0x7f).contains(&b) {
            return None; // not a clean ASCII string
        }
        out.push(b as char);
        off += 1;
    }
    (!out.is_empty()).then_some(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let base = pe.optional.image_base.0;
    let start = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("rva");
    let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4000);
    let lo = args.get(4).map_or(0xd51a00, |s| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap());
    let hi = args.get(5).map_or(0xd53000, |s| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap());

    let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(start))).expect("section");
    let off = usize::try_from(
        u64::from(s.pointer_to_raw_data.0) + (u64::from(start) - u64::from(s.virtual_address.0)),
    )
    .unwrap();
    let bytes = &data[off..];
    let mut dec = Decoder::with_ip(64, bytes, base + u64::from(start), DecoderOptions::NONE);

    let mut names = Vec::new();
    let mut seen = 0usize;
    while dec.can_decode() && seen < count {
        let ins = dec.decode();
        seen += 1;
        if ins.mnemonic() == Mnemonic::Lea && ins.is_ip_rel_memory_operand() {
            let va = ins.ip_rel_memory_address();
            let rva = va.wrapping_sub(base);
            if (lo..hi).contains(&rva)
                && let Some(name) = read_cstr(&pe, &data, base, va)
            {
                names.push((ins.ip().wrapping_sub(base), rva, name));
            }
        }
    }
    println!("decoded {} name references from the descriptor builder:", names.len());
    for (insn, rva, name) in &names {
        println!("  @{insn:#08x}  name@{rva:#x}  {name:?}");
    }
    // Distinct DLLs vs APIs (heuristic: *.dll vs identifier).
    let dlls: Vec<&String> = names.iter().map(|(_, _, n)| n).filter(|n| n.ends_with(".dll")).collect();
    println!("\nDLLs referenced: {}", dlls.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "));
}
