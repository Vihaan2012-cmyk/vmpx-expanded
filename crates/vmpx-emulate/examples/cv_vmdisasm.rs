//! Disassemble the recovered mapped image at an RVA (offset == RVA).
//! usage: cv_vmdisasm <mapped.bin> <base_hex> <rva_hex> [count]
use iced_x86::Formatter;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read mapped image");
    let base = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let rva = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let count: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(48);
    let off = rva as usize;
    let va = base + rva;
    let mut d = iced_x86::Decoder::with_ip(64, &data[off..], va, iced_x86::DecoderOptions::NONE);
    let mut fmt = iced_x86::NasmFormatter::new();
    for _ in 0..count {
        if !d.can_decode() {
            break;
        }
        let insn = d.decode();
        let mut s = String::new();
        fmt.format(&insn, &mut s);
        let b_off = (insn.ip() - va) as usize + off;
        let bytes: String = data[b_off..b_off + insn.len()]
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{:#012x}  {:<28}  {}", insn.ip(), bytes, s);
    }
}
