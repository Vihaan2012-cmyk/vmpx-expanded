use std::fs;
use vmpx_disasm::lift_fp_island;
use vmpx_pe::{PeImage, Rva};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let start = Rva(u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap());
    let max = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(400);
    let r = lift_fp_island(&pe, start, max).unwrap();
    println!("// island @ {:#x}  trampoline={:?}  modeled={}  skipped_roundtrips={}",
        r.start.0, r.trampoline.map(|t| format!("{t:#x}")), r.modeled, r.skipped_roundtrips);
    if let Some((va, why)) = &r.refused {
        println!("// REFUSED @ {va:#x}: {why}");
    }
    println!("{}", r.c_source);
}
