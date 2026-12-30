use std::fs;
use vmpx_disasm::{find_fp_islands, lift_fp_island};
use vmpx_pe::PeImage;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let (tramp, starts) = find_fp_islands(&pe);
    println!("// trampoline={:?}  islands={}", tramp.map(|t| format!("{t:#x}")), starts.len());
    for s in &starts {
        let r = lift_fp_island(&pe, *s, 2000).unwrap();
        println!("\n// ===== island @ {:#x}  modeled={} skipped={} refused={:?}",
            s.0, r.modeled, r.skipped_roundtrips, r.refused);
        println!("{}", r.c_source);
    }
}
