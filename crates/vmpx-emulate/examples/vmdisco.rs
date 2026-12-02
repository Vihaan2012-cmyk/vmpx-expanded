//! Structurally discover the VM(s) actually reached when detonating from a given
//! entry (an export), reporting each VM's dispatch register, hottest dispatch
//! sites, and VIP location — the runtime VM context a static decode needs.
//! usage: vmdisco <image> [entry_rva_hex] [max_steps]
use iced_x86::Register;
use vmpx_emulate::{
    detonate, export_reference_from_imports, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let entry_override = a.get(2).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).map(|r| base + r);
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(200_000_000);

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        vm_discover: true,
        entry_override,
        ..Default::default()
    };
    if let Some(e) = entry_override { println!("entry override: {e:#x}"); }
    let r = detonate(&pe, &opts).expect("detonate");
    println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
    println!("discovered {} VM(s):", r.discovered.len());
    for (i, d) in r.discovered.iter().enumerate() {
        println!(
            "  VM#{i}: dispatch_reg={:?} events={} sites={}",
            d.dispatch_reg, d.events, d.entries.len()
        );
        if let Some(v) = d.vip {
            println!("     vip loc={:?} step_fraction={:.3}", v.loc, v.step_fraction);
        } else {
            println!("     vip: (none scored)");
        }
        for s in d.entries.iter().take(6) {
            let _ = Register::None;
            println!("     site {:#x} (rva {:#x})", s.va, s.va.wrapping_sub(base));
        }
    }
}
