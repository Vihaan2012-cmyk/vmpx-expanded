//! Detonate a (dumped) image from its PE entry and auto-discover its threaded VM:
//! dispatch register, hottest dispatch sites, and VIP location. Tells us whether
//! the dump runs to its self-VM and where the shared dispatch is -- the inputs a
//! handler-synthesis run (selfvm_synth) needs.
//! usage: vm_discover312 <image> [max_steps]
use vmpx_emulate::{
    detonate, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES,
    export_reference_from_imports,
};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!("usage: vm_discover312 <image> [max_steps]");
        std::process::exit(2);
    }
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        vm_discover: true,
        ..Default::default()
    };
    match detonate(&pe, &opts) {
        Ok(r) => {
            println!("stop={:?} steps={} discovered_vms={}", r.stop, r.steps, r.discovered.len());
            for (i, vm) in r.discovered.iter().enumerate() {
                println!(
                    "VM#{i}: dispatch_reg={:?} events={} vip={:?}",
                    vm.dispatch_reg, vm.events, vm.vip
                );
                for site in vm.entries.iter().take(8) {
                    println!(
                        "  site va={:#x} rva={:#x} hits={} push_ret={}",
                        site.va,
                        site.va.wrapping_sub(base),
                        site.hits,
                        site.push_ret
                    );
                }
            }
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
