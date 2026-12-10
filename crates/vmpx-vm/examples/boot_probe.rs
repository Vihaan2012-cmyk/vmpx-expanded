//! Fast bootstrap-recovery probe: `<img> <entry-rva-hex>`.
//! Dumps the full BootstrapDispatchReport (candidates + rejection samples +
//! diagnostics) for one VM entry, so the exact reason each role assignment is
//! rejected is visible. Set MULTI_STAGE_CODEC_RECOVERY=1 VMPX_SYMBOLIC_DECODE=1
//! to match `--bf`.

use vmpx_disasm::DirectJumpTraceLimits;
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::{VmDiscoveryLimits, discover_vm_entries, recover_bootstrap_dispatch};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: boot_probe <img> <entry-rva-hex>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let want = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap();

    let disc = discover_vm_entries(&pe, VmDiscoveryLimits::default()).unwrap();
    let Some(entry) = disc.entries.iter().find(|e| e.rva == Rva(want)) else {
        eprintln!("entry {want:#x} not among {} discovered", disc.entries.len());
        for e in &disc.entries {
            eprintln!("  {:#x} seed={:?} call={:?}", e.rva.0, e.seed, e.call_target);
        }
        std::process::exit(1);
    };
    println!(
        "entry {:#x} seed={:?} call_target={:?} bootstrap_rva={:?}",
        entry.rva.0, entry.seed, entry.call_target, entry.bootstrap_rva
    );

    match recover_bootstrap_dispatch(&pe, entry, DirectJumpTraceLimits::default()) {
        Ok((report, recovery)) => {
            println!(
                "candidates={} rejected_role_assignments={} recovery={}",
                report.candidates.len(),
                report.rejected_role_assignments,
                if recovery.is_some() { "SOME" } else { "NONE" },
            );
            if !report.diagnostics.is_empty() {
                println!("diagnostics:");
                for d in &report.diagnostics {
                    println!("  {d}");
                }
            }
            println!("rejection samples ({}):", report.rejection_samples.len());
            for s in report.rejection_samples.iter().take(40) {
                println!("  {s}");
            }
            if let Some(r) = recovery {
                println!(
                    "RECOVERED: vip={:?} key={:?} handler={:?} dir={:?} initial={:?}",
                    r.roles.vip, r.roles.rolling_key, r.roles.handler, r.bytecode_direction, r.initial_state
                );
            }
        }
        Err(e) => println!("ERR: {e}"),
    }
}
