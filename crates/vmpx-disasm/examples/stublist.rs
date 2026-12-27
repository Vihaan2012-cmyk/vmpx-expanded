//! Lists import-stub sites in a PE: how many the static resolver binds directly
//! vs. leaves unresolved (the VM-protected ones the symbolic follower targets).
//! usage: stublist <image> [n_unresolved_to_print]

use vmpx_disasm::resolve_import_stubs;
use vmpx_pe::PeImage;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let rep = resolve_import_stubs(&pe);
    println!(
        "sites_examined={} stubs_examined={} resolved={} unresolved={}",
        rep.sites_examined,
        rep.stubs_examined,
        rep.resolved.len(),
        rep.unresolved.len()
    );
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(12);
    println!("-- first {n} unresolved sites (site, stub, reason) --");
    for u in rep.unresolved.iter().take(n) {
        println!("site={:#x} stub={:#x} reason={}", u.site.0, u.stub.0, u.reason);
    }
    println!("-- first 5 resolved (site -> iat_slot, shape) --");
    for r in rep.resolved.iter().take(5) {
        println!(
            "site={:#x} stub={:#x} iat_slot={:#x} shape={:?} tail_call={}",
            r.site.0, r.stub.0, r.iat_slot.0, r.shape, r.tail_call
        );
    }

    let dir = pe.report();
    let total: usize = dir.imports.iter().map(|m| m.entries.len()).sum();
    println!("-- PE import directory: {} module(s), {total} entries --", dir.imports.len());
    for m in dir.imports.iter().take(16) {
        let names: Vec<String> = m
            .entries
            .iter()
            .take(8)
            .map(|e| e.name.clone().unwrap_or_else(|| format!("#{}", e.ordinal.unwrap_or(0))))
            .collect();
        println!("  {} ({} entries): {}", m.name, m.entries.len(), names.join(", "));
    }
}
