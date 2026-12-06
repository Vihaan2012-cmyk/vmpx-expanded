//! Two-phase: run DllMain to init SecureEngine (snapshot), then CALL an export from that
//! state so a decrypt-on-call function materializes, and dump+disasm it. Sandbox only.
//! usage: cc_callexport <module> <export_rva_hex> [max_steps]
use std::collections::BTreeSet;
use std::path::PathBuf;
use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
use vmpx_emulate::{
    detonate, export_reference_from_imports, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn exref(pe: &PeImage) -> std::collections::BTreeMap<String, Vec<vmpx_emulate::SymbolOrOrdinal>> {
    let mut r = export_reference_from_imports(pe);
    let db = SysDllDb::new();
    let mut mods: BTreeSet<String> = DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(vmpx_emulate::DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    mods.extend(r.keys().cloned());
    for m in mods { if let Some(n) = db.exports(&m) { r.insert(m, n); } }
    r
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let exp_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(300_000_000);
    let bytes = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let export_va = base + exp_rva;
    let snap = PathBuf::from(format!("{path}.dllmain.snap"));

    // Phase 1: DllMain -> snapshot (skip if present).
    if !snap.exists() {
        println!("[phase1] DllMain -> snapshot {}", snap.display());
        let o1 = DetonateOptions {
            max_steps,
            export_reference: exref(&pe),
            dump: false,
            save_snapshot: Some(snap.clone()),
            ..Default::default()
        };
        let r1 = detonate(&pe, &o1).expect("phase1");
        println!("[phase1] stop={:?} steps={} rip={:#x} oep={:?}", r1.stop, r1.steps, r1.rip, r1.observed.oep);
        if !snap.exists() { println!("[phase1] NOTE: no snapshot written"); }
    } else {
        println!("[phase1] reusing snapshot {}", snap.display());
    }

    // Phase 2: restore + call the export.
    println!("[phase2] call export @ rva {exp_rva:#x} (va {export_va:#x})");
    let o2 = DetonateOptions {
        max_steps,
        export_reference: exref(&pe),
        dump: true,
        start_from_snapshot: Some(snap.clone()),
        entry_override: Some(export_va),
        args: vec![0, 0, 0, 0],
        ..Default::default()
    };
    let r2 = detonate(&pe, &o2).expect("phase2");
    println!("[phase2] stop={:?} steps={} rip={:#x}", r2.stop, r2.steps, r2.rip);
    if !r2.audit.is_empty() {
        let mut v: Vec<_> = r2.audit.iter().collect(); v.sort_by(|x,y| y.1.cmp(x.1));
        println!("audit:"); for (k,n) in v.iter().take(20) { println!("  {k} x{n}"); }
    }
    let Some(dump) = r2.dump.as_ref() else { println!("no dump"); return; };
    // Did the export code decrypt? disasm at the export VA.
    println!("\n=== disasm at export {export_va:#x} (decrypted?) ===");
    match dump.read(export_va, 64 * 16) {
        Some(code) => {
            let mut dec = Decoder::with_ip(64, &code, export_va, DecoderOptions::NONE);
            let mut fmt = NasmFormatter::new(); let mut s = String::new();
            for _ in 0..48 { if !dec.can_decode() { break; } let i = dec.decode(); s.clear(); fmt.format(&i,&mut s); println!("  {:#012x}  {s}", i.ip()); }
        }
        None => println!("  (export va not captured in dump)"),
    }
}
