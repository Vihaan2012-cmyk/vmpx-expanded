//! Detonate, then disassemble the DECRYPTED bail region from the emulator's
//! post-run memory (the check only exists after the packer self-decrypts it).
//! usage: oep_disasm <exe> [max_steps]
use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
use vmpx_emulate::{
    detonate, export_reference_from_imports, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let pe = PeImage::parse(&bytes).unwrap();

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: true,
        ..Default::default()
    };
    let r = detonate(&pe, &opts).expect("detonate");
    println!("stop={:?} steps={} rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
    let Some(dump) = r.dump.as_ref() else { println!("no dump"); return; };

    let mut fmt = NasmFormatter::new();
    for (label, va, n) in [
        ("trampoline exit (dispatch compute)", 0x1433e5e40u64, 48usize),
        ("trampoline (jmp rbx)", 0x1433e5dd0u64, 16usize),
        ("redirect target (rbx-rax pass?)", 0x1437582e0u64, 36usize),
        ("RAISE target", 0x143585000u64, 20usize),
    ] {
        println!("\n=== {label} @ {va:#x} ===");
        match dump.read(va, n * 16) {
            Some(code) => {
                let mut dec = Decoder::with_ip(64, &code, va, DecoderOptions::NONE);
                let mut s = String::new();
                for _ in 0..n {
                    if !dec.can_decode() { break; }
                    let ins = dec.decode();
                    s.clear(); fmt.format(&ins, &mut s);
                    println!("  {:#012x}  {s}", ins.ip());
                }
            }
            None => println!("  (not in dump / not written)"),
        }
    }
}
