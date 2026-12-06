//! End-to-end: load the NATIVE-decrypted image (cc.dll.decrypted.dll, obtained from
//! an authorized native run that passed Themida's integrity gate) into the sandbox
//! emulator and CALL the `test` export. Because the image is already decrypted and
//! past the integrity gate, there is no "File corrupted" box, and `test`'s page
//! contains real code (`ret 0`) instead of encrypted garbage — so the call executes
//! cleanly instead of DecodeError. Proves `test` decrypted + callable in-harness.
//! usage: cc_calltest <decrypted-pe> <export_rva_hex>
use std::collections::BTreeSet;
use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
use vmpx_emulate::{
    detonate, export_reference_from_imports, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let exp_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let bytes = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let export_va = base + exp_rva;

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: BTreeSet<String> = DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(vmpx_emulate::DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods { if let Some(n) = db.exports(&m) { export_reference.insert(m, n); } }

    // Show test's bytes as loaded (decrypted).
    let img_off = exp_rva as usize; // decrypted PE is memory-aligned: file offset == RVA
    let code = &bytes[img_off..(img_off + 32).min(bytes.len())];
    println!("test@{export_va:#x} bytes: {}", code.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let mut dec = Decoder::with_ip(64, code, export_va, DecoderOptions::NONE);
    let mut fmt = NasmFormatter::new(); let mut s = String::new();
    println!("--- disassembly of test (decrypted) ---");
    for _ in 0..4 {
        if !dec.can_decode() { break; }
        let i = dec.decode(); s.clear(); fmt.format(&i, &mut s);
        println!("  {:#012x}  {s}", i.ip());
        if format!("{:?}", i.mnemonic()).starts_with("Ret") { break; }
    }

    // Execute test in the emulator (entry = test, caller args zeroed).
    let opts = DetonateOptions {
        max_steps: 10_000,
        export_reference,
        dump: false,
        entry_override: Some(export_va),
        args: vec![0, 0, 0, 0],
        ..Default::default()
    };
    match detonate(&pe, &opts) {
        Ok(r) => {
            println!("--- execution result ---");
            println!("stop={:?} steps={} final_rip={:#x}", r.stop, r.steps, r.rip);
            let clean = matches!(r.stop, vmpx_emulate::Stop::Reached | vmpx_emulate::Stop::Hook);
            println!("test executed cleanly (no DecodeError on encrypted bytes): {clean}");
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
