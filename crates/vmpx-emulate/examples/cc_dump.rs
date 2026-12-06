//! Detonate an untrusted packed module in the sandbox (in-process interpreter; no native
//! run, no real syscalls/sockets), capture memory at OEP, and rebuild a readable PE.
//! usage: cc_dump <module> [max_steps]
use std::collections::BTreeSet;
use vmpx_emulate::{
    detonate, export_reference_from_imports, rebuild_module_pe, DetonateOptions, SysDllDb,
    DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(100_000_000);
    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let soi = pe.optional.size_of_image as u64;
    println!(
        "image_base={base:#x} size_of_image={soi:#x} entry_rva={:#x} max_steps={max_steps}",
        pe.optional.address_of_entry_point.0
    );

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: BTreeSet<String> = DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(vmpx_emulate::DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let accel = std::env::var_os("VMPX_NO_ACCEL").is_none();
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: true,
        accelerate_protector_loops: accel,
        ..Default::default()
    };
    let r = detonate(&pe, &opts).expect("detonate");
    println!("\nstop={:?} steps={} final_rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);

    if !r.audit.is_empty() {
        let hot = |k: &str| {
            let k = k.to_lowercase();
            ["stop", "unmod", "unlist", "network", "blocked", "lenient", "exittrail", "recent-"]
                .iter().any(|m| k.contains(m))
        };
        println!("--- audit: stop-signalling entries ---");
        for (k, n) in r.audit.iter().filter(|(k, _)| hot(k)) {
            println!("  {k}  x{n}");
        }
        println!("--- audit (anti-analysis / unmodeled API / network) top 40 ---");
        let mut v: Vec<_> = r.audit.iter().collect();
        v.sort_by(|x, y| y.1.cmp(x.1));
        for (k, n) in v.iter().take(40) {
            println!("  {k}  x{n}");
        }
    }

    if let Some(dump) = r.dump.as_ref() {
        if let Some(code) = dump.read(r.rip, 24) {
            print!("live bytes @ final_rip {:#x}:", r.rip);
            for b in &code { print!(" {b:02X}"); }
            println!();
            let mut d = iced_x86::Decoder::with_ip(64, &code, r.rip, iced_x86::DecoderOptions::NONE);
            for _ in 0..4 { if !d.can_decode() { break; } let i = d.decode(); println!("  {:#x}  {:?}  len={}", i.ip(), i.code(), i.len()); }
        } else {
            println!("final_rip {:#x} not in dump", r.rip);
        }
    }
    // Shannon entropy over a byte slice (0..8 bits/byte).
    fn entropy(b: &[u8]) -> f64 {
        if b.is_empty() { return 0.0; }
        let mut f = [0u64; 256];
        for &x in b { f[x as usize] += 1; }
        let n = b.len() as f64;
        -f.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / n; p * p.log2() }).sum::<f64>()
    }
    match r.dump.as_ref() {
        Some(dump) => {
            println!("dump: {} regions, {} bytes", dump.regions.len(), dump.total_bytes());
            // Full manifest: every mapped region, its perm, size and entropy (so the
            // completeness of the unpacked memory is characterised on disk).
            let man = format!("{path}.regions.txt");
            let mut m = String::new();
            for reg in &dump.regions {
                let p = reg.perm;
                let pr = |bit: vmpx_emulate::Perm, c: char| if p.contains(bit) { c } else { '-' };
                m.push_str(&format!(
                    "{:#014x}-{:#014x} {}{}{} len={:#x} entropy={:.2}\n",
                    reg.va, reg.end(),
                    pr(vmpx_emulate::Perm::R, 'R'), pr(vmpx_emulate::Perm::W, 'W'), pr(vmpx_emulate::Perm::X, 'X'),
                    reg.bytes.len(), entropy(&reg.bytes),
                ));
            }
            std::fs::write(&man, &m).unwrap();
            println!("WROTE region manifest -> {man} ({} regions)", dump.regions.len());
            if r.observed.oep.is_some() {
                match rebuild_module_pe(dump, soi) {
                    Ok(img) => {
                        let out = format!("{path}.unpacked.bin");
                        std::fs::write(&out, &img).unwrap();
                        println!("WROTE unpacked image -> {out} ({} bytes)", img.len());
                        // Also dump the full in-image memory (all regions within
                        // [base, base+SizeOfImage)) as a flat raw image, so nothing
                        // the emulator decrypted is lost to PE-rebuild gaps.
                        let raw = format!("{path}.rawmem.bin");
                        let mut flat = vec![0u8; soi as usize];
                        for reg in &dump.regions {
                            if reg.va >= base && reg.va < base + soi {
                                let off = (reg.va - base) as usize;
                                let n = reg.bytes.len().min(flat.len() - off);
                                flat[off..off + n].copy_from_slice(&reg.bytes[..n]);
                            }
                        }
                        std::fs::write(&raw, &flat).unwrap();
                        println!("WROTE raw in-image memory -> {raw} ({} bytes)", flat.len());
                    }
                    Err(e) => println!("rebuild failed: {e:?}"),
                }
            } else {
                println!("(no OEP yet — need more steps / guard neutralization)");
            }
        }
        None => println!("no dump"),
    }
}
