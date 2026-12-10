//! Decode-validity VIP search: given the recovered codec (executed concretely by
//! `semantic_handler_stream_seeded`), sweep candidate VM-context seeds (VIP=r8,
//! handler-base=r10, key=rbp) and score each by how long a valid in-image handler
//! chain decodes. A correct context yields a long chain; wrong ones fault/leave
//! the image fast. If a clear peak exists the VM bytecode is static (devirt is
//! possible standalone); if every candidate scores ~<=1 the bytecode is only
//! produced at runtime by the host-driven root enter (standalone devirt is then
//! genuinely impossible).
//!
//! usage: vip_search <img> <entry_rva_hex> [step=256] [max_handlers=64] [keys_csv_hex]

use iced_x86::Register;
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::semantic_handler_stream_seeded;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: vip_search <img> <entry_rva_hex> [step] [max_handlers] [keys_csv_hex]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let entry = Rva(u32::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap());
    let step: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(256);
    let max_h: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(64);
    let keys: Vec<u64> = a
        .get(5)
        .map(|s| {
            s.split(',')
                .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                .collect()
        })
        .unwrap_or_else(|| vec![0, 0xC533_48B4, 0xFFFF_FFFF_C533_48B4]);

    // Optional window: args[6]=start_rva_hex, args[7]=span (bytes). Default: whole image.
    let report = pe.report();
    let extent = report
        .sections
        .iter()
        .map(|s| u64::from(s.virtual_address.0) + u64::from(s.mapped_span()))
        .max()
        .unwrap_or(0);
    let win_start = a
        .get(6)
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let win_span = a.get(7).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let base = base + win_start.unwrap_or(0);
    let end = base + win_span.unwrap_or(extent - win_start.unwrap_or(0));
    eprintln!(
        "sweep r8 in [{base:#x},{end:#x}) step {step} ({} candidates) x {} key(s), entry {:#x}",
        (extent / step),
        keys.len(),
        entry.0
    );

    // Optional extra live-in seeds (read once; safe env reads only).
    // VIP_RBX = VSP/stride register; VIP_R10 = handler base (else = r8).
    let rbx = std::env::var("VIP_RBX")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let r10_fixed = std::env::var("VIP_R10")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let max_steps: usize = std::env::var("VIP_MAXSTEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let dispatcher: u64 = std::env::var("VIP_SITE")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x3b82_565c);
    eprintln!("extra seeds: rbx={rbx:?} r10_fixed={r10_fixed:?} max_steps={max_steps}");
    let t0 = std::time::Instant::now();

    // Mode: if VIP_R8_FIXED is set, sweep r10 over the window instead (r8 pinned).
    let r8_fixed = std::env::var("VIP_R8_FIXED")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    if r8_fixed.is_some() {
        eprintln!("MODE: r8 pinned at {r8_fixed:?}, sweeping r10 over the window");
    }

    // (score, swept_value, key). Keep everything scoring >= 3 (a single-step fluke is 1).
    let mut best: Vec<(usize, u64, u64)> = Vec::new();
    let mut scanned = 0u64;
    let mut cur = base;
    while cur < end {
        let (r8, r10) = match r8_fixed {
            Some(fixed) => (fixed, cur),             // sweep r10
            None => (cur, r10_fixed.unwrap_or(cur)), // sweep r8
        };
        for &key in &keys {
            let mut seeds = vec![
                (Register::R8, r8),
                (Register::R10, r10),
                (Register::RBP, key),
            ];
            if let Some(rbx) = rbx {
                seeds.push((Register::RBX, rbx));
            }
            let steps = semantic_handler_stream_seeded(&pe, entry, max_h, max_steps, &seeds);
            // Score = DISTINCT handlers reached via the TRUE dispatcher (VIP_SITE,
            // default 0x3b82565c). This rejects both degenerate self-loops (1
            // handler) and linear byte-marches (distinct but consecutive addresses
            // via a wrong site). A real VM centralizes on the dispatcher and visits
            // many non-adjacent handlers.
            let site = dispatcher;
            let via: std::collections::HashSet<u64> = steps
                .iter()
                .filter(|s| s.dispatch_site.0 == site)
                .map(|s| s.handler.0)
                .collect();
            // Reject near-consecutive handler sets (linear march): require the
            // address span to exceed 16x the count (real handlers are far apart).
            let varied = if via.len() >= 3 {
                let (min, max) = (via.iter().min().unwrap(), via.iter().max().unwrap());
                (max - min) as usize > via.len() * 64
            } else {
                false
            };
            if varied {
                best.push((via.len(), cur, key));
            }
        }
        scanned += 1;
        if scanned % 20_000 == 0 {
            eprintln!("  .. scanned {scanned} candidates, {} hits so far", best.len());
        }
        cur += step;
    }

    let secs = t0.elapsed().as_secs_f64();
    eprintln!("scanned {scanned} candidates in {secs:.1}s = {:.0}/s", scanned as f64 / secs.max(1e-9));
    best.sort_by(|x, y| y.0.cmp(&x.0));
    let swept = if r8_fixed.is_some() { "r10" } else { "r8" };
    println!("top candidates (score = valid dispatch-chain length, max_h={max_h}, swept={swept}):");
    if best.is_empty() {
        println!("  NONE scored >= 3 — no candidate yields a valid chain");
    }
    for (score, val, key) in best.iter().take(40) {
        println!("  score={score:<4} {swept}={val:#x} (rva {:#x}) key={key:#x}", val - (base - win_start.unwrap_or(0)));
    }
}
