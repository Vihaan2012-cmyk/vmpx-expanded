//! Static IAT recovery pipeline.
//!
//! 1. ENUMERATE  -- scan executable sections for every `call`/`jmp`/`mov`/`lea`
//!    that references memory, and for near `call`/`jmp` into a stub.
//! 2. RESOLVE    -- a direct `[slot]` reference gives the IAT slot outright; a
//!    stub (incl. VM-routed) is followed with the symbolic engine to the address
//!    it dispatches to (`Engine::resolve_import_stub`).
//! 3. NAME       -- map the slot / dispatch target to `(DLL, function)` via the
//!    PE import table.
//! 4. EMIT       -- print the recovered table `site -> slot -> DLL!name`, ready
//!    for `vmpx-rebuild`'s import reconstruction.
//!
//! Usage: iat_recover <file> [budget]

use std::collections::BTreeMap;

use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind};
use vmpx_ge::engine::Engine;
use vmpx_ge::mem::Image;
use vmpx_pe::PeImage;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: iat_recover <file> [budget]");
        std::process::exit(2);
    }
    let budget: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4000);
    let file = std::fs::read(&args[1]).expect("read file");
    let pe = PeImage::parse(&file).expect("parse PE");
    let base = pe.optional.image_base;
    let report = pe.report();

    // NAME source: IAT slot VA -> (DLL, function).
    let mut names: BTreeMap<u64, (String, String)> = BTreeMap::new();
    for m in &report.imports {
        for e in &m.entries {
            if let Some(slot) = base.checked_add_rva(e.iat_rva) {
                let sym = e
                    .name
                    .clone()
                    .or_else(|| e.ordinal.map(|o| format!("#{o}")))
                    .unwrap_or_else(|| "?".to_string());
                names.insert(slot.0, (m.name.clone(), sym));
            }
        }
    }
    let iat_lo = names.keys().copied().min().unwrap_or(0);
    let iat_hi = names.keys().copied().max().map_or(0, |m| m + 8);
    println!(
        "import table: {} symbols across {} modules, IAT [{iat_lo:#x}, {iat_hi:#x})",
        names.len(),
        report.imports.len()
    );

    let image = Image::from_pe(&file).expect("map PE");
    let eng = Engine::new(image);
    let in_iat = |va: u64| va >= iat_lo && va < iat_hi && names.contains_key(&va);
    // Following every near call/jmp with the engine is costly on a large VM'd
    // binary; gate it so the cheap direct-reference pass is the default.
    let follow_stubs = std::env::var("VMPX_IAT_STUBS").is_ok();
    let stub_cap: usize =
        std::env::var("VMPX_IAT_STUB_CAP").ok().and_then(|s| s.parse().ok()).unwrap_or(2000);

    // site VA -> (slot VA, how-resolved).
    let mut recovered: BTreeMap<u64, (u64, &'static str)> = BTreeMap::new();
    let mut stub_hits = 0usize;

    for s in &report.sections {
        if s.characteristics & 0x2000_0000 == 0 {
            continue; // not executable
        }
        let Some(sec_va) = base.checked_add_rva(s.virtual_address) else { continue };
        let span = s.mapped_span() as usize;
        let raw = s.pointer_to_raw_data.0 as usize;
        let n = (s.size_of_raw_data as usize).min(file.len().saturating_sub(raw));
        if n == 0 {
            continue;
        }
        let bytes = &file[raw..raw + n];
        let mut dec = Decoder::with_ip(64, bytes, sec_va.0, DecoderOptions::NONE);
        let _ = span;
        while dec.can_decode() {
            let inst = dec.decode();
            if inst.is_invalid() {
                continue;
            }
            let fc = inst.flow_control();
            // (a) Direct reference to an IAT slot via a memory operand.
            if inst.op_kinds().any(|k| k == OpKind::Memory) {
                let slot = inst.memory_displacement64();
                if in_iat(slot) {
                    recovered.entry(inst.ip()).or_insert((slot, "direct"));
                    continue;
                }
            }
            // (b) A near call/jmp into a stub: follow it to its dispatch.
            if follow_stubs
                && stub_hits < stub_cap
                && matches!(fc, FlowControl::Call | FlowControl::UnconditionalBranch)
            {
                let tgt = inst.near_branch_target();
                if tgt == 0 || tgt == inst.ip() {
                    continue;
                }
                if let Some(dispatch) = eng.resolve_import_stub(tgt, budget) {
                    stub_hits += 1;
                    // The stub's dispatch target, or the IAT slot it loads, names it.
                    if in_iat(dispatch) {
                        recovered.entry(inst.ip()).or_insert((dispatch, "stub"));
                    } else {
                        recovered.entry(inst.ip()).or_insert((dispatch, "stub-ext"));
                    }
                }
            }
        }
    }

    // EMIT.
    let mut named = 0usize;
    println!("\nrecovered references ({}):", recovered.len());
    for (site, (slot, how)) in &recovered {
        if let Some((dll, sym)) = names.get(slot) {
            named += 1;
            println!("  {site:#x}  [{how}] -> {slot:#x}  {dll}!{sym}");
        } else {
            println!("  {site:#x}  [{how}] -> {slot:#x}  (unnamed)");
        }
    }
    println!(
        "\nsummary: {} sites, {named} named, {stub_hits} stub(s) followed by the engine",
        recovered.len()
    );
}
