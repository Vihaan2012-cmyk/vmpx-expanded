//! Pushan-aligned whole-function semantic devirt (phase 1): run the whole-function
//! emulation (`semantic_handler_stream`) to recover the handler dispatch sequence,
//! then classify each DISTINCT handler's VM effect directly from its body -- without
//! the per-handler dispatch-codec recovery that stalls the parametric lift. This
//! tests whether effect-classification covers handlers the codec path cannot.
//!
//! usage: semantic_devirt <img> <entry_rva_hex> [max_handlers]
//! roles via env: VIP,KEY,HANDLER,VSP (iced register names) e.g. VIP=R9 KEY=RSI
//! HANDLER=RDX VSP=R10. CTX defaults to RSP.

use std::collections::BTreeMap;

use iced_x86::Register;
use vmpx_disasm::{DirectJumpTraceLimits, trace_direct_jump_fragments};
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::*;

fn reg(name: &str, default: Register) -> Register {
    match std::env::var(name).ok().as_deref() {
        Some("R8") => Register::R8,
        Some("R9") => Register::R9,
        Some("R10") => Register::R10,
        Some("R11") => Register::R11,
        Some("R12") => Register::R12,
        Some("R13") => Register::R13,
        Some("R14") => Register::R14,
        Some("R15") => Register::R15,
        Some("RAX") => Register::RAX,
        Some("RBX") => Register::RBX,
        Some("RCX") => Register::RCX,
        Some("RDX") => Register::RDX,
        Some("RSI") => Register::RSI,
        Some("RDI") => Register::RDI,
        Some("RBP") => Register::RBP,
        Some("RSP") => Register::RSP,
        _ => default,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let entry = Rva(u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap());
    let max_h: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(2000);

    let roles = HandlerRegisterRoles {
        vip: reg("VIP", Register::R9),
        rolling_key: reg("KEY", Register::RSI),
        handler: reg("HANDLER", Register::RDX),
    };
    let eroles = HandlerEffectRoles {
        vsp: reg("VSP", Register::R10),
        context_base: reg("CTX", Register::RSP),
    };

    // Phase-1 whole-function emulation: the handler dispatch sequence.
    let stream = semantic_handler_stream(&pe, entry, max_h, 50_000_000);
    let mut order: Vec<u64> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for step in &stream {
        if seen.insert(step.handler.0) {
            order.push(step.handler.0);
        }
    }
    eprintln!(
        "stream: {} dispatches, {} distinct handlers",
        stream.len(),
        order.len()
    );

    let base = pe.optional.image_base.0;
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut recovered = 0usize;
    for (i, &handler_va) in order.iter().enumerate() {
        let rva = Rva((handler_va - base) as u32);
        let Ok(trace) = trace_direct_jump_fragments(&pe, rva, DirectJumpTraceLimits::default())
        else {
            *hist.entry("trace-failed".to_owned()).or_default() += 1;
            continue;
        };
        let slice = backward_slice_handler_trace(
            &trace,
            &HandlerSliceConfig {
                live_out_registers: vec![
                    eroles.vsp,
                    roles.handler,
                    roles.vip,
                    roles.rolling_key,
                ],
                live_out_rflags: 0,
            },
        );
        // Semantic end: the handler's terminal dispatch point.
        let end = trace.stop.at;
        let effects = extract_handler_effects_keyed(&trace, &slice, eroles, roles, end, false);
        let analysis = classify_handler_effects(rva, &effects, None, effects.vsp_delta);
        let label = format!("{:?}", analysis.semantic);
        if !label.contains("Unknown") && !label.contains("Unsupported") {
            recovered += 1;
        }
        *hist.entry(label.clone()).or_default() += 1;
        if i < 24 || std::env::var("V").is_ok() {
            println!(
                "  handler {:#x} -> {label} (w={:?} vsp_delta={:?})",
                handler_va, analysis.operation_width, effects.vsp_delta
            );
        }
    }
    println!(
        "\nrecovered {recovered}/{} distinct handlers via effect classification",
        order.len()
    );
    println!("histogram: {hist:#?}");
}
