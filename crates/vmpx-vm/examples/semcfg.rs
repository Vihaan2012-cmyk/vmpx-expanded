//! Semantic-decode CFG: recover a mutation-saturated VM entry's handler stream by
//! concrete execution, where the parametric codec cannot be parametrized.
//! usage: semcfg <image> <entry_rva_hex> [max_handlers] [max_steps]
use std::collections::BTreeMap;
use std::fs;
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::semantic_handler_stream;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = fs::read(&args[1]).expect("image");
    let pe = PeImage::parse(&bytes).unwrap();
    let entry = Rva(u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap());
    let max_handlers: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let max_steps: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(50_000_000);

    let stream = semantic_handler_stream(&pe, entry, max_handlers, max_steps);
    println!("recovered {} handler dispatches", stream.len());
    if stream.is_empty() {
        return;
    }

    // Distinct handlers and how often each is entered (VM loops => high counts).
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    let mut sites: BTreeMap<u64, usize> = BTreeMap::new();
    for step in &stream {
        *counts.entry(step.handler.0).or_default() += 1;
        *sites.entry(step.dispatch_site.0).or_default() += 1;
    }
    println!(
        "distinct handlers = {}; distinct dispatch sites = {}",
        counts.len(),
        sites.len()
    );
    // Centralized dispatch (one site) vs threaded (one site per handler).
    if sites.len() == 1 {
        println!("dispatch shape: CENTRALIZED @ {:#x}", sites.keys().next().unwrap());
    } else if sites.len() >= counts.len() {
        println!("dispatch shape: THREADED (per-handler dispatch)");
    } else {
        println!("dispatch shape: mixed ({} sites / {} handlers)", sites.len(), counts.len());
    }

    println!("\nfirst 24 dispatches:");
    for step in stream.iter().take(24) {
        println!(
            "  [{:>4}] handler {:#x}  via {:#x}  vsp={:#x}",
            step.index, step.handler.0, step.dispatch_site.0, step.vsp
        );
    }

    println!("\ntop 12 handlers by entry count:");
    let mut by_count: Vec<_> = counts.iter().collect();
    by_count.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (handler, count) in by_count.iter().take(12) {
        println!("  {:#x}  x{}", handler, count);
    }
}
