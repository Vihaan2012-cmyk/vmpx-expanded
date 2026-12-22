//! Symbolically execute (devirtualise) a function in any binary from an entry
//! VA, following and resolving control flow. Reports the recovered path, the
//! fork/step counts, and the frontier of anything it could not resolve
//! statically.
//!
//! Usage: devirt <file> <entry_va_hex> [budget] [--mapped <base_hex>]

use vmpx_ge::engine::{Engine, Stop};
use vmpx_ge::mem::Image;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: devirt <file> <entry_va_hex> [budget] [--mapped <base_hex>]");
        std::process::exit(2);
    }
    let path = &args[1];
    let entry = u64::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("entry va");
    let budget: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let file = std::fs::read(path).expect("read file");

    let image = if let Some(p) = args.iter().position(|a| a == "--mapped") {
        let base = u64::from_str_radix(args[p + 1].trim_start_matches("0x"), 16).expect("base");
        Image::from_mapped(file, base)
    } else {
        Image::from_pe(&file).expect("parse PE")
    };

    let eng = Engine::new(image);
    let use_cfg = args.iter().any(|a| a == "--cfg");
    let use_loader = args.iter().any(|a| a == "--loader");
    let use_dll = args.iter().any(|a| a == "--dll");
    let trace = if use_cfg {
        eng.run_cfg(entry, budget)
    } else if use_dll {
        eng.run_loader_dll(entry, budget)
    } else if use_loader {
        eng.run_loader(entry, budget)
    } else {
        eng.run(entry, budget)
    };
    if use_cfg {
        println!(
            "CFG-join mode: {} blocks, {} fixpoint iters, {} edges",
            trace.cfg_blocks,
            trace.cfg_iters,
            trace.edges.len()
        );
    }

    println!("entry           : {entry:#x}");
    println!("steps           : {}", trace.steps.len());
    println!("forks           : {}", trace.forks);
    println!("stops           : {:?}", trace.stops);
    println!("frontier ({}):", trace.frontier.len());
    for f in &trace.frontier {
        println!("  - {f}");
    }
    println!("structured leaves ({}):", trace.leaves.len());
    for l in trace.leaves.iter().take(16) {
        println!("  - {l:?}");
    }
    // Explicit CFG: edges and merge points (join targets).
    let mut indeg: std::collections::HashMap<u64, std::collections::HashSet<u64>> =
        std::collections::HashMap::new();
    for (from, to) in &trace.edges {
        indeg.entry(*to).or_default().insert(*from);
    }
    let merges: Vec<u64> = indeg.iter().filter(|(_, s)| s.len() > 1).map(|(k, _)| *k).collect();
    println!("CFG: {} edges, {} merge points (join sites)", trace.edges.len(), merges.len());
    for m in merges.iter().take(8) {
        println!("  merge @ {m:#x}");
    }
    if std::env::var("VMPX_GE_ALLSTEPS").is_ok() {
        println!("--- all {} steps ---", trace.steps.len());
        for (ip, t) in &trace.steps {
            println!("  {ip:#x}: {t}");
        }
    }
    let n = trace.steps.len();
    let head = n.min(12);
    println!("--- first {head} steps ---");
    for (ip, t) in trace.steps.iter().take(head) {
        println!("  {ip:#x}: {t}");
    }
    if n > head {
        println!("--- last 12 steps ---");
        for (ip, t) in trace.steps.iter().skip(n.saturating_sub(12)) {
            println!("  {ip:#x}: {t}");
        }
    }
    let resolved = trace.frontier.is_empty()
        && trace.stops.iter().all(|s| matches!(s, Stop::Returned));
    println!("fully resolved  : {resolved}");

    if use_cfg {
        println!("=== recovered CFG ({} blocks, goto-form) ===", trace.cfg_recs.len());
        print!("{}", eng.render_cfg(&trace, &format!("native_{entry:x}")));
    } else {
        println!("=== recovered ({} returning path(s)) ===", trace.results.len());
        print!("{}", eng.render(&trace, &format!("native_{entry:x}")));
    }
}
