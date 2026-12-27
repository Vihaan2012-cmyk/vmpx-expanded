//! CLI wrapper around `vmpx_disasm::follow` (the symbolic VM follower).
//!
//! usage: stubsym <image> <start_rva_hex> [max_steps] [--roles] [-k] [-S <stackbase_hex>] [-R <callerret_hex>]

use vmpx_disasm::{FollowOptions, FollowOutcome, follow};
use vmpx_pe::PeImage;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: stubsym <image> <start_rva_hex> [max_steps] [--roles] [-k] [-S <stackbase>] [-R <callerret>]"
        );
        std::process::exit(2);
    }
    let start = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("rva");
    let arg_hex = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    };
    let mut opts = FollowOptions::default();
    if let Some(n) = args.get(3).and_then(|s| s.parse().ok()) {
        opts.max_steps = n;
    }
    if let Some(v) = arg_hex("-S") {
        opts.stack_base = v;
    }
    if let Some(v) = arg_hex("-R") {
        opts.caller_ret = v;
    }
    opts.skip_sym_stores = args.iter().any(|a| a == "-k");
    opts.collect_roles = args.iter().any(|a| a == "--roles");

    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let rep = follow(&pe, &data, start, &opts);

    println!(
        "start {start:#x}: {} transfers, {} steps, {} symbolic-address store(s)",
        rep.transfers, rep.steps, rep.sym_store_count
    );
    match rep.outcome {
        FollowOutcome::Resolved { target, in_image, import_slot } => match import_slot {
            Some((rva, bits)) if !in_image => {
                println!("IMPORT SLOT rva {rva:#x} ({bits}-bit) -> {target:#x} [encrypted/loader-populated]");
            }
            _ => println!("RESOLVED target {target:#x} (in_image={in_image})"),
        },
        FollowOutcome::IatThunk { slot_rva } => println!("IAT THUNK [rva {slot_rva:#x}]"),
        FollowOutcome::Segment { seg, disp } => println!("REACHES {seg}:[{disp:#x}] (PEB/TEB walk)"),
        FollowOutcome::ContextDependent { what, needs } => {
            println!("CONTEXT-DEPENDENT: {what}\n  needs: {needs}");
        }
        FollowOutcome::Returned => println!("RETURNED to caller; rax domain = {:?}", rep.return_domain),
        FollowOutcome::ForkNeeded { branch_rva } => {
            println!("FORK NEEDED at {branch_rva:#x} (use follow_enumerate)");
        }
        FollowOutcome::Blocked(w) => println!("BLOCKED: {w}"),
        FollowOutcome::Budget => println!("BUDGET exhausted ({} steps)", opts.max_steps),
        FollowOutcome::MemoryCapped => println!("MEMORY CAPPED (hit max_mem_cells={})", opts.max_mem_cells),
    }
    for (i, vm) in rep.vms.iter().enumerate() {
        println!(
            "-- VM #{} : {} dispatch site(s), {} virtual instrs, {} handlers --",
            i + 1,
            vm.dispatch_sites.len(),
            vm.virtual_instrs,
            vm.handlers
        );
        println!(
            "   dispatch: {}",
            vm.dispatch_sites.iter().map(|(s, r)| format!("{s:#x}({r})")).collect::<Vec<_>>().join(", ")
        );
        println!(
            "   VIP={}  VSP={}  key={}",
            vm.vip.as_deref().unwrap_or("?"),
            vm.vsp.as_deref().unwrap_or("?"),
            vm.key.as_deref().unwrap_or("?")
        );
        if !vm.consts.is_empty() {
            println!(
                "   consts: {}",
                vm.consts.iter().map(|(g, v)| format!("{g}={v:#x}")).collect::<Vec<_>>().join(", ")
            );
        }
    }
    if rep.vms.len() > 1 {
        println!("NESTED / MULTIPLE VMs: {} distinct role-signatures", rep.vms.len());
    }
}
