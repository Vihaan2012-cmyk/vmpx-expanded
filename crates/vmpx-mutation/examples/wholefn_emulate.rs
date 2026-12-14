//! Thin CLI wrapper over `vmpx_mutation::wholefn::devirt_whole_function` (the
//! whole-function abstract-interpretation devirt engine). Prints the recovered
//! devirtualized return value(s) f(inputs).
//!
//! usage: wholefn_emulate <img> <entry_rva_hex> [node_cap]
//! env: VIP=<reg> (VIP register, default R9), SYM_ARGS=1 (symbolize args)

use iced_x86::Register;
use vmpx_mutation::wholefn::{devirt_whole_function, devirt_whole_function_auto};
use vmpx_pe::{PeImage, Rva};

fn parse_reg(n: &str) -> Option<Register> {
    Some(match n.to_uppercase().as_str() {
        "RAX" => Register::RAX, "RBX" => Register::RBX, "RCX" => Register::RCX,
        "RDX" => Register::RDX, "RSI" => Register::RSI, "RDI" => Register::RDI,
        "RBP" => Register::RBP, "RSP" => Register::RSP, "R8" => Register::R8,
        "R9" => Register::R9, "R10" => Register::R10, "R11" => Register::R11,
        "R12" => Register::R12, "R13" => Register::R13, "R14" => Register::R14,
        "R15" => Register::R15, _ => return None,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: wholefn_emulate <img> <entry_rva_hex> [node_cap]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let entry = Rva(u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap());
    let node_cap: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(10_000);
    let vip = std::env::var("VIP").ok().and_then(|n| parse_reg(&n));

    // Default: auto mode (concrete-first, then symbolic args). Set SYM_ARGS=0/1 to
    // force a single fixed mode instead.
    let r = match std::env::var("SYM_ARGS") {
        Ok(v) => devirt_whole_function(&pe, entry, vip, v != "0", node_cap),
        Err(_) => devirt_whole_function_auto(&pe, entry, vip, node_cap),
    };
    println!("{}", r.pseudocode);
}
