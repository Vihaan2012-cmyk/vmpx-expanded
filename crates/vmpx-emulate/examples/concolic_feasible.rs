//! Feasibility probe for emulator-backed concolic dispatch recovery.
//! Loads a mapped image, runs the bootstrap from <entry> to <source-load> then to
//! <dispatch>, and reports the stop at each and the handler register value -- i.e.
//! whether the production emulator reaches the runtime-relative dispatch with
//! faithful state (unlike the lightweight static interpreter).
//! usage: concolic_feasible <img> <entry-hex> <source-load-hex> <dispatch-hex> <handler-reg>
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};
use vmpx_emulate::{LoadOptions, load};
use vmpx_pe::PeImage;

fn reg_by_name(n: &str) -> Register {
    match n.to_ascii_uppercase().as_str() {
        "RAX" => Register::RAX, "RCX" => Register::RCX, "RDX" => Register::RDX,
        "RBX" => Register::RBX, "RSP" => Register::RSP, "RBP" => Register::RBP,
        "RSI" => Register::RSI, "RDI" => Register::RDI, "R8" => Register::R8,
        "R9" => Register::R9, "R10" => Register::R10, "R11" => Register::R11,
        "R12" => Register::R12, "R13" => Register::R13, "R14" => Register::R14,
        "R15" => Register::R15, _ => Register::None,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: concolic_feasible <img> <entry-hex> <source-hex> <dispatch-hex> <handler-reg>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let p = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
    let entry = base + p(&a[2]);
    let source = base + p(&a[3]);
    let dispatch = base + p(&a[4]);
    let hreg = reg_by_name(&a[5]);

    let mut image = load(&pe, &LoadOptions::default()).expect("load");
    let mut emu = image.prepare(entry, &[]).expect("prepare");
    let budget = 50_000_000u64;

    let s1 = emu.run_until(source, budget);
    println!("to source: stop={:?} rip={:#x} steps={}", s1, emu.cpu.rip, emu.steps());
    if emu.cpu.rip == source {
        // Decode the source load to compute the opcode (VIP) address.
        let mut buf = [0u8; 16];
        let _ = emu.mem.fetch(source, &mut buf);
        let mut dec = Decoder::with_ip(64, &buf, source, DecoderOptions::NONE);
        let ins: Instruction = dec.decode();
        let ea = if ins.op_kind(1) == OpKind::Memory {
            let b = if ins.memory_base() != Register::None { emu.cpu.reg(ins.memory_base()).unwrap_or(0) } else { 0 };
            let i = if ins.memory_index() != Register::None { emu.cpu.reg(ins.memory_index()).unwrap_or(0) } else { 0 };
            b.wrapping_add(i.wrapping_mul(u64::from(ins.memory_index_scale()))).wrapping_add(ins.memory_displacement64())
        } else { 0 };
        let in_img = ea >= base && ea < base + u64::from(pe.optional.size_of_image);
        println!("  vip_address={ea:#x} in_image={in_img} opcode_byte={:#04x}", emu.mem.read_uint(ea, 1).unwrap_or(0));
    }

    let s2 = emu.run_until(dispatch, budget);
    println!("to dispatch: stop={:?} rip={:#x} steps={}", s2, emu.cpu.rip, emu.steps());
    if emu.cpu.rip == dispatch {
        let h = emu.cpu.reg(hreg).unwrap_or(0);
        let in_img = h >= base && h < base + u64::from(pe.optional.size_of_image);
        println!("  handler {:?}={h:#x} in_image={in_img}", hreg);
    }
}
