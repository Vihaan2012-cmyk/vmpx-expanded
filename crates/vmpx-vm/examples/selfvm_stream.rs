//! Semantic stream-decode of the self-VM: from a runtime register seed, statically
//! walk the whole VM instruction stream by EXECUTING each handler's decode code
//! (sound realization of codec recovery for the data-dependent-VIP + self-indexed
//! dispatch). Prints the recovered handler sequence for comparison with the
//! dynamic trace.
//! usage: selfvm_stream <image> <dispatch_va_hex> <seed.txt> [max_handlers]
use iced_x86::Register;
use vmpx_pe::PeImage;
use vmpx_vm::{VmSeed, semantic_stream_decode};

fn reg(name: &str) -> Option<Register> {
    Some(match name {
        "rax" => Register::RAX, "rbx" => Register::RBX, "rcx" => Register::RCX,
        "rdx" => Register::RDX, "rsi" => Register::RSI, "rdi" => Register::RDI,
        "rbp" => Register::RBP, "rsp" => Register::RSP, "r8" => Register::R8,
        "r9" => Register::R9, "r10" => Register::R10, "r11" => Register::R11,
        "r12" => Register::R12, "r13" => Register::R13, "r14" => Register::R14,
        "r15" => Register::R15, _ => return None,
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch va");
    let seed_txt = std::fs::read_to_string(&a[3]).expect("seed");
    let max_handlers: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(120);
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

    let mut regs = Vec::new();
    for line in seed_txt.lines() {
        let line = line.trim();
        let Some((n, v)) = line.split_once('=') else { continue };
        let Some(r) = reg(n.trim()) else { continue };
        let Ok(val) = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16) else { continue };
        regs.push((r, val));
    }
    // optional memory snapshot: lines `addr=qword` (both hex).
    let mut mem = Vec::new();
    if let Ok(txt) = std::fs::read_to_string("E:\\VMPX\\native_dump\\selfvm_mem.txt") {
        for line in txt.lines() {
            if let Some((a, v)) = line.split_once('=') {
                if let (Ok(a), Ok(v)) = (
                    u64::from_str_radix(a.trim().trim_start_matches("0x"), 16),
                    u64::from_str_radix(v.trim().trim_start_matches("0x"), 16),
                ) { mem.push((a, v)); }
            }
        }
    }
    println!("seeded {} memory qwords", mem.len());
    let seed = VmSeed {
        regs,
        mem,
        dispatch_reg: Register::RBX,
        vip_reg: Register::RSI,
        key_reg: Register::R10,
        vsp_reg: Register::R9,
    };

    let steps = semantic_stream_decode(&pe, dispatch, &seed, max_handlers, 2_000_000);
    println!("decoded {} VM instructions (static semantic stream decode)\n", steps.len());
    let mut prev_vsp = steps.first().map_or(0, |s| s.vsp);
    for (i, s) in steps.iter().enumerate() {
        let rva = s.handler.0.wrapping_sub(base);
        let dvsp = s.vsp.wrapping_sub(prev_vsp) as i64;
        prev_vsp = s.vsp;
        println!(
            "  [{i:3}] h={:#09x} vip={:#x} key={:#018x} vsp={:#07x} dvsp={dvsp:+}",
            rva, s.vip, s.key, s.vsp & 0xffffff
        );
    }
}
