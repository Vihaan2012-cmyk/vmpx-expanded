//! Disassemble a lockstep trace (vmpx_trace.bin: per step rip + 16 GPRs + rflags,
//! all LE u64) against the RVA-mapped image, to locate the integrity compare that
//! steers the verdict. Prints the tail window with each instruction + key regs, and
//! flags cmp/test/sub + conditional branches.
//! usage: cc_tracedis <trace.bin> <rawmem.bin> [tail] [image_base_hex]
use iced_x86::{Decoder, DecoderOptions, Formatter, Mnemonic, NasmFormatter};

const STEP: usize = 18 * 8; // rip + 16 regs + rflags

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let trace = std::fs::read(&a[1]).expect("trace");
    let img = std::fs::read(&a[2]).expect("rawmem");
    let tail: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(500);
    let base = a.get(4).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0x180000000);
    // VMPX_FOCUS=rip_hex: print only ±VMPX_FOCUS_CTX steps around each occurrence.
    let focus = std::env::var("VMPX_FOCUS").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let ctx: usize = std::env::var("VMPX_FOCUS_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(6);

    let n = trace.len() / STEP;
    println!("trace steps={n} tail={tail} base={base:#x} focus={focus:?}");
    let rd = |off: usize| u64::from_le_bytes(trace[off..off + 8].try_into().unwrap());
    let reg = |i: usize, k: usize| rd(i * STEP + 8 + 8 * k);
    let riprd = |i: usize| rd(i * STEP);

    // Determine which step indices to print.
    let mut want: Vec<usize> = Vec::new();
    if let Some(f) = focus {
        for i in 0..n {
            if riprd(i) == f {
                let lo = i.saturating_sub(ctx);
                let hi = (i + ctx + 1).min(n);
                for j in lo..hi {
                    want.push(j);
                }
            }
        }
        want.dedup();
    } else {
        let start = n.saturating_sub(tail);
        want = (start..n).collect();
    }

    let mut fmt = NasmFormatter::new();
    let mut s = String::new();
    let mut last = usize::MAX;
    for &i in &want {
        if last != usize::MAX && i != last + 1 {
            println!("   ----");
        }
        last = i;
        let rip = riprd(i);
        let off = rip.wrapping_sub(base) as usize;
        if off + 16 > img.len() {
            println!("{i:>7} {rip:#x} <oob>");
            continue;
        }
        let mut dec = Decoder::with_ip(64, &img[off..off + 16], rip, DecoderOptions::NONE);
        let insn = dec.decode();
        s.clear();
        fmt.format(&insn, &mut s);
        let m = insn.mnemonic();
        let flag = matches!(
            m,
            Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Xor
        ) || (format!("{m:?}").starts_with('J') && m != Mnemonic::Jmp);
        let mark = if flag { " <==" } else { "" };
        println!(
            "{i:>7} {rip:#x}  {s:<32} rax={:#x} rdx={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r13={:#x} r14={:#x} r15={:#x}{mark}",
            reg(i, 0), reg(i, 2), reg(i, 8), reg(i, 9), reg(i, 10), reg(i, 11), reg(i, 13), reg(i, 14), reg(i, 15)
        );
    }
}
