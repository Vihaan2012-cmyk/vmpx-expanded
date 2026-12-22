//! Emulate a DLL's entry just far enough to reach a target VA, then print the
//! register state there (notably r9, the loader-provided value the cold static
//! engine cannot derive). Loads the image, prepares the entry as
//! `DllMain(hinst, DLL_PROCESS_ATTACH, lpReserved)`, runs to `<stop_va>`, and
//! exits -- no OEP, no lifecycle, "just enough time" to observe the state.
//!
//! Usage: capture_regs <file> <stop_va_hex> [budget] [r9_hex]

use vmpx_emulate::{Access, Cpu, Hook, HookAction, Interest, LoadOptions, MemEvent, Memory, load};
use vmpx_pe::PeImage;

/// Reports every write whose span covers `addr`, with the writing rip and value.
struct WriteWatch {
    addr: u64,
    stop_va: u64,
    hits: u32,
}
impl Hook for WriteWatch {
    fn interest(&self) -> Interest {
        Interest { write_all: true, ..Interest::NONE }
    }
    fn on_mem(&mut self, ev: &MemEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        if ev.access == Access::Write
            && self.addr >= ev.addr
            && self.addr < ev.addr + u64::from(ev.size)
        {
            println!(
                "  WRITE [{:#x}+{}] val={:?} @ rip {:#x}",
                ev.addr, ev.size, ev.value.map(|v| format!("{v:#x}")), cpu.rip
            );
            self.hits += 1;
        }
        if cpu.rip == self.stop_va {
            return HookAction::Stop;
        }
        HookAction::Continue
    }
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: capture_regs <file> <stop_va_hex> [budget] [r9_hex]");
        std::process::exit(2);
    }
    let file = std::fs::read(&args[1]).expect("read file");
    let stop_va = hex(&args[2]);
    let budget: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50_000_000);
    let r9: u64 = args.get(4).map_or(0, |s| hex(s));

    let pe = PeImage::parse(&file).expect("parse PE");
    let mut loaded = load(&pe, &LoadOptions::default()).expect("load");
    let base = loaded.image_base;
    let entry = loaded.entry.expect("image declares no entry point");
    println!("image_base={base:#x} entry={entry:#x} stop={stop_va:#x}");

    // DllMain(hinstDLL = base, fdwReason = DLL_PROCESS_ATTACH, lpReserved), r9 is
    // the loader Context (defaults 0; overridable to probe).
    let mut emu = loaded.prepare(entry, &[base, 1, 0, r9]).expect("prepare");
    // Power through VMProtect's flag-soup (it reads architecturally-undefined
    // flags that are actually defined by prior ops) instead of bailing.
    emu.resolve_undefined_flags = true;
    // VMPX_EMU_TRACK=<regidx>: print that register each time it changes (to diff
    // its delta sequence against the static engine).
    if let Ok(w) = std::env::var("VMPX_EMU_TRACK") {
        let ri: usize = w.parse().unwrap_or(14);
        let mut prev = u64::MAX;
        for _ in 0..budget {
            if emu.cpu.regs[ri] != prev {
                println!("  r{ri}={:#x} @ {:#x}", emu.cpu.regs[ri], emu.cpu.rip);
                prev = emu.cpu.regs[ri];
            }
            if emu.step().is_err() || emu.cpu.rip == stop_va {
                break;
            }
        }
        return;
    }
    // VMPX_EMU_TRACE=N: single-step and print the first N executed rips (to diff
    // against the static engine's trace).
    if let Ok(n) = std::env::var("VMPX_EMU_TRACE") {
        let n: u64 = n.parse().unwrap_or(200);
        for _ in 0..n {
            // Print rip and rbx (the VM VIP) at each dispatch-loop head visit.
            if emu.cpu.rip == stop_va {
                println!("  {:#x} rbx={:#x} rsi={:#x} rbp={:#x}", emu.cpu.rip, emu.cpu.regs[3], emu.cpu.regs[6], emu.cpu.regs[5]);
            }
            if emu.step().is_err() {
                break;
            }
        }
        return;
    }
    // VMPX_EMU_FINDWRITE=<addr>: attach a hook that reports every write covering
    // that address (and its writing rip) up to the stop VA.
    if let Ok(a) = std::env::var("VMPX_EMU_FINDWRITE") {
        let addr = hex(&a);
        emu.hook = Some(Box::new(WriteWatch { addr, stop_va, hits: 0 }));
        let stop = emu.run(budget);
        println!("findwrite {addr:#x}: stop={stop:?} steps={} rip={:#x}", emu.steps(), emu.cpu.rip);
        return;
    }
    // VMPX_EMU_DUMPREGS=1: dump rip + all 16 GPRs each step, to diff against GE.
    if std::env::var("VMPX_EMU_DUMPREGS").is_ok() {
        for _ in 0..budget {
            if emu.cpu.rip == stop_va {
                break;
            }
            let mut s = format!("{:x}", emu.cpu.rip);
            for r in &emu.cpu.regs {
                s.push_str(&format!(" {r:x}"));
            }
            // flags [Cf,Pf,Af,Zf,Sf,Of]: x86 rflags bits 0,2,4,6,7,11
            let fl = emu.cpu.rflags;
            let bits = [0u32, 2, 4, 6, 7, 11];
            s.push_str(" F:");
            for b in bits {
                s.push(if (fl >> b) & 1 != 0 { '1' } else { '0' });
            }
            println!("{s}");
            if emu.step().is_err() {
                break;
            }
        }
        return;
    }
    let stop = emu.run_until(stop_va, budget);

    // VMPX_EMU_MEM=<addr>[,<addr>...]: after the stop, dump qwords at these addrs.
    if let Ok(list) = std::env::var("VMPX_EMU_MEM") {
        for a in list.split(',') {
            let addr = hex(a);
            match emu.mem.read_uint(addr, 8) {
                Ok(v) => println!("  mem[{addr:#x}] = {v:#x}"),
                Err(e) => println!("  mem[{addr:#x}] = <fault {e:?}>"),
            }
        }
    }

    let names = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    println!("stop={stop:?} steps={} rip={:#x}", emu.steps(), emu.cpu.rip);
    for (i, n) in names.iter().enumerate() {
        println!("  {n:<3} = {:#x}", emu.cpu.regs[i]);
    }
}
