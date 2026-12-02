//! Independent concrete-replay oracle for the self-VM.
//!
//! Loads the module image, overlays the handler-0 memory snapshot
//! (selfvm_mem.txt) + register seed (selfvm_seed.txt), then single-steps the
//! REAL handlers through the emulator (which is independent of native_lift, the
//! code the symbolic decoder is built on). At every dispatch it prints the
//! ground-truth register file, so a divergence in the symbolic decoder can be
//! pinned to the exact handler/instruction.
//!
//! usage: selfvm_replay <image> <dispatch_va_hex> <seed.txt> <mem.txt> [max_dispatch]

use std::collections::HashSet;
use vmpx_emulate::{
    Access, Cpu, FlowEvent, Hook, HookAction, Interest, LoadOptions, Memory, MemEvent, Perm, load,
};
use vmpx_pe::PeImage;

struct Gt {
    dispatch: u64,
    base: u64,
    n: usize,
    max: usize,
    done: bool,
}
impl Hook for Gt {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, read_all: true, write_all: true, ..Interest::NONE }
    }
    fn on_mem(&mut self, ev: &MemEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if std::env::var("GT_RDALL").is_ok() && ev.access == Access::Read {
            if (0x10_0000_0000u64..0x11_0000_0000).contains(&ev.addr) {
                eprintln!("R rip={:#x} addr={:#x} val={:#x}",
                    cpu.rip.wrapping_sub(self.base), ev.addr, ev.value.unwrap_or(0));
            }
        }
        if std::env::var("GT_WRALL").is_ok() && ev.access == Access::Write {
            if (0x10_0000_0000u64..0x11_0000_0000).contains(&ev.addr) {
                eprintln!("W rip={:#x} addr={:#x} val={:#x}",
                    cpu.rip.wrapping_sub(self.base), ev.addr, ev.value.unwrap_or(0));
            }
        }
        if let Ok(t) = std::env::var("GT_WRAT") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16).ok() == Some(ev.addr)
                && ev.access == Access::Write
            {
                eprintln!("WRAT rip={:#x} val={:#x}", cpu.rip.wrapping_sub(self.base), ev.value.unwrap_or(0));
            }
        }
        if let Ok(t) = std::env::var("GT_WRIP") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()
                == Some(cpu.rip.wrapping_sub(self.base))
                && ev.access == Access::Write
            {
                use iced_x86::Register::*;
                let r = |x| cpu.reg(x).unwrap_or(0);
                eprintln!("WRIP addr={:#x} val={:#x} rsi={:#x} r10={:#x} rdi={:#x}",
                    ev.addr, ev.value.unwrap_or(0), r(RSI), r(R10), r(RDI));
            }
        }
        if let Ok(t) = std::env::var("GT_RDAT") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()
                == Some(cpu.rip.wrapping_sub(self.base))
                && ev.access == Access::Read
            {
                use iced_x86::Register::*;
                let r = |x| cpu.reg(x).unwrap_or(0);
                eprintln!("RDAT rip={:#x} addr={:#x} val={:#x} rbp={:#x} r9={:#x} r11={:#x}",
                    cpu.rip.wrapping_sub(self.base), ev.addr, ev.value.unwrap_or(0),
                    r(RBP), r(R9), r(R11));
            }
        }
        if let Ok(t) = std::env::var("GT_MEM") {
            if t.parse::<usize>() == Ok(self.n) && ev.access == Access::Read {
                use iced_x86::Register::*;
                let r = |x| cpu.reg(x).unwrap_or(0);
                eprintln!("M rip={:#x} addr={:#x} val={:#x} rbp={:#x} rax={:#x} rdi={:#x} r11={:#x} r10={:#x} rdx={:#x}",
                    cpu.rip.wrapping_sub(self.base), ev.addr, ev.value.unwrap_or(0),
                    r(RBP), r(RAX), r(RDI), r(R11), r(R10), r(RDX));
            }
        }
        HookAction::Continue
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if let Ok(t) = std::env::var("GT_FLOW") {
            if t.parse::<usize>() == Ok(self.n) {
                eprintln!("F {:#x} -> {:#x}", ev.from.wrapping_sub(self.base), ev.to.wrapping_sub(self.base));
            }
        }
        // GT_FLOWREGS=lo:hi : at every flow event whose source RVA is in [lo,hi], dump
        // ALL GPRs. Lockstep checkpoint set — compare against the decoder's SYM_FLOWREGS.
        if let Ok(t) = std::env::var("GT_FLOWREGS") {
            if let Some((lo, hi)) = t.split_once(':').and_then(|(a, b)| Some((
                u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()?,
                u64::from_str_radix(b.trim_start_matches("0x"), 16).ok()?))) {
                let f = ev.from.wrapping_sub(self.base);
                if (lo..=hi).contains(&f) {
                    use iced_x86::Register::*;
                    let r = |x| cpu.reg(x).unwrap_or(0);
                    eprintln!("FR {f:#x} rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x}",
                        r(RAX), r(RBX), r(RCX), r(RDX), r(RSI), r(RDI), r(RBP), r(R8), r(R9), r(R10), r(R11));
                }
            }
        }
        if let Ok(t) = std::env::var("GT_REGAT") {
            if u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()
                == Some(ev.from.wrapping_sub(self.base))
            {
                use iced_x86::Register::*;
                let r = |x| cpu.reg(x).unwrap_or(0);
                eprintln!("REGAT {:#x}->{:#x} rax={:#x} rdi={:#x} r8={:#x} r9={:#x} rbx={:#x} rdx={:#x} rcx={:#x} rbp={:#x}",
                    ev.from.wrapping_sub(self.base), ev.to.wrapping_sub(self.base),
                    r(RAX), r(RDI), r(R8), r(R9), r(RBX), r(RDX), r(RCX), r(RBP));
            }
        }
        if ev.from == self.dispatch {
            use iced_x86::Register::*;
            let r = |x| cpu.reg(x).unwrap_or(0);
            // GT_SEEDAT=n1,n2,... : at each listed dispatch index dump a full 16-GPR
            // seed file (GT_SEEDDIR or native_dump/fwdseeds). Lets a single forward run
            // from an early seed capture every downstream block's entry register state.
            if let Ok(t) = std::env::var("GT_SEEDAT") {
                if t.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).any(|x| x == self.n) {
                    let dir = std::env::var("GT_SEEDDIR").unwrap_or_else(|_| "E:/VMPX/native_dump/fwdseeds".into());
                    let _ = std::fs::create_dir_all(&dir);
                    let regs = [("rax",RAX),("rbx",RBX),("rcx",RCX),("rdx",RDX),("rsi",RSI),("rdi",RDI),
                                ("rbp",RBP),("rsp",RSP),("r8",R8),("r9",R9),("r10",R10),("r11",R11),
                                ("r12",R12),("r13",R13),("r14",R14),("r15",R15)];
                    let body: String = regs.iter().map(|(nm,rg)| format!("{nm}={:#x}\n", r(*rg))).collect();
                    let _ = std::fs::write(format!("{dir}/seed_{}.txt", self.n), body);
                    eprintln!("SEEDAT dumped seed_{}.txt (h={:#x})", self.n, ev.to.wrapping_sub(self.base));
                }
            }
            // GT_DUMPMEM_AT=n1,n2,... : dump FULL VM memory (stack + TEB + work buffers)
            // at each listed dispatch -> GT_SEEDDIR/fullmem_<n>.txt. Lossless per-block
            // entry memory for a byte-exact decode (vs a stack-only reconstruction).
            if let Ok(t) = std::env::var("GT_DUMPMEM_AT") {
                if t.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).any(|x| x == self.n) {
                    let dir = std::env::var("GT_SEEDDIR").unwrap_or_else(|_| "E:/VMPX/native_dump/fwdseeds".into());
                    let _ = std::fs::create_dir_all(&dir);
                    let mut blob = String::new();
                    for (page, _perm, bytes) in _m.pages() {
                        let in_range = (0x10_0000_0000u64..0x11_0000_0000).contains(&page)
                            || (0x30_0000_0000u64..0x30_0100_0000).contains(&page)
                            || (0x50_0000_0000u64..0x90_0000_0000).contains(&page);
                        if in_range {
                            for off in (0..bytes.len()).step_by(8) {
                                if off + 8 <= bytes.len() {
                                    let v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                                    if v != 0 { blob.push_str(&format!("{:x}={:x}\n", page + off as u64, v)); }
                                }
                            }
                        }
                    }
                    let _ = std::fs::write(format!("{dir}/fullmem_{}.txt", self.n), &blob);
                    eprintln!("DUMPMEM_AT {} wrote {} bytes", self.n, blob.len());
                }
            }
            println!(
                "GT[{}] h={:#x} vip={:#x} vsp={:#x} | rbp={:#x} rsp={:#x} rcx={:#x} r8={:#x} rdx={:#x} rax={:#x} rdi={:#x} rbx={:#x} r10={:#x} r11={:#x}",
                self.n, ev.to.wrapping_sub(self.base), r(RSI), r(R9),
                r(RBP), r(RSP), r(RCX), r(R8), r(RDX), r(RAX), r(RDI), r(RBX), r(R10), r(R11),
            );
            self.n += 1;
            if self.n >= self.max {
                self.done = true;
                return HookAction::Stop;
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch");
    let seed_txt = std::fs::read_to_string(&a[3]).expect("seed");
    let mem_txt = std::fs::read_to_string(&a[4]).expect("mem");
    let max: usize = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(10);
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

    let mut img = load(&pe, &LoadOptions::default()).expect("load");
    // seed registers.
    let mut regs: Vec<(iced_x86::Register, u64)> = Vec::new();
    fn name(n: &str) -> Option<iced_x86::Register> {
        use iced_x86::Register as R;
        match n {
            "rax" => Some(R::RAX), "rbx" => Some(R::RBX), "rcx" => Some(R::RCX),
            "rdx" => Some(R::RDX), "rsi" => Some(R::RSI), "rdi" => Some(R::RDI),
            "rbp" => Some(R::RBP), "rsp" => Some(R::RSP), "r8" => Some(R::R8),
            "r9" => Some(R::R9), "r10" => Some(R::R10), "r11" => Some(R::R11),
            "r12" => Some(R::R12), "r13" => Some(R::R13), "r14" => Some(R::R14),
            "r15" => Some(R::R15), _ => Option::None,
        }
    }
    let mut rip = 0u64;
    for line in seed_txt.lines() {
        let Some((n, v)) = line.trim().split_once('=') else { continue };
        let Ok(val) = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16) else { continue };
        if n.trim() == "rbx" { rip = val; }
        if let Some(r) = name(n.trim()) { regs.push((r, val)); }
    }

    // prepare an Emulator rooted at the first handler body (rbx at dispatch 0).
    let mut emu = img.prepare(rip, &[]).expect("prepare");
    // overlay the handler-0 memory snapshot.
    let mut mapped: HashSet<u64> = HashSet::new();
    let mut wrote = 0u64;
    for line in mem_txt.lines() {
        let Some((ad, vl)) = line.trim().split_once('=') else { continue };
        let (Ok(ad), Ok(vl)) = (
            u64::from_str_radix(ad.trim().trim_start_matches("0x"), 16),
            u64::from_str_radix(vl.trim().trim_start_matches("0x"), 16),
        ) else { continue };
        let page = ad & !0xfffu64;
        if mapped.insert(page) {
            let _ = emu.mem.map(page, 0x1000, Perm::RW);
        }
        // the qword may straddle into the next page.
        if ad & 0xfff == 0xff8 {
            let np = (ad + 8) & !0xfffu64;
            if mapped.insert(np) { let _ = emu.mem.map(np, 0x1000, Perm::RW); }
        }
        if emu.mem.write_uint(ad, 8, vl).is_ok() { wrote += 1; }
    }
    eprintln!("overlaid {wrote} qwords, {} pages", mapped.len());

    // apply the register seed (after prepare, which set its own rsp/rip).
    for (r, v) in &regs {
        emu.cpu.set_reg(*r, *v);
    }
    // Pre-map VM work-buffer scratch regions as RW zero: a mid-flow seed only maps
    // pages seen in the dump, so write-before-read scratch (e.g. the 0x5000000000 work
    // buffer VMProtect materializes) would fault. These are zero-initialized scratch,
    // so zero-fill is sound and matches the symbolic decoder. Regions = r14 (when set)
    // plus GT_MAPAT (semicolon list of base:span hex); default span 0x200000.
    {
        let dspan = 0x40_0000u64;
        // Known VM work-buffer bases (VirtualAlloc'd scratch the mid-flow seed doesn't map).
        let mut regions: Vec<(u64, u64)> = vec![
            (0x5000000000, dspan), (0x6000000000, dspan),
            (0x7000000000, dspan), (0x8000000000, dspan),
        ];
        if let Some((_, r14)) = regs.iter().find(|(r, _)| name("r14") == Some(*r)) {
            if *r14 != 0 { regions.push((*r14, dspan)); }
        }
        if let Ok(spec) = std::env::var("GT_MAPAT") {
            for e in spec.split(';') {
                let (b, s) = e.split_once(':').unwrap_or((e, "0x200000"));
                if let (Ok(b), Ok(s)) = (
                    u64::from_str_radix(b.trim().trim_start_matches("0x"), 16),
                    u64::from_str_radix(s.trim().trim_start_matches("0x"), 16),
                ) { regions.push((b, s)); }
            }
        }
        for (rb, span) in regions {
            let base = rb & !0xfffu64;
            let (mut n, mut p) = (0u64, base);
            while p < base + span {
                // RWX: the VM writes JIT code into these work buffers and executes it
                // (the self-modifying tail), so they must be executable to run to the end.
                if mapped.insert(p) && emu.mem.map(p, 0x1000, Perm::RWX).is_ok() { n += 1; }
                p += 0x1000;
            }
            if n > 0 { eprintln!("pre-mapped scratch [{base:#x}..{:#x}] {n} pages", base + span); }
        }
    }
    emu.cpu.rip = rip;
    emu.resolve_undefined_flags = true;
    emu.record_trace = false;

    // INTERP_DUMPMEM: at handler-0 entry (before running), dump EVERY byte of the
    // VM-stack/scratch pages -- INCLUDING ZEROS, which selfvm_mem.txt skipped. A
    // mapped-but-absent snapshot byte was genuinely 0, so this is the lossless
    // handler-0 memory the symbolic decoder needs (an uncaptured 0 otherwise reads
    // back symbolic and collapses a compensated address).
    if std::env::var("INTERP_DUMPMEM").is_ok() {
        let mut blob = String::new();
        let mut npages = 0u64;
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for (page, _perm, bytes) in emu.mem.pages() {
            npages += 1;
            lo = lo.min(page);
            hi = hi.max(page + bytes.len() as u64);
            // VM-stack (0x10..), TEB (0x30..), work buffers (0x50..0x90), AND — when
            // INTERP_DUMPALL is set — every data page (captures the IAT/heap holding
            // loader-resolved import/module addresses, so a captured-run decode is exact).
            let in_vm = (0x10_0000_0000u64..0x11_0000_0000).contains(&page)
                || (0x30_0000_0000u64..0x30_0100_0000).contains(&page)
                || (0x50_0000_0000u64..0x90_0000_0000).contains(&page);
            if in_vm || std::env::var("INTERP_DUMPALL").is_ok() {
                for off in (0..bytes.len()).step_by(8) {
                    if off + 8 <= bytes.len() {
                        let v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                        if v != 0 { blob.push_str(&format!("{:x}={:x}\n", page + off as u64, v)); }
                    }
                }
            }
        }
        std::fs::write("E:\\VMPX\\native_dump\\selfvm_densemem.txt", &blob).ok();
        eprintln!("DUMPMEM wrote {} bytes; pages={npages} lo={lo:#x} hi={hi:#x}", blob.len());
        return;
    }

    emu.hook = Some(Box::new(Gt { dispatch, base, n: 0, max, done: false }));

    let stop = emu.run(80_000_000);
    eprintln!("stop={stop:?} steps={}", emu.steps());
    let _ = Access::Read;
}
