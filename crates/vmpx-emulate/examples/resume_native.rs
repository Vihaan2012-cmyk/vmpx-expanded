//! Resume a native pre-CRC snapshot (NSNAP002) in the emulator, past the
//! anti-emulation gate, and lockstep two copies — one where the loader's file is
//! mapped with a byte flipped — to find the CRC branch. The loader checks its own
//! file on disk via ZwOpenFile/ZwCreateSection/NtMapViewOfSection, so we emulate
//! the mapping (and flip a file byte in run B). The first diverging rip is the
//! integrity check's pass/fail branch.
//! usage: resume_native <snap.nsnap> <target.exe> <flip_file_off_hex> [max_steps]
use std::collections::{BTreeMap, HashMap};
use vmpx_emulate::{Cpu, Emulator, Memory, Perm, Stop};

type Regions = Vec<(u64, u8, Vec<u8>)>;

struct Snap { rip: u64, gs_base: u64, regs: [u64; 16], regions: Regions }

fn parse(path: &str) -> Snap {
    let d = std::fs::read(path).expect("read snap");
    assert_eq!(&d[..8], b"NSNAP002", "bad magic");
    let mut o = 8;
    let rd = |d: &[u8], o: usize| u64::from_le_bytes(d[o..o + 8].try_into().unwrap());
    let rip = rd(&d, o); o += 8;
    let gs_base = rd(&d, o); o += 8;
    let mut regs = [0u64; 16];
    for r in &mut regs { *r = rd(&d, o); o += 8; }
    let n = u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize; o += 4;
    let mut regions = Vec::with_capacity(n);
    for _ in 0..n {
        let base = rd(&d, o); o += 8;
        let len = rd(&d, o) as usize; o += 8;
        let perm = d[o]; o += 1;
        regions.push((base, perm, d[o..o + len].to_vec())); o += len;
    }
    Snap { rip, gs_base, regs, regions }
}

fn rd_at(r: &Regions, va: u64, n: usize) -> Option<Vec<u8>> {
    let (b, _, by) = r.iter().find(|(b, _, by)| va >= *b && va + n as u64 <= *b + by.len() as u64)?;
    let o = (va - b) as usize;
    Some(by[o..o + n].to_vec())
}
fn rd32(r: &Regions, va: u64) -> u32 { rd_at(r, va, 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap())) }

fn exports(r: &Regions, inside: u64) -> HashMap<String, u64> {
    let mut m = HashMap::new();
    let mut base = inside & !0xfff;
    let found = loop {
        if rd_at(r, base, 2).as_deref() == Some(b"MZ") { break Some(base); }
        if base < 0x1000 { break None; }
        base -= 0x1000;
    };
    let Some(base) = found else { return m };
    let pe = rd32(r, base + 0x3c) as u64;
    let exp = base + rd32(r, base + pe + 24 + 0x70) as u64;
    if exp == base { return m; }
    let n = rd32(r, exp + 24) as u64;
    let (af, an, ao) = (base + rd32(r, exp + 28) as u64, base + rd32(r, exp + 32) as u64, base + rd32(r, exp + 36) as u64);
    for i in 0..n {
        let nv = base + rd32(r, an + i * 4) as u64;
        let mut name = Vec::new();
        for k in 0..64 { let c = rd_at(r, nv + k, 1).map_or(0, |b| b[0]); if c == 0 { break; } name.push(c); }
        let ord = rd_at(r, ao + i * 2, 2).map_or(0, |b| u16::from_le_bytes(b.try_into().unwrap())) as u64;
        m.insert(String::from_utf8_lossy(&name).into_owned(), base + rd32(r, af + ord * 4) as u64);
    }
    m
}

struct Ctx {
    file: Vec<u8>,
    flip_off: Option<usize>,
    next_alloc: u64,
    next_handle: u64,
    unknown: BTreeMap<String, u64>,
}

fn build(s: &Snap) -> Emulator {
    let mut mem = Memory::new();
    for (base, _p, bytes) in &s.regions {
        let _ = mem.map(*base, bytes.len() as u64, Perm::RWX);
        let _ = mem.poke(*base, bytes);
    }
    let cpu = Cpu { regs: s.regs, rip: s.rip, rflags: 0x202, undef_flags: 0, gs_base: s.gs_base, xmm: [0; 16], mxcsr: 0x1f80 };
    let mut e = Emulator::new(cpu, mem);
    e.resolve_undefined_flags = true;
    e.accelerate_checksums = false;
    e.accelerate_literals = false;
    e
}

fn service_syscall(emu: &mut Emulator, ctx: &mut Ctx) -> bool {
    let rip = emu.cpu.rip;
    if emu.mem.read_uint(rip, 1).unwrap_or(0) != 0x0f || emu.mem.read_uint(rip + 1, 1).unwrap_or(0) != 0x05 {
        return false;
    }
    let num = emu.cpu.regs[0] & 0xffff;
    if num == 0x18 { // NtAllocateVirtualMemory(h,*base,zb,*size,type,prot)
        let (pb, ps) = (emu.cpu.regs[10], emu.cpu.regs[9]);
        let mut want = (emu.mem.read_uint(ps, 8).unwrap_or(0) + 0xfff) & !0xfff;
        if want == 0 { want = 0x1000; }
        let mut base = emu.mem.read_uint(pb, 8).unwrap_or(0) & !0xfff;
        if base == 0 { base = ctx.next_alloc; ctx.next_alloc += (want + 0xffff) & !0xffff; }
        let _ = emu.mem.map(base, want, Perm::RWX);
        let _ = emu.mem.write_uint(pb, 8, base);
        let _ = emu.mem.write_uint(ps, 8, want);
    }
    emu.cpu.regs[0] = 0;
    emu.cpu.rip = rip + 2;
    true
}

fn passthrough(emu: &mut Emulator, fns: &HashMap<u64, u8>, names: &HashMap<u64, String>, ctx: &mut Ctx) {
    let rip = emu.cpu.rip;
    let kind = fns.get(&rip).copied();
    if kind.is_none() {
        *ctx.unknown.entry(names.get(&rip).cloned().unwrap_or_else(|| format!("sub_{rip:#x}"))).or_insert(0) += 1;
    }
    let (rcx, rdx, r8) = (emu.cpu.regs[1], emu.cpu.regs[2], emu.cpu.regs[8]);
    let sp = emu.cpu.regs[4];
    match kind {
        Some(0) => { for i in 0..r8 { let v = emu.mem.read_uint(rdx + i, 1).unwrap_or(0); let _ = emu.mem.write_uint(rcx + i, 1, v); } emu.cpu.regs[0] = rcx; }
        Some(1) => { for i in 0..r8 { let _ = emu.mem.write_uint(rcx + i, 1, rdx & 0xff); } emu.cpu.regs[0] = rcx; }
        Some(2) => { for i in 0..rdx { let _ = emu.mem.write_uint(rcx + i, 1, r8 & 0xff); } }
        Some(3) => { // alloc: size in r8
            let size = (r8.max(1) + 0xf) & !0xf;
            let p = ctx.next_alloc; ctx.next_alloc += (size + 0xfff) & !0xfff;
            let _ = emu.mem.map(p, size, Perm::RWX);
            if rdx & 0x8 != 0 { for i in 0..size { let _ = emu.mem.write_uint(p + i, 1, 0); } }
            emu.cpu.regs[0] = p;
        }
        Some(4) => emu.cpu.regs[0] = 1, // free/close -> TRUE
        Some(5) => {
            // open file/section: *handle=rcx; log the object path (OBJECT_ATTRIBUTES at r8)
            if ctx.flip_off.is_none() {
                let objname = emu.mem.read_uint(r8 + 0x10, 8).unwrap_or(0);
                if objname != 0 {
                    let len = emu.mem.read_uint(objname, 2).unwrap_or(0) as usize;
                    let buf = emu.mem.read_uint(objname + 8, 8).unwrap_or(0);
                    let mut s = String::new();
                    for i in 0..(len / 2).min(260) {
                        let c = emu.mem.read_uint(buf + (i * 2) as u64, 2).unwrap_or(0) as u16;
                        if c == 0 { break; }
                        s.push(char::from_u32(c as u32).unwrap_or('?'));
                    }
                    eprintln!("[open] {s}");
                }
            }
            let _ = emu.mem.write_uint(rcx, 8, ctx.next_handle); ctx.next_handle += 4; emu.cpu.regs[0] = 0;
        }
        Some(7) => { // NtMapViewOfSection: *BaseAddress=r8, *ViewSize=[sp+0x38]
            let fsz = ctx.file.len() as u64;
            let base = ctx.next_alloc; ctx.next_alloc += (fsz + 0xffff) & !0xffff;
            if ctx.flip_off.is_none() { eprintln!("[map] file mapped at {base:#x} size {fsz:#x}"); }
            let _ = emu.mem.map(base, (fsz + 0xfff) & !0xfff, Perm::RWX);
            let _ = emu.mem.poke(base, &ctx.file);
            if let Some(off) = ctx.flip_off {
                let v = emu.mem.read_uint(base + off as u64, 1).unwrap_or(0);
                let _ = emu.mem.write_uint(base + off as u64, 1, v ^ 0xff);
            }
            let _ = emu.mem.write_uint(r8, 8, base);
            if let Ok(vs) = emu.mem.read_uint(sp + 0x38, 8) { let _ = emu.mem.write_uint(vs, 8, fsz); }
            emu.cpu.regs[0] = 0;
        }
        _ => emu.cpu.regs[0] = 0,
    }
    let ret = emu.mem.read_uint(sp, 8).unwrap_or(0);
    emu.cpu.regs[4] = sp + 8;
    emu.cpu.rip = ret;
}

fn step1(emu: &mut Emulator, ctx: &mut Ctx) -> Result<(), Stop> {
    match emu.step() {
        Ok(()) => Ok(()),
        Err(Stop::Unsupported { .. }) if service_syscall(emu, ctx) => Ok(()),
        Err(e) => Err(e),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let snap = parse(&a[0]);
    let file_a = std::fs::read(&a[1]).expect("read fileA");
    // 3rd arg: either a hex flip offset (A==B with one byte flipped) or a second file path.
    let arg2 = &a[2];
    let (file_b, flip): (Vec<u8>, Option<usize>) =
        if std::path::Path::new(arg2).exists() {
            (std::fs::read(arg2).expect("read fileB"), None)
        } else {
            (file_a.clone(), Some(usize::from_str_radix(arg2.trim_start_matches("0x"), 16).unwrap()))
        };
    let file = file_a.clone();
    let max: u64 = a.get(3).map_or(300_000_000, |s| s.parse().unwrap());
    println!("rip={:#x} regions={} fileA={} fileB={} flip={:?}",
        snap.rip, snap.regions.len(), file_a.len(), file_b.len(), flip);

    let mut fns: HashMap<u64, u8> = HashMap::new();
    let mut names: HashMap<u64, String> = HashMap::new();
    for (base, _, bytes) in &snap.regions {
        if bytes.len() >= 2 && &bytes[0..2] == b"MZ" {
            for (name, va) in exports(&snap.regions, *base) {
                names.insert(va, name.clone());
                let k = match name.as_str() {
                    "memcpy" | "memmove" | "RtlCopyMemory" | "RtlMoveMemory" => Some(0u8),
                    "memset" => Some(1),
                    "RtlFillMemory" => Some(2),
                    "RtlAllocateHeap" | "HeapAlloc" | "LocalAlloc" | "GlobalAlloc" | "VirtualAlloc" => Some(3),
                    "RtlFreeHeap" | "HeapFree" | "LocalFree" | "GlobalFree" | "CloseHandle" | "NtClose" | "ZwClose" => Some(4),
                    "NtOpenFile" | "ZwOpenFile" | "NtCreateSection" | "ZwCreateSection" => Some(5),
                    "NtMapViewOfSection" | "ZwMapViewOfSection" => Some(7),
                    _ => None,
                };
                if let Some(k) = k { fns.insert(va, k); }
            }
        }
    }
    println!("mapped {} known system fns", fns.len());

    let mut ea = build(&snap);
    let mut eb = build(&snap);
    let _ = file;
    let mut ca = Ctx { file: file_a, flip_off: None, next_alloc: 0x6000_0000_0000, next_handle: 0x1000, unknown: BTreeMap::new() };
    let mut cb = Ctx { file: file_b, flip_off: flip, next_alloc: 0x6000_0000_0000, next_handle: 0x1000, unknown: BTreeMap::new() };
    const SYSTEM_LO: u64 = 0x7ff0_0000_0000;
    let mut diverged = false;
    let mut prev = ea.cpu.rip;
    let find_acc = std::env::var_os("FIND_ACC").is_some();
    let rn = ["rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"];
    let trace = std::env::var_os("TRACE_CSUM").is_some();
    let mut byte_hits = 0u64;
    // (tag: 0=image-rva 1=file-off, offset, step-at-read) -- step enables cheap
    // K-run checkpoint detection (one flip per slice).
    let mut csum_order: Vec<(u8, u32, u64)> = Vec::new();
    for step in 0..max {
        // Trace the checksum loop: log file-read ptr + VM state at consecutive byte reads.
        if trace && ea.cpu.rip == 0x140170a56 {
            byte_hits += 1;
            let rp = ea.cpu.regs[7];
            const FBASE: u64 = 0x6000_0000_0000;
            const IBASE: u64 = 0x1_4000_0000;
            let fsz = ca.file.len() as u64;
            if rp >= FBASE && rp < FBASE + fsz {
                csum_order.push((1, (rp - FBASE) as u32, step as u64));
            } else if rp >= IBASE && rp < IBASE + 0x266000 {
                csum_order.push((0, (rp - IBASE) as u32, step as u64));
            }
        }
        // First divergence in ANY register = the checksum accumulator (FIND_ACC only;
        // forge validation wants the control-flow rip split, not the accumulator).
        if find_acc && let Some(i) = (0..16).find(|&i| ea.cpu.regs[i] != eb.cpu.regs[i]) {
            println!("FIRST REG DIVERGENCE at step {step}: {} A={:#x} B={:#x} (rip={:#x})",
                rn[i], ea.cpu.regs[i], eb.cpu.regs[i], ea.cpu.rip);
            use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, NasmFormatter};
            let s0 = ea.cpu.rip.saturating_sub(24);
            if let Some(code) = rd_at(&snap.regions, s0, 56) {
                let mut dec = Decoder::with_ip(64, &code, s0, DecoderOptions::NONE);
                let mut f = NasmFormatter::new(); let mut ins = Instruction::default();
                while dec.can_decode() {
                    dec.decode_out(&mut ins); let mut t = String::new(); f.format(&ins, &mut t);
                    println!("    {:#x}  {t}{}", ins.ip(), if ins.ip() == ea.cpu.rip { "  <<< here" } else { "" });
                    if ins.ip() >= ea.cpu.rip { break; }
                }
            }
            break;
        }
        let (ra, rb) = (ea.cpu.rip, eb.cpu.rip);
        if ra != rb {
            println!("DIVERGED at step {step}: A(orig file)->{ra:#x}  B(flipped file)->{rb:#x}");
            println!("  branch instruction (last shared rip) = {prev:#x}");
            // disassemble the branch + a window before it
            use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, NasmFormatter};
            let start = prev.saturating_sub(16);
            if let Some(code) = rd_at(&snap.regions, start, 48) {
                let mut dec = Decoder::with_ip(64, &code, start, DecoderOptions::NONE);
                let mut f = NasmFormatter::new();
                let mut ins = Instruction::default();
                while dec.can_decode() {
                    dec.decode_out(&mut ins);
                    let mut s = String::new();
                    f.format(&ins, &mut s);
                    let mark = if ins.ip() == prev { "  <<< BRANCH" } else { "" };
                    println!("    {:#x}  {s}{mark}", ins.ip());
                    if ins.ip() >= prev + 4 { break; }
                }
            }
            let rn = ["rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"];
            println!("  registers at divergence (A=orig, B=flipped), diffs marked:");
            for i in 0..16 {
                let (va, vb) = (ea.cpu.regs[i], eb.cpu.regs[i]);
                println!("    {:<4} A={:#018x}  B={:#018x}{}", rn[i], va, vb, if va != vb { "  <<< DIFF" } else { "" });
            }
            // VM stack top (rbp points into it) for A and B
            println!("  VM stack top [rbp..rbp+0x20]:");
            for k in 0..4u64 {
                let a = ea.mem.read_uint(ea.cpu.regs[5] + k * 8, 8).unwrap_or(0);
                let b = eb.mem.read_uint(eb.cpu.regs[5] + k * 8, 8).unwrap_or(0);
                println!("    +{:#x}  A={:#018x}  B={:#018x}{}", k * 8, a, b, if a != b { "  <<< DIFF" } else { "" });
            }
            diverged = true;
            break;
        }
        prev = ra;
        if ra >= SYSTEM_LO {
            passthrough(&mut ea, &fns, &names, &mut ca);
            passthrough(&mut eb, &fns, &names, &mut cb);
            continue;
        }
        match (step1(&mut ea, &mut ca), step1(&mut eb, &mut cb)) {
            (Ok(()), Ok(())) => {}
            (xa, xb) => { println!("STOP step {step} rip={ra:#x}: A={xa:?} B={xb:?} rcx={:#x} rax={:#x}", ea.cpu.regs[1], ea.cpu.regs[0]); break; }
        }
    }
    if !diverged { println!("no divergence"); }
    if trace && !csum_order.is_empty() {
        // Output directory parameterised via CSUM_OUT (default: the graftcheck dir).
        let dir = std::env::var("CSUM_OUT").unwrap_or_else(|_| r"E:/VMPX/graftcheck".into());
        // csum_order.bin: 5-byte (tag,u32 offset) records -- the forge's Trace format.
        let order: Vec<u8> = csum_order.iter().flat_map(|(t, o, _)| {
            let mut v = vec![*t];
            v.extend_from_slice(&o.to_le_bytes());
            v
        }).collect();
        std::fs::write(format!("{dir}/csum_order.bin"), &order).unwrap();
        // csum_steps.bin: parallel u64 step per read -- enables K-run checkpoint detection.
        let steps: Vec<u8> = csum_order.iter().flat_map(|(_, _, s)| s.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/csum_steps.bin"), &steps).unwrap();
        let img = csum_order.iter().filter(|(t, ..)| *t == 0).count();
        let fil = csum_order.iter().filter(|(t, ..)| *t == 1).count();
        println!("wrote {} reads to {dir}/csum_order.bin (+csum_steps.bin) ({img} image-rva, {fil} file-off)", csum_order.len());
    }
    println!("-- system fns passed through --");
    for (n, c) in ca.unknown.iter().filter(|(n, _)| !n.starts_with("sub_")) { println!("   {n} x{c}"); }
}
