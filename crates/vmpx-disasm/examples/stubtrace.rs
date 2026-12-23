//! Faithful computed-ret follower for VMProtect import-protection stubs.
//!
//! Seeds a concrete machine at a call SITE (so the site's return address on the
//! stack is a known constant), then follows the threaded `push computed; ret`
//! dispatch over the static image: it models the common integer/stack ops,
//! tracks a byte-addressed memory (stack + image fallback for constant reads),
//! and evaluates flags for opaque predicates. It FAILS CLOSED -- the moment a
//! control-flow decision or a dispatch target depends on a value it cannot prove
//! concrete, it stops and reports exactly where and why. The terminus is either
//! a concrete resolved target (the import), a segment (gs/fs = PEB) access, or a
//! precise blocked-reason. usage: stubtrace <image> <site_rva_hex> [max_steps] [-v]

use std::collections::BTreeMap;

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind, Register};
use vmpx_pe::{PeImage, Rva};

const STACK_BASE: u64 = 0x7fff_0000_0000;

struct Machine<'a> {
    pe: &'a PeImage<'a>,
    data: &'a [u8],
    base: u64,
    regs: BTreeMap<Register, u64>, // only KNOWN full-reg values; absent = unknown
    mem: BTreeMap<u64, u8>,        // written bytes (stack + overwrites)
    zf: Option<bool>,
    cf: Option<bool>,
    sf: Option<bool>,
    of: Option<bool>,
    verbose: bool,
    // Probe mode: treat a store to an unknown (symbolic) address as a dead/decoy
    // write and continue, instead of failing closed. UNSOUND -- only to test
    // whether the obfuscation's computed-address writes are load-bearing.
    skip_unknown_stores: bool,
}

enum Stop {
    Resolved(u64),
    Segment(Register, u64),
    Blocked(String),
    Budget,
}

impl<'a> Machine<'a> {
    fn image_byte(&self, va: u64) -> Option<u8> {
        let rva = u32::try_from(va.checked_sub(self.base)?).ok()?;
        let s = self.pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
        let off = u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0));
        self.data.get(usize::try_from(off).ok()?).copied()
    }
    fn read(&self, addr: u64, n: usize) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..n {
            let b = self.mem.get(&(addr + i as u64)).copied().or_else(|| self.image_byte(addr + i as u64))?;
            v |= u64::from(b) << (8 * i);
        }
        Some(v)
    }
    fn write(&mut self, addr: u64, n: usize, val: u64) {
        for i in 0..n {
            self.mem.insert(addr + i as u64, u8::try_from((val >> (8 * i)) & 0xff).unwrap());
        }
    }
    // Marks bytes unknown: a stack slot absent from `mem` reads as unknown (image
    // fallback fails for the high stack base), so we drop any stale known bytes.
    fn invalidate(&mut self, addr: u64, n: usize) {
        for i in 0..n { self.mem.remove(&(addr + i as u64)); }
    }
    fn unknown_flags(&mut self) { self.zf = None; self.cf = None; self.sf = None; self.of = None; }
    fn full(r: Register) -> Register { if r == Register::None { Register::None } else { r.full_register() } }
    fn get(&self, r: Register) -> Option<u64> {
        if r == Register::None { return Some(0); }
        let fr = Self::full(r);
        let v = self.regs.get(&fr).copied()?;
        Some(match r.size() { 1 => v & 0xff, 2 => v & 0xffff, 4 => v & 0xffff_ffff, _ => v })
    }
    fn set(&mut self, r: Register, val: u64) {
        let fr = Self::full(r);
        let masked = match r.size() { 4 => val & 0xffff_ffff, _ => val }; // 32-bit writes zero-extend
        self.regs.insert(fr, masked);
    }
    // Effective address of a memory operand, if concrete.
    fn addr(&self, ins: &Instruction) -> Option<u64> {
        if ins.is_ip_rel_memory_operand() { return Some(ins.ip_rel_memory_address()); }
        let base = self.get(ins.memory_base())?;
        let index = if ins.memory_index() == Register::None { 0 } else {
            self.get(ins.memory_index())?.wrapping_mul(u64::from(ins.memory_index_scale()))
        };
        Some(base.wrapping_add(index).wrapping_add(ins.memory_displacement64()))
    }
    fn op_val(&self, ins: &Instruction, i: u32) -> Option<u64> {
        match ins.op_kind(i) {
            OpKind::Register => self.get(ins.op_register(i)),
            OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate64
            | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => Some(ins.immediate(i)),
            OpKind::Memory => {
                if ins.memory_segment() == Register::GS || ins.memory_segment() == Register::FS { return None; }
                self.read(self.addr(ins)?, ins.memory_size().size().max(1))
            }
            _ => None,
        }
    }
    fn set_flags_add(&mut self, a: u64, b: u64, r: u64, bits: u32) {
        let m = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        self.zf = Some(r & m == 0);
        self.sf = Some((r >> (bits - 1)) & 1 == 1);
        self.cf = Some((a & m).checked_add(b & m).map_or(true, |s| s > m));
        let sa = (a >> (bits - 1)) & 1; let sb = (b >> (bits - 1)) & 1; let sr = (r >> (bits - 1)) & 1;
        self.of = Some(sa == sb && sa != sr);
    }
    fn set_flags_sub(&mut self, a: u64, b: u64, bits: u32) {
        let m = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let r = a.wrapping_sub(b) & m;
        self.zf = Some(r == 0);
        self.sf = Some((r >> (bits - 1)) & 1 == 1);
        self.cf = Some((a & m) < (b & m));
        let sa = (a >> (bits - 1)) & 1; let sb = (b >> (bits - 1)) & 1; let sr = (r >> (bits - 1)) & 1;
        self.of = Some(sa != sb && sa != sr);
    }
    fn set_flags_logic(&mut self, r: u64, bits: u32) {
        let m = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        self.zf = Some(r & m == 0);
        self.sf = Some((r >> (bits - 1)) & 1 == 1);
        self.cf = Some(false); self.of = Some(false);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 { eprintln!("usage: stubtrace <image> <site_rva_hex> [max_steps] [-v]"); std::process::exit(2); }
    let site = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("rva");
    let max_steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5000);
    let verbose = args.iter().any(|a| a == "-v");
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let base = pe.optional.image_base.0;

    let mut m = Machine { pe: &pe, data: &data, base, regs: BTreeMap::new(), mem: BTreeMap::new(),
        zf: None, cf: None, sf: None, of: None, verbose,
        skip_unknown_stores: args.iter().any(|a| a == "-k") };
    m.set(Register::RSP, STACK_BASE);
    // The real-caller return slot sits above; mark a sentinel so a return THERE is "exit to caller".
    let caller_ret = 0xCA11_0000_0000u64;
    m.write(STACK_BASE, 8, caller_ret);
    let mut rip = base + u64::from(site);

    let fetch = |rva: u32| -> Option<Vec<u8>> {
        let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
        let off = u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0));
        let off = usize::try_from(off).ok()?;
        Some(data.get(off..(off + 16).min(data.len()))?.to_vec())
    };

    let mut calls = 0usize;
    let stop = (|| {
        for step in 0..max_steps {
            let rva = match u32::try_from(rip.wrapping_sub(base)) { Ok(r) => r, Err(_) => return Stop::Resolved(rip) };
            if rip == caller_ret { return Stop::Blocked("returned to the caller (no import dispatch seen)".into()); }
            let Some(bytes) = fetch(rva) else { return Stop::Resolved(rip) };
            let mut dec = Decoder::with_ip(64, &bytes, rip, DecoderOptions::NONE);
            let ins = dec.decode();
            if ins.is_invalid() { return Stop::Blocked(format!("invalid instruction at {rva:#x}")); }
            if m.verbose { eprintln!("{rva:#010x} {:?} (calls={calls})", ins.code()); }
            let next = rip + ins.len() as u64;
            // target section check: if we leave the stub/.;CG region into a normal
            // executable section, that's the resolved import target.
            match ins.flow_control() {
                FlowControl::Call if ins.op0_kind() == OpKind::NearBranch64 => {
                    m.set(Register::RSP, m.get(Register::RSP).unwrap() - 8);
                    let rsp = m.get(Register::RSP).unwrap();
                    m.write(rsp, 8, next);
                    calls += 1;
                    rip = ins.near_branch_target();
                    continue;
                }
                FlowControl::Return => {
                    let rsp = m.get(Register::RSP).unwrap();
                    let Some(target) = m.read(rsp, 8) else { return Stop::Blocked(format!("ret target unknown at {rva:#x}")); };
                    let pop = if ins.code() == Code::Retnq_imm16 { 8 + ins.immediate16() as u64 } else { 8 };
                    m.set(Register::RSP, rsp + pop);
                    rip = target;
                    continue;
                }
                FlowControl::UnconditionalBranch if ins.op0_kind() == OpKind::NearBranch64 => {
                    rip = ins.near_branch_target(); continue;
                }
                FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                    // jmp/call reg or [mem]
                    if ins.op0_kind() == OpKind::Register {
                        let Some(t) = m.get(ins.op_register(0)) else { return Stop::Blocked(format!("indirect branch via unknown {:?} at {rva:#x}", ins.op_register(0))); };
                        rip = t; continue;
                    }
                    if ins.op0_kind() == OpKind::Memory {
                        if ins.memory_segment() == Register::GS || ins.memory_segment() == Register::FS {
                            return Stop::Segment(ins.memory_segment(), ins.memory_displacement64());
                        }
                        let Some(a) = m.addr(&ins) else { return Stop::Blocked(format!("indirect branch via unknown address at {rva:#x}")); };
                        let Some(t) = m.read(a, 8) else { return Stop::Blocked(format!("indirect branch target [{a:#x}] unknown at {rva:#x}")); };
                        rip = t; continue;
                    }
                    return Stop::Blocked(format!("indirect branch at {rva:#x}"));
                }
                FlowControl::ConditionalBranch => {
                    let taken = cond_taken(&m, ins.code());
                    match taken {
                        Some(true) => { rip = ins.near_branch_target(); continue; }
                        Some(false) => { rip = next; continue; }
                        None => return Stop::Blocked(format!("conditional branch on unknown flags ({:?}) at {rva:#x}", ins.code())),
                    }
                }
                _ => {}
            }
            // Non-control: a GS/FS memory operand anywhere is a PEB/TEB access.
            for i in 0..ins.op_count() {
                if ins.op_kind(i) == OpKind::Memory && (ins.memory_segment() == Register::GS || ins.memory_segment() == Register::FS) {
                    return Stop::Segment(ins.memory_segment(), ins.memory_displacement64());
                }
            }
            if let Err(why) = exec_data(&mut m, &ins) { return Stop::Blocked(format!("{why} at {rva:#x}")); }
            rip = next;
        }
        Stop::Budget
    })();

    println!("site {site:#x}: steps up to {max_steps}, {calls} calls followed");
    match stop {
        Stop::Resolved(t) => {
            let rva = t.wrapping_sub(base);
            let sect = u32::try_from(rva).ok().and_then(|r| pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(r))));
            println!("RESOLVED dispatch target = {t:#x} (rva {rva:#x}){}", sect.map_or(" [outside image]".into(), |s| format!(" in section {}", s.name.as_str())));
        }
        Stop::Segment(seg, disp) => println!("REACHES {seg:?}:[{disp:#x}] -- PEB/TEB walk (environment-dependent resolution)"),
        Stop::Blocked(why) => println!("BLOCKED: {why}"),
        Stop::Budget => println!("BUDGET exhausted ({max_steps} steps) -- chain longer than budget"),
    }
}

fn cond_taken(m: &Machine, code: Code) -> Option<bool> {
    use Code::*;
    Some(match code {
        Je_rel8_64 | Je_rel32_64 => m.zf?,
        Jne_rel8_64 | Jne_rel32_64 => !m.zf?,
        Jb_rel8_64 | Jb_rel32_64 => m.cf?,
        Jae_rel8_64 | Jae_rel32_64 => !m.cf?,
        Jbe_rel8_64 | Jbe_rel32_64 => m.cf? || m.zf?,
        Ja_rel8_64 | Ja_rel32_64 => !m.cf? && !m.zf?,
        Js_rel8_64 | Js_rel32_64 => m.sf?,
        Jns_rel8_64 | Jns_rel32_64 => !m.sf?,
        Jl_rel8_64 | Jl_rel32_64 => m.sf? != m.of?,
        Jge_rel8_64 | Jge_rel32_64 => m.sf? == m.of?,
        Jle_rel8_64 | Jle_rel32_64 => m.zf? || (m.sf? != m.of?),
        Jg_rel8_64 | Jg_rel32_64 => !m.zf? && (m.sf? == m.of?),
        _ => return None,
    })
}

fn opt2(a: Option<u64>, b: Option<u64>, f: impl Fn(u64, u64) -> u64) -> Option<u64> {
    match (a, b) { (Some(x), Some(y)) => Some(f(x, y)), _ => None }
}

// Stores an Option into op0: Some writes the concrete value, None invalidates
// the destination (so it reads back as unknown). A store to an unknown ADDRESS
// fails closed -- we cannot know which tracked slot it would corrupt.
fn put0(m: &mut Machine, ins: &Instruction, v: Option<u64>) -> Result<(), String> {
    match ins.op0_kind() {
        OpKind::Register => match v {
            Some(x) => m.set(ins.op_register(0), x),
            None => { m.regs.remove(&Machine::full(ins.op_register(0))); }
        },
        OpKind::Memory => {
            if ins.memory_segment() == Register::GS || ins.memory_segment() == Register::FS { return Err("segment store".into()); }
            let a = match m.addr(ins) {
                Some(a) => a,
                None if m.skip_unknown_stores => return Ok(()),
                None => {
                    let b = ins.memory_base(); let i = ins.memory_index();
                    let st = |r: Register| if r == Register::None { "none".to_string() } else { format!("{:?}={}", r, m.get(r).map_or("UNKNOWN".to_string(), |v| format!("{v:#x}"))) };
                    return Err(format!("store to unknown address (base {}, index {})", st(b), st(i)));
                }
            };
            let n = ins.memory_size().size().max(1);
            match v { Some(x) => m.write(a, n, x), None => m.invalidate(a, n) }
        }
        _ => return Err("odd op0".into()),
    }
    Ok(())
}

fn mask(bits: u32) -> u64 { if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 } }
fn rotl(x: u64, n: u32, bits: u32) -> u64 { if n == 0 { return x & mask(bits); } ((x << n) | (x >> (bits - n))) & mask(bits) }
fn rotr(x: u64, n: u32, bits: u32) -> u64 { if n == 0 { return x & mask(bits); } ((x >> n) | (x << (bits - n))) & mask(bits) }

fn setcc_cond(m: &Machine, code: Code) -> Option<bool> {
    use Code::*;
    Some(match code {
        Sete_rm8 => m.zf?, Setne_rm8 => !m.zf?,
        Setb_rm8 => m.cf?, Setae_rm8 => !m.cf?,
        Setbe_rm8 => m.cf? || m.zf?, Seta_rm8 => !m.cf? && !m.zf?,
        Sets_rm8 => m.sf?, Setns_rm8 => !m.sf?,
        Setl_rm8 => m.sf? != m.of?, Setge_rm8 => m.sf? == m.of?,
        Setle_rm8 => m.zf? || (m.sf? != m.of?), Setg_rm8 => !m.zf? && (m.sf? == m.of?),
        Seto_rm8 => m.of?, Setno_rm8 => !m.of?,
        _ => return None,
    })
}

fn cmovcc_cond(m: &Machine, code: Code) -> Option<bool> {
    use Code::*;
    Some(match code {
        Cmove_r64_rm64 | Cmove_r32_rm32 => m.zf?, Cmovne_r64_rm64 | Cmovne_r32_rm32 => !m.zf?,
        Cmovb_r64_rm64 | Cmovb_r32_rm32 => m.cf?, Cmovae_r64_rm64 | Cmovae_r32_rm32 => !m.cf?,
        Cmovbe_r64_rm64 | Cmovbe_r32_rm32 => m.cf? || m.zf?, Cmova_r64_rm64 | Cmova_r32_rm32 => !m.cf? && !m.zf?,
        Cmovs_r64_rm64 | Cmovs_r32_rm32 => m.sf?, Cmovns_r64_rm64 | Cmovns_r32_rm32 => !m.sf?,
        Cmovl_r64_rm64 | Cmovl_r32_rm32 => m.sf? != m.of?, Cmovge_r64_rm64 | Cmovge_r32_rm32 => m.sf? == m.of?,
        Cmovle_r64_rm64 | Cmovle_r32_rm32 => m.zf? || (m.sf? != m.of?), Cmovg_r64_rm64 | Cmovg_r32_rm32 => !m.zf? && (m.sf? == m.of?),
        _ => return None,
    })
}

// Executes a non-control data instruction. Unknowns PROPAGATE (invalidating
// destinations and flags); only a store to an unknown address or an unmodeled
// opcode stops the trace. Control-flow-on-unknown is handled by the caller.
fn exec_data(m: &mut Machine, ins: &Instruction) -> Result<(), String> {
    use Code::*;
    let code = ins.code();
    match code {
        Nop_rm16 | Nopw | Nopd | Nopq | Nop_rm32 | Nop_rm64 | Int3 => Ok(()),
        Push_r64 | Pushq_imm32 | Pushq_imm8 => {
            let v = if ins.op0_kind() == OpKind::Register { m.get(ins.op_register(0)) } else { Some(ins.immediate(0)) };
            let rsp = m.get(Register::RSP).unwrap() - 8; m.set(Register::RSP, rsp);
            match v { Some(x) => m.write(rsp, 8, x), None => m.invalidate(rsp, 8) } Ok(())
        }
        Pop_r64 => {
            let rsp = m.get(Register::RSP).unwrap();
            let v = m.read(rsp, 8); m.set(Register::RSP, rsp + 8);
            match v { Some(x) => m.set(ins.op_register(0), x), None => { m.regs.remove(&Machine::full(ins.op_register(0))); } } Ok(())
        }
        Pushfq => {
            let v = match (m.zf, m.cf, m.sf, m.of) {
                (Some(z), Some(c), Some(s), Some(o)) =>
                    Some(0x202 | u64::from(c) | (u64::from(z) << 6) | (u64::from(s) << 7) | (u64::from(o) << 11)),
                _ => None,
            };
            let rsp = m.get(Register::RSP).unwrap() - 8; m.set(Register::RSP, rsp);
            match v { Some(x) => m.write(rsp, 8, x), None => m.invalidate(rsp, 8) } Ok(())
        }
        Popfq => {
            let rsp = m.get(Register::RSP).unwrap();
            match m.read(rsp, 8) {
                Some(v) => { m.cf = Some(v & 1 == 1); m.zf = Some((v >> 6) & 1 == 1); m.sf = Some((v >> 7) & 1 == 1); m.of = Some((v >> 11) & 1 == 1); }
                None => m.unknown_flags(),
            }
            m.set(Register::RSP, rsp + 8); Ok(())
        }
        Mov_r64_imm64 | Mov_r32_imm32 | Mov_rm64_imm32 | Mov_rm32_imm32 | Mov_rm8_imm8 | Mov_rm16_imm16
        | Mov_r8_imm8 | Mov_r16_imm16 | Mov_r64_rm64 | Mov_r32_rm32 | Mov_r16_rm16 | Mov_r8_rm8
        | Mov_rm64_r64 | Mov_rm32_r32 | Mov_rm16_r16 | Mov_rm8_r8 => put0(m, ins, m.op_val(ins, 1)),
        Movzx_r64_rm8 | Movzx_r32_rm8 | Movzx_r64_rm16 | Movzx_r32_rm16 | Movzx_r16_rm8 => put0(m, ins, m.op_val(ins, 1)),
        Movsx_r64_rm8 | Movsx_r32_rm8 | Movsx_r64_rm16 | Movsx_r32_rm16 | Movsxd_r64_rm32 => {
            let bits = ins.op1_kind_size_bits(); let v = m.op_val(ins, 1).map(|x| sign_extend(x, bits)); put0(m, ins, v)
        }
        Lea_r64_m | Lea_r32_m => { let a = m.addr(ins); match a { Some(x) => m.set(ins.op_register(0), x), None => { m.regs.remove(&Machine::full(ins.op_register(0))); } } Ok(()) }
        Xchg_rm64_r64 | Xchg_rm32_r32 | Xchg_rm8_r8 | Xchg_rm16_r16 => {
            let a = m.op_val(ins, 0); let b = m.op_val(ins, 1);
            put0(m, ins, b)?; match a { Some(x) => m.set(ins.op_register(1), x), None => { m.regs.remove(&Machine::full(ins.op_register(1))); } } Ok(())
        }
        Add_rm64_imm32 | Add_rm64_imm8 | Add_r64_rm64 | Add_rm64_r64 | Add_rm32_imm32 | Add_rm32_imm8
        | Add_r32_rm32 | Add_rm32_r32 | Add_rm8_imm8 | Add_rm8_r8 | Add_r8_rm8 => {
            let (a, b) = (m.op_val(ins, 0), m.op_val(ins, 1)); let r = opt2(a, b, |x, y| x.wrapping_add(y));
            match (a, b) { (Some(x), Some(y)) => m.set_flags_add(x, y, x.wrapping_add(y), bits0(ins)), _ => m.unknown_flags() } put0(m, ins, r)
        }
        Sub_rm64_imm32 | Sub_rm64_imm8 | Sub_r64_rm64 | Sub_rm64_r64 | Sub_rm32_imm32 | Sub_rm32_imm8
        | Sub_r32_rm32 | Sub_rm32_r32 | Sub_rm8_imm8 => {
            let (a, b) = (m.op_val(ins, 0), m.op_val(ins, 1)); let r = opt2(a, b, |x, y| x.wrapping_sub(y));
            match (a, b) { (Some(x), Some(y)) => m.set_flags_sub(x, y, bits0(ins)), _ => m.unknown_flags() } put0(m, ins, r)
        }
        And_rm64_imm32 | And_rm64_imm8 | And_r64_rm64 | And_rm64_r64 | And_r32_rm32 | And_rm32_r32
        | And_rm32_imm32 | And_rm32_imm8 => {
            let (a, b) = (m.op_val(ins, 0), m.op_val(ins, 1)); let r = opt2(a, b, |x, y| x & y);
            match r { Some(v) => m.set_flags_logic(v, bits0(ins)), None => m.unknown_flags() } put0(m, ins, r)
        }
        Or_rm64_imm32 | Or_rm64_imm8 | Or_r64_rm64 | Or_rm64_r64 | Or_r32_rm32 | Or_rm32_r32
        | Or_rm32_imm32 | Or_rm32_imm8 => {
            let (a, b) = (m.op_val(ins, 0), m.op_val(ins, 1)); let r = opt2(a, b, |x, y| x | y);
            match r { Some(v) => m.set_flags_logic(v, bits0(ins)), None => m.unknown_flags() } put0(m, ins, r)
        }
        Xor_rm64_imm32 | Xor_rm64_imm8 | Xor_r64_rm64 | Xor_rm64_r64 | Xor_r32_rm32 | Xor_rm32_r32
        | Xor_rm32_imm32 | Xor_rm32_imm8 | Xor_rm8_r8 | Xor_r8_rm8 => {
            // xor reg,reg == 0 even when reg is unknown.
            let same = ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Register
                && Machine::full(ins.op_register(0)) == Machine::full(ins.op_register(1));
            let r = if same { Some(0) } else { opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| x ^ y) };
            match r { Some(v) => m.set_flags_logic(v, bits0(ins)), None => m.unknown_flags() } put0(m, ins, r)
        }
        Neg_rm64 | Neg_rm32 | Neg_rm8 => {
            let a = m.op_val(ins, 0); let r = a.map(|x| 0u64.wrapping_sub(x));
            match a { Some(x) => m.set_flags_sub(0, x, bits0(ins)), None => m.unknown_flags() } put0(m, ins, r)
        }
        Not_rm64 | Not_rm32 | Not_rm8 => put0(m, ins, m.op_val(ins, 0).map(|x| !x)),
        Inc_rm64 | Inc_rm32 => put0(m, ins, m.op_val(ins, 0).map(|x| x.wrapping_add(1))),
        Dec_rm64 | Dec_rm32 => put0(m, ins, m.op_val(ins, 0).map(|x| x.wrapping_sub(1))),
        Cmp_rm64_imm32 | Cmp_rm64_imm8 | Cmp_r64_rm64 | Cmp_rm64_r64 | Cmp_rm32_imm32 | Cmp_rm32_imm8
        | Cmp_r32_rm32 | Cmp_rm32_r32 | Cmp_rm8_imm8 | Cmp_r8_rm8 | Cmp_rm8_r8 => {
            match (m.op_val(ins, 0), m.op_val(ins, 1)) { (Some(a), Some(b)) => m.set_flags_sub(a, b, bits0(ins)), _ => m.unknown_flags() } Ok(())
        }
        Test_rm64_imm32 | Test_rm64_r64 | Test_rm32_imm32 | Test_rm32_r32 | Test_rm8_imm8 | Test_rm8_r8 => {
            match (m.op_val(ins, 0), m.op_val(ins, 1)) { (Some(a), Some(b)) => m.set_flags_logic(a & b, bits0(ins)), _ => m.unknown_flags() } Ok(())
        }
        Bswap_r64 | Bswap_r32 => {
            let a = m.get(ins.op_register(0));
            let r = a.map(|x| if ins.op_register(0).size() == 4 { u64::from((x as u32).swap_bytes()) } else { x.swap_bytes() });
            match r { Some(x) => m.set(ins.op_register(0), x), None => { m.regs.remove(&Machine::full(ins.op_register(0))); } } Ok(())
        }
        Sete_rm8 | Setne_rm8 | Setb_rm8 | Setae_rm8 | Setbe_rm8 | Seta_rm8 | Sets_rm8 | Setns_rm8
        | Setl_rm8 | Setge_rm8 | Setle_rm8 | Setg_rm8 | Seto_rm8 | Setno_rm8 =>
            put0(m, ins, setcc_cond(m, code).map(u64::from)),
        Setp_rm8 | Setnp_rm8 => put0(m, ins, None),
        Cmove_r64_rm64 | Cmove_r32_rm32 | Cmovne_r64_rm64 | Cmovne_r32_rm32 | Cmovb_r64_rm64
        | Cmovb_r32_rm32 | Cmovae_r64_rm64 | Cmovae_r32_rm32 | Cmovbe_r64_rm64 | Cmovbe_r32_rm32
        | Cmova_r64_rm64 | Cmova_r32_rm32 | Cmovs_r64_rm64 | Cmovs_r32_rm32 | Cmovns_r64_rm64
        | Cmovns_r32_rm32 | Cmovl_r64_rm64 | Cmovl_r32_rm32 | Cmovge_r64_rm64 | Cmovge_r32_rm32
        | Cmovle_r64_rm64 | Cmovle_r32_rm32 | Cmovg_r64_rm64 | Cmovg_r32_rm32 => {
            match cmovcc_cond(m, code) {
                Some(true) => put0(m, ins, m.op_val(ins, 1)),
                Some(false) => Ok(()),
                None => { m.regs.remove(&Machine::full(ins.op_register(0))); Ok(()) }
            }
        }
        Shl_rm64_imm8 | Shl_rm64_CL | Shl_rm32_imm8 | Shl_rm32_CL | Shl_rm8_imm8 | Shl_rm8_CL => {
            let b = bits0(ins); let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| { let y = y & 0x3f; if y >= 64 { 0 } else { (x << y) & mask(b) } });
            m.unknown_flags(); put0(m, ins, r)
        }
        Shr_rm64_imm8 | Shr_rm64_CL | Shr_rm32_imm8 | Shr_rm32_CL | Shr_rm8_imm8 | Shr_rm8_CL => {
            let b = bits0(ins); let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| { let y = y & 0x3f; let x = x & mask(b); if y >= 64 { 0 } else { x >> y } });
            m.unknown_flags(); put0(m, ins, r)
        }
        Sar_rm64_imm8 | Sar_rm64_CL | Sar_rm32_imm8 | Sar_rm32_CL => {
            let b = bits0(ins); let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| { let y = (y & 0x3f).min(63); ((sign_extend(x & mask(b), b) as i64) >> y) as u64 & mask(b) });
            m.unknown_flags(); put0(m, ins, r)
        }
        Rol_rm64_imm8 | Rol_rm64_CL | Rol_rm32_imm8 | Rol_rm32_CL => {
            let b = bits0(ins); let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| rotl(x & mask(b), u32::try_from(y % u64::from(b)).unwrap_or(0), b));
            m.unknown_flags(); put0(m, ins, r)
        }
        Ror_rm64_imm8 | Ror_rm64_CL | Ror_rm32_imm8 | Ror_rm32_CL => {
            let b = bits0(ins); let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| rotr(x & mask(b), u32::try_from(y % u64::from(b)).unwrap_or(0), b));
            m.unknown_flags(); put0(m, ins, r)
        }
        Adc_rm64_imm32 | Adc_rm64_imm8 | Adc_r64_rm64 | Adc_rm64_r64 | Adc_rm32_imm32 | Adc_r32_rm32 | Adc_rm32_r32 => {
            let cf = m.cf.map(u64::from);
            let r = match (m.op_val(ins, 0), m.op_val(ins, 1), cf) { (Some(a), Some(b), Some(c)) => Some(a.wrapping_add(b).wrapping_add(c)), _ => None };
            m.unknown_flags(); put0(m, ins, r)
        }
        Sbb_rm64_imm32 | Sbb_rm64_imm8 | Sbb_r64_rm64 | Sbb_rm64_r64 | Sbb_rm32_imm32 | Sbb_r32_rm32 | Sbb_rm32_r32 => {
            let cf = m.cf.map(u64::from);
            let r = match (m.op_val(ins, 0), m.op_val(ins, 1), cf) { (Some(a), Some(b), Some(c)) => Some(a.wrapping_sub(b).wrapping_sub(c)), _ => None };
            m.unknown_flags(); put0(m, ins, r)
        }
        Imul_r64_rm64 | Imul_r32_rm32 => { let r = opt2(m.op_val(ins, 0), m.op_val(ins, 1), |x, y| x.wrapping_mul(y)); m.unknown_flags(); put0(m, ins, r) }
        Imul_r64_rm64_imm32 | Imul_r32_rm32_imm32 | Imul_r64_rm64_imm8 | Imul_r32_rm32_imm8 => { let r = opt2(m.op_val(ins, 1), m.op_val(ins, 2), |x, y| x.wrapping_mul(y)); m.unknown_flags(); put0(m, ins, r) }
        _ => Err(format!("unmodeled op {code:?}")),
    }
}

fn bits0(ins: &Instruction) -> u32 {
    match ins.op0_kind() {
        OpKind::Register => (ins.op_register(0).size() as u32) * 8,
        OpKind::Memory => (ins.memory_size().size() as u32).max(1) * 8,
        _ => 64,
    }
}
fn sign_extend(v: u64, bits: u32) -> u64 {
    if bits >= 64 { return v; }
    let shift = 64 - bits;
    ((v << shift) as i64 >> shift) as u64
}

trait OpBits { fn op1_kind_size_bits(&self) -> u32; }
impl OpBits for Instruction {
    fn op1_kind_size_bits(&self) -> u32 {
        match self.op1_kind() {
            OpKind::Register => (self.op_register(1).size() as u32) * 8,
            OpKind::Memory => (self.memory_size().size() as u32).max(1) * 8,
            _ => 32,
        }
    }
}
