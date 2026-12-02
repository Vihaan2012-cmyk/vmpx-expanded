//! Semantic bootstrap executor PROOF-OF-CONCEPT: concretely execute a VM entry
//! bootstrap (registers + flags + image-backed memory) through its decode/decrypt
//! LOOP to the dispatch terminal, which the linear DirectJumpTrace cannot do.
//! usage: bootstrap_exec <unpacked.exe> <entry_rva_hex> <seed_hex>
use std::collections::HashMap;
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register,
};
use vmpx_pe::{PeImage, Rva, Va};

struct Exec<'a> {
    pe: &'a PeImage<'a>,
    regs: HashMap<Register, u64>,
    scratch: HashMap<u64, u8>,
    rsp: u64,
    rip: u64,
    cf: bool, zf: bool, sf: bool, of: bool, pf: bool,
}

fn mask(bytes: u32) -> u64 { if bytes >= 8 { u64::MAX } else { (1u64 << (bytes * 8)) - 1 } }
fn msb(bytes: u32) -> u64 { 1u64 << (bytes * 8 - 1) }

impl<'a> Exec<'a> {
    fn new(pe: &'a PeImage<'a>, entry_va: u64, seed: u64) -> Self {
        let mut e = Exec {
            pe, regs: HashMap::new(), scratch: HashMap::new(),
            rsp: 0x7000_0000, rip: entry_va,
            cf: false, zf: false, sf: false, of: false, pf: false,
        };
        // entry stub did `push seed` then `call` into the bootstrap: [rsp]=retaddr,
        // [rsp+8]=seed. We start at the call target, so place the seed.
        e.rsp -= 8; // call return slot (unknown)
        e.write_mem(e.rsp + 8, 8, seed);
        // experiment: VMProtect often seeds VIP from the pushed value. Allow an
        // initial-register override via env VMPX_SEED_REG=rsi:<va>,... for probing.
        if let Ok(spec) = std::env::var("VMPX_SEED_REG") {
            for part in spec.split(',') {
                if let Some((r, v)) = part.split_once(':') {
                    let val = u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap_or(0);
                    let reg = match r { "rsi"=>Register::RSI,"rdi"=>Register::RDI,"rax"=>Register::RAX,
                        "rbx"=>Register::RBX,"rcx"=>Register::RCX,"rdx"=>Register::RDX,
                        "r9"=>Register::R9,"r10"=>Register::R10,"r11"=>Register::R11,_=>Register::None };
                    if reg != Register::None { e.set_reg(reg, val); }
                }
            }
        }
        e
    }

    fn image_read(&self, va: u64, size: u32) -> Option<u64> {
        let rva = self.pe.optional.image_base.checked_rva_of(Va(va))?;
        let off = self.pe.rva_to_file_offset(rva).ok()?.0 as usize;
        let data = self.pe.data();
        let mut v = 0u64;
        for i in 0..size as usize {
            v |= (*data.get(off + i)? as u64) << (i * 8);
        }
        Some(v)
    }
    fn read_mem(&self, va: u64, size: u32) -> u64 {
        if let Some(v) = self.image_read(va, size) { return v; }
        let mut v = 0u64;
        for i in 0..size as u64 {
            v |= (*self.scratch.get(&(va + i)).unwrap_or(&0) as u64) << (i * 8);
        }
        v
    }
    fn write_mem(&mut self, va: u64, size: u32, val: u64) {
        for i in 0..size as u64 {
            self.scratch.insert(va + i, ((val >> (i * 8)) & 0xff) as u8);
        }
    }

    fn reg(&self, r: Register) -> u64 {
        if r == Register::None { return 0; }
        let full = r.full_register();
        if full == Register::RSP { return self.rsp; }
        let v = *self.regs.get(&full).unwrap_or(&0);
        let shift = if matches!(r, Register::AH|Register::BH|Register::CH|Register::DH) { 8 } else { 0 };
        (v >> shift) & mask(r.size() as u32)
    }
    fn set_reg(&mut self, r: Register, val: u64) {
        let full = r.full_register();
        if full == Register::RSP { self.rsp = val; return; }
        let sz = r.size() as u32;
        if sz == 8 || sz == 4 { // 32-bit writes zero-extend
            self.regs.insert(full, val & mask(sz));
        } else {
            let shift = if matches!(r, Register::AH|Register::BH|Register::CH|Register::DH) { 8 } else { 0 };
            let lane = mask(sz) << shift;
            let prev = *self.regs.get(&full).unwrap_or(&0);
            self.regs.insert(full, (prev & !lane) | ((val << shift) & lane));
        }
    }

    fn ea(&self, ins: &Instruction) -> u64 {
        if ins.is_ip_rel_memory_operand() { return ins.ip_rel_memory_address(); }
        let base = self.reg(ins.memory_base());
        let idx = self.reg(ins.memory_index()).wrapping_mul(ins.memory_index_scale() as u64);
        base.wrapping_add(idx).wrapping_add(ins.memory_displacement64())
    }
    fn src(&self, ins: &Instruction, op: u32) -> u64 {
        match ins.op_kind(op) {
            OpKind::Register => self.reg(ins.op_register(op)),
            OpKind::Memory => self.read_mem(self.ea(ins), ins.memory_size().size() as u32),
            OpKind::Immediate8 => ins.immediate8() as u64,
            OpKind::Immediate8to16 => ins.immediate8to16() as u64 & 0xffff,
            OpKind::Immediate8to32 => ins.immediate8to32() as u64 & 0xffff_ffff,
            OpKind::Immediate8to64 => ins.immediate8to64() as u64,
            OpKind::Immediate16 => ins.immediate16() as u64,
            OpKind::Immediate32 => ins.immediate32() as u64,
            OpKind::Immediate32to64 => ins.immediate32to64() as u64,
            OpKind::Immediate64 => ins.immediate64(),
            _ => 0,
        }
    }
    fn op_size(&self, ins: &Instruction, op: u32) -> u32 {
        match ins.op_kind(op) {
            OpKind::Register => ins.op_register(op).size() as u32,
            OpKind::Memory => ins.memory_size().size() as u32,
            _ => 8,
        }
    }
    fn store0(&mut self, ins: &Instruction, val: u64) {
        match ins.op_kind(0) {
            OpKind::Register => self.set_reg(ins.op_register(0), val),
            OpKind::Memory => { let a = self.ea(ins); let s = ins.memory_size().size() as u32; self.write_mem(a, s, val); }
            _ => {}
        }
    }
    fn set_pzs(&mut self, r: u64, sz: u32) {
        self.zf = (r & mask(sz)) == 0;
        self.sf = (r & msb(sz)) != 0;
        self.pf = ((r & 0xff).count_ones() % 2) == 0;
    }

    /// Execute one instruction; return next rip, or None if it is a terminal
    /// (indirect branch / ret / unsupported).
    fn step(&mut self) -> Option<(u64, Instruction)> {
        let mut buf = [0u8; 16];
        for i in 0..16 { buf[i] = self.image_read(self.rip + i as u64, 1).unwrap_or(0) as u8; }
        let mut dec = Decoder::with_ip(64, &buf, self.rip, DecoderOptions::NONE);
        let ins = dec.decode();
        let next = self.rip.wrapping_add(ins.len() as u64);
        let flow = ins.flow_control();
        match flow {
            FlowControl::IndirectBranch | FlowControl::Return | FlowControl::IndirectCall => {
                return None; // terminal dispatch
            }
            _ => {}
        }
        let m = ins.mnemonic();
        let sz = self.op_size(&ins, 0);
        match m {
            Mnemonic::Mov => { let v = self.src(&ins, 1); self.store0(&ins, v); }
            Mnemonic::Movzx => { let v = self.src(&ins, 1) & mask(self.op_size(&ins,1)); self.store0(&ins, v); }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let ssz = self.op_size(&ins, 1); let v = self.src(&ins, 1);
                let s = if v & msb(ssz) != 0 { v | !mask(ssz) } else { v & mask(ssz) };
                self.store0(&ins, s);
            }
            Mnemonic::Lea => { let a = self.ea(&ins); self.set_reg(ins.op_register(0), a); }
            Mnemonic::Push => { let v = self.src(&ins, 0); self.rsp = self.rsp.wrapping_sub(8); let r=self.rsp; self.write_mem(r, 8, v); }
            Mnemonic::Pop => { let r=self.rsp; let v = self.read_mem(r, 8); self.rsp = self.rsp.wrapping_add(8); self.store0(&ins, v); }
            Mnemonic::Pushfq => { self.rsp = self.rsp.wrapping_sub(8); let f=self.pack_flags(); let r=self.rsp; self.write_mem(r,8,f); }
            Mnemonic::Popfq => { let r=self.rsp; let f=self.read_mem(r,8); self.rsp=self.rsp.wrapping_add(8); self.unpack_flags(f); }
            Mnemonic::Add | Mnemonic::Adc => {
                let a = self.src(&ins,0); let b = self.src(&ins,1);
                let c = if m==Mnemonic::Adc && self.cf {1} else {0};
                let r = a.wrapping_add(b).wrapping_add(c);
                self.cf = (r & mask(sz)) < (a & mask(sz)) || (c==1 && (b & mask(sz))==mask(sz));
                self.of = ((!(a ^ b)) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz); self.store0(&ins, r & mask(sz));
            }
            Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Cmp => {
                let a = self.src(&ins,0); let b = self.src(&ins,1);
                let c = if m==Mnemonic::Sbb && self.cf {1} else {0};
                let r = a.wrapping_sub(b).wrapping_sub(c);
                self.cf = (a & mask(sz)) < ((b & mask(sz)).wrapping_add(c));
                self.of = ((a ^ b) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                if m != Mnemonic::Cmp { self.store0(&ins, r & mask(sz)); }
            }
            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor | Mnemonic::Test => {
                let a = self.src(&ins,0); let b = self.src(&ins,1);
                let r = match m { Mnemonic::And|Mnemonic::Test => a & b, Mnemonic::Or => a|b, _ => a^b };
                self.cf = false; self.of = false; self.set_pzs(r, sz);
                if m != Mnemonic::Test { self.store0(&ins, r & mask(sz)); }
            }
            Mnemonic::Not => { let a = self.src(&ins,0); self.store0(&ins, !a & mask(sz)); }
            Mnemonic::Neg => { let a = self.src(&ins,0); let r = 0u64.wrapping_sub(a); self.cf = (a & mask(sz))!=0; self.of=((a)&(r)&msb(sz))!=0; self.set_pzs(r,sz); self.store0(&ins, r & mask(sz)); }
            Mnemonic::Inc => { let a=self.src(&ins,0); let r=a.wrapping_add(1); self.of=((!(a^1))&(a^r)&msb(sz))!=0; self.set_pzs(r,sz); self.store0(&ins, r & mask(sz)); }
            Mnemonic::Dec => { let a=self.src(&ins,0); let r=a.wrapping_sub(1); self.of=((a^1)&(a^r)&msb(sz))!=0; self.set_pzs(r,sz); self.store0(&ins, r & mask(sz)); }
            Mnemonic::Bswap => { let a=self.reg(ins.op_register(0)); let v = if sz==4 {(a as u32).swap_bytes() as u64} else {a.swap_bytes()}; self.set_reg(ins.op_register(0), v); }
            Mnemonic::Rol | Mnemonic::Ror => {
                let a = self.src(&ins,0) & mask(sz); let bits = sz*8;
                let n = (self.src(&ins,1) & (if bits==64 {63} else {31})) as u32;
                let v = if n==0 { a } else if m==Mnemonic::Rol { ((a<<n)|(a>>(bits-n))) & mask(sz) } else { ((a>>n)|(a<<(bits-n))) & mask(sz) };
                if n>0 { self.cf = if m==Mnemonic::Rol { v & 1 != 0 } else { v & msb(sz) != 0 }; }
                self.store0(&ins, v);
            }
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar => {
                let a = self.src(&ins,0) & mask(sz); let bits = sz*8;
                let n = (self.src(&ins,1) & (if bits==64 {63} else {31})) as u32;
                let v = match m {
                    Mnemonic::Shl => (a << n) & mask(sz),
                    Mnemonic::Shr => a >> n,
                    _ => { let s = if a & msb(sz)!=0 { a | !mask(sz) } else { a }; ((s as i64) >> n) as u64 & mask(sz) }
                };
                if n>0 && n<=bits { self.cf = match m { Mnemonic::Shl => (a >> (bits-n)) & 1 != 0, _ => (a >> (n-1)) & 1 != 0 }; }
                self.set_pzs(v, sz); self.store0(&ins, v);
            }
            Mnemonic::Bt => { let a=self.src(&ins,0); let b=self.src(&ins,1) & 63; self.cf = (a >> b) & 1 != 0; }
            Mnemonic::Xadd => { let a=self.src(&ins,0); let b=self.src(&ins,1); let r=a.wrapping_add(b); self.cf=(r&mask(sz))<(a&mask(sz)); self.set_pzs(r,sz); let src=ins.op_register(1); self.set_reg(src, a & mask(sz)); self.store0(&ins, r & mask(sz)); }
            Mnemonic::Call => {
                // position-independence idiom: push retaddr, go to target (direct)
                self.rsp = self.rsp.wrapping_sub(8); let r=self.rsp; self.write_mem(r, 8, next);
                if ins.op0_kind()==OpKind::NearBranch64 { self.rip = ins.near_branch64(); return Some((self.rip, ins)); }
                return None; // indirect call = terminal
            }
            Mnemonic::Jmp => {
                if ins.op0_kind()==OpKind::NearBranch64 { self.rip = ins.near_branch64(); return Some((self.rip, ins)); }
                return None;
            }
            _ if flow == FlowControl::ConditionalBranch => {
                let taken = self.cond(ins.condition_code());
                if std::env::var_os("VMPX_TRACE_LOOP").is_some() {
                    eprintln!("  JCC @{:#x} {:?} taken={} | cf={} zf={} sf={} of={} edi={:#x} r9={:#x} r10={:#x} rsi={:#x}",
                        self.rip, ins.condition_code(), taken, self.cf as u8, self.zf as u8, self.sf as u8, self.of as u8,
                        self.reg(Register::EDI), self.reg(Register::R9), self.reg(Register::R10), self.reg(Register::RSI));
                }
                self.rip = if taken { ins.near_branch64() } else { next };
                return Some((self.rip, ins));
            }
            Mnemonic::Nop | Mnemonic::Clc => { if m==Mnemonic::Clc { self.cf=false; } }
            Mnemonic::Stc => self.cf = true,
            Mnemonic::Cmc => self.cf = !self.cf,
            _ => { /* unmodeled: best-effort skip, keep going */ }
        }
        self.rip = next;
        Some((next, ins))
    }

    fn cond(&self, c: iced_x86::ConditionCode) -> bool {
        use iced_x86::ConditionCode as C;
        match c {
            C::b => self.cf, C::ae => !self.cf, C::e => self.zf, C::ne => !self.zf,
            C::be => self.cf || self.zf, C::a => !self.cf && !self.zf,
            C::s => self.sf, C::ns => !self.sf, C::p => self.pf, C::np => !self.pf,
            C::l => self.sf != self.of, C::ge => self.sf == self.of,
            C::le => self.zf || (self.sf != self.of), C::g => !self.zf && (self.sf == self.of),
            C::o => self.of, C::no => !self.of, _ => false,
        }
    }
    fn pack_flags(&self) -> u64 {
        (self.cf as u64) | ((self.pf as u64)<<2) | ((self.zf as u64)<<6) | ((self.sf as u64)<<7) | ((self.of as u64)<<11)
    }
    fn unpack_flags(&mut self, f: u64) {
        self.cf=f&1!=0; self.pf=(f>>2)&1!=0; self.zf=(f>>6)&1!=0; self.sf=(f>>7)&1!=0; self.of=(f>>11)&1!=0;
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let entry_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let seed = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let entry_va = base + entry_rva;
    let mut e = Exec::new(&pe, entry_va, seed);
    println!("entry VA={:#x} seed={:#x}", entry_va, seed);
    let mut steps = 0u64;
    let mut last = Instruction::default();
    loop {
        steps += 1;
        if steps > 2_000_000 { println!("STEP LIMIT at {:#x}", e.rip); break; }
        let dump = std::env::var_os("VMPX_DUMP_TRACE").is_some();
        let rip_before = e.rip;
        match e.step() {
            Some((_rip, ins)) => {
                last = ins;
                if dump {
                    let writes_rbx = { let mut f=iced_x86::InstructionInfoFactory::new();
                        f.info(&ins).used_registers().iter().any(|u| u.register().full_register()==Register::RBX
                            && matches!(u.access(), iced_x86::OpAccess::Write|iced_x86::OpAccess::ReadWrite)) };
                    let writes_r11 = { let mut f=iced_x86::InstructionInfoFactory::new();
                        f.info(&ins).used_registers().iter().any(|u| u.register().full_register()==Register::R11
                            && matches!(u.access(), iced_x86::OpAccess::Write|iced_x86::OpAccess::ReadWrite)) };
                    let memrd = (0..ins.op_count()).any(|o| ins.op_kind(o)==OpKind::Memory);
                    let tag = if writes_rbx {"   <-- writes RBX"} else if writes_r11 {"   <-- writes R11"} else if memrd {"   (mem)"} else {""};
                    eprintln!("  {:#x}: {}{}", rip_before, ins, tag);
                }
            }
            None => {
                // terminal reached: re-decode the terminal for reporting
                let mut buf=[0u8;16]; for i in 0..16 { buf[i]=e.image_read(e.rip+i as u64,1).unwrap_or(0) as u8; }
                let mut d=Decoder::with_ip(64,&buf,e.rip,DecoderOptions::NONE); let t=d.decode();
                println!("TERMINAL after {steps} steps @ {:#x}: {}", e.rip, t);
                let tgt = if t.op0_kind()==OpKind::Register { Some(e.reg(t.op0_register())) } else { None };
                println!("  mnemonic={:?} target_reg_val={:?}", t.mnemonic(), tgt.map(|v| format!("{v:#x}")));
                println!("  regs: rsi={:#x} r9={:#x} r10={:#x} r11={:#x} rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x}",
                    e.reg(Register::RSI), e.reg(Register::R9), e.reg(Register::R10), e.reg(Register::R11),
                    e.reg(Register::RAX), e.reg(Register::RBX), e.reg(Register::RCX), e.reg(Register::RDX));
                let _ = last;
                break;
            }
        }
    }
}
