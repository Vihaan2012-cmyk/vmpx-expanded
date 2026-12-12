//! Semantic bootstrap trace: concretely execute a VM-entry bootstrap (registers +
//! accurate flags + image-backed bytecode reads) through its decode/decrypt LOOP to
//! the register-indirect dispatch, which the linear [`DirectJumpTrace`] cannot do
//! (it stalls at the data-dependent loop predicate). The decode loop's counter is
//! runtime state, so rather than require it, this breaks any loop after ONE
//! iteration: at a branch whose flag-decided arm re-enters an already-executed
//! instruction, it takes the exit arm. The recorded instruction sequence reaches the
//! `jmp reg` / `push reg; ret` dispatch, which the existing role recovery consumes.
//!
//! Gated: only consulted as a fallback when the linear trace does not terminate in a
//! register-indirect branch (see `recover_bootstrap_dispatch`).
use std::collections::{HashMap, HashSet};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use vmpx_disasm::{
    DecodedInstruction, DirectJumpFragment, DirectJumpTrace, DirectJumpTraceStop,
    DirectJumpTraceStopKind,
};
use vmpx_pe::{PeImage, Rva, Va};

/// The semantic bootstrap trace follows computed arms and breaks loops, so it is a
/// labelled fallback, not a proof. It is consulted ONLY when the linear direct-jump
/// trace fails to reach a register-indirect dispatch (a call-flattened / mutation-
/// saturated bootstrap the linear walker stalls on), so enabling it by default can
/// only turn a hard failure into a labelled recovery -- it never overrides a clean
/// linear result. Default-on; set `VMPX_SEMANTIC_BOOTSTRAP=0` to force it off.
pub(crate) fn semantic_bootstrap_enabled() -> bool {
    !std::env::var("VMPX_SEMANTIC_BOOTSTRAP").is_ok_and(|v| v == "0")
}

/// A `cmovcc` (conditional move) of any condition.
fn is_cmov(m: Mnemonic) -> bool {
    format!("{m:?}").starts_with("Cmov")
}
/// A `setcc` (set byte on condition) of any condition.
fn is_setcc(m: Mnemonic) -> bool {
    let n = format!("{m:?}");
    n.starts_with("Set") && n != "Setssbsy"
}

/// Recover a readable description of the dispatch codec by data-flow over the
/// semantic trace: the single update to the handler register, the delta register
/// it adds, and the chain of ops decoding that delta back to the VIP-indexed
/// bytecode load. This is concrete and sound (it reports the executed decode),
/// surfaced as an operator diagnostic when the pattern-matcher models no codec.
pub(crate) fn semantic_codec_summary(trace: &DirectJumpTrace, handler: Register) -> Option<String> {
    use iced_x86::{InstructionInfoFactory, OpAccess};
    let ins: Vec<&DecodedInstruction> = trace.instructions().collect();
    let mut factory = InstructionInfoFactory::new();
    let writes = |fac: &mut InstructionInfoFactory, di: &DecodedInstruction, r: Register| {
        fac.info(&di.instruction).used_registers().iter().any(|u| {
            u.register().full_register() == r.full_register()
                && matches!(u.access(), OpAccess::Write | OpAccess::ReadWrite)
        })
    };
    // last write to the handler register = the dispatch update.
    let upd_idx = (0..ins.len()).rev().find(|&i| writes(&mut factory, ins[i], handler))?;
    let upd = &ins[upd_idx].instruction;
    // the delta register is the handler update's source register operand.
    let delta = (0..upd.op_count())
        .find(|&o| upd.op_kind(o) == OpKind::Register && upd.op_register(o).full_register() != handler.full_register())
        .map(|o| upd.op_register(o).full_register())?;
    // walk back collecting ops that write the delta, stopping after the one that
    // reads memory (the VIP-indexed encoded load).
    let mut chain: Vec<String> = Vec::new();
    let mut load_site = None;
    for i in (0..upd_idx).rev() {
        if writes(&mut factory, ins[i], delta) {
            let di = ins[i];
            chain.push(format!("{:#x}: {}", di.va.0, di.instruction));
            let reads_mem = (0..di.instruction.op_count())
                .any(|o| di.instruction.op_kind(o) == OpKind::Memory);
            if reads_mem {
                load_site = Some(di.va.0);
                break;
            }
        }
    }
    chain.reverse();
    let load = load_site?;
    Some(format!(
        "dispatch: {handler:?} += {delta:?} via `{}`; delta decoded from VIP-indexed load @{:#x}:\n    {}",
        upd.to_string(),
        load,
        chain.join("\n    ")
    ))
}

/// Parse a GPR name (diagnostic seed knob) to its 64-bit register.
fn parse_reg(name: &str) -> Option<Register> {
    Some(match name.to_ascii_lowercase().as_str() {
        "rax" => Register::RAX,
        "rbx" => Register::RBX,
        "rcx" => Register::RCX,
        "rdx" => Register::RDX,
        "rsi" => Register::RSI,
        "rdi" => Register::RDI,
        "rbp" => Register::RBP,
        "r8" => Register::R8,
        "r9" => Register::R9,
        "r10" => Register::R10,
        "r11" => Register::R11,
        "r12" => Register::R12,
        "r13" => Register::R13,
        "r14" => Register::R14,
        "r15" => Register::R15,
        _ => return None,
    })
}

fn mask(bytes: u32) -> u64 {
    if bytes >= 8 { u64::MAX } else { (1u64 << (bytes * 8)) - 1 }
}
fn msb(bytes: u32) -> u64 {
    1u64 << (bytes * 8 - 1)
}

#[derive(Clone)]
pub(crate) struct Exec<'a> {
    pe: &'a PeImage<'a>,
    regs: HashMap<Register, u64>,
    scratch: HashMap<u64, u8>,
    pub(crate) rsp: u64,
    pub(crate) rip: u64,
    rip_regs: HashSet<Register>,
    rip_stack: HashSet<u64>,
    cf: bool,
    zf: bool,
    sf: bool,
    of: bool,
    pf: bool,
}

impl<'a> Exec<'a> {
    pub(crate) fn new(pe: &'a PeImage<'a>, entry_va: u64) -> Self {
        Exec {
            pe,
            regs: HashMap::new(),
            scratch: HashMap::new(),
            rsp: 0x7000_0000,
            rip: entry_va,
            rip_regs: HashSet::new(),
            rip_stack: HashSet::new(),
            cf: false,
            zf: false,
            sf: false,
            of: false,
            pf: false,
        }
    }

    fn image_read(&self, va: u64, size: u32) -> Option<u64> {
        let rva = self.pe.optional.image_base.checked_rva_of(Va(va))?;
        let off = usize::try_from(self.pe.rva_to_file_offset(rva).ok()?.0).ok()?;
        let data = self.pe.data();
        let mut v = 0u64;
        for i in 0..size as usize {
            v |= u64::from(*data.get(off + i)?) << (i * 8);
        }
        Some(v)
    }
    fn read_mem(&self, va: u64, size: u32) -> u64 {
        if let Some(v) = self.image_read(va, size) {
            return v;
        }
        let mut v = 0u64;
        for i in 0..u64::from(size) {
            v |= u64::from(*self.scratch.get(&va.wrapping_add(i)).unwrap_or(&0)) << (i * 8);
        }
        v
    }
    fn write_mem(&mut self, va: u64, size: u32, val: u64) {
        self.rip_stack.remove(&va);
        for i in 0..u64::from(size) {
            self.scratch
                .insert(va.wrapping_add(i), u8::try_from((val >> (i * 8)) & 0xff).unwrap_or(0));
        }
    }

    pub(crate) fn reg(&self, r: Register) -> u64 {
        if r == Register::None {
            return 0;
        }
        let full = r.full_register();
        if full == Register::RSP {
            return self.rsp;
        }
        let v = *self.regs.get(&full).unwrap_or(&0);
        let shift = u64::from(matches!(
            r,
            Register::AH | Register::BH | Register::CH | Register::DH
        )) * 8;
        (v >> shift) & mask(u32::try_from(r.size()).unwrap_or(8))
    }
    fn set_reg(&mut self, r: Register, val: u64) {
        let full = r.full_register();
        self.rip_regs.remove(&full);
        if full == Register::RSP {
            self.rsp = val;
            return;
        }
        let sz = u32::try_from(r.size()).unwrap_or(8);
        if sz >= 4 {
            self.regs.insert(full, val & mask(sz));
        } else {
            let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH) {
                8
            } else {
                0
            };
            let lane = mask(sz) << shift;
            let prev = *self.regs.get(&full).unwrap_or(&0);
            self.regs.insert(full, (prev & !lane) | ((val << shift) & lane));
        }
    }

    pub(crate) fn ea(&self, ins: &Instruction) -> u64 {
        if ins.is_ip_rel_memory_operand() {
            return ins.ip_rel_memory_address();
        }
        let base = self.reg(ins.memory_base());
        let idx = self
            .reg(ins.memory_index())
            .wrapping_mul(u64::from(ins.memory_index_scale()));
        base.wrapping_add(idx).wrapping_add(ins.memory_displacement64())
    }
    fn src(&self, ins: &Instruction, op: u32) -> u64 {
        match ins.op_kind(op) {
            OpKind::Register => self.reg(ins.op_register(op)),
            OpKind::Memory => {
                self.read_mem(self.ea(ins), u32::try_from(ins.memory_size().size()).unwrap_or(8))
            }
            OpKind::Immediate8 => u64::from(ins.immediate8()),
            OpKind::Immediate8to16 => u64::from(ins.immediate8to16().cast_unsigned()),
            OpKind::Immediate8to32 => u64::from(ins.immediate8to32().cast_unsigned()),
            OpKind::Immediate8to64 => ins.immediate8to64().cast_unsigned(),
            OpKind::Immediate16 => u64::from(ins.immediate16()),
            OpKind::Immediate32 => u64::from(ins.immediate32()),
            OpKind::Immediate32to64 => ins.immediate32to64().cast_unsigned(),
            OpKind::Immediate64 => ins.immediate64(),
            _ => 0,
        }
    }
    fn op_size(&self, ins: &Instruction, op: u32) -> u32 {
        match ins.op_kind(op) {
            OpKind::Register => u32::try_from(ins.op_register(op).size()).unwrap_or(8),
            OpKind::Memory => u32::try_from(ins.memory_size().size()).unwrap_or(8),
            _ => 8,
        }
    }
    fn store0(&mut self, ins: &Instruction, val: u64) {
        match ins.op_kind(0) {
            OpKind::Register => self.set_reg(ins.op_register(0), val),
            OpKind::Memory => {
                let a = self.ea(ins);
                let s = u32::try_from(ins.memory_size().size()).unwrap_or(8);
                self.write_mem(a, s, val);
            }
            _ => {}
        }
    }
    fn set_pzs(&mut self, r: u64, sz: u32) {
        self.zf = (r & mask(sz)) == 0;
        self.sf = (r & msb(sz)) != 0;
        self.pf = ((r & 0xff).count_ones() % 2) == 0;
    }

    /// Execute `ins` for its data effect (control flow handled by the driver).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn exec_data(&mut self, ins: &Instruction, next: u64) {
        let m = ins.mnemonic();
        let sz = self.op_size(ins, 0);
        match m {
            Mnemonic::Mov => {
                let v = self.src(ins, 1);
                let src_rip = ins.op_kind(1) == OpKind::Register
                    && self.rip_regs.contains(&ins.op_register(1).full_register());
                self.store0(ins, v);
                if src_rip && ins.op_kind(0) == OpKind::Register {
                    self.rip_regs.insert(ins.op_register(0).full_register());
                }
            }
            Mnemonic::Movzx => {
                let v = self.src(ins, 1) & mask(self.op_size(ins, 1));
                self.store0(ins, v);
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let ssz = self.op_size(ins, 1);
                let v = self.src(ins, 1);
                let s = if v & msb(ssz) != 0 { v | !mask(ssz) } else { v & mask(ssz) };
                self.store0(ins, s);
            }
            Mnemonic::Lea => {
                let base_rip = ins.memory_base() != Register::None
                    && self.rip_regs.contains(&ins.memory_base().full_register());
                let idx_ok = ins.memory_index() == Register::None
                    || !self.rip_regs.contains(&ins.memory_index().full_register());
                let a = self.ea(ins);
                self.set_reg(ins.op_register(0), a);
                if base_rip && idx_ok {
                    self.rip_regs.insert(ins.op_register(0).full_register());
                }
            }
            Mnemonic::Push => {
                let v = self.src(ins, 0);
                self.rsp = self.rsp.wrapping_sub(8);
                let r = self.rsp;
                self.write_mem(r, 8, v);
            }
            Mnemonic::Pop => {
                let r = self.rsp;
                let is_rip = self.rip_stack.remove(&r);
                let v = self.read_mem(r, 8);
                self.rsp = self.rsp.wrapping_add(8);
                self.store0(ins, v);
                if is_rip && ins.op_kind(0) == OpKind::Register {
                    self.rip_regs.insert(ins.op_register(0).full_register());
                }
            }
            Mnemonic::Pushfq => {
                self.rsp = self.rsp.wrapping_sub(8);
                let f = self.pack_flags();
                let r = self.rsp;
                self.write_mem(r, 8, f);
            }
            Mnemonic::Popfq => {
                let r = self.rsp;
                let f = self.read_mem(r, 8);
                self.rsp = self.rsp.wrapping_add(8);
                self.unpack_flags(f);
            }
            Mnemonic::Add | Mnemonic::Adc => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let c = u64::from(m == Mnemonic::Adc && self.cf);
                let r = a.wrapping_add(b).wrapping_add(c);
                self.cf = (r & mask(sz)) < (a & mask(sz)) || (c == 1 && (b & mask(sz)) == mask(sz));
                self.of = ((!(a ^ b)) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Cmp => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let c = u64::from(m == Mnemonic::Sbb && self.cf);
                let r = a.wrapping_sub(b).wrapping_sub(c);
                self.cf = (a & mask(sz)) < (b & mask(sz)).wrapping_add(c);
                self.of = ((a ^ b) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                if m != Mnemonic::Cmp {
                    self.store0(ins, r & mask(sz));
                }
            }
            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor | Mnemonic::Test => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let r = match m {
                    Mnemonic::And | Mnemonic::Test => a & b,
                    Mnemonic::Or => a | b,
                    _ => a ^ b,
                };
                self.cf = false;
                self.of = false;
                self.set_pzs(r, sz);
                if m != Mnemonic::Test {
                    self.store0(ins, r & mask(sz));
                }
            }
            Mnemonic::Not => {
                let a = self.src(ins, 0);
                self.store0(ins, !a & mask(sz));
            }
            Mnemonic::Neg => {
                let a = self.src(ins, 0);
                let r = 0u64.wrapping_sub(a);
                self.cf = (a & mask(sz)) != 0;
                self.of = (a & r & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Inc => {
                let a = self.src(ins, 0);
                let r = a.wrapping_add(1);
                self.of = ((!(a ^ 1)) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Dec => {
                let a = self.src(ins, 0);
                let r = a.wrapping_sub(1);
                self.of = ((a ^ 1) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Cdqe => {
                let a = self.reg(Register::EAX) as u32 as i32 as i64 as u64;
                self.set_reg(Register::RAX, a);
            }
            Mnemonic::Cwde => {
                let a = self.reg(Register::AX) as u16 as i16 as i32 as u32 as u64;
                self.set_reg(Register::EAX, a);
            }
            Mnemonic::Cbw => {
                let a = self.reg(Register::AL) as u8 as i8 as i16 as u16 as u64;
                self.set_reg(Register::AX, a);
            }
            Mnemonic::Bswap => {
                let a = self.reg(ins.op_register(0));
                let v = if sz == 4 {
                    u64::from(u32::try_from(a & u64::from(u32::MAX)).unwrap_or(0).swap_bytes())
                } else {
                    a.swap_bytes()
                };
                self.set_reg(ins.op_register(0), v);
            }
            Mnemonic::Rol | Mnemonic::Ror => {
                let a = self.src(ins, 0) & mask(sz);
                let bits = sz * 8;
                let n = u32::try_from(self.src(ins, 1) & if bits == 64 { 63u64 } else { 31u64 })
                    .unwrap_or(0)
                    % bits;
                let v = if n == 0 {
                    a
                } else if m == Mnemonic::Rol {
                    ((a << n) | (a >> (bits - n))) & mask(sz)
                } else {
                    ((a >> n) | (a << (bits - n))) & mask(sz)
                };
                if n > 0 {
                    self.cf = if m == Mnemonic::Rol { v & 1 != 0 } else { v & msb(sz) != 0 };
                    if n == 1 {
                        self.of = if m == Mnemonic::Rol {
                            (v & msb(sz) != 0) ^ self.cf
                        } else {
                            let msb_bit = msb(sz);
                            ((v & msb_bit) != 0) ^ ((v & (msb_bit >> 1)) != 0)
                        };
                    }
                }
                self.store0(ins, v);
            }
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar => {
                let a = self.src(ins, 0) & mask(sz);
                let bits = sz * 8;
                let n = u32::try_from(self.src(ins, 1) & if bits == 64 { 63u64 } else { 31u64 })
                    .unwrap_or(0)
                    % bits;
                let v = match m {
                    Mnemonic::Shl | Mnemonic::Sal => (a << n) & mask(sz),
                    Mnemonic::Shr => a >> n,
                    _ => {
                        let s = if a & msb(sz) != 0 { a | !mask(sz) } else { a };
                        (((s as i64) >> n) as u64) & mask(sz)
                    }
                };
                if n > 0 && n <= bits {
                    self.cf = match m {
                        Mnemonic::Shl | Mnemonic::Sal => (a >> (bits - n)) & 1 != 0,
                        _ => (a >> (n - 1)) & 1 != 0,
                    };
                    if n == 1 {
                        self.of = match m {
                            Mnemonic::Shl | Mnemonic::Sal => (v & msb(sz) != 0) ^ self.cf,
                            Mnemonic::Shr => a & msb(sz) != 0,
                            _ => false,
                        };
                    }
                }
                self.set_pzs(v, sz);
                self.store0(ins, v);
            }
            Mnemonic::Bt => {
                let a = self.src(ins, 0) & mask(sz);
                let b = self.src(ins, 1) & u64::from(sz * 8 - 1);
                self.cf = (a >> b) & 1 != 0;
            }
            Mnemonic::Xadd => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let r = a.wrapping_add(b);
                self.cf = (r & mask(sz)) < (a & mask(sz));
                self.set_pzs(r, sz);
                let s = ins.op_register(1);
                self.set_reg(s, a & mask(sz));
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1) & u64::from(sz * 8 - 1);
                self.cf = (a >> b) & 1 != 0;
                let bit = 1u64 << b;
                let r = match m {
                    Mnemonic::Bts => a | bit,
                    Mnemonic::Btr => a & !bit,
                    _ => a ^ bit,
                };
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Xchg => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                self.store0(ins, b);
                // op1 is a register (xchg r/m, r): write a back to it.
                if ins.op_kind(1) == OpKind::Register {
                    self.set_reg(ins.op_register(1), a & mask(self.op_size(ins, 1)));
                }
            }
            Mnemonic::Mul | Mnemonic::Imul if ins.op_count() == 3 => {
                // imul r, r/m, imm
                let b = self.src(ins, 1);
                let c = self.src(ins, 2);
                self.store0(ins, b.wrapping_mul(c) & mask(sz));
            }
            Mnemonic::Imul if ins.op_count() == 2 => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                self.store0(ins, a.wrapping_mul(b) & mask(sz));
            }
            Mnemonic::Stc => self.cf = true,
            Mnemonic::Clc => self.cf = false,
            Mnemonic::Cmc => self.cf = !self.cf,
            // conditional move / set-byte: decode via the instruction's own CC.
            _ if is_cmov(m) => {
                if self.cond(ins.condition_code()) {
                    let v = self.src(ins, 1);
                    self.store0(ins, v & mask(sz));
                }
            }
            _ if is_setcc(m) => {
                let v = u64::from(self.cond(ins.condition_code()));
                self.store0(ins, v);
            }
            Mnemonic::Call => {
                // position-independence `call $+5`: push the return address.
                self.rsp = self.rsp.wrapping_sub(8);
                let r = self.rsp;
                self.write_mem(r, 8, next);
                self.rip_stack.insert(r);
            }
            _ => { /* unmodeled: best-effort no-op on data */ }
        }
    }

    fn cond(&self, c: iced_x86::ConditionCode) -> bool {
        use iced_x86::ConditionCode as C;
        match c {
            C::b => self.cf,
            C::ae => !self.cf,
            C::e => self.zf,
            C::ne => !self.zf,
            C::be => self.cf || self.zf,
            C::a => !self.cf && !self.zf,
            C::s => self.sf,
            C::ns => !self.sf,
            C::p => self.pf,
            C::np => !self.pf,
            C::l => self.sf != self.of,
            C::ge => self.sf == self.of,
            C::le => self.zf || (self.sf != self.of),
            C::g => !self.zf && (self.sf == self.of),
            C::o => self.of,
            C::no => !self.of,
            _ => false,
        }
    }
    fn pack_flags(&self) -> u64 {
        u64::from(self.cf)
            | (u64::from(self.pf) << 2)
            | (u64::from(self.zf) << 6)
            | (u64::from(self.sf) << 7)
            | (u64::from(self.of) << 11)
    }
    fn unpack_flags(&mut self, f: u64) {
        self.cf = f & 1 != 0;
        self.pf = (f >> 2) & 1 != 0;
        self.zf = (f >> 6) & 1 != 0;
        self.sf = (f >> 7) & 1 != 0;
        self.of = (f >> 11) & 1 != 0;
    }
}

fn decode_at(pe: &PeImage<'_>, va: u64) -> Option<(Instruction, Vec<u8>)> {
    let base = pe.optional.image_base.0;
    let rva = Rva(u32::try_from(va.checked_sub(base)?).ok()?);
    let off = usize::try_from(pe.rva_to_file_offset(rva).ok()?.0).ok()?;
    let data = pe.data();
    let bytes = data.get(off..(off + 16).min(data.len()))?.to_vec();
    let mut dec = Decoder::with_ip(64, &bytes, va, DecoderOptions::NONE);
    let ins = dec.decode();
    let len = ins.len();
    Some((ins, bytes[..len].to_vec()))
}

/// Runtime VM register seed for stream decoding. The VIP/key/handler-base of a
/// virtualized function are CONSTANTS for that function (the bytecode is fixed;
/// only the data it processes varies), so observing them once is sound for an
/// all-inputs decode.
#[derive(Clone, Debug)]
pub struct VmSeed {
    pub regs: Vec<(Register, u64)>,
    /// Observed VM-stack/frame memory `(address, qword)` at the seed dispatch, so
    /// the handlers read real operands instead of zero scratch.
    pub mem: Vec<(u64, u64)>,
    pub dispatch_reg: Register,
    pub vip_reg: Register,
    pub key_reg: Register,
    pub vsp_reg: Register,
}

/// One decoded VM instruction: the handler the shared dispatch jumped to, with the
/// VM state (VIP/key/VSP) observed at that dispatch.
#[derive(Clone, Debug)]
pub struct VmStreamStep {
    pub handler: Va,
    pub vip: u64,
    pub key: u64,
    pub vsp: u64,
}

/// Semantically stream-decode the VM program from the shared dispatch at
/// `dispatch_va`, seeded with the runtime VM register state. Walks
/// handler -> shared dispatch -> handler by EXECUTING each handler's own native
/// decode code, so the self-indexed read `[vip+reg*8]` and data-dependent VIP
/// advance are handled by execution -- no parametric codec needed (the sound
/// realization of codec recovery for VMs the static model cannot parametrize).
///
/// Increment 1: concrete decode. Control flow that depends on symbolic VM-stack
/// DATA (a VM conditional branch) follows the one arm the concrete state selects;
/// branch forking to recover the full VmCfg is the next step.
#[must_use]
pub fn semantic_stream_decode(
    pe: &PeImage<'_>,
    dispatch_va: u64,
    seed: &VmSeed,
    max_handlers: usize,
    max_steps: usize,
) -> Vec<VmStreamStep> {
    let mut e = Exec::new(pe, dispatch_va);
    for &(r, v) in &seed.regs {
        e.set_reg(r, v);
    }
    for &(addr, v) in &seed.mem {
        e.write_mem(addr, 8, v);
    }
    e.rip = dispatch_va;
    let debug = std::env::var("VMPX_STREAM_DEBUG").is_ok();
    let mut steps: Vec<VmStreamStep> = Vec::new();
    let mut total = 0usize;
    while steps.len() < max_handlers {
        let Some((ins, _)) = decode_at(pe, e.rip) else {
            if debug { eprintln!("[stream] decode failed at rip={:#x} after {} steps, {} handlers", e.rip, total, steps.len()); }
            break;
        };
        total += 1;
        if total > max_steps {
            break;
        }
        let flow = ins.flow_control();
        if debug && (total < 60 || total % 500 == 0) {
            eprintln!("[stream] {:#x}: {:?} {:?}", e.rip, flow, ins.mnemonic());
        }
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch => {
                // target of `jmp reg` / `jmp [mem]` = the operand's value.
                let target = e.src(&ins, 0);
                if e.rip == dispatch_va {
                    // the shared VM dispatch: record the handler about to run.
                    let handler = e.reg(seed.dispatch_reg);
                    steps.push(VmStreamStep {
                        handler: Va(handler),
                        vip: e.reg(seed.vip_reg),
                        key: e.reg(seed.key_reg),
                        vsp: e.reg(seed.vsp_reg),
                    });
                    if handler == 0 || pe.optional.image_base.checked_rva_of(Va(handler)).is_none() {
                        if debug { eprintln!("[stream] stop: handler out of image {handler:#x}"); }
                        break;
                    }
                    e.rip = handler;
                } else {
                    // intra-handler computed jump (routes toward the dispatch): follow.
                    if target == 0 || pe.optional.image_base.checked_rva_of(Va(target)).is_none() {
                        if debug { eprintln!("[stream] stop: computed jmp target out of image {target:#x} @{:#x}", e.rip); }
                        break;
                    }
                    e.rip = target;
                }
            }
            FlowControl::IndirectCall => {
                // an indirect call inside a handler (API / helper): push the return
                // address and step over the callee.
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                e.rip = next;
            }
            FlowControl::Return => {
                // VMProtect uses `push target; ret` as a computed jump. Pop it: if
                // the target is in the VM image it is a dispatch, so continue; if it
                // leaves the image it is a real return to native (vmexit).
                let r = e.rsp;
                let target = e.read_mem(r, 8);
                e.rsp = e.rsp.wrapping_add(8);
                if target != 0 && pe.optional.image_base.checked_rva_of(Va(target)).is_some() {
                    e.rip = target;
                } else {
                    if debug { eprintln!("[stream] stop: RET to native {target:#x} after {} handlers", steps.len()); }
                    break;
                }
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let t = ins.near_branch64();
                e.rip = if t != 0 { t } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                e.rip = if taken { ins.near_branch64() } else { next };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let t = ins.near_branch64();
                e.rip = if t != 0 { t } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
    }
    steps
}

/// One recovered VM dispatch from a semantic handler-stream walk: the handler the
/// VM transferred to and the native site that dispatched to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SemanticHandlerStep {
    pub index: usize,
    /// The handler entry the dispatch transferred to.
    pub handler: Va,
    /// The native `jmp reg` / `push;ret` site that performed the dispatch.
    pub dispatch_site: Va,
    /// RSP at the dispatch (a VSP proxy; folds VM-stack depth changes).
    pub vsp: u64,
}

/// Concretely execute a mutation-saturated VM entry from its bootstrap through the
/// handler stream, recovering the sequence of handlers it dispatches to. This is
/// the semantic-decode mode: where the parametric codec cannot be parametrized
/// (perturb/compensate VIP mutation, interleaved junk, call-based decode
/// subroutines), execution of the real bytes resolves every dispatch directly.
///
/// Soundness and scope. The walk is concrete: it executes exactly the native
/// decode the protector emitted, so each recovered handler is the one the VM truly
/// runs for this (input-independent) bytecode -- the same basis as [`VmSeed`] and
/// [`semantic_stream_decode`]. It distinguishes a VM dispatch from an ordinary
/// subroutine return by call-depth balance: a `ret` that unwinds a `call` we
/// entered is intra-handler flow; a `jmp reg` or an unmatched `push target; ret`
/// is a dispatch. A VM data-conditional branch is followed on the one arm the
/// concrete state selects (loops are broken after one iteration via the per-handler
/// visited set), so the result is one concrete path through the handler graph, not
/// a forked full CFG -- labelled accordingly by the caller. It stops at the first
/// out-of-image transfer (vmexit to native) or the handler/step budget.
#[must_use]
pub fn semantic_handler_stream(
    pe: &PeImage<'_>,
    start_rva: Rva,
    max_handlers: usize,
    max_steps: usize,
) -> Vec<SemanticHandlerStep> {
    semantic_handler_stream_seeded(pe, start_rva, max_handlers, max_steps, &[])
}

/// As [`semantic_handler_stream`], but with explicit live-in register seeds
/// (applied after any `VMPX_SEMCFG_SEED_REG` env seeds). Used by the VIP-search
/// sweep to score candidate (VIP/handler-base/key) contexts in-process without
/// per-candidate env mutation.
#[must_use]
pub fn semantic_handler_stream_seeded(
    pe: &PeImage<'_>,
    start_rva: Rva,
    max_handlers: usize,
    max_steps: usize,
    extra_seeds: &[(Register, u64)],
) -> Vec<SemanticHandlerStep> {
    let base = pe.optional.image_base.0;
    let Some(start_va) = base.checked_add(u64::from(start_rva.0)) else {
        return Vec::new();
    };
    let in_image = |va: u64| va != 0 && pe.optional.image_base.checked_rva_of(Va(va)).is_some();
    let debug = std::env::var_os("VMPX_SEMCFG_DEBUG").is_some();
    let mut e = Exec::new(pe, start_va);
    // Hypothesis-testing seed for live-in VM-context registers (e.g. a VIP/base a
    // packer runtime establishes before the entry). `VMPX_SEMCFG_SEED_REG=r8:0x..,
    // rbp:0x..`. Diagnostic only -- a cold static walk never needs it.
    if let Ok(spec) = std::env::var("VMPX_SEMCFG_SEED_REG") {
        for part in spec.split(',') {
            if let Some((name, value)) = part.split_once(':') {
                let v = u64::from_str_radix(value.trim().trim_start_matches("0x"), 16).unwrap_or(0);
                if let Some(reg) = parse_reg(name.trim()) {
                    e.set_reg(reg, v);
                }
            }
        }
    }
    for &(reg, value) in extra_seeds {
        e.set_reg(reg, value);
    }
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps: Vec<SemanticHandlerStep> = Vec::new();
    let mut total = 0usize;
    // Native call-return balance: a `ret` is a VM `push;ret` dispatch only at
    // depth 0 (unmatched); a matched `ret` unwinds a decode subroutine we entered.
    let mut depth: i64 = 0;
    loop {
        if total > max_steps || steps.len() >= max_handlers {
            break;
        }
        let Some((ins, _)) = decode_at(pe, e.rip) else {
            if debug {
                eprintln!("[semcfg] decode failed @ {:#x} after {} handlers", e.rip, steps.len());
            }
            break;
        };
        total += 1;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        let site = e.rip;
        if debug {
            let dbg_n: usize = std::env::var("VMPX_SEMCFG_DEBUG_N")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(60);
            if total <= dbg_n {
                let mem = (0..ins.op_count())
                    .find(|&o| ins.op_kind(o) == OpKind::Memory)
                    .map(|_| {
                        let ea = e.ea(&ins);
                        let img = pe.optional.image_base.checked_rva_of(Va(ea)).is_some();
                        format!(" mem EA={ea:#x} in_image={img}")
                    })
                    .unwrap_or_default();
                eprintln!(
                    "[semtrace {total:>4}] {site:#x} {:<8?} rsp={:#x} r8={:#x} r10={:#x} rbx={:#x} rdx={:#x} rbp={:#x} r9={:#x} d={depth}{mem}",
                    ins.mnemonic(),
                    e.reg(Register::RSP),
                    e.reg(Register::R8),
                    e.reg(Register::R10),
                    e.reg(Register::RBX),
                    e.reg(Register::RDX),
                    e.reg(Register::RBP),
                    e.reg(Register::R9),
                );
            }
        }
        match flow {
            FlowControl::IndirectBranch => {
                // `jmp reg` -- a VM dispatch to the next handler.
                let target = e.src(&ins, 0);
                if !in_image(target) {
                    if debug {
                        eprintln!("[semcfg] jmp out-of-image {target:#x} @ {site:#x}: vmexit");
                    }
                    break;
                }
                steps.push(SemanticHandlerStep {
                    index: steps.len(),
                    handler: Va(target),
                    dispatch_site: Va(site),
                    vsp: e.rsp,
                });
                visited.clear();
                e.rip = target;
            }
            FlowControl::Return => {
                let popped = e.read_mem(e.rsp, 8);
                e.rsp = e.rsp.wrapping_add(8);
                if depth > 0 {
                    // Matched return from a decode subroutine: intra-handler flow.
                    depth -= 1;
                    if !in_image(popped) {
                        break;
                    }
                    e.rip = popped;
                } else {
                    // Unmatched `push target; ret`: a VM dispatch.
                    if !in_image(popped) {
                        if debug {
                            eprintln!("[semcfg] ret out-of-image {popped:#x} @ {site:#x}: vmexit");
                        }
                        break;
                    }
                    steps.push(SemanticHandlerStep {
                        index: steps.len(),
                        handler: Va(popped),
                        dispatch_site: Va(site),
                        vsp: e.rsp,
                    });
                    visited.clear();
                    e.rip = popped;
                }
            }
            FlowControl::IndirectCall => {
                // API / helper call: step over (do not descend into foreign code).
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                e.rip = next;
            }
            FlowControl::Call => {
                // Direct call: a decode subroutine (step in, balanced by its ret) or
                // the `call $+5` PC-relative push idiom. Push the return and descend.
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                if target != 0 && in_image(target) {
                    depth += 1;
                    e.rip = target;
                } else {
                    e.rip = next;
                }
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        if debug && total <= 40 {
            eprintln!("[semcfg] {site:#x} {flow:?} {:?} -> rip={:#x} depth={depth} handlers={}", ins.mnemonic(), e.rip, steps.len());
        }
        visited.insert(e.rip);
    }
    steps
}

/// Execute the bootstrap concretely to its register-indirect dispatch and return
/// the handler address it transfers to. This is the executed ground truth for a
/// handler anchor the static codec model cannot derive -- a bytecode-indexed
/// handler base `lea handler,[opcode*k + const]`, where execution resolves the
/// runtime index that static const-folding cannot. Sound as a per-function
/// constant for the same reason [`VmSeed`] is: the decoded handler stream is fixed
/// (only the data it processes varies), so the first dispatch target is invariant.
///
/// Terminal handling mirrors [`semantic_bootstrap_trace`] exactly so the anchor is
/// resolved at the identical dispatch the trace stops at: `jmp reg` yields the
/// operand value; `push target; ret` yields the pushed target; an indirect call
/// terminal is not a handler dispatch and yields `None`.
pub fn semantic_dispatch_anchor(pe: &PeImage<'_>, start_rva: Rva, max_steps: usize) -> Option<Va> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let in_image = |va: u64| va != 0 && pe.optional.image_base.checked_rva_of(Va(va)).is_some();
    let mut e = Exec::new(pe, start_va);
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let (ins, _) = decode_at(pe, e.rip)?;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch => {
                let target = e.src(&ins, 0);
                return in_image(target).then_some(Va(target));
            }
            FlowControl::Return => {
                let target = e.read_mem(e.rsp, 8);
                return in_image(target).then_some(Va(target));
            }
            FlowControl::IndirectCall => return None,
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Concretely execute the bootstrap from `start_rva` (the entry stub, so its
/// `push seed` seeds the stack) up to `stop_rva` (the encoded VIP load), then read
/// `regs`. The parametric `ConcreteBootstrapMachine` folds only simple arithmetic
/// off the seed; a VM whose VIP is decoded through indexed stack loads / richer
/// memory is resolved here instead. Returns `None` if a dispatch is hit before
/// `stop_rva` or the budget is exhausted.
pub(crate) fn semantic_register_values(
    pe: &PeImage<'_>,
    start_rva: Rva,
    stop_rva: Rva,
    regs: &[Register],
    max_steps: usize,
) -> Option<Vec<(Register, u64)>> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let stop_va = base.checked_add(u64::from(stop_rva.0))?;
    let mut e = Exec::new(pe, start_va);
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        if e.rip == stop_va {
            return Some(regs.iter().map(|&r| (r, e.reg(r))).collect());
        }
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let (ins, _) = decode_at(pe, e.rip)?;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch | FlowControl::Return | FlowControl::IndirectCall => {
                return None;
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Execute the bootstrap at `start_va` to its register-indirect dispatch, breaking
/// any decode loop after one iteration, and return the executed instruction
/// sequence as a [`DirectJumpTrace`] terminating at the `jmp reg` / `ret`.
pub fn semantic_bootstrap_trace(pe: &PeImage<'_>, start_rva: Rva, max_steps: usize) -> Option<DirectJumpTrace> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let mut e = Exec::new(pe, start_va);
    let mut instructions: Vec<DecodedInstruction> = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let (ins, bytes) = decode_at(pe, e.rip)?;
        let rva = Rva(u32::try_from(e.rip.checked_sub(base)?).ok()?);
        instructions.push(DecodedInstruction {
            rva,
            va: Va(e.rip),
            bytes,
            instruction: ins,
        });
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch | FlowControl::Return | FlowControl::IndirectCall => {
                if flow == FlowControl::IndirectBranch
                    && ins.mnemonic() == Mnemonic::Jmp
                    && ins.op_kind(0) == OpKind::Register
                {
                    let reg = ins.op_register(0);
                    if e.rip_regs.contains(&reg.full_register()) {
                        let target = e.reg(reg);
                        if decode_at(pe, target).is_some() && !visited.contains(&target) {
                            e.rip = target;
                            visited.insert(e.rip);
                            continue;
                        }
                    }
                }
                // dispatch terminal: close the fragment.
                let stop_kind = match flow {
                    FlowControl::Return => DirectJumpTraceStopKind::Return,
                    _ => DirectJumpTraceStopKind::IndirectBranch,
                };
                let start = instructions.first().map_or(start_rva, |i| i.rva);
                let end = rva;
                return Some(DirectJumpTrace {
                    entry: start_rva,
                    fragments: vec![DirectJumpFragment {
                        start,
                        end,
                        instructions,
                        next_fragment: None,
                    }],
                    stop: DirectJumpTraceStop {
                        kind: stop_kind,
                        at: rva,
                        direct_target: None,
                        fallthrough: None,
                        detail: Some("semantic-bootstrap".to_owned()),
                    },
                    decoded_instructions: steps,
                    conditional_continuations: Vec::new(),
                });
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                // Break loops: if the flag-decided arm re-enters an executed
                // instruction, take the other (exit) arm instead.
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                // direct call: push return, continue into the target (the bootstrap
                // uses `call $+5` as a PC-relative push; a real call also steps in).
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Evaluates `trace` using the concrete semantic bootstrap executor up to
/// `stop_rva` and returns the architectural register values for `registers`.
pub(crate) fn evaluate_trace_registers(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
    stop_rva: Rva,
    registers: &[Register],
) -> Option<Vec<u64>> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(trace.entry.0))?;
    let mut exec = Exec::new(pe, start_va);
    let mut reached = false;
    for decoded in trace.instructions() {
        if decoded.rva == stop_rva {
            reached = true;
            break;
        }
        let next = decoded.va.0.wrapping_add(decoded.bytes.len() as u64);
        exec.exec_data(&decoded.instruction, next);
    }
    if !reached {
        return None;
    }
    Some(registers.iter().map(|&reg| exec.reg(reg)).collect())
}

#[derive(Clone)]
pub(crate) struct HandlerTaintExec<'a> {
    pub(crate) exec: Exec<'a>,
    known_regs: HashSet<Register>,
    known_mem: HashSet<u64>,
    flags_known: bool,
    cf_known: bool,
}

impl<'a> HandlerTaintExec<'a> {
    pub(crate) fn new(pe: &'a PeImage<'a>, start_va: u64) -> Self {
        Self {
            exec: Exec::new(pe, start_va),
            known_regs: HashSet::from([Register::RSP]),
            known_mem: HashSet::new(),
            flags_known: false,
            cf_known: false,
        }
    }

    pub(crate) fn known_cond(&self, cc: iced_x86::ConditionCode) -> Option<bool> {
        if self.flags_known
            || (matches!(cc, iced_x86::ConditionCode::b | iced_x86::ConditionCode::ae)
                && self.cf_known)
        {
            Some(self.exec.cond(cc))
        } else {
            None
        }
    }

    fn reg_known(&self, r: Register) -> bool {
        r == Register::None || self.known_regs.contains(&r.full_register())
    }

    fn mem_bytes_known(&self, va: u64, sz: u32) -> bool {
        (0..u64::from(sz)).all(|i| self.known_mem.contains(&va.wrapping_add(i)))
    }

    fn mark_mem(&mut self, va: u64, sz: u32, known: bool) {
        for i in 0..u64::from(sz) {
            let addr = va.wrapping_add(i);
            if known {
                self.known_mem.insert(addr);
            } else {
                self.known_mem.remove(&addr);
            }
        }
    }

    pub(crate) fn step_data(&mut self, ins: &Instruction, next: u64) -> bool {
        use iced_x86::{OpAccess, UsedMemory};
        let mut factory = iced_x86::InstructionInfoFactory::new();
        let info = factory.info(ins);
        let regs_ok = info
            .used_registers()
            .iter()
            .filter(|u| {
                matches!(
                    u.access(),
                    OpAccess::Read
                        | OpAccess::ReadWrite
                        | OpAccess::CondRead
                        | OpAccess::ReadCondWrite
                )
            })
            .all(|u| self.reg_known(u.register()));
        let mem_ea = if ins.memory_base() != Register::None
            || ins.memory_index() != Register::None
            || ins.is_ip_rel_memory_operand()
        {
            Some(self.exec.ea(ins))
        } else {
            None
        };
        let mems_ok = info
            .used_memory()
            .iter()
            .filter(|m: &&UsedMemory| {
                matches!(
                    m.access(),
                    OpAccess::Read
                        | OpAccess::ReadWrite
                        | OpAccess::CondRead
                        | OpAccess::ReadCondWrite
                )
            })
            .all(|m| {
                let sz = u32::try_from(m.memory_size().size()).unwrap_or(8);
                if ins.is_ip_rel_memory_operand() {
                    self.exec.image_read(ins.ip_rel_memory_address(), sz).is_some()
                } else {
                    self.reg_known(m.base())
                        && self.reg_known(m.index())
                        && mem_ea.is_some_and(|ea| self.mem_bytes_known(ea, sz))
                }
            });
        let self_zero = matches!(ins.mnemonic(), Mnemonic::Xor | Mnemonic::Sub)
            && ins.op_count() >= 2
            && ins.op0_kind() == OpKind::Register
            && ins.op1_kind() == OpKind::Register
            && ins.op0_register() == ins.op1_register();
        let lea_ok = ins.mnemonic() == Mnemonic::Lea
            && self.reg_known(ins.memory_base())
            && self.reg_known(ins.memory_index());
        let all_inputs_known = if ins.mnemonic() == Mnemonic::Lea {
            lea_ok
        } else if self_zero {
            true
        } else {
            regs_ok && mems_ok
        };

        let reads_flags = ins.rflags_read() != 0;
        let writes_flags = ins.rflags_modified() != 0;
        let reads_cf = (ins.rflags_read() & iced_x86::RflagsBits::CF) != 0
            && !matches!(
                ins.mnemonic(),
                Mnemonic::Rol
                    | Mnemonic::Ror
                    | Mnemonic::Shl
                    | Mnemonic::Sal
                    | Mnemonic::Shr
                    | Mnemonic::Sar
            );
        let writes_cf = (ins.rflags_modified() & iced_x86::RflagsBits::CF) != 0;
        let old_rsp = self.exec.rsp;
        self.exec.exec_data(ins, next);

        if ins.mnemonic() == Mnemonic::Popfq {
            let mem_ok = self.mem_bytes_known(old_rsp, 8);
            self.flags_known = mem_ok;
            self.cf_known = mem_ok;
        } else {
            if writes_flags {
                self.flags_known = all_inputs_known && (!reads_flags || self.flags_known);
            }
            if writes_cf {
                self.cf_known = all_inputs_known && (!reads_cf || self.cf_known);
            }
        }

        match ins.mnemonic() {
            Mnemonic::Push => {
                self.mark_mem(self.exec.rsp, 8, all_inputs_known);
            }
            Mnemonic::Pushfq => {
                self.mark_mem(self.exec.rsp, 8, self.flags_known);
            }
            Mnemonic::Call => {
                self.mark_mem(self.exec.rsp, 8, true);
            }
            Mnemonic::Pop if ins.op0_kind() == OpKind::Register => {
                let k = self.mem_bytes_known(old_rsp, 8);
                let dst = ins.op0_register().full_register();
                if dst != Register::RSP {
                    if k {
                        self.known_regs.insert(dst);
                    } else {
                        self.known_regs.remove(&dst);
                    }
                }
            }
            _ => {
                for u in info.used_registers() {
                    if matches!(
                        u.access(),
                        OpAccess::Write
                            | OpAccess::CondWrite
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    ) {
                        let dst = u.register().full_register();
                        if dst != Register::RSP {
                            if all_inputs_known {
                                self.known_regs.insert(dst);
                            } else {
                                self.known_regs.remove(&dst);
                            }
                        }
                    }
                }
                if let Some(ea) = mem_ea {
                    for m in info.used_memory() {
                        if matches!(
                            m.access(),
                            OpAccess::Write
                                | OpAccess::CondWrite
                                | OpAccess::ReadWrite
                                | OpAccess::ReadCondWrite
                        ) {
                            let sz = u32::try_from(m.memory_size().size()).unwrap_or(8);
                            self.mark_mem(ea, sz, all_inputs_known);
                        }
                    }
                }
            }
        }
        all_inputs_known
    }
}

#[derive(Default)]
pub(crate) struct TraceSemanticFacts {
    pub(crate) known_cf: std::collections::BTreeMap<Rva, bool>,
    pub(crate) known_regs_before:
        std::collections::BTreeMap<Rva, std::collections::BTreeMap<Register, u64>>,
    pub(crate) const_ops: std::collections::BTreeSet<Rva>,
}

/// Computes provably-constant incoming `CF` flags and register values at each
/// instruction in `trace` using `HandlerTaintExec`.
pub(crate) fn analyze_trace_facts(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
) -> TraceSemanticFacts {
    let mut facts = TraceSemanticFacts::default();
    let Some(start_va) = pe
        .optional
        .image_base
        .0
        .checked_add(u64::from(trace.entry.0))
    else {
        return facts;
    };
    let mut state = HandlerTaintExec::new(pe, start_va);
    for decoded in trace.instructions() {
        if state.cf_known {
            facts.known_cf.insert(decoded.rva, state.exec.cf);
        }
        let mut regs = std::collections::BTreeMap::new();
        for &r in &state.known_regs {
            if r != Register::RSP {
                regs.insert(r, state.exec.reg(r));
            }
        }
        if !regs.is_empty() {
            facts.known_regs_before.insert(decoded.rva, regs);
        }
        let next = decoded.va.0.wrapping_add(decoded.bytes.len() as u64);
        if state.step_data(&decoded.instruction, next) {
            facts.const_ops.insert(decoded.rva);
        }
    }
    facts
}

/// Returns a map of RVA -> known incoming `CF` flag for instructions in `trace`
/// where `CF` is provably constant from prior handler-internal computations.
pub(crate) fn trace_known_cf(
    pe: &PeImage<'_>,
    trace: &DirectJumpTrace,
) -> std::collections::BTreeMap<Rva, bool> {
    analyze_trace_facts(pe, trace).known_cf
}

/// Traces a VM handler from `start_rva` while folding provably-constant
/// opaque conditional branches (e.g. `jnp`/`jp` driven by constant stack-slot
/// arithmetic), stopping at real data-dependent branches or indirect dispatch.
#[allow(clippy::too_many_lines)]
pub(crate) fn semantic_handler_trace(
    pe: &PeImage<'_>,
    start_rva: Rva,
    max_steps: usize,
) -> Option<DirectJumpTrace> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let mut state = HandlerTaintExec::new(pe, start_va);
    let mut instructions: Vec<DecodedInstruction> = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();

    for steps in 1..=max_steps {
        let (ins, bytes) = decode_at(pe, state.exec.rip)?;
        let rva = Rva(u32::try_from(state.exec.rip.checked_sub(base)?).ok()?);
        instructions.push(DecodedInstruction {
            rva,
            va: Va(state.exec.rip),
            bytes,
            instruction: ins,
        });
        let flow = ins.flow_control();
        let next = state.exec.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch | FlowControl::Return | FlowControl::IndirectCall => {
                if flow == FlowControl::IndirectBranch
                    && ins.op0_kind() == OpKind::Register
                    && state.reg_known(ins.op0_register())
                {
                    let target = state.exec.reg(ins.op0_register());
                    if pe.optional.image_base.checked_rva_of(Va(target)).is_some()
                        && !visited.contains(&target)
                    {
                        visited.insert(target);
                        state.exec.rip = target;
                        continue;
                    }
                }
                let stop_kind = match flow {
                    FlowControl::Return => DirectJumpTraceStopKind::Return,
                    _ => DirectJumpTraceStopKind::IndirectBranch,
                };
                let start = instructions.first().map_or(start_rva, |i| i.rva);
                return Some(DirectJumpTrace {
                    entry: start_rva,
                    fragments: vec![DirectJumpFragment {
                        start,
                        end: rva,
                        instructions,
                        next_fragment: None,
                    }],
                    stop: DirectJumpTraceStop {
                        kind: stop_kind,
                        at: rva,
                        direct_target: None,
                        fallthrough: None,
                        detail: Some("semantic-handler".to_owned()),
                    },
                    decoded_instructions: steps,
                    conditional_continuations: Vec::new(),
                });
            }
            FlowControl::ConditionalBranch => {
                let target = ins.near_branch64();
                let next_va = if target == next {
                    next
                } else if state.flags_known {
                    if state.exec.cond(ins.condition_code()) {
                        target
                    } else {
                        next
                    }
                } else {
                    let start = instructions.first().map_or(start_rva, |i| i.rva);
                    return Some(DirectJumpTrace {
                        entry: start_rva,
                        fragments: vec![DirectJumpFragment {
                            start,
                            end: rva,
                            instructions,
                            next_fragment: None,
                        }],
                        stop: DirectJumpTraceStop {
                            kind: DirectJumpTraceStopKind::ConditionalBranch,
                            at: rva,
                            direct_target: pe
                                .optional
                                .image_base
                                .checked_rva_of(Va(target)),
                            fallthrough: pe
                                .optional
                                .image_base
                                .checked_rva_of(Va(next)),
                            detail: Some("semantic-handler".to_owned()),
                        },
                        decoded_instructions: steps,
                        conditional_continuations: Vec::new(),
                    });
                };
                if visited.contains(&next_va) {
                    return None;
                }
                visited.insert(next_va);
                state.exec.rip = next_va;
                continue;
            }
            _ => {}
        }

        state.step_data(&ins, next);

        state.exec.rip = match flow {
            FlowControl::UnconditionalBranch | FlowControl::Call => {
                let target = ins.near_branch64();
                if target != 0 { target } else { next }
            }
            _ => next,
        };
    }
    None
}

pub(crate) struct TransitionTraceEval {
    pub regs: std::collections::BTreeMap<Register, u64>,
    pub new_vsp_candidates: Vec<Register>,
}

pub(crate) fn evaluate_transition_trace(
    pe: &PeImage<'_>,
    entry_rva: Rva,
    trace: &DirectJumpTrace,
    old_vsp: Register,
    popped_target: u64,
) -> TransitionTraceEval {
    const SYNTHETIC_VSP: u64 = 0x7FFF_0000_0000;
    const GPRS: [Register; 16] = [
        Register::RAX,
        Register::RBX,
        Register::RCX,
        Register::RDX,
        Register::RSI,
        Register::RDI,
        Register::RBP,
        Register::RSP,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    let entry_va = pe.optional.image_base.0.wrapping_add(u64::from(entry_rva.0));
    let mut exec = Exec::new(pe, entry_va);
    exec.set_reg(old_vsp, SYNTHETIC_VSP);
    exec.write_mem(SYNTHETIC_VSP, 8, popped_target);
    for di in trace.instructions() {
        let ins = &di.instruction;
        exec.exec_data(ins, ins.next_ip());
    }
    let mut regs = std::collections::BTreeMap::new();
    let mut new_vsp_candidates = Vec::new();
    for gpr in GPRS {
        let val = exec.reg(gpr);
        regs.insert(gpr, val);
        if gpr != Register::RSP && val == SYNTHETIC_VSP.wrapping_add(8) {
            new_vsp_candidates.push(gpr);
        }
    }
    TransitionTraceEval {
        regs,
        new_vsp_candidates,
    }
}
