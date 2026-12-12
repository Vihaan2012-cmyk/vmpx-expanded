//! Constraint-free symbolic handler evaluator and semantic classifier
//! (Pushan-style symbolic I/O summary over a handler's trace).
//!
//! Executes a single handler trace symbolically from entry to `semantic_end`
//! with symbolic `VSP`, `ContextBase (RSP)`, `Operand`, and `VmStack` cells,
//! folding constant stack/register obfuscations and normalizing algebraic
//! patterns (e.g. `not(a | b)` == `~a & ~b` == `NOR`, `lea reg,[rsp+op+0x28]`)
//! into canonical `(VmHandlerSemantic, widths, stack_delta, flags_effect)`.

use std::collections::BTreeMap;

use iced_x86::{Instruction, Mnemonic, OpKind, Register};
use vmpx_disasm::DirectJumpTrace;

use crate::dispatch_extract::{canonical, signed_immediate};
use crate::effect_extract::HandlerEffectRoles;
use crate::model::{EffectKnowledge, VmHandlerSemantic};
use crate::{BitWidth, HandlerRegisterRoles, ResizeOp};
use crate::semantic_bootstrap::TraceSemanticFacts;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SymBinOp {
    Add,
    Sub,
    Mul,
    Imul,
    DivQuot,
    DivRem,
    And,
    Or,
    Xor,
    Nor,
    Nand,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
    Shld,
    Shrd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SymUnOp {
    Not,
    Neg,
    Zext(BitWidth),
    Sext(BitWidth),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SymVal {
    Const(u64),
    VspBase(i64),
    CtxBase(i64),
    Operand(BitWidth),
    CtxSlotAddr(i64),
    VspLoad {
        offset: i64,
        width: BitWidth,
    },
    CtxLoad {
        width: BitWidth,
    },
    ExtLoad {
        addr: Box<SymVal>,
        width: BitWidth,
        gs: bool,
    },
    FlagsOf(Box<SymVal>),
    Binary {
        op: SymBinOp,
        left: Box<SymVal>,
        right: Box<SymVal>,
        width: BitWidth,
    },
    DoubleShift {
        left: bool,
        dest: Box<SymVal>,
        src: Box<SymVal>,
        count: Box<SymVal>,
        width: BitWidth,
    },
    Unary {
        op: SymUnOp,
        val: Box<SymVal>,
        width: BitWidth,
    },
    Rdtsc,
    Unknown(u32),
}

#[derive(Clone, Debug)]
pub(crate) struct SymbolicHandlerClassification {
    pub semantic: VmHandlerSemantic,
    pub input_width: Option<BitWidth>,
    pub operation_width: Option<BitWidth>,
    pub resize: Option<ResizeOp>,
    pub stack_delta: Option<i32>,
    pub flags_effect: EffectKnowledge,
    pub evidence: String,
}

fn width_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn bit_width_of_bytes(bytes: usize) -> Option<BitWidth> {
    u32::try_from(bytes).ok().and_then(BitWidth::from_bytes)
}

fn signed_disp(ins: &Instruction) -> i64 {
    i64::from_ne_bytes(ins.memory_displacement64().to_ne_bytes())
}

struct SymMachine<'a> {
    regs: BTreeMap<Register, SymVal>,
    vsp_mem: BTreeMap<i64, (SymVal, BitWidth)>,
    ctx_writes: Vec<(SymVal, BitWidth)>,
    ext_writes: Vec<(SymVal, SymVal, BitWidth)>,
    scratch_bytes: BTreeMap<i64, Option<u8>>,
    scratch_qwords: BTreeMap<i64, SymVal>,
    last_flags: Option<SymVal>,
    next_unknown: u32,
    facts: &'a TraceSemanticFacts,
    saw_rdtsc: bool,
    saw_cpuid: bool,
    saw_popfq: bool,
}

impl<'a> SymMachine<'a> {
    fn new(
        roles: HandlerEffectRoles,
        dispatch_roles: HandlerRegisterRoles,
        facts: &'a TraceSemanticFacts,
    ) -> Self {
        let mut regs = BTreeMap::new();
        regs.insert(canonical(roles.vsp), SymVal::VspBase(0));
        regs.insert(canonical(roles.context_base), SymVal::CtxBase(0));
        let _ = dispatch_roles;
        Self {
            regs,
            vsp_mem: BTreeMap::new(),
            ctx_writes: Vec::new(),
            ext_writes: Vec::new(),
            scratch_bytes: BTreeMap::new(),
            scratch_qwords: BTreeMap::new(),
            last_flags: None,
            next_unknown: 1,
            facts,
            saw_rdtsc: false,
            saw_cpuid: false,
            saw_popfq: false,
        }
    }

    fn fresh_unknown(&mut self) -> SymVal {
        let id = self.next_unknown;
        self.next_unknown += 1;
        SymVal::Unknown(id)
    }

    fn read_reg(&mut self, r: Register) -> SymVal {
        if r == Register::None {
            return SymVal::Const(0);
        }
        let full = canonical(r);
        let base = match self.regs.get(&full).cloned() {
            Some(v) => v,
            None => {
                let u = self.fresh_unknown();
                self.regs.insert(full, u.clone());
                u
            }
        };
        let sz = r.size();
        if sz == 8 {
            return base;
        }
        let bits = u32::try_from(sz * 8).unwrap_or(64);
        match base {
            SymVal::Const(c) => {
                let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH)
                {
                    8
                } else {
                    0
                };
                SymVal::Const((c >> shift) & width_mask(bits))
            }
            SymVal::Operand(w) if w.bytes() as usize <= sz => SymVal::Operand(w),
            SymVal::VspLoad { offset, width } if width.bytes() as usize == sz => {
                SymVal::VspLoad { offset, width }
            }
            SymVal::CtxLoad { width } if width.bytes() as usize == sz => SymVal::CtxLoad { width },
            SymVal::ExtLoad { addr, width, gs } if width.bytes() as usize == sz => {
                SymVal::ExtLoad { addr, width, gs }
            }
            other => other,
        }
    }

    fn write_reg(&mut self, r: Register, val: SymVal) {
        let full = canonical(r);
        let sz = r.size();
        if sz >= 4 {
            let masked = if sz == 4 {
                match val {
                    SymVal::Const(c) => SymVal::Const(c & u64::from(u32::MAX)),
                    other => other,
                }
            } else {
                val
            };
            self.regs.insert(full, masked);
        } else {
            // Preserve upper bytes for sub-32-bit writes unless constant-folded.
            let bits = u32::try_from(sz * 8).unwrap_or(16);
            let mask = width_mask(bits);
            let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH) {
                8
            } else {
                0
            };
            match (self.regs.get(&full).cloned(), val.clone()) {
                (Some(SymVal::Const(prev)), SymVal::Const(v)) => {
                    let lane = mask << shift;
                    self.regs
                        .insert(full, SymVal::Const((prev & !lane) | ((v << shift) & lane)));
                }
                _ if shift == 0 => {
                    self.regs.insert(full, val);
                }
                _ => {
                    let u = self.fresh_unknown();
                    self.regs.insert(full, u);
                }
            }
        }
    }

    fn eval_ea(&mut self, ins: &Instruction) -> SymVal {
        let base = if ins.memory_base() == Register::None {
            SymVal::Const(0)
        } else {
            self.read_reg(ins.memory_base())
        };
        let index = if ins.memory_index() == Register::None {
            SymVal::Const(0)
        } else {
            let idx = self.read_reg(ins.memory_index());
            let scale = i64::from(ins.memory_index_scale());
            match idx {
                SymVal::Const(c) => SymVal::Const((c as i64).wrapping_mul(scale) as u64),
                other if scale == 1 => other,
                other => SymVal::Binary {
                    op: SymBinOp::Mul,
                    left: Box::new(other),
                    right: Box::new(SymVal::Const(scale as u64)),
                    width: BitWidth::W64,
                },
            }
        };
        let disp = signed_disp(ins);
        let sum = sym_add(base, index, BitWidth::W64);
        sym_add(sum, SymVal::Const(disp as u64), BitWidth::W64)
    }

    fn read_mem(&mut self, addr: SymVal, width: BitWidth, gs: bool) -> SymVal {
        if !gs {
            match &addr {
                SymVal::VspBase(off) => {
                    if let Some((v, w)) = self.vsp_mem.get(off)
                        && *w == width
                    {
                        return v.clone();
                    }
                    return SymVal::VspLoad {
                        offset: *off,
                        width,
                    };
                }
                SymVal::CtxBase(off) => {
                    let mut out = 0u64;
                    let mut all_const = true;
                    for i in 0..i64::from(width.bytes()) {
                        match self.scratch_bytes.get(&(off + i)) {
                            Some(Some(b)) => out |= u64::from(*b) << (i * 8),
                            _ => {
                                all_const = false;
                                break;
                            }
                        }
                    }
                    if all_const {
                        return SymVal::Const(out);
                    }
                    if width == BitWidth::W64
                        && let Some(sym) = self.scratch_qwords.get(off)
                    {
                        return sym.clone();
                    }
                    return self.fresh_unknown();
                }
                SymVal::CtxSlotAddr(_) => {
                    return SymVal::CtxLoad { width };
                }
                _ => {}
            }
        }
        SymVal::ExtLoad {
            addr: Box::new(addr),
            width,
            gs,
        }
    }

    fn write_mem(&mut self, addr: SymVal, val: SymVal, width: BitWidth) {
        match addr {
            SymVal::VspBase(off) => {
                self.vsp_mem.insert(off, (val, width));
            }
            SymVal::CtxBase(off) => {
                let c = match &val {
                    SymVal::Const(v) => Some(*v),
                    _ => None,
                };
                for i in 0..i64::from(width.bytes()) {
                    let byte = c.map(|v| ((v >> (i * 8)) & 0xff) as u8);
                    self.scratch_bytes.insert(off + i, byte);
                }
                if width == BitWidth::W64 && c.is_none() {
                    self.scratch_qwords.insert(off, val);
                } else {
                    self.scratch_qwords.remove(&off);
                }
            }
            SymVal::CtxSlotAddr(_) => {
                self.ctx_writes.push((val, width));
            }
            other => {
                self.ext_writes.push((other, val, width));
            }
        }
    }

    fn read_op(&mut self, ins: &Instruction, op: u32, gs: bool) -> SymVal {
        match ins.op_kind(op) {
            OpKind::Register => self.read_reg(ins.op_register(op)),
            OpKind::Memory => {
                let ea = self.eval_ea(ins);
                let w = bit_width_of_bytes(ins.memory_size().size()).unwrap_or(BitWidth::W64);
                self.read_mem(ea, w, gs)
            }
            _ => signed_immediate(ins, op)
                .map_or_else(|| self.fresh_unknown(), |v| SymVal::Const(v as u64)),
        }
    }

    fn write_op0(&mut self, ins: &Instruction, val: SymVal) {
        match ins.op0_kind() {
            OpKind::Register => self.write_reg(ins.op0_register(), val),
            OpKind::Memory => {
                let ea = self.eval_ea(ins);
                let w = bit_width_of_bytes(ins.memory_size().size()).unwrap_or(BitWidth::W64);
                self.write_mem(ea, val, w);
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step(&mut self, ins: &Instruction, rva: crate::Rva, next_va: u64, roles: HandlerEffectRoles) {
        let gs = ins.segment_prefix() == Register::GS;
        let known_cf = self.facts.known_cf.get(&rva).copied();
        if let Some(known) = self.facts.known_regs_before.get(&rva) {
            for (&reg, &val) in known {
                if canonical(reg) != canonical(roles.vsp)
                    && canonical(reg) != canonical(roles.context_base)
                    && !matches!(
                        self.regs.get(&canonical(reg)),
                        Some(SymVal::Operand(_))
                    )
                {
                    self.regs.insert(canonical(reg), SymVal::Const(val));
                }
            }
        }
        let w0 = match ins.op0_kind() {
            OpKind::Register => bit_width_of_bytes(ins.op0_register().size()),
            OpKind::Memory => bit_width_of_bytes(ins.memory_size().size()),
            _ => None,
        }
        .unwrap_or(BitWidth::W64);

        match ins.mnemonic() {
            Mnemonic::Mov => {
                let v = self.read_op(ins, 1, gs);
                self.write_op0(ins, v);
            }
            Mnemonic::Movzx => {
                let src_w = match ins.op1_kind() {
                    OpKind::Register => bit_width_of_bytes(ins.op1_register().size()),
                    OpKind::Memory => bit_width_of_bytes(ins.memory_size().size()),
                    _ => None,
                }
                .unwrap_or(w0);
                let v = self.read_op(ins, 1, gs);
                let res = match v {
                    SymVal::Const(c) => SymVal::Const(c & width_mask(src_w.bits())),
                    other if src_w.bits() < w0.bits() => SymVal::Unary {
                        op: SymUnOp::Zext(src_w),
                        val: Box::new(other),
                        width: w0,
                    },
                    other => other,
                };
                self.write_op0(ins, res);
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let src_w = match ins.op1_kind() {
                    OpKind::Register => bit_width_of_bytes(ins.op1_register().size()),
                    OpKind::Memory => bit_width_of_bytes(ins.memory_size().size()),
                    _ => None,
                }
                .unwrap_or(w0);
                let v = self.read_op(ins, 1, gs);
                let res = match v {
                    SymVal::Const(c) => {
                        let bits = src_w.bits();
                        let mask = width_mask(bits);
                        let sign = 1u64 << (bits - 1);
                        let sext = if c & sign != 0 { c | !mask } else { c & mask };
                        SymVal::Const(sext)
                    }
                    other if src_w.bits() < w0.bits() => SymVal::Unary {
                        op: SymUnOp::Sext(src_w),
                        val: Box::new(other),
                        width: w0,
                    },
                    other => other,
                };
                self.write_op0(ins, res);
            }
            Mnemonic::Lea if ins.op0_kind() == OpKind::Register => {
                let ea = self.eval_ea(ins);
                self.write_reg(ins.op0_register(), ea);
            }
            Mnemonic::Push => {
                let v = self.read_op(ins, 0, gs);
                let rsp = self.read_reg(roles.context_base);
                let new_rsp = sym_add(rsp, SymVal::Const((-8i64) as u64), BitWidth::W64);
                self.write_reg(roles.context_base, new_rsp.clone());
                self.write_mem(new_rsp, v, BitWidth::W64);
            }
            Mnemonic::Pop => {
                let rsp = self.read_reg(roles.context_base);
                let v = self.read_mem(rsp.clone(), BitWidth::W64, false);
                let new_rsp = sym_add(rsp, SymVal::Const(8), BitWidth::W64);
                self.write_reg(roles.context_base, new_rsp);
                self.write_op0(ins, v);
            }
            Mnemonic::Pushfq => {
                let rsp = self.read_reg(roles.context_base);
                let new_rsp = sym_add(rsp, SymVal::Const((-8i64) as u64), BitWidth::W64);
                self.write_reg(roles.context_base, new_rsp.clone());
                let f = self.last_flags.clone().unwrap_or_else(|| self.fresh_unknown());
                self.write_mem(new_rsp, f, BitWidth::W64);
            }
            Mnemonic::Popfq => {
                self.saw_popfq = true;
                let rsp = self.read_reg(roles.context_base);
                let new_rsp = sym_add(rsp, SymVal::Const(8), BitWidth::W64);
                self.write_reg(roles.context_base, new_rsp);
            }
            Mnemonic::Call => {
                let rsp = self.read_reg(roles.context_base);
                let new_rsp = sym_add(rsp, SymVal::Const((-8i64) as u64), BitWidth::W64);
                self.write_reg(roles.context_base, new_rsp.clone());
                self.write_mem(new_rsp, SymVal::Const(next_va), BitWidth::W64);
            }
            Mnemonic::Add | Mnemonic::Adc => {
                let a = self.read_op(ins, 0, gs);
                let b = self.read_op(ins, 1, gs);
                let b = if ins.mnemonic() == Mnemonic::Adc {
                    let cf = u64::from(known_cf.unwrap_or(false));
                    sym_add(b, SymVal::Const(cf), w0)
                } else {
                    b
                };
                let res = sym_add(a, b, w0);
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Sub | Mnemonic::Sbb => {
                let a = self.read_op(ins, 0, gs);
                let b = self.read_op(ins, 1, gs);
                let b = if ins.mnemonic() == Mnemonic::Sbb {
                    let cf = u64::from(known_cf.unwrap_or(false));
                    sym_add(b, SymVal::Const(cf), w0)
                } else {
                    b
                };
                let res = sym_sub(a, b, w0);
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
                let a = self.read_op(ins, 0, gs);
                let b = self.read_op(ins, 1, gs);
                let res = match ins.mnemonic() {
                    Mnemonic::And => sym_and(a, b, w0),
                    Mnemonic::Or => sym_or(a, b, w0),
                    _ => sym_xor(a, b, w0),
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Not => {
                let a = self.read_op(ins, 0, gs);
                let res = sym_not(a, w0);
                self.write_op0(ins, res);
            }
            Mnemonic::Bswap => {
                let a = self.read_op(ins, 0, gs);
                let res = match a {
                    SymVal::Const(c) => {
                        let swapped = if w0 == BitWidth::W32 {
                            u64::from((c as u32).swap_bytes())
                        } else {
                            c.swap_bytes()
                        };
                        SymVal::Const(swapped)
                    }
                    _ => self.fresh_unknown(),
                };
                self.write_op0(ins, res);
            }
            Mnemonic::Neg => {
                let a = self.read_op(ins, 0, gs);
                let res = match a {
                    SymVal::Const(c) => SymVal::Const((0u64.wrapping_sub(c)) & width_mask(w0.bits())),
                    other => SymVal::Unary {
                        op: SymUnOp::Neg,
                        val: Box::new(other),
                        width: w0,
                    },
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Inc | Mnemonic::Dec => {
                let a = self.read_op(ins, 0, gs);
                let res = if ins.mnemonic() == Mnemonic::Inc {
                    sym_add(a, SymVal::Const(1), w0)
                } else {
                    sym_sub(a, SymVal::Const(1), w0)
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror => {
                let a = self.read_op(ins, 0, gs);
                let b = self.read_op(ins, 1, gs);
                let op = match ins.mnemonic() {
                    Mnemonic::Shl | Mnemonic::Sal => SymBinOp::Shl,
                    Mnemonic::Shr => SymBinOp::Shr,
                    Mnemonic::Sar => SymBinOp::Sar,
                    Mnemonic::Rol => SymBinOp::Rol,
                    _ => SymBinOp::Ror,
                };
                let res = match (&a, &b) {
                    (SymVal::Const(x), SymVal::Const(y)) => {
                        let bits = w0.bits();
                        let mask = width_mask(bits);
                        let x = *x & mask;
                        let n = u32::try_from(*y & if bits == 64 { 63 } else { 31 }).unwrap_or(0);
                        let v = match op {
                            SymBinOp::Shl => (x << n) & mask,
                            SymBinOp::Shr => x >> n,
                            SymBinOp::Sar => {
                                let sign = 1u64 << (bits - 1);
                                let sx = if x & sign != 0 { x | !mask } else { x };
                                (((sx as i64) >> n) as u64) & mask
                            }
                            SymBinOp::Rol => {
                                let rn = n % bits;
                                if rn == 0 { x } else { ((x << rn) | (x >> (bits - rn))) & mask }
                            }
                            SymBinOp::Ror => {
                                let rn = n % bits;
                                if rn == 0 { x } else { ((x >> rn) | (x << (bits - rn))) & mask }
                            }
                            _ => unreachable!(),
                        };
                        SymVal::Const(v)
                    }
                    _ => SymVal::Binary {
                        op,
                        left: Box::new(a),
                        right: Box::new(b),
                        width: w0,
                    },
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Shld | Mnemonic::Shrd => {
                let d = self.read_op(ins, 0, gs);
                let s = self.read_op(ins, 1, gs);
                let c = self.read_op(ins, 2, gs);
                let res = SymVal::DoubleShift {
                    left: ins.mnemonic() == Mnemonic::Shld,
                    dest: Box::new(d),
                    src: Box::new(s),
                    count: Box::new(c),
                    width: w0,
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(res.clone())));
                self.write_op0(ins, res);
            }
            Mnemonic::Mul | Mnemonic::Imul if ins.op_count() == 1 => {
                let op0 = self.read_op(ins, 0, gs);
                let acc_reg = match w0 {
                    BitWidth::W8 => Register::AL,
                    BitWidth::W16 => Register::AX,
                    BitWidth::W32 => Register::EAX,
                    BitWidth::W64 => Register::RAX,
                };
                let acc = self.read_reg(acc_reg);
                let op = if ins.mnemonic() == Mnemonic::Imul {
                    SymBinOp::Imul
                } else {
                    SymBinOp::Mul
                };
                let prod = SymVal::Binary {
                    op,
                    left: Box::new(acc),
                    right: Box::new(op0),
                    width: w0,
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(prod.clone())));
                let (hi_reg, lo_reg) = match w0 {
                    BitWidth::W16 => (Register::DX, Register::AX),
                    BitWidth::W32 => (Register::EDX, Register::EAX),
                    BitWidth::W64 => (Register::RDX, Register::RAX),
                    BitWidth::W8 => (Register::AH, Register::AL),
                };
                self.write_reg(lo_reg, prod.clone());
                self.write_reg(hi_reg, prod);
            }
            Mnemonic::Div if ins.op_count() == 1 => {
                let divisor = self.read_op(ins, 0, gs);
                let (hi_reg, lo_reg) = match w0 {
                    BitWidth::W16 => (Register::DX, Register::AX),
                    BitWidth::W32 => (Register::EDX, Register::EAX),
                    BitWidth::W64 => (Register::RDX, Register::RAX),
                    BitWidth::W8 => (Register::AH, Register::AL),
                };
                let lo = self.read_reg(lo_reg);
                let quot = SymVal::Binary {
                    op: SymBinOp::DivQuot,
                    left: Box::new(lo.clone()),
                    right: Box::new(divisor.clone()),
                    width: w0,
                };
                let rem = SymVal::Binary {
                    op: SymBinOp::DivRem,
                    left: Box::new(lo),
                    right: Box::new(divisor),
                    width: w0,
                };
                self.last_flags = Some(SymVal::FlagsOf(Box::new(quot.clone())));
                self.write_reg(lo_reg, quot);
                self.write_reg(hi_reg, rem);
            }
            Mnemonic::Rdtsc => {
                self.saw_rdtsc = true;
                self.write_reg(Register::EAX, SymVal::Rdtsc);
                self.write_reg(Register::EDX, SymVal::Rdtsc);
            }
            Mnemonic::Cpuid => {
                self.saw_cpuid = true;
                for r in [Register::EAX, Register::EBX, Register::ECX, Register::EDX] {
                    let u = self.fresh_unknown();
                    self.write_reg(r, u);
                }
            }
            Mnemonic::Xchg => {
                let a = self.read_op(ins, 0, gs);
                let b = self.read_op(ins, 1, gs);
                self.write_op0(ins, b);
                if ins.op1_kind() == OpKind::Register {
                    self.write_reg(ins.op1_register(), a);
                }
            }
            _ => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = ins.op0_register();
                    if canonical(dst) != canonical(roles.context_base) {
                        let u = self.fresh_unknown();
                        self.write_reg(dst, u);
                    }
                }
            }
        }
    }
}

fn sym_add(a: SymVal, b: SymVal, width: BitWidth) -> SymVal {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => {
            SymVal::Const(x.wrapping_add(y) & width_mask(width.bits()))
        }
        (x, SymVal::Const(0)) | (SymVal::Const(0), x) => x,
        (SymVal::VspBase(off), SymVal::Const(c)) | (SymVal::Const(c), SymVal::VspBase(off)) => {
            SymVal::VspBase(off.wrapping_add(c as i64))
        }
        (SymVal::CtxBase(off), SymVal::Const(c)) | (SymVal::Const(c), SymVal::CtxBase(off)) => {
            SymVal::CtxBase(off.wrapping_add(c as i64))
        }
        (SymVal::CtxBase(off), SymVal::Operand(_))
        | (SymVal::Operand(_), SymVal::CtxBase(off)) => SymVal::CtxSlotAddr(off),
        (SymVal::CtxSlotAddr(off), SymVal::Const(c))
        | (SymVal::Const(c), SymVal::CtxSlotAddr(off)) => {
            SymVal::CtxSlotAddr(off.wrapping_add(c as i64))
        }
        (left, right) => SymVal::Binary {
            op: SymBinOp::Add,
            left: Box::new(left),
            right: Box::new(right),
            width,
        },
    }
}

fn sym_sub(a: SymVal, b: SymVal, width: BitWidth) -> SymVal {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => {
            SymVal::Const(x.wrapping_sub(y) & width_mask(width.bits()))
        }
        (x, SymVal::Const(0)) => x,
        (SymVal::VspBase(off), SymVal::Const(c)) => SymVal::VspBase(off.wrapping_sub(c as i64)),
        (SymVal::CtxBase(off), SymVal::Const(c)) => SymVal::CtxBase(off.wrapping_sub(c as i64)),
        (left, right) => SymVal::Binary {
            op: SymBinOp::Sub,
            left: Box::new(left),
            right: Box::new(right),
            width,
        },
    }
}

fn sym_not(a: SymVal, width: BitWidth) -> SymVal {
    match a {
        SymVal::Const(c) => SymVal::Const((!c) & width_mask(width.bits())),
        SymVal::Binary {
            op: SymBinOp::Or,
            left,
            right,
            ..
        } => SymVal::Binary {
            op: SymBinOp::Nor,
            left,
            right,
            width,
        },
        SymVal::Binary {
            op: SymBinOp::And,
            left,
            right,
            ..
        } => SymVal::Binary {
            op: SymBinOp::Nand,
            left,
            right,
            width,
        },
        other => SymVal::Unary {
            op: SymUnOp::Not,
            val: Box::new(other),
            width,
        },
    }
}

fn sym_and(a: SymVal, b: SymVal, width: BitWidth) -> SymVal {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => SymVal::Const((x & y) & width_mask(width.bits())),
        (
            SymVal::Unary {
                op: SymUnOp::Not,
                val: x,
                ..
            },
            SymVal::Unary {
                op: SymUnOp::Not,
                val: y,
                ..
            },
        ) => SymVal::Binary {
            op: SymBinOp::Nor,
            left: x,
            right: y,
            width,
        },
        (left, right) => SymVal::Binary {
            op: SymBinOp::And,
            left: Box::new(left),
            right: Box::new(right),
            width,
        },
    }
}

fn sym_or(a: SymVal, b: SymVal, width: BitWidth) -> SymVal {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => SymVal::Const((x | y) & width_mask(width.bits())),
        (x, SymVal::Const(0)) | (SymVal::Const(0), x) => x,
        (
            SymVal::Unary {
                op: SymUnOp::Not,
                val: x,
                ..
            },
            SymVal::Unary {
                op: SymUnOp::Not,
                val: y,
                ..
            },
        ) => SymVal::Binary {
            op: SymBinOp::Nand,
            left: x,
            right: y,
            width,
        },
        (left, right) => SymVal::Binary {
            op: SymBinOp::Or,
            left: Box::new(left),
            right: Box::new(right),
            width,
        },
    }
}

fn sym_xor(a: SymVal, b: SymVal, width: BitWidth) -> SymVal {
    match (a, b) {
        (SymVal::Const(x), SymVal::Const(y)) => SymVal::Const((x ^ y) & width_mask(width.bits())),
        (x, SymVal::Const(0)) | (SymVal::Const(0), x) => x,
        (x, y) if x == y => SymVal::Const(0),
        (left, right) => SymVal::Binary {
            op: SymBinOp::Xor,
            left: Box::new(left),
            right: Box::new(right),
            width,
        },
    }
}

/// Evaluates `trace` up to `semantic_end` using constraint-free symbolic
/// execution and classifies the handler's semantic operation.
pub(crate) fn classify_handler_symbolically(
    trace: &DirectJumpTrace,
    roles: HandlerEffectRoles,
    dispatch_roles: HandlerRegisterRoles,
    semantic_end: crate::Rva,
    operand_load: Option<(crate::Rva, Register, BitWidth)>,
    facts: &TraceSemanticFacts,
) -> Option<SymbolicHandlerClassification> {
    let mut machine = SymMachine::new(roles, dispatch_roles, facts);
    for decoded in trace.instructions() {
        if decoded.rva == semantic_end {
            break;
        }
        let next = decoded.va.0.wrapping_add(decoded.bytes.len() as u64);
        machine.step(&decoded.instruction, decoded.rva, next, roles);
        if let Some((op_rva, op_reg, op_w)) = operand_load
            && decoded.rva == op_rva
        {
            machine.regs.insert(canonical(op_reg), SymVal::Operand(op_w));
        }
    }

    let vsp_final = machine.read_reg(roles.vsp);
    let stack_delta = match vsp_final {
        SymVal::VspBase(delta) => i32::try_from(delta).ok(),
        _ => None,
    };

    // Detect if native flags were written to VSP.
    let flags_written = machine
        .vsp_mem
        .iter()
        .any(|(_, (val, w))| *w == BitWidth::W64 && matches!(val, SymVal::FlagsOf(_)));
    let flags_effect = if flags_written || machine.saw_popfq {
        EffectKnowledge::Modified
    } else {
        EffectKnowledge::Preserved
    };

    // 1. VirtualRegisterWrite: writes `[VspLoad { 0 }]` to `ctx_writes`.
    if machine.ctx_writes.len() == 1
        && machine.ext_writes.is_empty()
        && let [(val, w)] = machine.ctx_writes.as_slice()
        && let SymVal::VspLoad {
            offset: 0,
            width: load_w,
        } = val
    {
        let (input_width, resize) = if load_w.bits() > w.bits() {
            (Some(*load_w), Some(ResizeOp::Truncate))
        } else {
            (Some(*w), None)
        };
        return Some(SymbolicHandlerClassification {
            semantic: VmHandlerSemantic::VirtualRegisterWrite,
            input_width,
            operation_width: Some(*w),
            resize,
            stack_delta,
            flags_effect: EffectKnowledge::Preserved,
            evidence: "symbolic handler summary: VSP top reaches indexed native-context store"
                .to_owned(),
        });
    }

    // Filter out flag writes when inspecting value writes to VmStack.
    let value_vsp_writes: Vec<(i64, SymVal, BitWidth)> = machine
        .vsp_mem
        .iter()
        .filter(|(_, (v, _))| !matches!(v, SymVal::FlagsOf(_)))
        .map(|(&off, (v, w))| (off, v.clone(), *w))
        .collect();

    // 2. MemoryStore: writes `VspLoad` to `ext_writes` at `VspLoad { 0 }`.
    if machine.ext_writes.len() == 1
        && value_vsp_writes.is_empty()
        && machine.ctx_writes.is_empty()
        && let [(addr, val, w)] = machine.ext_writes.as_slice()
        && matches!(addr, SymVal::VspLoad { offset: 0, width: BitWidth::W64 })
        && matches!(val, SymVal::VspLoad { offset: 8, width } if *width == *w)
    {
        return Some(SymbolicHandlerClassification {
            semantic: VmHandlerSemantic::MemoryStore,
            input_width: Some(*w),
            operation_width: Some(*w),
            resize: None,
            stack_delta,
            flags_effect: EffectKnowledge::Preserved,
            evidence: "symbolic handler summary: VSP pointer and value reach external store"
                .to_owned(),
        });
    }

    // 3. Single value written to VmStack.
    if let [(out_off, out_val, out_w)] = value_vsp_writes.as_slice()
        && machine.ext_writes.is_empty()
        && machine.ctx_writes.is_empty()
    {
        let _ = out_off;
        match out_val {
            SymVal::VspBase(0) if *out_w == BitWidth::W64 && stack_delta == Some(-8) => {
                return Some(SymbolicHandlerClassification {
                    semantic: VmHandlerSemantic::Push,
                    input_width: Some(BitWidth::W64),
                    operation_width: Some(BitWidth::W64),
                    resize: None,
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence: "symbolic handler summary: pre-adjustment VSP pushed onto VM stack"
                        .to_owned(),
                });
            }
            SymVal::CtxLoad { width } => {
                let resize = (width.bits() < out_w.bits()).then_some(ResizeOp::ZeroExtend);
                return Some(SymbolicHandlerClassification {
                    semantic: VmHandlerSemantic::VirtualRegisterRead,
                    input_width: Some(*width),
                    operation_width: Some(*out_w),
                    resize,
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence:
                        "symbolic handler summary: native-context load reaches VM stack".to_owned(),
                });
            }
            SymVal::Unary {
                op: op @ (SymUnOp::Zext(in_w) | SymUnOp::Sext(in_w)),
                val,
                width: _,
            } if matches!(val.as_ref(), SymVal::CtxLoad { width } if width == in_w) => {
                let resize = if matches!(op, SymUnOp::Zext(_)) {
                    ResizeOp::ZeroExtend
                } else {
                    ResizeOp::SignExtend
                };
                return Some(SymbolicHandlerClassification {
                    semantic: VmHandlerSemantic::VirtualRegisterRead,
                    input_width: Some(*in_w),
                    operation_width: Some(*out_w),
                    resize: Some(resize),
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence:
                        "symbolic handler summary: resized native-context load reaches VM stack"
                            .to_owned(),
                });
            }
            SymVal::Operand(in_w) => {
                let (input_width, resize) = if in_w.bits() < out_w.bits() {
                    (Some(*in_w), Some(ResizeOp::ZeroExtend))
                } else {
                    (Some(*in_w), None)
                };
                return Some(SymbolicHandlerClassification {
                    semantic: VmHandlerSemantic::ConstantPush,
                    input_width,
                    operation_width: Some(*out_w),
                    resize,
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence: "symbolic handler summary: decoded bytecode operand reaches VM stack"
                        .to_owned(),
                });
            }
            SymVal::Unary {
                op: op @ (SymUnOp::Zext(in_w) | SymUnOp::Sext(in_w)),
                val,
                width: _,
            } if matches!(val.as_ref(), SymVal::Operand(_)) => {
                let resize = if matches!(op, SymUnOp::Zext(_)) {
                    ResizeOp::ZeroExtend
                } else {
                    ResizeOp::SignExtend
                };
                return Some(SymbolicHandlerClassification {
                    semantic: VmHandlerSemantic::ConstantPush,
                    input_width: Some(*in_w),
                    operation_width: Some(*out_w),
                    resize: Some(resize),
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence:
                        "symbolic handler summary: resized bytecode operand reaches VM stack"
                            .to_owned(),
                });
            }
            SymVal::ExtLoad { addr, width, gs }
                if matches!(addr.as_ref(), SymVal::VspLoad { offset: 0, width: BitWidth::W64 })
                    && (width == out_w
                        || (*width == BitWidth::W8 && *out_w == BitWidth::W16 && !*gs)) =>
            {
                let semantic = if *gs {
                    VmHandlerSemantic::GsRelativeLoad
                } else {
                    VmHandlerSemantic::MemoryLoad
                };
                let resize = (*width != *out_w).then_some(ResizeOp::ZeroExtend);
                return Some(SymbolicHandlerClassification {
                    semantic,
                    input_width: Some(*width),
                    operation_width: Some(*out_w),
                    resize,
                    stack_delta,
                    flags_effect: EffectKnowledge::Preserved,
                    evidence: "symbolic handler summary: VSP pointer load reaches VM stack"
                        .to_owned(),
                });
            }
            SymVal::Binary {
                op,
                left,
                right,
                width: op_w,
            } => {
                let unwrap_vsp = |v: &SymVal| -> Option<(i64, Option<ResizeOp>, BitWidth)> {
                    match v {
                        SymVal::VspLoad { offset, width } => Some((*offset, None, *width)),
                        SymVal::Unary {
                            op: SymUnOp::Zext(in_w),
                            val,
                            ..
                        } => match val.as_ref() {
                            SymVal::VspLoad { offset, .. } => {
                                Some((*offset, Some(ResizeOp::ZeroExtend), *in_w))
                            }
                            _ => None,
                        },
                        SymVal::Unary {
                            op: SymUnOp::Sext(in_w),
                            val,
                            ..
                        } => match val.as_ref() {
                            SymVal::VspLoad { offset, .. } => {
                                Some((*offset, Some(ResizeOp::SignExtend), *in_w))
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                };
                if let (Some((off_l, res_l, w_l)), Some((off_r, _, _))) =
                    (unwrap_vsp(left), unwrap_vsp(right))
                    && (off_l == 0 || off_r == 0)
                {
                    let semantic = match op {
                        SymBinOp::Add => Some(VmHandlerSemantic::Add),
                        SymBinOp::Sub => Some(VmHandlerSemantic::Sub),
                        SymBinOp::And => Some(VmHandlerSemantic::And),
                        SymBinOp::Or => Some(VmHandlerSemantic::Or),
                        SymBinOp::Xor => Some(VmHandlerSemantic::Xor),
                        SymBinOp::Nor => Some(VmHandlerSemantic::Nor),
                        SymBinOp::Nand => Some(VmHandlerSemantic::Nand),
                        SymBinOp::Shl => Some(VmHandlerSemantic::ShiftLeft),
                        SymBinOp::Shr => Some(VmHandlerSemantic::ShiftRightLogical),
                        SymBinOp::Sar => Some(VmHandlerSemantic::ShiftRightArithmetic),
                        SymBinOp::Rol => Some(VmHandlerSemantic::RotateLeft),
                        SymBinOp::Ror => Some(VmHandlerSemantic::RotateRight),
                        _ => None,
                    };
                    if let Some(semantic) = semantic {
                        let (input_width, resize) = if op_w.bits() < out_w.bits() {
                            (Some(*op_w), Some(res_l.unwrap_or(ResizeOp::ZeroExtend)))
                        } else if w_l.bits() < out_w.bits() {
                            (Some(w_l), res_l.or(Some(ResizeOp::ZeroExtend)))
                        } else {
                            (Some(*out_w), None)
                        };
                        return Some(SymbolicHandlerClassification {
                            semantic,
                            input_width,
                            operation_width: Some(*out_w),
                            resize,
                            stack_delta,
                            flags_effect,
                            evidence: format!(
                                "symbolic handler summary: VSP operands reach {semantic:?} on VM stack"
                            ),
                        });
                    }
                }
            }
            SymVal::DoubleShift { left, dest, src, count, .. }
                if matches!(dest.as_ref(), SymVal::VspLoad { offset: 0, .. })
                    && matches!(src.as_ref(), SymVal::VspLoad { .. })
                    && matches!(count.as_ref(), SymVal::VspLoad { .. }) =>
            {
                let semantic = if *left {
                    VmHandlerSemantic::ShiftLeftDouble
                } else {
                    VmHandlerSemantic::ShiftRightDouble
                };
                return Some(SymbolicHandlerClassification {
                    semantic,
                    input_width: Some(*out_w),
                    operation_width: Some(*out_w),
                    resize: None,
                    stack_delta,
                    flags_effect,
                    evidence: "symbolic handler summary: VSP operands reach SHLD/SHRD on VM stack"
                        .to_owned(),
                });
            }
            _ => {}
        }
    }

    // 4. Two values written to VmStack (Mul / Imul / Div / Rdtsc).
    if let [(off0, val0, w0), (off1, val1, w1)] = value_vsp_writes.as_slice()
        && w0 == w1
        && *off1 == off0 + i64::from(w0.bytes())
    {
        if matches!(
            (val0, val1),
            (
                SymVal::Binary { op: SymBinOp::Mul, .. },
                SymVal::Binary { op: SymBinOp::Mul, .. }
            )
        ) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::Mul,
                input_width: Some(*w0),
                operation_width: Some(*w0),
                resize: None,
                stack_delta,
                flags_effect,
                evidence: "symbolic handler summary: VSP operands reach MUL on VM stack".to_owned(),
            });
        }
        if matches!(
            (val0, val1),
            (
                SymVal::Binary { op: SymBinOp::Imul, .. },
                SymVal::Binary { op: SymBinOp::Imul, .. }
            )
        ) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::SignedMultiply,
                input_width: Some(*w0),
                operation_width: Some(*w0),
                resize: None,
                stack_delta,
                flags_effect,
                evidence: "symbolic handler summary: VSP operands reach IMUL on VM stack"
                    .to_owned(),
            });
        }
        if matches!(
            (val0, val1),
            (
                SymVal::Binary { op: SymBinOp::DivRem, .. },
                SymVal::Binary { op: SymBinOp::DivQuot, .. }
            ) | (
                SymVal::Binary { op: SymBinOp::DivQuot, .. },
                SymVal::Binary { op: SymBinOp::DivRem, .. }
            )
        ) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::UnsignedDivide,
                input_width: Some(*w0),
                operation_width: Some(*w0),
                resize: None,
                stack_delta,
                flags_effect,
                evidence: "symbolic handler summary: VSP operands reach DIV on VM stack".to_owned(),
            });
        }
        if machine.saw_rdtsc && matches!((val0, val1), (SymVal::Rdtsc, SymVal::Rdtsc)) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::ReadTimestampCounter,
                input_width: Some(BitWidth::W32),
                operation_width: Some(BitWidth::W32),
                resize: None,
                stack_delta,
                flags_effect: EffectKnowledge::Preserved,
                evidence: "symbolic handler summary: RDTSC reaches VM stack".to_owned(),
            });
        }
    }

    // 5. PopFlags / StackAdjust / Push / Pop.
    if value_vsp_writes.is_empty() && machine.ctx_writes.is_empty() && machine.ext_writes.is_empty()
    {
        if machine.saw_popfq && stack_delta == Some(8) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::PopFlags,
                input_width: Some(BitWidth::W64),
                operation_width: Some(BitWidth::W64),
                resize: None,
                stack_delta,
                flags_effect: EffectKnowledge::Modified,
                evidence: "symbolic handler summary: popped qword restores RFLAGS".to_owned(),
            });
        }
        if matches!(vsp_final, SymVal::VspLoad { offset: 0, width: BitWidth::W64 }) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::StackAdjust,
                input_width: Some(BitWidth::W64),
                operation_width: Some(BitWidth::W64),
                resize: None,
                stack_delta: None,
                flags_effect: EffectKnowledge::Preserved,
                evidence: "symbolic handler summary: restores VSP from top of VM stack".to_owned(),
            });
        }
        let vip_final = machine.read_reg(dispatch_roles.vip);
        let is_popped_vip = matches!(
            &vip_final,
            SymVal::VspLoad { offset: 0, width: BitWidth::W64 }
        ) || matches!(
            &vip_final,
            SymVal::Binary {
                op: SymBinOp::Add | SymBinOp::Sub,
                left,
                right,
                ..
            } if matches!(left.as_ref(), SymVal::VspLoad { offset: 0, width: BitWidth::W64 })
                && matches!(right.as_ref(), SymVal::Const(_))
        );
        if is_popped_vip && stack_delta == Some(8) {
            return Some(SymbolicHandlerClassification {
                semantic: VmHandlerSemantic::UnconditionalBranch,
                input_width: None,
                operation_width: Some(BitWidth::W64),
                resize: None,
                stack_delta,
                flags_effect: EffectKnowledge::Preserved,
                evidence:
                    "symbolic handler summary: loads VIP from the qword popped from the VM stack"
                        .to_owned(),
            });
        }
    }

    if std::env::var_os("VMPX_BOOTSTRAP_DEBUG").is_some() {
        eprintln!(
            "[sym-handler-none] vsp_delta={stack_delta:?} vsp_writes={value_vsp_writes:?} ctx_writes={:?} ext_writes={:?}",
            machine.ctx_writes, machine.ext_writes
        );
    }
    None
}
