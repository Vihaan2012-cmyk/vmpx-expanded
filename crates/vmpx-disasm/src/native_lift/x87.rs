//! x87 FPU modeling over an internal register stack.
//!
//! Values are carried as f64 bit-patterns (Width::W64); operations are the same
//! `fp_*_f64` intrinsics the SSE slice uses, plus `fp_from_i*`/`fp_to_i*`/
//! `fp_from_f32`/`fp_to_f32` conversions and `fp_const_*` loads. The 8-slot stack
//! and its top live in the lifter; a store to real memory (`fst`/`fstp`/`fistp`)
//! is the observable effect and flows out through the normal memory-write path, so
//! FP-using blocks lift to real semantics instead of being refused.

use super::{Algebra, Flag, Instruction, Lifter, Mnemonic, OpKind, R, Register, Width, unsupported};

/// ST(0)..ST(7) register -> stack index.
fn st_index(reg: Register) -> Option<usize> {
    match reg {
        Register::ST0 => Some(0),
        Register::ST1 => Some(1),
        Register::ST2 => Some(2),
        Register::ST3 => Some(3),
        Register::ST4 => Some(4),
        Register::ST5 => Some(5),
        Register::ST6 => Some(6),
        Register::ST7 => Some(7),
        _ => None,
    }
}

/// True for the x87 mnemonics this module models.
pub(super) fn handles(_inst: &Instruction, m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Fld | M::Fild | M::Fbld
            | M::Fld1 | M::Fldz | M::Fldpi | M::Fldl2e | M::Fldl2t | M::Fldlg2 | M::Fldln2
            | M::Fst | M::Fstp | M::Fist | M::Fistp | M::Fisttp | M::Fbstp
            | M::Fadd | M::Faddp | M::Fiadd
            | M::Fsub | M::Fsubp | M::Fisub
            | M::Fsubr | M::Fsubrp | M::Fisubr
            | M::Fmul | M::Fmulp | M::Fimul
            | M::Fdiv | M::Fdivp | M::Fidiv
            | M::Fdivr | M::Fdivrp | M::Fidivr
            | M::Fchs | M::Fabs | M::Fsqrt | M::Frndint
            | M::Fsin | M::Fcos | M::Fsincos | M::Fptan | M::Fpatan | M::F2xm1 | M::Fyl2x | M::Fyl2xp1 | M::Fscale
            | M::Fxch | M::Fxam | M::Ftst
            | M::Fcom | M::Fcomp | M::Fcompp | M::Fucom | M::Fucomp | M::Fucompp | M::Ficom | M::Ficomp
            | M::Fcomi | M::Fcomip | M::Fucomi | M::Fucomip
            | M::Fstsw | M::Fnstsw | M::Fstcw | M::Fnstcw | M::Fldcw | M::Fnclex | M::Fclex | M::Fninit | M::Finit
            | M::Ffree | M::Ffreep | M::Fincstp | M::Fdecstp | M::Fnop | M::Wait
            | M::Fcmovb | M::Fcmove | M::Fcmovbe | M::Fcmovu | M::Fcmovnb | M::Fcmovne | M::Fcmovnbe | M::Fcmovnu
    )
}

impl<A: Algebra> Lifter<'_, A> {
    fn fp_c(&self, name: &str, args: Vec<A::Expr>) -> A::Expr {
        self.alg.intrinsic(Width::W64, name, args)
    }

    /// Read a float source operand as an f64 bit-pattern. `int` selects the
    /// integer-memory interpretation (`fiadd`-class); else a memory operand is a
    /// 32/64/80-bit float widened to f64.
    fn fp_src(&mut self, inst: &Instruction, index: u32, int: bool) -> R<A::Expr> {
        match inst.op_kind(index) {
            OpKind::Register => {
                let Some(i) = st_index(inst.op_register(index)) else {
                    return unsupported("x87 non-ST register");
                };
                Ok(self.fp_st(i))
            }
            OpKind::Memory => {
                let bytes = inst.memory_size().size();
                let w = match bytes {
                    1 | 2 => Width::W16,
                    4 => Width::W32,
                    _ => Width::W64,
                };
                let raw = self.load_mem(inst, w)?;
                if int {
                    Ok(self.fp_c(&format!("fp_from_i{}", w.bits()), vec![raw]))
                } else if bytes == 4 {
                    Ok(self.fp_c("fp_from_f32", vec![raw]))
                } else {
                    // 8-byte double (or 80-bit, approximated as f64) used directly.
                    Ok(raw)
                }
            }
            kind => unsupported(format!("x87 source operand kind {kind:?}")),
        }
    }

    pub(super) fn exec_x87(&mut self, inst: &Instruction, m: Mnemonic) -> R<()> {
        use Mnemonic as M;
        match m {
            // ---- loads (push) ----
            M::Fld | M::Fild | M::Fbld => {
                let v = self.fp_src(inst, 0, matches!(m, M::Fild | M::Fbld))?;
                self.fp_push(v);
                Ok(())
            }
            M::Fld1 | M::Fldz | M::Fldpi | M::Fldl2e | M::Fldl2t | M::Fldlg2 | M::Fldln2 => {
                let name = format!("fp_const_{m:?}").to_lowercase();
                let v = self.fp_c(&name, Vec::new());
                self.fp_push(v);
                Ok(())
            }
            // ---- stores ----
            M::Fst | M::Fstp => {
                let v = self.fp_st(0);
                match inst.op_kind(0) {
                    OpKind::Register => {
                        let i = st_index(inst.op_register(0)).unwrap_or(0);
                        self.fp_set(i, v);
                    }
                    OpKind::Memory => {
                        let bytes = inst.memory_size().size();
                        let out = if bytes == 4 { self.fp_c("fp_to_f32", vec![v]) } else { v };
                        self.store_mem(inst, out)?;
                    }
                    _ => return unsupported("x87 fst operand"),
                }
                if m == M::Fstp {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            M::Fist | M::Fistp | M::Fisttp | M::Fbstp => {
                let v = self.fp_st(0);
                let bytes = inst.memory_size().size().max(2);
                let w = if bytes <= 2 { 16 } else if bytes == 4 { 32 } else { 64 };
                let out = self.fp_c(&format!("fp_to_i{w}"), vec![v]);
                self.store_mem(inst, out)?;
                if matches!(m, M::Fistp | M::Fisttp | M::Fbstp) {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            // ---- arithmetic: st(dst) op= src ----
            M::Fadd | M::Fsub | M::Fsubr | M::Fmul | M::Fdiv | M::Fdivr
            | M::Fiadd | M::Fisub | M::Fisubr | M::Fimul | M::Fidiv | M::Fidivr
            | M::Faddp | M::Fsubp | M::Fsubrp | M::Fmulp | M::Fdivp | M::Fdivrp => {
                let is_int = matches!(m, M::Fiadd | M::Fisub | M::Fisubr | M::Fimul | M::Fidiv | M::Fidivr);
                let is_pop = matches!(m, M::Faddp | M::Fsubp | M::Fsubrp | M::Fmulp | M::Fdivp | M::Fdivrp);
                let op = match m {
                    M::Fadd | M::Fiadd | M::Faddp => "add",
                    M::Fsub | M::Fisub | M::Fsubp => "sub",
                    M::Fsubr | M::Fisubr | M::Fsubrp => "subr",
                    M::Fmul | M::Fimul | M::Fmulp => "mul",
                    M::Fdiv | M::Fidiv | M::Fdivp => "div",
                    _ => "divr",
                };
                // Resolve (dst index, a, b). Forms: no-operand p (st1,st0); one memory
                // operand (st0, mem); two registers (op0, op1).
                let (dst, a, b) = match inst.op_count() {
                    0 => (1usize, self.fp_st(1), self.fp_st(0)),
                    1 => (0usize, self.fp_st(0), self.fp_src(inst, 0, is_int)?),
                    _ => {
                        let d = st_index(inst.op_register(0)).unwrap_or(0);
                        (d, self.fp_st(d), self.fp_src(inst, 1, false)?)
                    }
                };
                let (lhs, rhs) = if op == "subr" || op == "divr" { (b, a) } else { (a, b) };
                let base = if op == "subr" { "sub" } else if op == "divr" { "div" } else { op };
                let res = self.fp_c(&format!("fp_{base}_f64"), vec![lhs, rhs]);
                self.fp_set(dst, res);
                if is_pop {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            // ---- unary on st0 ----
            M::Fchs | M::Fabs | M::Fsqrt | M::Frndint | M::Fsin | M::Fcos | M::Fptan | M::F2xm1 => {
                let name = match m {
                    M::Fchs => "fp_neg_f64",
                    M::Fabs => "fp_abs_f64",
                    M::Fsqrt => "fp_sqrt_f64",
                    M::Frndint => "fp_rint_f64",
                    M::Fsin => "fp_sin_f64",
                    M::Fcos => "fp_cos_f64",
                    M::Fptan => "fp_tan_f64",
                    _ => "fp_f2xm1_f64",
                };
                let v = self.fp_st(0);
                let r = self.fp_c(name, vec![v]);
                self.fp_set(0, r);
                if m == M::Fptan {
                    let one = self.fp_c("fp_const_fld1", Vec::new());
                    self.fp_push(one);
                }
                Ok(())
            }
            M::Fsincos => {
                let v = self.fp_st(0);
                let s = self.fp_c("fp_sin_f64", vec![v.clone()]);
                let c = self.fp_c("fp_cos_f64", vec![v]);
                self.fp_set(0, s);
                self.fp_push(c);
                Ok(())
            }
            // two-source transcendental/scale: st1 = f(st1, st0) [+ pop for yl2x/patan]
            M::Fpatan | M::Fyl2x | M::Fyl2xp1 | M::Fscale => {
                let name = match m {
                    M::Fpatan => "fp_atan2_f64",
                    M::Fyl2x => "fp_yl2x_f64",
                    M::Fyl2xp1 => "fp_yl2xp1_f64",
                    _ => "fp_scale_f64",
                };
                let st0 = self.fp_st(0);
                let st1 = self.fp_st(1);
                let r = self.fp_c(name, vec![st1, st0]);
                self.fp_set(1, r);
                if matches!(m, M::Fpatan | M::Fyl2x | M::Fyl2xp1) {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            M::Fxch => {
                let i = if inst.op_count() >= 1 {
                    st_index(inst.op_register(0)).unwrap_or(1)
                } else {
                    1
                };
                let a = self.fp_st(0);
                let b = self.fp_st(i);
                self.fp_set(0, b);
                self.fp_set(i, a);
                Ok(())
            }
            // ---- compares that set EFLAGS (fcomi/fucomi family) ----
            M::Fcomi | M::Fcomip | M::Fucomi | M::Fucomip => {
                let a = self.fp_st(0);
                let b = self.fp_src(inst, inst.op_count().saturating_sub(1), false)?;
                let zf = self.fp_c("fp_cmp_eq_f64", vec![a.clone(), b.clone()]);
                let cf = self.fp_c("fp_cmp_lt_f64", vec![a.clone(), b.clone()]);
                let pf = self.fp_c("fp_cmp_unord_f64", vec![a, b]);
                self.set_flag(Flag::Zf, zf);
                self.set_flag(Flag::Cf, cf);
                self.set_flag(Flag::Pf, pf);
                self.clobber(&[Flag::Of, Flag::Sf, Flag::Af]);
                if matches!(m, M::Fcomip | M::Fucomip) {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            // ---- compares that set the FPU status word (C0-C3) + control/misc ----
            // The status word is not a tracked register; model only the stack effect
            // (the subsequent fstsw/sahf reads an opaque status, handled below).
            M::Fcom | M::Fucom | M::Ficom => Ok(()),
            M::Fcomp | M::Fucomp | M::Ficomp => {
                let _ = self.fp_pop();
                Ok(())
            }
            M::Fcompp | M::Fucompp => {
                let _ = self.fp_pop();
                let _ = self.fp_pop();
                Ok(())
            }
            M::Ftst | M::Fxam => Ok(()),
            // fstsw/fnstsw -> AX (or memory): an opaque FPU status word.
            M::Fstsw | M::Fnstsw => {
                let sw = self.alg.intrinsic(Width::W16, "fpu_status_word", Vec::new());
                match inst.op_kind(0) {
                    OpKind::Register => self.write_reg(inst.op_register(0), sw),
                    _ => self.store_mem(inst, sw),
                }
            }
            // control-word and housekeeping: no modeled state effect.
            M::Fstcw | M::Fnstcw | M::Fldcw | M::Fnclex | M::Fclex | M::Fninit | M::Finit
            | M::Fnop | M::Wait | M::Ffree | M::Ffreep => {
                if matches!(m, M::Ffreep) {
                    let _ = self.fp_pop();
                }
                Ok(())
            }
            M::Fincstp => {
                self.x87_top = (self.x87_top + 1) % 8;
                Ok(())
            }
            M::Fdecstp => {
                self.x87_top = (self.x87_top + 7) % 8;
                Ok(())
            }
            // fcmovcc st0, st(i): conditional move on EFLAGS. Modeled as a select
            // via an intrinsic so no branch is introduced.
            M::Fcmovb | M::Fcmove | M::Fcmovbe | M::Fcmovu | M::Fcmovnb | M::Fcmovne | M::Fcmovnbe | M::Fcmovnu => {
                let i = st_index(inst.op_register(1)).unwrap_or(0);
                let src = self.fp_st(i);
                let dst = self.fp_st(0);
                let sel = self.fp_c("fp_cmov", vec![dst, src]);
                self.fp_set(0, sel);
                Ok(())
            }
            other => unsupported(format!("x87 mnemonic {other:?} not modeled")),
        }
    }
}
