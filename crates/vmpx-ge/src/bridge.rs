//! Bridge: implement the existing lifter's `Algebra` so real instruction bytes
//! lift straight into the engine's interned DAG. Every ISA semantic the native
//! lifter already models (frames, lock, rep, cmpxchg, SSE, ...) is reused for
//! free; the engine never re-implements the instruction set.

use std::cell::RefCell;

use vmpx_disasm::{
    Algebra, AlgebraError, BinOp as DB, Resize as DR, UnOp as DU, Width as DW,
};

use crate::ir::{BinOp, Dag, Ref, ResizeOp, UnOp, Width};

fn w_in(x: DW) -> Width {
    match x {
        DW::W8 => Width::W8,
        DW::W16 => Width::W16,
        DW::W32 => Width::W32,
        DW::W64 => Width::W64,
    }
}

fn w_out(x: Width) -> DW {
    match x.0 {
        1 => DW::W8,
        2 => DW::W16,
        4 => DW::W32,
        _ => DW::W64,
    }
}

/// An `Algebra` that builds into a shared [`Dag`].
pub struct Ge {
    pub dag: RefCell<Dag>,
}

impl Ge {
    #[must_use]
    pub fn new() -> Self {
        Ge { dag: RefCell::new(Dag::new()) }
    }
}

impl Default for Ge {
    fn default() -> Self {
        Self::new()
    }
}

impl Algebra for Ge {
    type Expr = Ref;

    fn constant(&self, width: DW, value: u64) -> Ref {
        self.dag.borrow_mut().konst(w_in(width), value)
    }
    fn input(&self, width: DW, name: &str) -> Ref {
        self.dag.borrow_mut().input(w_in(width), name)
    }
    fn load(&self, width: DW, address: Ref) -> Ref {
        self.dag.borrow_mut().load(w_in(width), address)
    }
    fn unary(&self, op: DU, value: Ref) -> Result<Ref, AlgebraError> {
        let o = match op {
            DU::Not => UnOp::Not,
            DU::Neg => UnOp::Neg,
        };
        Ok(self.dag.borrow_mut().unary(o, value))
    }
    fn binary(&self, op: DB, left: Ref, right: Ref) -> Result<Ref, AlgebraError> {
        let o = match op {
            DB::Add => BinOp::Add,
            DB::Sub => BinOp::Sub,
            DB::Mul => BinOp::Mul,
            DB::And => BinOp::And,
            DB::Or => BinOp::Or,
            DB::Xor => BinOp::Xor,
            DB::Shl => BinOp::Shl,
            DB::Shr => BinOp::Shr,
            DB::Sar => BinOp::Sar,
            DB::Rol => BinOp::Rol,
            DB::Ror => BinOp::Ror,
        };
        Ok(self.dag.borrow_mut().bin(o, left, right))
    }
    fn resize(&self, kind: DR, target: DW, value: Ref) -> Result<Ref, AlgebraError> {
        let k = match kind {
            DR::Truncate => ResizeOp::Truncate,
            DR::ZeroExtend => ResizeOp::ZeroExtend,
            DR::SignExtend => ResizeOp::SignExtend,
        };
        Ok(self.dag.borrow_mut().resize(k, w_in(target), value))
    }
    fn intrinsic(&self, width: DW, name: &str, args: Vec<Ref>) -> Ref {
        self.dag.borrow_mut().intrinsic(w_in(width), name, args)
    }
    fn width(&self, expr: &Ref) -> DW {
        w_out(self.dag.borrow().width(*expr))
    }
    fn as_const(&self, expr: &Ref) -> Option<u64> {
        self.dag.borrow().as_const(*expr)
    }
}
