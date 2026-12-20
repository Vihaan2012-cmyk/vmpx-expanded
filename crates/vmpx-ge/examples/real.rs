//! Lift REAL instruction bytes from a real binary straight into the general
//! engine's interned IR (via the existing lifter's `Algebra` trait), then run
//! the new simplifier and report how much it collapses.
//!
//! Usage: real <file> <file_offset_hex> <len> <ip_hex>
//! e.g.   real EasyAntiCheat_EOS.sys 0x25F840 0x140 0x140261440

use std::cell::RefCell;

use vmpx_disasm::{
    Algebra, AlgebraError, BinOp as DB, FlagState, Gpr, LiftOptions, Resize as DR, UnOp as DU,
    Width as DW, lift_bytes_with,
};
use vmpx_ge::ir::{BinOp, Dag, Ref, ResizeOp, UnOp, Width};
use vmpx_ge::simplify::simplify;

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

/// An `Algebra` that builds directly into the general engine's DAG.
struct Ge {
    dag: RefCell<Dag>,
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: real <file> <file_offset_hex> <len> <ip_hex>");
        std::process::exit(2);
    }
    let path = &args[1];
    let off = usize::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("offset");
    let len = usize::from_str_radix(args[3].trim_start_matches("0x"), 16)
        .or_else(|_| args[3].parse())
        .expect("len");
    let ip = u64::from_str_radix(args[4].trim_start_matches("0x"), 16).expect("ip");

    let file = std::fs::read(path).expect("read file");
    let bytes = &file[off..(off + len).min(file.len())];

    let opts = LiftOptions {
        model_xmm: true,
        opaque_unprovable_load: true,
        assume_stack_disjoint: true,
        absolute_disjoint_from_frame: true,
        entry_args_disjoint_from_frame: true,
        ..LiftOptions::default()
    };

    let ge = Ge { dag: RefCell::new(Dag::new()) };
    let sem = match lift_bytes_with(&ge, bytes, ip, opts) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("lift failed: {e:?}");
            std::process::exit(1);
        }
    };

    // Gather every output the block computes: written GPRs, flag values, stores.
    let mut outputs: Vec<Ref> = Vec::new();
    for g in &sem.written {
        if let Some(e) = sem.regs.get(g) {
            outputs.push(*e);
        }
    }
    for fs in sem.flags.values() {
        if let FlagState::Value(e) = fs {
            outputs.push(*e);
        }
    }
    for wmem in &sem.writes {
        outputs.push(wmem.address);
        outputs.push(wmem.value);
    }
    let _ = Gpr::Rax; // keep the import used regardless of written set

    let mut dag = ge.dag.into_inner();
    let root = dag.intrinsic(Width::W64, "__root", outputs.clone());
    let before = dag.reachable(root);
    let simp = simplify(&mut dag, root);
    let after = dag.reachable(simp);

    println!("file            : {path}");
    println!("range           : off={off:#x} len={len:#x} ip={ip:#x}");
    println!("instructions    : {}", sem.instruction_count);
    println!("outputs         : {} (regs+flags+stores)", outputs.len());
    println!("DAG nodes before: {before}");
    println!("DAG nodes after : {after}");
    let pct = if before == 0 { 0.0 } else { 100.0 * (before - after) as f64 / before as f64 };
    println!("reduction       : {pct:.1}%");
}
