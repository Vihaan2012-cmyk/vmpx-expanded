//! The SMT gate: prove facts the rewriting simplifier cannot, by translating
//! the interned IR to z3 bitvectors (z3 0.22 global-context API).
//!
//! - [`is_constant`] proves an expression is a fixed value for ALL inputs (an
//!   opaque predicate / junk value the simplifier left symbolic),
//! - [`equal`] proves two expressions equivalent for all inputs.

use std::collections::HashMap;

use z3::ast::BV;
use z3::{SatResult, Solver};

use crate::ir::{BinOp, Dag, Node, Ref, ResizeOp, UnOp};

/// Translate node `r` to a z3 bitvector, memoised. Inputs share a variable by
/// name; loads/intrinsics become fresh uninterpreted variables keyed by handle.
fn to_bv(dag: &Dag, r: Ref, cache: &mut HashMap<Ref, BV>) -> BV {
    if let Some(b) = cache.get(&r) {
        return b.clone();
    }
    let out = match dag.node(r) {
        Node::Const { val, w } => BV::from_u64(*val, w.bits()),
        Node::Input { name, w } => BV::new_const(format!("in_{}", dag.str_name(*name)), w.bits()),
        Node::Load { w, .. } => BV::new_const(format!("load_{r}"), w.bits()),
        Node::Intrinsic { w, .. } => BV::new_const(format!("op_{r}"), w.bits()),
        Node::Unary { op, a, .. } => {
            let a = to_bv(dag, *a, cache);
            match op {
                UnOp::Not => a.bvnot(),
                UnOp::Neg => a.bvneg(),
                UnOp::Bswap => bswap(&a),
            }
        }
        Node::Resize { op, w, a } => {
            let x = to_bv(dag, *a, cache);
            let from = x.get_size();
            let to = w.bits();
            match op {
                ResizeOp::Truncate => {
                    if to <= from { x.extract(to - 1, 0) } else { x.zero_ext(to - from) }
                }
                ResizeOp::ZeroExtend => {
                    if to >= from { x.zero_ext(to - from) } else { x.extract(to - 1, 0) }
                }
                ResizeOp::SignExtend => {
                    if to >= from { x.sign_ext(to - from) } else { x.extract(to - 1, 0) }
                }
            }
        }
        Node::Select { cond, t, f, .. } => {
            let c = to_bv(dag, *cond, cache);
            let t = to_bv(dag, *t, cache);
            let f = to_bv(dag, *f, cache);
            let one = BV::from_u64(1, c.get_size());
            c.eq(&one).ite(&t, &f)
        }
        Node::Bin { op, a, b, w } => {
            let x = to_bv(dag, *a, cache);
            let y = to_bv(dag, *b, cache);
            bin(*op, w.bits(), &x, &y)
        }
    };
    cache.insert(r, out.clone());
    out
}

fn bin(op: BinOp, bits: u32, l: &BV, r: &BV) -> BV {
    // x86 shift/rotate counts are masked to the width.
    let mask = BV::from_u64(u64::from(bits - 1), bits);
    let count = r.bvand(&mask);
    let comp = BV::from_u64(u64::from(bits), bits).bvsub(&count);
    match op {
        BinOp::Add => l.bvadd(r),
        BinOp::Sub => l.bvsub(r),
        BinOp::Mul => l.bvmul(r),
        BinOp::And => l.bvand(r),
        BinOp::Or => l.bvor(r),
        BinOp::Xor => l.bvxor(r),
        BinOp::Shl => l.bvshl(&count),
        BinOp::Shr => l.bvlshr(&count),
        BinOp::Sar => l.bvashr(&count),
        BinOp::Rol => l.bvshl(&count).bvor(&l.bvlshr(&comp)),
        BinOp::Ror => l.bvlshr(&count).bvor(&l.bvshl(&comp)),
    }
}

/// Byte-reverse a bitvector (width a multiple of 8).
fn bswap(x: &BV) -> BV {
    let n = x.get_size() / 8;
    let mut out = x.extract(7, 0);
    for i in 1..n {
        out = out.concat(&x.extract(i * 8 + 7, i * 8));
    }
    out
}

/// If `r` is provably a fixed value for all inputs, return it.
#[must_use]
pub fn is_constant(dag: &Dag, r: Ref) -> Option<u64> {
    let mut cache = HashMap::new();
    let bv = to_bv(dag, r, &mut cache);
    let solver = Solver::new();
    if solver.check() != SatResult::Sat {
        return None;
    }
    let model = solver.get_model()?;
    let v = model.eval(&bv, true)?.as_u64()?;
    let vc = BV::from_u64(v, bv.get_size());
    solver.assert(&bv.eq(&vc).not());
    (solver.check() == SatResult::Unsat).then_some(v)
}

/// All-SAT enumeration of the reachable values of `r`: solve for a model,
/// record the value, exclude it, and repeat until UNSAT (the set is then
/// exhaustive and complete) or the cap is exceeded (the value set is unbounded
/// -> `None`). Each returned value is a real model, so forking into them is
/// sound; UNSAT proves no case is missed. This recovers an input-dependent VM
/// dispatch (a name/opcode switch) whose target range is finite even though its
/// input domain is not -- enumerating the OUTPUT, not the input.
#[must_use]
pub fn enumerate_values(dag: &Dag, r: Ref, cap: usize) -> Option<Vec<u64>> {
    let mut cache = HashMap::new();
    let bv = to_bv(dag, r, &mut cache);
    let solver = Solver::new();
    let mut out = Vec::new();
    loop {
        match solver.check() {
            SatResult::Unsat => {
                out.sort_unstable();
                return Some(out); // exhaustive
            }
            SatResult::Sat => {}
            SatResult::Unknown => return None,
        }
        let v = solver.get_model()?.eval(&bv, true)?.as_u64()?;
        out.push(v);
        if out.len() > cap {
            return None; // unbounded target set -> not a finite dispatch
        }
        let vc = BV::from_u64(v, bv.get_size());
        solver.assert(&bv.eq(&vc).not());
    }
}

/// All-SAT enumeration of the values of `r` that lie in `[lo, hi)` (unsigned).
/// Used to resolve a key-dependent dispatch (`target = base + f(key)` for an
/// unknown key, e.g. a loader-provided register VMProtect uses as a decrypt key)
/// by enumerating the targets that land in the code image rather than solving for
/// the key: constrain the OUTPUT to the valid range, enumerate it. `None` if the
/// in-range set exceeds `cap` (the constraint is too loose to pin a dispatch).
#[must_use]
pub fn enumerate_in_range(dag: &Dag, r: Ref, lo: u64, hi: u64, cap: usize) -> Option<Vec<u64>> {
    let mut cache = HashMap::new();
    let bv = to_bv(dag, r, &mut cache);
    let sz = bv.get_size();
    let solver = Solver::new();
    solver.assert(&bv.bvuge(&BV::from_u64(lo, sz)));
    solver.assert(&bv.bvult(&BV::from_u64(hi, sz)));
    let mut out = Vec::new();
    loop {
        match solver.check() {
            SatResult::Unsat => {
                out.sort_unstable();
                return Some(out);
            }
            SatResult::Sat => {}
            SatResult::Unknown => return None,
        }
        let v = solver.get_model()?.eval(&bv, true)?.as_u64()?;
        out.push(v);
        if out.len() > cap {
            return None;
        }
        solver.assert(&bv.eq(&BV::from_u64(v, sz)).not());
    }
}

/// Resolve a dispatch whose target reads image memory keyed on an unknown value.
/// `loads` gives, per memory read in `target`, its `(load_ref, addr_ref, [(addr,
/// value)])` -- the image bytes at every address its (bounded) address can take.
/// Each read is bound to the image (`addr` must be one of those addresses and the
/// load equals the image value there), so the solver knows the memory the key
/// decrypts, and the `target in [lo, hi)` constraint pins the reachable in-image
/// targets. All-SAT over `target`, capped. `None` if the set exceeds `cap`.
#[must_use]
pub fn solve_keyed(
    dag: &Dag,
    target: Ref,
    loads: &[(Ref, Ref, Vec<(u64, u64)>)],
    lo: u64,
    hi: u64,
    cap: usize,
) -> Option<Vec<u64>> {
    let mut cache = HashMap::new();
    let tbv = to_bv(dag, target, &mut cache);
    let sz = tbv.get_size();
    let solver = Solver::new();
    for (lref, addr, pairs) in loads {
        if pairs.is_empty() {
            return None;
        }
        let lbv = to_bv(dag, *lref, &mut cache);
        let abv = to_bv(dag, *addr, &mut cache);
        let asz = abv.get_size();
        let lsz = lbv.get_size();
        let mut addr_is_known = None::<z3::ast::Bool>;
        for (a, v) in pairs {
            let is_a = abv.eq(&BV::from_u64(*a, asz));
            // addr == a  =>  load == image[a]
            solver.assert(&is_a.implies(&lbv.eq(&BV::from_u64(*v, lsz))));
            addr_is_known = Some(match addr_is_known {
                None => is_a,
                Some(acc) => z3::ast::Bool::or(&[&acc, &is_a]),
            });
        }
        if let Some(known) = addr_is_known {
            solver.assert(&known); // the address must be one we modelled
        }
    }
    solver.assert(&tbv.bvuge(&BV::from_u64(lo, sz)));
    solver.assert(&tbv.bvult(&BV::from_u64(hi, sz)));
    let mut out = Vec::new();
    loop {
        match solver.check() {
            SatResult::Unsat => {
                out.sort_unstable();
                return Some(out);
            }
            SatResult::Sat => {}
            SatResult::Unknown => return None,
        }
        let v = solver.get_model()?.eval(&tbv, true)?.as_u64()?;
        out.push(v);
        if out.len() > cap {
            return None;
        }
        solver.assert(&tbv.eq(&BV::from_u64(v, sz)).not());
    }
}

/// Prove `a` and `b` are equal for all inputs (shared variables via one cache).
#[must_use]
pub fn equal(dag: &Dag, a: Ref, b: Ref) -> bool {
    if dag.width(a).0 != dag.width(b).0 {
        return false;
    }
    let mut cache = HashMap::new();
    let ba = to_bv(dag, a, &mut cache);
    let bb = to_bv(dag, b, &mut cache);
    let solver = Solver::new();
    solver.assert(&ba.eq(&bb).not());
    solver.check() == SatResult::Unsat
}
