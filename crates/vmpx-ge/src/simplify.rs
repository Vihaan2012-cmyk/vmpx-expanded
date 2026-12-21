//! The simplifier: the heart of a strong symex.
//!
//! Bottom-up, `Ref`-memoised rewriting over the interned DAG. It folds
//! constants, applies algebraic identities, cancels the reversible
//! permutations VMProtect threads through the VM key/VIP (rol/ror/bswap/not/xor
//! chains), and collapses the mixed boolean-arithmetic (MBA) identities that
//! obfuscators rewrite plain arithmetic into. Because it is memoised on `Ref`,
//! the whole pass is linear in DAG size even when the logical tree is
//! exponential.

use std::collections::HashMap;

use crate::ir::{BinOp, Dag, Node, Ref, ResizeOp, UnOp, Width};

/// Simplify `r` and every subexpression; returns the simplified handle.
#[must_use]
pub fn simplify(dag: &mut Dag, r: Ref) -> Ref {
    let mut s = Simplifier { dag, memo: HashMap::new() };
    s.go(r)
}

struct Simplifier<'a> {
    dag: &'a mut Dag,
    memo: HashMap<Ref, Ref>,
}

impl Simplifier<'_> {
    fn go(&mut self, r: Ref) -> Ref {
        if let Some(&out) = self.memo.get(&r) {
            return out;
        }
        let out = self.rebuild_then_rule(r);
        self.memo.insert(r, out);
        out
    }

    /// Simplify children first, rebuild, then fire rules until fixpoint.
    fn rebuild_then_rule(&mut self, r: Ref) -> Ref {
        let rebuilt = match self.dag.node(r).clone() {
            Node::Const { .. } | Node::Input { .. } => r,
            Node::Unary { op, a, .. } => {
                let a = self.go(a);
                self.dag.unary(op, a)
            }
            Node::Bin { op, a, b, .. } => {
                let a = self.go(a);
                let b = self.go(b);
                self.dag.bin(op, a, b)
            }
            Node::Resize { op, w, a } => {
                let a = self.go(a);
                self.dag.resize(op, w, a)
            }
            Node::Select { cond, t, f, .. } => {
                let cond = self.go(cond);
                let t = self.go(t);
                let f = self.go(f);
                self.dag.select(cond, t, f)
            }
            Node::Load { w, addr } => {
                let addr = self.go(addr);
                self.dag.load(w, addr)
            }
            Node::Intrinsic { w, name, args } => {
                let args: Vec<Ref> = args.iter().map(|&a| self.go(a)).collect();
                let name = self.dag.str_name(name).to_owned();
                self.dag.intrinsic(w, &name, args)
            }
        };
        self.rule(rebuilt)
    }

    /// One rewrite step; re-simplifies the result so rules compose.
    fn rule(&mut self, r: Ref) -> Ref {
        if let Some(out) = self.try_rule(r)
            && out != r
        {
            return self.go(out);
        }
        r
    }

    #[allow(clippy::too_many_lines)]
    fn try_rule(&mut self, r: Ref) -> Option<Ref> {
        match self.dag.node(r).clone() {
            Node::Unary { op, w, a } => {
                if let Some(x) = self.dag.as_const(a) {
                    return Some(self.dag.konst(w, eval_un(op, w, x)));
                }
                // involutions: f(f(x)) = x
                if let Node::Unary { op: iop, a: inner, .. } = *self.dag.node(a)
                    && iop == op
                {
                    return Some(inner);
                }
                None
            }
            Node::Resize { op, w, a } => {
                if let Some(x) = self.dag.as_const(a) {
                    let aw = self.dag.width(a);
                    return Some(self.dag.konst(w, eval_resize(op, w, aw, x)));
                }
                // resize to the same width is a no-op
                if self.dag.width(a) == w {
                    return Some(a);
                }
                // Compose nested resizes (kills `Truncate(ZeroExtend(x))` noise).
                let inner = match self.dag.node(a) {
                    Node::Resize { op: iop, a: inner, .. } => Some((*iop, *inner)),
                    _ => None,
                };
                if let Some((iop, x)) = inner {
                    let xw = self.dag.width(x);
                    if op == ResizeOp::Truncate {
                        // Truncating a resized value: high bits are discarded.
                        if xw.0 == w.0 {
                            return Some(x);
                        }
                        if xw.0 > w.0 {
                            return Some(self.dag.resize(ResizeOp::Truncate, w, x));
                        }
                        // w > xw: the inner extension to w is the net effect.
                        return Some(self.dag.resize(iop, w, x));
                    }
                    if op == ResizeOp::ZeroExtend && iop == ResizeOp::ZeroExtend {
                        return Some(self.dag.resize(ResizeOp::ZeroExtend, w, x));
                    }
                }
                None
            }
            Node::Select { cond, t, f, .. } => {
                if let Some(c) = self.dag.as_const(cond) {
                    return Some(if c & 1 == 1 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                None
            }
            Node::Bin { op, w, a, b } => self.bin_rule(op, w, a, b),
            _ => None,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn bin_rule(&mut self, op: BinOp, w: Width, a: Ref, b: Ref) -> Option<Ref> {
        // Constant fold.
        if let (Some(x), Some(y)) = (self.dag.as_const(a), self.dag.as_const(b)) {
            return Some(self.dag.konst(w, eval_bin(op, w, x, y)));
        }
        // Canonicalise commutative ops: constant on the right, else order by Ref.
        if is_commutative(op) {
            let swap = self.dag.as_const(a).is_some()
                || (self.dag.as_const(b).is_none() && a > b);
            if swap {
                return Some(self.dag.bin(op, b, a));
            }
        }
        let zero = self.dag.konst(w, 0);
        let ones = self.dag.konst(w, w.mask());
        match op {
            BinOp::Add => {
                if b == zero {
                    return Some(a);
                }
                // (x + c1) + c2 -> x + (c1+c2)
                if let Some(c2) = self.dag.as_const(b)
                    && let Node::Bin { op: BinOp::Add, a: x, b: c1r, .. } = *self.dag.node(a)
                    && let Some(c1) = self.dag.as_const(c1r)
                {
                    let c = self.dag.konst(w, c1.wrapping_add(c2));
                    return Some(self.dag.bin(BinOp::Add, x, c));
                }
                // MBA: (x ^ y) + 2*(x & y) -> x + y
                if let Some(out) = self.mba_add(a, b) {
                    return Some(out);
                }
                None
            }
            BinOp::Sub => {
                if b == zero {
                    return Some(a);
                }
                if a == b {
                    return Some(zero);
                }
                // Normalise constant subtraction to addition so mixed Add/Sub
                // offset chains reassociate into `base + c` -- essential for
                // memory-address canonicalisation (a VM stack slot written via
                // one offset chain and read via another must alias).
                // `a - c  ->  a + (-c)`.
                if let Some(c) = self.dag.as_const(b) {
                    let neg = self.dag.konst(w, c.wrapping_neg() & w.mask());
                    return Some(self.dag.bin(BinOp::Add, a, neg));
                }
                // (x | y) - (x & y) -> x ^ y
                if let (Some((p, q, BinOp::Or)), Some((r, s, BinOp::And))) =
                    (self.as_bin(a), self.as_bin(b))
                    && same_pair(p, q, r, s)
                {
                    return Some(self.dag.bin(BinOp::Xor, p, q));
                }
                // x - (x & y) -> x & ~y
                if let Some((p, q, BinOp::And)) = self.as_bin(b) {
                    if p == a {
                        let ny = self.dag.unary(UnOp::Not, q);
                        return Some(self.dag.bin(BinOp::And, a, ny));
                    }
                    if q == a {
                        let np = self.dag.unary(UnOp::Not, p);
                        return Some(self.dag.bin(BinOp::And, a, np));
                    }
                }
                None
            }
            BinOp::Mul => {
                if b == zero {
                    return Some(zero);
                }
                if self.dag.as_const(b) == Some(1) {
                    return Some(a);
                }
                None
            }
            BinOp::And => {
                if a == b {
                    return Some(a);
                }
                if b == zero {
                    return Some(zero);
                }
                if b == ones {
                    return Some(a);
                }
                None
            }
            BinOp::Or => {
                if a == b {
                    return Some(a);
                }
                if b == zero {
                    return Some(a);
                }
                if b == ones {
                    return Some(ones);
                }
                None
            }
            BinOp::Xor => {
                if a == b {
                    return Some(zero);
                }
                if b == zero {
                    return Some(a);
                }
                if b == ones {
                    return Some(self.dag.unary(UnOp::Not, a));
                }
                // (x ^ c1) ^ c2 -> x ^ (c1^c2)   (covers x^c^c -> x)
                if let Some(c2) = self.dag.as_const(b)
                    && let Node::Bin { op: BinOp::Xor, a: x, b: c1r, .. } = *self.dag.node(a)
                    && let Some(c1) = self.dag.as_const(c1r)
                {
                    let c = self.dag.konst(w, c1 ^ c2);
                    return Some(self.dag.bin(BinOp::Xor, x, c));
                }
                None
            }
            BinOp::Rol | BinOp::Ror => self.rotate_rule(op, w, a, b),
            BinOp::Shl | BinOp::Shr | BinOp::Sar => {
                if self.dag.as_const(b) == Some(0) {
                    return Some(a);
                }
                None
            }
        }
    }

    /// `(x ^ y) + 2*(x & y)` and `(x & y) + (x | y)` both equal `x + y`.
    fn mba_add(&mut self, a: Ref, b: Ref) -> Option<Ref> {
        for (lhs, rhs) in [(a, b), (b, a)] {
            // (x ^ y) + 2*(x & y) -> x + y
            if let Some((p, q, BinOp::Xor)) = self.as_bin(lhs)
                && let Some((r, s)) = self.as_doubled_and(rhs)
                && same_pair(p, q, r, s)
            {
                return Some(self.dag.bin(BinOp::Add, p, q));
            }
            // (x & y) + (x | y) -> x + y
            if let (Some((p, q, BinOp::And)), Some((r, s, BinOp::Or))) =
                (self.as_bin(lhs), self.as_bin(rhs))
                && same_pair(p, q, r, s)
            {
                return Some(self.dag.bin(BinOp::Add, p, q));
            }
        }
        None
    }

    /// If `r` is `2*(x&y)` -- as `(x&y)*2`, `2*(x&y)`, `(x&y)<<1`, or
    /// `(x&y)+(x&y)` -- return the `(x, y)` of the inner `&`.
    fn as_doubled_and(&self, r: Ref) -> Option<(Ref, Ref)> {
        let inner_and = |this: &Self, t: Ref| match this.as_bin(t) {
            Some((x, y, BinOp::And)) => Some((x, y)),
            _ => None,
        };
        match *self.dag.node(r) {
            Node::Bin { op: BinOp::Mul, a, b, .. } => {
                if self.dag.as_const(b) == Some(2) {
                    return inner_and(self, a);
                }
                if self.dag.as_const(a) == Some(2) {
                    return inner_and(self, b);
                }
                None
            }
            Node::Bin { op: BinOp::Shl, a, b, .. } if self.dag.as_const(b) == Some(1) => {
                inner_and(self, a)
            }
            Node::Bin { op: BinOp::Add, a, b, .. } if a == b => inner_and(self, a),
            _ => None,
        }
    }

    fn rotate_rule(&mut self, op: BinOp, w: Width, a: Ref, b: Ref) -> Option<Ref> {
        let k = self.dag.as_const(b)?;
        let bits = u64::from(w.bits());
        if k % bits == 0 {
            return Some(a);
        }
        // rol(ror(x,k),k) = x and vice-versa; rol(rol(x,k1),k2)=rol(x,k1+k2).
        if let Node::Bin { op: iop, a: x, b: ir, .. } = *self.dag.node(a)
            && matches!(iop, BinOp::Rol | BinOp::Ror)
            && let Some(k1) = self.dag.as_const(ir)
        {
            if iop == inverse(op) {
                // opposite directions cancel by the shared amount
                if k1 % bits == k % bits {
                    return Some(x);
                }
            } else {
                // same direction composes
                let total = (k1 + k) % bits;
                let kc = self.dag.konst(self.dag.width(ir), total);
                return Some(self.dag.bin(op, x, kc));
            }
        }
        None
    }

    fn as_bin(&self, r: Ref) -> Option<(Ref, Ref, BinOp)> {
        match *self.dag.node(r) {
            Node::Bin { op, a, b, .. } => Some((a, b, op)),
            _ => None,
        }
    }
}

fn inverse(op: BinOp) -> BinOp {
    match op {
        BinOp::Rol => BinOp::Ror,
        BinOp::Ror => BinOp::Rol,
        other => other,
    }
}

fn is_commutative(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor)
}

/// Unordered pair equality: `{p,q} == {r,s}`.
fn same_pair(p: Ref, q: Ref, r: Ref, s: Ref) -> bool {
    (p == r && q == s) || (p == s && q == r)
}

pub(crate) fn eval_un(op: UnOp, w: Width, x: u64) -> u64 {
    let m = w.mask();
    match op {
        UnOp::Not => !x & m,
        UnOp::Neg => x.wrapping_neg() & m,
        UnOp::Bswap => (x & m).swap_bytes() >> (64 - w.bits()),
    }
}

pub(crate) fn eval_resize(op: ResizeOp, to: Width, from: Width, x: u64) -> u64 {
    let x = x & from.mask();
    match op {
        ResizeOp::ZeroExtend | ResizeOp::Truncate => x & to.mask(),
        ResizeOp::SignExtend => {
            let sign = 1u64 << (from.bits() - 1);
            let v = if x & sign != 0 { x | !from.mask() } else { x };
            v & to.mask()
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn eval_bin(op: BinOp, w: Width, x: u64, y: u64) -> u64 {
    let m = w.mask();
    let bits = w.bits();
    let out = match op {
        BinOp::Add => x.wrapping_add(y),
        BinOp::Sub => x.wrapping_sub(y),
        BinOp::Mul => x.wrapping_mul(y),
        BinOp::And => x & y,
        BinOp::Or => x | y,
        BinOp::Xor => x ^ y,
        BinOp::Shl => {
            let s = y % u64::from(bits);
            x.wrapping_shl(s as u32)
        }
        BinOp::Shr => {
            let s = y % u64::from(bits);
            (x & m).wrapping_shr(s as u32)
        }
        BinOp::Sar => {
            let s = (y % u64::from(bits)) as u32;
            let sign = 1u64 << (bits - 1);
            if (x & m) & sign != 0 {
                ((x & m) | !m).wrapping_shr(s) | (!m)
            } else {
                (x & m).wrapping_shr(s)
            }
        }
        BinOp::Rol => {
            let s = (y % u64::from(bits)) as u32;
            if s == 0 { x } else { ((x & m) << s) | ((x & m) >> (bits - s)) }
        }
        BinOp::Ror => {
            let s = (y % u64::from(bits)) as u32;
            if s == 0 { x } else { ((x & m) >> s) | ((x & m) << (bits - s)) }
        }
    };
    out & m
}
