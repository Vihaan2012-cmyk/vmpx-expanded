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
            Node::Intrinsic { w, name, args } => {
                // Constant-fold a deterministic intrinsic (flag computations,
                // mulhi, ...) over concrete arguments. This collapses the flag
                // soup VMProtect threads through address arithmetic.
                let nm = self.dag.str_name(name).to_owned();
                let consts: Option<Vec<(Width, u64)>> = args
                    .iter()
                    .map(|&a| self.dag.as_const(a).map(|v| (self.dag.width(a), v)))
                    .collect();
                if let Some(cs) = consts
                    && let Some(v) = eval_intrinsic(&nm, &cs)
                {
                    return Some(self.dag.konst(w, v));
                }
                None
            }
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
                // Nested self-cancellation (XOR is associative + self-inverse):
                // a ^ (a ^ b) = b, a ^ (b ^ a) = b, (a ^ b) ^ a = b, (b ^ a) ^ a = b.
                // The branchless `select` the lifter emits relies on this to drop an
                // opaque arm (e.g. bsr(0)) that appears on both sides.
                if let Node::Bin { op: BinOp::Xor, a: x, b: y, .. } = *self.dag.node(b) {
                    if x == a {
                        return Some(y);
                    }
                    if y == a {
                        return Some(x);
                    }
                }
                if let Node::Bin { op: BinOp::Xor, a: x, b: y, .. } = *self.dag.node(a) {
                    if x == b {
                        return Some(y);
                    }
                    if y == b {
                        return Some(x);
                    }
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
            // Sign-extend the `bits`-wide value to a full i64 first, then shift
            // arithmetically. The previous `| !m` idiom degenerated to a LOGICAL
            // shift at width 64 (where `!m == 0`), corrupting `sar r64,cl`.
            let s = (y % u64::from(bits)) as u32;
            let ext = 64 - bits;
            let sx = ((x << ext) as i64) >> ext; // bits -> i64 sign extension
            (sx >> s) as u64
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

fn sign_bit(w: Width, x: u64) -> u64 {
    ((x & w.mask()) >> (w.bits() - 1)) & 1
}

/// Constant-fold a deterministic intrinsic over concrete `(width, value)` args.
/// Mirrors the lifter's flag/mulhi semantics (`vmpx_disasm::native_expr`). Flag
/// results are 0/1; unknown names return `None` (stay opaque).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::many_single_char_names)]
pub(crate) fn eval_intrinsic(name: &str, args: &[(Width, u64)]) -> Option<u64> {
    let f = u64::from;
    let tr = |w: Width, v: u64| v & w.mask();
    Some(match (name, args) {
        ("zf", [(w, r)]) => f(tr(*w, *r) == 0),
        ("sf", [(w, r)]) => sign_bit(*w, *r),
        ("pf", [(_, r)]) => f((r & 0xFF).count_ones() % 2 == 0),
        ("cf_add", [(w, a), (_, b)]) => {
            f((u128::from(tr(*w, *a)) + u128::from(tr(*w, *b)) >> w.bits()) & 1 == 1)
        }
        ("of_add", [(w, a), (_, b)]) => {
            let r = tr(*w, a.wrapping_add(*b));
            sign_bit(*w, (a ^ r) & (b ^ r))
        }
        ("af_add", [(w, a), (_, b)]) => ((a ^ b ^ tr(*w, a.wrapping_add(*b))) >> 4) & 1,
        ("cf_sub", [(w, a), (_, b)]) => f(tr(*w, *a) < tr(*w, *b)),
        ("of_sub", [(w, a), (_, b)]) => {
            let r = tr(*w, a.wrapping_sub(*b));
            sign_bit(*w, (a ^ b) & (a ^ r))
        }
        ("af_sub", [(w, a), (_, b)]) => ((a ^ b ^ tr(*w, a.wrapping_sub(*b))) >> 4) & 1,
        ("cf_adc", [(w, a), (_, b), (_, c)]) => {
            let s = u128::from(tr(*w, *a)) + u128::from(tr(*w, *b)) + u128::from(c & 1);
            f((s >> w.bits()) & 1 == 1)
        }
        ("of_adc", [(w, a), (_, b), (_, c)]) => {
            let r = tr(*w, a.wrapping_add(*b).wrapping_add(c & 1));
            sign_bit(*w, (a ^ r) & (b ^ r))
        }
        ("af_adc", [(w, a), (_, b), (_, c)]) => {
            ((a ^ b ^ tr(*w, a.wrapping_add(*b).wrapping_add(c & 1))) >> 4) & 1
        }
        ("cf_sbb", [(w, a), (_, b), (_, c)]) => {
            f(u128::from(tr(*w, *a)) < u128::from(tr(*w, *b)) + u128::from(c & 1))
        }
        ("of_sbb", [(w, a), (_, b), (_, c)]) => {
            let r = tr(*w, a.wrapping_sub(*b).wrapping_sub(c & 1));
            sign_bit(*w, (a ^ b) & (a ^ r))
        }
        ("af_sbb", [(w, a), (_, b), (_, c)]) => {
            ((a ^ b ^ tr(*w, a.wrapping_sub(*b).wrapping_sub(c & 1))) >> 4) & 1
        }
        ("mulhi_u", [(w, a), (_, b)]) => {
            ((u128::from(tr(*w, *a)) * u128::from(tr(*w, *b))) >> w.bits()) as u64
        }
        // Bit-scan: index of the highest/lowest set bit. Undefined for a zero
        // source (the lifter models "dest unchanged" via a select around this),
        // so decline there.
        ("bsr", [(w, a)]) => {
            let v = tr(*w, *a);
            if v == 0 {
                return None;
            }
            u64::from(63 - v.leading_zeros())
        }
        ("bsf", [(w, a)]) => {
            let v = tr(*w, *a);
            if v == 0 {
                return None;
            }
            u64::from(v.trailing_zeros())
        }
        // `bswap r16` is architecturally undefined; real hardware (and the
        // emulator / Unicorn) zero the 16-bit register.
        ("undefined_bswap16", [_]) => 0,
        // SHRD with a masked count 16..=31 (only reachable for a 16-bit operand) is
        // undefined, but the 32-bit-wide barrel shifter produces a deterministic
        // value VMProtect fingerprints; the native-probed formula (matching the
        // emulator): res = ((dest << (32-c)) | (src >> (c-16))) & 0xffff.
        ("undefined_shrd_overshift", [(_, d), (_, s), (_, cnt)]) => {
            let c = *cnt & 0x1f;
            if !(16..32).contains(&c) {
                return None;
            }
            (((d & 0xffff) << (32 - c)) | ((s & 0xffff) >> (c - 16))) & 0xffff
        }
        // SHLD overshift: the emulator leaves the destination UNCHANGED (its first
        // argument is the old dest), so fold to it rather than stay opaque.
        ("undefined_shld_overshift", [(w, d), _, _]) => tr(*w, *d),
        // Rotate-through-carry (the lifter leaves W64 RC[LR] as an opaque
        // intrinsic). Fold over `bits+1` bits: the value result (low `bits`) and
        // the carry-out bit. Args: (value, carry-in, count). Count is masked to
        // 5/6 bits then taken mod `bits+1`; count 0 is a no-op.
        ("unmodeled_rcl" | "unmodeled_rcr" | "unmodeled_rcl_cf" | "unmodeled_rcr_cf", [(w, v), (_, c), (_, n)]) => {
            let bits = u64::from(w.bits());
            let modulus = bits + 1;
            let cmask = if bits == 64 { 0x3f } else { 0x1f };
            let k = (n & cmask) % modulus;
            let vv = *v & w.mask();
            let want_cf = name.ends_with("_cf");
            if k == 0 {
                if want_cf { c & 1 } else { vv }
            } else {
                let full: u128 = (1u128 << modulus) - 1;
                let combined: u128 = (u128::from(c & 1) << bits) | u128::from(vv);
                let left = name.starts_with("unmodeled_rcl");
                let rot = if left {
                    (combined << k) | (combined >> (modulus - k))
                } else {
                    (combined >> k) | (combined << (modulus - k))
                } & full;
                if want_cf {
                    ((rot >> bits) & 1) as u64
                } else {
                    (rot as u64) & w.mask()
                }
            }
        }
        _ => return None,
    })
}
