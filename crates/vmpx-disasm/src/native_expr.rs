use std::sync::Arc;

use crate::native_lift::{Algebra, AlgebraError, BinOp, Resize, UnOp, Width};

/// Self-contained expression tree used as the default lifter domain.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct NativeExpr(Arc<NativeNode>);

#[derive(Debug, Eq, Hash, PartialEq)]
pub enum NativeNode {
    Const {
        width: Width,
        value: u64,
    },
    Input {
        width: Width,
        name: String,
    },
    Load {
        width: Width,
        address: NativeExpr,
    },
    Unary {
        op: UnOp,
        value: NativeExpr,
    },
    Binary {
        op: BinOp,
        left: NativeExpr,
        right: NativeExpr,
    },
    Resize {
        kind: Resize,
        width: Width,
        value: NativeExpr,
    },
    Intrinsic {
        width: Width,
        name: String,
        args: Vec<NativeExpr>,
    },
}

impl NativeExpr {
    fn new(node: NativeNode) -> Self {
        Self(Arc::new(node))
    }

    #[must_use]
    pub fn node(&self) -> &NativeNode {
        &self.0
    }

    #[must_use]
    pub fn width(&self) -> Width {
        match self.node() {
            NativeNode::Const { width, .. }
            | NativeNode::Input { width, .. }
            | NativeNode::Load { width, .. }
            | NativeNode::Resize { width, .. }
            | NativeNode::Intrinsic { width, .. } => *width,
            NativeNode::Unary { value, .. } => value.width(),
            NativeNode::Binary { left, .. } => left.width(),
        }
    }

    #[must_use]
    pub fn as_const(&self) -> Option<u64> {
        match self.node() {
            NativeNode::Const { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Concretely evaluates the tree. `input` resolves named inputs, `load`
    /// resolves entry-state memory reads. Returns `None` for an unknown intrinsic.
    pub fn eval(
        &self,
        input: &dyn Fn(&str) -> u64,
        load: &dyn Fn(u64, Width) -> u64,
    ) -> Option<u64> {
        Some(match self.node() {
            NativeNode::Const { value, .. } => *value,
            NativeNode::Input { width, name } => width.truncate(input(name)),
            NativeNode::Load { width, address } => {
                width.truncate(load(address.eval(input, load)?, *width))
            }
            NativeNode::Unary { op, value } => {
                eval_unary(*op, value.width(), value.eval(input, load)?)
            }
            NativeNode::Binary { op, left, right } => eval_binary(
                *op,
                left.width(),
                left.eval(input, load)?,
                right.eval(input, load)?,
            ),
            NativeNode::Resize { kind, width, value } => {
                eval_resize(*kind, value.width(), *width, value.eval(input, load)?)
            }
            NativeNode::Intrinsic { width, name, args } => {
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    values.push((arg.width(), arg.eval(input, load)?));
                }
                width.truncate(eval_intrinsic(name, &values)?)
            }
        })
    }

    /// Rebuilds the tree through [`NativeAlgebra`] (so it re-folds), replacing
    /// `Input` leaves via `input` and `Load` leaves via `load`. `load` is called
    /// with the already-substituted address and the load width; returning `None`
    /// from either keeps the original node. A replacement must have the same width
    /// as the node it replaces, or a parent construction will fail.
    ///
    /// This is the cross-block state-composition primitive for the symbolic
    /// follower: `input` maps `rXX_in` to the accumulated register expression,
    /// `load` resolves a block-entry memory read against the accumulated store.
    ///
    /// # Errors
    /// Propagates any [`AlgebraError`] from rebuilding (e.g. a width mismatch
    /// introduced by a replacement).
    pub fn substitute(
        &self,
        input: &dyn Fn(&str, Width) -> Option<NativeExpr>,
        load: &dyn Fn(&NativeExpr, Width) -> Option<NativeExpr>,
    ) -> Result<NativeExpr, AlgebraError> {
        let alg = NativeAlgebra;
        Ok(match self.node() {
            NativeNode::Const { width, value } => alg.constant(*width, *value),
            NativeNode::Input { width, name } => {
                input(name, *width).unwrap_or_else(|| alg.input(*width, name))
            }
            NativeNode::Load { width, address } => {
                let address = address.substitute(input, load)?;
                load(&address, *width).map_or_else(|| alg.load(*width, address), |v| v)
            }
            NativeNode::Unary { op, value } => alg.unary(*op, value.substitute(input, load)?)?,
            NativeNode::Binary { op, left, right } => alg.binary(
                *op,
                left.substitute(input, load)?,
                right.substitute(input, load)?,
            )?,
            NativeNode::Resize { kind, width, value } => {
                alg.resize(*kind, *width, value.substitute(input, load)?)?
            }
            NativeNode::Intrinsic { width, name, args } => {
                let mut new_args = Vec::with_capacity(args.len());
                for arg in args {
                    new_args.push(arg.substitute(input, load)?);
                }
                alg.intrinsic(*width, name, new_args)
            }
        })
    }
}

pub(crate) fn eval_unary(op: UnOp, width: Width, value: u64) -> u64 {
    width.truncate(match op {
        UnOp::Not => !value,
        UnOp::Neg => value.wrapping_neg(),
    })
}

/// Fixed-width semantics with mathematical shift counts: a shift of at least
/// the width yields 0 (or the sign fill for `Sar`), rotates are taken modulo the width.
pub(crate) fn eval_binary(op: BinOp, width: Width, left: u64, right: u64) -> u64 {
    let bits = u64::from(width.bits());
    let l = width.truncate(left);
    let r = width.truncate(right);
    let result = match op {
        BinOp::Add => l.wrapping_add(r),
        BinOp::Sub => l.wrapping_sub(r),
        BinOp::Mul => l.wrapping_mul(r),
        BinOp::And => l & r,
        BinOp::Or => l | r,
        BinOp::Xor => l ^ r,
        BinOp::Shl => {
            if r >= bits {
                0
            } else {
                l << r
            }
        }
        BinOp::Shr => {
            if r >= bits {
                0
            } else {
                l >> r
            }
        }
        BinOp::Sar => {
            let signed = width.sign_extend(l).cast_signed();
            (signed >> r.min(bits - 1)).cast_unsigned()
        }
        BinOp::Rol | BinOp::Ror => {
            let k = r % bits;
            let k = if op == BinOp::Rol {
                k
            } else {
                (bits - k) % bits
            };
            if k == 0 {
                l
            } else {
                (l << k) | (l >> (bits - k))
            }
        }
    };
    width.truncate(result)
}

pub(crate) fn eval_resize(kind: Resize, from: Width, to: Width, value: u64) -> u64 {
    let v = from.truncate(value);
    to.truncate(match kind {
        Resize::Truncate | Resize::ZeroExtend => v,
        Resize::SignExtend => from.sign_extend(v),
    })
}

fn sign_bit(width: Width, value: u64) -> u64 {
    (width.truncate(value) >> (width.bits() - 1)) & 1
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]
/// Rotate `v` (width `w`) through the carry `cin` by `cnt` positions (x86 RCR/RCL
/// semantics). Returns `(result_value, carry_out)`. The count is masked to 5 bits
/// (w<64) or 6 bits (w=64), then reduced modulo `bits+1` (the carry adds one bit).
fn eval_rotate_carry(left: bool, w: Width, v: u64, cin: u64, cnt: u64) -> (u64, u64) {
    let bits = u64::from(w.bits());
    let modulus = bits + 1;
    let arch_mask = if w == Width::W64 { 63 } else { 31 };
    let k = (cnt & arch_mask) % modulus;
    let v = w.truncate(v);
    let c = cin & 1;
    if k == 0 {
        return (v, c);
    }
    let mask = (1u128 << modulus) - 1;
    let full: u128 = (u128::from(c) << bits) | u128::from(v);
    // Split the shifts so neither intermediate exceeds `modulus` bits (avoids a
    // u128 overflow for the 65-bit, k=64 case).
    let r = if left {
        let lo = (full & ((1u128 << (modulus - k)) - 1)) << k;
        (lo | (full >> (modulus - k))) & mask
    } else {
        let hi = (full & ((1u128 << k) - 1)) << (modulus - k);
        ((full >> k) | hi) & mask
    };
    let value = (r & ((1u128 << bits) - 1)) as u64;
    let carry = ((r >> bits) & 1) as u64;
    (value, carry)
}

/// Recognize a "byte-range placement" term: `n` contiguous bytes of some base
/// `X` starting at byte `s`, positioned at byte `s`, optionally bytewise-negated
/// -- `ZeroExtend([Not](Truncate_{8n}(X)))` (s=0) or
/// `Shl(ZeroExtend([Not](Truncate_{8n}(Shr(X, 8s)))), 8s)` (s>0). Returns
/// `(X, s, n, neg)` where `neg` marks a per-lane `Not` (VMProtect's NOR/NAND
/// gates emit the bytewise complement of a value across the lanes).
/// Generalizes a single-byte placement (n=1) to an already-folded multi-byte
/// prefix (n=2/4), so a sub-recompose that collapsed first is still recognized
/// as its byte range when the enclosing OR is examined (left-assoc OR trees).
fn byte_range(e: &NativeExpr) -> Option<(NativeExpr, u32, u32, bool)> {
    let (core, shift) = match e.node() {
        NativeNode::Binary { op: BinOp::Shl, left, right } => {
            let s = right.as_const()?;
            if s == 0 || s % 8 != 0 {
                return None;
            }
            (left.clone(), u32::try_from(s).ok()?)
        }
        _ => (e.clone(), 0),
    };
    let NativeNode::Resize { kind: Resize::ZeroExtend, value: inner, .. } = core.node() else {
        return None;
    };
    // An optional bytewise `Not` sits just inside the ZeroExtend.
    let (inner, neg) = match inner.node() {
        NativeNode::Unary { op: UnOp::Not, value } => (value, true),
        _ => (inner, false),
    };
    let NativeNode::Resize { kind: Resize::Truncate, value: v, width: tw } = inner.node() else {
        return None;
    };
    let nbytes = tw.bits() / 8;
    let s = shift / 8;
    if s == 0 {
        return Some((canon_base(v, 0, nbytes), 0, nbytes, neg));
    }
    let NativeNode::Binary { op: BinOp::Shr, left: x, right: amt } = v.node() else {
        return None;
    };
    if amt.as_const()? != u64::from(shift) {
        return None;
    }
    Some((canon_base(x, s, nbytes), s, nbytes, neg))
}

/// Strip `ZeroExtend`/`Truncate` wrappers off a byte-range base `x` while the
/// requested byte range `[start, start+n)` stays wholly inside the inner value
/// (so the bytes are bit-identical to the inner's). This canonicalizes bases
/// that differ only by width-juggling -- e.g. byte 0 of a value whose low byte
/// the algebra already simplified to a narrower load, vs. byte 1 reached through
/// `Truncate32(ZeroExtend64(load))` -- so a recompose over mixed-width lanes is
/// still recognized as one base.
fn canon_base(x: &NativeExpr, start: u32, n: u32) -> NativeExpr {
    let top = (start + n) * 8; // bits covering the range's MSB
    let mut cur = x.clone();
    loop {
        match cur.node() {
            NativeNode::Resize { kind: Resize::ZeroExtend, value: y, .. }
                if top <= y.width().bits() =>
            {
                cur = y.clone();
            }
            NativeNode::Resize { kind: Resize::Truncate, value: y, width: t, .. }
                if top <= t.bits() =>
            {
                cur = y.clone();
            }
            _ => return cur,
        }
    }
}

thread_local! {
    static RELAX_RECOMPOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Allow the byte-recompose fold to accept a base WIDER than the OR (recomposing
/// the low M bytes of a wider value == `Truncate_W` of it). Off by default: it is
/// correct but, fired on every large in-flight expression during the follower's
/// hot build loop, it feeds `Truncate_W(bigexpr)` into the truncate-distribute
/// fold and goes quadratic. Enable it only for a ONE-SHOT re-fold of the final
/// output exprs (whose bases are temp leaves, so distribution cannot recurse).
pub fn set_relax_recompose(v: bool) {
    RELAX_RECOMPOSE.with(|c| c.set(v));
}

fn relax_recompose() -> bool {
    RELAX_RECOMPOSE.with(std::cell::Cell::get)
}

/// Whether `e`'s value provably fits in `s` low bits (so a logical shift right
/// by `s` is zero). Sound and conservative: a `ZeroExtend(Y)` has no set bit at
/// or above `width(Y)`, a `Truncate` to `t` none at or above `t`, and a constant
/// speaks for itself.
fn fits_in_bits(e: &NativeExpr, s: u64) -> bool {
    match e.node() {
        NativeNode::Const { value, .. } => s >= 64 || *value < (1u64 << s),
        NativeNode::Resize { kind: Resize::ZeroExtend, value, .. } => {
            u64::from(value.width().bits()) <= s
        }
        NativeNode::Resize { kind: Resize::Truncate, width, .. } => u64::from(width.bits()) <= s,
        _ => false,
    }
}

/// Whether `a` and `b` are bitwise complements: a `Not` of each other, or two
/// constants whose XOR is all-ones at `width`.
fn complement(a: &NativeExpr, b: &NativeExpr, width: Width) -> bool {
    if matches!(a.node(), NativeNode::Unary { op: UnOp::Not, value } if value == b) {
        return true;
    }
    if matches!(b.node(), NativeNode::Unary { op: UnOp::Not, value } if value == a) {
        return true;
    }
    matches!((a.as_const(), b.as_const()), (Some(x), Some(y)) if (x ^ y) == width.mask())
}

/// If `l` and `r` are both `inner_op` of two operands and the operands of `r`
/// are the bitwise complements of the operands of `l` (in either order), return
/// those operands `(a, b)`. This is the shared shape behind VMProtect's XOR
/// identities: `(a|b) & (~a|~b) == a^b` (inner_op = Or) and its dual
/// `(a&b) | (~a&~b) == ~(a^b)` (inner_op = And).
fn complementary_pair(
    l: &NativeExpr,
    r: &NativeExpr,
    inner_op: BinOp,
    width: Width,
) -> Option<(NativeExpr, NativeExpr)> {
    let pair = |e: &NativeExpr| match e.node() {
        NativeNode::Binary { op, left, right } if *op == inner_op => {
            Some((left.clone(), right.clone()))
        }
        _ => None,
    };
    let (a, b) = pair(l)?;
    let (c, d) = pair(r)?;
    if (complement(&a, &c, width) && complement(&b, &d, width))
        || (complement(&a, &d, width) && complement(&b, &c, width))
    {
        Some((a, b))
    } else {
        None
    }
}

fn or_leaves(e: &NativeExpr, out: &mut Vec<NativeExpr>) {
    if let NativeNode::Binary { op: BinOp::Or, left, right } = e.node() {
        or_leaves(left, out);
        or_leaves(right, out);
    } else {
        out.push(e.clone());
    }
}

/// Collapse the MBA identity that recomposes contiguous low bytes of a base `X`
/// back into `X` (a byte-decompose/recompose VMProtect stacks -- recursively --
/// to obscure values). Returns `ZeroExtend_W(Truncate_{8M}(X))` when the OR of
/// `left|right` tiles exactly bytes `0..M` of one base `X` with no gap/overlap
/// (so for `M*8 == width(X)` this is just `X`, and the recursion unwinds to the
/// base). `alg` rebuilds via the resize folds so a nested recompose collapses to
/// its base rather than leaving a `ZeroExtend(Truncate(..))` shell.
fn detect_byte_reconstruct(
    alg: &NativeAlgebra,
    left: &NativeExpr,
    right: &NativeExpr,
    width: Width,
) -> Option<NativeExpr> {
    let mut leaves = Vec::new();
    or_leaves(left, &mut leaves);
    or_leaves(right, &mut leaves);
    if leaves.len() < 2 {
        return None;
    }
    let mut base: Option<NativeExpr> = None;
    let mut covered = 0u32;
    let mut total = 0u32;
    for leaf in &leaves {
        let (x, start, n, lane_neg) = byte_range(leaf)?;
        if n == 0 {
            return None;
        }
        // Normalize a bytewise-negated lane into the base: byte k of `~X` can be
        // written `~(byte k of X)` (Not just inside the ZeroExtend) or
        // `byte k of ~X` (Not on the base, reached through a Shr). Folding the
        // lane `Not` onto the base makes both forms share one base `~X`.
        let x = if lane_neg { alg.unary(UnOp::Not, x).ok()? } else { x };
        match &base {
            Some(b) if *b != x => return None,
            None => base = Some(x),
            _ => {}
        }
        for i in start..start + n {
            if i >= 8 || covered & (1 << i) != 0 {
                return None;
            }
            covered |= 1 << i;
        }
        total += n;
    }
    let base = base?;
    // The covered bytes must tile a contiguous low range `0..total` exactly.
    if covered != (1u32 << total) - 1 {
        return None;
    }
    let tw = Width::from_bytes(total as usize)?;
    if tw.bits() > base.width().bits() || (!relax_recompose() && base.width().bits() > width.bits())
    {
        return None;
    }
    let low = alg.resize(Resize::Truncate, tw, base).ok()?;
    alg.resize(Resize::ZeroExtend, width, low).ok()
}

fn eval_intrinsic(name: &str, args: &[(Width, u64)]) -> Option<u64> {
    let flag = u64::from;
    match (name, args) {
        ("zf", [(w, r)]) => Some(flag(w.truncate(*r) == 0)),
        ("sf", [(w, r)]) => Some(sign_bit(*w, *r)),
        ("pf", [(_, r)]) => Some(flag((r & 0xFF).count_ones() % 2 == 0)),
        ("cf_add", [(w, a), (_, b)]) => {
            let sum = u128::from(w.truncate(*a)) + u128::from(w.truncate(*b));
            Some(flag((sum >> w.bits()) & 1 == 1))
        }
        ("of_add", [(w, a), (_, b)]) => {
            let r = w.truncate(a.wrapping_add(*b));
            Some(sign_bit(*w, (a ^ r) & (b ^ r)))
        }
        ("af_add", [(w, a), (_, b)]) => {
            let r = w.truncate(a.wrapping_add(*b));
            Some(((a ^ b ^ r) >> 4) & 1)
        }
        ("cf_sub", [(w, a), (_, b)]) => Some(flag(w.truncate(*a) < w.truncate(*b))),
        ("of_sub", [(w, a), (_, b)]) => {
            let r = w.truncate(a.wrapping_sub(*b));
            Some(sign_bit(*w, (a ^ b) & (a ^ r)))
        }
        ("af_sub", [(w, a), (_, b)]) => {
            let r = w.truncate(a.wrapping_sub(*b));
            Some(((a ^ b ^ r) >> 4) & 1)
        }
        ("cf_adc", [(w, a), (_, b), (_, c)]) => {
            let sum = u128::from(w.truncate(*a)) + u128::from(w.truncate(*b)) + u128::from(*c & 1);
            Some(flag((sum >> w.bits()) & 1 == 1))
        }
        ("of_adc", [(w, a), (_, b), (_, c)]) => {
            let r = w.truncate(a.wrapping_add(*b).wrapping_add(*c & 1));
            Some(sign_bit(*w, (a ^ r) & (b ^ r)))
        }
        ("af_adc", [(w, a), (_, b), (_, c)]) => {
            let r = w.truncate(a.wrapping_add(*b).wrapping_add(*c & 1));
            Some(((a ^ b ^ r) >> 4) & 1)
        }
        ("cf_sbb", [(w, a), (_, b), (_, c)]) => Some(flag(
            u128::from(w.truncate(*a)) < u128::from(w.truncate(*b)) + u128::from(*c & 1),
        )),
        ("of_sbb", [(w, a), (_, b), (_, c)]) => {
            let r = w.truncate(a.wrapping_sub(*b).wrapping_sub(*c & 1));
            Some(sign_bit(*w, (a ^ b) & (a ^ r)))
        }
        ("af_sbb", [(w, a), (_, b), (_, c)]) => {
            let r = w.truncate(a.wrapping_sub(*b).wrapping_sub(*c & 1));
            Some(((a ^ b ^ r) >> 4) & 1)
        }
        ("mulhi_u", [(w, a), (_, b)]) => {
            let p = u128::from(w.truncate(*a)) * u128::from(w.truncate(*b));
            Some((p >> w.bits()) as u64)
        }
        ("mulhi_s", [(w, a), (_, b)]) => {
            let p = i128::from(w.sign_extend(*a).cast_signed())
                * i128::from(w.sign_extend(*b).cast_signed());
            Some((p >> w.bits()) as u64)
        }
        // `bsf`/`bsr` of 0 is architecturally UNDEFINED (dest unchanged on real HW);
        // VMProtect uses them in obfuscation that cancels, so fold 0 -> 0 to keep the
        // expression collapsing rather than stalling as an unfoldable intrinsic.
        ("bsf", [(w, a)]) => {
            let v = w.truncate(*a);
            Some(if v == 0 { 0 } else { u64::from(v.trailing_zeros()) })
        }
        ("bsr", [(w, a)]) => {
            let v = w.truncate(*a);
            Some(if v == 0 { 0 } else { u64::from(v.ilog2()) })
        }
        ("udiv_q" | "udiv_r" | "sdiv_q" | "sdiv_r", [(w, hi), (_, lo), (_, d)]) => {
            eval_div(name, *w, *hi, *lo, *d)
        }
        // `bswap` on a 16-bit operand is architecturally UNDEFINED; on real x86 the
        // 16-bit register reads back as 0 (its bytes are swapped out to bits 16-31,
        // which the 16-bit read discards). VMProtect uses this quirk as obfuscation,
        // so modeling it concretely lets the MBA it wraps collapse.
        ("undefined_bswap16", [(_, _)]) => Some(0),
        // The GS/FS segment-base value (`rdgsbase`-style read). Bind it to the same
        // synthetic TEB base the lifter serves GS/FS accesses from, so the two agree.
        ("segment_base_gs" | "segment_base_fs", _) => Some(crate::native_lift::SYNTHETIC_TEB_BASE),
        // Rotate-through-carry (the lifter's opaque form for a count it can't widen,
        // esp. `rcr/rcl r64`). VMProtect's VIP MBA leans on these; folding them over
        // concrete operands collapses the whole expression. args = [value, CF, count].
        ("unmodeled_rcr", [(w, v), (_, c), (_, n)]) => Some(eval_rotate_carry(false, *w, *v, *c, *n).0),
        ("unmodeled_rcl", [(w, v), (_, c), (_, n)]) => Some(eval_rotate_carry(true, *w, *v, *c, *n).0),
        ("unmodeled_rcr_cf", [(w, v), (_, c), (_, n)]) => Some(eval_rotate_carry(false, *w, *v, *c, *n).1),
        ("unmodeled_rcl_cf", [(w, v), (_, c), (_, n)]) => Some(eval_rotate_carry(true, *w, *v, *c, *n).1),
        _ => None,
    }
}

/// `hi:lo / d` at width `w`. `None` where hardware raises #DE (zero divisor or
/// quotient overflow), so the value is simply undefined there.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn eval_div(name: &str, w: Width, hi: u64, lo: u64, d: u64) -> Option<u64> {
    let bits = w.bits();
    let lo = w.truncate(lo);
    if name.starts_with('u') {
        let (hi, d) = (w.truncate(hi), w.truncate(d));
        let dividend = (u128::from(hi) << bits) | u128::from(lo);
        let q = dividend.checked_div(u128::from(d))?;
        let r = dividend.checked_rem(u128::from(d))?;
        if q > u128::from(w.mask()) {
            return None;
        }
        return Some(if name.ends_with('q') {
            q as u64
        } else {
            r as u64
        });
    }
    let hi = i128::from(w.sign_extend(hi).cast_signed());
    let d = i128::from(w.sign_extend(d).cast_signed());
    let dividend = (hi << bits) | i128::from(lo);
    let q = dividend.checked_div(d)?;
    let r = dividend.checked_rem(d)?;
    let half = 1i128 << (bits - 1);
    if q < -half || q >= half {
        return None;
    }
    Some(if name.ends_with('q') {
        q as u64
    } else {
        r as u64
    })
}

/// Default [`Algebra`] with constant folding and a few identity rewrites.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeAlgebra;

impl Algebra for NativeAlgebra {
    type Expr = NativeExpr;

    fn constant(&self, width: Width, value: u64) -> NativeExpr {
        NativeExpr::new(NativeNode::Const {
            width,
            value: width.truncate(value),
        })
    }

    fn input(&self, width: Width, name: &str) -> NativeExpr {
        NativeExpr::new(NativeNode::Input {
            width,
            name: name.to_owned(),
        })
    }

    fn load(&self, width: Width, address: NativeExpr) -> NativeExpr {
        NativeExpr::new(NativeNode::Load { width, address })
    }

    fn unary(&self, op: UnOp, value: NativeExpr) -> Result<NativeExpr, AlgebraError> {
        if let Some(c) = value.as_const() {
            return Ok(self.constant(value.width(), eval_unary(op, value.width(), c)));
        }
        // Involution: `Not(Not X) == X`, `Neg(Neg X) == X`. VMProtect's flag/VIP
        // MBA stacks these; without the fold every layer doubles the tree and the
        // follower widens on a value that is really just `X`.
        if let NativeNode::Unary { op: inner_op, value: inner } = value.node()
            && *inner_op == op
        {
            return Ok(inner.clone());
        }
        // Two's complement: `Not(Neg x) == x - 1`. VMProtect emits `x-1` as
        // `~(-x)`; fold it so the operand reads as plain arithmetic.
        if op == UnOp::Not
            && let NativeNode::Unary { op: UnOp::Neg, value: inner } = value.node()
        {
            let w = value.width();
            return self.binary(BinOp::Sub, inner.clone(), self.constant(w, 1));
        }
        // Two's complement: `~(~X + M) == X - M` (and `~(M + ~X) == X - M`).
        // VMProtect hides a subtraction as not-of-add-of-not; fold it so the
        // operand reads as a plain subtract.
        if op == UnOp::Not
            && let NativeNode::Binary { op: BinOp::Add, left: a, right: b } = value.node()
        {
            if let NativeNode::Unary { op: UnOp::Not, value: x } = a.node() {
                return self.binary(BinOp::Sub, x.clone(), b.clone());
            }
            if let NativeNode::Unary { op: UnOp::Not, value: y } = b.node() {
                return self.binary(BinOp::Sub, y.clone(), a.clone());
            }
        }
        // De Morgan with a constant: `Not(C & ~x) == ~C | x` (and mirror). The
        // sub-word NOR/NAND lanes VMProtect builds from collapse to a plain OR.
        if op == UnOp::Not
            && let NativeNode::Binary { op: BinOp::And, left: a, right: b } = value.node()
        {
            let w = value.width();
            if let (Some(c), NativeNode::Unary { op: UnOp::Not, value: x }) = (a.as_const(), b.node())
            {
                return self.binary(BinOp::Or, self.constant(w, !c & w.mask()), x.clone());
            }
            if let (NativeNode::Unary { op: UnOp::Not, value: x }, Some(c)) = (a.node(), b.as_const())
            {
                return self.binary(BinOp::Or, x.clone(), self.constant(w, !c & w.mask()));
            }
        }
        Ok(NativeExpr::new(NativeNode::Unary { op, value }))
    }

    fn binary(
        &self,
        op: BinOp,
        left: NativeExpr,
        right: NativeExpr,
    ) -> Result<NativeExpr, AlgebraError> {
        let width = left.width();
        if width != right.width() {
            return Err(AlgebraError(format!(
                "width mismatch {:?} vs {:?}",
                width,
                right.width()
            )));
        }
        if let (Some(l), Some(r)) = (left.as_const(), right.as_const()) {
            return Ok(self.constant(width, eval_binary(op, width, l, r)));
        }
        let zero = |e: &NativeExpr| e.as_const() == Some(0);
        let ones = |e: &NativeExpr| e.as_const() == Some(width.mask());
        match op {
            BinOp::Add | BinOp::Or | BinOp::Xor if zero(&right) => return Ok(left),
            BinOp::Add | BinOp::Or | BinOp::Xor if zero(&left) => return Ok(right),
            BinOp::Sub | BinOp::Shl | BinOp::Shr | BinOp::Sar | BinOp::Rol | BinOp::Ror
                if zero(&right) =>
            {
                return Ok(left);
            }
            // A logical right shift past every significant bit is zero: a
            // zero-extended / truncated value has no bits at or above its source
            // width, so shifting by >= that width clears it. This drops the
            // zero-padding byte lanes VMProtect emits when it recomposes a narrow
            // value into a wider slot.
            BinOp::Shr if right.as_const().is_some_and(|s| fits_in_bits(&left, s)) => {
                return Ok(self.constant(width, 0));
            }
            BinOp::And if zero(&left) || zero(&right) => return Ok(self.constant(width, 0)),
            BinOp::And if ones(&right) => return Ok(left),
            BinOp::And if ones(&left) => return Ok(right),
            BinOp::Mul if right.as_const() == Some(1) => return Ok(left),
            BinOp::Mul if left.as_const() == Some(1) => return Ok(right),
            // Two's complement: `~x + 1 == -x`. VMProtect negates via not-plus-one.
            BinOp::Add
                if right.as_const() == Some(1)
                    && matches!(left.node(), NativeNode::Unary { op: UnOp::Not, .. }) =>
            {
                if let NativeNode::Unary { value: x, .. } = left.node() {
                    return self.unary(UnOp::Neg, x.clone());
                }
            }
            BinOp::Add
                if left.as_const() == Some(1)
                    && matches!(right.node(), NativeNode::Unary { op: UnOp::Not, .. }) =>
            {
                if let NativeNode::Unary { value: x, .. } = right.node() {
                    return self.unary(UnOp::Neg, x.clone());
                }
            }
            _ => {}
        }
        // Structural identities over equal / complementary operands. These are
        // pure bitwise/arithmetic laws (sound), and they are what collapses the
        // recurring VMProtect blob `Not((Not Y) And (Not Y)) == Y`: the inner And
        // folds by idempotence to `Not Y`, then `unary` double-negation yields `Y`.
        let is_complement = |a: &NativeExpr, b: &NativeExpr| {
            matches!(a.node(), NativeNode::Unary { op: UnOp::Not, value } if value == b)
        };
        match op {
            // Idempotence: `A & A == A`, `A | A == A`.
            BinOp::And | BinOp::Or if left == right => return Ok(left),
            // Self-annihilation: `A ^ A == 0`, `A - A == 0`.
            BinOp::Xor | BinOp::Sub if left == right => {
                return Ok(self.constant(width, 0));
            }
            // Complement: `A & ~A == 0`, `A | ~A == ~0`, `A ^ ~A == ~0`.
            BinOp::And if is_complement(&left, &right) || is_complement(&right, &left) => {
                return Ok(self.constant(width, 0));
            }
            BinOp::Or | BinOp::Xor
                if is_complement(&left, &right) || is_complement(&right, &left) =>
            {
                return Ok(self.constant(width, width.mask()));
            }
            _ => {}
        }
        // VMProtect XOR identities: `(a|b) & (~a|~b) == a^b`, and its dual
        // `(a&b) | (~a&~b) == ~(a^b)`. These are how it hides a plain XOR behind
        // a pair of complemented OR/AND trees (the complement is often a literal
        // `~C` constant, not a `Not` node, which `complement` handles).
        if op == BinOp::And
            && let Some((a, b)) = complementary_pair(&left, &right, BinOp::Or, width)
        {
            return self.binary(BinOp::Xor, a, b);
        }
        if op == BinOp::Or
            && let Some((a, b)) = complementary_pair(&left, &right, BinOp::And, width)
        {
            return self.unary(UnOp::Not, self.binary(BinOp::Xor, a, b)?);
        }
        if op == BinOp::Or
            && let Some(x) = detect_byte_reconstruct(self, &left, &right, width)
        {
            return Ok(x);
        }
        Ok(NativeExpr::new(NativeNode::Binary { op, left, right }))
    }

    fn resize(
        &self,
        kind: Resize,
        target: Width,
        value: NativeExpr,
    ) -> Result<NativeExpr, AlgebraError> {
        let from = value.width();
        let valid = match kind {
            Resize::Truncate => target.bits() <= from.bits(),
            Resize::ZeroExtend | Resize::SignExtend => target.bits() >= from.bits(),
        };
        if !valid {
            return Err(AlgebraError(format!(
                "invalid {kind:?} {from:?} -> {target:?}"
            )));
        }
        if from == target {
            return Ok(value);
        }
        if let Some(c) = value.as_const() {
            return Ok(self.constant(target, eval_resize(kind, from, target, c)));
        }
        if let NativeNode::Resize {
            kind: inner_kind,
            value: inner,
            ..
        } = value.node()
        {
            let inner_width = inner.width();
            match (kind, *inner_kind) {
                (Resize::Truncate, Resize::Truncate)
                | (Resize::ZeroExtend, Resize::ZeroExtend)
                | (Resize::SignExtend, Resize::SignExtend) => {
                    return self.resize(kind, target, inner.clone());
                }
                (Resize::Truncate, Resize::ZeroExtend | Resize::SignExtend)
                    if target.bits() <= inner_width.bits() =>
                {
                    return self.resize(Resize::Truncate, target, inner.clone());
                }
                // Truncating an extension to a width still above the original
                // keeps all of the original plus some fill bits, i.e. it is just
                // a (narrower) extension of the original -- `Truncate_t(Ext_w(Y))
                // == Ext_t(Y)` for `width(Y) < t <= w`. Lets a narrow value that
                // was promoted to a wide slot collapse back toward its source.
                (Resize::Truncate, Resize::ZeroExtend) if target.bits() > inner_width.bits() => {
                    return self.resize(Resize::ZeroExtend, target, inner.clone());
                }
                (Resize::Truncate, Resize::SignExtend) if target.bits() > inner_width.bits() => {
                    return self.resize(Resize::SignExtend, target, inner.clone());
                }
                _ => {}
            }
        }
        // Truncation distributes through bitwise ops: the low `t` bits of a
        // bitwise result depend only on the low `t` bits of the operands, so
        // `Truncate_t(a OP b) == Truncate_t(a) OP Truncate_t(b)` (OP in
        // {and,or,xor}) and `Truncate_t(~x) == ~Truncate_t(x)`. Pushing the
        // truncate inward lets the junk high bits VMProtect carries through a
        // byte-wise computation -- masked off at the next byte read -- fold to
        // constants and vanish, collapsing the byte-insertion chains.
        if kind == Resize::Truncate {
            match value.node() {
                NativeNode::Binary {
                    op: op @ (BinOp::And | BinOp::Or | BinOp::Xor),
                    left,
                    right,
                } => {
                    let l = self.resize(Resize::Truncate, target, left.clone())?;
                    let r = self.resize(Resize::Truncate, target, right.clone())?;
                    return self.binary(*op, l, r);
                }
                NativeNode::Unary { op: UnOp::Not, value: inner } => {
                    let t = self.resize(Resize::Truncate, target, inner.clone())?;
                    return self.unary(UnOp::Not, t);
                }
                // `Truncate_t(X << s) == 0` when `s >= t`: a left shift by at
                // least the truncated width leaves only shifted-in zeros in the
                // kept bits. This is the complement of the byte-insert fold --
                // it clears the high byte lanes once the truncate is pushed in.
                NativeNode::Binary { op: BinOp::Shl, right, .. }
                    if right.as_const().is_some_and(|s| s >= u64::from(target.bits())) =>
                {
                    return Ok(self.constant(target, 0));
                }
                _ => {}
            }
        }
        Ok(NativeExpr::new(NativeNode::Resize {
            kind,
            width: target,
            value,
        }))
    }

    fn intrinsic(&self, width: Width, name: &str, args: Vec<NativeExpr>) -> NativeExpr {
        // `undefined_bswap16` is architecturally 0 for ANY operand: a 16-bit
        // `bswap` swaps the two low bytes out to bits 16-31, and the 16-bit
        // read-back discards them. Fold it unconditionally -- even for a SYMBOLIC
        // operand -- so VMProtect's VIP/dispatch MBA, which stacks these, collapses
        // instead of growing an unbounded expression that forces a precision-
        // losing widen (the follower's symbolic-expr-growth wall on this VM).
        if name == "undefined_bswap16" {
            return self.constant(width, 0);
        }
        // Fold when every argument is constant and the intrinsic has a defined
        // constant value (the flag intrinsics, div/idiv). Others -- segment /
        // sysreg / opaque / bulk-region -- have no constant value and stay
        // symbolic. This keeps intrinsics consistent with binary/unary/resize and
        // lets opaque predicates over concrete material collapse to a decidable
        // flag, so `as_const` can drive a branch.
        if let Some(values) = args
            .iter()
            .map(|a| a.as_const().map(|v| (a.width(), v)))
            .collect::<Option<Vec<_>>>()
            && let Some(folded) = eval_intrinsic(name, &values)
        {
            return self.constant(width, folded);
        }
        NativeExpr::new(NativeNode::Intrinsic {
            width,
            name: name.to_owned(),
            args,
        })
    }

    fn width(&self, expr: &NativeExpr) -> Width {
        expr.width()
    }

    fn as_const(&self, expr: &NativeExpr) -> Option<u64> {
        expr.as_const()
    }
}
