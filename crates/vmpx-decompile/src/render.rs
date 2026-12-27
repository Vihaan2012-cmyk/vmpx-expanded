//! C-like rendering of expressions, conditions and structured statements.
//! Every operator is rendered with the exact wrap-around semantics of the IR:
//! narrow (8/16-bit) results are explicitly truncated, shift counts are masked,
//! rotates go through `rolN`/`rorN` (count taken modulo N).

use std::collections::BTreeMap;

use vmpx_vm::{BinaryOp, BitWidth, Expr, ExprKind, ResizeOp, UnaryOp};

use crate::ir::{Cmp, Cond, NodeId};
use crate::opt::Stmt;

pub fn ty(w: BitWidth) -> &'static str {
    match w {
        BitWidth::W8 => "u8",
        BitWidth::W16 => "u16",
        BitWidth::W32 => "u32",
        BitWidth::W64 => "u64",
    }
}

fn sty(w: BitWidth) -> &'static str {
    match w {
        BitWidth::W8 => "i8",
        BitWidth::W16 => "i16",
        BitWidth::W32 => "i32",
        BitWidth::W64 => "i64",
    }
}

const P_ATOM: u8 = 15;
const P_UN: u8 = 14;
/// The C ternary `?:` binds looser than every binary operator, so a recognized
/// select renders at the lowest precedence and is parenthesized whenever nested.
const P_TERNARY: u8 = 1;

pub struct Renderer<'a> {
    pub names: &'a BTreeMap<String, String>,
    /// Image base, so the recovered absolute addresses can print as `IMAGE_BASE`
    /// instead of a bare constant. Zero when unknown.
    pub image_base: u64,
    /// Subtrees that have been given a local name (see [`crate::cse`]). Any
    /// expression in here renders AS that name instead of being printed again,
    /// which is what keeps a shared value from appearing ten times in one line.
    pub temps: &'a std::collections::HashMap<Expr, String>,
    /// Exit components every `return` agrees on, stated once for the function
    /// instead of on each return. See [`common_exit_components`].
    pub exit_common: &'a BTreeMap<String, Expr>,
}

/// The exit components (past the C return value) that every `return` in the
/// function agrees on.
///
/// Those say nothing about which branch was taken, and there are many of them:
/// on vm_c43d80e each return carries 15, of which 1 to 3 differ. Printing all 15
/// on every line buries the one that matters, so the agreed ones are reported
/// once for the whole function and dropped from the individual returns.
pub fn common_exit_components(stmts: &[Stmt]) -> BTreeMap<String, Expr> {
    let mut common: Option<BTreeMap<String, Expr>> = None;
    for_each_return(stmts, &mut |vals| {
        let here: BTreeMap<String, Expr> = vals.iter().skip(1).cloned().collect();
        common = Some(match common.take() {
            None => here,
            Some(prev) => prev
                .into_iter()
                .filter(|(name, value)| here.get(name) == Some(value))
                .collect(),
        });
    });
    common.unwrap_or_default()
}

fn for_each_return(stmts: &[Stmt], visit: &mut impl FnMut(&[(String, Expr)])) {
    for stmt in stmts {
        match stmt {
            Stmt::Return(vals) => visit(vals),
            Stmt::If { then, els, .. } => {
                for_each_return(then, visit);
                for_each_return(els, visit);
            }
            Stmt::Loop(body) | Stmt::While { body, .. } | Stmt::DoWhile { body, .. } => {
                for_each_return(body, visit);
            }
            _ => {}
        }
    }
}

fn hex(width: BitWidth, v: u64) -> String {
    if v <= 9 {
        return v.to_string();
    }
    // A small two's-complement negative at this width reads far better signed:
    // `0xFFFFFFFFFFFFFFFE` is `-2`. Only small magnitudes are converted, so masks
    // and genuine large unsigned constants keep their hex form. Display-only -- the
    // IR value is unchanged, so the cross-check is unaffected.
    let bits = width.bits();
    let sv = ((v << (64 - bits)) as i64) >> (64 - bits);
    if sv < 0 && sv >= -0xffff {
        return format!("-{}", sv.unsigned_abs());
    }
    if width == BitWidth::W64 && v > u64::from(u32::MAX) {
        format!("0x{v:x}ULL")
    } else {
        format!("0x{v:x}")
    }
}

/// IDA/Hex-Rays-style size prefix for a named absolute data slot.
fn data_prefix(width: BitWidth) -> &'static str {
    match width {
        BitWidth::W8 => "byte",
        BitWidth::W16 => "word",
        BitWidth::W32 => "dword",
        BitWidth::W64 => "qword",
    }
}

fn shift_mask(w: BitWidth) -> u64 {
    if w == BitWidth::W64 { 63 } else { 31 }
}

/// Display name for an intrinsic. Drops the trailing hash-cons `_<digits>`
/// suffix that only distinguishes otherwise-identical reads
/// (`read_timestamp_counter_110` -> `read_timestamp_counter`), keeping the
/// meaningful width suffix (`_w32`). Printing only -- the IR keeps the full
/// name, and the C re-evaluator rejects any such call either way, so this
/// cannot change what evaluates.
fn intrinsic_display(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => name,
    }
}

impl Renderer<'_> {
    fn name(&self, n: &str) -> String {
        self.names.get(n).cloned().unwrap_or_else(|| n.to_owned())
    }

    /// True when `v` looks like an address inside this image: same 4 GiB-aligned
    /// high half as the image base and at or above it. Gated on a non-zero high
    /// half (64-bit images based above 4 GiB, e.g. 0x1_4000_0000) so low-based
    /// images never misread an ordinary small constant as a pointer.
    fn in_image(&self, v: u64) -> bool {
        self.image_base >> 32 != 0 && v >= self.image_base && (v >> 32) == (self.image_base >> 32)
    }

    /// A constant, as `IMAGE_BASE` when it is the image base, `&unk_<addr>` when it
    /// is an in-image address used as a value (Hex-Rays style), and a hex/decimal
    /// literal otherwise.
    fn const_str(&self, w: BitWidth, v: u64) -> String {
        if v != 0 && v == self.image_base {
            "IMAGE_BASE".to_owned()
        } else if self.in_image(v) {
            format!("&unk_{v:X}")
        } else {
            hex(w, v)
        }
    }

    fn child(&self, c: &Expr, parent: Option<BinaryOp>, right: bool, ring: bool) -> String {
        let (s, p) = self.rx(c, ring);
        if p >= P_UN {
            return s;
        }
        // A recognized select renders as a ternary even though its node is an
        // `Xor`; it binds looser than any operator, so always parenthesize it as
        // an operand rather than trust the node-kind precedence below.
        if p == P_TERNARY {
            return format!("({s})");
        }
        let ExprKind::Binary { op, .. } = &c.kind else {
            return format!("({s})");
        };
        let need = match parent {
            None => true,
            Some(pop) => {
                if *op == pop {
                    right
                        && !matches!(
                            pop,
                            BinaryOp::Add
                                | BinaryOp::Xor
                                | BinaryOp::And
                                | BinaryOp::Or
                                | BinaryOp::Mul
                        )
                } else {
                    !(matches!(pop, BinaryOp::Add | BinaryOp::Sub) && *op == BinaryOp::Mul)
                }
            }
        };
        if need { format!("({s})") } else { s }
    }

    fn wrap_child(&self, child: &Expr, parent: Option<BinaryOp>, right: bool) -> String {
        self.child(child, parent, right, false)
    }

    /// Renders `e`; `ring_ok` means the consumer only looks at the low bits (an
    /// assignment into a narrow variable, or a parent low-bits-only operator),
    /// so a narrow ring operation need not truncate itself.
    /// Renders `e`, substituting any named subtree for its name.
    pub fn rx(&self, e: &Expr, ring_ok: bool) -> (String, u8) {
        if let Some(name) = self.temps.get(e) {
            return (name.clone(), P_ATOM);
        }
        self.rx_body(e, ring_ok)
    }

    /// The branchless conditional-move idiom.
    ///
    /// A branch-free `cmov s -> d` (and every `d = c ? s : d` a compiler lowers
    /// without a jump) lifts to `d ^ ((d ^ s) & -c)`, where `c` is a 0/1 flag
    /// predicate: `-c` is `0` or all-ones, so the value is `s` when `c` holds and
    /// `d` otherwise. We recognize the shape and print the ternary `c ? s : d`.
    ///
    /// The rewrite is the exact identity `d ^ ((d ^ s) & -c) == (c ? s : d)` and
    /// holds for `c ∈ {0, 1}` ONLY, so it fires only when `c` is *structurally
    /// proven* boolean ([`provably_bool`]) — it never guesses. Display-only: the
    /// IR and its evaluation are untouched, so the roundtrip check still governs.
    /// Both commutative orderings of the outer xor and the inner `&`/`^` are
    /// tried, so operand order in the lifted form does not matter.
    fn select_idiom(&self, e: &Expr) -> Option<(String, u8)> {
        let ExprKind::Binary {
            op: BinaryOp::Xor,
            left,
            right,
        } = &e.kind
        else {
            return None;
        };
        for (d, other) in [(&**left, &**right), (&**right, &**left)] {
            let ExprKind::Binary {
                op: BinaryOp::And,
                left: m,
                right: n,
            } = &other.kind
            else {
                continue;
            };
            for (xor_part, mask_part) in [(&**m, &**n), (&**n, &**m)] {
                let Some(c) = neg_mask_inner(mask_part) else {
                    continue;
                };
                if !provably_bool(c) {
                    continue;
                }
                let ExprKind::Binary {
                    op: BinaryOp::Xor,
                    left: x,
                    right: y,
                } = &xor_part.kind
                else {
                    continue;
                };
                let s = if &**x == d {
                    &**y
                } else if &**y == d {
                    &**x
                } else {
                    continue;
                };
                let cond = self.bool_cond(c);
                let ss = self.wrap_child(s, None, false);
                let ds = self.wrap_child(d, None, false);
                return Some((format!("{cond} ? {ss} : {ds}"), P_TERNARY));
            }
        }
        None
    }

    /// Render a proven-boolean predicate `c` as a condition: a clean comparison
    /// when its flag algebra is recognizable ([`recognize_cond`]), else the raw
    /// 0/1 expression (nonzero == true in C, so this is always correct).
    fn bool_cond(&self, c: &Expr) -> String {
        match recognize_cond(c) {
            Some(cond) => self.cond(&cond),
            None => self.wrap_child(c, None, false),
        }
    }

    /// Renders a temporary's DEFINITION: the root is printed in full (or the
    /// definition would be `t3 = t3`), while nested named subtrees still
    /// substitute.
    pub fn define(&self, e: &Expr) -> String {
        self.rx_body(e, true).0
    }

    fn rx_body(&self, e: &Expr, ring_ok: bool) -> (String, u8) {
        let narrow = e.width.bits() < 32;
        if let Some((s, _)) = self.select_idiom(e) {
            // A ternary is already the exact value at width `e.width`; a narrow
            // result still needs the usual truncation cast when the consumer
            // reads the whole width (not ring-only), matching every other op.
            if narrow && !ring_ok {
                return (format!("({}){}", ty(e.width), paren(&s)), P_UN);
            }
            return (s, P_TERNARY);
        }
        // A proven-boolean flag-algebra blob is a comparison: render `zf(x) | (sf(x)
        // ^ of_sub(x, 0))` as `(i32)x <= 0`. Exact identity of the x86 flag
        // semantics, display-only -- the IR and its evaluation are untouched.
        if provably_bool(e)
            && let Some(cond) = recognize_cond(e)
        {
            return (self.cond(&cond), P_TERNARY);
        }
        match &e.kind {
            ExprKind::Const { value } => (self.const_str(e.width, *value), P_ATOM),
            ExprKind::Register { name } => (self.name(name), P_ATOM),
            ExprKind::Unary { op, value } => {
                let o = match op {
                    UnaryOp::Not => "~",
                    UnaryOp::Neg => "-",
                };
                let inner = self.wrap_child_ring(value, narrow);
                let s = format!("{o}{inner}");
                if narrow && !ring_ok {
                    (format!("({}){}", ty(e.width), paren(&s)), P_UN)
                } else {
                    (s, P_UN)
                }
            }
            ExprKind::Binary { op, left, right } => self.binary(e, *op, left, right, ring_ok),
            ExprKind::Load { address } => {
                // An absolute in-image load is a named global: `*(u32*)(0x140c75148)`
                // reads as `dword_140C75148`, the Hex-Rays form. Display-only.
                if let ExprKind::Const { value } = address.kind
                    && self.in_image(value)
                {
                    return (format!("{}_{value:X}", data_prefix(e.width)), P_ATOM);
                }
                let a = self.rx(address, false).0;
                (format!("*({} *)({a})", ty(e.width)), P_UN)
            }
            ExprKind::Intrinsic { name, arguments } => {
                // The lifter passes all four Win64 arg registers to every call, but a
                // volatile a prior call left clobbered (never set since) is a spurious
                // argument the callee does not take. Drop trailing clobber/carried args
                // from a call so its real arity shows (`sub_X(a, b)` not
                // `sub_X(a, b, clobber_r8(), clobber_r9())`).
                let mut args: &[Expr] = arguments;
                if is_call_name(name) {
                    while args.last().is_some_and(is_clobber_or_carried) {
                        args = &args[..args.len() - 1];
                    }
                }
                let rendered: Vec<String> = args.iter().map(|a| self.rx(a, false).0).collect();
                (
                    format!("{}({})", intrinsic_display(name), rendered.join(", ")),
                    P_ATOM,
                )
            }
            ExprKind::Extract { value, lsb } => {
                let v = self.wrap_child(value, None, false);
                if *lsb == 0 {
                    (format!("({}){v}", ty(e.width)), P_UN)
                } else {
                    (format!("({})({v} >> {lsb})", ty(e.width)), P_UN)
                }
            }
            ExprKind::Concat { high, low } => {
                let n = ty(e.width);
                let h = self.wrap_child(high, None, false);
                let l = self.wrap_child(low, None, false);
                (
                    format!("((({n}){h} << {}) | ({n}){l})", low.width.bits()),
                    P_ATOM,
                )
            }
            ExprKind::Resize { op, value } => {
                let v = self.wrap_child(value, None, false);
                match op {
                    ResizeOp::Truncate => (format!("({}){v}", ty(e.width)), P_UN),
                    ResizeOp::ZeroExtend => (format!("({}){v}", ty(e.width)), P_UN),
                    ResizeOp::SignExtend => (
                        format!(
                            "({})({})({}){v}",
                            ty(e.width),
                            sty(e.width),
                            sty(value.width)
                        ),
                        P_UN,
                    ),
                }
            }
        }
    }

    fn wrap_child_ring(&self, child: &Expr, parent_narrow: bool) -> String {
        let ring_child = parent_narrow && is_ring(child);
        let (s, p) = self.rx(child, ring_child);
        if p >= P_UN { s } else { format!("({s})") }
    }

    fn operand(&self, child: &Expr, parent: BinaryOp, right: bool, parent_narrow: bool) -> String {
        let ring_child = parent_narrow && is_ring(child) && is_low_bits_op(parent);
        self.child(child, Some(parent), right, ring_child)
    }

    fn count(&self, n: &Expr, w: BitWidth) -> String {
        let mask = shift_mask(w);
        if let ExprKind::Const { value } = n.kind {
            return (value & mask).to_string();
        }
        if let ExprKind::Binary {
            op: BinaryOp::And,
            right,
            ..
        } = &n.kind
            && let ExprKind::Const { value } = right.kind
            && value == mask
        {
            return format!("({})", self.rx(n, false).0);
        }
        let s = self.wrap_child(n, Some(BinaryOp::And), false);
        format!("({s} & {mask})")
    }

    fn binary(&self, e: &Expr, op: BinaryOp, l: &Expr, r: &Expr, ring_ok: bool) -> (String, u8) {
        let w = e.width;
        let narrow = w.bits() < 32;
        let wrap = |s: String, p: u8| -> (String, u8) {
            if narrow && !ring_ok {
                (format!("({}){}", ty(w), paren(&s)), P_UN)
            } else {
                (s, p)
            }
        };
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Xor | BinaryOp::And | BinaryOp::Or => {
                // a + C with the top bit of C set reads better as a - |C|
                if op == BinaryOp::Add
                    && let ExprKind::Const { value } = r.kind
                    && value >> (w.bits() - 1) == 1
                    && w.bits() >= 32
                {
                    let neg = w.truncate(value.wrapping_neg());
                    let a = self.operand(l, BinaryOp::Sub, false, narrow);
                    return wrap(format!("{a} - {}", hex(w, neg)), 11);
                }
                let (sym, p) = match op {
                    BinaryOp::Add => ("+", 11),
                    BinaryOp::Sub => ("-", 11),
                    BinaryOp::Xor => ("^", 7),
                    BinaryOp::And => ("&", 8),
                    _ => ("|", 6),
                };
                let a = self.operand(l, op, false, narrow);
                let b = self.operand(r, op, true, narrow);
                wrap(format!("{a} {sym} {b}"), p)
            }
            BinaryOp::Mul => {
                if narrow {
                    let a = self.wrap_child(l, None, false);
                    let b = self.wrap_child(r, None, false);
                    let s = format!("(u32){a} * (u32){b}");
                    wrap(s, 12)
                } else {
                    let a = self.operand(l, op, false, false);
                    let b = self.operand(r, op, true, false);
                    (format!("{a} * {b}"), 12)
                }
            }
            BinaryOp::Shl | BinaryOp::Shr => {
                let sym = if op == BinaryOp::Shl { "<<" } else { ">>" };
                if let ExprKind::Const { value } = r.kind
                    && value & shift_mask(w) == 0
                {
                    return self.rx(l, ring_ok);
                }
                let a = self.wrap_child(l, None, false);
                let c = self.count(r, w);
                let a = if narrow && op == BinaryOp::Shl {
                    format!("(u32){a}")
                } else {
                    a
                };
                let s = format!("{a} {sym} {c}");
                if narrow {
                    (format!("({}){}", ty(w), paren(&s)), P_UN)
                } else {
                    (s, 10)
                }
            }
            BinaryOp::Sar => {
                let a = self.wrap_child(l, None, false);
                let c = self.count(r, w);
                let s = format!("({}){a} >> {c}", sty(w));
                if narrow {
                    (format!("({}){}", ty(w), paren(&s)), P_UN)
                } else {
                    (format!("({}){}", ty(w), paren(&s)), P_UN)
                }
            }
            BinaryOp::Rol | BinaryOp::Ror => {
                let bits = u64::from(w.bits());
                if let ExprKind::Const { value } = r.kind {
                    let mut c = (value & shift_mask(w)) % bits;
                    if c == 0 {
                        return self.rx(l, ring_ok);
                    }
                    let mut o = op;
                    if c > bits / 2 {
                        c = bits - c;
                        o = if op == BinaryOp::Rol {
                            BinaryOp::Ror
                        } else {
                            BinaryOp::Rol
                        };
                    }
                    let f = if o == BinaryOp::Rol { "rol" } else { "ror" };
                    let a = self.rx(l, false).0;
                    return (format!("{f}{}({a}, {c})", w.bits()), P_ATOM);
                }
                let f = if op == BinaryOp::Rol { "rol" } else { "ror" };
                let a = self.rx(l, false).0;
                let n = self.rx(r, false).0;
                (format!("{f}{}({a}, {n})", w.bits()), P_ATOM)
            }
        }
    }

    pub fn expr(&self, e: &Expr) -> String {
        self.rx(e, true).0
    }

    pub fn cond(&self, c: &Cond) -> String {
        match c {
            Cond::Cmp { op, a, b } => {
                let signed = op.signed();
                let side = |x: &Expr| -> String {
                    let s = self.wrap_child(x, None, false);
                    if signed && !matches!(x.kind, ExprKind::Const { .. }) {
                        format!("({}){s}", sty(x.width))
                    } else if signed {
                        // constants print as signed values
                        let v = x.width.truncate(match x.kind {
                            ExprKind::Const { value } => value,
                            _ => 0,
                        });
                        let sv = signed_value(x.width, v);
                        sv.to_string()
                    } else {
                        s
                    }
                };
                format!("{} {} {}", side(a), op.c_op(), side(b))
            }
            Cond::Opaque { desc, args } => {
                let a: Vec<String> = args.iter().map(|x| self.rx(x, false).0).collect();
                format!("{desc}({})", a.join(", "))
            }
        }
    }
}

fn signed_value(w: BitWidth, v: u64) -> i64 {
    let bits = w.bits();
    if bits == 64 {
        v.cast_signed()
    } else if v >> (bits - 1) & 1 == 1 {
        (v | (u64::MAX << bits)).cast_signed()
    } else {
        v.cast_signed()
    }
}

fn is_infix(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Xor
            | BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::Mul
            | BinaryOp::Shl
            | BinaryOp::Shr
    )
}

/// `mask_part` is the `-c` operand of the select idiom's inner `&`: strip the
/// negation and any width-adjusting resize wrapping the predicate, returning `c`.
/// `-zext(c)` and `-trunc(c)` both produce the all-ones / zero mask the identity
/// needs, so either resize is transparent here.
fn neg_mask_inner(mask_part: &Expr) -> Option<&Expr> {
    let ExprKind::Unary {
        op: UnaryOp::Neg,
        value,
    } = &mask_part.kind
    else {
        return None;
    };
    let mut inner: &Expr = value;
    while let ExprKind::Resize {
        op: ResizeOp::ZeroExtend | ResizeOp::Truncate,
        value,
    } = &inner.kind
    {
        inner = value;
    }
    Some(inner)
}

/// True when `e` is *structurally* guaranteed to evaluate to 0 or 1 — the
/// precondition that makes `-e` a clean bit mask. Conservative: unknown shapes
/// return false, so the select idiom simply does not fire on them.
fn provably_bool(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Const { value } => *value <= 1,
        // Every x86 status-flag intrinsic yields 0/1 (see native_expr::eval_intrinsic).
        ExprKind::Intrinsic { name, arguments } => is_bool_flag(name) && !arguments.is_empty(),
        // Boolean algebra over booleans stays boolean.
        ExprKind::Binary {
            op: BinaryOp::And | BinaryOp::Or | BinaryOp::Xor,
            left,
            right,
        } => provably_bool(left) && provably_bool(right),
        // Zero/truncate of a 0/1 value is still 0/1.
        ExprKind::Resize {
            op: ResizeOp::ZeroExtend | ResizeOp::Truncate,
            value,
        } => provably_bool(value),
        _ => false,
    }
}

/// Base name of an intrinsic, dropping a trailing `_<digits>` hash-cons suffix.
fn base_name(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => name,
    }
}

fn is_bool_flag(name: &str) -> bool {
    matches!(
        base_name(name),
        "zf" | "sf"
            | "pf"
            | "cf_add"
            | "of_add"
            | "af_add"
            | "cf_sub"
            | "of_sub"
            | "af_sub"
            | "cf_adc"
            | "of_adc"
            | "af_adc"
            | "cf_sbb"
            | "of_sbb"
            | "af_sbb"
    )
}

fn is_const(e: &Expr, v: u64) -> bool {
    matches!(&e.kind, ExprKind::Const { value } if *value == v)
}

/// A call-like intrinsic (one whose trailing clobber args may be spurious).
fn is_call_name(name: &str) -> bool {
    name.starts_with("sub_") || name.starts_with("call") || name.starts_with("tailcall")
}

/// A no-arg `clobber_*` / `carried_*` intrinsic -- an undefined volatile value.
fn is_clobber_or_carried(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Intrinsic { name, arguments }
        if arguments.is_empty() && (name.starts_with("clobber_") || name.starts_with("carried_")))
}

/// True if `e` contains a side-effecting call intrinsic. Used to tell a dead
/// bare-call statement (keep) from a dead temp reference (drop).
fn expr_has_call(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Intrinsic { name, arguments } => {
            name.starts_with("sub_")
                || name.starts_with("call")
                || name.starts_with("trap")
                || name.starts_with("import_at_")
                || name.starts_with("tailcall")
                || arguments.iter().any(expr_has_call)
        }
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => expr_has_call(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            expr_has_call(left) || expr_has_call(right)
        }
        ExprKind::Load { address } => expr_has_call(address),
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
    }
}

/// The `(a, b)` of a subtraction result `a - b`, for matching a flag's compare.
fn sub_args(r: &Expr) -> Option<(&Expr, &Expr)> {
    if let ExprKind::Binary {
        op: BinaryOp::Sub,
        left,
        right,
    } = &r.kind
    {
        Some((left, right))
    } else {
        None
    }
}

/// The intrinsic's arguments if `e` is a call to `name` (ignoring hash suffix).
fn intr<'a>(e: &'a Expr, name: &str) -> Option<&'a [Expr]> {
    if let ExprKind::Intrinsic {
        name: n,
        arguments,
    } = &e.kind
        && base_name(n) == name
    {
        Some(arguments)
    } else {
        None
    }
}

/// Recover the comparison a proven-boolean flag predicate `c` expresses, so a
/// select condition prints as `a < b` rather than raw flag algebra. Mirrors the
/// branch-side [`crate::native::build_cond`] but works bottom-up from the flag
/// expression. Handles both operand orders and an outer logical negation
/// (`c ^ 1`), covering the signed (`sf^of`), unsigned (`cf`), equality (`zf`)
/// and sign (`sf`) families; anything else returns `None` and renders raw.
fn recognize_cond(c: &Expr) -> Option<Cond> {
    let (base, negated) = strip_bool_not(c);
    let cond = base_cond(base)?;
    Some(if negated { cond.negate() } else { cond })
}

/// Peel one logical negation expressed as `x ^ 1` (commutative).
fn strip_bool_not(c: &Expr) -> (&Expr, bool) {
    if let ExprKind::Binary {
        op: BinaryOp::Xor,
        left,
        right,
    } = &c.kind
    {
        if is_const(right, 1) {
            return (left, true);
        }
        if is_const(left, 1) {
            return (right, true);
        }
    }
    (c, false)
}

fn base_cond(c: &Expr) -> Option<Cond> {
    let mk = |op: Cmp, a: &Expr, b: &Expr| Cond::Cmp {
        op,
        a: a.clone(),
        b: b.clone(),
    };
    // Below/less-or-equal: `strict< | zf(a - b)` (either order) — the `be`/`le`
    // condition code. Promotes the strict comparison to its `<=` form.
    if let ExprKind::Binary {
        op: BinaryOp::Or,
        left,
        right,
    } = &c.kind
        && let Some(cond) = or_with_equal(left, right).or_else(|| or_with_equal(right, left))
    {
        return Some(cond);
    }
    // Signed less-than: `sf(a - b) ^ of_sub(a, b)` (either order).
    if let ExprKind::Binary {
        op: BinaryOp::Xor,
        left,
        right,
    } = &c.kind
        && let Some((a, b)) = sf_of_pair(left, right).or_else(|| sf_of_pair(right, left))
    {
        return Some(mk(Cmp::Slt, a, b));
    }
    match &c.kind {
        // Unsigned below: `cf_sub(a, b)`.
        _ if intr(c, "cf_sub").is_some() => {
            let [a, b] = intr(c, "cf_sub")? else {
                return None;
            };
            Some(mk(Cmp::Ult, a, b))
        }
        // Equality: `zf(a - b)`, or `zf(r)` == `r == 0`.
        _ if intr(c, "zf").is_some() => {
            let [r] = intr(c, "zf")? else { return None };
            Some(match sub_args(r) {
                Some((a, b)) => mk(Cmp::Eq, a, b),
                None => Cond::Cmp {
                    op: Cmp::Eq,
                    a: r.clone(),
                    b: Expr::constant(r.width, 0),
                },
            })
        }
        // Sign: `sf(a - b)` == signed `a < b`, or `sf(r)` == `r < 0` signed.
        _ if intr(c, "sf").is_some() => {
            let [r] = intr(c, "sf")? else { return None };
            Some(match sub_args(r) {
                Some((a, b)) => mk(Cmp::Slt, a, b),
                None => Cond::Cmp {
                    op: Cmp::Slt,
                    a: r.clone(),
                    b: Expr::constant(r.width, 0),
                },
            })
        }
        _ => None,
    }
}

/// If `x` is `sf(a - b)` and `y` is `of_sub(a, b)` over the same `(a, b)`,
/// return that pair — the exact witness that `sf ^ of` is signed `a < b`.
fn sf_of_pair<'a>(x: &'a Expr, y: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
    let [r] = intr(x, "sf")? else { return None };
    let [oa, ob] = intr(y, "of_sub")? else {
        return None;
    };
    // `sf`'s operand must be `oa - ob`: either `r` is literally that subtraction,
    // or `r` is a bare value compared against zero (`of_sub(r, 0)`), which the
    // compiler emits for `x </<= 0` without a syntactic `x - 0`.
    let matches = match sub_args(r) {
        Some((a, b)) => a == oa && b == ob,
        None => r == oa && is_const(ob, 0),
    };
    if matches { Some((oa, ob)) } else { None }
}

/// `lt` is a strict comparison (`cf`→unsigned `<`, `sf^of`→signed `<`) and
/// `zf_part` is `zf(a - b)` over the SAME operands: together they are the `<=`
/// form (`be`/`le`). Returns the promoted comparison.
fn or_with_equal(lt: &Expr, zf_part: &Expr) -> Option<Cond> {
    let Cond::Cmp { op, a, b } = base_cond(lt)? else {
        return None;
    };
    let le = match op {
        Cmp::Ult => Cmp::Ule,
        Cmp::Slt => Cmp::Sle,
        _ => return None,
    };
    let [r] = intr(zf_part, "zf")? else {
        return None;
    };
    // `zf`'s operand is the same comparison's `a - b`, or the bare `a` when `b == 0`.
    let ok = match sub_args(r) {
        Some((za, zb)) => &a == za && &b == zb,
        None => &a == r && is_const(&b, 0),
    };
    if ok {
        Some(Cond::Cmp { op: le, a, b })
    } else {
        None
    }
}

fn is_ring(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Binary { op, .. } if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Xor | BinaryOp::And | BinaryOp::Or))
        || matches!(&e.kind, ExprKind::Unary { .. })
}

fn is_low_bits_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Xor | BinaryOp::And | BinaryOp::Or
    )
}

fn is_cast_wrapped(_e: &Expr) -> bool {
    false
}

fn paren(s: &str) -> String {
    format!("({s})")
}

trait Wrapped {
    fn wrapped(self) -> (String, u8);
}
impl Wrapped for (String, u8) {
    fn wrapped(self) -> (String, u8) {
        (format!("({})", self.0), P_ATOM)
    }
}

// ---------------------------------------------------------------- statements

pub struct Ctx<'a> {
    pub r: Renderer<'a>,
    pub out: String,
    pub log: Vec<(Logged, String)>,
}

#[derive(Clone, Debug)]
pub enum Logged {
    E(Expr),
    C(Cond),
}

impl Ctx<'_> {
    fn lexpr(&mut self, e: &Expr) -> String {
        let t = self.r.expr(e);
        self.log.push((Logged::E(e.clone()), t.clone()));
        t
    }

    fn lcond(&mut self, c: &Cond) -> String {
        let t = self.r.cond(c);
        self.log.push((Logged::C(c.clone()), t.clone()));
        t
    }

    fn line(&mut self, depth: usize, s: &str) {
        for _ in 0..depth {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    pub fn stmts(&mut self, list: &[Stmt], depth: usize, ret_w: Option<BitWidth>) {
        for s in list {
            self.stmt(s, depth, ret_w);
        }
    }

    fn block(&mut self, head: &str, body: &[Stmt], depth: usize, ret_w: Option<BitWidth>) {
        self.line(depth, &format!("{head} {{"));
        self.stmts(body, depth + 1, ret_w);
        self.line(depth, "}");
    }

    fn stmt(&mut self, s: &Stmt, depth: usize, ret_w: Option<BitWidth>) {
        match s {
            Stmt::Assign(v, e) => {
                if v == crate::opt::VOID_TARGET {
                    // A dead result whose RHS is a side-effecting call prints bare
                    // (`f();`). But once CSE hoists that call into a temp, its effect
                    // lives at the temp's definition and this is a dead duplicate
                    // (`t2;`) -- emit nothing.
                    if expr_has_call(e) && self.r.temps.get(e).is_none() {
                        let t = self.lexpr(e);
                        self.line(depth, &format!("{t};"));
                    }
                } else {
                    let t = self.lexpr(e);
                    let name = self.r.name(v);
                    self.line(depth, &format!("{name} = {t};"));
                }
            }
            Stmt::Store(st) => {
                let v = self.lexpr(&st.value);
                // An absolute in-image store names the global directly, matching the
                // load side: `*(u64*)(0x142125148) = x` reads as `qword_142125148 = x`.
                if let ExprKind::Const { value } = st.address.kind
                    && self.r.in_image(value)
                {
                    self.line(
                        depth,
                        &format!("{}_{value:X} = {v};", data_prefix(st.value.width)),
                    );
                } else {
                    let a = self.r.rx(&st.address, false).0;
                    self.line(depth, &format!("*({} *)({a}) = {v};", ty(st.value.width)));
                }
            }
            Stmt::If { cond, then, els } => {
                let c = self.lcond(cond);
                self.line(depth, &format!("if ({c}) {{"));
                self.stmts(then, depth + 1, ret_w);
                if els.is_empty() {
                    self.line(depth, "}");
                } else if let [Stmt::If { .. }] = els.as_slice() {
                    self.line(depth, "} else");
                    self.stmts(els, depth, ret_w);
                } else {
                    self.line(depth, "} else {");
                    self.stmts(els, depth + 1, ret_w);
                    self.line(depth, "}");
                }
            }
            Stmt::Loop(body) => self.block("for (;;)", body, depth, ret_w),
            Stmt::While { cond, body } => {
                let c = self.lcond(cond);
                self.block(&format!("while ({c})"), body, depth, ret_w);
            }
            Stmt::DoWhile { body, cond } => {
                self.line(depth, "do {");
                self.stmts(body, depth + 1, ret_w);
                let c = self.lcond(cond);
                self.line(depth, &format!("}} while ({c});"));
            }
            Stmt::Break => self.line(depth, "break;"),
            Stmt::Continue => self.line(depth, "continue;"),
            Stmt::Return(vals) => {
                let (_, first) = &vals[0];
                let e = self.lexpr(first);
                let _ = ret_w;
                // `vals[1..]` are the function's other exit components (callee-saved
                // registers and the like). They used to be dropped, which made
                // branch arms that differ ONLY in them print as identical code: on
                // vm_c43d80e one 4-line block appeared 12 times and nothing in the
                // text said why the branches existed.
                let rest = vals[1..]
                    .iter()
                    .filter(|(name, value)| self.r.exit_common.get(name) != Some(value))
                    .map(|(name, value)| format!("{name}={}", self.lexpr(value)))
                    .collect::<Vec<_>>();
                if rest.is_empty() {
                    self.line(depth, &format!("return {e};"));
                } else {
                    self.line(depth, &format!("return {e};  // exit: {}", rest.join(", ")));
                }
            }
            Stmt::Label(n) => self.line(0, &format!("L_{n:x}:")),
            Stmt::Goto(n) => self.line(depth, &format!("goto L_{n:x};")),
            Stmt::IfGoto { cond, target } => {
                let c = self.lcond(cond);
                self.line(depth, &format!("if ({c}) goto L_{target:x};"));
            }
            Stmt::Comment(c) => self.line(depth, &format!("/* {c} */")),
        }
    }
}

pub fn node_label(n: NodeId) -> String {
    format!("L_{n:x}")
}

pub fn cmp_name(c: Cmp) -> &'static str {
    c.c_op()
}

#[cfg(test)]
mod select_idiom_tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};
    use vmpx_vm::{BinaryOp, BitWidth, Expr, ResizeOp, UnaryOp};

    fn render(e: &Expr) -> String {
        let names = BTreeMap::new();
        let temps = HashMap::new();
        let exit_common = BTreeMap::new();
        Renderer { names: &names, image_base: 0, temps: &temps, exit_common: &exit_common }.expr(e)
    }

    fn reg(n: &str) -> Expr {
        Expr::register(BitWidth::W32, n)
    }
    fn xor(a: Expr, b: Expr) -> Expr {
        Expr::binary(BinaryOp::Xor, a, b).unwrap()
    }
    fn and(a: Expr, b: Expr) -> Expr {
        Expr::binary(BinaryOp::And, a, b).unwrap()
    }

    /// Build `d ^ ((d ^ s) & -zext32(c8))` with an 8-bit boolean predicate `c8`.
    fn select(d: &Expr, s: &Expr, c8: Expr) -> Expr {
        let cext = Expr::resize(ResizeOp::ZeroExtend, BitWidth::W32, c8).unwrap();
        let mask = Expr::unary(UnaryOp::Neg, cext);
        xor(d.clone(), and(xor(d.clone(), s.clone()), mask))
    }

    // c8 = (sf(a-b) ^ of_sub(a,b)) [^ 1]  -- the signed-compare predicate.
    fn sf_of(a: &Expr, b: &Expr, negate: bool) -> Expr {
        let sub = Expr::binary(BinaryOp::Sub, a.clone(), b.clone()).unwrap();
        let sf = Expr::intrinsic(BitWidth::W8, "sf".to_owned(), vec![sub]);
        let of = Expr::intrinsic(BitWidth::W8, "of_sub".to_owned(), vec![a.clone(), b.clone()]);
        let base = xor(sf, of);
        if negate { xor(base, Expr::constant(BitWidth::W8, 1)) } else { base }
    }

    #[test]
    fn branchless_signed_max_becomes_a_ternary() {
        // d = b, s = a, c = (a >= b) signed  => (a>=b) ? a : b  == signed max.
        let a = reg("a");
        let b = reg("b");
        let e = select(&b, &a, sf_of(&a, &b, true));
        let out = render(&e);
        assert!(out.contains("? a : b"), "ternary shape: {out}");
        assert!(out.contains(">="), "signed >= comparison: {out}");
        assert!(out.contains("(i32)"), "signed cast: {out}");
        // The branchless mask must be gone.
        assert!(!out.contains('&'), "no residual mask: {out}");
        assert!(!out.contains("sf("), "flag algebra collapsed: {out}");
    }

    #[test]
    fn branchless_signed_min_uses_less_than() {
        // No outer `^1`: c = (a < b) signed => (a<b) ? a : b == signed min.
        let a = reg("a");
        let b = reg("b");
        let e = select(&b, &a, sf_of(&a, &b, false));
        let out = render(&e);
        assert!(out.contains("? a : b"), "ternary: {out}");
        assert!(out.contains('<') && !out.contains("<="), "strict <: {out}");
    }

    #[test]
    fn unsigned_below_predicate_is_recovered() {
        let a = reg("a");
        let b = reg("b");
        let cf = Expr::intrinsic(BitWidth::W8, "cf_sub".to_owned(), vec![a.clone(), b.clone()]);
        let e = select(&b, &a, cf);
        let out = render(&e);
        assert!(out.contains("? a : b"), "ternary: {out}");
        assert!(out.contains('<'), "unsigned <: {out}");
        assert!(!out.contains("(i32)"), "unsigned, no signed cast: {out}");
    }

    #[test]
    fn equality_predicate_is_recovered() {
        let a = reg("a");
        let b = reg("b");
        let sub = Expr::binary(BinaryOp::Sub, a.clone(), b.clone()).unwrap();
        let zf = Expr::intrinsic(BitWidth::W8, "zf".to_owned(), vec![sub]);
        let e = select(&b, &a, zf);
        let out = render(&e);
        assert!(out.contains("? a : b") && out.contains("=="), "eq ternary: {out}");
    }

    #[test]
    fn unsigned_below_or_equal_is_recovered() {
        // cmovbe: cond = cf_sub(a,b) | zf(a-b)  =>  a <= b unsigned.
        let a = reg("a");
        let b = reg("b");
        let sub = Expr::binary(BinaryOp::Sub, a.clone(), b.clone()).unwrap();
        let cf = Expr::intrinsic(BitWidth::W8, "cf_sub".to_owned(), vec![a.clone(), b.clone()]);
        let zf = Expr::intrinsic(BitWidth::W8, "zf".to_owned(), vec![sub]);
        let cond = Expr::binary(BinaryOp::Or, cf, zf).unwrap();
        let e = select(&b, &a, cond);
        let out = render(&e);
        assert!(out.contains("? a : b"), "ternary: {out}");
        assert!(out.contains("<="), "below-or-equal: {out}");
        assert!(!out.contains("(i32)"), "unsigned, no signed cast: {out}");
        assert!(!out.contains("cf_sub"), "flag algebra collapsed: {out}");
    }

    #[test]
    fn signed_less_or_equal_is_recovered() {
        // cmovle: cond = (sf^of) | zf  =>  a <= b signed.
        let a = reg("a");
        let b = reg("b");
        let sub = Expr::binary(BinaryOp::Sub, a.clone(), b.clone()).unwrap();
        let zf = Expr::intrinsic(BitWidth::W8, "zf".to_owned(), vec![sub]);
        let cond = Expr::binary(BinaryOp::Or, sf_of(&a, &b, false), zf).unwrap();
        let e = select(&b, &a, cond);
        let out = render(&e);
        assert!(out.contains("? a : b") && out.contains("<="), "signed le: {out}");
        assert!(out.contains("(i32)"), "signed cast: {out}");
    }

    #[test]
    fn nonboolean_mask_does_not_fire() {
        // mask = -(a plain register), which is NOT provably 0/1: must stay raw.
        let a = reg("a");
        let b = reg("b");
        let mask = Expr::unary(UnaryOp::Neg, reg("junk"));
        let e = xor(b.clone(), and(xor(b.clone(), a.clone()), mask));
        let out = render(&e);
        assert!(!out.contains('?'), "no ternary on unproven predicate: {out}");
    }

    #[test]
    fn ternary_is_parenthesized_as_an_operand() {
        // A select nested under another operator must be wrapped.
        let a = reg("a");
        let b = reg("b");
        let sel = select(&b, &a, sf_of(&a, &b, true));
        let outer = Expr::binary(BinaryOp::Add, sel, Expr::constant(BitWidth::W32, 1)).unwrap();
        let out = render(&outer);
        assert!(out.contains("(") && out.contains("? a : b)"), "wrapped ternary: {out}");
    }
}
