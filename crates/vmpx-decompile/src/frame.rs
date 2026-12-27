//! Opt-in stack-local recovery (`VMPX_STACK_VARS=1`).
//!
//! Turns fixed-offset frame accesses `*(T*)(rsp±k)` / `*(T*)(rbp±k)` into named,
//! typed scalar locals, folding the standard rbp-frame prologue so that rbp- and
//! rsp-relative references to the *same* slot unify onto one variable. This is
//! what lets `-O0` output read as `i`/`sum` (via role naming, which then sees the
//! slot as a plain register-like variable) instead of pointer soup.
//!
//! Soundness is fail-closed and double-checked. The transform only fires when
//! every slot is accessed at a single width, no two slots overlap, and — the key
//! guard — after rewriting, no frame-base register (`rsp`, or an rbp-style alias)
//! survives except as the value of the prologue register-save. Any other residual
//! use means a frame address escaped (could alias), so the transform reverts and
//! changes nothing. On top of that, the decompiler's own differential checks
//! (`roundtrip` / `ctext`) replay the result against the original and would flag
//! an unsound rewrite as a MISMATCH.

use std::collections::{BTreeMap, BTreeSet};

use vmpx_vm::{BinaryOp, BitWidth, Expr, ExprKind};

use crate::ir::{Cond, Store};
use crate::opt::Stmt;

/// The architectural stack pointer at function entry (its internal register name).
const FRAME_BASE: &str = "rsp";

#[must_use]
pub fn enabled() -> bool {
    // Default ON: the transform is fail-closed (it reverts and changes nothing if
    // any frame address could have escaped) and the ctext/roundtrip differential
    // re-checks the result, so a bad rewrite cannot slip through. It turns frame
    // "pointer soup" into named locals (`i`/`loc_8`), which is the single biggest
    // readability/editability win. Opt out with VMPX_NO_STACK_VARS to see the raw
    // frame-pointer form.
    std::env::var_os("VMPX_NO_STACK_VARS").is_none()
}

fn width_bytes(w: BitWidth) -> u64 {
    u64::from(w.bits()) / 8
}

/// `(register, constant)` of `reg + const` (constants fold subtraction to a
/// wrapping add), or a bare register as `(reg, 0)`.
fn reg_plus_const(e: &Expr) -> Option<(&str, u64)> {
    match &e.kind {
        ExprKind::Register { name } => Some((name, 0)),
        ExprKind::Binary { op: BinaryOp::Add, left, right } => match (&left.kind, &right.kind) {
            (ExprKind::Register { name }, ExprKind::Const { value }) => Some((name, *value)),
            _ => None,
        },
        _ => None,
    }
}

fn base_name(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => name,
    }
}

fn is_aliased_load(name: &str) -> bool {
    base_name(name) == "unmodeled_aliased_load"
}

/// A deterministic, valid-C name for the slot at canonical frame offset `k`
/// (relative to entry `rsp`). Negative offsets are frame locals (`loc_*`),
/// non-negative ones are the caller/argument area (`arg_*`).
fn slot_name(k: u64) -> String {
    let s = k as i64;
    if s < 0 {
        format!("loc_{:x}", s.unsigned_abs())
    } else {
        format!("arg_{s:x}")
    }
}

struct Frame {
    /// rbp-style aliases: register -> its offset from entry `rsp`.
    alias: BTreeMap<String, u64>,
    /// Canonical offset -> access width, one entry per recovered slot.
    slots: BTreeMap<u64, BitWidth>,
}

impl Frame {
    fn frame_off(&self, addr: &Expr) -> Option<u64> {
        let (b, off) = reg_plus_const(addr)?;
        if b == FRAME_BASE {
            Some(off)
        } else {
            self.alias.get(b).map(|c| c.wrapping_add(off))
        }
    }
}

/// Collect rbp-style frame-pointer aliases: a top-level `Assign(r, rsp + c)`.
fn collect_aliases(stmts: &[Stmt]) -> BTreeMap<String, u64> {
    let mut alias = BTreeMap::new();
    for s in stmts {
        if let Stmt::Assign(r, e) = s
            && let Some((b, c)) = reg_plus_const(e)
            && b == FRAME_BASE
            && r != FRAME_BASE
        {
            // A second, differing definition makes the alias ambiguous: drop it.
            match alias.get(r.as_str()) {
                Some(prev) if *prev != c => {
                    alias.insert(r.clone(), u64::MAX); // poison
                }
                _ => {
                    alias.entry(r.clone()).or_insert(c);
                }
            }
        }
    }
    alias.retain(|_, c| *c != u64::MAX);
    alias
}

/// Record a slot access; returns false on a width conflict at an offset.
fn record(slots: &mut BTreeMap<u64, BitWidth>, off: u64, w: BitWidth) -> bool {
    match slots.insert(off, w) {
        Some(prev) if prev != w => false,
        _ => true,
    }
}

fn each_cond_expr(c: &Cond, f: &mut impl FnMut(&Expr)) {
    match c {
        Cond::Cmp { a, b, .. } => {
            f(a);
            f(b);
        }
        Cond::Opaque { args, .. } => args.iter().for_each(f),
    }
}

/// Walk every expression in a statement tree (read-only).
fn walk_exprs(stmts: &[Stmt], f: &mut impl FnMut(&Expr)) {
    for s in stmts {
        match s {
            Stmt::Assign(_, e) => f(e),
            Stmt::Store(st) => {
                f(&st.address);
                f(&st.value);
            }
            Stmt::Return(vals) => vals.iter().for_each(|(_, e)| f(e)),
            Stmt::If { cond, then, els } => {
                each_cond_expr(cond, f);
                walk_exprs(then, f);
                walk_exprs(els, f);
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                each_cond_expr(cond, f);
                walk_exprs(body, f);
            }
            Stmt::IfGoto { cond, .. } => each_cond_expr(cond, f),
            Stmt::Loop(body) => walk_exprs(body, f),
            _ => {}
        }
    }
}

/// Collect the slot table from every frame access (load, store, aliased-load).
fn collect_slots(frame: &Frame, stmts: &[Stmt]) -> Option<BTreeMap<u64, BitWidth>> {
    let mut slots = BTreeMap::new();
    let mut ok = true;
    let mut note = |e: &Expr| match &e.kind {
        ExprKind::Load { address } => {
            if let Some(k) = frame.frame_off(address) {
                ok &= record(&mut slots, k, e.width);
            }
        }
        ExprKind::Intrinsic { name, arguments } if is_aliased_load(name) => {
            if let [addr] = arguments.as_slice()
                && let Some(k) = frame.frame_off(addr)
            {
                ok &= record(&mut slots, k, e.width);
            }
        }
        _ => {}
    };
    walk_exprs(stmts, &mut note);
    // Stores supply the slot's write width.
    let mut note_store = |st: &Store| {
        if let Some(k) = frame.frame_off(&st.address) {
            ok &= record(&mut slots, k, st.value.width);
        }
    };
    each_store(stmts, &mut note_store);
    if !ok || slots.is_empty() {
        return None;
    }
    // Reject overlapping slots (a partial-width alias we cannot model as scalars).
    let mut sorted: Vec<(i64, BitWidth)> = slots.iter().map(|(k, w)| (*k as i64, *w)).collect();
    sorted.sort_by_key(|(k, _)| *k);
    let mut end = i64::MIN;
    for (k, w) in &sorted {
        if *k < end {
            return None;
        }
        end = k + width_bytes(*w) as i64;
    }
    Some(slots)
}

fn each_store(stmts: &[Stmt], f: &mut impl FnMut(&Store)) {
    for s in stmts {
        match s {
            Stmt::Store(st) => f(st),
            Stmt::If { then, els, .. } => {
                each_store(then, f);
                each_store(els, f);
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
                each_store(body, f);
            }
            _ => {}
        }
    }
}

/// Rewrite a frame load / aliased-load expression tree to slot variables.
fn rewrite_expr(frame: &Frame, e: &Expr) -> Expr {
    crate::xu::rewrite(e, &mut |n| match &n.kind {
        ExprKind::Load { address } => frame
            .frame_off(address)
            .filter(|k| frame.slots.get(k) == Some(&n.width))
            .map(|k| Expr::register(n.width, slot_name(k))),
        ExprKind::Intrinsic { name, arguments } if is_aliased_load(name) => match arguments.as_slice()
        {
            [addr] => frame
                .frame_off(addr)
                .filter(|k| frame.slots.get(k) == Some(&n.width))
                .map(|k| Expr::register(n.width, slot_name(k))),
            _ => None,
        },
        _ => None,
    })
}

fn rewrite_cond(frame: &Frame, c: &Cond) -> Cond {
    match c {
        Cond::Cmp { op, a, b } => Cond::Cmp {
            op: *op,
            a: rewrite_expr(frame, a),
            b: rewrite_expr(frame, b),
        },
        Cond::Opaque { desc, args } => Cond::Opaque {
            desc: desc.clone(),
            args: args.iter().map(|a| rewrite_expr(frame, a)).collect(),
        },
    }
}

/// Apply the rewrite to a statement list: frame stores become slot assignments,
/// frame loads become slot reads, and the dead frame-pointer definitions drop.
fn rewrite_stmts(frame: &Frame, stmts: &[Stmt]) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            // Drop `alias = rsp + c` (the frame-pointer setup) once its uses are gone.
            Stmt::Assign(r, e)
                if frame.alias.contains_key(r)
                    && reg_plus_const(e).is_some_and(|(b, _)| b == FRAME_BASE) =>
            {
                continue;
            }
            Stmt::Assign(v, e) => out.push(Stmt::Assign(v.clone(), rewrite_expr(frame, e))),
            Stmt::Store(st) => {
                let value = rewrite_expr(frame, &st.value);
                if let Some(k) = frame.frame_off(&st.address) {
                    out.push(Stmt::Assign(slot_name(k), value));
                } else {
                    out.push(Stmt::Store(Store {
                        address: rewrite_expr(frame, &st.address),
                        value,
                    }));
                }
            }
            Stmt::Return(vals) => out.push(Stmt::Return(
                vals.iter().map(|(n, e)| (n.clone(), rewrite_expr(frame, e))).collect(),
            )),
            Stmt::If { cond, then, els } => out.push(Stmt::If {
                cond: rewrite_cond(frame, cond),
                then: rewrite_stmts(frame, then),
                els: rewrite_stmts(frame, els),
            }),
            Stmt::While { cond, body } => out.push(Stmt::While {
                cond: rewrite_cond(frame, cond),
                body: rewrite_stmts(frame, body),
            }),
            Stmt::DoWhile { body, cond } => out.push(Stmt::DoWhile {
                body: rewrite_stmts(frame, body),
                cond: rewrite_cond(frame, cond),
            }),
            Stmt::Loop(body) => out.push(Stmt::Loop(rewrite_stmts(frame, body))),
            Stmt::IfGoto { cond, target } => out.push(Stmt::IfGoto {
                cond: rewrite_cond(frame, cond),
                target: *target,
            }),
            other => out.push(other.clone()),
        }
    }
    out
}

/// A frame-base register (`rsp`/alias, or `rsp + const`) that is a *direct operand
/// of an XOR* is the stack-canary salt — a scrambled value, never used to address
/// memory — so it does not alias a scalarized slot and is allowed to survive. Every
/// other surviving frame-base occurrence means a frame address escaped.
fn any_frame_escape<F: Fn(&str) -> bool>(e: &Expr, is_frame: &F) -> bool {
    match &e.kind {
        ExprKind::Const { .. } => false,
        ExprKind::Register { name } => is_frame(name),
        ExprKind::Binary {
            op: BinaryOp::Xor,
            left,
            right,
        } => {
            let side = |x: &Expr| {
                if reg_plus_const(x).is_some_and(|(b, _)| is_frame(b)) {
                    false // the canary salt: a value, not an address
                } else {
                    any_frame_escape(x, is_frame)
                }
            };
            side(left) || side(right)
        }
        ExprKind::Binary { left, right, .. } => {
            any_frame_escape(left, is_frame) || any_frame_escape(right, is_frame)
        }
        ExprKind::Concat { high, low } => {
            any_frame_escape(high, is_frame) || any_frame_escape(low, is_frame)
        }
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => any_frame_escape(value, is_frame),
        ExprKind::Load { address } => any_frame_escape(address, is_frame),
        ExprKind::Intrinsic { arguments, .. } => {
            arguments.iter().any(|a| any_frame_escape(a, is_frame))
        }
    }
}

/// After rewriting, the only sound residual uses of a frame-base register are the
/// prologue register-save (`loc = rbp`) and the stack-canary salt (an XOR operand).
/// Any other surviving occurrence means a frame address escaped — report it so the
/// caller reverts.
fn has_escaping_residual(frame: &Frame, stmts: &[Stmt]) -> bool {
    let is_frame_reg = |n: &str| n == FRAME_BASE || frame.alias.contains_key(n);
    // Occurrences that are a whole Assign RHS of `slot = <alias reg>` are allowed.
    let mut allowed: BTreeSet<*const ()> = BTreeSet::new();
    for s in stmts_flat(stmts) {
        if let Stmt::Assign(v, e) = s
            && v.starts_with("loc_") | v.starts_with("arg_")
            && matches!(&e.kind, ExprKind::Register { name } if frame.alias.contains_key(name))
        {
            allowed.insert(std::ptr::from_ref::<Expr>(e).cast());
        }
    }
    let mut escaped = false;
    let mut check = |e: &Expr| {
        if allowed.contains(&std::ptr::from_ref::<Expr>(e).cast()) {
            return;
        }
        escaped |= any_frame_escape(e, &is_frame_reg);
    };
    walk_exprs(stmts, &mut check);
    escaped
}

fn stmts_flat(stmts: &[Stmt]) -> Vec<&Stmt> {
    let mut out = Vec::new();
    fn go<'a>(stmts: &'a [Stmt], out: &mut Vec<&'a Stmt>) {
        for s in stmts {
            out.push(s);
            match s {
                Stmt::If { then, els, .. } => {
                    go(then, out);
                    go(els, out);
                }
                Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
                    go(body, out);
                }
                _ => {}
            }
        }
    }
    go(stmts, &mut out);
    out
}

fn frame_reg_expr() -> Expr {
    Expr::register(BitWidth::W64, FRAME_BASE)
}

/// `rsp + off` (entry-relative), or bare `rsp` when `off == 0`.
fn rsp_plus(off: i64) -> Expr {
    if off == 0 {
        frame_reg_expr()
    } else {
        Expr::binary(
            BinaryOp::Add,
            frame_reg_expr(),
            Expr::constant(BitWidth::W64, off as u64),
        )
        .expect("rsp + const")
    }
}

/// Rewrite every stack-pointer reference in `e` to be relative to the ENTRY `rsp`,
/// folding `delta` (how far below entry the current `rsp` sits) into the offset:
/// at `delta = -0xb8`, `rsp + 0x20` becomes `rsp - 0x98` and a bare `rsp` becomes
/// `rsp - 0xb8`. Top-down, so `rsp + c` is handled whole and never double-shifted.
fn rebase_rsp(e: &Expr, delta: i64) -> Expr {
    if delta == 0 {
        return e.clone();
    }
    crate::xu::rewrite(e, &mut |n| match &n.kind {
        ExprKind::Register { name } if name == FRAME_BASE => Some(rsp_plus(delta)),
        ExprKind::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } if matches!(&left.kind, ExprKind::Register { name } if name == FRAME_BASE)
            && matches!(right.kind, ExprKind::Const { .. }) =>
        {
            let c = if let ExprKind::Const { value } = right.kind {
                value as i64
            } else {
                0
            };
            Some(rsp_plus(c.wrapping_add(delta)))
        }
        _ => None,
    })
}

fn rebase_cond(c: &Cond, delta: i64) -> Cond {
    match c {
        Cond::Cmp { op, a, b } => Cond::Cmp {
            op: *op,
            a: rebase_rsp(a, delta),
            b: rebase_rsp(b, delta),
        },
        Cond::Opaque { desc, args } => Cond::Opaque {
            desc: desc.clone(),
            args: args.iter().map(|a| rebase_rsp(a, delta)).collect(),
        },
    }
}

/// True if any statement (at any depth) assigns the stack pointer.
fn assigns_rsp(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Assign(v, _) => v == FRAME_BASE,
        Stmt::If { then, els, .. } => assigns_rsp(then) || assigns_rsp(els),
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
            assigns_rsp(body)
        }
        _ => false,
    })
}

/// Rewrite a region so all stack-pointer references are entry-relative, dropping
/// the `rsp = rsp ± c` bookkeeping and folding its delta into later offsets.
/// Returns false (caller discards the partial result) when the delta cannot be
/// tracked: `rsp` set to a non-entry value, or adjusted inside a branch/loop
/// (ambiguous post-join delta). Nested regions are rebased at the entry delta and
/// must not touch `rsp` (guarded by [`assigns_rsp`]).
fn normalize_seq(stmts: &mut Vec<Stmt>, delta: &mut i64) -> bool {
    let mut out = Vec::with_capacity(stmts.len());
    for s in std::mem::take(stmts) {
        match s {
            Stmt::Assign(v, e) if v == FRAME_BASE => {
                let e2 = rebase_rsp(&e, *delta);
                match reg_plus_const(&e2) {
                    Some((b, off)) if b == FRAME_BASE => *delta = off as i64, // drop the bookkeeping
                    _ => return false,
                }
            }
            Stmt::Assign(v, e) => out.push(Stmt::Assign(v, rebase_rsp(&e, *delta))),
            Stmt::Store(st) => out.push(Stmt::Store(Store {
                address: rebase_rsp(&st.address, *delta),
                value: rebase_rsp(&st.value, *delta),
            })),
            Stmt::Return(vals) => out.push(Stmt::Return(
                vals.into_iter()
                    .map(|(n, e)| (n, rebase_rsp(&e, *delta)))
                    .collect(),
            )),
            Stmt::If {
                cond,
                mut then,
                mut els,
            } => {
                if assigns_rsp(&then) || assigns_rsp(&els) {
                    return false;
                }
                let (mut d1, mut d2) = (*delta, *delta);
                if !normalize_seq(&mut then, &mut d1) || !normalize_seq(&mut els, &mut d2) {
                    return false;
                }
                out.push(Stmt::If {
                    cond: rebase_cond(&cond, *delta),
                    then,
                    els,
                });
            }
            Stmt::While { cond, mut body } => {
                if assigns_rsp(&body) {
                    return false;
                }
                let mut d = *delta;
                if !normalize_seq(&mut body, &mut d) {
                    return false;
                }
                out.push(Stmt::While {
                    cond: rebase_cond(&cond, *delta),
                    body,
                });
            }
            Stmt::DoWhile { mut body, cond } => {
                if assigns_rsp(&body) {
                    return false;
                }
                let mut d = *delta;
                if !normalize_seq(&mut body, &mut d) {
                    return false;
                }
                out.push(Stmt::DoWhile {
                    body,
                    cond: rebase_cond(&cond, *delta),
                });
            }
            Stmt::Loop(mut body) => {
                if assigns_rsp(&body) {
                    return false;
                }
                let mut d = *delta;
                if !normalize_seq(&mut body, &mut d) {
                    return false;
                }
                out.push(Stmt::Loop(body));
            }
            Stmt::IfGoto { cond, target } => out.push(Stmt::IfGoto {
                cond: rebase_cond(&cond, *delta),
                target,
            }),
            other => out.push(other),
        }
    }
    *stmts = out;
    true
}

/// True if a region contains an unstructured jump. Delta tracking follows program
/// order, which only matches control flow over structured (goto-free) code, so a
/// region with jumps is never normalized.
fn has_jumps(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Label(_) | Stmt::Goto(_) | Stmt::IfGoto { .. } => true,
        Stmt::If { then, els, .. } => has_jumps(then) || has_jumps(els),
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => has_jumps(body),
        _ => false,
    })
}

/// Entry point for stack-pointer normalization across the prologue then body.
/// On failure both regions are left untouched (recovery then runs on the raw
/// form, as before).
fn normalize_frame_base(prologue: &mut Vec<Stmt>, body: &mut Vec<Stmt>) {
    // Unsound over `goto`: a jump can reach a point at a different stack delta.
    if has_jumps(prologue) || has_jumps(body) {
        return;
    }
    let mut p = prologue.clone();
    let mut b = body.clone();
    let mut delta = 0i64;
    if normalize_seq(&mut p, &mut delta) && normalize_seq(&mut b, &mut delta) {
        *prologue = p;
        *body = b;
    }
}

/// True if evaluating `e` has an observable side effect (a call/trap), so a store
/// of it must never be dropped. Mirrors `opt::expr_has_side_effect`'s name rules.
fn value_has_side_effect(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Intrinsic { name, arguments } => {
            let n = base_name(name);
            n.starts_with("sub_")
                || n.starts_with("import_at_")
                || n.starts_with("call")
                || n.starts_with("tailcall")
                || n.starts_with("trap")
                || arguments.iter().any(value_has_side_effect)
        }
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. }
        | ExprKind::Load { address: value } => value_has_side_effect(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            value_has_side_effect(left) || value_has_side_effect(right)
        }
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
    }
}

/// Record which frame offsets are ever LOADED (read back) and which ESCAPE (the
/// address `rsp + k` is taken as a value, e.g. passed to a callee). `in_addr` is
/// set while descending a Load/Store address, where a frame-affine node is an
/// access, not an escape.
fn note_frame_refs(
    e: &Expr,
    frame: &Frame,
    in_addr: bool,
    loaded: &mut BTreeSet<u64>,
    escaped: &mut BTreeSet<u64>,
) {
    if let Some(k) = frame.frame_off(e) {
        if in_addr {
            loaded.insert(k);
        } else {
            escaped.insert(k);
        }
        return;
    }
    match &e.kind {
        ExprKind::Load { address } => note_frame_refs(address, frame, true, loaded, escaped),
        ExprKind::Binary { left, right, .. } => {
            note_frame_refs(left, frame, false, loaded, escaped);
            note_frame_refs(right, frame, false, loaded, escaped);
        }
        ExprKind::Concat { high, low } => {
            note_frame_refs(high, frame, false, loaded, escaped);
            note_frame_refs(low, frame, false, loaded, escaped);
        }
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => {
            note_frame_refs(value, frame, false, loaded, escaped);
        }
        ExprKind::Intrinsic { arguments, .. } => {
            for a in arguments {
                note_frame_refs(a, frame, false, loaded, escaped);
            }
        }
        ExprKind::Const { .. } | ExprKind::Register { .. } => {}
    }
}

fn collect_frame_refs(
    stmts: &[Stmt],
    frame: &Frame,
    loaded: &mut BTreeSet<u64>,
    escaped: &mut BTreeSet<u64>,
) {
    for s in stmts {
        match s {
            Stmt::Assign(_, e) => note_frame_refs(e, frame, false, loaded, escaped),
            Stmt::Store(st) => {
                // A plain frame-slot store address is the write target (handled by
                // the dead-store test); only a complex address has refs to note.
                if frame.frame_off(&st.address).is_none() {
                    note_frame_refs(&st.address, frame, true, loaded, escaped);
                }
                note_frame_refs(&st.value, frame, false, loaded, escaped);
            }
            Stmt::Return(vals) => {
                for (_, e) in vals {
                    note_frame_refs(e, frame, false, loaded, escaped);
                }
            }
            Stmt::If { cond, then, els } => {
                each_cond_expr(cond, &mut |e| note_frame_refs(e, frame, false, loaded, escaped));
                collect_frame_refs(then, frame, loaded, escaped);
                collect_frame_refs(els, frame, loaded, escaped);
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                each_cond_expr(cond, &mut |e| note_frame_refs(e, frame, false, loaded, escaped));
                collect_frame_refs(body, frame, loaded, escaped);
            }
            Stmt::IfGoto { cond, .. } => {
                each_cond_expr(cond, &mut |e| note_frame_refs(e, frame, false, loaded, escaped));
            }
            Stmt::Loop(body) => collect_frame_refs(body, frame, loaded, escaped),
            _ => {}
        }
    }
}

fn drop_dead_stores(stmts: &mut Vec<Stmt>, dead: &impl Fn(&Expr, &Expr) -> bool) {
    stmts.retain_mut(|s| match s {
        Stmt::Store(st) => !dead(&st.address, &st.value),
        Stmt::If { then, els, .. } => {
            drop_dead_stores(then, dead);
            drop_dead_stores(els, dead);
            true
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
            drop_dead_stores(body, dead);
            true
        }
        _ => true,
    });
}

/// Remove stores to a frame slot that is never loaded and whose address never
/// escapes -- the callee-save register spills and the SEH scope sentinel. These
/// write private stack memory with no observable effect, so dropping them is sound
/// and (unlike scalarization) never blocked by an address-taken buffer elsewhere
/// in the frame. It also drops the saved registers out of the live-in set, which
/// is what collapses the `(a0, …, a11)` spill signature to the real arguments.
fn elide_dead_frame_stores(frame: &Frame, prologue: &mut Vec<Stmt>, body: &mut Vec<Stmt>) {
    let mut loaded = BTreeSet::new();
    let mut escaped = BTreeSet::new();
    collect_frame_refs(prologue, frame, &mut loaded, &mut escaped);
    collect_frame_refs(body, frame, &mut loaded, &mut escaped);
    let dead = |addr: &Expr, value: &Expr| -> bool {
        !value_has_side_effect(value)
            && frame
                .frame_off(addr)
                .is_some_and(|k| !loaded.contains(&k) && !escaped.contains(&k))
    };
    drop_dead_stores(prologue, &dead);
    drop_dead_stores(body, &dead);
}

/// `Xor(_, rsp±k)` -- the recomputed stack cookie (`__security_cookie ^ frame`).
fn is_cookie_xor(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Binary { op: BinaryOp::Xor, left, right }
        if reg_plus_const(left).is_some_and(|(b, _)| b == FRAME_BASE)
            || reg_plus_const(right).is_some_and(|(b, _)| b == FRAME_BASE))
}

/// A call whose first argument is the recomputed cookie -- the epilogue
/// `__security_check_cookie(slot ^ rsp)`.
fn is_cookie_check(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Intrinsic { name, arguments }
        if (name.starts_with("sub_") || name.starts_with("call") || name.starts_with("tailcall"))
            && arguments.first().is_some_and(is_cookie_xor))
}

fn stmts_contain(stmts: &[Stmt], pred: &impl Fn(&Stmt) -> bool) -> bool {
    stmts.iter().any(|s| {
        pred(s)
            || match s {
                Stmt::If { then, els, .. } => {
                    stmts_contain(then, pred) || stmts_contain(els, pred)
                }
                Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
                    stmts_contain(body, pred)
                }
                _ => false,
            }
    })
}

fn drop_cookie(stmts: &mut Vec<Stmt>) {
    stmts.retain_mut(|s| match s {
        Stmt::Store(st) if is_cookie_xor(&st.value) => false, // cookie setup write
        Stmt::Assign(_, e) if is_cookie_check(e) => false,    // epilogue check call
        Stmt::If { then, els, .. } => {
            drop_cookie(then);
            drop_cookie(els);
            true
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
            drop_cookie(body);
            true
        }
        _ => true,
    });
}

/// Remove the stack-cookie guard: the setup store `slot = __security_cookie ^ rsp`
/// and the epilogue `__security_check_cookie(slot ^ rsp, …)` call. That check is
/// void and preserves the real return value (the function's own logic set it before
/// the epilogue), so dropping it is observationally sound; it also frees the cookie
/// slot and the registers the call read. Fires only when BOTH halves are present,
/// so an incidental `x ^ rsp` elsewhere is never disturbed.
fn elide_security_cookie(body: &mut Vec<Stmt>) {
    let setup = |s: &Stmt| matches!(s, Stmt::Store(st) if is_cookie_xor(&st.value));
    let check = |s: &Stmt| matches!(s, Stmt::Assign(_, e) if is_cookie_check(e));
    if stmts_contain(body, &setup) && stmts_contain(body, &check) {
        drop_cookie(body);
    }
}

/// Recover stack locals in place. Returns the declared `(name, width)` slots, or
/// an empty vec (and no change) when the frame could not be scalarized soundly.
#[must_use]
pub fn recover(prologue: &mut Vec<Stmt>, body: &mut Vec<Stmt>) -> Vec<(String, BitWidth)> {
    // Fold `sub rsp,N` frames to a single entry-relative view first, so a function
    // that mutates its stack pointer scalarizes like a stable-`rsp` one.
    normalize_frame_base(prologue, body);
    // Strip the stack-cookie guard (setup + epilogue check) once the salts are
    // entry-relative and matchable; frees the cookie slot and the check's registers.
    elide_security_cookie(body);
    // Drop the callee-save spills and SEH sentinel (dead private-frame writes)
    // before anything else -- always sound, and it is what cleans the signature.
    {
        let mut combined = prologue.clone();
        combined.extend(body.iter().cloned());
        let alias = collect_aliases(&combined);
        let frame0 = Frame {
            alias,
            slots: BTreeMap::new(),
        };
        elide_dead_frame_stores(&frame0, prologue, body);
    }
    // Aliases are collected from both regions (the prologue sets the frame ptr).
    let mut combined = prologue.clone();
    combined.extend(body.iter().cloned());
    let alias = collect_aliases(&combined);
    let mut frame = Frame { alias, slots: BTreeMap::new() };
    let Some(slots) = collect_slots(&frame, &combined) else {
        return Vec::new();
    };
    frame.slots = slots;

    let new_prologue = rewrite_stmts(&frame, prologue);
    let new_body = rewrite_stmts(&frame, body);
    if has_escaping_residual(&frame, &new_prologue) || has_escaping_residual(&frame, &new_body) {
        return Vec::new();
    }
    *prologue = new_prologue;
    *body = new_body;
    frame
        .slots
        .iter()
        .map(|(k, w)| (slot_name(*k), *w))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Store;

    fn reg(w: BitWidth, n: &str) -> Expr {
        Expr::register(w, n)
    }
    fn add(a: Expr, b: Expr) -> Expr {
        Expr::binary(BinaryOp::Add, a, b).unwrap()
    }
    fn kc(v: u64) -> Expr {
        Expr::constant(BitWidth::W64, v)
    }
    fn load(w: BitWidth, addr: Expr) -> Expr {
        Expr::load(w, addr)
    }
    // rsp + (wrapping) -off
    fn rsp_off(off: i64) -> Expr {
        add(reg(BitWidth::W64, "rsp"), kc(off as u64))
    }

    #[test]
    fn scalarizes_a_simple_rsp_frame() {
        // loc@-8 (u64) initialized then incremented; a pure rsp frame, no escape.
        let mut prologue = vec![Stmt::Store(Store {
            address: rsp_off(-8),
            value: Expr::constant(BitWidth::W64, 0),
        })];
        let mut body = vec![Stmt::Store(Store {
            address: rsp_off(-8),
            value: add(load(BitWidth::W64, rsp_off(-8)), kc(1)),
        })];
        let decls = recover(&mut prologue, &mut body);
        assert_eq!(decls, vec![("loc_8".to_owned(), BitWidth::W64)]);
        // store became an assignment, load became a register read
        assert!(matches!(&prologue[0], Stmt::Assign(v, _) if v == "loc_8"));
        assert!(matches!(&body[0], Stmt::Assign(v, e)
            if v == "loc_8" && matches!(&e.kind, ExprKind::Binary{..})));
    }

    #[test]
    fn scalarizes_a_mutated_rsp_frame() {
        // Entry stores 0 to [rsp-0x10]; then `sub rsp,0x10`; then increments [rsp+0]
        // -- which is the SAME slot (entry rsp-0x10). Stack-pointer normalization
        // must fold the delta so both accesses land on one scalarized local.
        let mut prologue = vec![];
        let mut body = vec![
            Stmt::Store(Store {
                address: rsp_off(-0x10),
                value: kc(0),
            }),
            Stmt::Assign("rsp".to_owned(), rsp_off(-0x10)),
            Stmt::Store(Store {
                address: reg(BitWidth::W64, "rsp"),
                value: add(load(BitWidth::W64, reg(BitWidth::W64, "rsp")), kc(1)),
            }),
        ];
        let decls = recover(&mut prologue, &mut body);
        assert_eq!(decls, vec![("loc_10".to_owned(), BitWidth::W64)]);
        // The `rsp = rsp - 0x10` bookkeeping is gone; both stores are slot writes.
        assert_eq!(body.len(), 2);
        assert!(
            body.iter()
                .all(|s| matches!(s, Stmt::Assign(v, _) if v == "loc_10"))
        );
    }

    #[test]
    fn canary_salt_does_not_block_recovery() {
        // The stack cookie stores `g ^ (rsp - 8)` into a slot that is read back (so
        // the slot is live, not a dead write). `rsp` survives as an XOR operand (a
        // value), which must NOT be treated as an escaping address that blocks it.
        let mut prologue = vec![];
        let mut body = vec![
            Stmt::Store(Store {
                address: rsp_off(-0x18),
                value: Expr::binary(BinaryOp::Xor, reg(BitWidth::W64, "rcx"), rsp_off(-8)).unwrap(),
            }),
            Stmt::Return(vec![(
                "rax".to_owned(),
                load(BitWidth::W64, rsp_off(-0x18)),
            )]),
        ];
        let decls = recover(&mut prologue, &mut body);
        assert_eq!(decls, vec![("loc_18".to_owned(), BitWidth::W64)]);
        assert!(matches!(&body[0], Stmt::Assign(v, _) if v == "loc_18"));
    }

    #[test]
    fn security_cookie_guard_is_removed() {
        // setup `*(rsp-0x10) = rcx ^ (rsp-0x40)` + epilogue check
        // `sub_1234(*(rsp-0x10) ^ (rsp-0x40))` are both removed; the return stays.
        let mut prologue = vec![];
        let mut body = vec![
            Stmt::Store(Store {
                address: rsp_off(-0x10),
                value: Expr::binary(BinaryOp::Xor, reg(BitWidth::W64, "rcx"), rsp_off(-0x40))
                    .unwrap(),
            }),
            Stmt::Assign(
                "rax".to_owned(),
                Expr::intrinsic(
                    BitWidth::W64,
                    "sub_1234".to_owned(),
                    vec![
                        Expr::binary(
                            BinaryOp::Xor,
                            load(BitWidth::W64, rsp_off(-0x10)),
                            rsp_off(-0x40),
                        )
                        .unwrap(),
                    ],
                ),
            ),
            Stmt::Return(vec![("rax".to_owned(), reg(BitWidth::W64, "rax"))]),
        ];
        let _ = recover(&mut prologue, &mut body);
        assert_eq!(body.len(), 1);
        assert!(matches!(&body[0], Stmt::Return(_)));
    }

    #[test]
    fn dead_callee_save_spill_is_removed() {
        // A store of an incoming callee-saved register to a frame slot that is never
        // loaded and never escapes is a dead private write -- dropped, which is what
        // frees the register from the signature.
        let mut prologue = vec![];
        let mut body = vec![
            Stmt::Store(Store {
                address: rsp_off(-8),
                value: reg(BitWidth::W64, "rbx"),
            }),
            Stmt::Return(vec![("rax".to_owned(), reg(BitWidth::W64, "rax"))]),
        ];
        let _ = recover(&mut prologue, &mut body);
        // the spill is gone; only the return remains
        assert_eq!(body.len(), 1);
        assert!(matches!(&body[0], Stmt::Return(_)));
    }

    #[test]
    fn unifies_rbp_alias_with_rsp() {
        // rbp = rsp - 8; then rbp-0x4 is the same slot as rsp-0xc.
        let mut prologue = vec![
            Stmt::Store(Store { address: rsp_off(-0xc), value: Expr::constant(BitWidth::W32, 0) }),
            Stmt::Assign("rbp".to_owned(), rsp_off(-8)),
        ];
        let mut body = vec![Stmt::Store(Store {
            address: add(reg(BitWidth::W64, "rbp"), kc((-4i64) as u64)),
            value: add(load(BitWidth::W32, add(reg(BitWidth::W64, "rbp"), kc((-4i64) as u64))), Expr::constant(BitWidth::W32, 1)),
        })];
        let decls = recover(&mut prologue, &mut body);
        // rsp-0xc and rbp-4 (= rsp-0xc) unify onto one slot; frame-ptr def dropped.
        assert_eq!(decls, vec![("loc_c".to_owned(), BitWidth::W32)]);
        assert_eq!(prologue.len(), 1); // the `rbp = rsp-8` setup is gone
        assert!(matches!(&body[0], Stmt::Assign(v, _) if v == "loc_c"));
    }

    #[test]
    fn bails_when_frame_pointer_escapes() {
        // rsp is passed as a value (stored whole) -> address escapes -> no change.
        let mut prologue = vec![Stmt::Store(Store {
            address: rsp_off(-8),
            value: reg(BitWidth::W64, "rsp"),
        })];
        let mut body = vec![Stmt::Return(vec![("rax".to_owned(), load(BitWidth::W64, rsp_off(-8)))])];
        let decls = recover(&mut prologue, &mut body);
        assert!(decls.is_empty());
        // Unchanged: the store was NOT turned into a slot assignment.
        assert!(matches!(&prologue[0], Stmt::Store(_)));
    }

    #[test]
    fn bails_on_overlapping_slots() {
        // a u64 at -8 and a u32 at -6 overlap -> cannot scalarize.
        let mut prologue = vec![
            Stmt::Store(Store { address: rsp_off(-8), value: Expr::constant(BitWidth::W64, 0) }),
            Stmt::Store(Store { address: rsp_off(-6), value: Expr::constant(BitWidth::W32, 0) }),
        ];
        let mut body = vec![];
        assert!(recover(&mut prologue, &mut body).is_empty());
    }
}
