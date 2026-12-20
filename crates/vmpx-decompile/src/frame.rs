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

/// After rewriting, the only sound residual use of a frame-base register is the
/// value of the prologue register-save (`loc = rbp`). Any other surviving
/// occurrence means a frame address escaped — report it so the caller reverts.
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
        let mut local = false;
        crate::xu::rewrite(e, &mut |n| {
            if let ExprKind::Register { name } = &n.kind
                && is_frame_reg(name)
            {
                local = true;
            }
            None
        });
        escaped |= local;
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

/// Recover stack locals in place. Returns the declared `(name, width)` slots, or
/// an empty vec (and no change) when the frame could not be scalarized soundly.
#[must_use]
pub fn recover(prologue: &mut Vec<Stmt>, body: &mut Vec<Stmt>) -> Vec<(String, BitWidth)> {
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
    use crate::ir::{Cmp, Cond, Store};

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
