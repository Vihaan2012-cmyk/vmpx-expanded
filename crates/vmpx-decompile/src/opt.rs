//! Function-level passes over [`Func`]: cleanup, dead-assign elimination,
//! variable width narrowing, and per-block sequentialization.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use vmpx_vm::{BinaryOp, BitWidth, Expr, ExprKind, ResizeOp};

use crate::ir::{Block, Cond, Func, NodeId, Store, Term};
use crate::xu::{as_trunc, cleanup, is_leaf, rewrite, trunc_to};

/// Assignment target used for a side-effecting call whose result is unused: the
/// renderer prints the RHS as a bare statement (`f(args);`) rather than a dead
/// `x = f(args);`. The `\u{1}` prefix never collides with a real register name.
pub const VOID_TARGET: &str = "\u{1}void";

/// Every expression slot of a block, mutably.
fn for_each_expr_mut(b: &mut Block, f: &mut dyn FnMut(&mut Expr)) {
    for (_, e) in &mut b.assigns {
        f(e);
    }
    for s in &mut b.stores {
        f(&mut s.address);
        f(&mut s.value);
    }
    match &mut b.term {
        Term::Goto(_) => {}
        Term::Branch { cond, .. } => match cond {
            Cond::Cmp { a, b, .. } => {
                f(a);
                f(b);
            }
            Cond::Opaque { args, .. } => args.iter_mut().for_each(&mut *f),
        },
        Term::Return(v) => v.iter_mut().for_each(|(_, e)| f(e)),
    }
}

pub fn cleanup_all(func: &mut Func) {
    for b in func.blocks.values_mut() {
        for_each_expr_mut(b, &mut |e| *e = cleanup(e));
    }
}

fn regs_of(e: &Expr, out: &mut BTreeSet<String>) {
    out.extend(e.dependencies());
}

fn term_reads(t: &Term) -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    match t {
        Term::Goto(_) => {}
        Term::Branch { cond, .. } => cond.exprs().into_iter().for_each(|e| regs_of(e, &mut s)),
        Term::Return(v) => v.iter().for_each(|(_, e)| regs_of(e, &mut s)),
    }
    s
}

/// Every variable READ anywhere in a structured statement list (assignment RHS,
/// store address/value, conditions, returns), recursing into nested bodies.
pub fn stmt_reads(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Assign(_, rhs) => regs_of(rhs, out),
            Stmt::Store(st) => {
                regs_of(&st.address, out);
                regs_of(&st.value, out);
            }
            Stmt::If { cond, then, els } => {
                cond.exprs().into_iter().for_each(|e| regs_of(e, out));
                stmt_reads(then, out);
                stmt_reads(els, out);
            }
            Stmt::Loop(b) => stmt_reads(b, out),
            Stmt::While { cond, body } => {
                cond.exprs().into_iter().for_each(|e| regs_of(e, out));
                stmt_reads(body, out);
            }
            Stmt::DoWhile { body, cond } => {
                stmt_reads(body, out);
                cond.exprs().into_iter().for_each(|e| regs_of(e, out));
            }
            Stmt::Return(v) => v.iter().for_each(|(_, e)| regs_of(e, out)),
            Stmt::IfGoto { cond, .. } => cond.exprs().into_iter().for_each(|e| regs_of(e, out)),
            Stmt::Break | Stmt::Continue | Stmt::Label(_) | Stmt::Goto(_) | Stmt::Comment(_) => {}
        }
    }
}

/// True if evaluating `e` has an observable side effect and therefore must not be
/// eliminated even when its result is unused. A lowered `call` is `rax = sub_X(..)`
/// / `import_at_X(..)` / `call_indirect(..)`; a trap is `trap_*()`. Dropping any of
/// these would silently delete the call (the exact bug that made structured output
/// lose every function call).
fn expr_has_side_effect(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Intrinsic { name, arguments } => {
            name.starts_with("sub_")
                || name.starts_with("import_at_")
                || name.starts_with("call_")
                || name.starts_with("tailcall")
                || name.starts_with("trap_")
                || arguments.iter().any(expr_has_side_effect)
        }
        ExprKind::Unary { value, .. }
        | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => expr_has_side_effect(value),
        ExprKind::Binary { left, right, .. } => {
            expr_has_side_effect(left) || expr_has_side_effect(right)
        }
        ExprKind::Concat { high, low } => {
            expr_has_side_effect(high) || expr_has_side_effect(low)
        }
        ExprKind::Load { address } => expr_has_side_effect(address),
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
    }
}

fn remove_dead_assigns(stmts: &mut Vec<Stmt>, read: &BTreeSet<String>) -> bool {
    let mut changed = false;
    stmts.retain(|s| match s {
        // An assignment to a variable nothing reads is dead (RHS is a pure
        // expression here -- stores are separate statements and are never dropped).
        Stmt::Assign(target, rhs) if !read.contains(target) && !expr_has_side_effect(rhs) => {
            changed = true;
            false
        }
        _ => true,
    });
    for s in stmts.iter_mut() {
        match s {
            Stmt::If { then, els, .. } => {
                changed |= remove_dead_assigns(then, read);
                changed |= remove_dead_assigns(els, read);
            }
            Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
                changed |= remove_dead_assigns(b, read);
            }
            _ => {}
        }
    }
    changed
}

/// Dead-code elimination over a structured body: iteratively drop assignments
/// whose target no variable reads (to a fixpoint, since removing one assignment
/// can make its inputs dead). The global read set is conservative across loops --
/// a value read on any path, including a later iteration, is kept -- so this only
/// removes genuinely dead writes.
pub fn dce_body(stmts: &mut Vec<Stmt>) {
    loop {
        let mut read = BTreeSet::new();
        stmt_reads(stmts, &mut read);
        if !remove_dead_assigns(stmts, &read) {
            break;
        }
    }
}

fn cond_reads(c: &Cond, out: &mut BTreeSet<String>) {
    c.exprs().into_iter().for_each(|e| regs_of(e, out));
}

/// True if the body contains any unstructured jump (label / goto / if-goto).
/// Precise backward liveness is only sound over reducible structured control
/// flow, so such functions skip dead-store elimination.
fn has_unstructured(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Label(_) | Stmt::Goto(_) | Stmt::IfGoto { .. } => true,
        Stmt::If { then, els, .. } => has_unstructured(then) || has_unstructured(els),
        Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
            has_unstructured(b)
        }
        _ => false,
    })
}

/// Reads `rhs` of a value and records those not already killed on this path.
fn exposed_reads(e: &Expr, exposed: &mut BTreeSet<String>, killed: &BTreeSet<String>) {
    let mut regs = BTreeSet::new();
    regs_of(e, &mut regs);
    for r in regs {
        if !killed.contains(&r) {
            exposed.insert(r);
        }
    }
}

fn cond_exposed(c: &Cond, exposed: &mut BTreeSet<String>, killed: &BTreeSet<String>) {
    for e in c.exprs() {
        exposed_reads(e, exposed, killed);
    }
}

/// Collect "upward-exposed" uses of `stmts`: variables read on some path *before*
/// being written on that same path. `killed` tracks what is definitely written
/// (so later reads of it are satisfied internally) as the walk proceeds.
fn collect_upward_exposed(
    stmts: &[Stmt],
    exposed: &mut BTreeSet<String>,
    killed: &mut BTreeSet<String>,
) {
    for s in stmts {
        match s {
            Stmt::Assign(target, rhs) => {
                exposed_reads(rhs, exposed, killed);
                killed.insert(target.clone());
            }
            Stmt::Store(st) => {
                exposed_reads(&st.address, exposed, killed);
                exposed_reads(&st.value, exposed, killed);
            }
            Stmt::Return(v) => {
                for (_, e) in v {
                    exposed_reads(e, exposed, killed);
                }
                return; // nothing after a return is reachable on this path
            }
            Stmt::If { cond, then, els } => {
                cond_exposed(cond, exposed, killed);
                // Each arm starts from the same kill set; a variable is killed after
                // the `if` only if BOTH arms kill it, while a read exposed in either
                // arm (before that arm kills it) is exposed for the whole construct.
                let mut k_then = killed.clone();
                collect_upward_exposed(then, exposed, &mut k_then);
                let mut k_els = killed.clone();
                collect_upward_exposed(els, exposed, &mut k_els);
                *killed = k_then.intersection(&k_els).cloned().collect();
            }
            // A loop may iterate zero times (while/loop) or re-enter, so it kills
            // nothing for the outer path. Its interior reads are exposed unless this
            // path already killed them. (do-while runs >=1 but is treated uniformly
            // for soundness -- over-approximating exposure is always safe.)
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                cond_exposed(cond, exposed, killed);
                for v in upward_exposed(body) {
                    if !killed.contains(&v) {
                        exposed.insert(v);
                    }
                }
            }
            Stmt::Loop(body) => {
                for v in upward_exposed(body) {
                    if !killed.contains(&v) {
                        exposed.insert(v);
                    }
                }
            }
            Stmt::IfGoto { cond, .. } => cond_exposed(cond, exposed, killed),
            Stmt::Goto(_) | Stmt::Label(_) | Stmt::Break | Stmt::Continue | Stmt::Comment(_) => {}
        }
    }
}

/// Variables `stmts` reads before writing on some path through it. A definition
/// that reaches `stmts` is needed by it only if the variable is upward-exposed
/// here -- so a loop that overwrites a register before reading it does not keep a
/// prior (e.g. `clobber_*`) definition of that register alive.
fn upward_exposed(stmts: &[Stmt]) -> BTreeSet<String> {
    let mut exposed = BTreeSet::new();
    let mut killed = BTreeSet::new();
    collect_upward_exposed(stmts, &mut exposed, &mut killed);
    exposed
}

/// Backward dead-store elimination over a straight-line / if-else / loop body.
/// `live_out` is the set live immediately after `stmts`; returns the live-in set.
/// Assignments whose target is not live at their program point are dropped (their
/// RHS is a pure expression -- stores keep their side effect and are never cut).
/// Loops are treated as opaque liveness barriers: every variable the loop reads is
/// considered live across it, and its interior is left untouched (DCE already
/// pruned globally-dead writes there). This keeps the pass sound without a loop
/// fixpoint while still cleaning the dominant straight-line redundancy.
fn dse_seq(stmts: &mut Vec<Stmt>, live_out: &BTreeSet<String>) -> BTreeSet<String> {
    let mut live = live_out.clone();
    for s in stmts.iter_mut().rev() {
        match s {
            Stmt::Assign(target, rhs) => {
                if live.contains(target) {
                    live.remove(target);
                    regs_of(rhs, &mut live);
                } else if expr_has_side_effect(rhs) {
                    // Result unused, but the RHS is a call/trap: keep the effect and
                    // make its arguments live. Void the dead target so the renderer
                    // prints `f(args);` instead of `dead = f(args);`.
                    if target != VOID_TARGET {
                        *target = VOID_TARGET.to_owned();
                    }
                    regs_of(rhs, &mut live);
                } else {
                    // Dead store: mark for removal by blanking to a no-op comment,
                    // dropped in the retain pass below.
                    *s = Stmt::Comment(String::from("\x00dead"));
                }
            }
            Stmt::Store(st) => {
                regs_of(&st.address, &mut live);
                regs_of(&st.value, &mut live);
            }
            Stmt::If { cond, then, els } => {
                let mut lt = dse_seq(then, &live);
                let le = dse_seq(els, &live);
                lt.extend(le);
                cond_reads(cond, &mut lt);
                live = lt;
            }
            // A loop contributes its upward-exposed uses (reads before writes), not
            // every read: a register the body overwrites before reading does not keep
            // a prior definition alive. `live` already holds the loop's live-out, so
            // a value that survives zero trips (while/loop) stays live through it.
            Stmt::Loop(body) => {
                live.extend(upward_exposed(body));
            }
            Stmt::While { cond, body } => {
                live.extend(upward_exposed(body));
                cond_reads(cond, &mut live);
            }
            Stmt::DoWhile { body, cond } => {
                live.extend(upward_exposed(body));
                cond_reads(cond, &mut live);
            }
            Stmt::Return(v) => {
                // A return exits: nothing after it is live, only its own reads.
                live.clear();
                v.iter().for_each(|(_, e)| regs_of(e, &mut live));
            }
            // Break/Continue only occur inside loops, which we never recurse into;
            // reaching one here would be malformed, so be conservative and keep all.
            Stmt::Break | Stmt::Continue => {}
            Stmt::Comment(_) => {}
            // Unstructured forms are filtered out before this pass runs.
            Stmt::Label(_) | Stmt::Goto(_) | Stmt::IfGoto { .. } => {}
        }
    }
    stmts.retain(|s| !matches!(s, Stmt::Comment(c) if c == "\x00dead"));
    live
}

/// Dead-store elimination entry point: removes assignments whose value is never
/// read before being overwritten (not just globally-dead values -- cf.
/// [`dce_body`]). Skipped for functions with unstructured control flow.
pub fn dead_store_elim(stmts: &mut Vec<Stmt>) {
    if has_unstructured(stmts) {
        return;
    }
    dse_seq(stmts, &BTreeSet::new());
}

/// Forward copy-propagation of pure register/parameter copies. After `X = Y`
/// (Y a plain register read), later reads of X are rewritten to Y until X or Y
/// is reassigned -- so call arguments, stores and returns name the original
/// value and the copy itself becomes a dead store for [`dead_store_elim`]. This
/// is what turns register-transfer output (`r8 = a2; f(r8)`) into source-like
/// calls (`f(a2)`). Conservative: joins keep only copies that agree on every arm,
/// loops clear the map, unstructured bodies are skipped. Every rewrite is replayed
/// by the decompiler's input cross-check, so an unsound step fails closed.
pub fn copy_propagate(stmts: &mut [Stmt]) {
    if has_unstructured(stmts) {
        return;
    }
    cp_seq(stmts, &mut BTreeMap::new());
}

fn is_clobber_intrinsic(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Intrinsic { name, arguments }
        if arguments.is_empty() && (name.starts_with("clobber_") || name.starts_with("carried_")))
}

/// Rewrite every call in `e` to drop trailing arguments that are clobber-valued:
/// a direct `clobber_*`/`carried_*` intrinsic, or a register currently holding one.
fn trim_call_args(e: &Expr, clob: &BTreeSet<String>) -> Expr {
    crate::xu::rewrite(e, &mut |n| {
        if let ExprKind::Intrinsic { name, arguments } = &n.kind
            && (name.starts_with("sub_")
                || name.starts_with("call")
                || name.starts_with("tailcall"))
        {
            let mut args = arguments.clone();
            while args.last().is_some_and(|a| {
                is_clobber_intrinsic(a)
                    || matches!(&a.kind, ExprKind::Register { name } if clob.contains(name))
            }) {
                args.pop();
            }
            if args.len() != arguments.len() {
                return Some(Expr::intrinsic(n.width, name.clone(), args));
            }
        }
        None
    })
}

fn trim_seq(stmts: &mut [Stmt], clob: &mut BTreeSet<String>) {
    for s in stmts.iter_mut() {
        match s {
            Stmt::Assign(target, rhs) => {
                *rhs = trim_call_args(rhs, clob);
                if is_clobber_intrinsic(rhs) {
                    clob.insert(target.clone());
                } else {
                    clob.remove(target);
                }
            }
            Stmt::Store(st) => {
                st.address = trim_call_args(&st.address, clob);
                st.value = trim_call_args(&st.value, clob);
            }
            Stmt::Return(v) => {
                for (_, e) in v.iter_mut() {
                    *e = trim_call_args(e, clob);
                }
            }
            Stmt::If { cond, then, els } => {
                *cond = cond.map_exprs(&mut |e| trim_call_args(e, clob));
                let mut c1 = clob.clone();
                trim_seq(then, &mut c1);
                let mut c2 = clob.clone();
                trim_seq(els, &mut c2);
                *clob = c1.intersection(&c2).cloned().collect();
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                *cond = cond.map_exprs(&mut |e| trim_call_args(e, clob));
                let mut c = clob.clone();
                trim_seq(body, &mut c);
                clob.clear(); // a loop can re-enter with other state
            }
            Stmt::Loop(body) => {
                let mut c = clob.clone();
                trim_seq(body, &mut c);
                clob.clear();
            }
            Stmt::IfGoto { cond, .. } => {
                *cond = cond.map_exprs(&mut |e| trim_call_args(e, clob));
                clob.clear();
            }
            Stmt::Goto(_) | Stmt::Label(_) => clob.clear(),
            Stmt::Break | Stmt::Continue | Stmt::Comment(_) => {}
        }
    }
}

/// Drop trailing clobber-valued arguments from calls: the lifter passes all four
/// Win64 arg registers, but a volatile a prior call left clobbered (a register
/// holding `clobber_*`, never set since) is a spurious argument the callee does not
/// take. Trimming recovers each call's real arity and lets the clobbers die under
/// DSE. A function with calls is not evaluable by the cross-check, so this only
/// changes already-unverified output and never a verified return/store trace.
pub fn trim_clobber_call_args(stmts: &mut Vec<Stmt>) {
    if has_unstructured(stmts) {
        return;
    }
    let mut clob = BTreeSet::new();
    trim_seq(stmts, &mut clob);
}

/// Invert `if (c) {} else {S}` to `if (!c) {S}` and drop `if (c) {}` entirely.
/// A later pass (DSE, copy-prop, frame recovery) can empty an arm after the
/// structurer already ran its own inversion, so this cleans up what's left.
pub fn invert_empty_arms(stmts: &mut Vec<Stmt>) {
    for s in stmts.iter_mut() {
        match s {
            Stmt::If { cond, then, els } => {
                invert_empty_arms(then);
                invert_empty_arms(els);
                if then.is_empty() && !els.is_empty() {
                    *cond = cond.negate();
                    std::mem::swap(then, els);
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
                invert_empty_arms(body);
            }
            _ => {}
        }
    }
    // Drop a now-empty `if (c) {}` (both arms empty) -- a pure dead conditional.
    stmts.retain(|s| !matches!(s, Stmt::If { then, els, .. } if then.is_empty() && els.is_empty()));
}

fn cp_apply(e: &Expr, copies: &BTreeMap<String, Expr>) -> Expr {
    if copies.is_empty() {
        return e.clone();
    }
    e.substitute(copies).unwrap_or_else(|_| e.clone())
}

/// Drop every copy that defines `var` or whose source reads `var` (now stale).
fn cp_kill(copies: &mut BTreeMap<String, Expr>, var: &str) {
    copies.remove(var);
    copies.retain(|_, src| {
        let mut regs = BTreeSet::new();
        regs_of(src, &mut regs);
        !regs.contains(var)
    });
}

/// All variables assigned anywhere in `stmts` (recursively through nests).
fn collect_assigned(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Assign(t, _) => {
                out.insert(t.clone());
            }
            Stmt::If { then, els, .. } => {
                collect_assigned(then, out);
                collect_assigned(els, out);
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Loop(body) => {
                collect_assigned(body, out);
            }
            _ => {}
        }
    }
}

/// Keep only the copies stable across a region that assigns `written`: the target
/// is not written, and no register the source reads is written.
fn retain_invariant(copies: &mut BTreeMap<String, Expr>, written: &BTreeSet<String>) {
    copies.retain(|tgt, src| {
        if written.contains(tgt) {
            return false;
        }
        let mut regs = BTreeSet::new();
        regs_of(src, &mut regs);
        regs.iter().all(|r| !written.contains(r))
    });
}

fn cp_seq(stmts: &mut [Stmt], copies: &mut BTreeMap<String, Expr>) {
    for s in stmts.iter_mut() {
        match s {
            Stmt::Assign(target, rhs) => {
                *rhs = cp_apply(rhs, copies);
                cp_kill(copies, target);
                if let ExprKind::Register { name } = &rhs.kind
                    && name != target
                {
                    copies.insert(target.clone(), rhs.clone());
                }
            }
            Stmt::Store(st) => {
                st.address = cp_apply(&st.address, copies);
                st.value = cp_apply(&st.value, copies);
            }
            Stmt::Return(v) => {
                for (_, e) in v.iter_mut() {
                    *e = cp_apply(e, copies);
                }
            }
            Stmt::If { cond, then, els } => {
                *cond = cond.map_exprs(&mut |e| cp_apply(e, copies));
                let mut c1 = copies.clone();
                cp_seq(then, &mut c1);
                let mut c2 = copies.clone();
                cp_seq(els, &mut c2);
                copies.retain(|k, v| c1.get(k) == Some(v) && c2.get(k) == Some(v));
            }
            // A copy `x = y` is stable across a loop when neither side is written
            // inside it: propagate those into the loop AND keep them afterwards (the
            // loop cannot have changed them), so a `rsi = a0` setup before a loop is
            // substituted throughout instead of surviving as register-shuffle noise.
            // Any copy the loop does mutate is dropped (its value is not stable).
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                let mut written = BTreeSet::new();
                collect_assigned(body, &mut written);
                retain_invariant(copies, &written);
                *cond = cond.map_exprs(&mut |e| cp_apply(e, copies));
                cp_seq(body, &mut copies.clone());
            }
            Stmt::Loop(body) => {
                let mut written = BTreeSet::new();
                collect_assigned(body, &mut written);
                retain_invariant(copies, &written);
                cp_seq(body, &mut copies.clone());
            }
            Stmt::IfGoto { .. } | Stmt::Goto(_) | Stmt::Label(_) => {
                copies.clear();
            }
            Stmt::Break | Stmt::Continue | Stmt::Comment(_) => {}
        }
    }
}

/// Live-in variable sets per block, with assignments dead at their block's exit
/// dropped. Returns the live-in set of the entry.
pub fn dce(func: &mut Func) -> BTreeSet<String> {
    let ids: Vec<NodeId> = func.blocks.keys().copied().collect();
    let mut live_in: BTreeMap<NodeId, BTreeSet<String>> =
        ids.iter().map(|i| (*i, BTreeSet::new())).collect();
    loop {
        let mut changed = false;
        for id in ids.iter().rev() {
            let b = &func.blocks[id];
            let mut live_out: BTreeSet<String> = BTreeSet::new();
            for s in func.successors(*id) {
                live_out.extend(live_in[&s].iter().cloned());
            }
            let mut uses = term_reads(&b.term);
            for s in &b.stores {
                regs_of(&s.address, &mut uses);
                regs_of(&s.value, &mut uses);
            }
            let mut defs = BTreeSet::new();
            for (v, d) in &b.assigns {
                defs.insert(v.clone());
                // A side-effecting RHS (a call/trap) runs even when its result is
                // unused, so its argument registers are live regardless of `v`.
                if live_out.contains(v) || expr_has_side_effect(d) {
                    regs_of(d, &mut uses);
                }
            }
            let mut li = uses;
            li.extend(live_out.difference(&defs).cloned());
            if li != live_in[id] {
                live_in.insert(*id, li);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for id in &ids {
        let mut live_out: BTreeSet<String> = BTreeSet::new();
        for s in func.successors(*id) {
            live_out.extend(live_in[&s].iter().cloned());
        }
        let b = func.blocks.get_mut(id).expect("block");
        b.assigns.retain(|(v, d)| {
            // Keep a store whose result is live, OR whose evaluation has an
            // observable side effect (a call must never be dropped just because
            // its return value is unused -- that silently deletes the call).
            (live_out.contains(v) || expr_has_side_effect(d))
                && !matches!(&d.kind, ExprKind::Register { name } if name == v)
        });
    }
    live_in[&func.entry].clone()
}

#[derive(Default)]
struct ReadInfo {
    max_trunc: u32,
    full: bool,
}

fn scan(
    e: &Expr,
    ctx: Option<u32>,
    reads: &mut HashMap<String, ReadInfo>,
    seen: &mut HashSet<(Expr, Option<u32>)>,
) {
    if !seen.insert((e.clone(), ctx)) {
        return;
    }
    match &e.kind {
        ExprKind::Const { .. } => {}
        ExprKind::Register { name } => {
            let r = reads.entry(name.clone()).or_default();
            match ctx {
                Some(w) => r.max_trunc = r.max_trunc.max(w),
                None => r.full = true,
            }
        }
        _ => {
            if let Some(inner) = as_trunc(e) {
                if matches!(inner.kind, ExprKind::Register { .. }) {
                    scan(inner, Some(e.width.bits()), reads, seen);
                    return;
                }
            }
            let mut kids: Vec<&Expr> = Vec::new();
            match &e.kind {
                ExprKind::Unary { value, .. }
                | ExprKind::Extract { value, .. }
                | ExprKind::Resize { value, .. } => kids.push(value),
                ExprKind::Binary { left, right, .. } => {
                    kids.push(left);
                    kids.push(right);
                }
                ExprKind::Concat { high, low } => {
                    kids.push(high);
                    kids.push(low);
                }
                ExprKind::Load { address } => kids.push(address),
                ExprKind::Intrinsic { arguments, .. } => kids.extend(arguments.iter()),
                ExprKind::Const { .. } | ExprKind::Register { .. } => {}
            }
            for k in kids {
                scan(k, None, reads, seen);
            }
        }
    }
}

fn bw(bits: u32) -> BitWidth {
    BitWidth::from_bits(bits).expect("width")
}

fn round_up(bits: u32) -> u32 {
    match bits {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        _ => 64,
    }
}

/// Returns an expression equal to the low `min(k, e.width)` bits of `e`,
/// simplified under that demand (bits above are never looked at).
pub fn narrow_expr(e: &Expr, k: u32) -> Expr {
    let mut memo: HashMap<(Expr, u32), Expr> = HashMap::new();
    ne(e, k, &mut memo)
}

fn zext_to(t: BitWidth, x: Expr) -> Expr {
    if x.width == t {
        x
    } else {
        Expr::resize(ResizeOp::ZeroExtend, t, x.clone()).unwrap_or(x)
    }
}

fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::binary(op, l.clone(), r).unwrap_or(l)
}

fn ne(e: &Expr, k: u32, memo: &mut HashMap<(Expr, u32), Expr>) -> Expr {
    if let Some(r) = memo.get(&(e.clone(), k)) {
        return r.clone();
    }
    let out = ne_inner(e, k, memo);
    memo.insert((e.clone(), k), out.clone());
    out
}

fn generic(e: &Expr, t: BitWidth, memo: &mut HashMap<(Expr, u32), Expr>) -> Expr {
    let e = &peel_shift_count(e);
    let kids = crate::xu::map_children(e, &mut |c| ne(c, c.width.bits(), memo));
    trunc_to(t, &kids)
}

fn peel_shift_count(e: &Expr) -> Expr {
    if let ExprKind::Binary { op, left, right } = &e.kind
        && matches!(
            op,
            BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sar | BinaryOp::Rol | BinaryOp::Ror
        )
        && let Some(p) =
            crate::xu::peel_count(right, e.width, matches!(op, BinaryOp::Rol | BinaryOp::Ror))
        && p != **right
        && let Ok(n) = Expr::binary(*op, (**left).clone(), p)
    {
        return n;
    }
    e.clone()
}

fn ne_inner(e: &Expr, k: u32, memo: &mut HashMap<(Expr, u32), Expr>) -> Expr {
    let t = bw(k.min(e.width.bits()));
    match &e.kind {
        ExprKind::Const { value } => Expr::constant(t, *value),
        ExprKind::Register { .. } => trunc_to(t, e),
        ExprKind::Unary { op, value } => Expr::unary(*op, ne(value, t.bits(), memo)),
        ExprKind::Binary { op, left, right } => match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Xor | BinaryOp::Or => {
                bin(*op, ne(left, t.bits(), memo), ne(right, t.bits(), memo))
            }
            BinaryOp::And => {
                let (x, c) = match (&left.kind, &right.kind) {
                    (_, ExprKind::Const { value }) => (left, Some(*value)),
                    (ExprKind::Const { value }, _) => (right, Some(*value)),
                    _ => (left, None),
                };
                if let Some(c) = c {
                    let ct = t.truncate(c);
                    if ct == 0 {
                        return Expr::constant(t, 0);
                    }
                    if ct == t.mask() {
                        return ne(x, t.bits(), memo);
                    }
                    let dmd = round_up(64 - ct.leading_zeros()).min(t.bits());
                    let inner = ne(x, dmd, memo);
                    let masked = bin(
                        BinaryOp::And,
                        inner.clone(),
                        Expr::constant(inner.width, ct),
                    );
                    return zext_to(t, masked);
                }
                bin(
                    BinaryOp::And,
                    ne(left, t.bits(), memo),
                    ne(right, t.bits(), memo),
                )
            }
            BinaryOp::Shl => {
                if let ExprKind::Const { value } = right.kind {
                    let mask = if e.width == BitWidth::W64 { 63 } else { 31 };
                    let cm = value & mask;
                    if cm >= u64::from(t.bits()) {
                        return Expr::constant(t, 0);
                    }
                    let dmd = round_up(t.bits() - u32::try_from(cm).unwrap_or(0));
                    let inner = zext_to(t, ne(left, dmd, memo));
                    return bin(BinaryOp::Shl, inner, Expr::constant(t, cm));
                }
                generic(e, t, memo)
            }
            BinaryOp::Shr => {
                if let ExprKind::Const { value } = right.kind {
                    let mask = if e.width == BitWidth::W64 { 63 } else { 31 };
                    let cm = value & mask;
                    let need = u32::try_from(cm).unwrap_or(0) + t.bits();
                    if need <= e.width.bits() {
                        let m = bw(round_up(need));
                        if m.bits() < e.width.bits() {
                            let inner = ne(left, m.bits(), memo);
                            let shifted = bin(BinaryOp::Shr, inner, Expr::constant(m, cm));
                            return trunc_to(t, &shifted);
                        }
                    }
                }
                generic(e, t, memo)
            }
            _ => generic(e, t, memo),
        },
        ExprKind::Resize {
            op: ResizeOp::Truncate,
            value,
        } => ne(value, t.bits(), memo),
        ExprKind::Extract { value, lsb: 0 } => ne(value, t.bits(), memo),
        ExprKind::Resize {
            op: ResizeOp::ZeroExtend,
            value,
        } => {
            if t.bits() <= value.width.bits() {
                ne(value, t.bits(), memo)
            } else {
                zext_to(t, ne(value, value.width.bits(), memo))
            }
        }
        _ => generic(e, t, memo),
    }
}

/// Shrinks 64-bit register variables to their natural width via demanded-bits
/// narrowing. A variable of width `w` is sound when every read looks only at its
/// low `w` bits after each use is narrowed (A), or when every definition is a
/// zero-extension from `w` bits and it has no entry value (B).
pub fn narrow(func: &mut Func, live_in: &BTreeSet<String>) -> BTreeMap<String, BitWidth> {
    let mut vars: BTreeSet<String> = live_in.clone();
    for b in func.blocks.values() {
        vars.extend(b.assigns.iter().map(|(v, _)| v.clone()));
    }
    let mut widths: BTreeMap<String, BitWidth> = vars.iter().map(|v| (v.clone(), bw(8))).collect();
    let mut full_vars: BTreeSet<String> = BTreeSet::new();
    let narrowed_func = |widths: &BTreeMap<String, BitWidth>, func: &Func| -> Func {
        let mut f = func.clone();
        let nar = |e: &Expr| cleanup(&narrow_expr(e, e.width.bits()));
        for b in f.blocks.values_mut() {
            for (v, d) in &mut b.assigns {
                let w = widths.get(v).map_or(64, |w| w.bits());
                *d = cleanup(&narrow_expr(d, w));
            }
            for_each_expr_mut_nonassign(b, &nar);
        }
        f
    };
    for _ in 0..16 {
        let f = narrowed_func(&widths, func);
        let mut reads: HashMap<String, ReadInfo> = HashMap::new();
        let mut seen = HashSet::new();
        for b in f.blocks.values() {
            for (_, d) in &b.assigns {
                scan(d, None, &mut reads, &mut seen);
            }
            for s in &b.stores {
                scan(&s.address, None, &mut reads, &mut seen);
                scan(&s.value, None, &mut reads, &mut seen);
            }
            match &b.term {
                Term::Goto(_) => {}
                Term::Branch { cond, .. } => cond
                    .exprs()
                    .into_iter()
                    .for_each(|e| scan(e, None, &mut reads, &mut seen)),
                Term::Return(v) => v
                    .iter()
                    .for_each(|(_, e)| scan(e, None, &mut reads, &mut seen)),
            }
        }
        let mut changed = false;
        full_vars.clear();
        for v in &vars {
            let cur = widths[v];
            let new = match reads.get(v) {
                Some(r) if !r.full => bw(r.max_trunc.max(8)),
                Some(_) => {
                    full_vars.insert(v.clone());
                    bw(64)
                }
                None => bw(8),
            };
            if new.bits() > cur.bits() {
                widths.insert(v.clone(), new);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // rule B for variables still read in full
    let nf = narrowed_func(&widths, func);
    for v in &full_vars {
        if live_in.contains(v) {
            continue;
        }
        let mut wmax = 0;
        let mut ok = true;
        for b in func.blocks.values() {
            for (u, d) in &b.assigns {
                if u != v {
                    continue;
                }
                match &cleanup(d).kind {
                    ExprKind::Resize {
                        op: ResizeOp::ZeroExtend,
                        value,
                    } => {
                        wmax = wmax.max(value.width.bits());
                    }
                    ExprKind::Const { value } => {
                        wmax = wmax.max(round_up(64 - value.leading_zeros()));
                    }
                    _ => ok = false,
                }
            }
        }
        if ok && wmax > 0 && wmax < 64 {
            widths.insert(v.clone(), bw(wmax));
        }
    }
    let _ = nf;
    // final rewrite: narrowed expressions, then retarget register reads
    let mut f = narrowed_func(&widths, func);
    let wmap = widths.clone();
    let fix = move |e: &Expr| -> Expr {
        let out = rewrite(e, &mut |n| {
            if let Some(inner) = as_trunc(n)
                && let ExprKind::Register { name } = &inner.kind
                && let Some(w) = wmap.get(name)
                && w.bits() < inner.width.bits()
            {
                let r = Expr::register(*w, name.clone());
                return Some(trunc_to(n.width, &r));
            }
            if let ExprKind::Register { name } = &n.kind
                && let Some(w) = wmap.get(name)
                && w.bits() < n.width.bits()
            {
                let r = Expr::register(*w, name.clone());
                return Some(
                    Expr::resize(ResizeOp::ZeroExtend, n.width, r).unwrap_or_else(|_| n.clone()),
                );
            }
            None
        });
        cleanup(&crate::xu::mba_fold(&cleanup(&out)))
    };
    for b in f.blocks.values_mut() {
        for (v, d) in &mut b.assigns {
            let nd = fix(d);
            let w = widths[v];
            *d = if nd.width.bits() > w.bits() {
                cleanup(&trunc_to(w, &nd))
            } else {
                nd
            };
        }
        for_each_expr_mut_nonassign(b, &fix);
    }
    *func = f;
    widths
}

fn for_each_expr_mut_nonassign(b: &mut Block, f: &dyn Fn(&Expr) -> Expr) {
    for s in &mut b.stores {
        s.address = f(&s.address);
        s.value = f(&s.value);
    }
    match &mut b.term {
        Term::Goto(_) => {}
        Term::Branch { cond, .. } => match cond {
            Cond::Cmp { a, b, .. } => {
                *a = f(a);
                *b = f(b);
            }
            Cond::Opaque { args, .. } => args.iter_mut().for_each(|e| *e = f(e)),
        },
        Term::Return(v) => v.iter_mut().for_each(|(_, e)| *e = f(e)),
    }
}

// ---------------------------------------------------------------- sequentialize

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign(String, Expr),
    Store(Store),
    If {
        cond: Cond,
        then: Vec<Stmt>,
        els: Vec<Stmt>,
    },
    Loop(Vec<Stmt>),
    While {
        cond: Cond,
        body: Vec<Stmt>,
    },
    DoWhile {
        body: Vec<Stmt>,
        cond: Cond,
    },
    Break,
    Continue,
    Return(Vec<(String, Expr)>),
    Label(NodeId),
    Goto(NodeId),
    IfGoto {
        cond: Cond,
        target: NodeId,
    },
    Comment(String),
}

#[derive(Clone, Debug)]
pub struct LBlock {
    pub id: NodeId,
    pub stmts: Vec<Stmt>,
    pub term: Term,
}

const NEW: &str = "@new";

fn new_ref(v: &str, w: BitWidth) -> Expr {
    Expr::register(w, format!("{v}{NEW}"))
}

fn subst_names(e: &Expr, map: &HashMap<String, Expr>) -> Expr {
    if map.is_empty() {
        return e.clone();
    }
    rewrite(e, &mut |n| match &n.kind {
        ExprKind::Register { name } => map.get(name).cloned(),
        _ => None,
    })
}

fn strip_new(e: &Expr) -> Expr {
    rewrite(e, &mut |n| match &n.kind {
        ExprKind::Register { name } => name
            .strip_suffix(NEW)
            .map(|b| Expr::register(n.width, b.to_owned())),
        _ => None,
    })
}

fn flatten_ac(e: &Expr, op: BinaryOp, out: &mut Vec<Expr>) {
    if let ExprKind::Binary { op: o, left, right } = &e.kind
        && *o == op
    {
        flatten_ac(left, op, out);
        flatten_ac(right, op, out);
    } else {
        out.push(e.clone());
    }
}

/// Replaces subtrees equal to another assignment's value by a reference to that
/// variable's new value; for associative-commutative chains also when the other
/// value's operands are a sub-multiset of the chain's.
fn cse(
    e: &Expr,
    own: Option<&str>,
    table: &HashMap<Expr, String>,
    defs: &[(String, Expr)],
    var_w: &HashMap<String, BitWidth>,
) -> Expr {
    rewrite(e, &mut |n| {
        if is_leaf(n) {
            return None;
        }
        if let Some(v) = table.get(n) {
            if Some(v.as_str()) == own {
                return None;
            }
            return Some(new_ref(v, var_w[v]));
        }
        let ExprKind::Binary { op, .. } = &n.kind else {
            return None;
        };
        if !matches!(
            op,
            BinaryOp::Add | BinaryOp::Xor | BinaryOp::And | BinaryOp::Or | BinaryOp::Mul
        ) {
            return None;
        }
        let mut ln = Vec::new();
        flatten_ac(n, *op, &mut ln);
        let mut best: Option<(usize, &str, Vec<Expr>)> = None;
        for (v, d) in defs {
            if Some(v.as_str()) == own || d.width != n.width {
                continue;
            }
            if !matches!(&d.kind, ExprKind::Binary { op: o, .. } if o == op) {
                continue;
            }
            let mut li = Vec::new();
            flatten_ac(d, *op, &mut li);
            if li.len() < 2 || li.len() >= ln.len() {
                continue;
            }
            let mut rest = ln.clone();
            let mut ok = true;
            for x in &li {
                match rest.iter().position(|r| r == x) {
                    Some(p) => {
                        rest.remove(p);
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && best.as_ref().is_none_or(|(l, _, _)| li.len() > *l) {
                best = Some((li.len(), v.as_str(), rest));
            }
        }
        let (_, v, rest) = best?;
        let mut acc = new_ref(v, var_w[v]);
        for r in rest {
            let r = cse(&r, own, table, defs, var_w);
            acc = Expr::binary(*op, acc.clone(), r).unwrap_or(acc);
        }
        Some(acc)
    })
}

/// Turns a block's parallel assignments (all reads see block-entry values) into
/// an ordered statement list. Subtrees equal to another assignment's value are
/// replaced by that variable; entry values overwritten before a late read are
/// saved in `<v>_prev` temporaries.
pub fn sequentialize(b: &Block) -> Result<LBlock, String> {
    let assigns: Vec<(String, Expr)> = b.assigns.clone();
    // table: expr -> first variable that holds it (non-leaf only)
    let mut table: HashMap<Expr, String> = HashMap::new();
    for (v, d) in &assigns {
        if !is_leaf(d) {
            table.entry(d.clone()).or_insert_with(|| v.clone());
        }
    }
    let var_w: HashMap<String, BitWidth> =
        assigns.iter().map(|(v, d)| (v.clone(), d.width)).collect();
    let replace = |e: &Expr, own_root_of: Option<&str>| -> Expr {
        cse(e, own_root_of, &table, &assigns, &var_w)
    };
    let mut rhs: Vec<(String, Expr)> = assigns
        .iter()
        .map(|(v, d)| (v.clone(), replace(d, Some(v))))
        .collect();
    // equal definitions: later copies the earlier (handled by replace: root maps to first var)
    let term = match &b.term {
        Term::Goto(t) => Term::Goto(*t),
        Term::Branch { cond, then, els } => Term::Branch {
            cond: cond.map_exprs(&mut |e| replace(e, None)),
            then: *then,
            els: *els,
        },
        Term::Return(v) => Term::Return(
            v.iter()
                .map(|(n, e)| (n.clone(), replace(e, None)))
                .collect(),
        ),
    };
    let mut tails: Vec<Expr> = Vec::new();
    match &term {
        Term::Branch { cond, .. } => tails.extend(cond.exprs().into_iter().cloned()),
        Term::Return(v) => tails.extend(v.iter().map(|(_, e)| e.clone())),
        Term::Goto(_) => {}
    }
    let deps_new = |e: &Expr| -> BTreeSet<String> {
        e.dependencies()
            .into_iter()
            .filter_map(|d| d.strip_suffix(NEW).map(str::to_owned))
            .collect()
    };
    let assigned: BTreeSet<String> = rhs.iter().map(|(v, _)| v.clone()).collect();
    let mut stmts: Vec<Stmt> = b.stores.iter().cloned().map(Stmt::Store).collect();
    let mut remaining: Vec<usize> = (0..rhs.len()).collect();
    let mut emitted: BTreeSet<String> = BTreeSet::new();
    let mut tail_map: HashMap<String, Expr> = HashMap::new();
    let assign_maps: HashMap<usize, HashMap<String, Expr>> = HashMap::new();
    while !remaining.is_empty() {
        // candidates whose hard deps (new-refs) are all emitted
        let ready: Vec<usize> = remaining
            .iter()
            .copied()
            .filter(|&j| {
                deps_new(&rhs[j].1)
                    .iter()
                    .all(|u| emitted.contains(u) || *u == rhs[j].0)
            })
            .collect();
        if ready.is_empty() {
            return Err(format!("block {:#x}: cyclic new-value dependencies", b.id));
        }
        let pending_readers = |j: usize| -> usize {
            let v = &rhs[j].0;
            remaining
                .iter()
                .filter(|&&k| k != j && rhs[k].1.dependencies().contains(v))
                .count()
        };
        // j reaches itself through "reads the entry value of" edges among the remaining
        let on_cycle = |j: usize| -> bool {
            let mut seen: BTreeSet<usize> = BTreeSet::new();
            let mut st: Vec<usize> = vec![j];
            while let Some(x) = st.pop() {
                // x must precede every remaining k whose variable x reads
                for &k in &remaining {
                    if k != x || k == j {
                        let kv = &rhs[k].0;
                        if k != x && rhs[x].1.dependencies().contains(kv) {
                            if k == j {
                                return true;
                            }
                            if seen.insert(k) {
                                st.push(k);
                            }
                        }
                    }
                }
            }
            false
        };
        let pick = if let Some(&j) = ready.iter().find(|&&j| pending_readers(j) == 0) {
            j
        } else if let Some(&j) = ready
            .iter()
            .filter(|&&j| on_cycle(j))
            .min_by_key(|&&j| pending_readers(j))
        {
            j
        } else {
            *ready
                .iter()
                .min_by_key(|&&j| pending_readers(j))
                .expect("ready")
        };
        let v = rhs[pick].0.clone();
        let readers: Vec<usize> = remaining
            .iter()
            .copied()
            .filter(|&k| k != pick && rhs[k].1.dependencies().contains(&v))
            .collect();
        let tail_reads = tails.iter().any(|t| t.dependencies().contains(&v));
        if !readers.is_empty() || tail_reads {
            let w = var_w[&v];
            let temp = format!("{v}_prev");
            let tr = Expr::register(w, temp.clone());
            // save the entry value only if some later reader still needs it
            let mut m = HashMap::new();
            m.insert(v.clone(), tr);
            stmts.push(Stmt::Assign(temp, Expr::register(w, v.clone())));
            for k in readers {
                rhs[k].1 = subst_names(&rhs[k].1, &m);
            }
            tail_map.insert(v.clone(), m[&v].clone());
            let _ = &assign_maps;
        }
        stmts.push(Stmt::Assign(v.clone(), strip_new(&rhs[pick].1)));
        emitted.insert(v);
        remaining.retain(|&k| k != pick);
        let _ = &assigned;
    }
    let fix_tail = |e: &Expr| strip_new(&subst_names(e, &tail_map));
    let term = match term {
        Term::Goto(t) => Term::Goto(t),
        Term::Branch { cond, then, els } => Term::Branch {
            cond: cond.map_exprs(&mut |e| fix_tail(e)),
            then,
            els,
        },
        Term::Return(v) => Term::Return(v.into_iter().map(|(n, e)| (n, fix_tail(&e))).collect()),
    };
    Ok(LBlock {
        id: b.id,
        stmts,
        term,
    })
}

#[cfg(test)]
mod dce_side_effect_tests {
    use super::*;

    fn reg(n: &str) -> Expr {
        Expr::register(BitWidth::W64, n)
    }

    /// Regression: a call whose result is unused must NOT be dropped by the
    /// block-liveness DCE (it has side effects), and its argument registers must
    /// stay live-in. This is the bug that silently deleted every function call
    /// whose return value happened to be overwritten before use.
    #[test]
    fn dce_keeps_a_call_with_a_dead_result_and_its_args() {
        // block 0:  rax = sub_1234(rcx);  goto 1
        // block 1:  rax = 7;  return rax      (rax from the call is dead)
        let call = Expr::intrinsic(BitWidth::W64, "sub_1234", vec![reg("rcx")]);
        let b0 = Block {
            id: 0,
            assigns: vec![("rax".to_owned(), call)],
            stores: vec![],
            term: Term::Goto(1),
        };
        let b1 = Block {
            id: 1,
            assigns: vec![("rax".to_owned(), Expr::constant(BitWidth::W64, 7))],
            stores: vec![],
            term: Term::Return(vec![("rax".to_owned(), reg("rax"))]),
        };
        let mut f = Func {
            name: "t".to_owned(),
            entry: 0,
            blocks: [(0, b0), (1, b1)].into_iter().collect(),
            params: vec![],
            notes: vec![],
        };
        let live_in = dce(&mut f);
        let b0 = &f.blocks[&0];
        assert_eq!(b0.assigns.len(), 1, "the dead-result call must be kept");
        assert!(
            expr_has_side_effect(&b0.assigns[0].1),
            "kept assign is the call"
        );
        assert!(live_in.contains("rcx"), "the call's argument stays live-in");
    }

    fn clobber(r: &str) -> Expr {
        Expr::intrinsic(BitWidth::W64, format!("clobber_{r}"), vec![])
    }
    fn dowhile(body: Vec<Stmt>) -> Stmt {
        Stmt::DoWhile {
            body,
            cond: Cond::Cmp {
                op: crate::ir::Cmp::Ne,
                a: reg("rbp"),
                b: Expr::constant(BitWidth::W64, 0),
            },
        }
    }

    /// A pure `clobber_*` before a loop that OVERWRITES the register before reading
    /// it is dead and must be removed -- the upward-exposed-use liveness is what lets
    /// the old "loop reads everything" barrier stop keeping it alive.
    #[test]
    fn dse_drops_a_clobber_the_loop_overwrites_before_reading() {
        let mut stmts = vec![
            // r8 = clobber_r8();     <- dead: the loop writes r8 before reading it
            Stmt::Assign("r8".to_owned(), clobber("r8")),
            dowhile(vec![
                Stmt::Assign("r8".to_owned(), Expr::constant(BitWidth::W64, 1)),
                Stmt::Store(crate::ir::Store {
                    address: reg("rbp"),
                    value: reg("r8"),
                }),
            ]),
            Stmt::Return(vec![]),
        ];
        dead_store_elim(&mut stmts);
        assert!(
            !matches!(stmts.first(), Some(Stmt::Assign(t, _)) if t == "r8"),
            "dead pre-loop clobber must be removed"
        );
    }

    /// The mirror: a `clobber_*` the loop READS before writing is live and kept.
    #[test]
    fn dse_keeps_a_clobber_the_loop_reads_before_writing() {
        let mut stmts = vec![
            Stmt::Assign("r8".to_owned(), clobber("r8")),
            dowhile(vec![
                // reads r8 first, THEN redefines it -> r8 is upward-exposed -> live
                Stmt::Store(crate::ir::Store {
                    address: reg("rbp"),
                    value: reg("r8"),
                }),
                Stmt::Assign("r8".to_owned(), Expr::constant(BitWidth::W64, 1)),
            ]),
            Stmt::Return(vec![]),
        ];
        dead_store_elim(&mut stmts);
        assert!(
            matches!(stmts.first(), Some(Stmt::Assign(t, _)) if t == "r8"),
            "a clobber read on the loop's first iteration stays live"
        );
    }

    /// A genuinely dead pure assignment is still removed (no over-retention).
    #[test]
    fn dce_still_drops_a_dead_pure_assign() {
        let b0 = Block {
            id: 0,
            assigns: vec![("rbx".to_owned(), Expr::constant(BitWidth::W64, 9))],
            stores: vec![],
            term: Term::Return(vec![("rax".to_owned(), reg("rax"))]),
        };
        let mut f = Func {
            name: "t".to_owned(),
            entry: 0,
            blocks: [(0, b0)].into_iter().collect(),
            params: vec![],
            notes: vec![],
        };
        dce(&mut f);
        assert!(f.blocks[&0].assigns.is_empty(), "dead pure store removed");
    }
}
