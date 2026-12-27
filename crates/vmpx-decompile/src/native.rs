//! Frontend: a recovered native CFG (`vmpx-mutation` `NativeCfg`) -> [`Func`].
//!
//! Each GPR is a variable named after the register; flags are not carried across
//! blocks (a branch whose flags are not defined in its own block becomes an
//! honest opaque condition).

use std::collections::BTreeMap;

use vmpx_disasm::{Flag, FlagState, Gpr, Width};
use vmpx_mutation::cfg_recovery::{CallTarget, NativeBlock, NativeCfg, Terminator};
use vmpx_vm::{BinaryOp, BitWidth, Expr, ExprKind};

use crate::ir::{Block, Cmp, Cond, Func, NodeId, Store, Term};
use crate::xu::cleanup;

fn reg(g: Gpr) -> Expr {
    Expr::register(BitWidth::W64, g.name())
}

fn bw(w: Width) -> BitWidth {
    match w {
        Width::W8 => BitWidth::W8,
        Width::W16 => BitWidth::W16,
        Width::W32 => BitWidth::W32,
        Width::W64 => BitWidth::W64,
    }
}

fn intr<'a>(e: &'a Expr, name: &str) -> Option<&'a [Expr]> {
    match &e.kind {
        ExprKind::Intrinsic { name: n, arguments } if n == name => Some(arguments),
        _ => None,
    }
}

fn is_const(e: &Expr, v: u64) -> bool {
    matches!(e.kind, ExprKind::Const { value } if value == v)
}

fn sub_args(e: &Expr) -> Option<(&Expr, &Expr)> {
    match &e.kind {
        ExprKind::Binary {
            op: BinaryOp::Sub,
            left,
            right,
        } => Some((left, right)),
        _ => None,
    }
}

/// The taken-condition as a 0/1 expression, built from the available flag
/// expressions with the exact boolean combination the lifter's `condition` uses
/// (`not` = xor-1 on a 0/1 flag; `or`/`xor` bitwise). `None` iff a flag the
/// condition needs is absent. Used as `build_cond`'s sound fallback when a
/// pretty comparison can't be recovered.
fn flag_algebra(cc: &str, flags: &BTreeMap<Flag, Expr>) -> Option<Expr> {
    let one = Expr::constant(BitWidth::W8, 1);
    let g = |f: Flag| flags.get(&f).cloned();
    let not = |e: Expr| Expr::binary(BinaryOp::Xor, e, one.clone()).ok();
    let or = |a: Expr, b: Expr| Expr::binary(BinaryOp::Or, a, b).ok();
    let xor = |a: Expr, b: Expr| Expr::binary(BinaryOp::Xor, a, b).ok();
    match cc {
        "e" => g(Flag::Zf),
        "ne" => not(g(Flag::Zf)?),
        "b" | "c" | "nae" => g(Flag::Cf),
        "ae" | "nb" | "nc" => not(g(Flag::Cf)?),
        "be" | "na" => or(g(Flag::Cf)?, g(Flag::Zf)?),
        "a" | "nbe" => not(or(g(Flag::Cf)?, g(Flag::Zf)?)?),
        "s" => g(Flag::Sf),
        "ns" => not(g(Flag::Sf)?),
        "o" => g(Flag::Of),
        "no" => not(g(Flag::Of)?),
        "p" | "pe" => g(Flag::Pf),
        "np" | "po" => not(g(Flag::Pf)?),
        "l" | "nge" => xor(g(Flag::Sf)?, g(Flag::Of)?),
        "ge" | "nl" => not(xor(g(Flag::Sf)?, g(Flag::Of)?)?),
        "le" | "ng" => or(g(Flag::Zf)?, xor(g(Flag::Sf)?, g(Flag::Of)?)?),
        "g" | "nle" => not(or(g(Flag::Zf)?, xor(g(Flag::Sf)?, g(Flag::Of)?)?)?),
        _ => None,
    }
}

/// Builds the branch condition of `cc` from the flag expressions defined by the
/// block (all over block-entry values).
fn build_cond(cc: &str, flags: &BTreeMap<Flag, Expr>) -> Cond {
    // When a pretty comparison can't be recovered, fall back to the exact flag
    // algebra (the same boolean combination the lifter's `condition` builds)
    // as a truthy test `combo != 0`. Sound (the flag expressions are exact and
    // evaluator-supported) and far more readable than an opaque blob. Only a
    // genuinely-missing flag still yields opaque.
    let fallback = |why: &str| match flag_algebra(cc, flags) {
        Some(e) => Cond::Cmp {
            op: Cmp::Ne,
            a: e,
            b: Expr::constant(BitWidth::W8, 0),
        },
        None => Cond::Opaque {
            // Valid C identifier (prelude defines it); the reason is kept as a comment
            // by the emitter. An unresolved branch flag -> an honest opaque predicate.
            desc: format!("cc_{cc}_opaque /*{why}*/"),
            args: flags.values().cloned().collect(),
        },
    };
    let zf_r = flags
        .get(&Flag::Zf)
        .and_then(|e| intr(e, "zf"))
        .and_then(|a| a.first());
    let sf_r = flags
        .get(&Flag::Sf)
        .and_then(|e| intr(e, "sf"))
        .and_then(|a| a.first());
    let cf = flags.get(&Flag::Cf);
    let of = flags.get(&Flag::Of);
    let cf_sub = cf.and_then(|e| intr(e, "cf_sub"));
    let of_sub = of.and_then(|e| intr(e, "of_sub"));
    let zero = |e: &Expr| Expr::constant(e.width, 0);
    let cmp = |op: Cmp, a: &Expr, b: &Expr| Cond::Cmp {
        op,
        a: a.clone(),
        b: b.clone(),
    };
    // the (a, b) of a `cmp a, b` / `sub a, b` whose result is `r`
    let sub_pair = |r: &Expr| sub_args(r).map(|(a, b)| (a.clone(), b.clone()));
    let logic = cf.is_some_and(|e| is_const(e, 0)) && of.is_some_and(|e| is_const(e, 0));
    match cc {
        "e" | "ne" => {
            let Some(r) = zf_r else {
                return fallback("zf undefined");
            };
            let op = if cc == "e" { Cmp::Eq } else { Cmp::Ne };
            match sub_pair(r) {
                Some((a, b)) => cmp(op, &a, &b),
                None => cmp(op, r, &zero(r)),
            }
        }
        "b" | "ae" | "be" | "a" => {
            let (Some(args), Some(r)) = (cf_sub, zf_r) else {
                if logic {
                    return fallback("cf=0 after logic op");
                }
                return fallback("cf/zf not from one sub/cmp");
            };
            let (Some((a, b)), [ca, cb]) = (sub_pair(r), args) else {
                return fallback("zf not a sub result");
            };
            if &a != ca || &b != cb {
                return fallback("cf/zf operands differ");
            }
            let op = match cc {
                "b" => Cmp::Ult,
                "ae" => Cmp::Uge,
                "be" => Cmp::Ule,
                _ => Cmp::Ugt,
            };
            cmp(op, &a, &b)
        }
        "l" | "ge" | "le" | "g" => {
            let op_s = match cc {
                "l" => Cmp::Slt,
                "ge" => Cmp::Sge,
                "le" => Cmp::Sle,
                _ => Cmp::Sgt,
            };
            if logic {
                let Some(r) = sf_r else {
                    return fallback("sf undefined");
                };
                return cmp(op_s, r, &zero(r));
            }
            let (Some(args), Some(r), Some(sr)) = (of_sub, zf_r, sf_r) else {
                return fallback("of/sf/zf not from one sub/cmp");
            };
            let (Some((a, b)), [oa, ob]) = (sub_pair(r), args) else {
                return fallback("zf not a sub result");
            };
            if &a != oa || &b != ob || sr != r {
                return fallback("of/sf operands differ");
            }
            cmp(op_s, &a, &b)
        }
        "s" | "ns" => match sf_r {
            Some(r) => cmp(if cc == "s" { Cmp::Slt } else { Cmp::Sge }, r, &zero(r)),
            None => fallback("sf undefined"),
        },
        _ => fallback("unmodeled condition"),
    }
}

/// True for a dependency name that is a genuine function input: a GP register
/// entry value (`rax_in`…) or an XMM lane entry value (`xmm3_lo_in`/`xmm3_hi_in`).
/// A flag over only these is an exact condition on the arguments; a carried
/// flag-in (`cf_in`) or any other `_in` is not.
fn is_input_dep(d: &str) -> bool {
    let Some(stem) = d.strip_suffix("_in") else { return false };
    Gpr::ALL.iter().any(|g| g.name() == stem)
        || (stem.starts_with("xmm")
            && (stem.ends_with("_lo") || stem.ends_with("_hi"))
            && stem.trim_start_matches("xmm").trim_end_matches("_lo").trim_end_matches("_hi")
                .chars().all(|c| c.is_ascii_digit()))
}

/// Successor block ids of a terminator (for building the predecessor map).
fn succs(t: &Terminator) -> Vec<NodeId> {
    match t {
        Terminator::FallThrough(s) | Terminator::Jump(s) => vec![*s],
        Terminator::CondJump { taken, not_taken, .. } => vec![*taken, *not_taken],
        Terminator::Call { next, .. } => vec![*next],
        Terminator::Return | Terminator::TailCall { .. } | Terminator::Unsupported(_) => Vec::new(),
    }
}

/// Per-block local flag facts used by the cross-block flag propagation.
struct FlagFacts {
    /// Flags given a concrete value by the block (expr over block-entry regs).
    local: BTreeMap<Flag, Expr>,
    /// Flags the block explicitly clobbers (value not modeled).
    clobbered: std::collections::BTreeSet<Flag>,
    /// GP registers the block overwrites.
    written: std::collections::BTreeSet<String>,
    /// The block writes memory (stops a load-bearing flag from forwarding).
    has_store: bool,
    /// The block's data effect is unknown (no semantics): a barrier that kills all
    /// incoming flags and exports none.
    barrier: bool,
}

/// A flag expression `e` is forwardable across (or into) a block when it is a
/// pure function of block-entry GP registers that the block does not overwrite.
/// x86 flags are sticky, so under this guard the SAME register names denote the
/// SAME values at every point on the path, and `e` stays exact verbatim.
///
/// A load-bearing flag (`cmp [mem], reg` — the common split-compare shape) also
/// survives, but ONLY through a block that writes no memory: then the loaded
/// bytes are unchanged across the hop, so re-evaluating the load at the branch
/// gives the value the compare produced. A hop that stores could alias the load,
/// so it stops the carry (conservative, and re-validated by the roundtrip check).
fn flag_survives(
    e: &Expr,
    written: &std::collections::BTreeSet<String>,
    stable: &std::collections::BTreeSet<String>,
    has_store: bool,
) -> bool {
    if has_load(e) && has_store {
        return false;
    }
    let deps = e.dependencies();
    deps.iter().all(|d| stable.contains(d.as_str())) && deps.iter().all(|d| !written.contains(d))
}

/// Materialize each block's locally-set flags into dedicated, never-overwritten
/// variables (`__f_zf_<addr>` = the flag expression). x86 flags are sticky, but
/// the lifter models them as expressions over registers, so a flag dies the moment
/// its compare operands are overwritten -- which is why a `jcc` split off from its
/// `cmp` degrades to opaque. Capturing the value at the compare lets it survive
/// unchanged to the branch. Returns the per-block exported flags (over the new
/// variables), the assignments to emit, and the set of stable variable names.
/// Display-only in effect (a pure extra assignment), so the roundtrip still governs.
fn materialize_flags(
    cfg: &NativeCfg,
    env: &BTreeMap<String, Expr>,
) -> (
    BTreeMap<NodeId, BTreeMap<Flag, Expr>>,
    BTreeMap<NodeId, Vec<(String, Expr)>>,
    std::collections::BTreeSet<String>,
) {
    let mut mat_flags: BTreeMap<NodeId, BTreeMap<Flag, Expr>> = BTreeMap::new();
    let mut mat_assigns: BTreeMap<NodeId, Vec<(String, Expr)>> = BTreeMap::new();
    let mut stable = std::collections::BTreeSet::new();
    for (addr, nb) in &cfg.blocks {
        let Some(sem) = nb.semantics.as_ref() else {
            continue;
        };
        let mut flags = BTreeMap::new();
        let mut assigns = Vec::new();
        for (fl, st) in &sem.flags {
            if let FlagState::Value(e) = st
                && let Ok(s) = e.substitute(env).map(|x| cleanup(&x))
                // only a flag that is a pure function of genuine inputs can be
                // materialized soundly; a carried flag-in is left to clobber.
                && s.dependencies().iter().all(|d| !d.ends_with("_in") || is_input_dep(d))
            {
                let var = format!("__f_{}_{addr:x}", fl.name());
                assigns.push((var.clone(), s));
                flags.insert(*fl, Expr::register(BitWidth::W8, var.clone()));
                stable.insert(var);
            }
        }
        if !flags.is_empty() {
            mat_flags.insert(*addr, flags);
            mat_assigns.insert(*addr, assigns);
        }
    }
    (mat_flags, mat_assigns, stable)
}

/// Cross-block flag propagation. Returns, per block, the flag expressions that
/// are valid AT THAT BLOCK'S BRANCH but defined in (a chain of) predecessors —
/// the common VMProtect shape `cmp a,b` / `jmp` / `jcc` where the compare and
/// the conditional jump are split across blocks by mutation. The caller overlays
/// the block's own local flags on top. Every forwarded flag is re-validated by
/// the differential roundtrip check, so an unsound carry cannot pass silently.
fn propagate_flags(
    cfg: &NativeCfg,
    mat_flags: &BTreeMap<NodeId, BTreeMap<Flag, Expr>>,
    stable: &std::collections::BTreeSet<String>,
) -> BTreeMap<NodeId, BTreeMap<Flag, Expr>> {
    // Names that keep the same value along any hop: the GP register entry values
    // plus the materialized flag variables (which nothing ever overwrites).
    let mut stable_names: std::collections::BTreeSet<String> =
        Gpr::ALL.iter().map(|g| (*g).name().to_owned()).collect();
    stable_names.extend(stable.iter().cloned());
    let mut facts: BTreeMap<NodeId, FlagFacts> = BTreeMap::new();
    for (addr, nb) in &cfg.blocks {
        let f = if let Some(sem) = nb.semantics.as_ref() {
            // Exported flags are the materialized variables (survive everything).
            let local = mat_flags.get(addr).cloned().unwrap_or_default();
            let mut clobbered = std::collections::BTreeSet::new();
            for (fl, st) in &sem.flags {
                match st {
                    // A flag the block set but could not materialize (a carried
                    // flag-in) clobbers any incoming value rather than forwarding it.
                    FlagState::Value(_) if !local.contains_key(fl) => {
                        clobbered.insert(*fl);
                    }
                    FlagState::Clobbered => drop(clobbered.insert(*fl)),
                    FlagState::Value(_) => {}
                }
            }
            let written = sem.written.iter().map(|g| g.name().to_owned()).collect();
            FlagFacts { local, clobbered, written, has_store: !sem.writes.is_empty(), barrier: false }
        } else {
            FlagFacts {
                local: BTreeMap::new(),
                clobbered: std::collections::BTreeSet::new(),
                written: std::collections::BTreeSet::new(),
                has_store: true,
                barrier: true,
            }
        };
        facts.insert(*addr, f);
    }
    let mut preds: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for (addr, nb) in &cfg.blocks {
        for s in succs(&nb.terminator) {
            preds.entry(s).or_default().push(*addr);
        }
    }
    // Forward dataflow: out(B) = (incoming agreed at B, surviving B) + local; a
    // flag survives a hop only under `flag_survives`. in(B) = the flags all
    // predecessors agree on.
    let mut out: BTreeMap<NodeId, BTreeMap<Flag, Expr>> = cfg.blocks.keys().map(|k| (*k, BTreeMap::new())).collect();
    let mut incoming: BTreeMap<NodeId, BTreeMap<Flag, Expr>> = cfg.blocks.keys().map(|k| (*k, BTreeMap::new())).collect();
    let agree_in = |out: &BTreeMap<NodeId, BTreeMap<Flag, Expr>>, addr: &NodeId| -> BTreeMap<Flag, Expr> {
        let ps = preds.get(addr).map(Vec::as_slice).unwrap_or(&[]);
        let mut m: BTreeMap<Flag, Expr> = BTreeMap::new();
        if let Some(first) = ps.first().and_then(|p| out.get(p)) {
            'flag: for (fl, e) in first {
                for p in &ps[1..] {
                    match out.get(p).and_then(|o| o.get(fl)) {
                        Some(e2) if e2 == e => {}
                        _ => continue 'flag,
                    }
                }
                m.insert(*fl, e.clone());
            }
        }
        m
    };
    for _ in 0..cfg.blocks.len() + 4 {
        let mut changed = false;
        let new_in: BTreeMap<NodeId, BTreeMap<Flag, Expr>> =
            cfg.blocks.keys().map(|a| (*a, agree_in(&out, a))).collect();
        for addr in cfg.blocks.keys() {
            let ff = &facts[addr];
            let mut o: BTreeMap<Flag, Expr> = BTreeMap::new();
            if !ff.barrier {
                for (fl, e) in &new_in[addr] {
                    if !ff.clobbered.contains(fl)
                        && !ff.local.contains_key(fl)
                        && flag_survives(e, &ff.written, &stable_names, ff.has_store)
                    {
                        o.insert(*fl, e.clone());
                    }
                }
                for (fl, e) in &ff.local {
                    if flag_survives(e, &ff.written, &stable_names, ff.has_store) {
                        o.insert(*fl, e.clone());
                    }
                }
            }
            if out.get(addr) != Some(&o) {
                changed = true;
            }
            out.insert(*addr, o);
        }
        if new_in != incoming {
            changed = true;
        }
        incoming = new_in;
        if !changed {
            break;
        }
    }
    let mut result: BTreeMap<NodeId, BTreeMap<Flag, Expr>> = BTreeMap::new();
    for addr in cfg.blocks.keys() {
        let ff = &facts[addr];
        let m: BTreeMap<Flag, Expr> = incoming[addr]
            .iter()
            .filter(|(fl, e)| {
                !ff.clobbered.contains(fl)
                    && !ff.local.contains_key(fl)
                    && flag_survives(e, &ff.written, &stable_names, ff.has_store)
            })
            .map(|(fl, e)| (*fl, e.clone()))
            .collect();
        result.insert(*addr, m);
    }
    result
}

/// The flags a condition code reads.
fn cc_flags(cc: &str) -> &'static [Flag] {
    match cc {
        "e" | "ne" => &[Flag::Zf],
        "b" | "c" | "nae" | "ae" | "nb" | "nc" => &[Flag::Cf],
        "be" | "na" | "a" | "nbe" => &[Flag::Cf, Flag::Zf],
        "s" | "ns" => &[Flag::Sf],
        "o" | "no" => &[Flag::Of],
        "p" | "pe" | "np" | "po" => &[Flag::Pf],
        "l" | "nge" | "ge" | "nl" => &[Flag::Sf, Flag::Of],
        "le" | "ng" | "g" | "nle" => &[Flag::Zf, Flag::Sf, Flag::Of],
        _ => &[],
    }
}

/// True if `b` defines every flag `cc` needs in its OWN semantics, so its branch
/// condition does not depend on a predecessor's flags.
fn branch_self_contained(b: &NativeBlock, cc: &str) -> bool {
    let needed = cc_flags(cc);
    if needed.is_empty() {
        return true;
    }
    match &b.semantics {
        Some(sem) => needed
            .iter()
            .all(|f| matches!(sem.flags.get(f), Some(FlagState::Value(_)))),
        None => false,
    }
}

fn retarget(term: &mut Terminator, from: u64, to: u64) {
    match term {
        Terminator::FallThrough(t) | Terminator::Jump(t) => {
            if *t == from {
                *t = to;
            }
        }
        Terminator::CondJump {
            taken, not_taken, ..
        } => {
            if *taken == from {
                *taken = to;
            }
            if *not_taken == from {
                *not_taken = to;
            }
        }
        Terminator::Call { next, .. } => {
            if *next == from {
                *next = to;
            }
        }
        Terminator::Return | Terminator::TailCall { .. } | Terminator::Unsupported(_) => {}
    }
}

/// VMProtect shares one `jcc` block between paths whose deciding flag comes from
/// different predecessor compares; the dataflow then cannot agree on a single flag
/// value at the block, and the condition degrades to an opaque predicate. Clone
/// such a shared, non-self-contained branch block once per predecessor so each
/// copy has a single, unambiguous flag source. The clones are byte-identical and
/// branch to the same successors, so this only RECOVERS conditions -- it never
/// changes behaviour (and the roundtrip check still governs).
fn split_shared_flag_branches(cfg: &NativeCfg) -> Option<NativeCfg> {
    let original = cfg.blocks.len();
    if original > 2048 {
        return None; // skip pathological functions; keep the blow-up bounded
    }
    let mut preds: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (a, b) in &cfg.blocks {
        for s in succs(&b.terminator) {
            preds.entry(s).or_default().push(*a);
        }
    }
    let candidates: Vec<u64> = cfg
        .blocks
        .iter()
        .filter(|(addr, b)| {
            matches!(&b.terminator, Terminator::CondJump { cc, .. } if !branch_self_contained(b, cc))
                && preds.get(*addr).is_some_and(|p| {
                    let mut u = p.clone();
                    u.sort_unstable();
                    u.dedup();
                    u.len() > 1
                })
        })
        .map(|(a, _)| *a)
        .collect();
    if candidates.is_empty() {
        return None; // nothing to split -- avoid cloning the whole CFG
    }
    let mut cfg = cfg.clone();
    let mut synth: u64 = 0xFFF0_0000_0000_0000;
    let mut added = 0usize;
    let cap = original + 256;
    for b_addr in candidates {
        let mut ps = preds.get(&b_addr).cloned().unwrap_or_default();
        ps.sort_unstable();
        ps.dedup();
        // Keep the block for the first predecessor; clone it for each other one.
        for p in ps.into_iter().skip(1) {
            if added >= cap {
                return Some(cfg);
            }
            let copy = cfg.blocks[&b_addr].clone();
            let new_addr = synth;
            synth += 1;
            if let Some(pb) = cfg.blocks.get_mut(&p) {
                retarget(&mut pb.terminator, b_addr, new_addr);
            }
            cfg.blocks.insert(new_addr, copy);
            added += 1;
        }
    }
    Some(cfg)
}

/// Strongly-connected components of the CFG (iterative Tarjan), each as the list
/// of block addresses it contains. Single-node components without a self-edge are
/// included too (they are trivial and ignored by the caller).
fn sccs(cfg: &NativeCfg) -> Vec<Vec<u64>> {
    let nodes: Vec<u64> = cfg.blocks.keys().copied().collect();
    let idx_of: std::collections::HashMap<u64, usize> =
        nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let adj: Vec<Vec<usize>> = nodes
        .iter()
        .map(|&n| {
            succs(&cfg.blocks[&n].terminator)
                .into_iter()
                .filter_map(|s| idx_of.get(&s).copied())
                .collect()
        })
        .collect();
    let n = nodes.len();
    let (mut index, mut lowlink) = (vec![usize::MAX; n], vec![0usize; n]);
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 0usize;
    let mut out: Vec<Vec<u64>> = Vec::new();
    for start in 0..n {
        if index[start] != usize::MAX {
            continue;
        }
        let mut call: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some(&(v, ci)) = call.last() {
            if ci == 0 {
                index[v] = next;
                lowlink[v] = next;
                next += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if ci < adj[v].len() {
                let w = adj[v][ci];
                call.last_mut().unwrap().1 += 1;
                if index[w] == usize::MAX {
                    call.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w]);
                }
            } else {
                if lowlink[v] == index[v] {
                    let mut comp = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        comp.push(nodes[w]);
                        if w == v {
                            break;
                        }
                    }
                    out.push(comp);
                }
                call.pop();
                if let Some(&(p, _)) = call.last() {
                    lowlink[p] = lowlink[p].min(lowlink[v]);
                }
            }
        }
    }
    out
}

/// The entry nodes of an SCC: members reached from outside the component (or the
/// function entry). A reducible loop has exactly one; more than one is irreducible.
fn scc_entries(cfg: &NativeCfg, scc: &std::collections::BTreeSet<u64>) -> Vec<u64> {
    let mut entries = Vec::new();
    for (a, b) in &cfg.blocks {
        if scc.contains(a) {
            continue;
        }
        for s in succs(&b.terminator) {
            if scc.contains(&s) && !entries.contains(&s) {
                entries.push(s);
            }
        }
    }
    if scc.contains(&cfg.entry) && !entries.contains(&cfg.entry) {
        entries.push(cfg.entry);
    }
    entries
}

/// Make the CFG reducible by duplicating multi-entry loops: a strongly-connected
/// region entered at more than one node is cloned so each external entry leads into
/// its own single-entry copy. This lets the structurer emit a goto-free body (and
/// the cleanup passes then run on it) instead of the whole-function flat fallback.
/// Returns `None` when already reducible (no clone), and stops within a size budget.
fn make_reducible(cfg: &NativeCfg) -> Option<NativeCfg> {
    let has_irreducible = sccs(cfg).iter().any(|c| {
        c.len() > 1 && {
            let set: std::collections::BTreeSet<u64> = c.iter().copied().collect();
            scc_entries(cfg, &set).len() > 1
        }
    });
    if !has_irreducible {
        return None;
    }
    let mut cfg = cfg.clone();
    let mut synth: u64 = 0xFFE0_0000_0000_0000;
    let mut budget = cfg.blocks.len() * 4 + 64;
    for _ in 0..64 {
        let irr = sccs(&cfg).into_iter().find_map(|c| {
            if c.len() <= 1 {
                return None;
            }
            let set: std::collections::BTreeSet<u64> = c.iter().copied().collect();
            let entries = scc_entries(&cfg, &set);
            (entries.len() > 1).then_some((set, entries))
        });
        let Some((scc, entries)) = irr else {
            break; // reducible
        };
        // Keep the first entry's copy; duplicate the whole SCC for each other entry.
        for &e in &entries[1..] {
            if budget < scc.len() {
                return Some(cfg); // out of budget -- leave the rest as-is
            }
            budget -= scc.len();
            let mut map: BTreeMap<u64, u64> = BTreeMap::new();
            for &x in &scc {
                map.insert(x, synth);
                synth += 1;
            }
            for &x in &scc {
                let mut copy = cfg.blocks[&x].clone();
                for (from, to) in &map {
                    retarget(&mut copy.terminator, *from, *to);
                }
                cfg.blocks.insert(map[&x], copy);
            }
            // Redirect e's EXTERNAL predecessors to the copy of e, so the original SCC
            // loses that entry and the copy is entered only there.
            let ecopy = map[&e];
            let ext_preds: Vec<u64> = cfg
                .blocks
                .keys()
                .copied()
                .filter(|p| !scc.contains(p) && !map.values().any(|v| v == p))
                .filter(|p| succs(&cfg.blocks[p].terminator).contains(&e))
                .collect();
            for p in ext_preds {
                if let Some(pb) = cfg.blocks.get_mut(&p) {
                    retarget(&mut pb.terminator, e, ecopy);
                }
            }
        }
    }
    Some(cfg)
}

fn note_in_deps(e: &Expr, out: &mut std::collections::BTreeSet<String>) {
    for dep in e.dependencies() {
        if let Some(stem) = dep.strip_suffix("_in") {
            out.insert(stem.to_owned());
        }
    }
}

/// The number of Win64 integer argument registers the function uses: the highest of
/// rcx(1), rdx(2), r8(3), r9(4) that is live at entry (read before written on some
/// path). Calls to a function are trimmed to this many register arguments, which
/// removes the spurious trailing args the lifter passes and lets their clobbers die.
#[must_use]
pub fn arg_arity(cfg: &NativeCfg) -> u8 {
    use std::collections::BTreeSet;
    const ARGS: [(&str, u8); 4] = [("rcx", 1), ("rdx", 2), ("r8", 3), ("r9", 4)];
    let mut uses: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    let mut defs: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    const ARG_NAMES: [&str; 4] = ["rcx", "rdx", "r8", "r9"];
    for (addr, b) in &cfg.blocks {
        let mut u = BTreeSet::new();
        let mut d = BTreeSet::new();
        match &b.semantics {
            Some(sem) => {
                for g in &sem.written {
                    d.insert(g.name().to_owned());
                }
                for v in sem.regs.values() {
                    note_in_deps(v, &mut u);
                }
                for w in &sem.writes {
                    note_in_deps(&w.address, &mut u);
                    note_in_deps(&w.value, &mut u);
                }
                for st in sem.flags.values() {
                    if let FlagState::Value(e) = st {
                        note_in_deps(e, &mut u);
                    }
                }
                // A call reads the arg registers after this block's writes: an arg
                // register NOT written here is read by the call (it may forward or
                // consume it). Counting it over-approximates arity, which is the safe
                // direction for trimming -- we never drop an argument a callee uses.
                if matches!(b.terminator, Terminator::Call { .. }) {
                    for a in ARG_NAMES {
                        if !d.contains(a) {
                            u.insert(a.to_owned());
                        }
                    }
                }
            }
            // A refused block's effect is unknown: assume it reads every arg register.
            None => {
                for a in ARG_NAMES {
                    u.insert(a.to_owned());
                }
            }
        }
        uses.insert(*addr, u);
        defs.insert(*addr, d);
    }
    let mut live_in: BTreeMap<u64, BTreeSet<String>> =
        cfg.blocks.keys().map(|k| (*k, BTreeSet::new())).collect();
    loop {
        let mut changed = false;
        for (addr, b) in &cfg.blocks {
            let mut live_out = BTreeSet::new();
            for s in succs(&b.terminator) {
                if let Some(li) = live_in.get(&s) {
                    live_out.extend(li.iter().cloned());
                }
            }
            let mut li = uses[addr].clone();
            for r in live_out.difference(&defs[addr]) {
                li.insert(r.clone());
            }
            if li != live_in[addr] {
                live_in.insert(*addr, li);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let entry_live = &live_in[&cfg.entry];
    let mut arity = 0u8;
    for (name, idx) in ARGS {
        if entry_live.contains(name) {
            arity = arity.max(idx);
        }
    }
    arity
}

/// The per-callee arity map, parsed once from the file named by `VMPX_ARITY_MAP`
/// (`<callee-va-hex> <arity>` per line). Empty when unset, so calls keep all four
/// register arguments (the safe default).
fn arity_map() -> &'static std::collections::HashMap<u64, u8> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<u64, u8>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        if let Some(path) = std::env::var_os("VMPX_ARITY_MAP")
            && let Ok(s) = std::fs::read_to_string(path)
        {
            for line in s.lines() {
                let mut it = line.split_whitespace();
                if let (Some(va), Some(ar)) = (it.next(), it.next())
                    && let (Ok(va), Ok(ar)) =
                        (u64::from_str_radix(va.trim_start_matches("0x"), 16), ar.parse::<u8>())
                {
                    m.insert(va, ar);
                }
            }
        }
        m
    })
}

/// Lowers the CFG. `name` is the function's display name.
///
/// # Errors
/// An unlifted/unsupported block, a block that reads flags defined elsewhere in
/// a value (not just in a branch), or a block with stores that also loads.
pub fn lower(cfg: &NativeCfg, name: &str) -> Result<Func, String> {
    // Split shared `jcc` blocks so each path's branch flag is unambiguous (recovers
    // conditions the protector's flag-splitting would otherwise leave opaque). Only
    // clones the CFG when there is actually something to split.
    let split = split_shared_flag_branches(cfg);
    let cfg = split.as_ref().unwrap_or(cfg);
    // Duplicate multi-entry loops so the CFG is reducible and the structurer can
    // emit a goto-free body (letting the cleanup passes run) instead of flat form.
    let reduced = make_reducible(cfg);
    let cfg = reduced.as_ref().unwrap_or(cfg);
    let mut blocks: BTreeMap<NodeId, Block> = BTreeMap::new();
    let env: BTreeMap<String, Expr> = Gpr::ALL.iter().map(|g| (g.input_name(), reg(*g))).collect();
    // Capture each block's flags into survive-everything variables, so a flag set
    // by a `cmp` outlives any later overwrite of the compared registers.
    let (mat_flags, mat_assigns, stable) = materialize_flags(cfg, &env);
    let incoming_flags = propagate_flags(cfg, &mat_flags, &stable);
    // Only the captures that actually propagated to another block are worth
    // emitting; a flag consumed by its own block's branch uses the expression form
    // (clean) and its capture is dead. Skipping the dead ones keeps bulk decompile
    // fast (every emitted assign otherwise flows through every downstream pass).
    let used_mat: std::collections::BTreeSet<String> = incoming_flags
        .values()
        .flat_map(|m| m.values())
        .filter_map(|e| match &e.kind {
            ExprKind::Register { name } if name.starts_with("__f_") => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut notes: Vec<String> = Vec::new();
    for (addr, nb) in &cfg.blocks {
        // Flags available at this block's conditional branch: predecessor-
        // carried (propagated) merged with the block's own lifted flags. Built
        // independently of the data-effect lift, so a block whose *data* effect
        // is refused (store/load mix, carried-flag value, unlifted semantics)
        // still gets a real branch condition instead of an opaque one.
        let incoming = incoming_flags.get(addr).cloned().unwrap_or_default();
        // The block's OWN local flags are always valid at its own branch (its
        // `cmp` over current/block-entry registers), so express them over
        // block-entry, resolving a carried `cf_in` to the predecessor-propagated
        // carry. The propagated `incoming` flags (over function-entry) are kept
        // underneath; local flags win where both define a flag.
        let mut fenv = env.clone();
        for (f, e) in &incoming {
            fenv.insert(format!("{}_in", f.name()), e.clone());
        }
        let mut branch_flags = incoming.clone();
        if let Some(sem) = &nb.semantics {
            for (f, st) in &sem.flags {
                if let FlagState::Value(e) = st {
                    if let Ok(s) = e.substitute(&fenv).map(|x| cleanup(&x)) {
                        // Keep a flag whose remaining `_in` deps are all genuine
                        // inputs (GP/XMM entry values); drop an unresolved carried
                        // flag-in (not an input, so it would be misleading).
                        if s.dependencies().iter().all(|d| !d.ends_with("_in") || is_input_dep(d)) {
                            branch_flags.insert(*f, s);
                        }
                    }
                }
            }
        }
        // Lower the block's data effect, falling back to an honest-opaque block
        // on ANY refusal (unlifted semantics, a carried-flag read, a store/load
        // mix): its recovered control flow — including the branch condition
        // above — is always kept, so one unliftable block no longer sinks the
        // whole function.
        let built: Result<Block, String> = (|| {
            let sem = nb.semantics.as_ref().ok_or_else(|| {
                nb.body_refusal
                    .clone()
                    .unwrap_or_else(|| format!("semantics refused ({:?})", nb.terminator))
            })?;
            let subst = |e: &Expr| -> Result<Expr, String> {
                let s = e.substitute(&env).map_err(|x| x.to_string())?;
                let s = cleanup(&s);
                // A leftover `_in` dep is a value carried from a predecessor the dataflow
                // didn't thread (usually a flag like `cf_in`). Instead of refusing the
                // block, surface it as a VISIBLE opaque `carried_<name>()` intrinsic so
                // the rest of the block's data effect is kept.
                if s.dependencies().iter().any(|d| d.ends_with("_in")) {
                    return Ok(carried_inputs_opaque(&s));
                }
                Ok(s)
            };
            let mut assigns = Vec::new();
            for g in &sem.written {
                assigns.push((g.name().to_owned(), subst(&sem.regs[g])?));
            }
            // Emit only the flag captures that propagated to another block (the rest
            // are consumed locally via the expression form and would just be DCE'd).
            if let Some(ma) = mat_assigns.get(addr) {
                for (v, e) in ma {
                    if used_mat.contains(v) {
                        assigns.push((v.clone(), e.clone()));
                    }
                }
            }
            let mut stores = Vec::new();
            for w in &sem.writes {
                let _ = bw(w.width);
                stores.push(Store { address: subst(&w.address)?, value: subst(&w.value)? });
            }
            let term = match &nb.terminator {
                Terminator::FallThrough(t) | Terminator::Jump(t) => Term::Goto(*t),
                Terminator::CondJump { cc, taken, not_taken } => Term::Branch {
                    cond: build_cond(cc, &branch_flags),
                    then: *taken,
                    els: *not_taken,
                },
                Terminator::Return => {
                    let rax = if sem.written.contains(&Gpr::Rax) {
                        subst(&sem.regs[&Gpr::Rax])?
                    } else {
                        reg(Gpr::Rax)
                    };
                    Term::Return(vec![("rax".to_owned(), rax)])
                }
                Terminator::Call { target, next } => {
                    // A call is NOT a no-op: it sets rax (the result) and clobbers the
                    // caller-saved volatiles. Emitting only `goto next` (the old behaviour)
                    // dropped every call and left later branches reading a stale pre-call
                    // rax. Model it as `rax = callee(rcx,rdx,r8,r9)` plus volatile clobbers,
                    // then fall through to `next`.
                    let callee = match target {
                        CallTarget::Direct(a) => format!("sub_{a:x}"),
                        CallTarget::Import(a) => format!("import_at_{a:x}"),
                        CallTarget::Indirect(_) => "call_indirect".to_owned(),
                    };
                    // Trim to the callee's recovered register arity: a direct call to
                    // a function that uses only N arg registers drops the spurious
                    // trailing ones the lifter would otherwise pass (and their clobbers
                    // then die). Unknown callees keep all four (the safe default).
                    let n = match target {
                        CallTarget::Direct(a) => arity_map().get(a).copied().map_or(4, usize::from),
                        _ => 4,
                    };
                    let args = [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9]
                        .into_iter()
                        .take(n)
                        .map(|g| {
                            let v = if sem.written.contains(&g) { sem.regs[&g].clone() } else { reg(g) };
                            subst(&v)
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    assigns.push(("rax".to_owned(), Expr::intrinsic(BitWidth::W64, callee, args)));
                    // Caller-saved volatiles hold unknown values after the call.
                    for g in [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11] {
                        assigns.push((
                            g.name().to_owned(),
                            Expr::intrinsic(BitWidth::W64, format!("clobber_{}", g.name()), Vec::new()),
                        ));
                    }
                    Term::Goto(*next)
                }
                Terminator::TailCall { target } => {
                    let callee = match target {
                        CallTarget::Direct(a) => format!("sub_{a:x}"),
                        CallTarget::Import(a) => format!("import_at_{a:x}"),
                        CallTarget::Indirect(_) => "tailcall_indirect".to_owned(),
                    };
                    let args = [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9]
                        .into_iter()
                        .map(|g| {
                            let v = if sem.written.contains(&g) { sem.regs[&g].clone() } else { reg(g) };
                            subst(&v)
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    Term::Return(vec![("rax".to_owned(), Expr::intrinsic(BitWidth::W64, callee, args))])
                }
                Terminator::Unsupported(why) => {
                    // int3 / trap / bad-encoding terminator: the block's instructions
                    // BEFORE it still ran, so keep their data effect (built above) and
                    // end the block with an honest `trap()` instead of refusing it (which
                    // discarded the whole block). Control after the trap is unknown.
                    let note = why.chars().filter(|c| c.is_ascii_alphanumeric()).take(24).collect::<String>();
                    Term::Return(vec![(
                        "rax".to_owned(),
                        Expr::intrinsic(BitWidth::W64, format!("trap_{note}"), Vec::new()),
                    )])
                }
            };
            // May-aliasing loads are already resolved by the lifter per-load (a
            // disjoint load stays clean, a genuinely unknown one is the lifter's own
            // `unmodeled_aliased_load(ip)`, an exact overlap is forwarded). The old
            // block-level degradation here re-opaqued loads the lifter had already
            // proven clean, so it is gone -- we trust the lifter's analysis.
            Ok(Block { id: *addr, assigns, stores, term })
        })();
        match built {
            Ok(b) => {
                blocks.insert(*addr, b);
            }
            Err(why) => {
                notes.push(format!(
                    "block {addr:#x} not lifted ({why}); data effect opaque, control flow kept"
                ));
                blocks.insert(*addr, opaque_block(*addr, &nb.terminator, &branch_flags));
            }
        }
    }
    // The Return block of a native function reads rax only; remaining
    // assignments in it are dead and removed by DCE.
    Ok(Func {
        name: name.to_owned(),
        entry: cfg.entry,
        blocks,
        params: Vec::new(),
        notes,
    })
}

/// An honest-opaque stand-in for a block the lifter refused: no data effect,
/// but the recovered control-flow edges are preserved. The branch condition is
/// built from `branch_flags` (predecessor-carried + the block's own lifted
/// flags), so a refused *data* effect no longer forces an opaque *condition*.
fn opaque_block(addr: NodeId, terminator: &Terminator, branch_flags: &BTreeMap<Flag, Expr>) -> Block {
    let term = match terminator {
        Terminator::FallThrough(t) | Terminator::Jump(t) => Term::Goto(*t),
        Terminator::CondJump { cc, taken, not_taken } => Term::Branch {
            cond: build_cond(cc, branch_flags),
            then: *taken,
            els: *not_taken,
        },
        Terminator::Call { next, .. } => Term::Goto(*next),
        Terminator::Return | Terminator::TailCall { .. } | Terminator::Unsupported(_) => {
            Term::Return(vec![("rax".to_owned(), reg(Gpr::Rax))])
        }
    };
    Block { id: addr, assigns: Vec::new(), stores: Vec::new(), term }
}

fn has_load(e: &Expr) -> bool {
    let mut found = false;
    crate::xu::rewrite(e, &mut |n| {
        if matches!(n.kind, ExprKind::Load { .. }) {
            found = true;
            return Some(n.clone());
        }
        None
    });
    found
}

/// Replace every `Load { address }` in `e` with an opaque
/// `unmodeled_aliased_load(address)` intrinsic. Used for graceful degradation of a
/// store/load-mixing block: the possibly-aliased loads become honest-unknown instead
/// of sinking the whole block to opaque — the stores and non-load register ops survive.
fn opaque_aliased_loads(e: &Expr) -> Expr {
    crate::xu::rewrite(e, &mut |n| {
        if let ExprKind::Load { address } = &n.kind {
            let addr = opaque_aliased_loads(address);
            Some(Expr::intrinsic(n.width, "unmodeled_aliased_load", vec![addr]))
        } else {
            None
        }
    })
}

/// Base classification of an address expression: a constant, or a register plus a
/// constant byte offset. Anything else is opaque.
enum AddrBase {
    Const(u64),
    Reg(String),
    Other,
}

fn addr_fold(base: AddrBase, off: i64, add: i64) -> (AddrBase, i64) {
    match base {
        AddrBase::Const(c) => (AddrBase::Const(c.wrapping_add(add as u64)), 0),
        AddrBase::Reg(r) => (AddrBase::Reg(r), off.wrapping_add(add)),
        AddrBase::Other => (AddrBase::Other, 0),
    }
}

/// Recursively peel `reg ± const ± const ...` so nested offset arithmetic
/// (`[rsp_in - 8 - 4]`) folds to a single `(base, total_offset)`.
fn addr_base(e: &Expr) -> (AddrBase, i64) {
    use vmpx_vm::BinaryOp as B;
    match &e.kind {
        ExprKind::Const { value } => (AddrBase::Const(*value), 0),
        ExprKind::Register { name } => (AddrBase::Reg(name.clone()), 0),
        ExprKind::Binary { op: B::Add, left, right } => {
            if let ExprKind::Const { value } = &right.kind {
                let (b, o) = addr_base(left);
                addr_fold(b, o, *value as i64)
            } else if let ExprKind::Const { value } = &left.kind {
                let (b, o) = addr_base(right);
                addr_fold(b, o, *value as i64)
            } else {
                (AddrBase::Other, 0)
            }
        }
        ExprKind::Binary { op: B::Sub, left, right } => {
            if let ExprKind::Const { value } = &right.kind {
                let (b, o) = addr_base(left);
                addr_fold(b, o, (*value as i64).wrapping_neg())
            } else {
                (AddrBase::Other, 0)
            }
        }
        _ => (AddrBase::Other, 0),
    }
}

/// An incoming-argument-pointer register at function entry (Win64 + the SysV
/// extras a mutated stub may use). None of these point into the callee's own
/// fresh frame below entry `rsp`.
fn is_arg_reg(n: &str) -> bool {
    matches!(n, "rcx_in" | "rdx_in" | "r8_in" | "r9_in" | "rdi_in" | "rsi_in")
}

/// A frame-base register at function entry: the stack pointer, or `rbp` used as
/// the standard frame pointer (`push rbp; mov rbp,rsp`). Both address the
/// callee's own frame, which an absolute/image constant and an incoming-arg
/// pointer cannot alias.
fn is_frame(n: &str) -> bool {
    n == "rsp_in" || n == "rbp_in"
}

/// Sound disjointness between a load and a store address, matching exactly the
/// facts the lifter's relaxations already treat as sound for the readable
/// decompile: distinct constants, an absolute/image constant vs an `rsp`-relative
/// frame slot, an incoming-arg pointer vs the fresh frame, and two `rsp`-relative
/// slots whose byte ranges do not overlap.
fn addr_disjoint(a: &Expr, aw: u32, b: &Expr, bw: u32) -> bool {
    let (wa, wb) = (i64::from(aw / 8), i64::from(bw / 8));
    let (ba, oa) = addr_base(a);
    let (bb, ob) = addr_base(b);
    match (&ba, &bb) {
        (AddrBase::Const(ca), AddrBase::Const(cb)) => {
            let sa = ca.wrapping_add(oa as u64);
            let sb = cb.wrapping_add(ob as u64);
            sa.wrapping_add(wa as u64) <= sb || sb.wrapping_add(wb as u64) <= sa
        }
        (AddrBase::Const(_), AddrBase::Reg(r)) | (AddrBase::Reg(r), AddrBase::Const(_)) => is_frame(r),
        (AddrBase::Reg(ra), AddrBase::Reg(rb)) => {
            if ra == rb {
                oa + wa <= ob || ob + wb <= oa
            } else {
                (is_frame(ra) && is_arg_reg(rb)) || (is_frame(rb) && is_arg_reg(ra))
            }
        }
        _ => false,
    }
}

/// Like [`opaque_aliased_loads`], but a load whose address is provably disjoint
/// from EVERY store in `stores` stays a clean load; only a genuinely may-aliasing
/// load degrades to `unmodeled_aliased_load`.
fn opaque_aliased_loads_sel(e: &Expr, stores: &[(Expr, u32)]) -> Expr {
    crate::xu::rewrite(e, &mut |n| {
        if let ExprKind::Load { address } = &n.kind {
            let inner = opaque_aliased_loads_sel(address, stores);
            let disjoint_all = stores
                .iter()
                .all(|(sa, sw)| addr_disjoint(&inner, n.width.bits(), sa, *sw));
            if disjoint_all {
                Some(Expr::load(n.width, inner))
            } else {
                Some(Expr::intrinsic(n.width, "unmodeled_aliased_load", vec![inner]))
            }
        } else {
            None
        }
    })
}

/// Replace every `Register { name: "X_in" }` (a value carried unthreaded from a
/// predecessor) with an opaque `carried_X()` intrinsic, so a block that reads it still
/// lifts (with the carried value honestly surfaced) instead of being refused.
fn carried_inputs_opaque(e: &Expr) -> Expr {
    crate::xu::rewrite(e, &mut |n| {
        if let ExprKind::Register { name } = &n.kind {
            if let Some(stem) = name.strip_suffix("_in") {
                return Some(Expr::intrinsic(n.width, format!("carried_{stem}"), Vec::new()));
            }
        }
        None
    })
}
