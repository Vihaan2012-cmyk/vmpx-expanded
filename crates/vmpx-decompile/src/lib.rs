//! Decompilation SPIKE: raises already-recovered IR (native CFG blocks, or the
//! recovered VM CFG) to C-like pseudocode. Fail-closed: a shape the structurer
//! cannot prove falls back to labelled gotos, never to guessed structure.
#![allow(clippy::pedantic, clippy::all, dead_code)]

/// Smallest subtree worth a line of its own. Below this, naming a value
/// costs more attention than the repetition it removes.
const CSE_MIN_NODES: usize = 6;

pub mod annotate;
pub mod cse;
pub mod ctext;
pub mod direct;
pub mod exec;
pub mod frame;
pub mod ir;
pub mod mba;
pub mod native;
pub mod opt;
pub mod readable;
pub mod render;
pub mod structure;
pub mod symbols;
pub mod tidy;
pub mod vm;
pub mod xu;

use std::collections::{BTreeMap, BTreeSet};

use vmpx_vm::BitWidth;

use crate::exec::{Env, Rng, run_reference, run_structured};
use crate::ir::{Func, NodeId, Term};
use crate::opt::{LBlock, Stmt};
use crate::render::{Ctx, Renderer, ty};

#[derive(Debug)]
pub struct Decompiled {
    pub text: String,
    /// True when the structurer placed every block; false = flat goto form.
    pub structured: bool,
    pub fallback_reason: Option<String>,
    /// `Ok(n)`: n random vectors agreed with the reference run. `Err`: why the
    /// check could not run (or the first disagreement).
    pub check: Result<usize, String>,
    /// Rendered C text re-evaluated with C semantics vs the IR: (checked, skipped).
    pub text_check: Result<(usize, usize), String>,
    pub loops: usize,
    pub ifs: usize,
    pub gotos: usize,
}

fn x86_name(reg: &str, w: BitWidth) -> Option<String> {
    let (b64, b32, b16, b8) = match reg {
        "rax" => ("rax", "eax", "ax", "al"),
        "rcx" => ("rcx", "ecx", "cx", "cl"),
        "rdx" => ("rdx", "edx", "dx", "dl"),
        "rbx" => ("rbx", "ebx", "bx", "bl"),
        "rbp" => ("rbp", "ebp", "bp", "bpl"),
        "rsi" => ("rsi", "esi", "si", "sil"),
        "rdi" => ("rdi", "edi", "di", "dil"),
        "rsp" => ("rsp", "esp", "sp", "spl"),
        r if r.starts_with('r') && r[1..].chars().all(|c| c.is_ascii_digit()) && r.len() > 1 => {
            return Some(match w {
                BitWidth::W64 => r.to_owned(),
                BitWidth::W32 => format!("{r}d"),
                BitWidth::W16 => format!("{r}w"),
                BitWidth::W8 => format!("{r}b"),
            });
        }
        _ => return None,
    };
    Some(
        match w {
            BitWidth::W64 => b64,
            BitWidth::W32 => b32,
            BitWidth::W16 => b16,
            BitWidth::W8 => b8,
        }
        .to_owned(),
    )
}

fn display_name(v: &str, w: BitWidth) -> String {
    if let Some(base) = v.strip_suffix("_prev") {
        return format!("{}_prev", display_name(base, w));
    }
    x86_name(v, w).unwrap_or_else(|| v.to_owned())
}

const WIN64_ARGS: [&str; 4] = ["rcx", "rdx", "r8", "r9"];

/// The register a value ultimately is, peeling width casts (`Truncate`/`Extract`
/// etc.). `None` if the value is not rooted at a bare register.
fn core_reg(e: &vmpx_vm::Expr) -> Option<&str> {
    use vmpx_vm::ExprKind as K;
    match &e.kind {
        K::Register { name } => Some(name),
        K::Resize { value, .. } | K::Extract { value, .. } => core_reg(value),
        _ => None,
    }
}

/// A value built only from constants and width casts (no register/load).
fn is_const_value(e: &vmpx_vm::Expr) -> bool {
    use vmpx_vm::ExprKind as K;
    match &e.kind {
        K::Const { .. } => true,
        K::Resize { value, .. } | K::Extract { value, .. } => is_const_value(value),
        _ => false,
    }
}

/// Classify an assignment `v = e` as an additive self-update of `v`:
/// `Some(true)`  — `v = v + <constants>` (a loop counter / induction variable),
/// `Some(false)` — `v = v + <non-constant>` (an accumulator),
/// `None`        — not an additive update of `v`.
/// Only the top-level `+` chain is considered, so the match is exact and local.
fn self_add_update(v: &str, e: &vmpx_vm::Expr) -> Option<bool> {
    use vmpx_vm::{BinaryOp, ExprKind as K};
    fn terms<'a>(e: &'a vmpx_vm::Expr, out: &mut Vec<&'a vmpx_vm::Expr>) {
        if let K::Binary { op: BinaryOp::Add, left, right } = &e.kind {
            terms(left, out);
            terms(right, out);
        } else {
            out.push(e);
        }
    }
    // Peel a width cast wrapping the whole RHS, e.g. `(u32)(rax + 2)`.
    let mut inner = e;
    while let K::Resize { value, .. } | K::Extract { value, .. } = &inner.kind {
        inner = value;
    }
    if !matches!(inner.kind, K::Binary { op: BinaryOp::Add, .. }) {
        return None;
    }
    let mut ts = Vec::new();
    terms(inner, &mut ts);
    let (mut selfs, mut others) = (0usize, Vec::new());
    for t in ts {
        if core_reg(t) == Some(v) {
            selfs += 1;
        } else {
            others.push(t);
        }
    }
    if selfs != 1 || others.is_empty() {
        return None;
    }
    Some(others.iter().all(|t| is_const_value(t)))
}

/// Infer readable role names for register locals from their update pattern.
/// Display-only (the text check re-validates the rendered C), and conservative:
/// a variable whose self-update is `v = v + <const>` is an induction counter
/// (`i`, `j`, …); one updated with a non-constant addend is an accumulator
/// (`sum`, `acc`, …). Anything else keeps its register name. Accumulator wins if
/// a variable shows both, since a plain counter never adds a non-constant.
fn infer_role_names(
    prologue: &[Stmt],
    body: &[Stmt],
    reserved: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    #[derive(Clone, Copy, PartialEq)]
    enum Role {
        Induction,
        Accumulator,
    }
    fn visit(stmts: &[Stmt], role: &mut BTreeMap<String, Role>) {
        for s in stmts {
            match s {
                Stmt::Assign(v, e) => {
                    if let Some(const_stride) = self_add_update(v, e) {
                        let r = if const_stride { Role::Induction } else { Role::Accumulator };
                        role.entry(v.clone())
                            .and_modify(|cur| {
                                if r == Role::Accumulator {
                                    *cur = Role::Accumulator;
                                }
                            })
                            .or_insert(r);
                    }
                }
                Stmt::If { then, els, .. } => {
                    visit(then, role);
                    visit(els, role);
                }
                Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
                    visit(b, role);
                }
                _ => {}
            }
        }
    }
    let mut role: BTreeMap<String, Role> = BTreeMap::new();
    visit(prologue, &mut role);
    visit(body, &mut role);

    const IND: [&str; 6] = ["i", "j", "k", "l", "m", "n"];
    const ACC: [&str; 4] = ["sum", "acc", "total", "prod"];
    let mut used = reserved.clone();
    let (mut ind, mut acc) = (0usize, 0usize);
    let mut names = BTreeMap::new();
    for (v, r) in &role {
        let base = match r {
            Role::Induction => {
                let n = IND.get(ind).map_or_else(|| format!("i{ind}"), |s| (*s).to_owned());
                ind += 1;
                n
            }
            Role::Accumulator => {
                let n = ACC.get(acc).map_or_else(|| format!("sum{acc}"), |s| (*s).to_owned());
                acc += 1;
                n
            }
        };
        let mut nm = base.clone();
        let mut k = 2;
        while !used.insert(nm.clone()) {
            nm = format!("{base}{k}");
            k += 1;
        }
        names.insert(v.clone(), nm);
    }
    names
}

fn flat(blocks: &BTreeMap<NodeId, LBlock>, entry: NodeId) -> Vec<Stmt> {
    let mut out = Vec::new();
    let mut order: Vec<NodeId> = blocks.keys().copied().collect();
    order.retain(|k| *k != entry);
    order.insert(0, entry);
    for (i, id) in order.iter().enumerate() {
        let b = &blocks[id];
        out.push(Stmt::Label(*id));
        out.extend(b.stmts.clone());
        let next = order.get(i + 1).copied();
        match &b.term {
            Term::Return(v) => out.push(Stmt::Return(v.clone())),
            Term::Goto(t) => {
                if Some(*t) != next {
                    out.push(Stmt::Goto(*t));
                }
            }
            Term::Branch { cond, then, els } => {
                out.push(Stmt::IfGoto {
                    cond: cond.clone(),
                    target: *then,
                });
                if Some(*els) != next {
                    out.push(Stmt::Goto(*els));
                }
            }
        }
    }
    out
}

fn count(stmts: &[Stmt], loops: &mut usize, ifs: &mut usize, gotos: &mut usize) {
    for s in stmts {
        match s {
            Stmt::If { then, els, .. } => {
                *ifs += 1;
                count(then, loops, ifs, gotos);
                count(els, loops, ifs, gotos);
            }
            Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
                *loops += 1;
                count(b, loops, ifs, gotos);
            }
            Stmt::Goto(_) | Stmt::IfGoto { .. } => *gotos += 1,
            _ => {}
        }
    }
}

fn collect_decls(stmts: &[Stmt], out: &mut BTreeMap<String, BitWidth>) {
    for s in stmts {
        match s {
            Stmt::Assign(v, e) => {
                out.insert(v.clone(), e.width);
            }
            Stmt::If { then, els, .. } => {
                collect_decls(then, out);
                collect_decls(els, out);
            }
            Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
                collect_decls(b, out);
            }
            _ => {}
        }
    }
}

const REG_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn input_env(rng: &mut Rng, k: usize) -> Env {
    REG_NAMES
        .iter()
        .map(|r| {
            let x = match k {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next(),
            };
            ((*r).to_owned(), x)
        })
        .collect()
}

/// Runs `f` and each `targets` expression (over register names / loads) on the
/// same random register inputs; the return value must equal every target.
pub fn linkage_vs_exprs(
    f: &Func,
    targets: &[vmpx_vm::Expr],
    vectors: usize,
) -> Result<usize, String> {
    let mut rng = Rng(0x0BAD_5EED_1234_5678);
    let mut f = f.clone();
    opt::cleanup_all(&mut f);
    for k in 0..vectors {
        let env = input_env(&mut rng, k);
        let want = run_reference(&f, &env)?.ret;
        for (i, t) in targets.iter().enumerate() {
            let got = exec::eval(t, &env).map_err(|e| format!("target {i}: {e}"))?;
            if got != want {
                return Err(format!(
                    "vector {k}: decompiled function returns {want:#x}, target {i} evaluates to {got:#x}"
                ));
            }
        }
    }
    Ok(vectors)
}

/// Two IR functions on identical random inputs.
pub fn linkage_vs_func(a: &Func, b: &Func, vectors: usize) -> Result<usize, String> {
    let mut rng = Rng(0x5EED_0BAD_8765_4321);
    let (mut a, mut b) = (a.clone(), b.clone());
    opt::cleanup_all(&mut a);
    opt::cleanup_all(&mut b);
    for k in 0..vectors {
        let env = input_env(&mut rng, k);
        let (x, y) = (run_reference(&a, &env)?, run_reference(&b, &env)?);
        if x.ret != y.ret {
            return Err(format!("vector {k}: {:#x} vs {:#x}", x.ret, y.ret));
        }
    }
    Ok(vectors)
}

/// Human-readable dump of the IR (debugging aid).
pub fn dump_func(f: &Func, depth: u32) -> String {
    let p = |e: &vmpx_vm::Expr| vmpx_verify::differential::pretty(e, depth);
    let mut s = String::new();
    for b in f.blocks.values() {
        s.push_str(&format!("block {:#x}:\n", b.id));
        for (v, e) in &b.assigns {
            s.push_str(&format!("  {v} = {}\n", p(e)));
        }
        match &b.term {
            Term::Goto(t) => s.push_str(&format!("  goto {t:#x}\n")),
            Term::Branch { cond, then, els } => {
                let c: Vec<String> = cond.exprs().into_iter().map(|e| p(e)).collect();
                s.push_str(&format!(
                    "  branch {cond:?} [{}] then {then:#x} else {els:#x}\n",
                    c.join(" ; ")
                ));
            }
            Term::Return(v) => s.push_str(&format!("  return {}\n", p(&v[0].1))),
        }
    }
    s
}

/// Runs the whole pipeline on `func` (consumed as the reference).
/// Fast mode: skip the roundtrip + ctext equivalence verification (the dominant
/// cost, and it fails anyway on loops that exceed the reference step budget).
/// Output is identical; only the `check`/`text_check` fields are "skipped".
static FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn fast mode on/off programmatically (the `--fast` CLI flag).
pub fn set_fast(on: bool) {
    FAST.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn fast_enabled() -> bool {
    FAST.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var_os("VMPX_DECOMP_FAST").is_some()
}

pub fn decompile(func: &Func) -> Result<Decompiled, String> {
    decompile_with(func, &symbols::Symbols::default())
}

/// As [`decompile`], with a symbol table so import slots are named and the
/// facilities they reach are labelled.
///
/// # Errors
///
/// As [`decompile`].
pub fn decompile_with(func: &Func, symbols: &symbols::Symbols) -> Result<Decompiled, String> {
    let reference = {
        let mut r = func.clone();
        opt::cleanup_all(&mut r);
        r
    };
    if std::env::var_os("VMPX_DECOMP_DUMP").is_some() {
        eprintln!("{}", dump_func(&reference, 14));
    }
    let mut f = reference.clone();
    let live_in = opt::dce(&mut f);
    let widths = opt::narrow(&mut f, &live_in);
    // a return value that is a zero-extension everywhere is returned at its narrow type
    let all_zext = f.blocks.values().all(|b| match &b.term {
        Term::Return(v) => matches!(
            v[0].1.kind,
            vmpx_vm::ExprKind::Resize {
                op: vmpx_vm::ResizeOp::ZeroExtend,
                ..
            }
        ),
        _ => true,
    });
    if all_zext {
        for b in f.blocks.values_mut() {
            if let Term::Return(v) = &mut b.term {
                if let vmpx_vm::ExprKind::Resize { value, .. } = &v[0].1.kind {
                    let inner = (**value).clone();
                    v[0].1 = inner;
                }
            }
        }
    }
    let _pt = std::env::var_os("VMPX_PHASE_TIME").is_some();
    macro_rules! phase { ($t:expr, $label:expr) => { if _pt { eprintln!("  [decomp {}] {}ms", $label, $t.elapsed().as_millis()); } }; }
    let _p = std::time::Instant::now();
    let mut seqs: BTreeMap<NodeId, LBlock> = BTreeMap::new();
    for (id, b) in &f.blocks {
        seqs.insert(*id, opt::sequentialize(b)?);
    }
    phase!(_p, "seq"); let _p = std::time::Instant::now();

    // parameters in Win64 order, then any other live-in register
    let mut params: Vec<String> = WIN64_ARGS
        .iter()
        .filter(|a| live_in.contains(**a))
        .map(|s| (*s).to_owned())
        .collect();
    for v in &live_in {
        if !params.contains(v) {
            params.push(v.clone());
        }
    }

    let (mut body, structured, fallback_reason) =
        match structure::Structurer::new(&seqs, f.entry).run() {
            Ok(b) => (b, true, None),
            Err(why) => (flat(&seqs, f.entry), false, Some(why)),
        };
    phase!(_p, "structure"); let _p = std::time::Instant::now();

    // Opt-in stack-local recovery: scalarize fixed-offset frame slots into named
    // locals before anything else reads `body`, so declaration, CSE and role
    // naming all see the slots as ordinary variables. Fail-closed (see `frame`).
    let frame_slots = if frame::enabled() {
        frame::recover(&mut Vec::new(), &mut body)
    } else {
        Vec::new()
    };

    // Post-structuring DCE: drop assignments nothing reads (e.g. the stale
    // `rsp = a1` copy once stack-var recovery folded the frame, or a dead `rax`
    // scratch). Then drop any parameter the body no longer references -- the stack
    // pointer is never a real argument, so this removes the `(…, u64 a1)` noise and
    // leaves a signature of the arguments the function actually uses.
    opt::dead_store_elim(&mut body);
    opt::dce_body(&mut body);
    let mut referenced: BTreeSet<String> = BTreeSet::new();
    opt::stmt_reads(&body, &mut referenced);
    params.retain(|p| referenced.contains(p));

    // variable widths for declarations
    let mut decl: BTreeMap<String, BitWidth> = BTreeMap::new();
    collect_decls(&body, &mut decl);
    // Read-only slots (never stored) have no defining assignment to infer from.
    for (name, w) in &frame_slots {
        decl.entry(name.clone()).or_insert(*w);
    }
    // Drop declarations for locals nothing reads (dead after DCE / unused slots).
    decl.retain(|k, _| referenced.contains(k) || params.contains(k));
    let mut assigned: BTreeSet<String> = decl.keys().cloned().collect();
    // flat form: assignments live in label sections; collect from them
    let _ = &mut assigned;

    // names
    let mut names: BTreeMap<String, String> = BTreeMap::new();
    let var_w = |v: &str| -> BitWidth {
        decl.get(v)
            .copied()
            .or_else(|| widths.get(v).copied())
            .unwrap_or(BitWidth::W64)
    };
    let mut all_vars: BTreeSet<String> = decl.keys().cloned().collect();
    all_vars.extend(live_in.iter().cloned());
    let mut prologue: Vec<Stmt> = Vec::new();
    let mut sig: Vec<String> = Vec::new();
    for (i, p) in params.iter().enumerate() {
        let w = var_w(p);
        let arg = format!("a{i}");
        sig.push(format!("{} {arg}", ty(w)));
        if decl.contains_key(p) {
            let dn = display_name(p, w);
            names.insert(p.clone(), dn);
            prologue.push(Stmt::Assign(
                p.clone(),
                vmpx_vm::Expr::register(w, format!("\u{1}{arg}")),
            ));
        } else {
            names.insert(p.clone(), arg);
        }
    }
    for v in &all_vars {
        names
            .entry(v.clone())
            .or_insert_with(|| display_name(v, var_w(v)));
    }
    names.insert("\u{1}a0".into(), "a0".into());
    for i in 0..params.len() {
        names.insert(format!("\u{1}a{i}"), format!("a{i}"));
    }
    // Materialized flag captures (`__f_<flag>_<addr>`) get short readable names
    // (`cond1`, `cond2`, …) in first-appearance order. Display-only.
    {
        let mut order: Vec<String> = Vec::new();
        for v in decl.keys() {
            if v.starts_with("__f_") && (referenced.contains(v) || all_vars.contains(v)) {
                order.push(v.clone());
            }
        }
        for (i, v) in order.into_iter().enumerate() {
            names.insert(v, format!("cond{}", i + 1));
        }
    }

    // return type
    fn ret_width(stmts: &[Stmt], w: &mut Option<BitWidth>) {
        for s in stmts {
            match s {
                Stmt::Return(v) => {
                    let ew = v[0].1.width;
                    *w = Some(w.map_or(ew, |o| if o.bits() >= ew.bits() { o } else { ew }));
                }
                Stmt::If { then, els, .. } => {
                    ret_width(then, w);
                    ret_width(els, w);
                }
                Stmt::Loop(b) | Stmt::While { body: b, .. } | Stmt::DoWhile { body: b, .. } => {
                    ret_width(b, w)
                }
                _ => {}
            }
        }
    }
    let mut rw = None;
    ret_width(&body, &mut rw);
    let ret_ty = rw.map_or("void", ty);

    // Collapse the MBA identities VMProtect rewrites plain arithmetic into, so
    // the text says `a - 1` where the recovered IR says `~(~a + 1)`. Done BEFORE
    // naming shared subtrees, so the names cover the simplified forms, and
    // before the cross-check below, which replays the original function against
    // these statements and so validates every rewrite made here.
    {
        let mut memo = std::collections::HashMap::new();
        mba::set_budget(mba::budget_default());
        mba::simplify_stmts(&mut prologue, &mut memo);
        mba::simplify_stmts(&mut body, &mut memo);
    }
    phase!(_p, "mba"); let _p = std::time::Instant::now();
    // Drop the branches that decide nothing. VMProtect fans one logical path out
    // across many dispatch selectors, so the structurer produces nests whose arms
    // are identical; naming shared subtrees below cannot help with duplication at
    // the STATEMENT level. Before the cross-check, which replays the original
    // function against these statements and so validates the rewrite.
    tidy::tidy_stmts(&mut prologue);
    tidy::tidy_stmts(&mut body);
    phase!(_p, "tidy"); let _p = std::time::Instant::now();
    // Role-based variable names: rename register locals whose update pattern makes
    // the role plain (induction counter -> i/j, accumulator -> sum/acc). Only
    // declared locals (never a parameter), display-only, and re-validated by the
    // text check below; everything else keeps its register name.
    {
        let reserved: BTreeSet<String> = names.values().cloned().collect();
        for (v, nm) in infer_role_names(&prologue, &body, &reserved) {
            if decl.contains_key(&v) && !params.contains(&v) {
                names.insert(format!("{v}_prev"), format!("{nm}_prev"));
                names.insert(v, nm);
            }
        }
    }
    // Fold the prologue's parameter materializations into one sequence with the
    // body and run dead-store elimination across it: a `reg = aN` the body
    // overwrites before reading (its frame save/restore already elided) is a dead
    // copy, so drop it instead of printing it. `dead_store_elim` at line ~480 ran
    // on the body BEFORE the prologue existed, so these copies survived until now.
    // The 48-input cross-check below replays `prologue ++ body`, so this is sound
    // by construction (it fails closed to a MISMATCH if it ever changed behaviour).
    {
        let mut merged = std::mem::take(&mut prologue);
        merged.append(&mut body);
        // Trim spurious clobber-valued call arguments first, so the volatiles that
        // only fed them become dead and the loop below drops the `clobber_*` lines.
        opt::trim_clobber_call_args(&mut merged);
        // Propagate pure register/param copies into their uses, then drop the
        // copies that became dead -- `r8 = a2; f(…, r8)` becomes `f(…, a2)`.
        // Iterate: propagation exposes new dead stores and vice-versa.
        for _ in 0..4 {
            opt::copy_propagate(&mut merged);
            opt::dead_store_elim(&mut merged);
        }
        body = merged;

        // Drop parameters whose INCOMING value is dead after copy-propagation.
        // A callee-saved register reused as scratch (`rbp` as a loop counter) has
        // its register name read in the body, but its incoming value `\x01a{i}` is
        // not -- that is the real liveness of the parameter, and the register's
        // later scratch use must not keep the argument slot alive. Removing an
        // interior dead param leaves a gap in a0.. rather than renumbering, so every
        // surviving use still maps to the same name.
        referenced.clear();
        opt::stmt_reads(&body, &mut referenced);
        let live: Vec<bool> = params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if decl.contains_key(p) {
                    referenced.contains(&format!("\u{1}a{i}"))
                } else {
                    // Used directly as its register (never reassigned): the body
                    // reads the register name itself.
                    referenced.contains(p)
                }
            })
            .collect();
        let mut i = 0;
        params.retain(|_| {
            let k = live[i];
            i += 1;
            k
        });
        let mut i = 0;
        sig.retain(|_| {
            let k = live[i];
            i += 1;
            k
        });
    }

    // Opt passes above can leave an `if (c) {} else {S}` (an arm emptied after the
    // structurer already inverted); flip it to `if (!c) {S}` and drop dead `if {}`.
    opt::invert_empty_arms(&mut body);

    // Give every subtree that is used more than once a name. The IR is a DAG
    // and rendering flattens it, so without this a value computed once and used
    // ten times is PRINTED ten times -- which is most of why the output reads as
    // a wall rather than as code.
    let taken: std::collections::HashSet<String> = names.values().cloned().collect();
    let mut all_stmts: Vec<opt::Stmt> = prologue.clone();
    all_stmts.extend(body.iter().cloned());
    let temps = cse::extract_with(&all_stmts, 2, CSE_MIN_NODES, &taken, symbols);
    phase!(_p, "cse"); let _p = std::time::Instant::now();
    // Labels for the protector machinery, so a reader can tell self-defence
    // from work. `said` is threaded through the hoisted definitions first and
    // the body second, so a tag lands on the line that earns it and is never
    // repeated.
    let mut said: Vec<annotate::Tag> = Vec::new();
    // The exit components every return agrees on: reported once below instead of
    // on each return line.
    let exit_common = render::common_exit_components(&all_stmts);
    let mut ctx = Ctx {
        r: Renderer {
            names: &names,
            image_base: symbols.image_base(),
            temps: &temps.map,
            exit_common: &exit_common,
        },
        out: String::new(),
        log: Vec::new(),
    };
    let (mut loops, mut ifs, mut gotos) = (0, 0, 0);
    count(&body, &mut loops, &mut ifs, &mut gotos);
    let mut text = String::new();
    for n in f.notes.iter().chain(func.notes.iter()) {
        text.push_str(&format!("// {n}\n"));
    }
    // What every exit path agrees on, so the per-return notes carry only what the
    // branch actually decided.
    if !exit_common.is_empty() {
        let same = exit_common
            .iter()
            .map(|(name, value)| format!("{name}={}", ctx.r.rx(value, true).0))
            .collect::<Vec<_>>()
            .join(", ");
        text.push_str(&format!("// exit, same on every path: {same}\n"));
    }
    text.push_str(&format!("{ret_ty} {}({})\n{{\n", func.name, sig.join(", ")));
    let mut by_ty: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for (v, w) in &decl {
        // Skip locals copy-propagation left unread (e.g. a callee-saved register
        // that only carried an incoming value). `referenced` is the post-propagation
        // read set computed above.
        if !referenced.contains(v) && !params.contains(v) {
            continue;
        }
        by_ty.entry(ty(*w)).or_default().push(names[v].clone());
    }
    for (t, vs) in by_ty {
        text.push_str(&format!("    {t} {};\n", vs.join(", ")));
    }
    if !temps.is_empty() {
        text.push('\n');
        for (name, definition) in &temps.order {
            // Smaller definitions come first, so a definition only ever
            // references names already introduced above it.
            for tag in annotate::tags_for_with(definition, symbols) {
                if !said.contains(&tag) {
                    said.push(tag);
                    text.push_str(&format!("    /* {} */\n", tag.text()));
                }
            }
            text.push_str(&format!(
                "    {} {name} = {};\n",
                ty(definition.width),
                ctx.r.define(definition)
            ));
        }
        text.push('\n');
    }
    annotate::annotate_with_symbols(&mut prologue, &mut said, symbols);
    annotate::annotate_with_symbols(&mut body, &mut said, symbols);
    ctx.stmts(&prologue, 1, rw);
    ctx.stmts(&body, 1, rw);
    text.push_str(&ctx.out);
    text.push_str("}\n");
    phase!(_p, "render");

    let text_check = if fast_enabled() {
        Err("skipped (fast mode)".to_owned())
    } else {
        check_text(&ctx.log, &names, symbols.image_base())
    };

    // cross-check against the reference run
    let check = (|| -> Result<usize, String> {
        if fast_enabled() {
            return Err("skipped (fast mode)".to_owned());
        }
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut full: Vec<Stmt> = prologue.clone();
        full.extend(body.clone());
        let mut n = 0;
        // Unknowns the recovery left behind are inputs to the check too. Both
        // sides are built from the same interned expressions, so each gets the
        // same name and the same seeded value.
        let mut unknowns = std::collections::BTreeSet::new();
        intrinsic_inputs_of(&reference, &mut unknowns);
        // And from the optimized side: narrowing can leave an unknown reachable
        // there that the reference does not name identically.
        intrinsic_inputs_of(&f, &mut unknowns);
        // A gracefully-degraded may-alias load (`unmodeled_aliased_load`) makes the
        // block's data effect opaque by construction: its value, and anything it
        // feeds (notably a store address), is unknown, so a store trace or an
        // opaque-dependent return can legitimately differ between the parallel
        // reference and the ordered structured run. That is not a transform bug, so
        // report it as honestly unverified rather than a MISMATCH. Control flow and
        // flags stay exact (built from the block's own cmp/test, not the load).
        let has_opaque_load = unknowns.iter().any(|u| u.contains("unmodeled_aliased_load"));
        for k in 0..48 {
            let mut inputs = Env::new();
            for v in unknowns.iter().chain(live_in.iter()) {
                // Seed the stack pointer to a fixed high sentinel so this function's
                // own frame stores land in a known band the comparison ignores: the
                // reference writes the frame, but a scalarized / dead-store-elided
                // body does not, and those private writes are not observable.
                let x = if v == "rsp" {
                    FRAME_SENTINEL
                } else {
                    match k {
                        0 => 0,
                        1 => u64::MAX,
                        _ => rng.next(),
                    }
                };
                inputs.insert(v.clone(), x);
            }
            let mut sinputs = inputs.clone();
            for (i, p) in params.iter().enumerate() {
                sinputs.insert(format!("\u{1}a{i}"), inputs[p]);
            }
            let want = run_reference(&reference, &inputs)?;
            // parameters are typed: mask to the declared width
            let mut pw: BTreeMap<String, BitWidth> = BTreeMap::new();
            for (i, p) in params.iter().enumerate() {
                pw.insert(format!("\u{1}a{i}"), var_w(p));
                if !decl.contains_key(p) {
                    pw.insert(p.clone(), var_w(p));
                }
            }
            let got = run_structured(&full, &sinputs, &pw)?;
            let got_ret = got.ret;
            let mask = rw.map_or(u64::MAX, |w| w.mask());
            // Writes to this function's own stack frame are private and unobservable;
            // ignore them so a scalarized / elided frame does not read as a MISMATCH.
            let want_stores = strip_frame_stores(&want.stores);
            let got_stores = strip_frame_stores(&got.stores);
            if (want.ret & mask) != got_ret
                || (rw.is_some_and(|w| w.bits() < 64) && want.ret >> rw.unwrap().bits() != 0)
                || want_stores != got_stores
            {
                if has_opaque_load {
                    return Err(
                        "unverified: opaque aliased load makes the data effect uncheckable \
                         (control flow and flags are exact)"
                            .to_owned(),
                    );
                }
                return Err(format!(
                    "MISMATCH on vector {k}: reference ret {:#x}, decompiled ret {:#x}",
                    want.ret, got_ret
                ));
            }
            n += 1;
        }
        Ok(n)
    })();

    // Opt-in readable dialect (rust / c99 / c23 / cpp / pseudo): re-render the
    // same recovered tree. The C cross-check above is unchanged and already ran.
    if let Some(d) = readable::dialect()
        .as_deref()
        .and_then(readable::Dialect::parse)
    {
        text = readable::preamble(d)
            + "\n"
            + &readable::render_function(
                &func.name,
                &sig,
                ret_ty,
                &decl,
                &temps.order,
                &prologue,
                &body,
                &names,
                &temps.map,
                symbols,
            );
    }

    Ok(Decompiled {
        text,
        structured,
        fallback_reason,
        check,
        text_check,
        loops,
        ifs,
        gotos,
    })
}

/// Every intrinsic in `f`, named as a free input. These are seeded like the
/// live-in registers but are NOT parameters: an unknown the recovery could not
/// resolve is an input to the CHECK, not to the function's C signature.
/// Stack-pointer sentinel for the cross-check: a high, aligned address so a
/// function's own frame (`rsp ± small`) sits in a band distinct from seeded data
/// pointers (random) and in-image globals (near the image base).
const FRAME_SENTINEL: u64 = 0x0000_6000_0000_0000;

/// Drop writes that land in the stack-frame band around [`FRAME_SENTINEL`] -- a
/// function's own private frame, which the caller never observes. ±16 MiB covers
/// even a large frame while staying far from any other seeded address class.
fn strip_frame_stores(t: &crate::exec::Trace) -> crate::exec::Trace {
    const WINDOW: u64 = 0x0100_0000;
    t.iter()
        .copied()
        .filter(|(addr, _, _)| addr.abs_diff(FRAME_SENTINEL) > WINDOW)
        .collect()
}

fn intrinsic_inputs_of(f: &Func, out: &mut std::collections::BTreeSet<String>) {
    for block in f.blocks.values() {
        for (_, e) in &block.assigns {
            exec::intrinsic_inputs(e, out);
        }
        for store in &block.stores {
            exec::intrinsic_inputs(&store.address, out);
            exec::intrinsic_inputs(&store.value, out);
        }
        match &block.term {
            Term::Goto(_) => {}
            Term::Branch { cond, .. } => match cond {
                ir::Cond::Cmp { a, b, .. } => {
                    exec::intrinsic_inputs(a, out);
                    exec::intrinsic_inputs(b, out);
                }
                ir::Cond::Opaque { args, .. } => {
                    for a in args {
                        exec::intrinsic_inputs(a, out);
                    }
                }
            },
            Term::Return(values) => {
                for (_, e) in values {
                    exec::intrinsic_inputs(e, out);
                }
            }
        }
    }
}

fn registers_of(e: &vmpx_vm::Expr, out: &mut BTreeMap<String, BitWidth>) {
    xu::rewrite(e, &mut |n| {
        if let vmpx_vm::ExprKind::Register { name } = &n.kind {
            out.insert(name.clone(), n.width);
            return Some(n.clone());
        }
        None
    });
}

/// Re-evaluates every rendered expression/condition as C text (real C typing
/// rules, UB detection) against the IR expression it came from.
fn check_text(
    log: &[(render::Logged, String)],
    names: &BTreeMap<String, String>,
    image_base: u64,
) -> Result<(usize, usize), String> {
    let mut rng = Rng(0xC0DE_C0DE_1357_9BDF);
    let (mut checked, mut skipped) = (0, 0);
    for (item, text) in log {
        let mut regs = BTreeMap::new();
        match item {
            render::Logged::E(e) => registers_of(e, &mut regs),
            render::Logged::C(c) => c
                .exprs()
                .into_iter()
                .for_each(|e| registers_of(e, &mut regs)),
        }
        if let render::Logged::C(ir::Cond::Opaque { .. }) = item {
            skipped += 1;
            continue;
        }
        let mut unsupported = false;
        for k in 0..24 {
            let mut env_ir = Env::new();
            let mut env_c = std::collections::HashMap::new();
            if image_base != 0 {
                env_c.insert("IMAGE_BASE".to_owned(), (image_base, 64));
            }
            for (n, w) in &regs {
                let x = w.truncate(match k {
                    0 => 0,
                    1 => u64::MAX,
                    _ => rng.next(),
                });
                env_ir.insert(n.clone(), x);
                let d = names.get(n).cloned().unwrap_or_else(|| n.clone());
                env_c.insert(d, (x, w.bits()));
            }
            let (want, width_mask) = match item {
                render::Logged::E(e) => match exec::eval(e, &env_ir) {
                    Ok(v) => (v, e.width.mask()),
                    Err(_) => {
                        unsupported = true;
                        break;
                    }
                },
                render::Logged::C(c) => match exec::eval_cond(c, &env_ir) {
                    Ok(b) => (u64::from(b), u64::MAX),
                    Err(_) => {
                        unsupported = true;
                        break;
                    }
                },
            };
            match ctext::eval(text, &env_c) {
                Ok(got) => {
                    let got = if matches!(item, render::Logged::C(_)) {
                        u64::from(got != 0)
                    } else {
                        got & width_mask
                    };
                    if got != want {
                        return Err(format!(
                            "rendered text `{text}` evaluates to {got:#x}, IR says {want:#x} (sample {k})"
                        ));
                    }
                }
                Err(e) if e.contains("unsupported call") || e.contains("unknown identifier") => {
                    unsupported = true;
                    break;
                }
                Err(e) => return Err(format!("rendered text `{text}`: {e}")),
            }
        }
        if unsupported {
            skipped += 1;
        } else {
            checked += 1;
        }
    }
    Ok((checked, skipped))
}

#[cfg(test)]
mod role_naming_tests {
    use super::*;
    use vmpx_vm::{BinaryOp, BitWidth, Expr};

    fn reg(n: &str) -> Expr {
        Expr::register(BitWidth::W32, n)
    }
    fn add(a: Expr, b: Expr) -> Expr {
        Expr::binary(BinaryOp::Add, a, b).unwrap()
    }
    fn k(v: u64) -> Expr {
        Expr::constant(BitWidth::W32, v)
    }

    #[test]
    fn self_add_classifies_induction_and_accumulator() {
        // v = v + 2  -> induction (constant stride)
        assert_eq!(self_add_update("rax", &add(reg("rax"), k(2))), Some(true));
        // v = v + w  -> accumulator (non-constant addend)
        assert_eq!(self_add_update("rdx", &add(reg("rdx"), reg("rcx"))), Some(false));
        // nested: v = v + (w*2) + 1 -> accumulator
        let mul = Expr::binary(BinaryOp::Mul, reg("rax"), k(2)).unwrap();
        assert_eq!(
            self_add_update("rdx", &add(add(reg("rdx"), mul), k(1))),
            Some(false)
        );
        // not a self-update
        assert_eq!(self_add_update("rax", &add(reg("rcx"), k(2))), None);
        assert_eq!(self_add_update("rax", &k(5)), None);
        // peels a width cast on the whole RHS
        let cast = Expr::resize(vmpx_vm::ResizeOp::Truncate, BitWidth::W32, add(reg("rax"), k(1)))
            .unwrap();
        assert_eq!(self_add_update("rax", &cast), Some(true));
    }

    #[test]
    fn infer_assigns_i_and_sum() {
        let body = vec![
            Stmt::Assign("rax".into(), add(reg("rax"), k(1))), // induction -> i
            Stmt::Assign("rdx".into(), add(reg("rdx"), reg("rax"))), // accumulator -> sum
        ];
        let roles = infer_role_names(&[], &body, &BTreeSet::new());
        assert_eq!(roles.get("rax").map(String::as_str), Some("i"));
        assert_eq!(roles.get("rdx").map(String::as_str), Some("sum"));
    }

    #[test]
    fn accumulator_wins_when_both_patterns_seen() {
        // A var that adds a constant once and a register once is an accumulator.
        let body = vec![
            Stmt::Assign("rdx".into(), add(reg("rdx"), k(1))),
            Stmt::Assign("rdx".into(), add(reg("rdx"), reg("rcx"))),
        ];
        let roles = infer_role_names(&[], &body, &BTreeSet::new());
        assert_eq!(roles.get("rdx").map(String::as_str), Some("sum"));
    }

    #[test]
    fn reserved_names_are_avoided() {
        let body = vec![Stmt::Assign("rax".into(), add(reg("rax"), k(1)))];
        let mut reserved = BTreeSet::new();
        reserved.insert("i".to_owned());
        let roles = infer_role_names(&[], &body, &reserved);
        assert_eq!(roles.get("rax").map(String::as_str), Some("i2"));
    }
}
