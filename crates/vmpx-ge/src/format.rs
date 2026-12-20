//! C-style backend with light type recovery.
//!
//! Renders recovered expressions as clean C: infix operators, signed/small
//! constants, elided cast noise, truthiness idioms, CSE into `tN` locals, and
//! -- the type-recovery pass -- pointer parameters whose dereferences become
//! `p->field_N` struct accesses, with the synthesised `struct` emitted above
//! the function.

use std::collections::{BTreeMap, HashMap};

use crate::ir::{BinOp, Dag, Node, Ref, ResizeOp, UnOp, Width};

/// Win64 integer argument registers, in order.
const PARAMS: [&str; 4] = ["rcx", "rdx", "r8", "r9"];

/// Rendering context: the arena, CSE temp names, and recovered pointer-param
/// field layouts.
struct Ctx<'a> {
    dag: &'a Dag,
    names: &'a HashMap<Ref, String>,
    fields: &'a HashMap<String, BTreeMap<i64, Width>>,
}

/// Render the whole function: struct definitions, typed signature, body.
#[must_use]
pub fn render_function(dag: &Dag, name: &str, paths: &[crate::engine::PathResult]) -> String {
    if paths.is_empty() {
        return format!("// {name}: no returning path recovered (hit the frontier)\n");
    }
    let fields = recover_types(dag, paths);

    // CSE over the structured emission.
    let full: Vec<usize> = (0..paths.len()).collect();
    let mut roots: Vec<Ref> = Vec::new();
    collect_roots(paths, &full, 0, &mut roots);
    let mut uses: HashMap<Ref, u32> = HashMap::new();
    let mut seen = std::collections::HashSet::new();
    for &r in &roots {
        count(dag, r, &mut uses, &mut seen);
    }
    // Hoist a shared, non-trivial subexpression into a `tN` local.
    let mut temp_order: Vec<Ref> = uses
        .iter()
        .filter(|(r, c)| **c >= 2 && worth_temp(dag.node(**r)) && dag.reachable(**r) >= 3)
        .map(|(r, _)| *r)
        .collect();
    temp_order.sort_unstable();
    let mut names: HashMap<Ref, String> = HashMap::new();
    for (i, &r) in temp_order.iter().enumerate() {
        names.insert(r, format!("t{i}"));
    }
    let ctx = Ctx { dag, names: &names, fields: &fields };

    let mut out = String::new();
    // struct definitions for pointer params
    for p in PARAMS {
        if let Some(layout) = fields.get(p) {
            out.push_str(&emit_struct(p, layout));
        }
    }
    // typed signature
    let sig: Vec<String> = PARAMS
        .iter()
        .map(|p| {
            if fields.contains_key(*p) {
                format!("S_{p} *{p}")
            } else {
                format!("u64 {p}")
            }
        })
        .collect();
    out.push_str(&format!("u64 {name}({}) {{\n", sig.join(", ")));

    for &r in &temp_order {
        out.push_str(&format!("  u64 {} = {};\n", names[&r], expr_def(&ctx, r)));
    }
    emit_tree(&ctx, paths, &full, 0, 2, &mut out);
    out.push_str("}\n");
    out
}

/// Render the recovered CFG as goto-form clean C: one labelled block per
/// recovered basic block, writes rendered through the same expression machinery
/// as [`render_function`], and `if (cond) goto .. ; else goto ..;` /
/// `return ..;` / `goto ..;` terminators.
#[must_use]
pub fn render_cfg(dag: &Dag, name: &str, recs: &[crate::engine::CfgRec]) -> String {
    if recs.is_empty() {
        return format!("// {name}: no CFG recovered\n");
    }
    // Deterministic block order: entry first, then ascending address.
    let entry = recs.iter().map(|r| r.start).min().unwrap_or(0);
    let mut order: Vec<&crate::engine::CfgRec> = recs.iter().collect();
    order.sort_by_key(|r| (r.start != entry, r.start));
    let known: std::collections::HashSet<u64> = recs.iter().map(|r| r.start).collect();

    // Type recovery over all writes / conditions / return values.
    let mut fields: HashMap<String, BTreeMap<i64, Width>> = HashMap::new();
    {
        let mut record = |addr: Ref, w: Width| {
            let (base, off) = decompose(dag, addr);
            if off < 0 {
                return;
            }
            if let Node::Input { name, .. } = dag.node(base) {
                let s = dag.str_name(*name);
                if let Some(p) = s.strip_suffix("_in")
                    && PARAMS.contains(&p)
                {
                    let slot = fields.entry(p.to_owned()).or_default().entry(off).or_insert(w);
                    if w.0 > slot.0 {
                        *slot = w;
                    }
                }
            }
        };
        let mut seen = std::collections::HashSet::new();
        for r in recs {
            for (a, v) in &r.writes {
                record(*a, Width::W64);
                walk_loads(dag, *a, &mut seen, &mut record);
                walk_loads(dag, *v, &mut seen, &mut record);
            }
            if let Some(c) = r.cond {
                walk_loads(dag, c, &mut seen, &mut record);
            }
            if let Some(rt) = r.ret {
                walk_loads(dag, rt, &mut seen, &mut record);
            }
        }
    }

    // CSE over every rendered root.
    let mut roots: Vec<Ref> = Vec::new();
    for r in recs {
        for (a, v) in &r.writes {
            roots.push(*a);
            roots.push(*v);
        }
        roots.extend(r.cond);
        roots.extend(r.ret);
    }
    let mut uses: HashMap<Ref, u32> = HashMap::new();
    let mut seen = std::collections::HashSet::new();
    for &r in &roots {
        count(dag, r, &mut uses, &mut seen);
    }
    let mut temp_order: Vec<Ref> = uses
        .iter()
        .filter(|(r, c)| **c >= 2 && worth_temp(dag.node(**r)) && dag.reachable(**r) >= 3)
        .map(|(r, _)| *r)
        .collect();
    temp_order.sort_unstable();
    let mut names: HashMap<Ref, String> = HashMap::new();
    for (i, &r) in temp_order.iter().enumerate() {
        names.insert(r, format!("t{i}"));
    }
    let ctx = Ctx { dag, names: &names, fields: &fields };

    let mut out = String::new();
    for p in PARAMS {
        if let Some(layout) = fields.get(p) {
            out.push_str(&emit_struct(p, layout));
        }
    }
    let sig: Vec<String> = PARAMS
        .iter()
        .map(|p| {
            if fields.contains_key(*p) {
                format!("S_{p} *{p}")
            } else {
                format!("u64 {p}")
            }
        })
        .collect();
    out.push_str(&format!("u64 {name}({}) {{\n", sig.join(", ")));
    for &r in &temp_order {
        out.push_str(&format!("  u64 {} = {};\n", names[&r], expr_def(&ctx, r)));
    }

    for rec in order {
        out.push_str(&format!("b_{:x}:\n", rec.start));
        for (a, v) in &rec.writes {
            out.push_str(&format!("  {} = {};\n", lvalue(&ctx, *a), expr(&ctx, *v)));
        }
        match (rec.cond, rec.succs.as_slice()) {
            // Conditional: succs = [taken, fall].
            (Some(c), [taken, fall]) => {
                out.push_str(&format!(
                    "  if ({}) goto b_{taken:x}; else goto b_{fall:x};\n",
                    expr(&ctx, c)
                ));
            }
            // Return terminator.
            (_, []) => {
                if let Some(rt) = rec.ret {
                    out.push_str(&format!("  return {};\n", expr(&ctx, rt)));
                } else {
                    out.push_str("  return rax;\n");
                }
            }
            // Single successor: a jump (elide if it is the textual next block).
            (_, [s]) => {
                if known.contains(s) {
                    out.push_str(&format!("  goto b_{s:x};\n"));
                } else {
                    out.push_str(&format!("  goto ext_{s:x}; // unresolved target\n"));
                }
            }
            // Unresolved / multiway indirect.
            _ => {
                let ts: Vec<String> = rec.succs.iter().map(|s| format!("b_{s:x}")).collect();
                out.push_str(&format!("  goto *target; // one of {{{}}}\n", ts.join(", ")));
            }
        }
    }
    out.push_str("}\n");
    out
}

/// Synthesise a struct for a pointer parameter from its accessed offsets.
fn emit_struct(p: &str, layout: &BTreeMap<i64, Width>) -> String {
    let mut s = format!("struct S_{p} {{\n");
    let mut cur: i64 = 0;
    for (&off, &w) in layout {
        if off > cur {
            s.push_str(&format!("  char _pad_{cur:x}[{}];\n", off - cur));
        }
        s.push_str(&format!("  {} field_{off:x};\n", ty(w)));
        cur = off + i64::from(w.0);
    }
    s.push_str("};\n");
    s
}

/// Scan every address the function dereferences and group `(param, offset,
/// width)` accesses into per-param field layouts.
fn recover_types(dag: &Dag, paths: &[crate::engine::PathResult]) -> HashMap<String, BTreeMap<i64, Width>> {
    let mut fields: HashMap<String, BTreeMap<i64, Width>> = HashMap::new();
    let mut record = |addr: Ref, w: Width| {
        let (base, off) = decompose(dag, addr);
        if off < 0 {
            return;
        }
        if let Node::Input { name, .. } = dag.node(base) {
            let s = dag.str_name(*name);
            if let Some(p) = s.strip_suffix("_in")
                && PARAMS.contains(&p)
            {
                let slot = fields.entry(p.to_owned()).or_default().entry(off).or_insert(w);
                if w.0 > slot.0 {
                    *slot = w;
                }
            }
        }
    };
    // Load nodes anywhere in the expressions, plus write destinations.
    let mut seen = std::collections::HashSet::new();
    for p in paths {
        for (c, _) in &p.guards {
            walk_loads(dag, *c, &mut seen, &mut record);
        }
        for (a, v) in &p.writes {
            record(*a, Width::W64);
            walk_loads(dag, *a, &mut seen, &mut record);
            walk_loads(dag, *v, &mut seen, &mut record);
        }
        walk_loads(dag, p.ret, &mut seen, &mut record);
    }
    fields
}

fn walk_loads(
    dag: &Dag,
    r: Ref,
    seen: &mut std::collections::HashSet<Ref>,
    record: &mut impl FnMut(Ref, Width),
) {
    if !seen.insert(r) {
        return;
    }
    if let Node::Load { w, addr } = dag.node(r) {
        record(*addr, *w);
    }
    for c in children(dag.node(r)) {
        walk_loads(dag, c, seen, record);
    }
}

/// Peel `base +/- const` into a base ref and a constant displacement.
fn decompose(dag: &Dag, addr: Ref) -> (Ref, i64) {
    match dag.node(addr) {
        Node::Bin { op: BinOp::Add, a, b, .. } => {
            if let Some(c) = dag.as_const(*b) {
                let (base, d) = decompose(dag, *a);
                (base, d.wrapping_add(c as i64))
            } else if let Some(c) = dag.as_const(*a) {
                let (base, d) = decompose(dag, *b);
                (base, d.wrapping_add(c as i64))
            } else {
                (addr, 0)
            }
        }
        Node::Bin { op: BinOp::Sub, a, b, .. } if dag.as_const(*b).is_some() => {
            let c = dag.as_const(*b).unwrap() as i64;
            let (base, d) = decompose(dag, *a);
            (base, d.wrapping_sub(c))
        }
        _ => (addr, 0),
    }
}

// --- CSE bookkeeping --------------------------------------------------------

fn count(dag: &Dag, r: Ref, uses: &mut HashMap<Ref, u32>, seen: &mut std::collections::HashSet<Ref>) {
    *uses.entry(r).or_insert(0) += 1;
    if !seen.insert(r) {
        return;
    }
    for c in children(dag.node(r)) {
        count(dag, c, uses, seen);
    }
}

fn worth_temp(n: &Node) -> bool {
    match n {
        // a bare negation is folded into `a - b` at the use site, so hoisting it
        // would leave a dead temp
        Node::Unary { op: UnOp::Neg, .. } => false,
        Node::Bin { .. } | Node::Unary { .. } | Node::Load { .. } | Node::Select { .. } | Node::Intrinsic { .. } => true,
        _ => false,
    }
}

fn children(n: &Node) -> Vec<Ref> {
    match n {
        Node::Unary { a, .. } | Node::Resize { a, .. } => vec![*a],
        Node::Load { addr, .. } => vec![*addr],
        Node::Bin { a, b, .. } => vec![*a, *b],
        Node::Select { cond, t, f, .. } => vec![*cond, *t, *f],
        Node::Intrinsic { args, .. } => args.clone(),
        Node::Const { .. } | Node::Input { .. } => vec![],
    }
}

// --- structuring ------------------------------------------------------------

fn collect_roots(paths: &[crate::engine::PathResult], idxs: &[usize], depth: usize, out: &mut Vec<Ref>) {
    let cont: Vec<usize> = idxs.iter().copied().filter(|&i| paths[i].guards.len() > depth).collect();
    if !cont.is_empty() {
        out.push(paths[cont[0]].guards[depth].0);
        let taken: Vec<usize> = cont.iter().copied().filter(|&i| paths[i].guards[depth].1).collect();
        let notk: Vec<usize> = cont.iter().copied().filter(|&i| !paths[i].guards[depth].1).collect();
        collect_roots(paths, &taken, depth + 1, out);
        collect_roots(paths, &notk, depth + 1, out);
    }
    for &i in idxs.iter().filter(|&&i| paths[i].guards.len() == depth) {
        for (a, v) in &paths[i].writes {
            out.push(*a);
            out.push(*v);
        }
        out.push(paths[i].ret);
    }
}

fn emit_tree(
    ctx: &Ctx,
    paths: &[crate::engine::PathResult],
    idxs: &[usize],
    depth: usize,
    indent: usize,
    out: &mut String,
) {
    let pad = " ".repeat(indent);
    let cont: Vec<usize> = idxs.iter().copied().filter(|&i| paths[i].guards.len() > depth).collect();
    let leaves: Vec<usize> =
        idxs.iter().copied().filter(|&i| paths[i].guards.len() == depth).collect();

    if !cont.is_empty() {
        let cond = paths[cont[0]].guards[depth].0;
        let taken: Vec<usize> = cont.iter().copied().filter(|&i| paths[i].guards[depth].1).collect();
        let notk: Vec<usize> = cont.iter().copied().filter(|&i| !paths[i].guards[depth].1).collect();
        let cs = expr(ctx, cond);
        let mut inner = String::new();
        emit_tree(ctx, paths, &taken, depth + 1, indent + 2, &mut inner);
        if !inner.trim().is_empty() {
            if taken.len() == 1
                && paths[taken[0]].guards.len() == depth + 1
                && paths[taken[0]].writes.is_empty()
            {
                out.push_str(&format!("{pad}if ({cs}) return {};\n", expr(ctx, paths[taken[0]].ret)));
            } else {
                out.push_str(&format!("{pad}if ({cs}) {{\n{inner}{pad}}}\n"));
            }
        }
        emit_tree(ctx, paths, &notk, depth + 1, indent, out);
    }
    for &l in &leaves {
        for (a, v) in &paths[l].writes {
            out.push_str(&format!("{pad}{} = {};\n", lvalue(ctx, *a), expr(ctx, *v)));
        }
        out.push_str(&format!("{pad}return {};\n", expr(ctx, paths[l].ret)));
    }
}

// --- expression rendering ---------------------------------------------------

/// The lvalue for a write: a typed `p->field_N`, else a raw deref.
fn lvalue(ctx: &Ctx, addr: Ref) -> String {
    field_access(ctx, addr).unwrap_or_else(|| format!("*{}", child(ctx, addr, 90)))
}

/// `p->field_N` when `addr` is a known pointer-param access, else `None`.
fn field_access(ctx: &Ctx, addr: Ref) -> Option<String> {
    let (base, off) = decompose(ctx.dag, addr);
    if off < 0 {
        return None;
    }
    if let Node::Input { name, .. } = ctx.dag.node(base) {
        let s = ctx.dag.str_name(*name);
        let p = s.strip_suffix("_in")?;
        if ctx.fields.get(p).is_some_and(|m| m.contains_key(&off)) {
            return Some(format!("{p}->field_{off:x}"));
        }
    }
    None
}

fn expr(ctx: &Ctx, r: Ref) -> String {
    if let Some(n) = ctx.names.get(&r) {
        return n.clone();
    }
    render(ctx, r).0
}

fn expr_def(ctx: &Ctx, r: Ref) -> String {
    render(ctx, r).0
}

fn child(ctx: &Ctx, r: Ref, min_prec: u8) -> String {
    if let Some(n) = ctx.names.get(&r) {
        return n.clone();
    }
    let (s, p) = render(ctx, r);
    if p < min_prec { format!("({s})") } else { s }
}

fn render(ctx: &Ctx, r: Ref) -> (String, u8) {
    let dag = ctx.dag;
    match dag.node(r) {
        Node::Const { val, w } => (fmt_const(*val, *w), 100),
        Node::Input { name, .. } => {
            let s = dag.str_name(*name);
            (s.strip_suffix("_in").unwrap_or(s).to_owned(), 100)
        }
        Node::Load { w, addr } => {
            if let Some(f) = field_access(ctx, *addr) {
                (f, 90)
            } else if let Some(k) = kuser_shared(dag, *addr) {
                (format!("*({}*)({k})", ty(*w)), 90)
            } else {
                (format!("*({}*){}", ty(*w), child(ctx, *addr, 90)), 90)
            }
        }
        Node::Intrinsic { name, args, .. } => {
            let nm = dag.str_name(*name);
            if args.len() == 1 {
                match nm {
                    "zf" => return fmt_cmp_eq(ctx, args[0], true),
                    "sf" => return (format!("(i64){} < 0", child(ctx, args[0], 90)), 20),
                    _ => {}
                }
            }
            if args.len() == 2 && nm.starts_with("cf_") {
                return (format!("{} < {}", child(ctx, args[0], 20), child(ctx, args[1], 20)), 20);
            }
            if nm == "icall" && !args.is_empty() {
                let tgt = child(ctx, args[0], 0);
                let rest: Vec<String> = args[1..].iter().map(|&x| child(ctx, x, 0)).collect();
                return (format!("call_indirect({tgt}, {})", rest.join(", ")), 100);
            }
            if nm == "clobber" {
                let reg = args.get(1).and_then(|&x| ctx.dag.as_const(x)).map_or("rax", reg_name);
                return (format!("clobber_{reg}()"), 100);
            }
            let a: Vec<String> = args.iter().map(|&x| child(ctx, x, 0)).collect();
            (format!("{nm}({})", a.join(", ")), 100)
        }
        Node::Unary { op, a, .. } => {
            let s = child(ctx, *a, 90);
            let out = match op {
                UnOp::Not => format!("~{s}"),
                UnOp::Neg => format!("-{s}"),
                UnOp::Bswap => format!("bswap({})", child(ctx, *a, 0)),
            };
            (out, 90)
        }
        Node::Resize { op, w, a } => render_resize(ctx, *op, *w, *a),
        Node::Select { cond, t, f, .. } => (
            format!("{} ? {} : {}", child(ctx, *cond, 15), child(ctx, *t, 15), child(ctx, *f, 15)),
            10,
        ),
        Node::Bin { op, a, b, .. } => render_bin(ctx, *op, *a, *b),
    }
}

fn render_resize(ctx: &Ctx, op: ResizeOp, w: Width, a: Ref) -> (String, u8) {
    if ctx.dag.width(a) == w {
        return render(ctx, a);
    }
    match op {
        ResizeOp::ZeroExtend => {
            if let Some(n) = ctx.names.get(&a) {
                (n.clone(), 100)
            } else {
                render(ctx, a)
            }
        }
        ResizeOp::Truncate => (format!("({}){}", ty(w), child(ctx, a, 90)), 90),
        ResizeOp::SignExtend => (format!("({}){}", sty(ctx.dag.width(a)), child(ctx, a, 90)), 90),
    }
}

fn render_bin(ctx: &Ctx, op: BinOp, a: Ref, b: Ref) -> (String, u8) {
    let dag = ctx.dag;
    if op == BinOp::Xor
        && let Node::Const { val: 1, w } = dag.node(b)
        && w.0 == 1
    {
        if let Node::Intrinsic { name, args, .. } = dag.node(a)
            && dag.str_name(*name) == "zf"
            && args.len() == 1
        {
            return fmt_cmp_eq(ctx, args[0], false);
        }
        return (format!("!{}", child(ctx, a, 90)), 90);
    }
    if matches!(op, BinOp::Rol | BinOp::Ror) {
        let name = if op == BinOp::Rol { "rol" } else { "ror" };
        return (format!("{name}({}, {})", child(ctx, a, 0), child(ctx, b, 0)), 100);
    }
    // `a + (-x)` / `(-x) + a` -> `a - x` (the base-minus-scaled-index idiom).
    if op == BinOp::Add {
        if let Node::Unary { op: UnOp::Neg, a: x, .. } = dag.node(b) {
            return (format!("{} - {}", child(ctx, a, 70), child(ctx, *x, 71)), 70);
        }
        if let Node::Unary { op: UnOp::Neg, a: x, .. } = dag.node(a) {
            return (format!("{} - {}", child(ctx, b, 70), child(ctx, *x, 71)), 70);
        }
    }
    let p = bin_prec(op);
    let non_comm = matches!(op, BinOp::Sub | BinOp::Shl | BinOp::Shr | BinOp::Sar);
    let left = child(ctx, a, p);
    if matches!(op, BinOp::Add | BinOp::Sub)
        && let Node::Const { val, w } = dag.node(b)
        && is_neg(*val, *w)
    {
        let mag = neg_mag(*val, *w);
        let sym = if op == BinOp::Add { '-' } else { '+' };
        let m = if mag <= 9 { format!("{mag}") } else { format!("{mag:#x}") };
        return (format!("{left} {sym} {m}"), p);
    }
    let right = child(ctx, b, p + u8::from(non_comm));
    (format!("{left} {} {right}", op_sym(op)), p)
}

fn fmt_cmp_eq(ctx: &Ctx, arg: Ref, eq: bool) -> (String, u8) {
    if let Node::Bin { op: BinOp::Sub, a, b, .. } = ctx.dag.node(arg) {
        let op = if eq { "==" } else { "!=" };
        return (format!("{} {op} {}", child(ctx, *a, 20), child(ctx, *b, 20)), 20);
    }
    if eq {
        (format!("!{}", child(ctx, arg, 90)), 90)
    } else {
        render(ctx, arg)
    }
}

fn op_sym(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::And => "&",
        BinOp::Or => "|",
        BinOp::Xor => "^",
        BinOp::Shl => "<<",
        BinOp::Shr | BinOp::Sar => ">>",
        BinOp::Rol | BinOp::Ror => unreachable!(),
    }
}

fn bin_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Mul | BinOp::Shl | BinOp::Shr | BinOp::Sar => 80,
        BinOp::Add | BinOp::Sub => 70,
        BinOp::And => 50,
        BinOp::Xor => 40,
        BinOp::Or => 30,
        BinOp::Rol | BinOp::Ror => 100,
    }
}

/// Name a constant address in the fixed `KUSER_SHARED_DATA` page.
fn kuser_shared(dag: &Dag, addr: Ref) -> Option<String> {
    let a = dag.as_const(addr)?;
    const BASE: u64 = 0xffff_f780_0000_0000;
    if (BASE..BASE + 0x1000).contains(&a) {
        let off = a - BASE;
        return Some(format!("KUSER_SHARED_DATA + {off:#x}"));
    }
    None
}

fn reg_name(idx: u64) -> &'static str {
    [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ]
    .get(idx as usize)
    .copied()
    .unwrap_or("reg")
}

fn ty(w: Width) -> &'static str {
    match w.0 {
        1 => "u8",
        2 => "u16",
        4 => "u32",
        _ => "u64",
    }
}

fn sty(w: Width) -> &'static str {
    match w.0 {
        1 => "i8",
        2 => "i16",
        4 => "i32",
        _ => "i64",
    }
}

fn is_neg(val: u64, w: Width) -> bool {
    let bits = w.bits();
    bits < 64 && (val & (1 << (bits - 1))) != 0 || (bits == 64 && val >= 0x8000_0000_0000_0000)
}

fn neg_mag(val: u64, w: Width) -> u64 {
    let span = if w.bits() >= 64 { 0u128 } else { 1u128 << w.bits() };
    if span == 0 {
        val.wrapping_neg()
    } else {
        (span - u128::from(val)) as u64
    }
}

fn fmt_const(val: u64, _w: Width) -> String {
    // Standalone constants always read as plain hex (a large value like a hash
    // multiplier or an absolute address is NOT a negative). The `x - 0x50`
    // signed form is applied only in `render_bin`'s Add/Sub arm.
    if val <= 9 { format!("{val}") } else { format!("{val:#x}") }
}
