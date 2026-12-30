//! `vmpx decompile` (SPIKE): pseudocode from recovered IR. Static only.

use std::path::PathBuf;

use anyhow::{Context, Result};
use vmpx_mutation::cfg_recovery::{CfgOptions, recover_native_cfg_pe_with};
use vmpx_pe::{PeImage, Rva};

/// `--fold proven`: collapse a subtree to a constant when it is PROVEN constant
/// against the image -- the rdtsc-invariant reads (timing fold) and the `.vmp2`
/// checksum (image concretization). Anything unproven is left symbolic.
fn fold_proven_expr(e: &vmpx_vm::Expr, pe: &PeImage<'_>) -> vmpx_vm::Expr {
    let limits = vmpx_vm::ImageConcretizationLimits {
        max_expression_nodes: 400_000,
        max_checksum_bytes: 64 * 1024 * 1024,
    };
    let modulo = vmpx_vm::ModuloImageTargetLimits {
        concretization: limits,
        ..vmpx_vm::ModuloImageTargetLimits::default()
    };
    let timing = vmpx_vm::fold_timing_invariant_loads(pe, e, modulo)
        .map(|r| r.expression)
        .unwrap_or_else(|_| e.clone());
    vmpx_vm::concretize_with_immutable_image(
        pe,
        &timing,
        &std::collections::BTreeMap::new(),
        limits,
    )
    .map(|r| r.expression)
    .unwrap_or(timing)
}

/// Fold the rolled tree's exprs BEFORE lowering: lowering rewrites the image
/// reads from `memory_load_epoch_*` intrinsics (which the fold recognises) into
/// `Load` nodes (which it does not), so folding must happen here.
fn fold_rolled(n: &mut vmpx_vmlift::RNode, pe: &PeImage<'_>) {
    use vmpx_vmlift::RNode;
    match n {
        RNode::Stores { stores, next } => {
            for s in stores.iter_mut() {
                s.address = fold_proven_expr(&s.address, pe);
                s.value = fold_proven_expr(&s.value, pe);
            }
            fold_rolled(next, pe);
        }
        RNode::Exit(e) => {
            for v in e.registers.values_mut() {
                *v = fold_proven_expr(v, pe);
            }
            if let Some(c) = &mut e.continuation {
                *c = fold_proven_expr(c, pe);
            }
        }
        RNode::Fork { selector, arms, .. } => {
            *selector = fold_proven_expr(selector, pe);
            for (_, a) in arms.iter_mut() {
                fold_rolled(a, pe);
            }
        }
        RNode::Loop { phis, body, .. } => {
            for p in phis.iter_mut() {
                p.init = fold_proven_expr(&p.init, pe);
            }
            fold_rolled(body, pe);
        }
        RNode::BackEdge { next } => {
            for e in next.iter_mut() {
                *e = fold_proven_expr(e, pe);
            }
        }
        RNode::Dead(_) => {}
    }
}

pub(crate) struct Options {
    pub input: PathBuf,
    pub only: Vec<String>,
    pub rvas: Vec<u32>,
    /// Structured whole-binary sweep: decompile every exception-table function
    /// (the readable analog of `--emit-direct` with no `--rva`). Native path only.
    pub all: bool,
    /// With `--all`: group functions BY USE into themed files in this directory
    /// (license.c / network.c / render.c / sim.c / runtime.c / other.c), keyed on
    /// the bound imports each function calls. Needs bound imports (detonation).
    pub group: Option<PathBuf>,
    /// With `--group`: decompile bodies for ONLY these categories (e.g.
    /// `other,runtime`). The manifest still classifies every function; this just
    /// skips writing bodies for the categories you did not ask for, so the buckets
    /// you want land immediately instead of queueing behind the rest. Empty = all.
    pub group_cats: Vec<String>,
    pub native: bool,
    pub original: Option<PathBuf>,
    pub probe: bool,
    pub instruction_limit: usize,
    /// Output dialect: "c" (default) or "rust".
    pub dialect: String,
    /// Fold level: "named" (default) or "proven".
    pub fold: String,
    /// RECOMPILABLE path: faithful in-order x86->C translation.
    pub emit_direct: bool,
    /// Max functions in the direct-recompile call-closure.
    pub closure_limit: usize,
    /// Dynamic assist: detonate in the contained emulator to capture the concrete
    /// VIP after VM_ENTER and seed it for entries whose VIP static recovery can't
    /// resolve (the VMP3 stack-switch / register-init case).
    pub dynamic: bool,
    /// With `dynamic`: resume the detonation from this post-init snapshot and drive
    /// the XPLM plugin lifecycle (instead of a from-scratch directed run), so an
    /// XPLM-plugin VM whose bootstrap needs a real environment is reached.
    pub snapshot: Option<PathBuf>,
    /// Whole-function devirt: recover each VM entry by whole-function abstract
    /// interpretation (vmpx_mutation::wholefn) -- trace-free VPC-sensitive symbolic
    /// emulation that bypasses the VM-IR, emitting the devirtualized return value(s)
    /// f(inputs). Experimental / unproven tier. Runs directly (does not require the
    /// parametric lift to fail first).
    pub wf: bool,
    /// Pure VM->x86 translation lane (fast): per target entry, recover the VM CFG
    /// (cfg-converge + indirect-on-unresolved, so loops close and unresolved
    /// transfers lower to indirect dispatch) and run `translate_vm_cfg` +
    /// `vmpx_recompile::compile`. Translates the dispatch MECHANISM rather than
    /// resolving opaque targets, so a runtime-indexed VM access becomes faithful
    /// x86 in-line instead of a static stall. No `auto` pipeline.
    pub translate: bool,
}

/// Auto-detect and devirtualize every native FP island in `pe`, lifting each to
/// clean C. Returns the concatenated C (one `fp_island_<rva>` per island) and a
/// one-line summary, or `None` when no island is present.
pub fn devirt_fp_islands(pe: &PeImage<'_>) -> Option<String> {
    let (tramp, starts) = vmpx_disasm::find_fp_islands(pe);
    let tramp = tramp?;
    if starts.is_empty() {
        return None;
    }
    let mut out = String::new();
    out.push_str(&format!(
        "// {} native FP island(s); VM-reentry trampoline {:#x}\n",
        starts.len(),
        tramp
    ));
    for start in starts {
        match vmpx_disasm::lift_fp_island(pe, start, 4000) {
            Ok(r) => {
                out.push_str(&format!(
                    "\n// island @ {:#x}: modeled={} roundtrips={}{}\n",
                    r.start.0,
                    r.modeled,
                    r.skipped_roundtrips,
                    r.refused
                        .as_ref()
                        .map_or(String::new(), |(va, w)| format!(" REFUSED@{va:#x}:{w}"))
                ));
                out.push_str(&r.c_source);
            }
            Err(e) => out.push_str(&format!("\n// island @ {:#x}: lift error {e:?}\n", start.0)),
        }
    }
    Some(out)
}

/// Import slots from the image's own import directory, so the decompiler can
/// name an IAT address instead of printing it, and label what the import
/// reaches (network, licensing, anti-debug, dynamic loading).
fn image_symbols(pe: &PeImage<'_>) -> vmpx_decompile::symbols::Symbols {
    let report = pe.report();
    let image_base = report.optional.image_base.0;
    let mut symbols = vmpx_decompile::symbols::Symbols::from_imports(
        image_base,
        report.imports.iter().map(|module| {
            (
                module.name.clone(),
                module
                    .entries
                    .iter()
                    .map(|entry| (entry.iat_rva.0, entry.name.clone()))
                    .collect::<Vec<_>>(),
            )
        }),
    );
    // A recovered code address is usually a tail-call to another export; name it.
    if let Some(exports) = report.exports.as_ref() {
        symbols.set_functions(
            exports
                .symbols
                .iter()
                .filter_map(|sym| {
                    let name = sym.name.as_ref()?;
                    Some((image_base + u64::from(sym.rva.0), short_name(name)))
                })
                .collect(),
        );
    }
    symbols
}

pub(crate) fn run(o: Options) -> Result<()> {
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(move || go(&o))
        .context("spawn")?
        .join()
        .map_err(|_| anyhow::anyhow!("worker panicked"))?
}

fn go(o: &Options) -> Result<()> {
    vmpx_decompile::readable::set_dialect(match o.dialect.as_str() {
        "" | "c" => None,
        d => Some(d.to_owned()),
    });
    let bytes = if vmpx_vm::native_exec_enabled() {
        // --nativeexec: decompile the NATIVELY-unpacked/decrypted image (the
        // target's own loader self-decrypts) instead of the on-disk input.
        let dump = o.input.with_extension("native_dump.bin");
        crate::native_exec::native_mapped_image(&o.input, &dump)
            .context("native-dump of decompile input")?
    } else {
        std::fs::read(&o.input).context("read input")?
    };
    if o.native {
        return native(o, &bytes);
    }
    // Dynamic assist: run the contained software emulator to capture the concrete
    // VIP after VM_ENTER (static can't resolve the VIP in rdi when the VM switches
    // stacks / inits registers from stack slots), and seed it so register-pushing
    // entry stubs whose VIP static analysis leaves as `None` get a concrete start.
    if o.dynamic {
        // Direct the detonation at the function being decoded: an activation-gated VM
        // (license reply, etc.) is never reached by a generic OEP run, but its handler
        // table is stack-relative (built in its own per-call bootstrap), so starting at
        // the entry lets the bootstrap build the table and run the VM. Args are garbage,
        // but VMProtect dispatch is control-flow (data-independent), so the observed
        // dispatch edges are valid. First `--rva` seeds the directed entry.
        seed_from_detonation(&o.input, &bytes, o.rvas.first().copied(), o.snapshot.as_deref());
    }
    let mapped = crate::equiv_gate::load_pe(&bytes)?;
    let pe = PeImage::parse(&mapped).context("image failed reparse")?;
    let symbols = pe.report().exports.map(|e| e.symbols).unwrap_or_default();
    // (full symbol, short C-identifier name, stub rva)
    let mut targets: Vec<(String, String, u32)> = Vec::new();
    for sym in symbols {
        let Some(name) = sym.name.clone() else {
            continue;
        };
        if !o.only.is_empty() && !o.only.contains(&name) {
            continue;
        }
        match crate::diff_original::resolve_stub(&pe, &mapped, sym.rva.0) {
            Ok(stub) => {
                let short = short_name(&name);
                targets.push((name, short, stub));
            }
            Err(why) => println!("// {name}: not a virtualized user function ({why})"),
        }
    }
    for rva in &o.rvas {
        targets.push((format!("vm_{rva:x}"), format!("vm_{rva:x}"), *rva));
    }
    // Translate lane also recovers the native FP islands: VMProtect keeps floating
    // point NATIVE and threads it through VM round-trips, so the per-entry VM
    // translation below never contains it. Emit the devirtualized FP math once.
    if o.translate {
        if let Some(c) = devirt_fp_islands(&pe) {
            println!("// ==== native FP islands (the float computation)\n{c}");
        }
    }
    for (full, short, stub) in targets {
        // Keep the full mangled symbol in a comment; use the short readable name
        // as the function identifier.
        if full == short {
            println!("// ==== {short} [{stub:#x}]");
        } else {
            println!("// ==== {short} [{stub:#x}]  ({full})");
        }
        if o.translate {
            translate_entry(&pe, &mapped, stub);
            println!();
            continue;
        }
        if o.wf {
            // Explicit whole-function devirt: run the engine directly.
            whole_function_fallback(o, &pe, &short, stub);
            println!();
        } else {
            match vm_one(o, &pe, &short, stub) {
                Ok(()) => {}
                Err(e) => {
                    println!("// {short}: {e}");
                    whole_function_fallback(o, &pe, &short, stub);
                    println!();
                }
            }
        }
    }
    Ok(())
}

/// Experimental fallback when the parametric per-handler lift refuses: recover the
/// function by whole-function abstract-interpretation (vmpx_mutation::wholefn) --
/// trace-free VPC-sensitive symbolic emulation that bypasses the VM-IR, emitting the
/// devirtualized return value(s) as a function of the inputs. Gated behind the
/// multi-stage/best-effort flag; unproven tier; bounded + panic-isolated.
fn whole_function_fallback(o: &Options, pe: &PeImage<'_>, short: &str, stub: u32) {
    if !o.wf && !vmpx_vm::symbolic_hook::multi_stage_codec_enabled() {
        return;
    }
    // STATIC dispatch oracle: read VMProtect's stack-relative handler table with
    // the follower and seed wf's `symbolic_hook` (the same channel a --dynamic
    // detonation uses), so wf resolves dispatches it otherwise can't -- no run.
    // Only when no detonation oracle is already installed.
    let seeded_here = if vmpx_vm::symbolic_hook::has_dispatch_oracle() {
        0
    } else {
        let opts = vmpx_disasm::FollowOptions {
            collect_roles: true,
            max_steps: 800_000,
            ..Default::default()
        };
        let edges = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            vmpx_disasm::resolve_dispatch_oracle(pe, pe.data(), stub, &opts)
        }))
        .unwrap_or_default();
        let n = edges.len();
        if n > 0 {
            if std::env::var_os("VMPX_FOLLOW_DEBUG").is_some() {
                eprintln!("[wf-seed] {short}: follower resolved {n} dispatch site(s) -> oracle");
            }
            vmpx_vm::symbolic_hook::set_dispatch_oracle(edges);
        }
        n
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        vmpx_mutation::wholefn::devirt_whole_function_auto(pe, Rva(stub), None, 8_000)
    }));
    if seeded_here > 0 {
        vmpx_vm::symbolic_hook::clear_dispatch_oracle();
    }
    match result {
        Ok(r) if !r.exits.is_empty() => {
            println!("// {short}: whole-function devirt fallback (experimental, unproven):");
            print!("{}", r.pseudocode);
        }
        Ok(r) => {
            println!(
                "// {short}: whole-function devirt reached {} CFG nodes but no VM exit:",
                r.cfg_nodes
            );
            print!("{}", r.pseudocode);
        }
        Err(_) => println!("// {short}: whole-function devirt fallback panicked"),
    }
}

/// Fast pure VM->x86 translation of one entry: recover the VM CFG with the
/// translation levers (cfg-converge so loops close on (VIP,key); indirect-on-
/// unresolved so an unresolved/opaque transfer lowers to an indirect dispatch
/// instead of stalling), then `translate_vm_cfg` + `compile`. No `auto`
/// pipeline. Translates the dispatch MECHANISM, so a runtime-indexed VM access
/// is emitted as faithful x86 rather than requiring static resolution.
/// Writes a compact, human-readable listing of the recovered VM CFG: per block,
/// its address/exit/boundary, any native-call selector layout, and the decoded
/// handler stream (semantic, operand, vsp_delta, widths); then the edges.
fn dump_vm_cfg(cfg: &vmpx_vm::VmCfg, path: &str) {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "VM CFG entry={:#x} blocks={} edges={} complete={} stalls={}",
        cfg.entry.0,
        cfg.blocks.len(),
        cfg.edges.len(),
        cfg.is_complete(),
        cfg.stalls.len()
    );
    // Index blocks by address for stable L# labels matching recovery order.
    let order: Vec<_> = cfg.blocks.keys().copied().collect();
    let label = |va: vmpx_pe::Va| {
        order
            .iter()
            .position(|k| *k == va)
            .map_or_else(|| format!("{:#x}", va.0), |i| format!("L{i}"))
    };
    for (i, (va, b)) in cfg.blocks.iter().enumerate() {
        let _ = writeln!(
            s,
            "\nL{i} @ {:#x}  exit={:?}  boundary={}  instrs={}",
            va.0,
            b.exit,
            b.boundary_handler
                .map_or_else(|| "-".to_owned(), |h| format!("{:#x}", h.0)),
            b.instructions.len()
        );
        if let Some(nc) = &b.native_call {
            let _ = writeln!(
                s,
                "   native_call: selector={} vsp_delta={} target@vsp+{} reg_args={:?} stack_args={:?}",
                nc.selector,
                nc.vsp_delta,
                nc.target_stack_offset,
                nc.register_argument_offsets,
                nc.stack_argument_offsets
            );
        }
        if let Some(ex) = &b.vm_exit {
            let _ = writeln!(s, "   vm_exit: {ex:?}");
        }
        for (j, ins) in b.instructions.iter().enumerate() {
            let op = ins
                .operand
                .map_or_else(String::new, |o| format!(" op={o:#x}"));
            let vd = ins
                .vsp_delta
                .map_or_else(String::new, |d| format!(" vsp_delta={d}"));
            let iw = ins
                .input_width
                .map_or_else(String::new, |w| format!(" iw={w:?}"));
            let ow = ins
                .operation_width
                .map_or_else(String::new, |w| format!(" ow={w:?}"));
            // Skip pure VM-internal dispatch noise to keep the listing readable.
            if matches!(ins.semantic, vmpx_vm::VmHandlerSemantic::Dispatch) {
                continue;
            }
            let _ = writeln!(s, "   {j:3} {:?}{op}{vd}{iw}{ow}", ins.semantic);
        }
    }
    let _ = writeln!(s, "\nedges:");
    for e in &cfg.edges {
        let _ = writeln!(
            s,
            "   {} -> {}  ({:?})",
            label(e.from),
            label(e.to),
            e.kind
        );
    }
    for st in &cfg.stalls {
        let _ = writeln!(s, "stall @ {:#x}: {}", st.block.0, st.reason);
    }
    let _ = std::fs::write(path, s);
}

/// Bridge a recovered `NativeExpr` to a `vmpx_vm::Expr` (what the SMT gate
/// consumes). Returns `None` for an intrinsic (flag ops the gate does not model)
/// or a construction error -- a conservative bail that just skips simplification.
#[cfg(feature = "smt-z3")]
fn bridge_expr(e: &vmpx_disasm::NativeExpr) -> Option<vmpx_vm::Expr> {
    use vmpx_disasm::{BinOp, NativeNode, Resize, UnOp, Width};
    use vmpx_vm::{BinaryOp, BitWidth, Expr, ResizeOp, UnaryOp};
    let bw = |w: Width| match w {
        Width::W8 => BitWidth::W8,
        Width::W16 => BitWidth::W16,
        Width::W32 => BitWidth::W32,
        Width::W64 => BitWidth::W64,
    };
    Some(match e.node() {
        NativeNode::Const { width, value } => Expr::constant(bw(*width), *value),
        NativeNode::Input { width, name } => Expr::register(bw(*width), name.clone()),
        NativeNode::Load { width, address } => Expr::load(bw(*width), bridge_expr(address)?),
        NativeNode::Unary { op, value } => {
            let o = match op {
                UnOp::Not => UnaryOp::Not,
                UnOp::Neg => UnaryOp::Neg,
            };
            Expr::unary(o, bridge_expr(value)?)
        }
        NativeNode::Binary { op, left, right } => {
            let o = match op {
                BinOp::Add => BinaryOp::Add,
                BinOp::Sub => BinaryOp::Sub,
                BinOp::Mul => BinaryOp::Mul,
                BinOp::And => BinaryOp::And,
                BinOp::Or => BinaryOp::Or,
                BinOp::Xor => BinaryOp::Xor,
                BinOp::Shl => BinaryOp::Shl,
                BinOp::Shr => BinaryOp::Shr,
                BinOp::Sar => BinaryOp::Sar,
                BinOp::Rol => BinaryOp::Rol,
                BinOp::Ror => BinaryOp::Ror,
            };
            Expr::binary(o, bridge_expr(left)?, bridge_expr(right)?).ok()?
        }
        NativeNode::Resize { kind, width, value } => {
            let o = match kind {
                Resize::Truncate => ResizeOp::Truncate,
                Resize::ZeroExtend => ResizeOp::ZeroExtend,
                Resize::SignExtend => ResizeOp::SignExtend,
            };
            Expr::resize(o, bw(*width), bridge_expr(value)?).ok()?
        }
        NativeNode::Intrinsic { .. } => return None,
    })
}

/// SMT-verified algebraic collapse of a bitwise gate over up to 3 variables
/// (VMProtect's per-byte NOR/NAND/XOR gates). A bitwise `f` equals its algebraic
/// normal form `XOR_{s⊆vars} (coeff[s] & AND_{j∈s} var_j)`, with the per-bit
/// coefficients recovered by a GF(2) Mobius transform over the `2^k` corner
/// evaluations (exact `eval`). z3 then PROVES the candidate equivalent before we
/// accept it, so the output stays sound: a non-bitwise or >3-var `f` fails the
/// proof (or is skipped) and is left in CSE form.
#[cfg(feature = "smt-z3")]
fn smt_simplify(e: &vmpx_disasm::NativeExpr) -> Option<vmpx_disasm::NativeExpr> {
    use vmpx_disasm::{Algebra, BinOp, NativeAlgebra, NativeExpr, NativeNode};
    use vmpx_verify::{Verdict, smt::SmtGate};
    // Collect distinct Input leaves; bail on Load/Intrinsic (not a pure bitwise
    // function of registers/temps).
    fn walk(e: &NativeExpr, names: &mut std::collections::BTreeSet<String>, ok: &mut bool) {
        match e.node() {
            NativeNode::Input { name, .. } => {
                names.insert(name.clone());
            }
            NativeNode::Load { .. } | NativeNode::Intrinsic { .. } => *ok = false,
            NativeNode::Const { .. } => {}
            NativeNode::Unary { value, .. } | NativeNode::Resize { value, .. } => walk(value, names, ok),
            NativeNode::Binary { left, right, .. } => {
                walk(left, names, ok);
                walk(right, names, ok);
            }
        }
    }
    let mut names = std::collections::BTreeSet::new();
    let mut ok = true;
    walk(e, &mut names, &mut ok);
    let vars: Vec<String> = names.into_iter().collect();
    let k = vars.len();
    if !ok || k == 0 || k > 3 {
        return None;
    }
    let w = e.width();
    let mask = w.mask();
    // Evaluate f at every corner of the k-dim {0,mask} hypercube.
    let corner = |c: usize| -> Option<u64> {
        e.eval(
            &|n: &str| {
                vars.iter()
                    .position(|v| v == n)
                    .map_or(0, |j| if (c >> j) & 1 == 1 { mask } else { 0 })
            },
            &|_, _| 0,
        )
    };
    let mut coeff: Vec<u64> = (0..(1usize << k)).map(corner).collect::<Option<_>>()?;
    // GF(2) Mobius transform -> per-bit algebraic-normal-form coefficients: if f
    // is bitwise, `f = XOR_s ( coeff[s] & AND_{j in s} var_j )` exactly.
    for j in 0..k {
        for s in 0..(1usize << k) {
            if (s >> j) & 1 == 1 {
                coeff[s] ^= coeff[s ^ (1 << j)];
            }
        }
    }
    let alg = NativeAlgebra;
    let mut cand = alg.constant(w, coeff[0] & mask); // s = empty set: the constant term
    for s in 1..(1usize << k) {
        let m = coeff[s] & mask;
        if m == 0 {
            continue;
        }
        // AND of the variables in subset s.
        let mut prod: Option<vmpx_disasm::NativeExpr> = None;
        for (j, v) in vars.iter().enumerate() {
            if (s >> j) & 1 == 1 {
                let xe = alg.input(w, v);
                prod = Some(match prod {
                    Some(p) => alg.binary(BinOp::And, p, xe).ok()?,
                    None => xe,
                });
            }
        }
        let term = alg.binary(BinOp::And, prod?, alg.constant(w, m)).ok()?;
        cand = alg.binary(BinOp::Xor, cand, term).ok()?;
    }
    let (eo, co) = (bridge_expr(e)?, bridge_expr(&cand)?);
    // max_bits=16: ≤16-bit var spaces verify by exhaustion, wider ones via z3.
    matches!(SmtGate.verify_bounded(&eo, &co, 16), Verdict::Proven).then_some(cand)
}

#[cfg(not(feature = "smt-z3"))]
fn smt_simplify(_e: &vmpx_disasm::NativeExpr) -> Option<vmpx_disasm::NativeExpr> {
    None
}

/// Sanitize a recovered leaf name (`rdi_in`, `cf_in`, `t3`, …) to a valid C id.
fn c_ident(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("_{s}")
    } else {
        s
    }
}

/// Emit a recovered `NativeExpr` as readable three-address C: every operation
/// becomes its own `uint64_t vN = …;` line (so no single unreadable mega-line),
/// with a structural memo so a shared sub-expression is computed once. Constants
/// and leaves stay inline. Width-sensitive ops use the prelude helpers so the C
/// matches the IR's fixed-width semantics exactly. Returns the atom/var for `e`.
fn render_c(
    e: &vmpx_disasm::NativeExpr,
    stmts: &mut Vec<String>,
    memo: &mut std::collections::HashMap<vmpx_disasm::NativeExpr, String>,
    ctr: &mut usize,
    inputs: &mut std::collections::BTreeSet<String>,
) -> String {
    use vmpx_disasm::{BinOp, NativeNode, Resize, UnOp};
    if let Some(v) = memo.get(e) {
        return v.clone();
    }
    match e.node() {
        NativeNode::Const { value, width } => return format!("UINT64_C(0x{:x})", width.truncate(*value)),
        NativeNode::Input { name, .. } => {
            let id = c_ident(name);
            inputs.insert(id.clone());
            return id;
        }
        _ => {}
    }
    let w = e.width().bits();
    let rhs = match e.node() {
        NativeNode::Load { width, address } => {
            let a = render_c(address, stmts, memo, ctr, inputs);
            format!("mem_read{}({a})", width.bits())
        }
        NativeNode::Unary { op, value } => {
            let x = render_c(value, stmts, memo, ctr, inputs);
            match op {
                UnOp::Not => format!("not_({x}, {w})"),
                UnOp::Neg => format!("neg_({x}, {w})"),
            }
        }
        NativeNode::Binary { op, left, right } => {
            let a = render_c(left, stmts, memo, ctr, inputs);
            let b = render_c(right, stmts, memo, ctr, inputs);
            match op {
                BinOp::And => format!("({a} & {b})"),
                BinOp::Or => format!("({a} | {b})"),
                BinOp::Xor => format!("({a} ^ {b})"),
                BinOp::Add => format!("add_({a}, {b}, {w})"),
                BinOp::Sub => format!("sub_({a}, {b}, {w})"),
                BinOp::Mul => format!("mul_({a}, {b}, {w})"),
                BinOp::Shl => format!("shl_({a}, {b}, {w})"),
                BinOp::Shr => format!("shr_({a}, {b}, {w})"),
                BinOp::Sar => format!("sar_({a}, {b}, {w})"),
                BinOp::Rol => format!("rol_({a}, {b}, {w})"),
                BinOp::Ror => format!("ror_({a}, {b}, {w})"),
            }
        }
        NativeNode::Resize { kind, width, value } => {
            let from = value.width().bits();
            let x = render_c(value, stmts, memo, ctr, inputs);
            match kind {
                Resize::Truncate => format!("trunc_({x}, {})", width.bits()),
                Resize::ZeroExtend => format!("trunc_({x}, {from})"),
                Resize::SignExtend => format!("sext_({x}, {from}, {})", width.bits()),
            }
        }
        NativeNode::Intrinsic { name, args, .. } => {
            let a: Vec<String> = args.iter().map(|g| render_c(g, stmts, memo, ctr, inputs)).collect();
            format!("intrin(\"{}\", {})", name, if a.is_empty() { "0".into() } else { a.join(", ") })
        }
        NativeNode::Const { .. } | NativeNode::Input { .. } => unreachable!(),
    };
    let v = format!("v{}", *ctr);
    *ctr += 1;
    stmts.push(format!("  uint64_t {v} = {rhs};"));
    memo.insert(e.clone(), v.clone());
    v
}

/// The fixed-width-semantics C prelude the emitted code relies on. Matches the
/// IR's `eval_binary`/`eval_resize` exactly (mathematical shifts: a count >=
/// width yields 0; rotates taken mod width). Memory and unknown intrinsics are
/// stubbed (the user keeps runtime VM-context reads as external): `mem_readN`
/// and `intrin` are weak stubs to override with the real context.
fn c_prelude() -> &'static str {
    "#include <stdint.h>\n#include <stdio.h>\n#include <stdarg.h>\n\
     static uint64_t MASK(unsigned w){return w>=64?~0ULL:((1ULL<<w)-1);}\n\
     static uint64_t not_(uint64_t x,unsigned w){return (~x)&MASK(w);}\n\
     static uint64_t neg_(uint64_t x,unsigned w){return ((uint64_t)(-(int64_t)x))&MASK(w);}\n\
     static uint64_t add_(uint64_t a,uint64_t b,unsigned w){return (a+b)&MASK(w);}\n\
     static uint64_t sub_(uint64_t a,uint64_t b,unsigned w){return (a-b)&MASK(w);}\n\
     static uint64_t mul_(uint64_t a,uint64_t b,unsigned w){return (a*b)&MASK(w);}\n\
     static uint64_t shl_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);return b>=w?0:((a<<b)&MASK(w));}\n\
     static uint64_t shr_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);return b>=w?0:(a>>b);}\n\
     static uint64_t sar_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);uint64_t s=(a>>(w-1))&1;uint64_t f=s?MASK(w):0;if(b>=w)return f;return ((a>>b)|(b?(f<<(w-b)):0))&MASK(w);}\n\
     static uint64_t rol_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);b%=w;return b?(((a<<b)|(a>>(w-b)))&MASK(w)):a;}\n\
     static uint64_t ror_(uint64_t a,uint64_t b,unsigned w){a&=MASK(w);b%=w;return b?(((a>>b)|(a<<(w-b)))&MASK(w)):a;}\n\
     static uint64_t trunc_(uint64_t x,unsigned w){return x&MASK(w);}\n\
     static uint64_t sext_(uint64_t x,unsigned from,unsigned to){x&=MASK(from);uint64_t s=(x>>(from-1))&1;if(s)x|=~MASK(from);return x&MASK(to);}\n\
     /* runtime VM-context memory: OPAQUE (volatile) so an optimizer keeps every\n\
        load and the computation around it instead of folding it to a constant --\n\
        override these to run against real context. */\n\
     uint64_t VMPX_CTX = 0;\n\
     __attribute__((noinline)) uint64_t mem_read8(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xff; }\n\
     __attribute__((noinline)) uint64_t mem_read16(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xffff; }\n\
     __attribute__((noinline)) uint64_t mem_read32(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v&0xffffffff; }\n\
     __attribute__((noinline)) uint64_t mem_read64(uint64_t a){ volatile uint64_t v=VMPX_CTX^a; return v; }\n\
     __attribute__((noinline)) uint64_t intrin(const char*n,...){ volatile uint64_t v=(uint64_t)(uintptr_t)n; return v&1; }\n"
}

/// Emit the whole recovered VM function as a standalone, readable C translation
/// unit: prelude + the SSA temp definitions + the virtual-instruction stream
/// (one computed `push` per line), each decomposed to three-address form.
fn emit_c_function(fb: &vmpx_disasm::FollowerBootstrap, rva: u32, as_dll: bool) -> String {
    let mut out = String::new();
    out.push_str(c_prelude());
    let mut memo: std::collections::HashMap<vmpx_disasm::NativeExpr, String> = std::collections::HashMap::new();
    let mut inputs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut ctr = 0usize;
    // Emit the temp definitions first (creation order == dependency order).
    let mut temp_body = String::new();
    for (name, def) in &fb.widen_defs {
        let def = smt_simplify(def).unwrap_or_else(|| def.clone());
        let mut stmts = Vec::new();
        let v = render_c(&def, &mut stmts, &mut memo, &mut ctr, &mut inputs);
        for s in &stmts {
            temp_body.push_str(s);
            temp_body.push('\n');
        }
        let id = c_ident(name);
        temp_body.push_str(&format!("  uint64_t {id} = {v};\n"));
        // Later exprs reference this temp as an `Input{{name: t_N}}`, which
        // render_c already emits as the identifier `t_N` -- no memo needed.
    }
    // Emit the virtual-instruction stream, sinking every pushed value to the
    // caller's `vm_out[]` (a volatile observable effect). Nothing is dead, so
    // gcc -O2 keeps and optimizes the WHOLE program instead of DCE-ing all but
    // the last push.
    let mut prog_body = String::new();
    for (i, (rva_i, expr)) in fb.push_exprs.iter().enumerate() {
        let mut stmts = Vec::new();
        let v = render_c(expr, &mut stmts, &mut memo, &mut ctr, &mut inputs);
        for s in &stmts {
            prog_body.push_str(s);
            prog_body.push('\n');
        }
        prog_body.push_str(&format!("  vm_out[{i}] = {v}; // vip@{rva_i:#x}\n"));
    }
    let count = fb.push_exprs.len().max(1);
    // `t{N}` ids are defined as locals, so drop them from the input set.
    for (name, _) in &fb.widen_defs {
        inputs.remove(&c_ident(name));
    }
    let mut params: Vec<String> = inputs.iter().map(|n| format!("uint64_t {n}")).collect();
    params.push("volatile uint64_t *vm_out".to_string());
    out.push_str(&format!("\n/* {} virtual instructions; writes each pushed value to vm_out[] */\n", fb.push_exprs.len()));
    let export = if as_dll { "__declspec(dllexport) " } else { "" };
    out.push_str(&format!("{export}void vm_{rva:x}({}) {{\n", params.join(", ")));
    out.push_str("  // ---- recovered SSA temporaries ----\n");
    out.push_str(&temp_body);
    out.push_str("  // ---- virtual-instruction stream (observable pushes) ----\n");
    out.push_str(&prog_body);
    out.push_str("}\n");
    if !as_dll {
        // main() runs it and XOR-reduces the whole output array, so the entire
        // recovered program is live end-to-end (gcc cannot fold any of it away).
        let args: Vec<&str> = inputs.iter().map(|_| "0").collect();
        let call_args = if args.is_empty() {
            "out".to_string()
        } else {
            format!("{}, out", args.join(", "))
        };
        out.push_str(&format!(
            "\nint main(void) {{\n  static volatile uint64_t out[{count}];\n  vm_{rva:x}({call_args});\n  \
             uint64_t cksum = 0;\n  for (unsigned i = 0; i < {count}; i++) cksum ^= out[i];\n  \
             printf(\"vm_{rva:x}: {} pushes, cksum=%016llx\\n\", (unsigned long long)cksum);\n  return 0;\n}}\n",
            fb.push_exprs.len()
        ));
    }
    out
}

/// The gcc-optimize round-trip pass the user asked for: emit the recovered C,
/// compile it at gcc `-O<level>` (gcc does whole-function CSE / copy-prop / DCE /
/// strength reduction / algebraic cleanup), then RE-DECOMPILE the optimized
/// binary with our own native lifter in the requested `dialect`. gcc is the
/// optimizer; `emit_direct` reads its work back as clean source.
fn reopt_pass(c_source: &str, rva: u32, opt_level: u32, dialect: &str) -> Result<String, String> {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("vmpx_reopt_{}_{rva:x}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("tmpdir: {e}"))?;
    let cfile = dir.join("vm.c");
    let dll = dir.join("vm.dll");
    std::fs::write(&cfile, c_source).map_err(|e| format!("write c: {e}"))?;
    let out = Command::new("gcc")
        .args(["-std=c11", &format!("-O{opt_level}"), "-w", "-shared", "-fno-asynchronous-unwind-tables", "-o"])
        .arg(&dll)
        .arg(&cfile)
        .output()
        .map_err(|e| format!("spawn gcc (is it on PATH?): {e}"))?;
    if !out.status.success() {
        return Err(format!("gcc -O{opt_level} failed:\n{}", String::from_utf8_lossy(&out.stderr)));
    }
    let bytes = std::fs::read(&dll).map_err(|e| format!("read dll: {e}"))?;
    let pe = vmpx_pe::PeImage::parse(&bytes).map_err(|e| format!("parse dll: {e:?}"))?;
    let want = format!("vm_{rva:x}");
    let sym_rva = pe
        .report()
        .exports
        .and_then(|e| {
            e.symbols
                .iter()
                .find(|s| s.name.as_deref() == Some(want.as_str()))
                .map(|s| s.rva.0)
        })
        .ok_or_else(|| format!("export {want} not found in gcc dll"))?;
    vmpx_decompile::readable::set_dialect(match dialect {
        "" | "c" => None,
        d => Some(d.to_owned()),
    });
    // Only the seed (vm_) function -- not the DLL's CRT/helper closure.
    let opts = vmpx_decompile::direct::DirectOptions { closure_limit: 1, max_insns: 200_000, all: false };
    let unit = vmpx_decompile::direct::emit_direct(&pe, &bytes, sym_rva, opts)?;
    Ok(unit.text)
}

/// THREADED ENGINE: follow the VM by EXECUTION (the follower threads through the
/// shared-dispatcher handlers the static walk cannot), recovering the virtual
/// instruction stream one handler at a time. For VMs (VMProtect's own 3.12 GUI)
/// whose handlers all return to one dispatcher via encrypted computed jumps --
/// the structure the static `recover_vm_cfg` is not built for.
fn threaded_entry(pe: &PeImage<'_>, data: &[u8], stub: u32) {
    use iced_x86::{Mnemonic, OpKind, Register};
    let Some(fb) = vmpx_disasm::follower_bootstrap_trace(pe, data, stub, 4_000_000) else {
        println!("// threaded: follower reached no VM dispatch from {stub:#x}");
        return;
    };
    // VMPX_EMIT_C: emit the recovered function as readable three-address C.
    // With VMPX_REOPT=<0-3> also run the gcc-optimize round-trip pass: compile
    // the C at that -O level and re-decompile gcc's optimized output in
    // VMPX_DIALECT (c|rust|pseudo). That IS the requested output -- stop here.
    if std::env::var_os("VMPX_EMIT_C").is_some() {
        if let Ok(lvl) = std::env::var("VMPX_REOPT") {
            let level: u32 = lvl.trim().parse().unwrap_or(2).min(3);
            let dialect = std::env::var("VMPX_DIALECT").unwrap_or_else(|_| "c".to_string());
            let csrc = emit_c_function(&fb, stub, true);
            match reopt_pass(&csrc, stub, level, &dialect) {
                Ok(text) => {
                    println!("// re-decompiled after gcc -O{level} ({dialect}):");
                    print!("{text}");
                }
                Err(e) => println!("// reopt pass failed: {e}"),
            }
        } else {
            print!("{}", emit_c_function(&fb, stub, false));
        }
        return;
    }
    let vsp_full = fb.vsp.clone().unwrap_or_default();
    // The follower renders VSP as "rbp (0x..->0x..)"; keep just the register.
    let vsp = vsp_full
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    println!(
        "// ==== threaded VM @ {stub:#x}  ({} virtual instr(s) followed; VSP={})",
        fb.dispatch_log.len(),
        if vsp.is_empty() { "?" } else { &vsp }
    );
    // Classify one handler from its native body: the VM-stack memory effect
    // (writes/reads at the VSP-relative operand stack) + the arithmetic it folds,
    // skipping the key-schedule / VIP-advance / push-ret dispatch junk.
    let classify = |handler: u64| -> String {
        let Ok(hr) = u32::try_from(handler.wrapping_sub(pe.optional.image_base.0)) else {
            return "?".to_owned();
        };
        let vspreg = vsp.to_ascii_uppercase();
        let mut rva = vmpx_pe::Rva(hr);
        let (mut loads, mut stores, mut ops) = (0u32, 0u32, Vec::new());
        for _ in 0..64 {
            let Ok(di) = vmpx_disasm::decode_one(pe, rva) else { break };
            let ins = di.instruction;
            if matches!(ins.flow_control(), iced_x86::FlowControl::Return) {
                break;
            }
            let mem_on_vsp = ins.memory_base() != Register::None
                && format!("{:?}", ins.memory_base()).to_ascii_uppercase() == vspreg;
            if mem_on_vsp {
                if ins.op0_kind() == OpKind::Memory {
                    stores += 1;
                } else {
                    loads += 1;
                }
            }
            match ins.mnemonic() {
                Mnemonic::Add | Mnemonic::Sub | Mnemonic::Mul | Mnemonic::Imul | Mnemonic::And
                | Mnemonic::Or | Mnemonic::Div | Mnemonic::Idiv
                    if ops.len() < 4 =>
                {
                    ops.push(format!("{:?}", ins.mnemonic()).to_lowercase());
                }
                _ => {}
            }
            match di.next_rva() {
                Some(n) => rva = n,
                None => break,
            }
        }
        format!(
            "pop={loads} push={stores}{}",
            if ops.is_empty() {
                String::new()
            } else {
                format!(" alu=[{}]", ops.join(","))
            }
        )
    };
    let mut distinct = std::collections::BTreeSet::new();
    for (i, (rva, dreg, snap)) in fb.dispatch_log.iter().enumerate() {
        let handler = snap
            .iter()
            .find(|(n, _)| n == dreg)
            .and_then(|(_, v)| *v);
        if let Some(h) = handler {
            distinct.insert(h);
        }
        // The value THIS handler pushes = the VM-stack top at the NEXT dispatch.
        // That symbolic expression (its top-level op over the popped operands) is
        // the handler's recovered semantic.
        let pushed = fb
            .stack_log
            .get(i + 1)
            .and_then(|(_, cells)| cells.first())
            .filter(|s| !s.is_empty());
        println!(
            "//  [{i:3}] vip@{:#010x} -> handler {} : {}{}",
            rva,
            handler.map_or_else(|| "symbolic".to_owned(), |h| format!("{h:#x}")),
            handler.map_or_else(String::new, classify),
            pushed.map_or_else(String::new, |s| format!("  => push {s}")),
        );
    }
    println!("// threaded: {} distinct handler(s)", distinct.len());
    if !fb.widen_defs.is_empty() {
        let mut collapsed = 0usize;
        println!(
            "// ---- SSA temp definitions ({} abstracted values; each `t{{N}}` above expands to) ----",
            fb.widen_defs.len()
        );
        for (name, def) in &fb.widen_defs {
            let rendered = match smt_simplify(def) {
                Some(simple) => {
                    collapsed += 1;
                    vmpx_disasm::render_native_cse(&simple)
                }
                None => vmpx_disasm::render_native_cse(def),
            };
            println!("//   {name} = {rendered}");
        }
        if collapsed > 0 {
            println!("// ---- {collapsed} gate(s) SMT-collapsed to minimal bitwise form ----");
        }
    }
}

/// Follower emission fallback for the translate path. Run the symbolic follower
/// from `stub`; if it recovered MORE virtual instructions than the static walk
/// did (`min_ops`), emit its program (through the gcc round-trip under VMPX_REOPT)
/// and return true. Returns false when the follower found nothing better, so the
/// caller keeps its static output / failure message. `VMPX_NO_FOLLOWER_FALLBACK`
/// disables it. This is the translate-first degradation: a VM whose per-handler
/// static extractor can't spec the handler forms (voices38's conditional /
/// polymorphic decode, or a dispatch the static walk can't recover at all) still
/// devirtualizes via execution, parameterized on its host live-ins.
fn try_follower_emit(pe: &PeImage<'_>, data: &[u8], stub: u32, min_ops: usize) -> bool {
    if std::env::var_os("VMPX_NO_FOLLOWER_FALLBACK").is_some() {
        return false;
    }
    let Some(fb) = vmpx_disasm::follower_bootstrap_trace(pe, data, stub, 4_000_000) else {
        return false;
    };
    if fb.push_exprs.len() <= min_ops {
        return false;
    }
    println!(
        "// translate: FOLLOWER fallback -> {} virtual instructions (static recovered {min_ops})",
        fb.push_exprs.len()
    );
    if let Ok(lvl) = std::env::var("VMPX_REOPT") {
        let level: u32 = lvl.trim().parse().unwrap_or(2).min(3);
        let dialect = std::env::var("VMPX_DIALECT").unwrap_or_else(|_| "c".to_string());
        let csrc = emit_c_function(&fb, stub, true);
        match reopt_pass(&csrc, stub, level, &dialect) {
            Ok(text) => {
                println!("// re-decompiled after gcc -O{level} ({dialect}):");
                print!("{text}");
            }
            Err(e) => println!("// reopt pass failed: {e}"),
        }
    } else {
        print!("{}", emit_c_function(&fb, stub, false));
    }
    true
}

fn translate_entry(pe: &PeImage<'_>, data: &[u8], stub: u32) {
    use vmpx_disasm::{FollowOptions, resolve_dispatch_oracle};
    use vmpx_vm::{
        EntryProfileRecoveryLimits, ObservedBranchTargets, ObservedRun, SymbolicExecutionLimits,
        VmCfgLimits, VmDiscoveryLimits, analyze_vm_entry_at, recover_vm_cfg,
        recover_vm_cfg_with_observed,
    };
    if std::env::var_os("VMPX_THREADED").is_some() {
        threaded_entry(pe, data, stub);
        return;
    }
    // Proper candidate with recovered bootstrap/seed (a bare literal fails
    // bootstrap recovery -- "no direct call target").
    let Some(entry) = analyze_vm_entry_at(pe, Rva(stub), VmDiscoveryLimits::default()) else {
        println!("// translate: not a recognizable VM entry at {stub:#x}");
        return;
    };
    println!(
        "// entry: requested_rva={:#x} resolved_rva={:#x} va={:#x} seed={:?} call_target={:?} bootstrap={:?}",
        stub, entry.rva.0, entry.va.0, entry.seed, entry.call_target, entry.bootstrap_rva
    );
    // Levers default ON (the converging/translation stance), each togglable
    // OFF via env for controlled recovery experiments.
    let off = |v: &str| std::env::var(v).as_deref() == Ok("0");
    let b = VmCfgLimits::default();
    let limits = VmCfgLimits {
        max_wall_time: Some(std::time::Duration::from_secs(120)),
        follow_cross_vm_section: !off("VMPX_X_CROSS"),
        cfg_converge: !off("VMPX_X_CONVERGE"),
        indirect_on_unresolved: !off("VMPX_X_INDIRECT"),
        entry: EntryProfileRecoveryLimits {
            symbolic: SymbolicExecutionLimits {
                serve_read_only_when_suppressed: !off("VMPX_X_SERVE_RO"),
                ..b.entry.symbolic
            },
            ..b.entry
        },
        ..b
    };
    // Recover the VM CFG. The proven static path first; if it CANNOT (the GUI's
    // bootstrap dispatch is ambiguous to the static tracer) or comes back
    // incomplete, let the FOLLOWER feed translate: execute the VM to resolve the
    // real dispatch edges, seed them as observed branch targets, and re-drive the
    // recovery -- replacing cfg-converge guesses with the follower's ground truth.
    let proven = recover_vm_cfg(pe, &entry, limits.clone());
    let cfg = match proven {
        Ok(c) if c.is_complete() => c,
        proven => {
            let opts = FollowOptions { collect_roles: true, ..Default::default() };
            let edges = resolve_dispatch_oracle(pe, data, entry.rva.0, &opts);
            let fed = (!edges.is_empty()).then(|| {
                let run = ObservedRun {
                    branch_targets: ObservedBranchTargets::from_sites(edges),
                    ..Default::default()
                };
                recover_vm_cfg_with_observed(pe, &entry, limits, &run)
            });
            match (fed, proven) {
                (Some(Ok(c)), _) => {
                    println!("// translate: follower-fed CFG (dispatch resolved by execution)");
                    c
                }
                (_, Ok(c)) => c, // proven succeeded but was incomplete; still usable
                (Some(Err(e2)), Err(e1)) => {
                    if try_follower_emit(pe, data, stub, 0) {
                        return;
                    }
                    println!("// translate: VM CFG recovery failed (proven: {e1:?}; follower-fed: {e2:?})");
                    return;
                }
                (None, Err(e1)) => {
                    if try_follower_emit(pe, data, stub, 0) {
                        return;
                    }
                    println!("// translate: VM CFG recovery failed: {e1:?} (follower found no dispatch edges)");
                    return;
                }
            }
        }
    };
    println!(
        "// translate: CFG blocks={} complete={}",
        cfg.blocks.len(),
        cfg.is_complete()
    );
    if let Ok(path) = std::env::var("VMPX_DUMP_CFG") {
        dump_vm_cfg(&cfg, &path);
        println!("// dumped recovered VM CFG to {path}");
    }
    // Translate-first degradation: when the static walk gets essentially nowhere
    // (one stalled block, incomplete) the VM is one whose per-handler static
    // extractor can't spec the handler forms (e.g. voices38's conditional /
    // polymorphic-decode handlers). Fall back to the FOLLOWER's observed program:
    // it threads every handler by execution and emits the whole executed path
    // (far more than the stalled block's few ops). VMPX_REOPT runs the gcc -O
    // round-trip on it; VMPX_NO_FOLLOWER_FALLBACK forces the static-only output.
    // "Got nowhere" = the walk decoded essentially no VM instructions (a lone
    // stalled/empty block, which the completeness flag can still mislabel as
    // complete) OR stalled outright.
    let static_vm_ops: usize = cfg.blocks.values().map(|b| b.instructions.len()).sum();
    let static_inadequate =
        static_vm_ops < 4 || (!cfg.is_complete() && cfg.blocks.len() <= 1);
    if static_inadequate && try_follower_emit(pe, data, stub, static_vm_ops) {
        return;
    }
    let func = match vmpx_vmlift::translate_vm_cfg(&cfg) {
        Ok(f) => f,
        Err(e) => {
            // The per-op translator only knows the hardcoded `VmHandlerSemantic`
            // variants, so an unrecognized / mutated / fused handler refuses the
            // whole function. Route it to the FOLLOWER's generic lift, which
            // executes every handler's own native body symbolically (no semantic
            // catalogue) and emits the whole function. This is the Phase-3 escape
            // from the hardcoded-handler catalogue.
            if try_follower_emit(pe, data, stub, 0) {
                return;
            }
            println!("// translate: translate-refused: {e:?}");
            return;
        }
    };
    match vmpx_recompile::compile(&func, vmpx_recompile::CodeAddress(0x1000)) {
        Ok(compiled) => println!(
            "// translate: OK ops={} x86_bytes={}",
            func.operations.len(),
            compiled.bytes.len()
        ),
        Err(e) => println!("// translate: encode-refused: {e:?}"),
    }
    // DCE + fold the interpreter overhead away (the user's "then dce
    // everything else, then optimise"). Observable effects stay volatile, so
    // this collapses the VM dispatch machinery without touching the real work.
    match vmpx_vmlift::optimize_function(&func) {
        Ok((opt, stats)) => {
            println!(
                "// optimise: ops {}->{} ({} rewrites)",
                stats.operations_before, stats.operations_after, stats.rewrites
            );
            match vmpx_recompile::compile(&opt, vmpx_recompile::CodeAddress(0x1000)) {
                Ok(c) => println!("// optimise: OK x86_bytes={}", c.bytes.len()),
                Err(e) => println!("// optimise: encode-refused: {e:?}"),
            }
        }
        Err(e) => println!("// optimise: refused: {e:?}"),
    }
    // Static CFG-shape probe: is the translated function loop-free? `evaluate_ir`
    // (whole-function symbolic thread, the real VM-dissolving lever) hangs on an
    // unguarded back-edge, so measure before attempting it.
    {
        use vmpx_recompile::Operation;
        let mut label_index = std::collections::HashMap::new();
        for (i, op) in func.operations.iter().enumerate() {
            if let Operation::Label(l) = op {
                label_index.insert(l.0, i);
            }
        }
        let (mut back_edges, mut branches, mut indirect) = (0usize, 0usize, 0usize);
        for (i, op) in func.operations.iter().enumerate() {
            match op {
                Operation::Jump(l) | Operation::BranchIf { target: l, .. } => {
                    if matches!(op, Operation::BranchIf { .. }) {
                        branches += 1;
                    }
                    if label_index.get(&l.0).is_some_and(|&t| t <= i) {
                        back_edges += 1;
                    }
                }
                Operation::JumpToAddress(_) => indirect += 1,
                _ => {}
            }
        }
        println!(
            "// shape: labels={} branches={} back_edges={} indirect_terminators={}",
            label_index.len(),
            branches,
            back_edges,
            indirect
        );
        // Back-edge target histogram: a few hot targets => leftover interpreter
        // dispatcher loop (dispatch not resolved); many distinct targets =>
        // genuine algorithm loops.
        let mut hist: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for (i, op) in func.operations.iter().enumerate() {
            if let Operation::Jump(l) | Operation::BranchIf { target: l, .. } = op
                && label_index.get(&l.0).is_some_and(|&t| t <= i)
            {
                *hist.entry(l.0).or_default() += 1;
            }
        }
        let mut hist: Vec<_> = hist.into_iter().collect();
        hist.sort_by(|a, b| b.1.cmp(&a.1));
        print!("// back_edge_targets:");
        for (lbl, n) in hist.iter().take(8) {
            print!(" L{lbl}x{n}");
        }
        println!(" (distinct={})", hist.len());
    }
}

/// A short, readable, C-identifier-safe name from a Rust v0 mangled symbol
/// (`_R...`): the first few length-prefixed identifiers joined with `_`, skipping
/// crate-hash disambiguators. Non-Rust names are sanitized to identifier chars.
fn short_name(mangled: &str) -> String {
    let sanitize = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
            .take(60)
            .collect()
    };
    if !mangled.starts_with("_R") {
        return sanitize(mangled);
    }
    let b = mangled.as_bytes();
    let mut i = 0;
    let mut idents: Vec<&str> = Vec::new();
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let mut j = i;
        let mut len = 0usize;
        while j < b.len() && b[j].is_ascii_digit() {
            len = len.saturating_mul(10).saturating_add((b[j] - b'0') as usize);
            j += 1;
        }
        if (2..=40).contains(&len)
            && j + len <= b.len()
            && mangled[j..j + len]
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            let ident = &mangled[j..j + len];
            // Crate-hash disambiguators look like `ioKvcERoOwE`: long, mixed case,
            // no underscore. Keep real identifiers, skip those.
            let is_hash = ident.len() >= 10
                && !ident.contains('_')
                && ident.bytes().any(|c| c.is_ascii_uppercase())
                && ident.bytes().any(|c| c.is_ascii_lowercase());
            if !is_hash {
                idents.push(ident);
            }
            i = j + len;
        } else {
            i = j;
        }
    }
    if idents.is_empty() {
        return sanitize(mangled.get(..20).unwrap_or(mangled));
    }
    idents.into_iter().take(4).collect::<Vec<_>>().join("_")
}

fn vm_one(o: &Options, pe: &PeImage<'_>, name: &str, stub: u32) -> std::result::Result<(), String> {
    if o.probe {
        crate::decoded_splice::with_entry_input(pe, Rva(stub), o.instruction_limit, |input| {
            let cfg = input.cfg;
            println!(
                "// cfg: entry={} blocks={} edges={} stalls={} complete={}",
                cfg.entry,
                cfg.blocks.len(),
                cfg.edges.len(),
                cfg.stalls.len(),
                cfg.is_complete()
            );
            for (k, b) in &cfg.blocks {
                println!(
                    "//  block {k} addr={:?} instrs={} exit={:?}",
                    b.address,
                    b.instructions.len(),
                    b.exit
                );
            }
            for e in &cfg.edges {
                println!("//  edge {} -> {} {:?}", e.from, e.to, e.kind);
            }
        })?;
        let rolled = crate::decoded_splice::with_entry_input(
            pe,
            Rva(stub),
            o.instruction_limit,
            |input| {
                let resolver = vmpx_vmlift::PeNestedEntries {
                    pe,
                    limits: vmpx_vm::EntryProfileRecoveryLimits {
                        instruction_limit: o.instruction_limit,
                        ..vmpx_vm::EntryProfileRecoveryLimits::default()
                    },
                };
                vmpx_vmlift::roll_decoded_cfg_with_nested(input, Some(&resolver), 200_000)
            },
        )??;
        println!(
            "// rolled: loops={} forks={} blocks_walked={}",
            rolled.loops, rolled.forks, rolled.straight_blocks
        );
        print_tree(&rolled.root, 0);
        return Ok(());
    }
    if std::env::var_os("VMPX_PROBE_UNROLLED").is_some() {
        // The rolled frontend refuses a store outside the VM's dead frame; the
        // unrolled one has no such guard. Reports which of the two can reach this
        // entry at all, so the size of an unrolled fallback is measurable before
        // anyone builds the lowering it would need.
        let rolled =
            crate::decoded_splice::with_entry_input(pe, Rva(stub), o.instruction_limit, |input| {
                let resolver = vmpx_vmlift::PeNestedEntries {
                    pe,
                    limits: vmpx_vm::EntryProfileRecoveryLimits {
                        instruction_limit: o.instruction_limit,
                        ..vmpx_vm::EntryProfileRecoveryLimits::default()
                    },
                };
                vmpx_vmlift::roll_decoded_cfg_with_nested(input, Some(&resolver), 200_000)
            })
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| e.to_string()));
        let unrolled = crate::decoded_splice::unroll_entry_cfg(
            pe,
            Rva(stub),
            o.instruction_limit,
            200_000,
            64,
        );
        println!(
            "// probe-unrolled {name}: rolled={} unrolled={}",
            match &rolled {
                Ok(_) => "ok".to_owned(),
                Err(e) => format!("ERR({})", e.chars().take(60).collect::<String>()),
            },
            match &unrolled {
                Ok(u) => format!("ok({} paths)", u.paths.len()),
                Err(e) => format!("ERR({})", e.chars().take(60).collect::<String>()),
            }
        );
        return Ok(());
    }
    let rolled =
        crate::decoded_splice::with_entry_input(pe, Rva(stub), o.instruction_limit, |input| {
            let resolver = vmpx_vmlift::PeNestedEntries {
                pe,
                limits: vmpx_vm::EntryProfileRecoveryLimits {
                    instruction_limit: o.instruction_limit,
                    ..vmpx_vm::EntryProfileRecoveryLimits::default()
                },
            };
            vmpx_vmlift::roll_decoded_cfg_with_nested(input, Some(&resolver), 200_000)
        })??;
    let mut rolled = rolled;
    if o.fold == "proven" {
        fold_rolled(&mut rolled.root, pe);
    }
    let low = vmpx_decompile::vm::lower(&rolled, name)?;
    let d = vmpx_decompile::decompile_with(&low.func, &image_symbols(pe))?;
    // The lifter records a note per path it lowered, so the same caveat arrives
    // once for every path that hit it -- 20 lines for 8 distinct notes on
    // vm_c447739. Say each one once, in the order first seen.
    let mut said = std::collections::HashSet::new();
    for note in &low.notes {
        if said.insert(note.as_str()) {
            println!("// note: {note}");
        }
    }
    print!("{}", d.text);
    println!(
        "// structured={} loops={} ifs={} gotos={} fallback={:?}
// IR round-trip (structured program vs its IR): {:?}
// C-text re-evaluation (C typing, UB checks) vs IR (checked, skipped): {:?}",
        d.structured, d.loops, d.ifs, d.gotos, d.fallback_reason, d.check, d.text_check
    );
    // linkage 1: the decompiled function against the unrolled (PROVEN) paths
    let unrolled =
        crate::decoded_splice::unroll_entry_cfg(pe, Rva(stub), o.instruction_limit, 200_000, 64)?;
    let mut targets = Vec::new();
    for path in unrolled.paths.iter().filter(|p| !p.region_exit) {
        if let Some(rax) = path
            .semantics
            .exit
            .registers
            .get(&vmpx_vm::X64NativeRegister::Rax)
        {
            targets.push(vmpx_decompile::vm::fix(rax));
        }
    }
    println!(
        "// linkage vs unrolled recovered paths ({} callee-return path(s)): {:?}",
        targets.len(),
        vmpx_decompile::linkage_vs_exprs(&low.func, &targets, 64)
    );
    if let Some(orig) = &o.original {
        let obytes = std::fs::read(orig).map_err(|e| e.to_string())?;
        let ope = PeImage::parse(&obytes).map_err(|e| e.to_string())?;
        let osym = ope
            .report()
            .exports
            .map(|e| e.symbols)
            .unwrap_or_default()
            .into_iter()
            .find(|s| s.name.as_deref() == Some(name))
            .ok_or("no such export in the original")?;
        let cfg = recover_native_cfg_pe_with(&ope, Rva(osym.rva.0), CfgOptions::PROVEN)
            .map_err(|e| e.to_string())?;
        let nf = vmpx_decompile::native::lower(&cfg, name)?;
        println!(
            "// linkage vs ORIGINAL native function (both lifted to IR): {:?}",
            vmpx_decompile::linkage_vs_func(&low.func, &nf, 64)
        );
    }
    println!();
    Ok(())
}

fn print_tree(n: &vmpx_vmlift::RNode, depth: usize) {
    use vmpx_vmlift::RNode;
    let pad = "  ".repeat(depth);
    let p = |e: &vmpx_vm::Expr, d| vmpx_verify::differential::pretty(&e.simplify(), d);
    match n {
        RNode::Exit(x) => {
            println!("// {pad}EXIT region={}", x.region);
            for (r, e) in &x.registers {
                println!("// {pad}  {r:?} = {}", p(e, 7));
            }
        }
        RNode::Stores { stores, next } => {
            println!("// {pad}STORES ({})", stores.len());
            for st in stores {
                println!(
                    "// {pad}  [{}] <- {} ({:?})",
                    p(&st.address, 7),
                    p(&st.value, 7),
                    st.width
                );
            }
            print_tree(next, depth);
        }
        RNode::Fork {
            selector,
            env,
            block,
            arms,
        } => {
            println!(
                "// {pad}FORK at {block} env={env} selector={}",
                p(selector, 9)
            );
            for (v, a) in arms {
                println!("// {pad} arm {v:#x}:");
                print_tree(a, depth + 2);
            }
        }
        RNode::Loop { header, phis, body } => {
            println!("// {pad}LOOP header={header} phis={}", phis.len());
            for ph in phis {
                println!(
                    "// {pad}  {} ({:?}) init={}",
                    ph.name,
                    ph.width,
                    p(&ph.init, 7)
                );
            }
            print_tree(body, depth + 1);
        }
        RNode::BackEdge { next } => {
            println!("// {pad}BACKEDGE");
            for (i, e) in next.iter().enumerate() {
                println!("// {pad}  next[{i}] = {}", p(e, 9));
            }
        }
        RNode::Dead(why) => println!("// {pad}DEAD {why}"),
    }
}

/// IAT-slot RVA -> (dll, function) for the bound import table.
fn build_iat_map(pe: &PeImage<'_>) -> std::collections::HashMap<u32, (String, String)> {
    let mut m = std::collections::HashMap::new();
    for module in &pe.report().imports {
        for e in &module.entries {
            let func = e
                .name
                .clone()
                .unwrap_or_else(|| format!("ord#{}", e.ordinal.unwrap_or(0)));
            m.insert(e.iat_rva.0, (module.name.clone(), func));
        }
    }
    m
}

/// Which "use" category each imported API votes for; `dominant()` applies the
/// priority order (the licence/network signals win over generic runtime).
#[derive(Default)]
struct ImportCats {
    license: bool,
    network: bool,
    render: bool,
    sim: bool,
    runtime: bool,
}
impl ImportCats {
    fn add(&mut self, dll: &str, func: &str) {
        let d = dll.to_ascii_lowercase();
        let f = func.to_ascii_lowercase();
        if d.contains("crypt")
            || f.starts_with("crypt")
            || f.starts_with("bcrypt")
            || f.starts_with("reg") // registry: RegOpenKey/RegQueryValue...
            || f.contains("machineguid")
            || f.contains("volumeinformation")
            || f.contains("hwid")
            || f.contains("hash")
        {
            self.license = true;
        }
        if d.starts_with("ws2_32")
            || d.contains("wininet")
            || d.contains("winhttp")
            || d.contains("iphlpapi")
            || f.starts_with("wsa")
        {
            self.network = true;
        }
        if d.contains("opengl") || f.starts_with("gl") || f.starts_with("wgl") {
            self.render = true;
        }
        if d.contains("xplm") || d.contains("xpwidget") || func.starts_with("XP") {
            self.sim = true;
        }
        if d.contains("msvcr")
            || d.contains("ucrtbase")
            || d.contains("vcruntime")
            || f.starts_with("mem")
            || f.starts_with("str")
            || f == "malloc"
            || f == "free"
        {
            self.runtime = true;
        }
    }
    fn dominant(&self) -> &'static str {
        if self.license {
            "license"
        } else if self.network {
            "network"
        } else if self.render {
            "render"
        } else if self.sim {
            "sim"
        } else if self.runtime {
            "runtime"
        } else {
            "other"
        }
    }
}

/// Import thunks: `jmp qword [rip+IAT]` stubs the compiler routes `call rel32`
/// through. Scans executable sections for `FF 25 disp32` and maps the thunk's
/// own RVA -> the import whose IAT slot it jumps to, so a function's `call rel32`
/// to the thunk resolves to the API. (A direct `call [rip+IAT]` is handled too.)
fn build_thunk_map(
    pe: &PeImage<'_>,
    iat: &std::collections::HashMap<u32, (String, String)>,
) -> std::collections::HashMap<u32, (String, String)> {
    let mut m = std::collections::HashMap::new();
    let data = pe.data();
    for sec in &pe.sections {
        if sec.characteristics & 0x2000_0000 == 0 {
            continue; // not executable
        }
        let off = sec.pointer_to_raw_data.0 as usize;
        let size = (sec.size_of_raw_data as usize).min(data.len().saturating_sub(off));
        let Some(bytes) = data.get(off..off + size) else { continue };
        let secrva = sec.virtual_address.0;
        let mut i = 0usize;
        while i + 6 <= bytes.len() {
            if bytes[i] == 0xFF && bytes[i + 1] == 0x25 {
                let disp = i32::from_le_bytes([bytes[i + 2], bytes[i + 3], bytes[i + 4], bytes[i + 5]]);
                let jmp_rva = secrva + i as u32;
                let target = (i64::from(jmp_rva) + 6 + i64::from(disp)) as u32;
                if let Some(imp) = iat.get(&target) {
                    m.insert(jmp_rva, imp.clone());
                }
            }
            i += 1;
        }
    }
    m
}

/// Classify the handler source of a VM dispatch site from its terminal transfer
/// (mapped image: file offset == RVA, so `site - image_base` indexes `bytes`).
/// A memory-operand indirect transfer is a table load -- stack/VM-frame-relative
/// (the runtime-table wall) when based on RSP/RBP, else a keyed/static table. A
/// register-indirect transfer's provenance is not statically decidable from the
/// site alone, so it stays `Unknown` rather than being mislabelled `Direct`.
fn dispatch_source_at(
    bytes: &[u8],
    image_base: u64,
    site: u64,
) -> vmpx_relations::dispatch::HandlerSource {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind, Register};
    use vmpx_relations::dispatch::HandlerSource;
    let Some(off) = site.checked_sub(image_base) else {
        return HandlerSource::Unknown;
    };
    let off = off as usize;
    let Some(code) = bytes.get(off..(off + 16).min(bytes.len())) else {
        return HandlerSource::Unknown;
    };
    let mut dec = Decoder::with_ip(64, code, site, DecoderOptions::NONE);
    if !dec.can_decode() {
        return HandlerSource::Unknown;
    }
    let inst = dec.decode();
    if !matches!(inst.flow_control(), FlowControl::IndirectBranch | FlowControl::IndirectCall) {
        return HandlerSource::Unknown;
    }
    if inst.op0_kind() == OpKind::Memory {
        let stack_relative = matches!(inst.memory_base(), Register::RSP | Register::RBP);
        HandlerSource::TableLoad { stack_relative }
    } else {
        HandlerSource::Unknown
    }
}

/// Classify a function by the bound imports it calls: disassemble its `.pdata`
/// extent, and vote each rip-relative reference that lands on an IAT slot AND
/// each `call`/`jmp rel32` whose target is an import thunk.
fn function_category(
    pe: &PeImage<'_>,
    iat: &std::collections::HashMap<u32, (String, String)>,
    thunks: &std::collections::HashMap<u32, (String, String)>,
    begin: u32,
    end: u32,
) -> &'static str {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let base = pe.optional.image_base.0;
    let Ok(off) = pe.rva_to_file_offset(Rva(begin)) else {
        return "other";
    };
    let off = off.0 as usize;
    let len = (end.saturating_sub(begin)) as usize;
    let data = pe.data();
    let Some(window) = data.get(off..(off + len).min(data.len())) else {
        return "other";
    };
    let mut dec = Decoder::with_ip(64, window, base + u64::from(begin), DecoderOptions::NONE);
    let mut cats = ImportCats::default();
    while dec.can_decode() {
        let ins = dec.decode();
        // direct `call/jmp/mov [rip+IAT]`
        if ins.is_ip_rel_memory_operand() {
            let ea = ins.ip_rel_memory_address();
            if ea >= base {
                if let Some((dll, func)) = iat.get(&((ea - base) as u32)) {
                    cats.add(dll, func);
                }
            }
        }
        // `call/jmp rel32` to an import thunk
        if matches!(
            ins.flow_control(),
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) {
            let t = ins.near_branch_target();
            if t >= base {
                if let Some((dll, func)) = thunks.get(&((t - base) as u32)) {
                    cats.add(dll, func);
                }
            }
        }
    }
    cats.dominant()
}

/// Dialect -> source-file extension for grouped output.
fn dialect_ext(dialect: &str) -> &'static str {
    match dialect {
        "rust" => "rs",
        "pseudo" => "txt",
        "cpp" => "cpp",
        _ => "c",
    }
}

/// Load a `.loadobs` sidecar (from the `load_observe` detonation tool) and install
/// the instruction VAs of loads observed to always read image memory. Path comes
/// from `VMPX_LOADOBS`, else `<input>.loadobs` next to the decompiled image.
fn load_observed_image_loads(o: &Options, pe: &PeImage) {
    let path = std::env::var_os("VMPX_LOADOBS").map(PathBuf::from).or_else(|| {
        let p = PathBuf::from(format!("{}.loadobs", o.input.display()));
        p.exists().then_some(p)
    });
    let Some(path) = path else { return };
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let base = pe.optional.image_base.0;
    let lo = base;
    let hi = base + u64::from(pe.optional.size_of_image);
    let mut set = std::collections::HashSet::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(rva_s), Some(class), detail) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let Ok(rva) = u64::from_str_radix(rva_s.trim_start_matches("0x"), 16) else { continue };
        // image-class, or a constant address that lands in the image, is disjoint
        // from the (stack) frame.
        let disjoint = class == "image"
            || (class == "const"
                && detail
                    .and_then(|d| u64::from_str_radix(d.trim_start_matches("0x"), 16).ok())
                    .is_some_and(|a| a >= lo && a < hi));
        if disjoint {
            set.insert(base.wrapping_add(rva));
        }
    }
    if !set.is_empty() {
        eprintln!("// loadobs: {} observed image-disjoint loads from {}", set.len(), path.display());
        vmpx_disasm::set_observed_image_loads(set);
    }
}

fn native(o: &Options, bytes: &[u8]) -> Result<()> {
    let pe = PeImage::parse(bytes).context("not a supported PE")?;
    // Static symbol labels: entry role (DriverEntry/WinMain/…), import thunks ->
    // the API they forward to, exports, TLS. Applied to every function's text so
    // headers and call sites read as names, not addresses.
    let symbols = crate::symbols::build(&pe);
    if !symbols.is_empty() {
        eprintln!("// labels: {} symbol(s) resolved (entry/imports/exports/tls)", symbols.len());
    }
    // The decompiler's own symbol table names IAT-slot calls (`*(u64*)(slot)` ->
    // `module!API`) and export tail-calls during rendering. The --native sweep
    // never populated it; do so, so API calls read by name like the VM path.
    let dsyms = image_symbols(&pe);
    // Dynamic-assist for aliasing: if a `.loadobs` sidecar exists (from
    // `load_observe`), install the VAs of loads a detonation saw always reading
    // image memory, so they resolve instead of degrading to unmodeled_aliased_load.
    load_observed_image_loads(o, &pe);
    // RECOMPILABLE path: faithful in-order x86->C translation of the call-closure.
    if o.emit_direct {
        // No --rva seed => whole-exe mode: translate every function in the image.
        if o.rvas.is_empty() {
            let opts = vmpx_decompile::direct::DirectOptions {
                closure_limit: o.closure_limit,
                all: true,
                ..Default::default()
            };
            match vmpx_decompile::direct::emit_direct(&pe, bytes, 0, opts) {
                Ok(u) => {
                    print!("{}", u.text);
                    let unh = if u.unhandled.is_empty() {
                        "none".to_owned()
                    } else {
                        u.unhandled.iter().cloned().collect::<Vec<_>>().join(",")
                    };
                    eprintln!(
                        "// direct(all): functions={} boundary_stubs={} call_sites={} imports_bound={} data_objects={} unhandled={unh}",
                        u.functions, u.boundary_stubs, u.call_sites, u.imports_bound, u.data_objects
                    );
                }
                Err(e) => eprintln!("// direct(all): {e}"),
            }
            return Ok(());
        }
        let opts = vmpx_decompile::direct::DirectOptions {
            closure_limit: o.closure_limit,
            ..Default::default()
        };
        for rva in &o.rvas {
            match vmpx_decompile::direct::emit_direct(&pe, bytes, *rva, opts) {
                Ok(u) => {
                    print!("{}", u.text);
                    let unh = if u.unhandled.is_empty() {
                        "none".to_owned()
                    } else {
                        u.unhandled.iter().cloned().collect::<Vec<_>>().join(",")
                    };
                    println!(
                        "// direct: seed={rva:#x} functions={} boundary_stubs={} call_sites={} imports_bound={} data_objects={} unhandled={unh}",
                        u.functions, u.boundary_stubs, u.call_sites, u.imports_bound, u.data_objects
                    );
                }
                Err(e) => println!("// direct {rva:#x}: {e}"),
            }
        }
        return Ok(());
    }
    // --all: structured whole-binary sweep -- every exception-table function.
    // Enumerated internally (no per-function `--rva` args, so no command-line
    // length limit), routed through the same structured recoverer as explicit RVAs.
    let sweep: Vec<u32> = if o.all {
        // Skip functions with an absurd .pdata extent (a merged/garbage range):
        // their recovery can attempt a multi-GB allocation that aborts the whole
        // batch. Real functions are well under this cap.
        const MAX_EXTENT: u32 = 1 << 21; // 2 MiB
        let mut seeds: std::collections::BTreeSet<u32> = pe
            .report()
            .exception_functions
            .iter()
            .filter(|f| f.end.0.saturating_sub(f.begin.0) <= MAX_EXTENT)
            .map(|f| f.begin.0)
            .collect();
        // VMPX_SWEEP_SEEDS: a file of extra hex RVAs to sweep in addition to the
        // .pdata set -- e.g. the call/branch-target functions `--emit-direct`
        // discovers by recursive descent but that have no exception-table entry
        // (the VM handler fragments reached by call/ret dispatch). This lets the
        // IR-folding structured sweep cover the WHOLE discovered image, not just
        // the exception table.
        if let Ok(path) = std::env::var("VMPX_SWEEP_SEEDS") {
            if let Ok(text) = std::fs::read_to_string(&path) {
                for tok in text.split_whitespace() {
                    if let Ok(rva) = u32::from_str_radix(tok.trim_start_matches("0x"), 16) {
                        seeds.insert(rva);
                    }
                }
            }
        }
        seeds.into_iter().collect()
    } else {
        Vec::new()
    };
    // Explicit RVAs or --all take precedence over the export scan: decompile
    // those native functions (e.g. the mutated natives that `auto` relocates).
    let selected: Vec<u32> = if sweep.is_empty() { o.rvas.clone() } else { sweep };
    // Arity pre-pass: emit `<callee-va-hex> <arity>` per function, for the call-arg
    // trimming to consume via VMPX_ARITY_MAP. Recovers only the CFG (no decompile),
    // so it is a fraction of the full-sweep cost.
    if std::env::var_os("VMPX_EMIT_ARITY").is_some() {
        use rayon::prelude::*;
        use std::io::Write as _;
        let base = pe.report().optional.image_base.0;
        let lines: Vec<String> = selected
            .par_iter()
            .filter_map(|&rva| {
                let cfg = recover_native_cfg_pe_with(&pe, Rva(rva), CfgOptions::PROVEN).ok()?;
                Some(format!(
                    "{:x} {}\n",
                    base + u64::from(rva),
                    vmpx_decompile::native::arg_arity(&cfg)
                ))
            })
            .collect();
        let mut out = std::io::stdout().lock();
        for l in &lines {
            let _ = out.write_all(l.as_bytes());
        }
        return Ok(());
    }
    if !selected.is_empty() {
        // Render one function to a self-contained text block. Recovery is
        // independent per function, so a whole-binary `--all` sweep (tens of
        // thousands of functions) parallelizes across cores -- the dominant
        // speedup over the old sequential loop.
        let render_one = |rva: u32| -> String {
            use std::fmt::Write as _;
            // A single pathological function must not crash the whole batch:
            // catch panics (an alloc-abort is still fatal, which is why the extent
            // guard above drops the absurd ranges first).
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut out = String::new();
            let name = format!("native_{rva:x}");
            let _ = writeln!(out, "// ==== {name} [{rva:#x}]");
            // PROVEN_FP models call terminators; the labeled stack-disjoint
            // relaxation + graceful may-alias degradation recover the branch
            // conditions an aliasing refusal would sink. Sound for the readable
            // decompile (the roundtrip compares IR to IR).
            let relaxed = CfgOptions {
                assume_stack_disjoint: true,
                opaque_unprovable_load: true,
                // Resolve loads that are provably disjoint from the frame instead of
                // degrading them to opaque `unmodeled_aliased_load`: an incoming-arg
                // pointer or an absolute image slot cannot alias an rsp-relative store.
                // Both are labeled/sound for the readable decompile (IR-to-IR check).
                entry_args_disjoint: true,
                absolute_disjoint_from_frame: true,
                // Emit the real load for a may-alias load instead of an opaque
                // placeholder: 0 `unmodeled_aliased_load`, runtime-faithful output.
                plain_unprovable_load: true,
                ..CfgOptions::PROVEN_FP
            };
            let _tm = std::env::var_os("VMPX_STAGE_TIME").is_some();
            let _t0 = std::time::Instant::now();
            let cfg = match recover_native_cfg_pe_with(&pe, Rva(rva), relaxed) {
                Ok(c) => c,
                Err(e) => {
                    let _ = writeln!(out, "// {name}: cfg recovery failed: {e}\n");
                    return out;
                }
            };
            let _t_cfg = _t0.elapsed();
            if std::env::var_os("VMPX_DUMP_CFG").is_some() {
                eprintln!("[cfg {rva:#x}] entry={:#x} blocks={}", cfg.entry, cfg.blocks.len());
                let mut ncall = 0;
                for (a, b) in &cfg.blocks {
                    let t = format!("{:?}", b.terminator);
                    if t.starts_with("Call") || t.starts_with("TailCall") {
                        ncall += 1;
                    }
                    eprintln!(
                        "[cfg {rva:#x}]  blk {a:#x}..{:#x} lifted={} refusal={:?} term={}",
                        b.end,
                        b.semantics.is_some(),
                        b.body_refusal.as_deref().map(|s| s.chars().take(40).collect::<String>()),
                        t.chars().take(70).collect::<String>()
                    );
                }
                eprintln!("[cfg {rva:#x}] call-terminator blocks = {ncall}");
            }
            let _t1 = std::time::Instant::now();
            let res = vmpx_decompile::native::lower(&cfg, &name)
                .and_then(|f| vmpx_decompile::decompile_with(&f, &dsyms));
            if _tm {
                eprintln!("[stage {rva:#x}] cfg={}ms decomp={}ms", _t_cfg.as_millis(), _t1.elapsed().as_millis());
            }
            match res {
                Err(e) => {
                    let _ = writeln!(out, "// {name}: {e}\n");
                }
                Ok(d) => {
                    out.push_str(&d.text);
                    let _ = writeln!(
                        out,
                        "// structured={} loops={} ifs={} gotos={} fallback={:?} roundtrip={:?} ctext={:?}\n",
                        d.structured, d.loops, d.ifs, d.gotos, d.fallback_reason, d.check, d.text_check
                    );
                }
            }
            out
            }))
            .unwrap_or_else(|_| format!("// ==== native_{rva:x} [{rva:#x}]\n// native_{rva:x}: recovery panicked (skipped)\n\n"));
            symbols.relabel(&rendered)
        };
        use std::io::Write as _;
        let mut stdout = std::io::stdout().lock();
        // Parallel sweep for a large --all set; sequential for a handful of RVAs.
        if o.all && selected.len() > 8 {
            use rayon::prelude::*;
            // VMPX_DECOMP_THREADS overrides the worker count. Fewer workers means
            // fewer pathological (multi-GiB) functions decompiling at once, so a
            // lower memory peak and fewer skips under the memory cap -- at the cost
            // of throughput. Default: cores - 2.
            let threads = std::env::var("VMPX_DECOMP_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get().saturating_sub(2).max(1))
                        .unwrap_or(4)
                });
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(1 << 30)
                .build()
                .map_err(|e| anyhow::anyhow!("decompile pool: {e}"))?;
            if let Some(dir) = &o.group {
                use std::fmt::Write as _;
                // A whole-binary themed dump has tens of thousands of functions and
                // nobody reads the per-function roundtrip annotation, so skip the
                // verification (the dominant ~13x cost; output is identical). An
                // explicit `--fast` already set this; make it the default here too.
                vmpx_decompile::set_fast(true);
                eprintln!("// --group: fast mode on (skipping per-function roundtrip verification)");
                // Group BY USE. Two phases:
                //  1. classify every function by its bound imports (FAST -- just a
                //     disasm-for-IAT scan) and write `manifest.txt` immediately.
                //  2. decompile the bodies into per-category files, one category
                //     and chunk at a time, flushing as it goes -- so a long run is
                //     observable and survives an interrupt (the old version wrote
                //     everything only at the very end).
                std::fs::create_dir_all(dir)
                    .map_err(|e| anyhow::anyhow!("create {}: {e}", dir.display()))?;
                let iat = build_iat_map(&pe);
                let thunks = build_thunk_map(&pe, &iat);
                let extent: std::collections::HashMap<u32, u32> = pe
                    .report()
                    .exception_functions
                    .iter()
                    .map(|f| (f.begin.0, f.end.0))
                    .collect();
                if iat.is_empty() {
                    eprintln!(
                        "// --group WARNING: no bound imports found -- every function falls into other.* (run `auto` WITH detonation to bind the IAT)"
                    );
                }
                let ext = dialect_ext(&o.dialect);
                // Phase 1: classify (fast) + manifest.
                let cats: Vec<(u32, &'static str)> = pool.install(|| {
                    selected
                        .par_iter()
                        .map(|&rva| {
                            let cat = extent.get(&rva).map_or("other", |&end| {
                                function_category(&pe, &iat, &thunks, rva, end)
                            });
                            (rva, cat)
                        })
                        .collect()
                });
                let mut by_cat: std::collections::BTreeMap<&str, Vec<u32>> =
                    std::collections::BTreeMap::new();
                for (rva, cat) in &cats {
                    by_cat.entry(cat).or_default().push(*rva);
                }
                let mut manifest = String::new();
                for (cat, rvas) in &by_cat {
                    let _ = writeln!(manifest, "{cat}: {} functions", rvas.len());
                    for r in rvas {
                        let _ = writeln!(manifest, "  0x{r:x}");
                    }
                }
                std::fs::write(dir.join("manifest.txt"), &manifest)
                    .map_err(|e| anyhow::anyhow!("write manifest: {e}"))?;
                eprintln!(
                    "// --group: {} functions, {} IAT slots -> manifest.txt written:",
                    selected.len(),
                    iat.len()
                );
                for (cat, rvas) in &by_cat {
                    eprintln!("  {cat}: {} functions", rvas.len());
                }
                // Phase 2: decompile bodies as a single GLOBAL WORK QUEUE. Every
                // selected function is one work item; rayon work-stealing lets an
                // idle thread grab the next function regardless of category or part,
                // so one slow function never strands finished threads at a chunk
                // barrier (the old per-part/per-category collect did exactly that).
                // Each item writes straight to its destination file (mutex-guarded,
                // completion order), so memory stays bounded and output streams.
                // A small category is one `<cat>.<ext>` file; a large one splits
                // into position-based `<cat>/part_NNN.<ext>` of PER_FILE each.
                const PER_FILE: usize = 500;
                let mut ordered: Vec<(&str, &Vec<u32>)> = by_cat
                    .iter()
                    .filter(|(k, _)| {
                        o.group_cats.is_empty() || o.group_cats.iter().any(|c| c == *k)
                    })
                    .map(|(k, v)| (*k, v))
                    .collect();
                if !o.group_cats.is_empty() {
                    eprintln!("// --group-cats: decompiling only [{}]", o.group_cats.join(","));
                }
                // Small/meaningful buckets first, huge `other` last: the work queue
                // seeds in this order, so an interrupt leaves the useful files most
                // complete.
                ordered.sort_by_key(|(cat, rvas)| (*cat == "other", rvas.len()));

                let mut writers: Vec<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> =
                    Vec::new();
                let mut work: Vec<(u32, usize)> = Vec::new();
                let mut open_file = |path: &std::path::Path| -> anyhow::Result<usize> {
                    let fh = std::fs::File::create(path)
                        .map_err(|e| anyhow::anyhow!("create {}: {e}", path.display()))?;
                    writers.push(std::sync::Mutex::new(std::io::BufWriter::new(fh)));
                    Ok(writers.len() - 1)
                };
                for (cat, rvas) in &ordered {
                    if rvas.len() > PER_FILE {
                        let sub = dir.join(cat);
                        std::fs::create_dir_all(&sub)
                            .map_err(|e| anyhow::anyhow!("create {}: {e}", sub.display()))?;
                        for (pi, part) in rvas.chunks(PER_FILE).enumerate() {
                            let fi = open_file(&sub.join(format!("part_{pi:03}.{ext}")))?;
                            work.extend(part.iter().map(|&rva| (rva, fi)));
                        }
                    } else {
                        let fi = open_file(&dir.join(format!("{cat}.{ext}")))?;
                        work.extend(rvas.iter().map(|&rva| (rva, fi)));
                    }
                }
                eprintln!(
                    "// work queue: {} functions -> {} files under {} ({threads} threads, VMPX_MEM_CAP_GB={}) ...",
                    work.len(),
                    writers.len(),
                    dir.display(),
                    std::env::var("VMPX_MEM_CAP_GB").unwrap_or_else(|_| "6".into()),
                );
                let done = std::sync::atomic::AtomicUsize::new(0);
                let skipped = std::sync::atomic::AtomicUsize::new(0);
                let total = work.len();
                // Live progress bar, redrawn once per finished function. The count
                // is an atomic; `stderr().lock()` makes each `\r` redraw an atomic
                // write so the 30 workers never interleave a half-drawn bar. At tens
                // to low-hundreds of functions/sec the redraw cost is negligible.
                let t_start = std::time::Instant::now();
                let render_bar = |n: usize| {
                    use std::io::Write as _;
                    let frac = n as f64 / total.max(1) as f64;
                    let w = 34usize;
                    let fill = ((frac * w as f64).round() as usize).min(w);
                    let rate = n as f64 / t_start.elapsed().as_secs_f64().max(0.001);
                    let eta = ((total - n) as f64 / rate.max(0.001)) as u64;
                    let mut err = std::io::stderr().lock();
                    let _ = write!(
                        err,
                        "\r  [{}{}] {n}/{total} ({:.1}%)  {:.0} fn/s  eta {}m{:02}s   ",
                        "#".repeat(fill),
                        "-".repeat(w - fill),
                        frac * 100.0,
                        rate,
                        eta / 60,
                        eta % 60,
                    );
                    let _ = err.flush();
                };
                pool.install(|| {
                    work.par_iter().for_each(|&(rva, fi)| {
                        let s = render_one(rva);
                        if s.contains("recovery panicked (skipped)") {
                            skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if let Ok(mut w) = writers[fi].lock() {
                            let _ = w.write_all(s.as_bytes());
                        }
                        let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        render_bar(n);
                    });
                });
                eprintln!();
                for w in &writers {
                    if let Ok(mut w) = w.lock() {
                        let _ = w.flush();
                    }
                }
                eprintln!(
                    "// done: {total} functions across {} files ({} skipped as too memory-heavy)",
                    writers.len(),
                    skipped.load(std::sync::atomic::Ordering::Relaxed),
                );
                return Ok(());
            }
            eprintln!("// --all: {} functions across {threads} threads", selected.len());
            // Chunk so output streams to disk and peak memory stays bounded
            // instead of holding all N rendered blocks at once.
            for chunk in selected.chunks(2048) {
                let parts: Vec<String> =
                    pool.install(|| chunk.par_iter().map(|&rva| render_one(rva)).collect());
                for p in &parts {
                    let _ = stdout.write_all(p.as_bytes());
                }
                let _ = stdout.flush();
            }
        } else {
            for &rva in &selected {
                let _ = stdout.write_all(render_one(rva).as_bytes());
            }
        }
        return Ok(());
    }
    let symbols = pe.report().exports.map(|e| e.symbols).unwrap_or_default();
    for sym in symbols {
        let Some(name) = sym.name.clone() else {
            continue;
        };
        if !o.only.is_empty() && !o.only.contains(&name) {
            continue;
        }
        let cfg = match recover_native_cfg_pe_with(&pe, Rva(sym.rva.0), CfgOptions::PROVEN) {
            Ok(c) => c,
            Err(e) => {
                println!("// {name}: cfg recovery failed: {e}\n");
                continue;
            }
        };
        match vmpx_decompile::native::lower(&cfg, &name).and_then(|f| vmpx_decompile::decompile(&f))
        {
            Err(e) => println!("// {name}: {e}\n"),
            Ok(d) => {
                print!("{}", d.text);
                println!(
                    "// structured={} loops={} ifs={} gotos={} fallback={:?} roundtrip={:?} ctext={:?}\n",
                    d.structured, d.loops, d.ifs, d.gotos, d.fallback_reason, d.check, d.text_check
                );
            }
        }
    }
    Ok(())
}

/// `--dynamic`: detonate the input in the contained software emulator to observe
/// the concrete VIP after VM_ENTER, and set it as the seed override so a VM entry
/// whose VIP static recovery leaves unresolved (register-pushing stub, stack
/// switch) can be lifted from the concrete start. Best-effort and Observed-tier:
/// any failure is logged and leaves static recovery unchanged.
fn seed_from_detonation(
    input_path: &std::path::Path,
    bytes: &[u8],
    target_rva: Option<u32>,
    snapshot: Option<&std::path::Path>,
) {
    let Ok(input_pe) = PeImage::parse(bytes) else {
        eprintln!("// [dynamic] input PE parse failed; skipping detonation seed");
        return;
    };
    let mut warns = Vec::new();
    let export_reference =
        crate::clean::dynamic_export_reference(&input_path.display().to_string(), &mut warns);
    let base = vmpx_emulate::DetonateOptions::default();
    let max_steps = std::env::var("VMPX_DYNAMIC_MAXSTEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(base.max_steps);
    // Directed entry: start at (or, with a snapshot, restore-then-CALL) the
    // function under decode so its own VM bootstrap runs. A snapshot restores the
    // post-init environment first, so an XPLM-plugin VM whose bootstrap builds a
    // stack-relative table (e.g. voices38) runs with real state instead of
    // faulting. `detonate`'s restore-then-call path needs `entry_override`, so a
    // snapshot run REQUIRES an `--rva` target.
    let image_base = input_pe.report().optional.image_base.0;
    let entry_override = target_rva.map(|r| image_base + u64::from(r));
    if snapshot.is_some() && entry_override.is_none() {
        eprintln!("// [dynamic] --snapshot needs an --rva target to restore-then-call; skipping");
        return;
    }
    match (snapshot, entry_override) {
        (Some(snap), Some(va)) => {
            eprintln!("// [dynamic] restore {} then call {va:#x} (decode target)", snap.display());
        }
        (None, Some(va)) => eprintln!("// [dynamic] directed detonation entry at {va:#x} (decode target)"),
        _ => {}
    }
    // Input reconstruction (M1): shape-infer the function's argument registers so
    // pointer args get a mapped scratch buffer -- the function runs to its real
    // exit instead of faulting on `[rcx+off]` with garbage inputs. (RVA-layout
    // analysis image: file offset == RVA, so bytes[rva..] is the entry code.)
    let mut args = base.args.clone();
    let mut seed_regions: Vec<(u64, u64)> = Vec::new();
    if let Some(rva) = target_rva {
        const SCRATCH_BASE: u64 = 0x0000_4000_0000_0000;
        let start = rva as usize;
        if let Some(code) = bytes.get(start..(start + 1024).min(bytes.len())) {
            let mut model =
                vmpx_relations::inputs::infer_shapes(code, image_base + u64::from(rva), SCRATCH_BASE);
            // Value recovery (M1 stage 2): find a real call to this function and
            // resolve the concrete arguments the caller passes -- a `lea rcx,[rip+blob]`
            // yields the real .rdata pointer, so a data-dependent VM (one whose
            // handler delta is decoded from input-addressed bytes) follows its TRUE
            // path instead of a garbage path driven by a zeroed scratch buffer.
            let layout = vmpx_relations::inputs::ImageLayout {
                image_base,
                functions: input_pe
                    .report()
                    .exception_functions
                    .iter()
                    .map(|f| (u64::from(f.begin.0), u64::from(f.end.0)))
                    .collect(),
            };
            if let Some(rec) =
                vmpx_relations::inputs::recover_args_from_callsite(bytes, &layout, u64::from(rva))
            {
                model.apply_recovered(&rec);
                eprintln!("// [inputs] recovered concrete args from call site {:#x}", rec.site_va);
            }
            args = vmpx_relations::inputs::ARG_REGS
                .iter()
                .map(|&r| {
                    vmpx_relations::evidence::gpr_index(r)
                        .and_then(|i| model.reg_seeds[i])
                        .unwrap_or(0)
                })
                .collect();
            seed_regions = model.regions.iter().map(|r| (r.base, r.size)).collect();
            eprintln!(
                "// [inputs] reconstructed args={args:#x?}, {} scratch region(s)",
                seed_regions.len()
            );
        }
    }
    let entry_set = entry_override.is_some();
    let opts = vmpx_emulate::DetonateOptions {
        export_reference,
        max_steps,
        vm_discover: true,
        entry_override,
        args,
        seed_regions,
        // Restore the post-init environment, then call the target from it.
        start_from_snapshot: snapshot.map(std::path::Path::to_path_buf),
        // Directed entry skips the packer's VirtualProtect of its own code, so make
        // the image writable for this trace-generation run.
        writable_image: entry_set,
        // Decode-point evidence for transform synthesis (bounded directed run).
        capture_image_loads: entry_set,
        ..base
    };
    match vmpx_emulate::detonate(&input_pe, &opts) {
        Ok(result) => {
            // Install the concrete native dispatch edges so the whole-function devirt
            // can follow a runtime-table handler chain the static walk can't resolve.
            if !result.dispatch_edges.is_empty() {
                let lo = result.dispatch_edges.keys().min().copied().unwrap_or(0);
                let hi = result.dispatch_edges.keys().max().copied().unwrap_or(0);
                let vmp2 = result
                    .dispatch_edges
                    .keys()
                    .filter(|&&k| (0x377000000..0x379000000).contains(&k))
                    .count();
                eprintln!(
                    "// [dynamic] dispatch oracle: {} sites observed (VA {lo:#x}..{hi:#x}; {vmp2} in .vmp2 range)",
                    result.dispatch_edges.len()
                );
                vmpx_vm::symbolic_hook::set_dispatch_oracle(result.dispatch_edges.clone());
            }
            // Relational role discovery on the concrete snapshots: prove the
            // method-builder recovers VIP/VSP/handler from real evidence, no
            // protection-specific code. One trace per dispatch-register group so
            // snapshots within a group stay in execution order.
            if !result.dispatch_snapshots.is_empty() {
                use std::collections::BTreeMap;
                use vmpx_relations::evidence::{Evidence, StateSnapshot, Trace, GPR64};
                let mut by_group: BTreeMap<usize, Vec<StateSnapshot>> = BTreeMap::new();
                for ds in &result.dispatch_snapshots {
                    by_group.entry(ds.dispatch_reg).or_default().push(StateSnapshot {
                        regs: ds.regs,
                        rip: ds.site,
                        dispatch_reg: Some(GPR64[ds.dispatch_reg]),
                    });
                }
                let mut traces: Vec<Trace> = by_group
                    .into_values()
                    .map(|snapshots| Trace { snapshots, edges: Vec::new(), dispatch: Vec::new() })
                    .collect();
                // Dispatch-model evidence (M2): flatten the observed dispatch edges
                // and classify each site's handler source from its terminal transfer
                // -- a `jmp [rsp/rbp+..]` is the runtime-table wall, a `jmp [static]`
                // is a keyed table, anything we can't statically prove stays Unknown
                // (never guessed). Fed onto the first trace so `classify` sees it.
                {
                    use vmpx_relations::dispatch::DispatchObservation;
                    let mut obs = Vec::new();
                    let mut edges = Vec::new();
                    for (&site, targets) in &result.dispatch_edges {
                        let source = dispatch_source_at(&bytes, image_base, site);
                        for &t in targets {
                            edges.push((site, t));
                            obs.push(DispatchObservation { site, target: t, source });
                        }
                    }
                    if let Some(first) = traces.first_mut() {
                        first.edges = edges;
                        first.dispatch = obs;
                    } else if !obs.is_empty() {
                        traces.push(Trace { snapshots: Vec::new(), edges, dispatch: obs });
                    }
                }
                // Static-fact fusion (M1): mine role signals from the function's
                // own code so cold static priors vote into the same relation graph
                // as the hot traces -- the "static facts + concrete traces" thesis.
                let static_facts = target_rva.and_then(|rva| {
                    let start = rva as usize;
                    bytes.get(start..(start + 1024).min(bytes.len())).map(|code| {
                        vmpx_relations::statik::extract(code, image_base + u64::from(rva), 512)
                    })
                });
                let m = vmpx_relations::discover(&Evidence { traces, static_facts });
                eprintln!(
                    "// [relations] discovered roles from {} snapshots: vip={:?} vsp={:?} handler={:?}",
                    result.dispatch_snapshots.len(),
                    m.roles.vip,
                    m.roles.vsp,
                    m.roles.handler,
                );
                // Dispatch model + static-recoverability routing hint (M2/M3).
                eprintln!(
                    "// [relations] dispatch model: {:?} (statically recoverable: {})",
                    m.dispatch,
                    vmpx_relations::dispatch::is_statically_recoverable(m.dispatch),
                );
                // Transform synthesis (M2) from DECODE-POINT evidence. The handler
                // delta is decoded from a VIP-indexed load; the codec is
                // data-independent, so (loaded value -> decoded register) is the
                // same affine (GF(2)) map even on a cold trace. For each load-site,
                // align its value sequence to each dispatch (most recent load
                // before the dispatch, by event seq) and test every register: the
                // (load-site, register) pair that fits IS the decode transform the
                // static bootstrap reported as ambiguous.
                let mut by_site: std::collections::HashMap<u64, Vec<(u64, u64)>> =
                    std::collections::HashMap::new();
                for l in &result.image_loads {
                    by_site.entry(l.load_ip).or_default().push((l.seq, l.value));
                }
                for v in by_site.values_mut() {
                    v.sort_unstable_by_key(|&(s, _)| s);
                }
                let recent = |loads: &[(u64, u64)], before: u64| -> Option<u64> {
                    let i = loads.partition_point(|&(s, _)| s < before);
                    (i > 0).then(|| loads[i - 1].1 & 0xffff_ffff)
                };
                let mut found: Option<(u64, usize, vmpx_relations::transform::AffineGf2)> = None;
                'sites: for (&site, loads) in &by_site {
                    if loads.len() < 16 {
                        continue;
                    }
                    for dst in 0..16usize {
                        if dst == vmpx_relations::evidence::RSP_IDX {
                            continue;
                        }
                        let samples: Vec<(u64, u64)> = result
                            .dispatch_snapshots
                            .iter()
                            .filter_map(|ds| {
                                recent(loads, ds.seq).map(|raw| (raw, ds.regs[dst] & 0xffff_ffff))
                            })
                            .collect();
                        let distinct_raw = {
                            let mut v: Vec<u64> = samples.iter().map(|&(r, _)| r).collect();
                            v.sort_unstable();
                            v.dedup();
                            v.len()
                        };
                        if distinct_raw < 12 || samples.iter().all(|&(_, d)| d == samples[0].1) {
                            continue;
                        }
                        if let Some(t) = vmpx_relations::transform::recover_and_validate(&samples, 32)
                            && t.matrix.iter().any(|&row| row != 0)
                        {
                            found = Some((site, dst, t));
                            break 'sites;
                        }
                    }
                }
                match found {
                    Some((site, dst, t)) => eprintln!(
                        "// [transform] decode codec RECOVERED: {:?} (32-bit) = affine_gf2(load @ {site:#x}); permutation+const={} across {} load-sites",
                        GPR64[dst], t.is_permutation_plus_constant(), by_site.len()
                    ),
                    None => eprintln!(
                        "// [transform] no affine decode found ({} load-sites, {} snapshots)",
                        by_site.len(),
                        result.dispatch_snapshots.len()
                    ),
                }
                // M3 (role -> devirt integration): drive the semantic stream-decoder
                // with the discovered roles + a concrete snapshot from the real run.
                // The decoder executes each handler's own native code, so from a real
                // VM-dispatch state it recovers the actual handler sequence --
                // devirtualization from the autonomously discovered method, no
                // hand-set roles. Output quality tracks the seed's context fidelity.
                {
                    use iced_x86::Register;
                    use vmpx_vm::{VmSeed, semantic_stream_decode};
                    let img_lo = image_base;
                    let img_hi = image_base + bytes.len() as u64;
                    let vip_reg = m.roles.vip.unwrap_or(Register::RBX);
                    let vip_i = vmpx_relations::evidence::gpr_index(vip_reg).unwrap_or(3);
                    if let Some(ds) = result
                        .dispatch_snapshots
                        .iter()
                        .find(|ds| ds.regs[vip_i] >= img_lo && ds.regs[vip_i] < img_hi)
                    {
                        let seed = VmSeed {
                            regs: (0..16).map(|i| (GPR64[i], ds.regs[i])).collect(),
                            mem: Vec::new(),
                            dispatch_reg: GPR64[ds.dispatch_reg],
                            vip_reg,
                            key_reg: m.roles.handler.unwrap_or(Register::RAX),
                            vsp_reg: m.roles.vsp.unwrap_or(Register::RSP),
                        };
                        let stream = semantic_stream_decode(&input_pe, ds.site, &seed, 256, 200_000);
                        eprintln!(
                            "// [m3] semantic stream-decode from dispatch {:#x} (vip={vip_reg:?}): {} handlers recovered",
                            ds.site,
                            stream.len()
                        );
                        for (i, s) in stream.iter().take(8).enumerate() {
                            eprintln!(
                                "// [m3]   handler[{i}] @ {:#x} vip={:#x} vsp={:#x}",
                                s.handler.0, s.vip, s.vsp
                            );
                        }
                    }
                }
            }
            match result.observed.branch_targets.first().map(|bt| bt.site_vip) {
            Some(vip) => {
                eprintln!(
                    "// [dynamic] seeding VIP {vip:#x} ({} edges, {} discovered VMs, {} steps)",
                    result.observed.branch_targets.len(),
                    result.discovered.len(),
                    result.steps,
                );
                crate::decoded_splice::set_seed_override(Some(vip));
            }
            None => eprintln!(
                "// [dynamic] no VM dispatch observed to seed (steps={}, stop={:?}, discovered={})",
                result.steps,
                result.stop,
                result.discovered.len(),
            ),
            }
        }
        Err(e) => eprintln!("// [dynamic] detonation could not start: {e:?}"),
    }
}
