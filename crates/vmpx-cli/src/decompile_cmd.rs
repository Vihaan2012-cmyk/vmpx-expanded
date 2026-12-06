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
        seed_from_detonation(&o.input, &bytes);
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
    for (full, short, stub) in targets {
        // Keep the full mangled symbol in a comment; use the short readable name
        // as the function identifier.
        if full == short {
            println!("// ==== {short} [{stub:#x}]");
        } else {
            println!("// ==== {short} [{stub:#x}]  ({full})");
        }
        match vm_one(o, &pe, &short, stub) {
            Ok(()) => {}
            Err(e) => println!("// {short}: {e}\n"),
        }
    }
    Ok(())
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

fn native(o: &Options, bytes: &[u8]) -> Result<()> {
    let pe = PeImage::parse(bytes).context("not a supported PE")?;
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
    // Explicit RVAs take precedence over the export scan: decompile exactly
    // those native functions (e.g. the mutated natives that `auto` relocates).
    if !o.rvas.is_empty() {
        for rva in &o.rvas {
            let name = format!("native_{rva:x}");
            println!("// ==== {name} [{rva:#x}]");
            // PROVEN_FP models call terminators (a `call` becomes Terminator::Call
            // with the clobber modeled), so the lift can follow past it. The labeled
            // stack-disjoint relaxation lifts blocks PROVEN_FP refuses only on a
            // possible load/store alias (the dominant not-lifted cause on mutated
            // engine code); blocks that use it carry `assumes_stack_disjoint`.
            // Graceful degradation on a may-alias load (honest opaque value) keeps the
            // block's independent flags, recovering branch conditions the aliasing
            // refusal would otherwise sink. Sound for the readable decompile: the
            // roundtrip check compares IR to IR, and the opaque load is self-evident.
            let relaxed = CfgOptions {
                assume_stack_disjoint: true,
                opaque_unprovable_load: true,
                ..CfgOptions::PROVEN_FP
            };
            let cfg = match recover_native_cfg_pe_with(&pe, Rva(*rva), relaxed) {
                Ok(c) => c,
                Err(e) => {
                    println!("// {name}: cfg recovery failed: {e}\n");
                    continue;
                }
            };
            match vmpx_decompile::native::lower(&cfg, &name)
                .and_then(|f| vmpx_decompile::decompile(&f))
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
fn seed_from_detonation(input_path: &std::path::Path, bytes: &[u8]) {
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
    let opts = vmpx_emulate::DetonateOptions {
        export_reference,
        max_steps,
        vm_discover: true,
        ..base
    };
    match vmpx_emulate::detonate(&input_pe, &opts) {
        Ok(result) => match result.observed.branch_targets.first().map(|bt| bt.site_vip) {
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
        },
        Err(e) => eprintln!("// [dynamic] detonation could not start: {e:?}"),
    }
}
