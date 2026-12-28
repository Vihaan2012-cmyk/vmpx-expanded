//! `vmpx follow`: the NEW EXPERIMENTAL recovery engine as a first-class command.
//!
//! This is the symbolic computed-ret / VM follower ([`vmpx_disasm::follow`])
//! promoted out of the `stubsym` prototype into the main CLI path. It keeps
//! `rsp` concrete and every other register/flag symbolic, folds opaque
//! predicates via `as_const`, and decides each control transfer by execution --
//! which resolves VMProtect's `add r11, rsp` stack-relative handler table with
//! no host. Unlike the proven bootstrap tracer it does not require a
//! register-indirect dispatch loop; it executes any construction it can decode.
//!
//! Modes (pick one; default = single-path follow from the start RVA):
//!   --stubs       list import stubs (resolved + unresolved) and exit
//!   --roles       classify VM roles (VIP/VSP/key/handlers) + nested VMs
//!   --enumerate   fork every undecidable branch; report all reachable termini
//!   --summarize N bottom-up output-domain summary of the first N import stubs

use std::path::PathBuf;

use anyhow::{Context, Result};
use vmpx_disasm::{
    FollowOptions, FollowOutcome, FollowReport, OutputDomain, VmInstance, enumerate_functions,
    follow, follow_enumerate, resolve_import_stubs,
};
use vmpx_pe::PeImage;

/// Parsed `vmpx follow` options (decoupled from the clap enum).
pub struct Options {
    pub input: PathBuf,
    /// Start RVA. `None` => the first unresolved import stub.
    pub rva: Option<u32>,
    pub stubs: bool,
    pub roles: bool,
    pub enumerate: bool,
    pub summarize: Option<usize>,
    /// Force undecidable conditional branches: `Some(false)` = clean/pass arm.
    pub force_branch: Option<bool>,
    pub max_steps: usize,
    pub max_mem_cells: usize,
    pub max_paths: usize,
}

/// Entry point for `vmpx follow`.
///
/// # Errors
/// Returns on unreadable/unparseable input or when no start point can be found.
pub fn run(o: Options) -> Result<()> {
    let data = std::fs::read(&o.input).with_context(|| format!("read {}", o.input.display()))?;
    let pe = PeImage::parse(&data)
        .with_context(|| format!("{} is not a parseable PE", o.input.display()))?;
    let base = pe.optional.image_base.0;

    let stub_report = resolve_import_stubs(&pe);

    if o.stubs {
        println!(
            "[follow] import stubs: {} examined, {} resolved, {} unresolved",
            stub_report.sites_examined,
            stub_report.resolved.len(),
            stub_report.unresolved.len()
        );
        for r in stub_report.resolved.iter().take(40) {
            println!(
                "  resolved  site={:#x} stub={:#x} slot={:#x} {}::{}",
                r.site.0,
                r.stub.0,
                r.iat_slot.0,
                r.module,
                r.symbol.clone().unwrap_or_else(|| {
                    r.ordinal.map_or_else(|| "?".to_owned(), |n| format!("#{n}"))
                })
            );
        }
        for u in stub_report.unresolved.iter().take(40) {
            println!("  unresolved site={:#x} stub={:#x} ({})", u.site.0, u.stub.0, u.reason);
        }
        return Ok(());
    }

    // Resolve the start RVA: explicit --rva, else the first unresolved stub.
    let start = match o.rva {
        Some(r) => r,
        None => stub_report
            .unresolved
            .first()
            .map(|s| s.site.0)
            .context("no --rva given and no unresolved import stub to start from")?,
    };

    let opts = FollowOptions {
        max_steps: o.max_steps,
        max_mem_cells: o.max_mem_cells,
        collect_roles: o.roles,
        force_branch: o.force_branch,
        ..FollowOptions::default()
    };

    // --summarize N: bottom-up output-domain summary over the first N stubs.
    if let Some(n) = o.summarize {
        let sample: Vec<u32> = stub_report.unresolved.iter().take(n).map(|s| s.site.0).collect();
        if sample.is_empty() {
            println!("[follow] no unresolved stubs to summarize");
            return Ok(());
        }
        let sums = enumerate_functions(&pe, &data, &sample, &opts);
        let with_output = sums.values().filter(|s| s.returned).count();
        println!("[follow] summarized {} function(s), {with_output} returned a domain", sums.len());
        for (rva, s) in &sums {
            println!("  {:#x}  {}  ({} steps)", rva, domain_str(&s.domain), s.steps);
        }
        return Ok(());
    }

    // --enumerate: fork every undecidable branch, report all termini.
    if o.enumerate {
        let outs =
            follow_enumerate(&pe, &data, start, &opts, &std::collections::BTreeMap::new(), o.max_paths);
        println!("[follow] enumerated {} terminus/termini from {start:#x}", outs.len());
        for out in &outs {
            println!("  {}", outcome_str(out, base));
        }
        return Ok(());
    }

    // Default: single-path follow from the start RVA.
    let rep = follow(&pe, &data, start, &opts);
    print_report(&rep, start, base);
    Ok(())
}

fn print_report(rep: &FollowReport, start: u32, base: u64) {
    println!("[follow] from {start:#x}: {}", outcome_str(&rep.outcome, base));
    println!(
        "  {} transfer(s), {} step(s), {} image read(s), {} symbolic store(s)",
        rep.transfers,
        rep.steps,
        rep.data_reads.len(),
        rep.sym_store_count
    );
    if let Some(d) = &rep.return_domain {
        println!("  return domain: {}", domain_str(d));
    }
    if let Some(d) = &rep.xmm0_domain {
        println!("  xmm0 domain: {}", domain_str(d));
    }
    if !rep.output_stores.is_empty() {
        println!("  output stores ({}):", rep.output_stores.len());
        for (addr, bits, dom) in &rep.output_stores {
            println!("    *(u{bits})({addr}) = {}", domain_str(dom));
        }
    }
    for vm in &rep.vms {
        print_vm(vm);
    }
    if rep.vms.len() > 1 {
        println!("  !! {} distinct VM role-signatures (NESTED VMs)", rep.vms.len());
    }
}

fn print_vm(vm: &VmInstance) {
    let site = vm
        .dispatch_sites
        .first()
        .map_or_else(|| "?".to_owned(), |(s, r)| format!("{s:#x}({r})"));
    println!(
        "  VM: {} dispatch site(s), {} virtual instr(s), {} handler(s), lead {site}",
        vm.dispatch_sites.len(),
        vm.virtual_instrs,
        vm.handlers
    );
    println!(
        "      VIP={} VSP={} key={}",
        vm.vip.as_deref().unwrap_or("?"),
        vm.vsp.as_deref().unwrap_or("?"),
        vm.key.as_deref().unwrap_or("?")
    );
}

fn domain_str(d: &OutputDomain) -> String {
    match d {
        OutputDomain::Constant(v) => format!("constant {v:#x}"),
        OutputDomain::Boolean => "boolean {0,1}".to_owned(),
        OutputDomain::Symbolic(s) => format!("symbolic f(inputs) = {s}"),
        OutputDomain::DidNotReturn => "did-not-return".to_owned(),
    }
}

fn outcome_str(o: &FollowOutcome, _base: u64) -> String {
    match o {
        FollowOutcome::Resolved { target, in_image, import_slot } => {
            let slot = import_slot
                .map(|(rva, bits)| format!(" [import slot rva={rva:#x}:{bits}]"))
                .unwrap_or_default();
            format!(
                "RESOLVED target={target:#x} ({}){slot}",
                if *in_image { "in-image" } else { "out-of-image" }
            )
        }
        FollowOutcome::IatThunk { slot_rva } => format!("IAT thunk, slot rva={slot_rva:#x}"),
        FollowOutcome::Segment { seg, disp } => {
            format!("SEGMENT {seg}:[{disp:#x}] (environment-dependent)")
        }
        FollowOutcome::ContextDependent { what, needs } => {
            format!("CONTEXT-DEPENDENT: {what} -- needs {needs}")
        }
        FollowOutcome::Returned => "clean RETURN to caller".to_owned(),
        FollowOutcome::ForkNeeded { branch_rva } => format!("undecidable branch at {branch_rva:#x}"),
        FollowOutcome::Blocked(s) => format!("BLOCKED: {s}"),
        FollowOutcome::Budget => "step budget exhausted".to_owned(),
        FollowOutcome::MemoryCapped => "memory cap hit".to_owned(),
    }
}
