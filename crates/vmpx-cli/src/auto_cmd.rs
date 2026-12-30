//! `vmpx auto`: one command that takes a mapped VMProtect image to a clean PE.
//!
//! It analyses the binary, chooses its own settings, discovers the protector
//! references in the application's own code, and runs every stage -- directory
//! rebuild, strip, OEP recovery, native relocation, guard devirtualization,
//! import binding -- reporting each with structured progress logging.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Register};
use vmpx_mutation::{CfgOptions, recover_native_cfg_pe_with};
use vmpx_pe::{PeImage, Rva};
use vmpx_rebuild::{
    AppendSection, append_section, directory_relocate::rebuild_all_directories, next_section_rva,
    retarget_direct_branch, retarget_rip_relative, set_entry_point, validate_for_loader,
};
use vmpx_unpack::{UnpackLimits, locate_packer_table, unpack_to_mapped_image};
use vmpx_vm::{VmDiscoveryLimits, analyze_vm_entry_at, discover_vm_entries};

use crate::logkit::Log;

pub struct Options {
    pub input: PathBuf,
    /// Output image. When `dir` is set and this is relative, it is placed there.
    pub output: PathBuf,
    /// Directory for the output (and any future side artifacts); created if
    /// absent. When unset, the output path is used as given.
    pub dir: Option<PathBuf>,
    /// Post-init snapshot (VMPXSNP1) for import recovery; without it, imports
    /// stay as they are and that stage is skipped.
    pub snapshot: Option<PathBuf>,
    /// Print the full per-step trace on the terminal (`--log`). The file
    /// transcript is always full regardless.
    pub verbose: bool,
    /// Where to write the full transcript; defaults to the output with a `.log`
    /// extension.
    pub log_file: Option<PathBuf>,
    /// Treat the input as a packed on-disk `.dll`/`.exe`: unpack it to a mapped
    /// analysis image first.
    pub unpack: bool,
    /// Never prompt; assume "no" for every optional step (for scripts).
    pub yes_to_all_defaults: bool,
    /// Detonate to recover imports when no snapshot is given, running up to this
    /// many instructions. `None` leaves detonation to the interactive prompt.
    pub detonate_steps: Option<u64>,
    /// When detonating to recover imports, also persist the post-init emulator
    /// state as a reusable VMPXSNP1 snapshot at this path (the same format
    /// `--snapshot` consumes). Setting it implies detonation when no snapshot is
    /// given, so a later run can skip detonation with `--snapshot`.
    pub save_snapshot: Option<PathBuf>,
    /// Embed DWARF debug symbols (named reconstructed functions) in the clean PE.
    pub emit_dwarf: bool,
    /// Guard-devirtualization worker threads. `None` uses the machine default (or
    /// `VMPX_GUARD_THREADS`); `batch` sets it so concurrent files divide the cores.
    pub guard_threads: Option<usize>,
    /// Treat the input as protected even when detection finds no strong evidence
    /// (same effect as `VMPX_FORCE=1`): process it instead of refusing. For a
    /// suspected detector false negative (VMProtect 3 with renamed sections +
    /// dynamic IAT).
    pub force: bool,
}

/// Options for the `batch` subcommand.
pub struct BatchOptions {
    /// Alternating INPUT OUTPUT paths (even length).
    pub pairs: Vec<PathBuf>,
    pub jobs: Option<usize>,
    pub verbose: bool,
    pub unpack: bool,
    pub detonate_steps: Option<u64>,
}

/// Run `auto` on each INPUT->OUTPUT pair concurrently, as isolated subprocesses,
/// dividing the guard-devirtualization threads across the running jobs so their
/// single-threaded unpack/strip stages overlap. Each file's transcript lands in
/// its own `<output>.log`; one result line is printed per file.
pub fn run_batch(o: BatchOptions) -> Result<(), String> {
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::sync::Mutex;
    use std::time::Instant;

    if o.pairs.len() % 2 != 0 {
        return Err("batch takes INPUT OUTPUT pairs -- an even number of paths".to_owned());
    }
    let pairs: Vec<(PathBuf, PathBuf)> = o
        .pairs
        .chunks_exact(2)
        .map(|c| (c[0].clone(), c[1].clone()))
        .collect();
    if pairs.is_empty() {
        return Err("batch needs at least one INPUT OUTPUT pair".to_owned());
    }
    let exe =
        std::env::current_exe().map_err(|e| format!("cannot locate the vmpx executable: {e}"))?;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    // Default to SEQUENTIAL: the guard phase is CPU-bound and saturates the cores,
    // and the unpack is now parallel too, so running files one-at-a-time with ALL
    // cores each is as fast as (often faster than) splitting cores across
    // concurrent files -- and it avoids leaving a finished job's cores idle while a
    // slower sibling is still running. `--jobs N` opts into N-at-a-time (each file
    // then gets cores/N guard threads), useful to overlap many small files.
    let jobs = o.jobs.unwrap_or(1).clamp(1, pairs.len());
    let per_job = (cores / jobs).max(1);
    let total = pairs.len();
    eprintln!(
        "[batch] {total} file(s), {jobs} at a time, {} guard thread(s) each ({cores} cores)",
        if jobs == 1 { cores } else { per_job }
    );

    let queue: Mutex<VecDeque<(usize, PathBuf, PathBuf)>> =
        Mutex::new(pairs.into_iter().enumerate().map(|(i, (a, b))| (i, a, b)).collect());
    let failures: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let next = queue.lock().unwrap().pop_front();
                let Some((i, input, output)) = next else { break };
                if let Some(parent) = output.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let t0 = Instant::now();
                let mut cmd = Command::new(&exe);
                cmd.arg("auto").arg(&input).arg(&output).arg("--no-prompt");
                if o.unpack {
                    cmd.arg("--unpack");
                }
                if o.verbose {
                    cmd.arg("--log");
                }
                if let Some(n) = o.detonate_steps {
                    cmd.arg("--detonate-steps").arg(n.to_string());
                }
                cmd.env("VMPX_GUARD_THREADS", per_job.to_string());
                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                // A short tag per file (the output's directory, e.g. win/xa) so the
                // relayed lines of concurrent files stay distinguishable.
                let tag = output
                    .parent()
                    .and_then(|p| p.file_name())
                    .or_else(|| input.file_stem())
                    .map_or_else(|| (i + 1).to_string(), |s| s.to_string_lossy().into_owned());
                let ok = match cmd.spawn() {
                    Ok(mut child) => {
                        // Relay the child's concise stage output, prefixed. Guard
                        // detail is gated, so this stays to a few lines per stage
                        // plus the [guards] heartbeat.
                        let etag = tag.clone();
                        let err_thread = child.stderr.take().map(|e| {
                            std::thread::spawn(move || {
                                for line in BufReader::new(e).lines().map_while(Result::ok) {
                                    eprintln!("[{etag}] {line}");
                                }
                            })
                        });
                        if let Some(out) = child.stdout.take() {
                            for line in BufReader::new(out).lines().map_while(Result::ok) {
                                eprintln!("[{tag}] {line}");
                            }
                        }
                        if let Some(h) = err_thread {
                            let _ = h.join();
                        }
                        matches!(child.wait(), Ok(st) if st.success())
                    }
                    Err(e) => {
                        eprintln!("[{tag}] spawn failed: {e}");
                        false
                    }
                };
                let secs = t0.elapsed().as_secs();
                eprintln!(
                    "[batch {}/{total}] {} {} ({secs}s) -> {}",
                    i + 1,
                    if ok { "ok  " } else { "FAIL" },
                    input.display(),
                    output.display()
                );
                if !ok {
                    failures.lock().unwrap().push(input);
                }
            });
        }
    });

    let failed = failures.into_inner().unwrap();
    if failed.is_empty() {
        eprintln!("[batch] all {total} file(s) complete");
        Ok(())
    } else {
        Err(format!(
            "{}/{total} file(s) failed: {}",
            failed.len(),
            failed.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        ))
    }
}

const EXEC: u32 = 0x2000_0000;
const RX: u32 = 0x6000_0020;

/// Whether a section belongs to the protector rather than the original image.
///
/// VMProtect names its sections `.vmp0`/`.vmp1`/... in some builds but randomizes
/// them to garbage (`.>QI`, `..O>`) in others, so identity cannot be a `.vmp`
/// prefix match -- that overfits to the one sample. Instead a section is the
/// protector's unless its name is one a normal toolchain emits. Our own rebuilt
/// sections (`.vmpxdir`, `.vmpxdv`) are added only after the strip list is taken,
/// so they never reach this test during discovery.
fn is_protector_section(name: &str) -> bool {
    // Known toolchain / loader sections (8-char truncations included, e.g.
    // `.eh_frame` -> `.eh_fram`). A `.debug_*` or `.rsrc$xx` matches by prefix.
    const STANDARD: &[&str] = &[
        ".text", ".data", ".rdata", ".idata", ".edata", ".pdata", ".xdata",
        ".bss", ".tls", ".reloc", ".rsrc", ".eh_fram", ".crt", ".gfids",
        ".giats", ".00cfg", ".sxdata", ".debug", ".ndata", ".didat", ".drectve",
        // GCC/MinGW toolchain sections (systems.xpl is MinGW-built): read-only
        // data, CRT ctor/dtor tables, the Java class registry and the truncated
        // `.gcc_except_table`. Unwind handlers and code reference these, so they
        // are standard, never protector sections. (`.rdata` above is the MSVC
        // spelling; `.rodata` is the GCC one.)
        ".rodata", ".ctors", ".dtors", ".CRT", ".jcr", ".gcc_exc", ".data.re",
        // MSVC read-only data (e.g. jump/function tables under /Gy); not a dot
        // section, so it would otherwise be mistaken for a protector section.
        "_RDATA",
    ];
    if name.starts_with(".vmp") {
        return true;
    }
    !STANDARD.iter().any(|s| name == *s || name.starts_with(s))
}

/// A protector reference the application's own code makes.
struct Targets {
    /// VM entries reached from native code (guards) -> confidence.
    guards: Vec<u32>,
    /// Mutated native functions relocated into the protector.
    natives: Vec<u32>,
    /// Export-sourced VM entries: the application's OWN virtualized functions
    /// (an exported symbol points at a VM entry stub), not integrity guards. They
    /// are devirtualized with a large budget and are NEVER neutralized to a pass
    /// stub -- stubbing an export to a constant silently corrupts the binary's
    /// contract. Subset of `guards`.
    payloads: BTreeSet<u32>,
}

/// Protector-named sections that are really relocated application code, kept in
/// place rather than stripped. VMProtect can rename `.text` and move application
/// functions into the renamed section; such a section is pure executable code
/// (the `.text` characteristics) that the exception table densely describes, and
/// its functions already work at their RVAs and reference only retained sections,
/// so removing it and relocating 1000+ functions is both unnecessary and fragile.
/// The opaque protector sections -- VM runtime, bytecode, the rebuilt IAT -- are
/// not pure code and stay removable.
fn retained_protector_sections(pe: &PeImage<'_>) -> BTreeSet<String> {
    // Executable code densely covered by `.pdata`: CODE | EXECUTE | READ set and
    // not writable, with >= DENSE exception-function entries. The `.pdata` density
    // is the real discriminator between a protector-renamed application `.text`
    // (hundreds/thousands of functions) and the opaque VM runtime/bytecode (few or
    // none); writable sections are live VM state and stay excluded. INITIALIZED_DATA
    // is NOT disqualifying: VMProtect marks some relocated-code sections CODE+DATA
    // (systems.xpl's `.vmp2`: `0x6800_0060`, 4.4 MiB, dense `.pdata`, holding the
    // app's own mutated natives) -- excluding on the data bit stripped it and
    // stranded every native that lived there. Matched by mask, not exact equality:
    // VMProtect copies the real `.text` characteristics verbatim, which on some
    // binaries carry extra flags (NOT_PAGED 0x0800_0000) that an exact
    // `0x6000_0020` test rejected -- how A380's `.IG(` (`0x6000_0020`) was retained
    // but win.xpl's `.K9-` (`0x6800_0020`, 15 MiB, 921 `.pdata`) was not.
    const CODE: u32 = 0x6000_0020; // CNT_CODE | MEM_EXECUTE | MEM_READ
    const NON_CODE: u32 = 0x8000_0000; // MEM_WRITE only (INITIALIZED_DATA is allowed)
    const DENSE: usize = 64;
    let mut pdata: BTreeMap<usize, usize> = BTreeMap::new();
    for function in &pe.report().exception_functions {
        if let Some(section) = pe
            .sections
            .iter()
            .find(|s| s.contains_mapped_rva(function.begin))
        {
            *pdata.entry(section.index).or_default() += 1;
        }
    }
    // A small, read-only, non-executable protector section is application
    // read-only data left in place (a jump table, or the string table the app's
    // `lea`s point at); the application references it where it sits, so removing
    // it only strands those references. The multi-MB VM runtime is executable and
    // so excluded, and writable sections (live VM state) are too.
    const READ: u32 = 0x4000_0000;
    const EXECUTE: u32 = 0x2000_0000;
    const WRITE: u32 = 0x8000_0000;
    const SMALL_DATA: u32 = 0x1_0000;
    let mut retained: BTreeSet<String> = pe
        .sections
        .iter()
        .filter(|s| {
            if !is_protector_section(s.name.as_str()) {
                return false;
            }
            let code = (s.characteristics & CODE) == CODE
                && (s.characteristics & NON_CODE) == 0
                && pdata.get(&s.index).copied().unwrap_or(0) >= DENSE;
            let ro_data = (s.characteristics & READ) != 0
                && (s.characteristics & (EXECUTE | WRITE)) == 0
                && s.virtual_size <= SMALL_DATA;
            code || ro_data
        })
        .map(|s| s.name.as_str().to_owned())
        .collect();
    // Principled, reference-based retention: also keep any section the retained
    // application code points into, regardless of its name or characteristics.
    retained.extend(referenced_protector_sections(pe));
    retained
}

/// Protector-named sections the retained application code actually references
/// (via a RIP-relative operand, the common x64 code->data reference). A section
/// the kept code points into must stay mapped where it sits -- stripping it
/// would strand those references -- so this is the principled, reference-based
/// half of the retain decision, complementing the name/characteristic heuristics
/// above. Bounded to small candidate sections: the large VM runtime is the
/// protector (removed), and large relocated code is retained by the code rule.
fn referenced_protector_sections(pe: &PeImage<'_>) -> BTreeSet<String> {
    const MAX_SECTION: u32 = 0x4_0000; // only enumerate small candidate sections (<=256 KiB)
    const BUDGET: usize = 20_000_000;
    let span = |s: &vmpx_pe::Section| s.virtual_size.max(s.size_of_raw_data);
    let candidates: Vec<&vmpx_pe::Section> = pe
        .sections
        .iter()
        .filter(|s| is_protector_section(s.name.as_str()) && span(s) > 0 && span(s) <= MAX_SECTION)
        .collect();
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    // Targets: every RVA inside a small candidate section. Sources: exclude every
    // protector section, so only references FROM retained application code count.
    let mut target_rvas: BTreeSet<Rva> = BTreeSet::new();
    for s in &candidates {
        let start = s.virtual_address.0;
        for off in 0..span(s) {
            if let Some(rva) = start.checked_add(off) {
                target_rvas.insert(Rva(rva));
            }
        }
    }
    let excluded: Vec<(Rva, Rva)> = pe
        .sections
        .iter()
        .filter(|s| is_protector_section(s.name.as_str()))
        .filter_map(|s| s.virtual_address.0.checked_add(span(s)).map(|end| (s.virtual_address, Rva(end))))
        .collect();
    let Ok(report) =
        vmpx_disasm::find_ip_relative_references_resync(pe, &target_rvas, &excluded, BUDGET)
    else {
        return BTreeSet::new();
    };
    let mut referenced = BTreeSet::new();
    for reference in &report.references {
        if let Some(s) = pe.sections.iter().find(|s| s.contains_mapped_rva(reference.target_rva)) {
            if is_protector_section(s.name.as_str()) {
                referenced.insert(s.name.as_str().to_owned());
            }
        }
    }
    referenced
}

/// Every protector address the application's `.text` transfers into, classified.
fn discover(log: &Log, pe: &PeImage<'_>, bytes: &[u8]) -> Targets {
    let base = pe.optional.image_base.0;
    let soi = pe.optional.size_of_image;
    // Relocated application code (e.g. a renamed `.text`) is retained in place, so
    // only a reference into a *removed* protector section needs an action: a
    // transfer into retained code already resolves.
    let retained = retained_protector_sections(pe);
    let removed_target = |rva: u32| {
        pe.sections
            .iter()
            .find(|s| s.contains_mapped_rva(Rva(rva)))
            .is_some_and(|s| {
                is_protector_section(s.name.as_str()) && !retained.contains(s.name.as_str())
            })
    };
    // `.pdata` extents plus every executable section's uncovered gaps.
    let mut ranges: Vec<(u32, u32)> = pe
        .report()
        .exception_functions
        .iter()
        .map(|f| (f.begin.0, f.end.0))
        .filter(|(b, e)| e > b && e - b <= 0x10_0000)
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (b, e) in ranges.clone() {
        match merged.last_mut() {
            Some(last) if b <= last.1 => last.1 = last.1.max(e),
            _ => merged.push((b, e)),
        }
    }
    for section in pe.sections.iter().filter(|s| s.characteristics & EXEC != 0) {
        if is_protector_section(section.name.as_str()) {
            continue;
        }
        let start = section.virtual_address.0;
        let size = section.virtual_size.max(section.size_of_raw_data);
        let mut cursor = start;
        for (b, e) in &merged {
            if *e <= start || *b >= start + size {
                continue;
            }
            if *b > cursor {
                ranges.push((cursor, (*b).min(start + size)));
            }
            cursor = cursor.max(*e);
        }
        if cursor < start + size {
            ranges.push((cursor, start + size));
        }
    }

    let mut targets: BTreeSet<u32> = BTreeSet::new();
    for (begin, end) in ranges {
        let section_is_vmp = pe
            .sections
            .iter()
            .find(|s| s.contains_mapped_rva(Rva(begin)))
            .is_some_and(|s| is_protector_section(s.name.as_str()));
        if section_is_vmp {
            continue;
        }
        let Ok(offset) = pe.rva_to_file_offset(Rva(begin)) else {
            continue;
        };
        let from = offset.0 as usize;
        let to = from.saturating_add((end - begin) as usize).min(bytes.len());
        let Some(code) = bytes.get(from..to) else {
            continue;
        };
        let mut decoder = Decoder::with_ip(64, code, base + u64::from(begin), DecoderOptions::NONE);
        while decoder.can_decode() {
            let instruction = decoder.decode();
            if instruction.is_invalid() {
                break;
            }
            let mut mark = |va: u64| {
                if let Some(rva) = va.checked_sub(base).and_then(|v| u32::try_from(v).ok())
                    && rva < soi
                    && removed_target(rva)
                {
                    targets.insert(rva);
                }
            };
            if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::UnconditionalBranch
            ) && instruction.near_branch64() != 0
            {
                mark(instruction.near_branch64());
            }
            if instruction.memory_base() == Register::RIP {
                // mov r,[slot] where slot holds a protector pointer.
                if let Some(slot) = instruction
                    .ip_rel_memory_address()
                    .checked_sub(base)
                    .and_then(|v| u32::try_from(v).ok())
                    && let Ok(off) = pe.rva_to_file_offset(Rva(slot))
                    && let Some(q) = bytes
                        .get(off.0 as usize..off.0 as usize + 8)
                        .and_then(|s| s.try_into().ok())
                        .map(u64::from_le_bytes)
                {
                    mark(q);
                }
            }
        }
    }

    // Seed every function the exception table places inside a protector section.
    // The transfer scan above finds only functions reached by a direct call/jmp
    // from scanned code; a mutated or virtualized function is often reached only
    // indirectly, through the export table, or from inside the protector, so the
    // scan misses it. `.pdata` still records its entry, so seeding from it lifts
    // coverage from "directly reachable" to "every protector-resident function
    // with unwind info".
    for function in &pe.report().exception_functions {
        let rva = function.begin.0;
        if rva < soi && removed_target(rva) {
            targets.insert(rva);
        }
    }

    // Export-seeded VM entries are the authoritative guard list. The scan above
    // reaches targets through native transfers and `.pdata`, then re-scores each
    // with an executable-scan source -- which drops the loader-reachable credit a
    // genuine export-reached entry earns, so a virtualized function lands one
    // notch under the bar and is misread as a mutated native. Full discovery
    // seeds from the export table and scores each entry under its real source, so
    // its confident entries settle the VM-entry question before the per-target
    // re-score runs.
    let discovery = discover_vm_entries(pe, VmDiscoveryLimits::default()).ok();
    let vm_entries: BTreeMap<u32, u8> = discovery
        .as_ref()
        .map(|report| {
            report
                .entries
                .iter()
                .filter(|entry| entry.confidence >= 80)
                .map(|entry| (entry.rva.0, entry.confidence))
                .collect()
        })
        .unwrap_or_default();
    // A genuine guard is a VM entry reached by a direct native branch (the
    // protector's own code invoking its integrity/timing checks). Every OTHER
    // high-confidence VM entry is the application's own virtualized function --
    // and crucially that includes INTERNAL functions found by executable scan,
    // not just export-table ones. Classifying by export source alone mislabels a
    // plugin's ~hundreds of internal functions as guards (the systems.xpl "818
    // guards" bug); the native-reached criterion is the sound one.
    let native_reached: BTreeSet<u32> =
        vmpx_vm::classify_guard_entries(pe).into_iter().map(|g| g.rva).collect();
    for rva in vm_entries.keys() {
        targets.insert(*rva);
    }

    // Classify: a VM entry (confidence >= 80) is a guard; a target whose native
    // CFG recovers but is not a VM entry is a mutated native.
    let options = CfgOptions {
        model_calls: true,
        ..CfgOptions::PROVEN
    };
    let (mut guards, mut natives) = (Vec::new(), Vec::new());
    for rva in targets {
        if let Some(confidence) = vm_entries.get(&rva) {
            let kind = if native_reached.contains(&rva) {
                "guard (native-reached VM entry"
            } else {
                "user function (VM entry"
            };
            log.trace(&format!("{rva:#x}"), &format!("{kind}, confidence {confidence})"));
            guards.push(rva);
            continue;
        }
        let candidate = analyze_vm_entry_at(pe, Rva(rva), VmDiscoveryLimits::default());
        if candidate.as_ref().is_some_and(|c| c.confidence >= 80) {
            log.trace(
                &format!("{rva:#x}"),
                &format!(
                    "guard (VM entry, confidence {})",
                    candidate.as_ref().map_or(0, |c| c.confidence)
                ),
            );
            guards.push(rva);
        } else if recover_native_cfg_pe_with(pe, Rva(rva), options).is_ok() {
            log.trace(&format!("{rva:#x}"), "mutated native");
            natives.push(rva);
        } else if candidate.is_some() {
            log.trace(&format!("{rva:#x}"), "guard (VM entry, low confidence)");
            guards.push(rva); // a VM entry the scorer was unsure of
        } else {
            log.trace(
                &format!("{rva:#x}"),
                "unclassified protector target (left as-is)",
            );
        }
    }
    // Payloads = every discovered VM entry that is NOT a native-reached guard
    // (the application's own virtualized functions, internal + exported). They
    // devirtualize via the same worklist as guards but are named / role-recovered
    // as user functions and are never neutralized to a pass stub.
    let payloads: BTreeSet<u32> =
        guards.iter().copied().filter(|rva| !native_reached.contains(rva)).collect();
    let true_guards = guards.len().saturating_sub(payloads.len());
    log.info(&format!(
        "reached {} protector target(s): {} guard(s), {} user function(s), {} mutated native(s)",
        guards.len() + natives.len(),
        true_guards,
        payloads.len(),
        natives.len()
    ));
    Targets { guards, natives, payloads }
}

/// One target's recovered roles + body, produced off-thread and logged on the
/// main thread (so the `!Sync` [`Log`] is never touched from a worker).
#[derive(Default)]
struct RoleRec {
    rva: u32,
    role_panicked: bool,
    role: Option<String>,
    nested: Option<String>,
    body_panicked: bool,
    body: Option<String>,
    body_c: Option<String>,
}

/// Recover VM roles for each export payload with the symbolic computed-ret
/// follower -- the static role resolver (no run): VIP/VSP/key + handler and
/// virtual-instruction counts. This is where auto surfaces the real role
/// assignment for the application's own virtualized functions; it is bounded and
/// panic-caught so a pathological function degrades to a warning.
///
/// Each target runs the follower ONCE: roles and the return-value body are both
/// derived from the same report. Targets are independent, so they run in parallel
/// by default (set `VMPX_SINGLE_THREAD` to force serial); results stream back to
/// this thread, which logs them and ticks progress (`Log` is `!Sync`).
fn recover_vm_roles(
    log: &Log,
    pe: &PeImage<'_>,
    bytes: &[u8],
    targets: &Targets,
    output: &std::path::Path,
) {
    if targets.payloads.is_empty() {
        return;
    }
    log.start("Recovering VM roles (symbolic follower)");
    let total = targets.payloads.len();
    // ~20 visible progress ticks across the payload set.
    let stride = (total / 20).max(1);
    let mut bodies: Vec<(u32, String)> = Vec::new();

    // Heavy per-target work (runs on a worker thread when parallel). One follow
    // report feeds both the roles and the reconstructed body (summarize_report).
    let compute = |rva: u32| -> RoleRec {
        let opts = vmpx_disasm::FollowOptions { collect_roles: true, max_steps: 800_000, ..Default::default() };
        let mut rec = RoleRec { rva, ..RoleRec::default() };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vmpx_disasm::follow(pe, bytes, rva, &opts))) {
            Ok(rep) => {
                if let Some(vm) = rep.vms.first() {
                    rec.role = Some(format!(
                        "VIP={} VSP={} key={} ({} handler(s), {} virtual instr(s))",
                        vm.vip.as_deref().unwrap_or("?"),
                        vm.vsp.as_deref().unwrap_or("?"),
                        vm.key.as_deref().unwrap_or("?"),
                        vm.handlers,
                        vm.virtual_instrs,
                    ));
                    if rep.vms.len() > 1 {
                        rec.nested = Some(format!("{} distinct role-signature(s)", rep.vms.len()));
                    }
                } else {
                    rec.role = Some("no VM roles recovered".to_owned());
                }
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vmpx_disasm::summarize_report(rva, &rep))) {
                    Ok(summary) => {
                        let (tag, body) = match &summary.domain {
                            vmpx_disasm::OutputDomain::Constant(v) => ("constant", format!("return {v:#x};")),
                            vmpx_disasm::OutputDomain::Boolean => ("boolean", "return /*{0,1}*/ 0;".to_owned()),
                            vmpx_disasm::OutputDomain::Symbolic(s) => ("symbolic f(inputs)", format!("return {s};")),
                            vmpx_disasm::OutputDomain::DidNotReturn => ("did-not-return", String::new()),
                        };
                        rec.body = Some(format!("{tag} ({} steps)", summary.steps));
                        if !body.is_empty() {
                            rec.body_c = Some(format!(
                                "// payload @ {rva:#x}  [{tag}]\nu64 payload_{rva:x}(void) {{\n    {body}\n}}\n\n"
                            ));
                        }
                    }
                    Err(_) => rec.body_panicked = true,
                }
            }
            Err(_) => rec.role_panicked = true,
        }
        rec
    };

    // Log one completed target and tick progress (main thread only).
    let mut emit = |rec: &RoleRec, done: usize| {
        if rec.role_panicked {
            log.warn(&format!("{:#x}: role follower panicked (skipped)", rec.rva));
        } else {
            if let Some(m) = &rec.role {
                log.step(&format!("{:#x}", rec.rva), m);
            }
            if let Some(m) = &rec.nested {
                log.step(&format!("{:#x} nested VMs", rec.rva), m);
            }
        }
        if rec.body_panicked {
            log.warn(&format!("{:#x}: body reconstruction panicked (skipped)", rec.rva));
        } else if let Some(m) = &rec.body {
            log.step(&format!("{:#x} body", rec.rva), m);
        }
        if let Some(c) = &rec.body_c {
            bodies.push((rec.rva, c.clone()));
        }
        if done % stride == 0 || done == total {
            log.info(&format!("roles {done}/{total}"));
        }
    };

    if std::env::var_os("VMPX_SINGLE_THREAD").is_some() {
        for (i, &rva) in targets.payloads.iter().enumerate() {
            let rec = compute(rva);
            emit(&rec, i + 1);
        }
    } else {
        use rayon::prelude::*;
        let (tx, rx) = std::sync::mpsc::channel::<RoleRec>();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                targets.payloads.par_iter().for_each_with(tx, |tx, &rva| {
                    let _ = tx.send(compute(rva));
                });
            });
            let mut done = 0usize;
            for rec in rx {
                done += 1;
                emit(&rec, done);
            }
        });
    }

    if !bodies.is_empty() {
        bodies.sort_by_key(|&(rva, _)| rva);
        let mut reconstructed = String::from(
            "// vmpx: payload bodies reconstructed from the symbolic follower trace\n\
             // (return value as a function of the Win64 inputs arg0-3 / farg0-3)\n\n",
        );
        for (_, c) in &bodies {
            reconstructed.push_str(c);
        }
        let path = output.with_extension("reconstructed.c");
        if std::fs::write(&path, reconstructed).is_ok() {
            log.step("reconstructed bodies", &format!("written to {}", path.display()));
        }
    }
}

/// Run the relation engine and the `vmpx-ge` static recovery engine over every
/// discovered protector target, as an additive analysis pass: it informs and
/// reports but does not change the strip/neutralize/lift behaviour below.
///
/// For each target it mines the static facts from the target's own code and
/// runs `vmpx_relations::discover` (role synthesis + dispatch classification --
/// the static-seeded bootstrap, no run needed), then attempts a bounded
/// `vmpx_ge` symbolic recovery. Aggregates are logged so auto surfaces what the
/// method-builder and the greenfield engine recover on this binary.
fn engine_analysis(log: &Log, pe: &PeImage<'_>, bytes: &[u8], targets: &Targets, output: &std::path::Path) {
    use std::fmt::Write as _;

    use vmpx_ge::engine::{Engine, Stop};
    use vmpx_ge::mem::Image;
    use vmpx_relations::evidence::Evidence;

    /// Cap analysed targets so a pathological binary can't make this pass
    /// dominate auto's runtime; the first N are representative.
    const MAX_TARGETS: usize = 256;
    /// Per-target symbolic-execution step budget for the greenfield engine (a
    /// small integrity guard resolves well within this).
    const GE_BUDGET: usize = 6_000;
    /// How much of each target's code to shape-analyse for static facts.
    const STATIC_WINDOW: usize = 1024;

    // A payload export (the application's own virtualized function) is deep, so it
    // gets a larger step budget: the symbolic fold is what collapses the
    // opaque-predicate / flag mutation to f(inputs). Kept moderate by default so
    // this additive pass stays fast (the follower already recovered the bodies);
    // raise VMPX_GE_BUDGET for deeper folds.
    let ge_payload_budget: usize = std::env::var("VMPX_GE_BUDGET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(300_000);

    let base = pe.optional.image_base.0;
    // Payloads FIRST so the MAX_TARGETS cap never drops the functions that matter.
    let mut all: Vec<(u32, &str)> = targets.payloads.iter().map(|&r| (r, "payload")).collect();
    all.extend(
        targets
            .guards
            .iter()
            .filter(|r| !targets.payloads.contains(r))
            .map(|&r| (r, "guard")),
    );
    all.extend(targets.natives.iter().map(|&r| (r, "native")));
    if all.is_empty() {
        return;
    }
    log.start("Relation engine + vmpx-ge over discovered targets");

    // One mapped image / engine, reused across targets (reset between runs).
    let mut eng = Engine::new(Image::from_mapped(bytes.to_vec(), base));

    let (mut roles_full, mut roles_any, mut recoverable) = (0usize, 0usize, 0usize);
    let (mut ge_resolved, mut ge_attempted) = (0usize, 0usize);
    let total = all.len().min(MAX_TARGETS);
    // Hard wall-clock bound for this additive pass so a few deep payloads can't
    // stall auto (VMPX_GE_DEADLINE_SECS, 0 = unlimited); ~20 progress ticks.
    let deadline = std::env::var("VMPX_GE_DEADLINE_SECS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(45);
    let ge_started = std::time::Instant::now();
    let stride = (total / 20).max(1);
    let mut processed = 0usize;

    // Emitted artifacts: the relation-engine findings, and vmpx-ge's recovered C
    // for every target it resolves -- auto's concrete *use* of the engines.
    let mut roles_report = String::from(
        "# vmpx-relations: static-seeded role discovery + dispatch model per target\n\
         # rva  kind  vip  vsp  handler  dispatch  statically_recoverable\n",
    );
    let mut recovered_c = String::from("// vmpx-ge: statically recovered targets (auto)\n\n");

    for &(rva, kind) in all.iter().take(MAX_TARGETS) {
        if deadline != 0 && ge_started.elapsed().as_secs() >= deadline {
            log.info(&format!(
                "vmpx-ge: {deadline}s deadline reached -- stopping after {processed}/{total} (additive pass)"
            ));
            break;
        }
        // Static-fact-seeded role discovery (no run).
        let facts = pe.rva_to_file_offset(Rva(rva)).ok().and_then(|off| {
            let from = off.0 as usize;
            bytes
                .get(from..(from + STATIC_WINDOW).min(bytes.len()))
                .map(|code| vmpx_relations::statik::extract(code, base + u64::from(rva), 512))
        });
        let m = vmpx_relations::discover(&Evidence { traces: Vec::new(), static_facts: facts });
        let n_roles = usize::from(m.roles.vip.is_some())
            + usize::from(m.roles.vsp.is_some())
            + usize::from(m.roles.handler.is_some());
        if n_roles == 3 {
            roles_full += 1;
        }
        if n_roles > 0 {
            roles_any += 1;
        }
        let static_ok = vmpx_relations::dispatch::is_statically_recoverable(m.dispatch);
        if static_ok {
            recoverable += 1;
        }
        let _ = writeln!(
            roles_report,
            "{rva:#010x}  {kind:<6}  {:?}  {:?}  {:?}  {:?}  {static_ok}",
            m.roles.vip, m.roles.vsp, m.roles.handler, m.dispatch
        );

        // Greenfield symbolic recovery; emit the C for resolved targets. A
        // payload gets the large budget so its symbolic fold can complete.
        eng.reset();
        let budget = if kind == "payload" { ge_payload_budget } else { GE_BUDGET };
        let trace = eng.run(base + u64::from(rva), budget);
        ge_attempted += 1;
        let resolved =
            trace.frontier.is_empty() && trace.stops.iter().all(|s| matches!(s, Stop::Returned));
        if resolved {
            ge_resolved += 1;
            let _ = writeln!(
                recovered_c,
                "// {kind} @ {rva:#x}\n{}",
                eng.render(&trace, &format!("fn_{rva:x}"))
            );
        }
        processed += 1;
        if processed % stride == 0 || processed == total {
            log.info(&format!("ge {processed}/{total}"));
        }
    }

    log.info(&format!(
        "relation engine: {processed} target(s) analysed -- {roles_full} with all three roles, \
         {roles_any} with at least one, {recoverable} statically-recoverable dispatch"
    ));
    log.info(&format!(
        "vmpx-ge: {ge_resolved}/{ge_attempted} target(s) fully recovered statically"
    ));

    // Write the artifacts next to the output image.
    let roles_path = output.with_extension("roles.txt");
    if std::fs::write(&roles_path, roles_report).is_ok() {
        log.step("relation roles", &format!("written to {}", roles_path.display()));
    }
    if ge_resolved > 0 {
        let c_path = output.with_extension("recovered.c");
        if std::fs::write(&c_path, recovered_c).is_ok() {
            log.step("vmpx-ge recovery", &format!("{ge_resolved} fn(s) -> {}", c_path.display()));
        }
    }

    // Translate fallback lane: when the VM-dispatch recovery above resolves
    // nothing, fall back to translation. VMProtect does NOT virtualize floating
    // point -- it keeps each scalar op NATIVE and threads control through a VM
    // round-trip -- so the dispatch lanes provably never capture the FP math.
    // The translate lane auto-detects those native islands and lifts each to
    // clean f64 C. See `decompile_cmd::devirt_fp_islands`.
    if ge_resolved == 0 {
        if let Some(c) = crate::decompile_cmd::devirt_fp_islands(pe) {
            let path = output.with_extension("translated.c");
            if std::fs::write(&path, &c).is_ok() {
                log.step(
                    "translate",
                    &format!("VM-dispatch lanes recovered nothing; translate -> {}", path.display()),
                );
            }
        }
    }

    // Opt-in (VMPX_EMIT_TRANSLATED): the pure VM->x86 binary translator
    // (`vmpx_vmlift::translate_vm_cfg`) over every recovered-complete entry,
    // emitting an x86-coverage artifact. Gated because it runs a full
    // `recover_vm_cfg` per entry, which the default pipeline does not.
    if std::env::var_os("VMPX_EMIT_TRANSLATED").is_some() {
        log.start("Pure VM->x86 translation over discovered entries");
        emit_translated(log, pe, output);
    }
}

/// Restores the global symbolic-codec toggles on drop, so enabling the fallback
/// for the translation pass does not leak into later auto steps.
struct RestoreCodec {
    symbolic: bool,
    multi: bool,
}

impl Drop for RestoreCodec {
    fn drop(&mut self) {
        vmpx_vm::set_symbolic_decode(self.symbolic);
        vmpx_vm::set_multi_stage_codec(self.multi);
    }
}

/// Opt-in artifact: recover each discovered VM entry's CFG and run the pure
/// translator, writing `<output>.translated.txt` (per-function x86 byte counts
/// and refusals). Mirrors the completeness settings of the `report` sweep.
fn emit_translated(log: &Log, pe: &PeImage<'_>, output: &std::path::Path) {
    use std::fmt::Write as _;

    use vmpx_vm::{
        EntryProfileRecoveryLimits, SymbolicExecutionLimits, VmCfgLimits, VmDiscoveryLimits,
        discover_vm_entries, recover_vm_cfg,
    };

    const MAX_ENTRIES: usize = 256;
    // Per-entry wall cap and a global budget for the whole translation pass, so
    // it cannot run away: once the budget elapses the loop stops, and the last
    // entry's wall shrinks to what remains.
    let wall = std::env::var("VMPX_TRANSLATE_WALL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60u64);
    let budget = std::env::var("VMPX_TRANSLATE_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200u64);
    let start = std::time::Instant::now();
    let deadline = start + std::time::Duration::from_secs(budget);
    let cap = std::time::Duration::from_secs(wall);

    // Fallback handler recovery (static first, symbolic codec when static cannot
    // spec a handler). Saved and restored so later auto steps see prior state.
    let prior_symbolic = vmpx_vm::symbolic_decode_enabled();
    let prior_multi = vmpx_vm::multi_stage_codec_enabled();
    vmpx_vm::set_symbolic_decode(true);
    vmpx_vm::set_multi_stage_codec(true);
    let _restore = RestoreCodec { symbolic: prior_symbolic, multi: prior_multi };

    let Ok(discovery) = discover_vm_entries(pe, VmDiscoveryLimits::default()) else {
        log.warn("translation: VM-entry discovery failed");
        return;
    };
    let base = VmCfgLimits::default();
    let limits = VmCfgLimits {
        max_wall_time: Some(cap),
        follow_cross_vm_section: true,
        // CFG-only convergence (the translator re-derives data), so loops close
        // on (VIP,key) and the non-convergent entries terminate fast.
        cfg_converge: true,
        // Complete translation: emit unresolved-branch blocks as indirect
        // dispatches instead of stalling the function.
        indirect_on_unresolved: true,
        entry: EntryProfileRecoveryLimits {
            symbolic: SymbolicExecutionLimits {
                serve_read_only_when_suppressed: true,
                ..base.entry.symbolic
            },
            ..base.entry
        },
        ..base
    };

    let mut report = String::from(
        "# vmpx pure VM->x86 translation (auto)\n# rva  blocks  ops  x86_bytes  | or refusal\n",
    );
    let (mut complete, mut translated, mut total_bytes) = (0usize, 0usize, 0usize);
    for entry in discovery.entries.iter().take(MAX_ENTRIES) {
        let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
            let _ = writeln!(report, "# budget {budget}s elapsed; stopped early");
            break;
        };
        let mut per_entry = limits.clone();
        per_entry.max_wall_time = Some(remaining.min(cap));
        let Ok(cfg) = recover_vm_cfg(pe, entry, per_entry) else { continue };
        // Complete-translation mode accepts a CFG that closed with no stall and no
        // resource limit even without a proven VM-exit block: such a function
        // leaves the VM through faithful indirect/computed transfers the translator
        // lowers to indirect dispatch + return.
        let closed = if limits.indirect_on_unresolved {
            cfg.is_complete()
        } else {
            cfg.all_paths_reach_vm_exit()
        };
        if !closed {
            continue;
        }
        complete += 1;
        match vmpx_vmlift::translate_vm_cfg(&cfg) {
            Ok(function) => {
                match vmpx_recompile::compile(&function, vmpx_recompile::CodeAddress(0x1000)) {
                    Ok(compiled) => {
                        translated += 1;
                        total_bytes += compiled.bytes.len();
                        let _ = writeln!(
                            report,
                            "{:#010x}  {}  {}  {}",
                            entry.rva.0,
                            cfg.blocks.len(),
                            function.operations.len(),
                            compiled.bytes.len()
                        );
                    }
                    Err(error) => {
                        let _ = writeln!(report, "{:#010x}  encode-refused: {error:?}", entry.rva.0);
                    }
                }
            }
            Err(error) => {
                let _ = writeln!(report, "{:#010x}  translate-refused: {error:?}", entry.rva.0);
            }
        }
    }
    let _ = writeln!(
        report,
        "# totals: {complete} complete, {translated} translated, {total_bytes} x86 bytes in {}s",
        start.elapsed().as_secs()
    );
    let path = output.with_extension("translated.txt");
    if std::fs::write(&path, report).is_ok() {
        log.step(
            "pure translation",
            &format!("{translated}/{complete} complete fn(s) -> {}", path.display()),
        );
    }
}

/// `xor eax,eax; inc eax; ret` for a `jmp rel32` tail into removed space.
const RETURN_TRUE: [u8; 5] = [0x31, 0xC0, 0xFF, 0xC0, 0xC3];

/// One residual guard thunk neutralized to its pass path.
pub(crate) struct GuardNeutralized {
    pub guard_rva: u32,
    pub thunk_begin: u32,
    pub thunk_bytes: u32,
    /// How it was neutralized: a whole `.pdata` thunk body ("thunk"), or a single
    /// direct branch instruction in an uncovered gap ("site").
    pub via: &'static str,
}

/// Neutralize residual guard functions devirtualization could not lift. Each is
/// a `.text` thunk whose body tail-transfers into the removed protector to run
/// an anti-tamper / integrity / timing guard, leaving a dangling reference. The
/// thunk's own function body is overwritten with `mov eax,1; ret` (then `int3`
/// filler), so it returns the guard's pass value to its caller with a pristine
/// stack -- no prologue has executed yet, so no teardown is needed. This both
/// removes the dangling transfer and forces the guard's clean path.
///
/// It is deliberately NON-equivalent (it changes behavior under tampering), so
/// every neutralized site is returned for the caller to log. A guard reached
/// only through a transfer `.pdata` does not describe (e.g. the thunk table) is
/// not found here and is left untouched.
pub(crate) fn neutralize_residual_guards(
    image: &mut [u8],
    guard_rvas: &[u32],
) -> Result<Vec<GuardNeutralized>, String> {
    // (guard_rva, function begin rva, begin file offset, END file offset through
    // the tail transfer). Only the bytes from the function entry through the
    // transfer are overwritten -- the entry runs before any prologue, so a
    // `ret` there needs no teardown, and the transfer is the last byte that must
    // be erased. Bytes after it (which `.pdata` may fold into this function but
    // the tail transfer never reaches) are left intact.
    let mut hits: Vec<(u32, u32, usize, usize)> = Vec::new();
    {
        let pe = PeImage::parse(image).map_err(|e| e.to_string())?;
        let base = pe.optional.image_base.0;
        let targets: BTreeSet<u64> = guard_rvas.iter().map(|r| base + u64::from(*r)).collect();
        for function in &pe.report().exception_functions {
            let (b, e) = (function.begin.0, function.end.0);
            if e <= b || e - b > 0x10_0000 {
                continue;
            }
            let Ok(off) = pe.rva_to_file_offset(Rva(b)) else {
                continue;
            };
            let from = off.0 as usize;
            let to = (from + (e - b) as usize).min(image.len());
            let Some(code) = image.get(from..to) else {
                continue;
            };
            let mut decoder = Decoder::with_ip(64, code, base + u64::from(b), DecoderOptions::NONE);
            while decoder.can_decode() {
                let instruction = decoder.decode();
                if instruction.is_invalid() {
                    break;
                }
                if matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::UnconditionalBranch
                ) && instruction.near_branch64() != 0
                    && targets.contains(&instruction.near_branch64())
                {
                    let guard_rva = u32::try_from(instruction.near_branch64() - base).unwrap_or(0);
                    let transfer_end = from
                        + usize::try_from(instruction.next_ip() - (base + u64::from(b)))
                            .unwrap_or(to - from);
                    hits.push((guard_rva, b, from, transfer_end.min(to)));
                    break;
                }
            }
        }
    }
    Ok(apply_guard_neutralizations(image, hits))
}

/// Self-contained neutralization for a reintegrated image: find every `.text`
/// thunk that tail-transfers into removed/unmapped space (a residual guard whose
/// body could not be lifted) and force its pass path, exactly as
/// [`neutralize_residual_guards`] does, but without needing the guard RVA list.
/// Used by the `clean --experimental` output, which does not carry that list.
pub(crate) fn neutralize_dangling_guard_thunks(
    image: &mut [u8],
) -> Result<Vec<GuardNeutralized>, String> {
    let mut hits: Vec<(u32, u32, usize, usize)> = Vec::new();
    {
        let pe = PeImage::parse(image).map_err(|e| e.to_string())?;
        let base = pe.optional.image_base.0;
        let soi = pe.optional.size_of_image;
        let mapped = |rva: u32| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
        for function in &pe.report().exception_functions {
            let (b, e) = (function.begin.0, function.end.0);
            if e <= b || e - b > 0x10_0000 {
                continue;
            }
            let Ok(off) = pe.rva_to_file_offset(Rva(b)) else {
                continue;
            };
            let from = off.0 as usize;
            let to = (from + (e - b) as usize).min(image.len());
            let Some(code) = image.get(from..to) else {
                continue;
            };
            let mut decoder = Decoder::with_ip(64, code, base + u64::from(b), DecoderOptions::NONE);
            while decoder.can_decode() {
                let instruction = decoder.decode();
                if instruction.is_invalid() {
                    break;
                }
                if matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::UnconditionalBranch
                ) && instruction.near_branch64() != 0
                    && let Some(rva) = instruction
                        .near_branch64()
                        .checked_sub(base)
                        .and_then(|v| u32::try_from(v).ok())
                    && rva < soi
                    && !mapped(rva)
                {
                    let transfer_end = from
                        + usize::try_from(instruction.next_ip() - (base + u64::from(b)))
                            .unwrap_or(to - from);
                    hits.push((rva, b, from, transfer_end.min(to)));
                    break;
                }
            }
        }
    }
    Ok(apply_guard_neutralizations(image, hits))
}

/// Overwrite each hit's `[entry .. transfer_end)` with `mov eax,1; ret` plus
/// `int3` filler, so the thunk returns "pass" with a pristine stack and its
/// dangling transfer is erased. Shared by both neutralization scanners.
fn apply_guard_neutralizations(
    image: &mut [u8],
    hits: Vec<(u32, u32, usize, usize)>,
) -> Vec<GuardNeutralized> {
    let mut done: Vec<GuardNeutralized> = Vec::new();
    let mut overwritten: BTreeSet<u32> = BTreeSet::new();
    for (guard_rva, begin, from, end) in hits {
        if !overwritten.insert(begin) {
            continue;
        }
        if from + RETURN_TRUE.len() > end || end > image.len() {
            continue;
        }
        image[from..from + RETURN_TRUE.len()].copy_from_slice(&RETURN_TRUE);
        for byte in &mut image[from + RETURN_TRUE.len()..end] {
            *byte = 0xCC;
        }
        done.push(GuardNeutralized {
            guard_rva,
            thunk_begin: begin,
            thunk_bytes: u32::try_from(end - from).unwrap_or(0),
            via: "thunk",
        });
    }
    done
}

/// `mov eax, 1` -- the guard's pass value, written over a `call` site in place.
const MOV_EAX_1: [u8; 5] = [0xB8, 0x01, 0x00, 0x00, 0x00];

/// Neutralize a residual guard reached by a direct branch that `.pdata` does not
/// describe -- a branch sitting in an executable *gap*, which
/// [`neutralize_residual_guards`] (which scans only `.pdata` function bodies)
/// cannot see, and which `count_dangling` likewise misses. The guard VA now
/// points into removed space, so the branch is a live dangling reference; patch
/// the 5-byte branch instruction in place so the clean (pass) path is taken
/// without entering the removed guard:
///   - a tail `jmp`  -> `xor eax,eax; inc eax; ret` (return 1 to the original caller)
///   - a `call`      -> `mov eax, 1`                (set the pass value, fall through)
/// Both are exactly 5 bytes, the width of a near rel32 branch, so only the branch
/// is overwritten. Behaviour-changing (forces the anti-tamper pass), same as the
/// thunk path; every site is returned for the caller to log.
pub(crate) fn neutralize_residual_guard_sites(
    image: &mut [u8],
    guard_rvas: &[u32],
) -> Result<Vec<GuardNeutralized>, String> {
    if guard_rvas.is_empty() {
        return Ok(Vec::new());
    }
    // (guard_rva, site rva, branch file offset, is the branch a `call`?)
    let mut hits: Vec<(u32, u32, usize, bool)> = Vec::new();
    {
        let pe = PeImage::parse(image).map_err(|e| e.to_string())?;
        let base = pe.optional.image_base.0;
        let mapped = |rva: u32| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
        let targets: BTreeSet<u64> = guard_rvas.iter().map(|r| base + u64::from(*r)).collect();

        // `.pdata` extents merged with each executable section's uncovered gaps --
        // the same coverage `retarget_sites` walks, so a branch in a gap is seen.
        for (begin, end, _) in executable_scan_ranges(&pe) {
            if !mapped(begin) {
                continue;
            }
            let Ok(off) = pe.rva_to_file_offset(Rva(begin)) else {
                continue;
            };
            let from = off.0 as usize;
            let to = from.saturating_add((end - begin) as usize).min(image.len());
            let Some(code) = image.get(from..to) else {
                continue;
            };
            let mut decoder = Decoder::with_ip(64, code, base + u64::from(begin), DecoderOptions::NONE);
            while decoder.can_decode() {
                let at = decoder.position();
                let instruction = decoder.decode();
                if instruction.is_invalid() {
                    break;
                }
                // Only a 5-byte near rel32 branch (E8/E9) can be patched in place;
                // the guards sit far away, so every real site is exactly that.
                if matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::UnconditionalBranch
                ) && instruction.near_branch64() != 0
                    && targets.contains(&instruction.near_branch64())
                    && instruction.len() == 5
                {
                    let guard_rva = u32::try_from(instruction.near_branch64() - base).unwrap_or(0);
                    let site_rva = begin + u32::try_from(at).unwrap_or(0);
                    let is_call = instruction.flow_control() == FlowControl::Call;
                    hits.push((guard_rva, site_rva, from + at, is_call));
                }
            }
        }
    }

    let mut done: Vec<GuardNeutralized> = Vec::new();
    for (guard_rva, site_rva, from, is_call) in hits {
        if from + 5 > image.len() {
            continue;
        }
        let patch = if is_call { MOV_EAX_1 } else { RETURN_TRUE };
        image[from..from + 5].copy_from_slice(&patch);
        done.push(GuardNeutralized {
            guard_rva,
            thunk_begin: site_rva,
            thunk_bytes: 5,
            via: "site",
        });
    }
    Ok(done)
}

/// The CRT-obligation OEP rule (loader-only root, takes the Win64 triple,
/// branches on the reason, forwards all three, not in a protector section);
/// link order breaks ties. Returns the recovered entry RVA.
fn recover_oep(pe: &PeImage<'_>, bytes: &[u8]) -> Option<u32> {
    use iced_x86::{Code, Mnemonic, OpKind};
    let base = pe.optional.image_base.0;
    let mut incoming: BTreeMap<u32, usize> = BTreeMap::new();
    for section in pe.sections.iter().filter(|s| s.characteristics & EXEC != 0) {
        let Ok(off) = pe.rva_to_file_offset(section.virtual_address) else {
            continue;
        };
        let from = off.0 as usize;
        let to = from
            .saturating_add(section.size_of_raw_data as usize)
            .min(bytes.len());
        let Some(blob) = bytes.get(from..to) else {
            continue;
        };
        for at in 0..blob.len().saturating_sub(5) {
            if blob[at] != 0xE8 {
                continue;
            }
            let disp = i32::from_le_bytes(blob[at + 1..at + 5].try_into().expect("4"));
            let here = section.virtual_address.0 + u32::try_from(at).unwrap_or(0);
            if let Ok(r) = u32::try_from(i64::from(here) + 5 + i64::from(disp)) {
                *incoming.entry(r).or_default() += 1;
            }
        }
    }
    let crt_shape = |code: &[u8], va: u64| -> bool {
        let mut d = Decoder::with_ip(64, code, va, DecoderOptions::NONE);
        let mut a1: BTreeSet<Register> = [Register::RCX].into();
        let mut a2: BTreeSet<Register> = [Register::EDX, Register::RDX].into();
        let mut a3: BTreeSet<Register> = [Register::R8].into();
        let (mut branched, mut forwarded, mut staged) = (false, false, (false, false, false));
        while d.can_decode() {
            let ins = d.decode();
            if ins.is_invalid() {
                break;
            }
            let mov_rr = matches!(
                ins.code(),
                Code::Mov_r64_rm64 | Code::Mov_r32_rm32 | Code::Mov_rm64_r64 | Code::Mov_rm32_r32
            ) && ins.op0_kind() == OpKind::Register
                && ins.op1_kind() == OpKind::Register;
            if mov_rr {
                let (dst, src) = (ins.op0_register(), ins.op1_register());
                let f = |r: Register| r.full_register();
                for set in [&mut a1, &mut a2, &mut a3] {
                    if set.iter().any(|r| f(*r) == f(src)) {
                        set.insert(dst);
                    }
                }
                let from = |s: &BTreeSet<Register>| {
                    s.iter().any(|r| r.full_register() == src.full_register())
                };
                match dst.full_register() {
                    Register::RCX if from(&a1) => staged.0 = true,
                    Register::RDX if from(&a2) => staged.1 = true,
                    Register::R8 if from(&a3) => staged.2 = true,
                    _ => {}
                }
            }
            if matches!(ins.mnemonic(), Mnemonic::Test | Mnemonic::Cmp)
                && a2
                    .iter()
                    .any(|r| r.full_register() == ins.op0_register().full_register())
            {
                branched = true;
            }
            if ins.flow_control() == FlowControl::Call && ins.near_branch64() != 0 {
                if staged == (true, true, true) {
                    forwarded = true;
                }
                staged = (false, false, false);
            }
            if branched && forwarded {
                return true;
            }
        }
        false
    };
    let mut found: Vec<u32> = Vec::new();
    for function in &pe.report().exception_functions {
        let (b, e) = (function.begin.0, function.end.0);
        if e <= b || e - b > 0x800 || incoming.get(&b).copied().unwrap_or(0) != 0 {
            continue;
        }
        if pe
            .sections
            .iter()
            .find(|s| s.contains_mapped_rva(Rva(b)))
            .is_some_and(|s| s.name.as_str().starts_with(".vmp"))
        {
            continue;
        }
        let Ok(off) = pe.rva_to_file_offset(Rva(b)) else {
            continue;
        };
        let from = off.0 as usize;
        let Some(code) = bytes.get(from..(from + (e - b) as usize).min(bytes.len())) else {
            continue;
        };
        if crt_shape(code, base + u64::from(b)) {
            found.push(b);
        }
    }
    found.into_iter().min()
}

/// The recovery settings `auto` turns on for itself: serve read-only image
/// bytes under suppression, and follow cross-`.vmp`-section continuations.
/// The caller no longer sets `VMPX_DECOMPILE_SERVE_RO` /
/// `VMPX_FOLLOW_CROSS_VMP_SECTION` by hand -- those env vars still work, and
/// this flag is ORed with them at every read site. A safe atomic, because
/// `std::env::set_var` is forbidden under edition 2024's `unsafe_code = forbid`.
pub(crate) static AUTO_SETTINGS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether `auto` mode turned the recovery settings on.
pub(crate) fn auto_settings() -> bool {
    AUTO_SETTINGS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Ask a yes/no question. Returns `default` without prompting when
/// `no_prompt` is set or stdin is not a terminal (so scripts are deterministic).
fn confirm(log: &Log, question: &str, default: bool, no_prompt: bool) -> bool {
    use std::io::{IsTerminal, Write};
    if no_prompt || !std::io::stdin().is_terminal() {
        log.info(&format!(
            "{question} [{}] (assumed)",
            if default { "Y/n" } else { "y/N" }
        ));
        return default;
    }
    let hint = if default { "[Y/n]" } else { "[y/N]" };
    print!("    ? {question} {hint} ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return default;
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default,
    }
}

/// Whether two paths denote the same file, tolerating one that does not exist
/// yet (the log path): it is resolved through its parent directory. Fails closed
/// to "not the same" only when neither resolution is possible.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    let resolve = |path: &std::path::Path| -> Option<PathBuf> {
        if let Ok(canonical) = std::fs::canonicalize(path) {
            return Some(canonical);
        }
        let name = path.file_name()?;
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        std::fs::canonicalize(parent).ok().map(|dir| dir.join(name))
    };
    match (resolve(a), resolve(b)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// Recovery lane for Oreans SecureEngine images: emulated-unpack to OEP, rebuild
/// a clean PE, and census the `.winlice` VM entry stubs (the devirt targets).
fn run_secureengine_lane(
    log: &Log,
    o: &Options,
    output: &std::path::Path,
    pe: &PeImage,
) -> Result<(), String> {
    log.start("Oreans SecureEngine detected -- recovery lane (emulated unpack to OEP)");
    let max_steps = o.detonate_steps.unwrap_or(400_000_000);
    let rec = crate::secureengine::recover(pe, max_steps)?;
    match rec.oep_rva {
        Some(rva) => log.step(
            "unpacked",
            &format!("reached OEP rva {rva:#x} in {} steps (stop={})", rec.steps, rec.stop),
        ),
        None => log.warn(&format!(
            "no OEP reached (stop={}, {} steps) -- raise --detonate-steps",
            rec.stop, rec.steps
        )),
    }
    match rec.vm_region {
        Some((lo, hi)) => log.info(&format!(
            ".winlice VM region rva [{lo:#x},{hi:#x}); {} VM entry stub(s) = devirt targets",
            rec.vm_entries
        )),
        None => log.info("no .winlice VM region found"),
    }
    if let Some(dir) = &o.dir {
        let mapped = dir.join("mapped.bin");
        std::fs::write(&mapped, &rec.image).map_err(|e| e.to_string())?;
        log.file(
            &mapped.display().to_string(),
            &format!("{} bytes (mapped, offset==RVA)", rec.image.len()),
        );
    }
    match &rec.rebuilt_pe {
        Some(img) => {
            std::fs::write(output, img).map_err(|e| e.to_string())?;
            log.file(
                &output.display().to_string(),
                &format!("{} bytes (recovered clean PE)", img.len()),
            );
        }
        None => {
            std::fs::write(output, &rec.image).map_err(|e| e.to_string())?;
            log.file(
                &output.display().to_string(),
                &format!("{} bytes (mapped image; no OEP -> no PE rebuild)", rec.image.len()),
            );
        }
    }
    log.info(
        "SecureEngine recover complete; .winlice VM-function devirt is the next stage.",
    );
    Ok(())
}

pub fn run(o: Options) -> Result<(), String> {
    // `auto` IS the experimental path, so it enables the recovery settings
    // itself instead of making the caller remember env vars.
    AUTO_SETTINGS.store(true, std::sync::atomic::Ordering::Relaxed);
    // Resolve the output path under --dir, creating the directory if needed.
    let output = match &o.dir {
        Some(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            if o.output.is_absolute() {
                o.output.clone()
            } else {
                dir.join(&o.output)
            }
        }
        None => o.output.clone(),
    };
    // The file transcript always gets the FULL step-by-step trace, even when the
    // terminal is concise; `--log` additionally shows every step on screen.
    let log_path = o
        .log_file
        .clone()
        .unwrap_or_else(|| output.with_extension("log"));
    // Creating the transcript truncates its path, and that happens before the
    // input is read -- so a `--log-file` aimed at the input would destroy it.
    // Refuse any collision with the input or the output image.
    if same_file(&log_path, &o.input) {
        return Err(
            "--log-file resolves to the input image; it would be truncated before being read"
                .to_owned(),
        );
    }
    if same_file(&log_path, &output) {
        return Err(
            "--log-file resolves to the output image; choose a different log path".to_owned(),
        );
    }
    let log = Log::new("vmpx", o.verbose).with_file(&log_path);
    log.start(&format!("Devirtualizing {}", o.input.display()));

    let raw = std::fs::read(&o.input).map_err(|e| e.to_string())?;
    // Oreans SecureEngine (Themida / WinLicense / Code Virtualizer) is packed by
    // an emulated `.boot` unpacker, not VMProtect's static packer -- route it to
    // the SecureEngine recovery lane (detonate to OEP, rebuild, census VM entries)
    // instead of the VMProtect-shaped pipeline below.
    if let Ok(se_pe) = PeImage::parse(&raw) {
        if crate::secureengine::is_secureengine(&se_pe) {
            return run_secureengine_lane(&log, &o, &output, &se_pe);
        }
    }
    // A packed on-disk `.dll`/`.exe` must be unpacked to a mapped analysis image
    // first. `--unpack` forces it; otherwise a packer table is detected and the
    // user is asked.
    let bytes = if vmpx_vm::native_exec_enabled() {
        // --nativeexec: obtain the mapped analysis image by running the target
        // NATIVELY (its loader self-unpacks/decrypts) and dumping, instead of the
        // static/emulated unpacker. The dump is offset == RVA, like the unpacker's
        // mapped image, so the rest of the pipeline is unchanged.
        log.start("Native-detonating to a mapped analysis image (--nativeexec)");
        let dump_path = o
            .dir
            .as_ref()
            .map(|d| d.join("native_dump.bin"))
            .unwrap_or_else(|| o.input.with_extension("native_dump.bin"));
        let image = crate::native_exec::native_mapped_image(&o.input, &dump_path)
            .map_err(|e| format!("native-dump: {e}"))?;
        log.step(
            "native-dumped",
            &format!("{} byte(s) mapped from the native run", image.len()),
        );
        image
    } else {
        let packed = PeImage::parse(&raw)
            .ok()
            .and_then(|pe| locate_packer_table(&pe, UnpackLimits::default()).ok())
            .is_some();
        let do_unpack = o.unpack
            || (packed
                && confirm(
                    &log,
                    "input looks packed; unpack it to a mapped image first?",
                    true,
                    o.yes_to_all_defaults,
                ));
        if do_unpack {
            log.start("Unpacking to a mapped analysis image");
            let result = unpack_to_mapped_image(&raw, UnpackLimits::default())
                .map_err(|e| format!("unpack: {e}"))?;
            log.step(
                "unpacked",
                &format!(
                    "{:?}, {} byte(s) mapped",
                    result.report.packer_table.kind,
                    result.image.len()
                ),
            );
            if let Some(dir) = &o.dir {
                let mapped_path = dir.join("mapped.bin");
                std::fs::write(&mapped_path, &result.image).map_err(|e| e.to_string())?;
                log.file(
                    &mapped_path.display().to_string(),
                    &format!("{} bytes", result.image.len()),
                );
            }
            result.image
        } else {
            raw
        }
    };
    let pe = PeImage::parse(&bytes).map_err(|e| e.to_string())?;
    let base = pe.optional.image_base.0;
    let report = vmpx_detect::detect_vmprotect(&pe);
    log.info(&format!(
        "{} sections, image base {base:#x}, {} import symbol(s)",
        pe.sections.len(),
        pe.report()
            .imports
            .iter()
            .map(|m| m.entries.len())
            .sum::<usize>()
    ));
    log.info(&format!("protection: {:?}", report.verdict));

    // Refuse to process a binary that is not confidently VMProtect-protected.
    // The pipeline strips "protector" sections and relocates the entry to the
    // recovered OEP; on an UNPROTECTED image those steps corrupt a clean PE --
    // e.g. a legitimate large R/W section (import table + BSS) gets stripped and
    // the real entry gets moved to a mis-recovered OEP. With no strong evidence
    // there is nothing to devirtualize, so pass through untouched instead of
    // mangling it. `VMPX_FORCE=1` overrides for a suspected detector false
    // negative.
    if report.verdict == vmpx_detect::DetectionVerdict::NoStrongEvidence
        && !o.force
        && std::env::var_os("VMPX_FORCE").is_none()
    {
        log.warn(
            "no strong VMProtect evidence -- refusing to strip sections or relocate \
             the entry (that would corrupt a clean PE). Nothing to devirtualize; \
             pass --force (or set VMPX_FORCE=1) to process anyway.",
        );
        return Err("not a VMProtect image (NoStrongEvidence); nothing to devirtualize".to_owned());
    }
    let forced_protection = report.verdict == vmpx_detect::DetectionVerdict::NoStrongEvidence
        && (o.force || std::env::var_os("VMPX_FORCE").is_some());
    if forced_protection {
        log.warn("--force: processing as protected despite NoStrongEvidence verdict");
    }

    // --- auto settings ---
    log.start("Choosing settings");
    // Start at the smallest budget proven to decode a branch-complete guard
    // CFG, and escalate PER GUARD only where that falls short (the retry ladder
    // in `devirt_guards`). A larger blanket budget only slows the easy guards;
    // adapting where needed is both faster and "best" in the sense asked for.
    let instruction_limit = std::env::var("VMPX_AUTO_BUDGET")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(2048_usize);
    log.step(
        "instruction limit",
        &format!("{instruction_limit}, escalating per guard as needed"),
    );
    log.step("image reads", "serve read-only under suppression (labeled)");
    log.step("checksum", "fold against the intact image");
    log.step("cross-section", "follow continuations across .vmp sections");

    // --- discover ---
    log.start("Analysing the application's protector references");
    let targets = discover(&log, &pe, &bytes);

    // --- recover VM roles + reconstruct body (symbolic follower) ---
    // The real static role resolver: follow each export payload's VM bootstrap,
    // report VIP/VSP/key + handler/virtual-instr counts, and reconstruct its
    // return value as a symbolic function of the inputs (written to
    // `<output>.reconstructed.c`). (The relation-engine pass below only does
    // static-shape heuristics and often reports no roles.)
    recover_vm_roles(&log, &pe, &bytes, &targets, &output);

    // Additive analysis: run the relation engine (static-seeded role discovery +
    // dispatch classification) and the vmpx-ge static recovery engine over the
    // discovered targets, and report what they recover. Does not alter the
    // strip/neutralize/lift pipeline below.
    engine_analysis(&log, &pe, &bytes, &targets, &output);

    // --- conventional layout + directory rebuild + strip ---
    log.start("Rebuilding directories and stripping the protector");
    // The mapped image uses a memory layout (raw offset ~= RVA); convert it to a
    // conventional, file-aligned on-disk layout before anything is removed.
    let (conventional, _) =
        vmpx_rebuild::relayout_conventional(&bytes).map_err(|e| format!("relayout: {e}"))?;
    log.step("conventional layout", "file-aligned on-disk image");
    let laid = PeImage::parse(&conventional).map_err(|e| e.to_string())?;
    // Remove the protector's own sections, but keep any it filled with relocated
    // application code -- those stay in place; stripping them would force a
    // fragile relocation of every function they hold.
    let retained = retained_protector_sections(&laid);
    let removed: Vec<&str> = laid
        .sections
        .iter()
        .map(|s| s.name.as_str())
        .filter(|n| is_protector_section(n) && !retained.contains(*n))
        .collect();
    let removed_owned: Vec<String> = removed.iter().map(|s| (*s).to_owned()).collect();
    log.trace("removing sections", &removed.join(", "));
    let dirs = rebuild_all_directories(&conventional, *b".vmpxdir", &removed)
        .map_err(|e| format!("directory rebuild: {e}"))?;
    const DIR_NAMES: [&str; 13] = [
        "export",
        "import",
        "resource",
        "exception",
        "security",
        "basereloc",
        "debug",
        "architecture",
        "globalptr",
        "tls",
        "load_config",
        "bound_import",
        "iat",
    ];
    for moved in &dirs.moved {
        let name = DIR_NAMES.get(moved.index).copied().unwrap_or("directory");
        log.trace(
            &format!("  relocate {name}"),
            &format!(
                "{:#x} -> {:#x} ({} bytes)",
                moved.from.0, moved.to.0, moved.size
            ),
        );
    }
    log.trace(
        "  exception table",
        &format!("{} entries", dirs.exception_entries.0),
    );
    log.trace(
        "  import directory",
        &format!(
            "{} symbols / {} modules",
            dirs.import_symbols, dirs.import_modules
        ),
    );
    log.trace("  tls callbacks", &format!("{}", dirs.tls_callbacks.0));
    log.step(
        "directories relocated",
        &format!(
            "{} moved, {} imports, {} tls callback(s)",
            dirs.moved.len(),
            dirs.import_symbols,
            dirs.tls_callbacks.0
        ),
    );
    // Recover and set the OEP before stripping: the header entry is in `.vmp3`,
    // and the strip refuses an entry point that would dangle.
    let base = pe.optional.image_base.0;
    // Reconstructed functions to describe in DWARF, collected as they are placed.
    let mut subprograms: Vec<crate::dwarf_syms::Subprogram> = Vec::new();
    let mut dir_bytes = dirs.bytes;
    match recover_oep(&pe, &bytes) {
        Some(oep) => {
            dir_bytes = set_entry_point(&dir_bytes, Rva(oep)).map_err(|e| e.to_string())?;
            log.step("entry point", &format!("{oep:#x} (CRT DllEntryPoint)"));
            subprograms.push(crate::dwarf_syms::Subprogram {
                name: "OEP_DllEntryPoint".to_owned(),
                low_pc: base + u64::from(oep),
                high_pc: None,
            });
        }
        None => log.warn("no CRT entry recovered; the strip may refuse the header entry"),
    }
    // Strip ONLY the `.vmp*` sections by name -- not every non-standard
    // section, which would also take the `.vmpxdir` just rebuilt into.
    let selectors: Vec<vmpx_pe::SectionSelector> = removed_owned
        .iter()
        .map(|name| vmpx_pe::SectionSelector::Name(name.clone()))
        .collect();
    // A directory the relocator does not rebuild can sit inside a protector
    // section VMProtect placed it in (e.g. load_config on a mutation-only binary).
    // It is in removed protector space and is non-essential to execution, so drop
    // each one the strip refuses over and retry. Essential directories (export,
    // import, iat, exception, tls, basereloc) are relocated out already and
    // app-data ones (resource, security) are not in this set, so a refusal over
    // anything else still surfaces instead of silently dropping it.
    // Indices: 6 debug, 7 architecture, 8 globalptr, 10 load_config, 11 bound_import.
    const DROPPABLE_DIRS: [usize; 5] = [6, 7, 8, 10, 11];
    let mut drop_dirs: Vec<usize> = Vec::new();
    let (stripped, summary) = loop {
        match crate::strip_wiring::strip_and_validate(&dir_bytes, &selectors, &drop_dirs) {
            Ok(result) => break result,
            Err(crate::strip_wiring::StripFailure::Refused(
                vmpx_pe::StripError::DirectoryInRemoved { index, name, section },
            )) if DROPPABLE_DIRS.contains(&index) && !drop_dirs.contains(&index) => {
                log.warn(&format!(
                    "{name} directory is in removed section {section}; dropping it (non-essential)"
                ));
                drop_dirs.push(index);
            }
            Err(e) => return Err(format!("strip refused: {e}")),
        }
    };
    log.step(
        "protector sections removed",
        &format!(
            "{} section(s), {:.1} MB",
            summary.removed.len(),
            summary.file_bytes_removed as f64 / (1024.0 * 1024.0)
        ),
    );
    let mut image = stripped;

    // --- relocate mutated natives ---
    if !targets.natives.is_empty() {
        log.start("Relocating mutated native functions");
        let (new_image, mapping) = relocate_natives(&log, &pe, &bytes, &image, &targets.natives)?;
        image = new_image;
        image = repoint(&log, &pe, &bytes, image, &mapping)?;
        for (orig, new) in &mapping {
            subprograms.push(crate::dwarf_syms::Subprogram {
                name: format!("native_{orig:x}"),
                low_pc: base + u64::from(*new),
                high_pc: None,
            });
        }
    }

    // --- devirtualize guards ---
    let mut residual_guards: Vec<u32> = Vec::new();
    if !targets.guards.is_empty() {
        log.start("Devirtualizing guard functions");
        let (new_image, residual, placements) = devirt_guards(
            &log,
            &pe,
            image,
            instruction_limit,
            &targets.guards,
            &targets.payloads,
            o.guard_threads,
        )?;
        image = new_image;
        residual_guards = residual;
        for (orig, new, size) in &placements {
            let low = base + u64::from(*new);
            let name = if targets.payloads.contains(orig) {
                format!("payload_{orig:x}")
            } else {
                format!("vmp_guard_{orig:x}")
            };
            subprograms.push(crate::dwarf_syms::Subprogram {
                name,
                low_pc: low,
                high_pc: Some(low + u64::from(*size)),
            });
        }
        // A payload export is the binary's own function, never an integrity guard:
        // it must NOT be neutralized to a pass stub (that silently corrupts the
        // export). If one failed to lift even with its large budget, drop it from
        // the residual set and warn loudly -- leave its body in place rather than
        // stubbing it to a constant.
        let unlifted_payloads: Vec<u32> = residual_guards
            .iter()
            .copied()
            .filter(|rva| targets.payloads.contains(rva))
            .collect();
        if !unlifted_payloads.is_empty() {
            residual_guards.retain(|rva| !targets.payloads.contains(rva));
            for rva in &unlifted_payloads {
                // Per-payload detail -> log file only (verbose on terminal); a single
                // summary below keeps the concise terminal readable.
                log.trace(
                    &format!("{rva:#x}"),
                    "export payload did not devirtualize within budget -- left virtualized (NOT stubbed)",
                );
            }
            log.warn(&format!(
                "{} export payload(s) left virtualized (budget) -- raise VMPX_WALL_SECS/VMPX_CFG_DEADLINE_SECS; see log for the list",
                unlifted_payloads.len()
            ));
        }
    }

    // --- neutralize residual guards ---
    // A guard whose virtualized body could not be lifted (e.g. a non-terminating
    // VM-dispatch loop) still leaves a dangling transfer into the removed
    // protector, which would fault if reached. Neutralize each to its clean path:
    // force the integrity/timing check to pass. This CHANGES behaviour under
    // tampering, so it is a named stage and every site is logged.
    if !residual_guards.is_empty() {
        log.start("Neutralizing residual guards");
        log.info("forces the anti-tamper pass path -- behaviour-changing, not a faithful lift");
        match neutralize_residual_guards(&mut image, &residual_guards) {
            Ok(mut done) => {
                // A guard reached only by a direct branch `.pdata` does not
                // describe (a branch in an uncovered gap) is invisible to the
                // thunk scan above -- and to `count_dangling` -- so patch those
                // branch sites in place before declaring anything left as-is.
                let by_thunk: BTreeSet<u32> = done.iter().map(|a| a.guard_rva).collect();
                let still: Vec<u32> = residual_guards
                    .iter()
                    .copied()
                    .filter(|rva| !by_thunk.contains(rva))
                    .collect();
                match neutralize_residual_guard_sites(&mut image, &still) {
                    Ok(site_done) => done.extend(site_done),
                    Err(reason) => log.warn(&format!("site neutralization failed: {reason}")),
                }
                for action in &done {
                    log.step(
                        &format!("{:#x} neutralized", action.guard_rva),
                        &format!(
                            "{} {:#x}, {} byte(s) -> return 1 (pass)",
                            action.via, action.thunk_begin, action.thunk_bytes
                        ),
                    );
                    let low = base + u64::from(action.thunk_begin);
                    subprograms.push(crate::dwarf_syms::Subprogram {
                        name: format!("vmp_guard_neutralized_{:x}", action.guard_rva),
                        low_pc: low,
                        high_pc: Some(low + u64::from(action.thunk_bytes)),
                    });
                }
                let reached: BTreeSet<u32> = done.iter().map(|a| a.guard_rva).collect();
                let missed: Vec<String> = residual_guards
                    .iter()
                    .filter(|rva| !reached.contains(rva))
                    .map(|rva| format!("{rva:#x}"))
                    .collect();
                log.step(
                    "neutralized",
                    &format!(
                        "{} of {} residual guard(s)",
                        reached.len(),
                        residual_guards.len()
                    ),
                );
                if !missed.is_empty() {
                    log.warn(&format!(
                        "{} residual guard(s) not reached by any thunk or direct branch, left as-is: {}",
                        missed.len(),
                        missed.join(", ")
                    ));
                }
            }
            Err(reason) => log.warn(&format!("neutralization failed: {reason}")),
        }
    }

    // --- imports ---
    // A given `--snapshot` is used directly. Otherwise, unless the caller
    // explicitly asked to (re)detonate (`--detonate-steps`/`--save-snapshot`),
    // look for one beside the input (`<input>.snap`) and reuse it. With no
    // snapshot and no detonation the imports cannot be recovered statically
    // (`.idata` is encrypted); ask whether to proceed without them.
    let force_detonation = o.detonate_steps.is_some() || o.save_snapshot.is_some();
    let snapshot = o.snapshot.clone().or_else(|| {
        if force_detonation {
            return None;
        }
        let beside = o.input.with_extension("snap");
        beside.exists().then_some(beside)
    });
    // Whether the application's imports were actually rebound. A written image
    // whose imports are still the protector's encrypted `.idata` will not run,
    // so the final line must not claim a clean result when this stays false.
    let mut imports_bound = false;
    if let Some(snapshot) = &snapshot {
        log.start("Rebuilding the application import table");
        log.trace("snapshot", &snapshot.display().to_string());
        // Prefer the import sidecar (the detonation's observed IAT fill) saved
        // beside the snapshot: it binds via `bind_slots`, which works even when
        // the input has no `.idata` section (e.g. win.xpl). Fall back to naming
        // the snapshot's `.idata` slots directly when no sidecar is present.
        let sidecar = crate::auto_imports::slots_sidecar(snapshot);
        // A non-empty sidecar (the detonation's observed IAT fill) binds directly;
        // an empty or missing one falls through to naming the snapshot's `.idata`
        // slots -- an empty sidecar from a detonation that observed no fills must
        // NOT short-circuit that fallback (it would bind zero imports).
        let sidecar_slots = if sidecar.exists() {
            crate::auto_imports::load_import_slots(&sidecar)
                .ok()
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        let bound = match sidecar_slots {
            Some(slots) => {
                log.step(
                    "imports",
                    &format!("{} slot(s) from {}", slots.len(), sidecar.display()),
                );
                crate::auto_imports::bind_slots(&log, &pe, &bytes, &image, slots)
            }
            None => crate::auto_imports::bind(&log, &pe, &bytes, &image, snapshot),
        };
        match bound {
            Ok(image_bound) => {
                image = image_bound;
                imports_bound = true;
            }
            Err(reason) => log.warn(&format!("import binding skipped: {reason}")),
        }
    } else {
        log.start("Application import table");
        log.warn("no snapshot: the application's imports are in encrypted .idata");
        // Detonation can recover them live -- it runs the protector's own init
        // in a contained emulator and records which import each .idata slot
        // resolves to. It is minutes of CPU (the init runs billions of steps),
        // so it is gated.
        let steps = o.detonate_steps.unwrap_or(20_000_000_000);
        let detonate = o.detonate_steps.is_some()
            || o.save_snapshot.is_some()
            || confirm(
                &log,
                &format!("detonate to recover imports now (~minutes, up to {steps} steps)?"),
                false,
                o.yes_to_all_defaults,
            );
        if detonate {
            match detonate_imports(&log, &o.input, &pe, steps, o.save_snapshot.as_deref()) {
                Ok(slots) if !slots.is_empty() => {
                    match crate::auto_imports::bind_slots(&log, &pe, &bytes, &image, slots) {
                        Ok(bound) => {
                            image = bound;
                            imports_bound = true;
                        }
                        Err(reason) => log.warn(&format!("import binding failed: {reason}")),
                    }
                }
                Ok(_) => log.warn("detonation resolved no import slots"),
                Err(reason) => log.warn(&format!("detonation failed: {reason}")),
            }
        } else {
            log.info("skipping imports; the written image will not run until they are bound");
            if !confirm(&log, "write the image anyway?", true, o.yes_to_all_defaults) {
                return Err("aborted: run with --snapshot or allow detonation".to_owned());
            }
        }
    }

    // --- static VM bootstrap / role / import recovery (symbolic follower) ---
    // Additive reporting of what the all-static follower recovers from the mapped
    // image: no VM runtime, no detonation. Bounded (step + memory caps) so it can
    // never hang or exhaust RAM; failures degrade to info lines. Skippable via
    // VMPX_NO_STATIC_RECOVERY for callers that only want the rebuilt PE.
    let mut static_import_dir = false;
    if std::env::var_os("VMPX_NO_STATIC_RECOVERY").is_none() {
        log.start("Static VM & import recovery");
        let si = vmpx_disasm::recover_static_imports(&pe, &bytes);
        let names = si.api_names();
        log.step(
            "recovered imports",
            &format!(
                "{} API name(s) across {} DLL(s), fully static (no VM, no runtime)",
                names.len(),
                si.dlls.len()
            ),
        );
        let bound_count = pe.report().imports.iter().map(|m| m.entries.len()).sum::<usize>();
        if names.len() > bound_count {
            log.step(
                "import recovery mode",
                &format!(
                    "static descriptor decode ({} names) beats directory ({bound_count}); using static",
                    names.len()
                ),
            );
        }
        // Emit the recovered imports as a real, parser-valid import directory
        // FIRST (the deliverable) when the dynamic path did not bind them, so a
        // pathological follower run below cannot cost us the import directory.
        // Descriptive: it names imports and makes them tool-visible; it does not
        // rewire VM call sites.
        if !imports_bound {
            if let Some((emitted, modules, symbols)) =
                crate::auto_imports::emit_static_imports(&log, &image, &names)
            {
                image = emitted;
                static_import_dir = true;
                log.step(
                    "emitted import directory",
                    &format!(
                        "{symbols} import(s) in {modules} DLL module(s) as .vmpsimp (descriptive; call sites unchanged)"
                    ),
                );
            }
        }

        // Bootstrap / role / enumeration REPORTING over the all-static follower.
        // Bounded by step + memory caps, but a pathological function can still
        // blow the process large-allocation cap (`vmpx-capalloc` panics to skip
        // it). Catch that here -- as the bulk decompile does -- so this additive
        // stage degrades to a warning and never aborts the pipeline. The import
        // directory above is already emitted, so nothing is lost.
        let reported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let stubs = vmpx_disasm::resolve_import_stubs(&pe);
            let Some(first) = stubs.unresolved.first() else {
                return;
            };
            let roles_opts = vmpx_disasm::FollowOptions {
                collect_roles: true,
                max_steps: 800_000,
                ..Default::default()
            };
            let rep = vmpx_disasm::follow(&pe, &bytes, first.site.0, &roles_opts);
            if let Some(vm) = rep.vms.first() {
                log.step(
                    "recovered bootstrap",
                    &format!(
                        "{} virtual instr(s), {} handler(s), dispatch {}",
                        vm.virtual_instrs,
                        vm.handlers,
                        vm.dispatch_sites
                            .first()
                            .map_or_else(|| "?".to_owned(), |(s, _)| format!("{s:#x}"))
                    ),
                );
                log.step(
                    "recovered role assignment",
                    &format!(
                        "VIP={} VSP={} key={}",
                        vm.vip.as_deref().unwrap_or("?"),
                        vm.vsp.as_deref().unwrap_or("?"),
                        vm.key.as_deref().unwrap_or("?")
                    ),
                );
                if rep.vms.len() > 1 {
                    log.step("nested VMs", &format!("{} distinct role-signature(s)", rep.vms.len()));
                }
            } else {
                log.info("no VM dispatch recovered from the first stub");
            }
            let sample: Vec<u32> = stubs.unresolved.iter().take(4).map(|s| s.site.0).collect();
            let enum_opts =
                vmpx_disasm::FollowOptions { max_steps: 300_000, ..Default::default() };
            let sums = vmpx_disasm::enumerate_functions(&pe, &bytes, &sample, &enum_opts);
            let with_output = sums.values().filter(|s| s.returned).count();
            log.step(
                "enumerated fns",
                &format!(
                    "{} function(s) summarized, {with_output} with a recovered output domain",
                    sums.len()
                ),
            );
        }));
        if reported.is_err() {
            log.warn(
                "static VM reporting hit a pathological function (memory cap) and was skipped; the emitted import directory is unaffected",
            );
        }
    }

    // --- embed debug symbols (opt-in) ---
    // Append the `.debug_*` sections BEFORE verify so the dangling-ref check and
    // loader validation run over the final image. The sections are non-exec, so
    // `count_dangling` (which scans only executable ranges) ignores them.
    if o.emit_dwarf {
        if subprograms.is_empty() {
            log.warn("no reconstructed functions to describe; skipping DWARF");
        } else {
            log.start("Embedding debug symbols");
            image = crate::dwarf_syms::embed_dwarf(image, &subprograms)
                .map_err(|e| format!("dwarf embed failed: {e}"))?;
            log.step(
                "debug symbols",
                &format!("DWARF for {} reconstructed function(s)", subprograms.len()),
            );
        }
    }

    // --- verify + write ---
    log.start("Verifying and writing");
    let dangling = count_dangling(&image);
    if dangling == 0 {
        log.success("no reference into removed space remains");
    } else {
        log.warn(&format!(
            "{dangling} reference(s) into removed space remain"
        ));
    }
    match validate_for_loader(&image) {
        Ok(r) => log.step(
            "loader validation",
            &format!("{} sections, {} imports", r.sections, r.import_symbols),
        ),
        Err(e) => return Err(format!("loader validation failed: {e}")),
    }
    std::fs::write(&output, &image).map_err(|e| e.to_string())?;
    log.file(
        &output.display().to_string(),
        &format!("{} bytes", image.len()),
    );
    // Only a result with no residual references AND rebound imports is clean and
    // runnable. Otherwise name the gaps instead of claiming success: the image
    // is written (it is still useful for inspection) but will likely not run.
    if imports_bound && dangling == 0 {
        log.success_detail("clean PE written", &log.total_elapsed());
    } else {
        let mut gaps = Vec::new();
        if !imports_bound {
            if static_import_dir {
                gaps.push(
                    "imports named in a static directory (descriptive; call sites not rewired)"
                        .to_owned(),
                );
            } else {
                gaps.push("imports not bound".to_owned());
            }
        }
        if dangling > 0 {
            gaps.push(format!("{dangling} reference(s) into removed space"));
        }
        log.warn(&format!(
            "PE written in {} with unresolved gaps ({}) -- it may not load or run",
            log.total_elapsed(),
            gaps.join("; "),
        ));
    }
    let _ = base;
    Ok(())
}

/// Detonate the mapped image in the contained emulator and return each
/// `.idata` slot's `(rva, module, symbol)` from the imports the run observed.
/// XPLM is enabled automatically when the image imports it, so an X-Plane
/// plugin's SDK calls do not stop the run; a generic DLL runs without it.
fn detonate_imports(
    log: &Log,
    input_path: &std::path::Path,
    pe: &PeImage<'_>,
    max_steps: u64,
    save_snapshot: Option<&std::path::Path>,
) -> Result<Vec<(u32, String, String)>, String> {
    let base = pe.optional.image_base.0;
    let xplm = pe.report().imports.iter().any(|m| {
        let n = m.name.to_ascii_uppercase();
        n.starts_with("XPLM") || n.starts_with("XPWIDGETS")
    });
    let mut warnings = Vec::new();
    let export_reference =
        crate::clean::dynamic_export_reference(&input_path.to_string_lossy(), &mut warnings);
    for warning in &warnings {
        log.trace("detonate", warning);
    }
    log.step(
        "detonating",
        &format!(
            "up to {max_steps} steps, xplm={xplm}, {} reference module(s)",
            export_reference.len()
        ),
    );
    let options = vmpx_emulate::DetonateOptions {
        export_reference,
        max_steps,
        xplm,
        discover_iat: true,
        save_snapshot: save_snapshot.map(std::path::Path::to_path_buf),
        ..vmpx_emulate::DetonateOptions::default()
    };
    let result = vmpx_emulate::detonate(pe, &options).map_err(|e| format!("{e:?}"))?;
    log.step(
        "detonated",
        &format!(
            "{} step(s), stop {:?}, {} import(s) observed",
            result.steps,
            result.stop,
            result.observed.imports.len()
        ),
    );
    if let Some(path) = save_snapshot {
        log.step(
            "snapshot saved",
            &format!("{} (reuse with --snapshot to skip detonation)", path.display()),
        );
    }
    // Bind from the observed IAT fill: each watched slot whose final value is an
    // exact known import address (slot_rva -> module!name). This is the
    // authoritative slot mapping (the import ADDRESS table the protector filled),
    // unlike `observed.imports`, which carries the export-stub VA, not the slot.
    let _ = base;
    let fill = &result.iat_fill;
    log.step(
        "iat fill",
        &format!(
            "declared-region={:?} resolved={} unresolved={} untouched={} | discovered={}",
            fill.region,
            fill.resolved.len(),
            fill.unresolved.len(),
            fill.untouched,
            result.iat_discovered.len()
        ),
    );
    // Prefer the auto-discovered custom IAT (where the protector actually wrote
    // resolved pointers); fall back to the declared-region fill.
    let source = if result.iat_discovered.is_empty() {
        &fill.resolved
    } else {
        &result.iat_discovered
    };
    let mut slots: Vec<(u32, String, String)> = source
        .iter()
        .map(|imp| (imp.slot_rva as u32, imp.module.clone(), imp.name.clone()))
        .collect();
    slots.sort();
    slots.dedup();
    // Persist the observed IAT fill beside the snapshot so a later --snapshot
    // reuse can bind without re-detonating (and for samples with no .idata).
    // Skip an EMPTY fill: it would poison the reuse by looking like a resolved
    // sidecar with zero slots, blocking the `.idata`-direct fallback.
    if let Some(path) = save_snapshot.filter(|_| !slots.is_empty()) {
        let sidecar = crate::auto_imports::slots_sidecar(path);
        match crate::auto_imports::save_import_slots(&sidecar, &slots) {
            Ok(()) => log.step(
                "imports saved",
                &format!("{} slot(s) -> {}", slots.len(), sidecar.display()),
            ),
            Err(e) => log.warn(&format!("could not save import sidecar: {e}")),
        }
    }
    Ok(slots)
}

/// Count references from surviving code into removed (unmapped) space.
/// Executable code ranges to scan for control flow: every `.pdata` function body
/// merged with the uncovered gaps of each executable section. A branch living in
/// a gap -- code outside any `.pdata` record -- is therefore still decoded. This
/// is the coverage the native rewriters (`retarget_sites`,
/// `neutralize_residual_guard_sites`) walk, so the dangling-ref checker can never
/// be weaker than the passes that rewrite into that same space.
/// Each range carries `scan_data`: whether a rip-relative DATA operand found in
/// it counts as a dangling reference. True ONLY inside a section WE emitted
/// (`.vmpx*`: relocated natives, devirted guards, retained islands) -- the only
/// place a data read into removed space is real (the island case) rather than a
/// phantom. In every PRE-EXISTING section, an executable range's data operands
/// are not scanned: real app code reads only retained data, and a rip-relative
/// operand decoded out of embedded data tables / padding there is a phantom whose
/// target is nonsense. Control flow is ALWAYS scanned (every range), so the
/// checker stays no weaker than the rewriters, which only rewrite control flow in
/// pre-existing sections and touch data solely in the `.vmpx*` code they emit.
fn executable_scan_ranges(pe: &PeImage<'_>) -> Vec<(u32, u32, bool)> {
    let mapped = |rva: u32| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
    let emitted = |rva: u32| {
        pe.sections
            .iter()
            .find(|s| s.contains_mapped_rva(Rva(rva)))
            .is_some_and(|s| s.name.starts_with(".vmpx"))
    };
    let mut funcs: Vec<(u32, u32)> = pe
        .report()
        .exception_functions
        .iter()
        .map(|f| (f.begin.0, f.end.0))
        .filter(|(b, e)| e > b && e - b <= 0x10_0000 && mapped(*b))
        .collect();
    funcs.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (b, e) in funcs.iter().copied() {
        match merged.last_mut() {
            Some(last) if b <= last.1 => last.1 = last.1.max(e),
            _ => merged.push((b, e)),
        }
    }
    let mut ranges: Vec<(u32, u32, bool)> =
        funcs.into_iter().map(|(b, e)| (b, e, emitted(b))).collect();
    for section in pe.sections.iter().filter(|s| s.characteristics & EXEC != 0) {
        let start = section.virtual_address.0;
        let size = section.virtual_size.max(section.size_of_raw_data);
        let scan_data = section.name.starts_with(".vmpx");
        let mut cursor = start;
        for (b, e) in &merged {
            if *e <= start || *b >= start + size {
                continue;
            }
            if *b > cursor {
                ranges.push((cursor, (*b).min(start + size), scan_data));
            }
            cursor = cursor.max(*e);
        }
        if cursor < start + size {
            ranges.push((cursor, start + size, scan_data));
        }
    }
    ranges
}

fn count_dangling(image: &[u8]) -> usize {
    let Ok(pe) = PeImage::parse(image) else {
        return 0;
    };
    let base = pe.optional.image_base.0;
    let soi = pe.optional.size_of_image;
    // The PE headers [0, size_of_headers) are mapped by the loader even though no
    // section covers them, so a `lea reg, [rip-disp]` that computes the image base
    // (RVA 0, ubiquitous in position-independent / mutated code) reaches mapped
    // memory. Counting it as dangling was a false positive -- 810 of them on
    // win.xpl alone.
    let soh = pe.optional.size_of_headers;
    let mapped =
        |rva: u32| rva < soh || pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
    let mut count = 0;
    // `.pdata` bodies AND executable gaps -- a branch into removed space that
    // lives in a gap (outside any `.pdata` record) must be counted, or the
    // checker would be blind exactly where the rewriters can still reach.
    for (b, e, scan_data) in executable_scan_ranges(&pe) {
        if !mapped(b) {
            continue;
        }
        let Ok(off) = pe.rva_to_file_offset(Rva(b)) else {
            continue;
        };
        let from = off.0 as usize;
        let to = from.saturating_add((e - b) as usize).min(image.len());
        let Some(code) = image.get(from..to) else {
            continue;
        };
        let mut d = Decoder::with_ip(64, code, base + u64::from(b), DecoderOptions::NONE);
        while d.can_decode() {
            let ins = d.decode();
            if ins.is_invalid() {
                break;
            }
            let t = if matches!(
                ins.flow_control(),
                FlowControl::Call
                    | FlowControl::UnconditionalBranch
                    | FlowControl::ConditionalBranch
            ) && ins.near_branch64() != 0
            {
                Some(ins.near_branch64())
            } else if ins.memory_base() == Register::RIP && scan_data {
                // A rip-relative DATA operand only counts inside real code (a
                // `.pdata` function body or our relocated `.vmpx*` section). The
                // same operand decoded out of a pre-existing section's padding gap
                // is a phantom -- e.g. a `01 01` filler run reads as
                // `add al,[rip+0x2010101]`, a nonsense target that can land in
                // removed space -- so it is not scanned here. Control flow is
                // always scanned (above), so a real branch hidden in a gap stays
                // caught, keeping the checker no weaker than the rewriters.
                Some(ins.ip_rel_memory_address())
            } else {
                None
            };
            if let Some(va) = t
                && let Some(rva) = va.checked_sub(base).and_then(|v| u32::try_from(v).ok())
                && rva < soi
                && !mapped(rva)
            {
                count += 1;
                if std::env::var_os("VMPX_DANGLE_DUMP").is_some() {
                    use iced_x86::Formatter;
                    let mut txt = String::new();
                    iced_x86::NasmFormatter::new().format(&ins, &mut txt);
                    let src_rva = ins.ip().wrapping_sub(base) as u32;
                    eprintln!("[dangle] from {:#x} (rva {src_rva:#x}): {txt}  -> {va:#x} (rva {rva:#x})", ins.ip());
                }
            }
        }
    }
    count
}

/// Relocate each native component out of the protector into `.vmpxrel`.
fn relocate_natives(
    log: &Log,
    intact: &PeImage<'_>,
    intact_bytes: &[u8],
    stripped: &[u8],
    seeds: &[u32],
) -> Result<(Vec<u8>, BTreeMap<u32, u32>), String> {
    use std::collections::VecDeque;
    let base = intact.optional.image_base.0;
    let options = CfgOptions {
        model_calls: true,
        ..CfgOptions::PROVEN
    };
    let mut queue: VecDeque<u32> = seeds.iter().copied().collect();
    let mut seen: BTreeSet<u32> = seeds.iter().copied().collect();
    let mut blocks: BTreeMap<u64, u64> = BTreeMap::new();
    // Per-native block lists, so a native that turns out to reference removed
    // space can be skipped whole rather than aborting every other native.
    let mut native_blocks: Vec<Vec<(u64, u64)>> = Vec::new();
    let mut skipped = 0usize;
    while let Some(rva) = queue.pop_front() {
        // A followed call target can be a mutation mis-decode (e.g. a `call`
        // decoded out of junk whose rel32 lands outside the image). Recovering it
        // would fail hard and abort every other native; instead skip it, exactly
        // like an incomplete CFG. The original (possibly bogus) call stays as it
        // was, and any real dangle is caught fail-closed by the dangling-ref check.
        let cfg = match recover_native_cfg_pe_with(intact, Rva(rva), options) {
            Ok(cfg) => cfg,
            Err(e) => {
                log.trace(
                    &format!("  skip {rva:#x}"),
                    &format!("CFG recovery failed ({e}) -- not relocated"),
                );
                skipped += 1;
                continue;
            }
        };
        // An incomplete CFG has unresolved edges and can carry spurious blocks
        // spawned off a bad edge (e.g. a short branch that decoded into data --
        // observed as a `jge` into a "popo" address). Relocating such a function
        // verbatim is unsound, so skip it: its blocks are not placed and its
        // edges are not followed. The `.text` reference that named it then
        // dangles and is caught, fail-closed, by the dangling-ref check before
        // any image is written -- never silently relocated as garbage.
        if !cfg.is_complete() {
            // Surface the first unresolved terminator reason(s) so the blocker
            // distribution is visible (indirect dispatch vs bad decode vs
            // out-of-range target), not just "incomplete".
            let reasons: Vec<&str> = cfg
                .blocks
                .values()
                .filter_map(|b| match &b.terminator {
                    vmpx_mutation::cfg_recovery::Terminator::Unsupported(why) => Some(why.as_str()),
                    _ => None,
                })
                .take(3)
                .collect();
            log.trace(
                &format!("  skip {rva:#x}"),
                &format!(
                    "{} block(s), incomplete CFG -- not relocated [{}]",
                    cfg.blocks.len(),
                    reasons.join(" | ")
                ),
            );
            skipped += 1;
            continue;
        }
        log.trace(
            &format!("  recover {rva:#x}"),
            &format!("{} block(s)", cfg.blocks.len()),
        );
        let mut list: Vec<(u64, u64)> = Vec::with_capacity(cfg.blocks.len());
        for block in cfg.blocks.values() {
            blocks.insert(block.start, block.end);
            list.push((block.start, block.end));
            if let vmpx_mutation::Terminator::Call { target, .. }
            | vmpx_mutation::Terminator::TailCall { target } = &block.terminator
                && let vmpx_mutation::CallTarget::Direct(va) = target
                && let Some(next) = va.checked_sub(base).and_then(|v| u32::try_from(v).ok())
                && vmpx_disasm::is_executable_rva(intact, Rva(next))
                && seen.insert(next)
            {
                queue.push_back(next);
            }
        }
        native_blocks.push(list);
    }
    // Re-assemble every block at the relocation base with iced's block encoder.
    // It relaxes a branch whose target landed out of range once the blocks were
    // scattered here -- a short `jcc` between two blocks that originally sat
    // within rel8 reach grows to the near form automatically. The old fixed-size
    // in-place patch could not grow an instruction and refused such a move.
    //
    // A reference into a `.vmp` section that is not one of the relocated blocks is
    // genuinely into removed space and unrecoverable (fail closed). Every other
    // target BlockEncoder resolves: intra-payload by matching the branch target to
    // a decoded instruction's IP, retained sections by its absolute address. (The
    // `.vmp`-prefix test matches the prior behaviour; randomized protector-section
    // names are left to the downstream dangling-reference check, as before.)
    let in_block = |t: u64| {
        blocks
            .range(..=t)
            .next_back()
            .is_some_and(|(_, end)| t < *end)
    };
    let in_vmp = |t: u64| {
        t.checked_sub(base)
            .and_then(|v| u32::try_from(v).ok())
            .and_then(|r| intact.sections.iter().find(|s| s.contains_mapped_rva(Rva(r))))
            .is_some_and(|s| s.name.as_str().starts_with(".vmp"))
    };
    let reference_target = |ins: &iced_x86::Instruction| -> Option<u64> {
        if matches!(
            ins.flow_control(),
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) && ins.near_branch64() != 0
        {
            Some(ins.near_branch64())
        } else if ins.memory_base() == Register::RIP {
            Some(ins.ip_rel_memory_address())
        } else {
            None
        }
    };
    // Overlapping blocks (a basic block that shares a tail with another, common
    // where control flow merges) decode the same instruction twice; the encoder
    // needs one instruction per IP, so keep the first decode of each address. The
    // shared bytes are identical, and a branch into them resolves to the single
    // copy. A misaligned overlap decodes to a DIFFERENT instruction at a distinct
    // IP, so it is kept and placed separately, exactly as the old copy-per-block
    // path did.
    // Decode per native, so a native that references removed space (e.g. a
    // reference to a guard that has not been devirtualized yet, or a mutation
    // mis-decode) is skipped whole rather than aborting the entire relocation.
    // The skipped native's `.text` reference then dangles and is caught
    // fail-closed by the dangling-ref check -- the same contract as an incomplete
    // CFG. `in_block` still sees every native's blocks, so a reference to another
    // relocated block is not mistaken for removed space.
    let mut instrs: Vec<iced_x86::Instruction> = Vec::new();
    let mut seen_ip: BTreeSet<u64> = BTreeSet::new();
    for list in &native_blocks {
        let mut native_instrs: Vec<iced_x86::Instruction> = Vec::new();
        let mut bad: Option<String> = None;
        'blocks: for (start, end) in list {
            let decoded = start
                .checked_sub(base)
                .and_then(|v| u32::try_from(v).ok())
                .and_then(|rva| intact.rva_to_file_offset(Rva(rva)).ok())
                .map(|off| off.0 as usize)
                .and_then(|off| intact_bytes.get(off..off + (end - start) as usize));
            let Some(window) = decoded else {
                bad = Some(format!("block {start:#x} not file-backed"));
                break;
            };
            let mut decoder = Decoder::with_ip(64, window, *start, DecoderOptions::NONE);
            while decoder.can_decode() {
                let ins = decoder.decode();
                if ins.is_invalid() {
                    break;
                }
                if let Some(t) = reference_target(&ins)
                    && !in_block(t)
                    && in_vmp(t)
                {
                    bad = Some(format!("references removed space {t:#x}"));
                    break 'blocks;
                }
                native_instrs.push(ins);
            }
        }
        if let Some(reason) = bad {
            let at = list.first().map(|(s, _)| *s).unwrap_or(0);
            log.trace(&format!("  skip {at:#x}"), &format!("{reason} -- not relocated"));
            skipped += 1;
            continue;
        }
        for ins in native_instrs {
            if seen_ip.insert(ins.ip()) {
                instrs.push(ins);
            }
        }
    }
    if instrs.is_empty() {
        // Every candidate native was skipped (all incomplete): nothing to
        // relocate, so append no section. Their `.text` references then dangle
        // and the dangling-ref check refuses the write, fail-closed.
        return Ok((stripped.to_vec(), BTreeMap::new()));
    }
    // --- data-island retention ---
    // A relocated native can read a read-only CONSTANT by rip-relative address
    // out of a protector section that strip removes (e.g. `mov eax,[rip-x]` into
    // `.S(\`). BlockEncoder keeps the absolute target, so the read would dangle
    // into unmapped space. Copy each such island -- bounded by the operand width,
    // DIRECT `[rip+disp]` only (never an indexed table, a `lea` pointer, or a
    // store) -- into a retained R-data section and retarget the read. Code refs
    // into removed space are NOT islands: they stay skipped / fail-closed.
    let staged = {
        let stripped_pe = PeImage::parse(stripped).map_err(|e| e.to_string())?;
        let in_stripped =
            |rva: u32| stripped_pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
        let mut want: BTreeMap<u64, usize> = BTreeMap::new();
        for ins in &instrs {
            if ins.memory_base() != Register::RIP
                || ins.memory_index() != Register::None
                || ins.op0_kind() == iced_x86::OpKind::Memory
                || ins.flow_control() != FlowControl::Next
            {
                continue;
            }
            let size = ins.memory_size().size();
            if size == 0 || size > 64 {
                continue;
            }
            let va = ins.ip_rel_memory_address();
            let Some(rva) = va.checked_sub(base).and_then(|v| u32::try_from(v).ok()) else {
                continue;
            };
            if in_stripped(rva) {
                continue; // target survives the strip -- nothing to copy
            }
            // Removed, but only an island if it is read-only and file-backed in
            // the intact image (a const the loader would have mapped).
            let readonly_backed = intact
                .sections
                .iter()
                .find(|s| s.contains_mapped_rva(Rva(rva)))
                .is_some_and(|s| (s.characteristics & 0x8000_0000) == 0)
                && intact.rva_to_file_offset(Rva(rva)).is_ok();
            if readonly_backed {
                let slot = want.entry(va).or_insert(size);
                *slot = (*slot).max(size);
            }
        }
        if want.is_empty() {
            stripped.to_vec()
        } else {
            let island_rva = next_section_rva(stripped).map_err(|e| e.to_string())?.0;
            let mut payload = Vec::new();
            let mut island_of: BTreeMap<u64, u64> = BTreeMap::new();
            for (&va, &size) in &want {
                let rva = u32::try_from(va - base).unwrap_or(0);
                let off = intact
                    .rva_to_file_offset(Rva(rva))
                    .map_err(|e| e.to_string())?
                    .0 as usize;
                let bytes = intact_bytes
                    .get(off..off + size)
                    .ok_or_else(|| format!("island {va:#x} not file-backed"))?;
                let here = island_rva + u32::try_from(payload.len()).unwrap_or(0);
                island_of.insert(va, base + u64::from(here));
                payload.extend_from_slice(bytes);
            }
            for ins in &mut instrs {
                if ins.memory_base() == Register::RIP
                    && ins.memory_index() == Register::None
                    && let Some(&dst) = island_of.get(&ins.ip_rel_memory_address())
                {
                    ins.set_memory_displacement64(dst);
                }
            }
            log.step(
                "data islands retained",
                &format!("{} read-only island(s), {} byte(s)", want.len(), payload.len()),
            );
            append_section(
                stripped,
                AppendSection {
                    name: *b".vmpxdat",
                    data: &payload,
                    characteristics: 0x4000_0040,
                },
            )
            .map_err(|e| e.to_string())?
            .bytes
        }
    };
    let payload_base =
        base + u64::from(next_section_rva(&staged).map_err(|e| e.to_string())?.0);
    let block = iced_x86::InstructionBlock::new(&instrs, payload_base);
    let encoded = iced_x86::BlockEncoder::encode(
        64,
        block,
        iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
    )
    .map_err(|e| format!("relocation re-encode: {e}"))?;
    let payload = encoded.code_buffer;
    // Map each instruction's original IP to where the encoder placed it, so a
    // `.text` reference to any relocated entry (a block start) resolves to its new
    // address. Block starts are instruction starts, so every seed is covered.
    let mut moved_ip: BTreeMap<u64, u64> = BTreeMap::new();
    for (index, ins) in instrs.iter().enumerate() {
        if let Some(off) = encoded
            .new_instruction_offsets
            .get(index)
            .copied()
            .filter(|o| *o != u32::MAX)
        {
            moved_ip.insert(ins.ip(), payload_base + u64::from(off));
        }
    }
    let moved = |va: u64| -> Option<u64> { moved_ip.get(&va).copied() };
    let rebuilt = append_section(
        &staged,
        AppendSection {
            name: *b".vmpxrel",
            data: &payload,
            characteristics: RX,
        },
    )
    .map_err(|e| e.to_string())?;
    let mut mapping = BTreeMap::new();
    for seed in seeds {
        if let Some(new) = moved(base + u64::from(*seed)) {
            mapping.insert(*seed, u32::try_from(new - base).unwrap_or(0));
        }
    }
    log.step(
        "relocated",
        &format!(
            "{} function block(s), {} byte(s){}",
            blocks.len(),
            payload.len(),
            if skipped == 0 {
                String::new()
            } else {
                format!(" ({skipped} incomplete native(s) skipped)")
            }
        ),
    );
    Ok((rebuilt.bytes, mapping))
}

/// Repoint `.text` slot-loads and direct transfers at relocated functions.
fn repoint(
    log: &Log,
    intact: &PeImage<'_>,
    intact_bytes: &[u8],
    image: Vec<u8>,
    mapping: &BTreeMap<u32, u32>,
) -> Result<Vec<u8>, String> {
    let base = intact.optional.image_base.0;
    let pe = PeImage::parse(&image).map_err(|e| e.to_string())?;
    let mapped = |rva: u32| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));
    let qword = |rva: u32| -> Option<u64> {
        let off = intact.rva_to_file_offset(Rva(rva)).ok()?;
        intact_bytes
            .get(off.0 as usize..off.0 as usize + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
    };
    // One pointer slot per distinct new target, in a fresh section.
    let order: BTreeSet<u32> = mapping.values().copied().collect();
    let section_rva = next_section_rva(&image).map_err(|e| e.to_string())?.0;
    let mut payload = Vec::new();
    let mut slot_of = BTreeMap::new();
    for new in &order {
        slot_of.insert(
            *new,
            section_rva + u32::try_from(payload.len()).unwrap_or(0),
        );
        payload.extend_from_slice(&(base + u64::from(*new)).to_le_bytes());
    }
    let mut out = append_section(
        &image,
        AppendSection {
            name: *b".vmpxptr",
            data: &payload,
            characteristics: 0x4000_0040,
        },
    )
    .map_err(|e| e.to_string())?
    .bytes;

    // Scan .pdata functions + gaps for references into the relocated targets.
    let (mut slots, mut direct) = (0_usize, 0_usize);
    let pe2 = PeImage::parse(&out).map_err(|e| e.to_string())?;
    let mut ranges: Vec<(u32, u32)> = pe2
        .report()
        .exception_functions
        .iter()
        .map(|f| (f.begin.0, f.end.0))
        .filter(|(b, e)| e > b && e - b <= 0x10_0000 && mapped(*b))
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (b, e) in ranges.clone() {
        match merged.last_mut() {
            Some(l) if b <= l.1 => l.1 = l.1.max(e),
            _ => merged.push((b, e)),
        }
    }
    for s in pe2
        .sections
        .iter()
        .filter(|s| s.characteristics & EXEC != 0)
    {
        let (start, size) = (s.virtual_address.0, s.virtual_size.max(s.size_of_raw_data));
        let mut cur = start;
        for (b, e) in &merged {
            if *e <= start || *b >= start + size {
                continue;
            }
            if *b > cur {
                ranges.push((cur, (*b).min(start + size)));
            }
            cur = cur.max(*e);
        }
        if cur < start + size {
            ranges.push((cur, start + size));
        }
    }
    let mut edits: Vec<(u32, u32, bool)> = Vec::new(); // (site, slot/target, is_direct)
    for (begin, end) in ranges {
        if !mapped(begin) {
            continue;
        }
        let Ok(off) = pe2.rva_to_file_offset(Rva(begin)) else {
            continue;
        };
        let from = off.0 as usize;
        let Some(code) = out.get(from..(from + (end - begin) as usize).min(out.len())) else {
            continue;
        };
        let mut d = Decoder::with_ip(64, code, base + u64::from(begin), DecoderOptions::NONE);
        while d.can_decode() {
            let at = d.position();
            let ins = d.decode();
            if ins.is_invalid() {
                break;
            }
            let site = begin + u32::try_from(at).unwrap_or(0);
            if matches!(
                ins.flow_control(),
                FlowControl::Call | FlowControl::UnconditionalBranch
            ) && ins.near_branch64() != 0
                && let Some(t) = ins
                    .near_branch64()
                    .checked_sub(base)
                    .and_then(|v| u32::try_from(v).ok())
                && let Some(new) = mapping.get(&t)
            {
                edits.push((site, *new, true));
            }
            if ins.memory_base() == Register::RIP
                && let Some(slot) = ins
                    .ip_rel_memory_address()
                    .checked_sub(base)
                    .and_then(|v| u32::try_from(v).ok())
                && slot < pe2.optional.size_of_image
                && !mapped(slot)
                && let Some(t) = qword(slot)
                    .and_then(|q| q.checked_sub(base))
                    .and_then(|v| u32::try_from(v).ok())
                && let Some(new) = mapping.get(&t)
            {
                edits.push((site, slot_of[new], false));
            }
        }
    }
    for (site, target, is_direct) in edits {
        out = if is_direct {
            direct += 1;
            retarget_direct_branch(&out, Rva(site), Rva(target)).map_err(|e| e.to_string())?
        } else {
            slots += 1;
            retarget_rip_relative(&out, Rva(site), Rva(target)).map_err(|e| e.to_string())?
        };
    }
    log.step(
        "repointed",
        &format!("{slots} slot load(s), {direct} direct transfer(s)"),
    );
    Ok(out)
}

/// Devirtualize each guard and retarget its `.text` transfer.
/// Returns the devirtualized image and the RVAs of guards that could not be
/// lifted (the residuals a later neutralization stage handles).
/// Code alignment for a packed guard.
const GUARD_CODE_ALIGN: u32 = 16;
/// Reserved slack per guard: absorbs the worst-case `rel32 -> movabs` tail-jump
/// growth (7 bytes) between the sizing compile and the final compile.
const GUARD_JUMP_HEADROOM: u32 = 16;

/// A built guard function with the byte length of its sizing compile.
type SizedGuard = (usize, u32, Result<(vmpx_recompile::Function, u32), String>);
/// A placed guard: original rva, packed rva, reserved slot size, compiled bytes.
type CompiledGuard = (u32, u32, u32, Result<Vec<u8>, String>);

fn devirt_guards(
    log: &Log,
    intact: &PeImage<'_>,
    image: Vec<u8>,
    instruction_limit: usize,
    guards: &[u32],
    payloads: &BTreeSet<u32>,
    guard_threads: Option<usize>,
) -> Result<(Vec<u8>, Vec<u32>, Vec<(u32, u32, u32)>), String> {
    use rayon::prelude::*;
    // Development subset: devirtualize only a handful of guards so an engine
    // change can be tested in seconds instead of the whole image's minutes.
    // VMPX_ONLY_ENTRIES=0xaaa,0xbbb keeps just those; VMPX_MAX_GUARDS=N keeps the
    // first N. Unset (production), every guard is devirtualized as before.
    let guards: Vec<u32> = {
        let mut selected = guards.to_vec();
        if let Ok(only) = std::env::var("VMPX_ONLY_ENTRIES") {
            let wanted: BTreeSet<u32> = only
                .split(',')
                .filter_map(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
                .collect();
            if !wanted.is_empty() {
                selected.retain(|rva| wanted.contains(rva));
            }
        }
        if let Ok(max) = std::env::var("VMPX_MAX_GUARDS")
            && let Ok(max) = max.parse::<usize>()
        {
            selected.truncate(max);
        }
        if selected.len() != guards.len() {
            log.step(
                "guard subset",
                &format!("{} of {} (dev knob)", selected.len(), guards.len()),
            );
        }
        selected
    };
    let guards = guards.as_slice();
    let base = intact.optional.image_base.0;
    let section_rva = next_section_rva(&image).map_err(|e| e.to_string())?.0;
    // Guard recovery recurses deeply (the serial path ran it on a 1 GiB stack),
    // so the worker threads need a big stack too or they overflow and the process
    // faults -- and each guard can hold up to ~1.5 GiB of symbolic state, so the
    // thread count is capped to keep the peak within RAM. VMPX_GUARD_THREADS
    // overrides the cap.
    // Actual per-guard memory is ~100 MiB (the 1.5 GiB figure is a rarely-hit
    // self-limit), so most cores can run concurrently; a little headroom is left
    // for the occasional heavy guard. VMPX_GUARD_THREADS overrides.
    let thread_count = guard_threads
        .filter(|n| *n >= 1)
        .or_else(|| {
            std::env::var("VMPX_GUARD_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|n| *n >= 1)
        })
        .unwrap_or_else(|| rayon::current_num_threads().saturating_sub(2).max(1));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(thread_count)
        .stack_size(1 << 30)
        .build()
        .map_err(|e| format!("guard thread pool: {e}"))?;
    log.step(
        "building",
        &format!(
            "{} guard(s) across {thread_count} thread(s), compact placement",
            guards.len()
        ),
    );
    // Recover each guard's VA-independent native `Function` in parallel. VM CFG
    // recovery is independent per guard and is the whole cost, so this scales
    // across the machine. The cheap, VA-dependent compile is split out (below)
    // so guards are packed end-to-end with no fixed slot and no size ceiling.
    // Per-guard progress goes to stderr (flushed) so a crash names the guard it
    // died on, but it is one line per guard -- far too noisy for the concise
    // default. Show it only in verbose (`--log`) mode or when explicitly asked
    // via VMPX_GUARD_PROGRESS (e.g. VMPX_GUARD_THREADS=1 to pin the culprit).
    let guard_progress = log.verbose() || std::env::var_os("VMPX_GUARD_PROGRESS").is_some();
    // Coarse heartbeat so the long guard phase is not a silent black hole in the
    // concise default: ~20 progress lines over the whole batch, to stderr.
    let guard_total = guards.len();
    let guard_step = (guard_total / 20).max(1);
    let guard_done = std::sync::atomic::AtomicUsize::new(0);

    // One function's devirt, with the per-guard escalation ladder. `wall` bounds a
    // payload export's wall-clock (None = natural budget); non-payload guards
    // ignore it and keep their tight default. A panic is caught -> residual.
    let run_one = |rva: u32, wall: Option<u64>| -> Result<vmpx_recompile::Function, String> {
        let is_payload = payloads.contains(&rva);
        let build = |limit: usize| {
            let run = || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::devirt_cmd::build_one_function(intact, rva, limit)
                }))
                .unwrap_or_else(|_| Err("guard build panicked".to_owned()))
            };
            match wall {
                Some(w) if is_payload => crate::decoded_splice::with_wall_secs_override(Some(w), run),
                _ => run(),
            }
        };
        // Escalate only on a TotalInstructions/budget bound: memory/wall/visits
        // re-fail sooner at a higher budget, so escalating them wastes wall-clock.
        let mut result = build(instruction_limit);
        let mut used = instruction_limit;
        while let Err(reason) = &result {
            let budget_bound = reason.contains("Some(TotalInstructions)")
                || reason.contains("budget exhausted");
            if !budget_bound || used >= 65536 {
                break;
            }
            used *= 2;
            result = build(used);
        }
        // Fold failed -> fall back to the TRANSLATE lane. It degrades per-branch
        // (unresolved dispatch becomes a faithful indirect jump) instead of
        // refusing the whole function, so most fold-residuals still come out.
        if result.is_err() {
            let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::devirt_cmd::translate_one_function(intact, rva, instruction_limit)
            }))
            .unwrap_or_else(|_| Err("translate panicked".to_owned()));
            if translated.is_ok() {
                result = translated;
            }
        }
        // IR optimize the recovered function before placement: DCE the dead EFLAGS
        // computations and fold the VM dispatch/stack-machine overhead away, so the
        // PLACED native code is the real work, not the interpreter scaffolding. This
        // is the Function->Function optimizer the decompile path reports as
        // "optimise: ops N->M"; a true gcc round-trip can't feed placement (its
        // output is C text, not a recompile `Function`). Fails open -- if optimize
        // refuses, the unoptimized (but correct) function is placed. VMPX_NO_OPTIMIZE
        // forces the unoptimized placement.
        if std::env::var_os("VMPX_NO_OPTIMIZE").is_none()
            && let Ok(func) = &result
            && let Ok((opt, _stats)) = vmpx_vmlift::optimize_function(func)
        {
            return Ok(opt);
        }
        result
    };

    // --- Phase 1: FAST parallel pass. A short per-function wall recovers the easy
    // bulk quickly across all cores; functions that stall near their wall no longer
    // dominate (they are retried in phase 2). VMPX_FAST_WALL_SECS overrides it.
    let fast_wall = std::env::var("VMPX_FAST_WALL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|s| *s >= 1)
        .unwrap_or(45);
    // HARD total wall for the whole devirt stage (both phases): once it passes,
    // remaining functions are skipped (left as sound residuals) instead of grinding
    // for many more minutes. 0 disables. VMPX_DEVIRT_WALL_SECS overrides.
    let devirt_wall = std::env::var("VMPX_DEVIRT_WALL_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(360);
    let devirt_deadline =
        (devirt_wall > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(devirt_wall));
    if devirt_deadline.is_some() {
        log.step("time budget", &format!("{devirt_wall}s total (VMPX_DEVIRT_WALL_SECS=0 to disable)"));
    }
    let mut functions: Vec<(usize, u32, Result<vmpx_recompile::Function, String>)> = pool.install(|| {
        guards
            .par_iter()
            .enumerate()
            .map(|(index, &rva)| {
                if devirt_deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                    return (index, rva, Err("devirt time budget reached (skipped)".to_owned()));
                }
                if guard_progress {
                    eprintln!("[guard {}/{}] {rva:#x} start", index + 1, guards.len());
                }
                let t0 = std::time::Instant::now();
                let result = run_one(rva, Some(fast_wall));
                let ms = t0.elapsed().as_millis();
                if guard_progress {
                    match &result {
                        Ok(_) => eprintln!("[guard {}/{}] {rva:#x} built {ms}ms", index + 1, guards.len()),
                        Err(reason) => eprintln!(
                            "[guard {}/{}] {rva:#x} fail {ms}ms: {}",
                            index + 1,
                            guards.len(),
                            reason.lines().next().unwrap_or(reason)
                        ),
                    }
                }
                let n = guard_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if !guard_progress && (n == guard_total || n % guard_step == 0) {
                    eprintln!("[guards] {n}/{guard_total} devirtualized (fast pass)");
                }
                (index, rva, result)
            })
            .collect()
    });

    // --- Phase 2: retry only the failures MORE RESOURCES can actually fix, in
    // PARALLEL under a hard time budget. Structural stalls (no exit path, visit/
    // block/transition ceilings) re-fail at any budget or wall, so retrying them is
    // the single biggest waste -- they are skipped. The rest get a longer per-
    // function wall and run across all cores, stopping when the global devirt
    // deadline (or VMPX_RETRY_TOTAL_SECS) passes. Memory-skipped functions that
    // need the whole cap to themselves: re-run with VMPX_RETRY_MEM_CAP_GB raised
    // (and VMPX_GUARD_THREADS=1) for a deep pass.
    let is_structural = |reason: &str| {
        reason.contains("no exit path")
            || reason.contains("Visits")
            || reason.contains("Blocks")
            || reason.contains("TransitionBudget")
            || reason.contains("time budget reached")
    };
    let errored = functions.iter().filter(|(_, _, r)| r.is_err()).count();
    let failed: Vec<usize> = functions
        .iter()
        .enumerate()
        .filter(|(_, (_, _, r))| r.as_ref().err().is_some_and(|reason| !is_structural(reason)))
        .map(|(k, _)| k)
        .collect();
    if !failed.is_empty() {
        let retry_wall = std::env::var("VMPX_RETRY_WALL_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|s| *s >= 1)
            .unwrap_or(120);
        // Phase 2 ends at the global devirt deadline, or sooner via a dedicated cap.
        let retry_total = std::env::var("VMPX_RETRY_TOTAL_SECS").ok().and_then(|v| v.parse::<u64>().ok());
        let retry_deadline = [
            devirt_deadline,
            retry_total.map(|s| std::time::Instant::now() + std::time::Duration::from_secs(s)),
        ]
        .into_iter()
        .flatten()
        .min();
        let nfail = failed.len();
        // The failures are overwhelmingly MEMORY-bound: at the phase-1 thread count
        // the per-process cap is split N ways, so a function needing more than its
        // 1/N slice is skipped. Retrying at that same width recovers NOTHING (it
        // re-hits the same wall). So the retry runs FEW threads -- each function
        // gets a real share of the cap -- defaulting to 4 (VMPX_RETRY_THREADS), and
        // VMPX_RETRY_MEM_CAP_GB can raise the whole cap for the pass if there is RAM.
        let retry_threads = std::env::var("VMPX_RETRY_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|n| *n >= 1)
            .unwrap_or(4)
            .min(thread_count);
        log.step(
            "retry",
            &format!(
                "{nfail} retryable ({} structural skipped) -- {retry_threads} thread(s) (full memory share/fn), {retry_wall}s/fn",
                errored - nfail
            ),
        );
        let orig_cap_gb = std::env::var("VMPX_MEM_CAP_GB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6);
        let retry_cap = std::env::var("VMPX_RETRY_MEM_CAP_GB").ok().and_then(|v| v.parse::<usize>().ok());
        if let Some(c) = retry_cap {
            vmpx_capalloc::set_cap_gb(c);
        }
        let retry_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(retry_threads)
            .stack_size(1 << 30)
            .build()
            .map_err(|e| format!("retry thread pool: {e}"))?;
        let retry_done = std::sync::atomic::AtomicUsize::new(0);
        let rt0 = std::time::Instant::now();
        let retried: Vec<(usize, Option<Result<vmpx_recompile::Function, String>>)> = retry_pool.install(|| {
            failed
                .par_iter()
                .map(|&k| {
                    if retry_deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                        return (k, None); // out of budget -- keep the phase-1 residual
                    }
                    let rva = functions[k].1;
                    let r = run_one(rva, Some(retry_wall));
                    let n = retry_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    eprintln!("[guards] retry {n}/{nfail}");
                    (k, Some(r))
                })
                .collect()
        });
        if retry_cap.is_some() {
            vmpx_capalloc::set_cap_gb(orig_cap_gb);
        }
        let (mut recovered, mut skipped) = (0usize, 0usize);
        for (k, r) in retried {
            match r {
                Some(r) if r.is_ok() => {
                    recovered += 1;
                    functions[k].2 = r;
                }
                None => skipped += 1,
                Some(_) => {}
            }
        }
        log.step(
            "retry complete",
            &format!("{recovered}/{nfail} recovered, {skipped} left to budget, in {:.0}s", rt0.elapsed().as_secs_f64()),
        );
    }

    // Compact placement. A guard compiled at its final VA may be a few bytes
    // longer or shorter than one compiled elsewhere (an absolute tail jump is 5
    // bytes within rel32 range, 12 otherwise), so a fixed stride either wastes
    // space or drops a body. Instead: compile once near the section base to size
    // each guard, pack the surviving guards end-to-end with a little headroom,
    // then recompile each at the VA it actually lands on. A guard that grows past
    // its reserved headroom (it never should: one absolute jump, +7 at most) is
    // dropped rather than allowed to overlap its neighbour.
    let sizing_va = base + u64::from(section_rva);
    let sized: Vec<SizedGuard> =
        pool.install(|| {
            functions
                .into_par_iter()
                .map(|(index, rva, result)| {
                    let outcome = result.and_then(|function| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            crate::devirt_cmd::compile_one(&function, sizing_va)
                        }))
                        .unwrap_or_else(|_| Err("compile panicked (skipped)".to_owned()))
                        .map(|bytes| (function, u32::try_from(bytes.len()).unwrap_or(u32::MAX)))
                    });
                    (index, rva, outcome)
                })
                .collect()
        });

    let mut residual: Vec<u32> = Vec::new();
    // Survivors in original guard order, each with its reserved slot size.
    let mut by_index: Vec<(usize, u32, vmpx_recompile::Function, u32)> = Vec::new();
    for (index, rva, outcome) in sized {
        match outcome {
            Ok((function, len)) => {
                let reserved = len
                    .saturating_add(GUARD_JUMP_HEADROOM)
                    .div_ceil(GUARD_CODE_ALIGN)
                    .saturating_mul(GUARD_CODE_ALIGN);
                by_index.push((index, rva, function, reserved));
            }
            Err(reason) => {
                residual.push(rva);
                // Per-residual reason -> log file only; summarized once below.
                log.trace(&format!("{rva:#x}"), reason.lines().next().unwrap_or(&reason));
            }
        }
    }
    if !residual.is_empty() {
        log.warn(&format!(
            "{} guard(s) could not be devirtualized -- neutralized to pass path (see log for reasons)",
            residual.len()
        ));
    }
    by_index.sort_by_key(|(index, ..)| *index);
    // Assign each survivor its packed RVA from the running offset.
    let mut running = 0_u32;
    let mut layout: Vec<(u32, u32, vmpx_recompile::Function, u32)> = Vec::new();
    for (_, rva, function, reserved) in by_index {
        let new_rva = section_rva + running;
        layout.push((rva, new_rva, function, reserved));
        running = running.saturating_add(reserved);
    }
    // Recompile each survivor at its final VA, in parallel.
    let compiled: Vec<CompiledGuard> = pool.install(|| {
        layout
            .into_par_iter()
            .map(|(rva, new_rva, function, reserved)| {
                let bytes = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::devirt_cmd::compile_one(&function, base + u64::from(new_rva))
                }))
                .unwrap_or_else(|_| Err("compile panicked (skipped)".to_owned()));
                (rva, new_rva, reserved, bytes)
            })
            .collect()
    });

    let mut payload: Vec<u8> = Vec::new();
    let mut mapping: BTreeMap<u32, u32> = BTreeMap::new();
    // (original rva, reconstructed rva, byte length) per devirtualized guard.
    let mut placements: Vec<(u32, u32, u32)> = Vec::new();
    let mut ok = 0_usize;
    for (rva, new_rva, reserved, result) in compiled {
        let slot_start = usize::try_from(new_rva - section_rva).unwrap_or(0);
        match result {
            Ok(bytes) if u32::try_from(bytes.len()).unwrap_or(u32::MAX) <= reserved => {
                log.step(&format!("{rva:#x} devirtualized"), &format!("{} byte(s)", bytes.len()));
                if payload.len() < slot_start {
                    payload.resize(slot_start, 0xCC);
                }
                payload.extend_from_slice(&bytes);
                placements.push((rva, new_rva, u32::try_from(bytes.len()).unwrap_or(0)));
                mapping.insert(rva, new_rva);
                ok += 1;
            }
            Ok(bytes) => {
                // Final compile outgrew its reserved headroom -- drop rather than
                // overlap the next guard. This should not happen in practice.
                residual.push(rva);
                log.trace(
                    &format!("{rva:#x}"),
                    &format!("{} byte body outgrew its {reserved:#x} reserved slot", bytes.len()),
                );
            }
            Err(reason) => {
                residual.push(rva);
                log.trace(&format!("{rva:#x}"), reason.lines().next().unwrap_or(&reason));
            }
        }
    }
    log.step(
        "devirtualized",
        &format!(
            "{ok} of {} guard(s), {} byte(s)",
            guards.len(),
            payload.len()
        ),
    );
    if mapping.is_empty() {
        return Ok((image, residual, placements));
    }
    let rebuilt = append_section(
        &image,
        AppendSection {
            name: *b".vmpxdv\0",
            data: &payload,
            characteristics: RX,
        },
    )
    .map_err(|e| e.to_string())?;
    let mut out = rebuilt.bytes;
    let retargeted = crate::devirt_cmd::retarget_sites(&mut out, &mapping)?;
    log.step("retargeted", &format!("{retargeted} transfer(s)"));
    Ok((out, residual, placements))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protector_sections_are_identified_by_exclusion_not_name() {
        // Toolchain sections are never the protector's, including 8-char
        // truncations and prefixed families.
        for ok in [
            ".text", ".data", ".rdata", ".pdata", ".xdata", ".reloc", ".bss",
            ".tls", ".edata", ".idata", ".eh_fram", ".debug_info", ".rsrc",
        ] {
            assert!(!is_protector_section(ok), "{ok} is a normal section");
        }
        // VMProtect: both the `.vmp` builds and the randomized-name retail builds.
        for vmp in [".vmp0", ".vmp1", ".vmp2", ".>QI", "..O>", ".D|s", ".AG'"] {
            assert!(is_protector_section(vmp), "{vmp} is a protector section");
        }
    }

    const BASE: u64 = 0x1_4000_0000;
    const GUARD_RVA: u32 = 0xc6f2115; // far enough to force a rel32 branch

    /// Minimal PE64 with one executable `.text` (RVA 0x1000, file 0x200) holding
    /// `code`, and no `.pdata` -- so `.text` is an uncovered gap, exactly the case
    /// the thunk scanner misses.
    fn pe_with_text(code: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; 0x400];
        d[0..2].copy_from_slice(&0x5A4D_u16.to_le_bytes());
        d[0x3C..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        d[0x80..0x84].copy_from_slice(&0x0000_4550_u32.to_le_bytes());
        let coff = 0x84;
        d[coff..coff + 2].copy_from_slice(&0x8664_u16.to_le_bytes());
        d[coff + 2..coff + 4].copy_from_slice(&1_u16.to_le_bytes());
        d[coff + 16..coff + 18].copy_from_slice(&0xF0_u16.to_le_bytes());
        d[coff + 18..coff + 20].copy_from_slice(&0x2022_u16.to_le_bytes());
        let o = coff + 20;
        d[o..o + 2].copy_from_slice(&0x020B_u16.to_le_bytes());
        d[o + 16..o + 20].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[o + 20..o + 24].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[o + 24..o + 32].copy_from_slice(&BASE.to_le_bytes());
        d[o + 32..o + 36].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[o + 36..o + 40].copy_from_slice(&0x200_u32.to_le_bytes());
        d[o + 56..o + 60].copy_from_slice(&0x2000_u32.to_le_bytes());
        d[o + 60..o + 64].copy_from_slice(&0x200_u32.to_le_bytes());
        d[o + 68..o + 70].copy_from_slice(&3_u16.to_le_bytes());
        d[o + 72..o + 80].copy_from_slice(&0x10_0000_u64.to_le_bytes());
        d[o + 80..o + 88].copy_from_slice(&0x1000_u64.to_le_bytes());
        d[o + 88..o + 96].copy_from_slice(&0x10_0000_u64.to_le_bytes());
        d[o + 96..o + 104].copy_from_slice(&0x1000_u64.to_le_bytes());
        d[o + 108..o + 112].copy_from_slice(&16_u32.to_le_bytes());
        let s = o + 0xF0;
        d[s..s + 5].copy_from_slice(b".text");
        d[s + 8..s + 12].copy_from_slice(&0x180_u32.to_le_bytes());
        d[s + 12..s + 16].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[s + 16..s + 20].copy_from_slice(&0x200_u32.to_le_bytes());
        d[s + 20..s + 24].copy_from_slice(&0x200_u32.to_le_bytes());
        d[s + 36..s + 40].copy_from_slice(&0x6000_0020_u32.to_le_bytes());
        d[0x200..0x200 + code.len()].copy_from_slice(code);
        d
    }

    /// A near rel32 branch (`op`) at RVA 0x1000 whose target is the guard VA.
    fn branch_to_guard(op: u8) -> Vec<u8> {
        let site_va = BASE + 0x1000;
        let rel = (BASE + u64::from(GUARD_RVA)) as i64 - (site_va as i64 + 5);
        let mut code = vec![op];
        code.extend_from_slice(&(rel as i32).to_le_bytes());
        code.push(0xC3); // a trailing ret, never reached
        code
    }

    #[test]
    fn tail_jmp_to_residual_guard_becomes_return_true() {
        let mut image = pe_with_text(&branch_to_guard(0xE9));
        let done = neutralize_residual_guard_sites(&mut image, &[GUARD_RVA]).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].guard_rva, GUARD_RVA);
        assert_eq!(done[0].via, "site");
        assert_eq!(done[0].thunk_bytes, 5);
        assert_eq!(&image[0x200..0x205], &RETURN_TRUE);
    }

    #[test]
    fn call_to_residual_guard_becomes_mov_eax_1() {
        let mut image = pe_with_text(&branch_to_guard(0xE8));
        let done = neutralize_residual_guard_sites(&mut image, &[GUARD_RVA]).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].via, "site");
        assert_eq!(&image[0x200..0x205], &MOV_EAX_1);
    }

    #[test]
    fn no_branch_to_guard_patches_nothing() {
        let mut image = pe_with_text(&[0xC3]); // just `ret`
        let before = image.clone();
        let done = neutralize_residual_guard_sites(&mut image, &[GUARD_RVA]).unwrap();
        assert!(done.is_empty());
        assert_eq!(image, before);
    }

    #[test]
    fn empty_guard_list_is_a_noop() {
        let mut image = pe_with_text(&branch_to_guard(0xE9));
        let before = image.clone();
        let done = neutralize_residual_guard_sites(&mut image, &[]).unwrap();
        assert!(done.is_empty());
        assert_eq!(image, before);
    }

    /// A near rel32 branch (`op`) at RVA 0x1000 whose target is `target_rva`.
    fn branch_at_text(op: u8, target_rva: u32) -> Vec<u8> {
        let site_va = BASE + 0x1000;
        let rel = (BASE + u64::from(target_rva)) as i64 - (site_va as i64 + 5);
        let mut code = vec![op];
        code.extend_from_slice(&(rel as i32).to_le_bytes());
        code.push(0xC3); // trailing ret
        code
    }

    #[test]
    fn gap_branch_into_removed_space_is_counted() {
        // A `jmp` in `.text` -- an uncovered gap, no `.pdata` -- to RVA 0x1900,
        // which is within SizeOfImage (0x2000) but mapped by no section: removed
        // space. The old `.pdata`-only checker decoded nothing here and saw 0;
        // the gap-aware scan must count it.
        let image = pe_with_text(&branch_at_text(0xE9, 0x1900));
        assert_eq!(count_dangling(&image), 1);
    }

    #[test]
    fn gap_branch_into_live_space_is_not_counted() {
        // Same gap, but the branch targets live `.text` (RVA 0x1010) -- a mapped
        // address, so it is not a dangling reference. Broadening coverage must
        // not turn a legitimate in-image branch into a false positive.
        let image = pe_with_text(&branch_at_text(0xE9, 0x1010));
        assert_eq!(count_dangling(&image), 0);
    }

    #[test]
    fn complete_native_is_relocated() {
        // A lone `ret` is a complete one-block function: it must be relocated,
        // so the completeness gate never drops a valid native.
        let image = pe_with_text(&[0xC3]);
        let pe = PeImage::parse(&image).unwrap();
        let log = Log::new("t", false);
        let (_out, mapping) = relocate_natives(&log, &pe, &image, &image, &[0x1000]).unwrap();
        assert!(
            mapping.contains_key(&0x1000),
            "a complete native must be relocated"
        );
    }

    #[test]
    fn incomplete_native_is_skipped_complete_one_kept() {
        // Two seeds: a complete `ret` at 0x1000, and at 0x1010 a `jmp rel32` to a
        // target outside the image -- a `Terminator::Unsupported`, so that CFG is
        // incomplete. The incomplete one is skipped (fail-closed on the
        // component) rather than relocated as garbage -- the fix for
        // `cannot rebase 0x706f706f` on the CL650 -- while the complete one is
        // still relocated.
        let mut code = vec![0xCCu8; 0x20];
        code[0] = 0xC3; // 0x1000: a complete `ret`
        let site = BASE + 0x1010;
        let rel = (BASE + u64::from(GUARD_RVA)) as i64 - (site as i64 + 5);
        code[0x10] = 0xE9; // 0x1010: jmp rel32 to an out-of-image target
        code[0x11..0x15].copy_from_slice(&(rel as i32).to_le_bytes());
        let image = pe_with_text(&code);
        let pe = PeImage::parse(&image).unwrap();
        let log = Log::new("t", false);
        let (_out, mapping) =
            relocate_natives(&log, &pe, &image, &image, &[0x1000, 0x1010]).unwrap();
        assert!(
            mapping.contains_key(&0x1000),
            "the complete native must still be relocated"
        );
        assert!(
            !mapping.contains_key(&0x1010),
            "the incomplete native must be skipped, not relocated"
        );
    }
}
