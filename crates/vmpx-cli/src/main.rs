use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

/// Cap the process's large-allocation footprint so a bulk decompile can't OOM the
/// machine: a pathological function that would blow past the cap panics (caught by
/// the per-function `catch_unwind`) and is skipped instead of aborting the whole
/// run. The unsafe GlobalAlloc impl lives in `vmpx-capalloc` (this crate stays
/// `unsafe_code = forbid`).
#[global_allocator]
static GLOBAL_ALLOC: vmpx_capalloc::CapAlloc = vmpx_capalloc::CapAlloc::new();

/// Set the large-allocation cap from `VMPX_MEM_CAP_GB` (default 6 GiB; 0 disables).
fn init_mem_cap() {
    let gb: usize = std::env::var("VMPX_MEM_CAP_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    vmpx_capalloc::set_cap_gb(gb);
}

/// Silence the `vmpx-capalloc` cap panic. It is an EXPECTED, caught signal that a
/// pathological function was skipped -- the devirt worklist catches it per
/// function -- so the default hook printing a full panic line per occurrence just
/// floods the screen. All other panics print normally. VMPX_SHOW_CAP_PANICS keeps
/// the noise if you are debugging the allocator.
fn quiet_cap_panics() {
    if std::env::var_os("VMPX_SHOW_CAP_PANICS").is_some() {
        return;
    }
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info
            .payload()
            .downcast_ref::<&str>()
            .is_some_and(|s| s.contains("memory cap exceeded"))
        {
            return;
        }
        default(info);
    }));
}
use serde::Serialize;
use sha2::{Digest, Sha256};
use vmpx_detect::{ProtectionReport, detect_packer, detect_vmprotect};
use vmpx_disasm::{
    ImportStubReport, IpRelativeReference, find_ip_relative_references_resync,
    find_ip_relative_references_resync_in_ranges, resolve_import_stubs,
};
use vmpx_pe::{PeImage, PeReport};
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};
use vmpx_vm::{VmDiscoveryLimits, VmDiscoveryReport, VmEntrySource, discover_vm_entries};

mod auto_cmd;
mod auto_imports;
mod clean;
mod clean_wiring;
#[allow(dead_code)]
mod coverage_gate;
mod decoded_splice;
mod decompile_cmd;
mod dwarf_syms;
mod devirt_cmd;
mod diff_original;
mod follow_cmd;
mod equiv_gate;
mod generic_unpack;
mod input_closed_functions;
mod instrument_cmd;
mod logkit;
mod menu;
mod native_chain;
mod native_exec;
mod report_cmd;
mod secureengine;
mod strip_wiring;
mod symbols;
mod vm_inventory;

fn parse_rva(text: &str) -> Result<u32, String> {
    u32::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|e| e.to_string())
}

#[derive(Debug, Parser)]
#[command(
    name = "vmpx",
    version,
    about = "Evidence-driven VMProtect research framework",
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true
)]
struct Cli {
    /// Enable symbolic-execution decode. When static handler/role recovery
    /// fails, recover the decode codec symbolically (lift_native_block + Expr
    /// simplify) instead of giving up -- VMProtect's reversible key/VIP
    /// data-mutation cancels under simplification. Turns on both the symbolic
    /// codec fallback (VMPX_SYMBOLIC_DECODE) and multi-stage/semantic codec
    /// recovery (MULTI_STAGE_CODEC_RECOVERY) for the whole run; works with
    /// every subcommand (auto, decompile, devirt, clean, batch, report, ...).
    #[arg(long, global = true)]
    symex: bool,
    /// Best-effort / brute-force recovery: push PAST the normal escalation and
    /// auto defaults to the most aggressive, coverage-maximal configuration.
    /// Implies --symex, and additionally turns on the completeness levers that
    /// are off by default because they trade soundness or speed for coverage
    /// (stalled-block-exit assumption, retry-every-tainted-block,
    /// taint-try-resolve, deeper nested cap). The extra coverage is UNPROVEN
    /// (follows opaque arms / assumes exits); the sound default path is what you
    /// get without this flag. Works with every subcommand.
    #[arg(long, global = true)]
    bf: bool,
    /// DANGEROUS: run the target through NATIVE execution (real CPU) where a
    /// detonation step would otherwise use the in-process sandbox emulator, to
    /// let it self-unpack/decrypt and dump ground truth. This EXECUTES UNTRUSTED
    /// CODE natively on your machine and removes vmpx's default sandbox-only
    /// safety. Off unless you pass this flag; a warning is printed when armed.
    #[arg(long = "nativeexec", global = true)]
    nativeexec: bool,
    /// Fast decompile: skip the roundtrip + ctext equivalence VERIFICATION (the
    /// dominant cost -- it also fails on loops that exceed the reference step
    /// budget). Output is identical; only the check fields read "skipped".
    /// ~13x faster on the decompile path.
    #[arg(long, global = true)]
    fast: bool,
    /// Bare invocation (no subcommand): the target to recover. Giving just
    /// `vmpx <input> [output]` launches the guided recovery menu over it.
    input: Option<PathBuf>,
    /// Bare invocation: optional output path handed to the menu's run step.
    output: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the complete proof-gated recovery pipeline and emit a clean PE only when safe.
    Clean {
        input: PathBuf,
        output: PathBuf,
        /// Write the versioned recovery report even when the proof gate refuses output.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Also write the conventional-layout image of the unpacked analysis
        /// image. This file is loadable and structurally valid, but it is not
        /// devirtualized: protector sections and VM handlers remain present.
        #[arg(long)]
        reconstructed: Option<PathBuf>,
        /// Write the unverified reintegrated (devirtualized) image even when
        /// blockers remain. The sound `output` path is unaffected.
        #[arg(long)]
        experimental: Option<PathBuf>,
        /// With `--experimental`, also lift VM entries from their decoded handler
        /// streams (slow: minutes on large inputs).
        #[arg(long, requires = "experimental")]
        decoded_lift: bool,
        /// With `--experimental`, run the contained software-emulator detonation
        /// and feed its Observed-tier dynamically-resolved imports into the
        /// experimental import reconstruction. The default proof-gated `output`
        /// path and its blockers are never affected.
        #[arg(long, requires = "experimental")]
        dynamic: bool,
        /// With `--dynamic`, also rebuild a conventional, loadable standalone PE
        /// from the detonation memory dump (the "dumped DLL") and write it here.
        /// OBSERVED artifact: it reflects one run's memory state, is never
        /// loader-verified as sound, and does not affect the proof-gated `output`.
        #[arg(long, requires = "dynamic")]
        dump_pe: Option<PathBuf>,
        /// With `--experimental`, attempt to strip protector (non-standard-named)
        /// sections from the reintegrated image. Only removes them when the sound
        /// dangling-ref checker approves and the result validates; otherwise it
        /// refuses cleanly and the written experimental image is unchanged. The
        /// default proof-gated `output` path is never affected.
        #[arg(long, requires = "experimental")]
        strip: bool,
        /// Treat the input as protected even when detection finds no strong
        /// evidence (VMProtect 3 with renamed sections + dynamic IAT can evade the
        /// signature heuristics). Overrides a `NoStrongEvidence` verdict so entry
        /// discovery and the devirt/experimental pipeline run instead of
        /// short-circuiting the file as conventional.
        #[arg(long)]
        force: bool,
    },
    /// Run the static analysis chain and print an honest tiered report: N1
    /// CFG-complete, N2 PROVEN (no assumptions), N3 proven-equivalent, and the
    /// experimental tiers, each labeled with its assumption. Writes nothing.
    Report {
        input: PathBuf,
        #[arg(long)]
        json: bool,
        /// Entries to sweep (default 50; a bounded, memory-safe sample).
        #[arg(long, conflicts_with = "all")]
        sample: Option<usize>,
        /// Sweep every discovered VM entry (can be slow and memory-heavy).
        #[arg(long)]
        all: bool,
        /// Worker threads for the CFG sweep (default: logical CPUs, capped at 16).
        #[arg(long, default_value_t = default_sweep_threads())]
        threads: usize,
        /// Also run the contained emulator detonation and an OBSERVED-tier
        /// re-sweep of the incomplete entries (can take very long).
        #[arg(long)]
        dynamic: bool,
        /// Post-init emulator snapshot (VMPXSNP1) of the same, already-mapped image.
        /// Every image byte that differs from it is treated as volatile and is never
        /// served as a constant from the file (veto only; the snapshot supplies no
        /// value). Use it to keep runtime-rewritten pages out of the proven tier.
        #[arg(long)]
        volatility_snapshot: Option<PathBuf>,
        /// Labeled OPENED tier: serve unvetoed read-only image bytes under
        /// suppression. Such entries carry an unproven assumption and never
        /// count toward N2 PROVEN.
        #[arg(long)]
        serve_ro: bool,
        /// OBSERVED tier: with --volatility-snapshot, serve the volatile
        /// read-only image bytes the veto withholds from the post-init snapshot.
        /// Such entries carry ObservedGlobal and never count toward N2 PROVEN.
        #[arg(long)]
        serve_observed_ro: bool,
    },
    /// Inspect a PE-family file by content, regardless of extension.
    Info {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// End-to-end equivalence gate: proves, refutes, or leaves unproven each
    /// recovered function by checking the VM's recovered semantics against the
    /// recompiled (lowered + optimized) replacement read back as semantics.
    VerifyEquiv {
        input: PathBuf,
        /// Stop after this many recovered functions (bounded slice).
        #[arg(long)]
        max_functions: Option<usize>,
        /// Restrict to these VM entry RVAs (hex, e.g. 0x1234); repeatable.
        #[arg(long = "rva", value_parser = parse_rva)]
        rva: Vec<u32>,
        /// Check the unoptimized lowering instead of lowering + optimizer.
        #[arg(long)]
        no_optimize: bool,
        /// Also consult z3/bitwuzla/cvc5 from PATH for cells the built-in
        /// bounded backend cannot decide. Off by default.
        #[arg(long)]
        solver: bool,
        /// Total free input bits up to which the built-in backend enumerates.
        #[arg(long, default_value_t = 16)]
        exhaustive_bits: u32,
        /// Per-cell wall-clock limit per backend.
        #[arg(long, default_value_t = 10_000)]
        timeout_ms: u32,
        /// VM instruction budget for entry-stream recovery.
        #[arg(long, default_value_t = 512)]
        instruction_limit: usize,
        /// Treat a load after a possibly-aliasing store as unproven instead of
        /// trusting the lifter's read-stability analysis for it.
        #[arg(long)]
        strict_memory: bool,
        /// Print one line per function.
        #[arg(long)]
        verbose: bool,
    },
    /// Ground-truth differential: lift each virtualized user function from the
    /// protected binary and the same function from the unprotected original
    /// (both statically, into the IR) and run the equivalence gate.
    DiffOriginal {
        protected: PathBuf,
        original: PathBuf,
        /// Restrict to these export names; repeatable.
        #[arg(long = "function")]
        function: Vec<String>,
        /// Total free input bits up to which the built-in backend enumerates.
        #[arg(long, default_value_t = 16)]
        exhaustive_bits: u32,
        /// Per-cell wall-clock limit per backend.
        #[arg(long, default_value_t = 60_000)]
        timeout_ms: u32,
        /// VM instruction budget for entry-stream recovery.
        #[arg(long, default_value_t = 100_000)]
        instruction_limit: usize,
        /// Treat excluded environment-gate arms as unproven instead of noting them.
        #[arg(long)]
        strict_gates: bool,
        /// Block-execution budget per side.
        #[arg(long, default_value_t = 200_000)]
        max_blocks: usize,
        /// Path budget for the recovered side.
        #[arg(long, default_value_t = 64)]
        max_paths: usize,
        /// Negative control: compare each function against the next export's
        /// original; every verdict must then be REFUTED.
        #[arg(long)]
        control: bool,
    },
    /// SPIKE: raise a recovered function to C-like pseudocode. With --native the
    /// input is an unprotected PE (native CFG); otherwise a protected PE whose
    /// virtualized exports are decompiled from the recovered VM CFG.
    Decompile {
        input: PathBuf,
        /// Restrict to these export names; repeatable.
        #[arg(long = "function")]
        function: Vec<String>,
        /// Restrict to these VM entry RVAs (hex); repeatable.
        #[arg(long = "rva", value_parser = parse_rva)]
        rva: Vec<u32>,
        /// Treat the input as an unprotected PE and decompile its native CFG.
        #[arg(long)]
        native: bool,
        /// Structured whole-binary sweep: decompile EVERY exception-table function
        /// (the readable analog of `--emit-direct` with no `--rva`). Requires
        /// `--native`; enumerated internally, so no command-line length limit.
        #[arg(long)]
        all: bool,
        /// With `--all`: group functions BY USE into themed files in this directory
        /// (license/network/render/sim/runtime/other), keyed on the imports each
        /// function calls. Needs bound imports (run `auto` with detonation first).
        #[arg(long = "group")]
        group: Option<PathBuf>,
        /// With `--group`: decompile bodies for ONLY these categories (comma-list,
        /// e.g. `other,runtime`). Manifest still classifies everything; the buckets
        /// you ask for land immediately instead of queueing behind the rest.
        #[arg(long = "group-cats", value_delimiter = ',')]
        group_cats: Vec<String>,
        /// Unprotected original PE: cross-check the decompiled function against it.
        #[arg(long)]
        original: Option<PathBuf>,
        /// Print the recovered-path/loop structure instead of pseudocode.
        #[arg(long)]
        probe: bool,
        /// VM instruction budget for entry-stream recovery.
        #[arg(long, default_value_t = 100_000)]
        instruction_limit: usize,
        /// Readable output (sugar for `--dialect rust`).
        #[arg(long)]
        readable: bool,
        /// Output dialect: c (default) | rust | c99 | c23 | cpp | pseudo.
        #[arg(long, default_value = "c")]
        dialect: String,
        /// Fold level: named (default) | proven. `proven` bakes every subtree
        /// proven constant against the image (rdtsc reads, .vmp2 checksum).
        #[arg(long, default_value = "named")]
        fold: String,
        /// RECOMPILABLE path: faithful in-order x86->C translation (no symbolic
        /// refusals, 0 opaque, calls wired, compiles). With --native --rva it
        /// emits that function's call-closure; with --native and no --rva it
        /// emits the ENTIRE image (every exception-table function).
        #[arg(long = "emit-direct", visible_alias = "recompilable")]
        emit_direct: bool,
        /// Max functions to pull into the direct-recompile call-closure.
        #[arg(long = "closure-limit", default_value_t = 24)]
        closure_limit: usize,
        /// Dynamic assist: detonate in the contained emulator to capture the
        /// concrete VIP after VM_ENTER and seed it, so a VM entry whose VIP static
        /// recovery can't resolve (VMP3 stack-switch / register init) still lifts.
        #[arg(long)]
        dynamic: bool,
        /// With --dynamic: resume the contained emulator from this post-init
        /// snapshot (VMPXSNP1) and drive the XPLM plugin lifecycle, instead of a
        /// from-scratch directed run. For an XPLM plugin whose VM bootstrap builds
        /// a stack-relative table and faults without a real environment (e.g.
        /// voices38), this reaches the virtualized functions and captures their
        /// concrete dispatch.
        #[arg(long)]
        snapshot: Option<PathBuf>,
        /// Whole-function devirt: recover each VM entry by whole-function abstract
        /// interpretation (trace-free, VPC-sensitive symbolic emulation that bypasses
        /// the VM-IR), emitting the devirtualized return value(s) f(inputs). Runs
        /// directly; also auto-fires as a fallback under --bf/--symex when the
        /// parametric lift refuses. Experimental / unproven tier.
        #[arg(long)]
        wf: bool,
        /// Pure VM->x86 translation (fast): per target entry, recover the VM CFG
        /// (cfg-converge + indirect-on-unresolved) and run the per-op translator +
        /// encoder, reporting CFG size, op count and x86 byte count. Translates the
        /// dispatch mechanism rather than resolving opaque targets, so runtime-
        /// indexed VM accesses lower to faithful x86 instead of stalling.
        #[arg(long)]
        translate: bool,
    },
    /// One command: analyse a mapped VMProtect image and produce a clean PE --
    /// strip, directory rebuild, OEP, native relocation, guard devirtualization,
    /// and (with a snapshot) import binding. Also auto-detects Oreans SecureEngine
    /// (Themida / WinLicense / Code Virtualizer) and routes to its recovery lane.
    Auto {
        /// Mapped analysis image, or a packed `.dll`/`.exe` with --unpack.
        input: PathBuf,
        /// Output image name (placed under --dir when relative).
        output: PathBuf,
        /// Output directory; created if absent.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Post-init snapshot (VMPXSNP1) for import recovery.
        #[arg(long)]
        snapshot: Option<PathBuf>,
        /// Print the full per-step trace on the terminal (the file transcript is
        /// always full).
        #[arg(long)]
        log: bool,
        /// Where to write the full transcript (default: output with `.log`).
        #[arg(long = "log-file")]
        log_file: Option<PathBuf>,
        /// Treat the input as a packed on-disk image and unpack it first.
        #[arg(long)]
        unpack: bool,
        /// Never prompt; take the default for every optional step.
        #[arg(long = "no-prompt")]
        no_prompt: bool,
        /// With no snapshot, detonate to recover imports, up to this many steps
        /// (implies yes to the detonation prompt).
        #[arg(long = "detonate-steps")]
        detonate_steps: Option<u64>,
        /// Also write the detonation's post-init state here as a reusable VMPXSNP1
        /// snapshot (implies detonation); reuse it later with --snapshot.
        #[arg(long = "save-snapshot")]
        save_snapshot: Option<PathBuf>,
        /// Embed DWARF debug symbols (named functions + ranges) in the clean PE.
        #[arg(long = "emit-dwarf")]
        emit_dwarf: bool,
        /// Treat the input as protected even when detection finds no strong
        /// evidence (same as `VMPX_FORCE=1`): process it instead of refusing.
        #[arg(long)]
        force: bool,
    },
    /// Devirtualize several images at once, as `INPUT OUTPUT` pairs, running the
    /// same pipeline as `auto` on each concurrently (so their single-threaded
    /// unpack/strip stages overlap). Guard threads are divided across the running
    /// jobs; each file's full transcript goes to its own `<output>.log`.
    ///
    /// e.g. `vmpx batch a.xpl out/a/clean.xpl b.xpl out/b/clean.xpl --jobs 2`
    Batch {
        /// Alternating INPUT OUTPUT paths (an even number of arguments).
        #[arg(required = true, num_args = 2.., value_name = "INPUT OUTPUT")]
        pairs: Vec<PathBuf>,
        /// Files to process concurrently (default: a share of the cores).
        #[arg(long)]
        jobs: Option<usize>,
        /// Pass `--log` to each file (full per-step trace in its `<output>.log`).
        #[arg(long)]
        log: bool,
        /// Treat each input as a packed on-disk image and unpack it first.
        #[arg(long)]
        unpack: bool,
        /// Detonate to recover imports, up to this many steps, per file.
        #[arg(long = "detonate-steps")]
        detonate_steps: Option<u64>,
    },
    /// Devirtualize guard functions to native code and reintegrate them into a
    /// stripped image, folding the integrity checksum to a constant.
    Devirt {
        /// Intact image (the `.vmp2` checksum regions must still be present).
        intact: PathBuf,
        /// Stripped image to emit into and retarget.
        stripped: PathBuf,
        /// Output image; omit to only report.
        #[arg(long)]
        output: Option<PathBuf>,
        /// VM entry RVAs to devirtualize (hex); repeatable.
        #[arg(long = "rva", value_parser = parse_rva)]
        rva: Vec<u32>,
        #[arg(long, default_value_t = 2048)]
        instruction_limit: usize,
    },
    /// Perform structural validation without executing the input.
    Verify {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// NATIVE EXECUTION (DANGEROUS): load the target PE (DLL/.xpl) natively in a
    /// separate helper process, let its initializer self-unpack/decrypt, and dump
    /// the mapped image (offset == RVA) -- the cc.dll route, built in. Requires
    /// --nativeexec. Runs untrusted code on the real CPU; use only on samples you
    /// accept the risk of running natively.
    NativeDump {
        /// Target DLL/.xpl to load natively.
        target: PathBuf,
        /// Output mapped-image dump.
        out: PathBuf,
    },
    /// Runtime instrumentation driven by a declarative `.vmpx` config (the nine
    /// dynamic methods: verdict override, input spoofing, key substitution,
    /// branch redirection, native callback, RIP redirect, data substitution,
    /// comms interception, memory-overwrite engine). Without `--apply` this only
    /// parses the config and prints the plan — it attaches to nothing and runs
    /// nothing. `--apply` attaches to the target and applies the methods
    /// (Windows; DANGEROUS — it writes to and intercepts a live process you must
    /// have authorization to analyse).
    Instrument {
        /// Path to the `.vmpx` configuration.
        config: PathBuf,
        /// Attach to the target and apply the methods (default is plan-only).
        #[arg(long)]
        apply: bool,
        /// With `--apply`, keep servicing polling triggers for this many seconds
        /// (0 = apply once and return).
        #[arg(long, default_value_t = 0)]
        run_secs: u64,
    },
    /// Research-only structural comparison; never used as recovery input.
    Compare {
        left: PathBuf,
        right: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Recover VMProtect-packed sections into an explicit RVA-layout analysis image.
    Unpack {
        input: PathBuf,
        output: PathBuf,
        /// Write a versioned JSON unpacking report.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Also write the analysis image in conventional file layout, which is
        /// loadable by the Windows loader. The default `output` stays an
        /// RVA-layout analysis image.
        #[arg(long)]
        conventional: Option<PathBuf>,
    },
    /// Profile `VMProtect` evidence and packed/mapped layout.
    Detect {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Recognize a common non-VMProtect packer (UPX/ASPack/PECompact/MPRESS/FSG)
    /// and, for a supported named-section packer, attempt a bounded, contained
    /// dynamic unpack to OEP, writing the rebuilt (OBSERVED) PE. Fails closed if
    /// OEP is not reached within the step bound; never fabricates output for an
    /// unsupported/heuristic detection. The sample is never executed natively.
    GenericUnpack { input: PathBuf, output: PathBuf },
    /// Interactive numbered recovery front-end: pick operations (e.g. `1,3`) and
    /// run them, unpacking once and routing each selection to the right recovery.
    Menu {
        input: PathBuf,
        /// Output directory for artifacts (default: `<input>.recovered`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Non-interactive selection, e.g. `1,3` or `all`. Omit to be prompted.
        #[arg(long)]
        ops: Option<String>,
        /// Disable ANSI colour.
        #[arg(long)]
        no_color: bool,
    },
    /// Discover evidence-scored VM entry stubs and mutated bootstrap profiles.
    VmList {
        input: PathBuf,
        #[arg(long)]
        json: bool,
        /// Restrict discovery to PE entry and TLS roots.
        #[arg(long)]
        no_scan: bool,
    },
    /// Inventory imports and direct native RIP-relative IAT references.
    Imports {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Profile the devirt engine over N VM entries single-threaded, with per-phase
    /// timing (roll / fold / build). For engine performance work.
    ProfileDevirt {
        input: PathBuf,
        /// How many functions to profile (from discovered VM entries).
        #[arg(long, default_value_t = 50)]
        count: usize,
        /// Per-function instruction budget.
        #[arg(long, default_value_t = 2048)]
        limit: usize,
        /// Explicit RVAs to profile (hex, repeatable); overrides discovery.
        #[arg(long, value_parser = parse_rva)]
        rva: Vec<u32>,
    },
    /// Rank module-entry evidence without assuming the protected header entry is original.
    Oep {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Remove named sections, writing the result only when the sound dangling-ref
    /// checker approves and the rewritten image reparses and validates.
    Strip {
        input: PathBuf,
        output: PathBuf,
        /// A section name to remove; repeat for several. All sections with the
        /// name are removed. At least one is required.
        #[arg(long = "remove", value_name = "SECTION")]
        remove: Vec<String>,
        /// A data-directory index to drop; repeat for several. Only a directory
        /// wholly inside a removed section may be dropped.
        #[arg(long = "drop-directory", value_name = "INDEX")]
        drop_directory: Vec<usize>,
        /// Rebuild the export directory into an appended standard section first,
        /// so removing the protector section it currently lives in is possible
        /// without dropping the exports.
        #[arg(long)]
        rebuild_exports: bool,
        /// Rebuild the exception directory into an appended standard section
        /// first, dropping the RUNTIME_FUNCTION entries that describe code in
        /// the sections being removed (those would dangle).
        #[arg(long)]
        rebuild_exceptions: bool,
        /// Rebuild the import directory, its lookup tables and its IAT into an
        /// appended writable section first. Only sound where nothing outside
        /// the removed sections reaches the old IAT by address.
        #[arg(long)]
        rebuild_imports: bool,
        /// Rebuild the TLS directory, its raw-data template and its callback
        /// array into an appended section, then rebuild the base-relocation
        /// table for the result. Callbacks inside a removed section are dropped
        /// and named, since they would otherwise dangle.
        #[arg(long)]
        rebuild_tls: bool,
        /// Move the IAT even though the reference scan could not decode every
        /// surviving executable byte. Without this, an incomplete scan refuses:
        /// finding no references in 95% of the code is a sample, not a proof.
        #[arg(long)]
        accept_unverified_iat: bool,
        /// Rebuild EVERY directory that lives in a removed section into one
        /// appended section. The header has room for a single extra section, so
        /// the per-directory flags can only ever move one of them.
        #[arg(long)]
        rebuild_directories: bool,
    },
    /// NEW EXPERIMENTAL engine: the symbolic computed-ret / VM follower. Keeps
    /// rsp concrete, everything else symbolic, and resolves bootstrap, the
    /// stack-relative handler table, roles, import identity and output domains
    /// by execution -- no host, any construction it can decode.
    Follow {
        input: PathBuf,
        /// Start RVA (hex, e.g. 0x1200). Default: the first unresolved import stub.
        #[arg(long = "rva", value_parser = parse_rva)]
        rva: Option<u32>,
        /// List import stubs (resolved + unresolved) and exit.
        #[arg(long)]
        stubs: bool,
        /// Classify VM roles (VIP/VSP/key/handlers) and flag nested VMs.
        #[arg(long)]
        roles: bool,
        /// Fork every undecidable branch; report all reachable termini.
        #[arg(long)]
        enumerate: bool,
        /// Bottom-up output-domain summary over the first N import stubs.
        #[arg(long)]
        summarize: Option<usize>,
        /// Force undecidable conditional branches to the clean/pass arm (anti-tamper
        /// lever). `true` = take; `false` = fall through; unset = fail closed.
        #[arg(long = "force-branch")]
        force_branch: Option<bool>,
        /// Step budget (runaway/OOM guard).
        #[arg(long = "max-steps", default_value_t = 2_000_000)]
        max_steps: usize,
        /// Byte-memory-cell cap (OOM guard).
        #[arg(long = "max-mem-cells", default_value_t = 4_000_000)]
        max_mem_cells: usize,
        /// Max forked paths for --enumerate.
        #[arg(long = "max-paths", default_value_t = 256)]
        max_paths: usize,
    },
}

#[derive(Debug, Serialize)]
struct InfoOutput<'a> {
    schema_version: u32,
    path: String,
    sha256: String,
    pe: &'a PeReport,
}

#[derive(Debug, Serialize)]
struct Comparison {
    schema_version: u32,
    left: FileSummary,
    right: FileSummary,
    differences: Vec<String>,
}

#[derive(Debug, Serialize)]
struct FileSummary {
    path: String,
    sha256: String,
    file_size: u64,
    kind: vmpx_pe::PeKind,
    machine: u16,
    image_base: vmpx_pe::ImageBase,
    entry_point: vmpx_pe::Rva,
    size_of_image: u32,
    section_count: usize,
    import_modules: usize,
    import_symbols: usize,
    exports: usize,
    tls_callbacks: usize,
    exception_functions: usize,
    relocation_blocks: usize,
    relocation_entries: usize,
    diagnostics: usize,
}

#[derive(Debug, Serialize)]
struct ImportReference {
    reference: IpRelativeReference,
    discovery: &'static str,
    module: Option<String>,
    symbol: Option<String>,
    ordinal: Option<u16>,
}

#[derive(Debug, Serialize)]
struct ImportAnalysis {
    schema_version: u32,
    modules: usize,
    symbols: usize,
    named_symbols: usize,
    ordinal_symbols: usize,
    duplicate_symbol_groups: usize,
    iat_rva: Option<vmpx_pe::Rva>,
    iat_size: u32,
    analyzed_function_ranges: usize,
    analyzed_function_bytes: u64,
    executable_file_backed_bytes: u64,
    function_resync_candidate_decodes: usize,
    function_resync_resource_limited: bool,
    resync_candidate_decodes: usize,
    resync_resource_limited: bool,
    direct_native_references: Vec<ImportReference>,
    slots_with_direct_native_references: usize,
    slots_without_direct_native_references: usize,
    import_stubs: ImportStubReport,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct OepAnalysis {
    schema_version: u32,
    header_entry: vmpx_pe::Rva,
    header_entry_vm_confidence: Option<u8>,
    header_entry_assessment: &'static str,
    recovered_entry: Option<vmpx_pe::Rva>,
    native_tls_candidates: Vec<vmpx_pe::Rva>,
    evidence: Vec<String>,
    warnings: Vec<String>,
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("failed to read {}", path.display()))
}

fn sha256(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:X}", hasher.finalize())
}

fn inspect(path: &Path) -> Result<(Vec<u8>, PeReport)> {
    let data = read_file(path)?;
    let report = PeImage::parse(&data)
        .with_context(|| {
            format!(
                "{} is not a supported, structurally parseable PE",
                path.display()
            )
        })?
        .report();
    Ok((data, report))
}

fn print_report(path: &Path, digest: &str, report: &PeReport) {
    println!(
        "[pe] {:?} {} image detected",
        report.optional.kind, report.coff.machine_name
    );
    println!("[file] {}", path.display());
    println!("[hash] SHA-256 {digest}");
    println!(
        "[headers] image_base={} entry_rva={} entry_va={} size_of_image={:#X}",
        report.optional.image_base,
        report.optional.address_of_entry_point,
        report
            .entry_point_va
            .map_or_else(|| "unrepresentable".to_owned(), |value| value.to_string()),
        report.optional.size_of_image
    );
    println!(
        "[headers] section_alignment={:#X} file_alignment={:#X} subsystem={}",
        report.optional.section_alignment,
        report.optional.file_alignment,
        report.optional.subsystem_name
    );
    println!("[sections] {}", report.sections.len());
    for section in &report.sections {
        println!(
            "  {:>2} {:<8} rva={} vsize={:#X} raw={} raw_size={:#X} chars={:#010X}",
            section.index,
            section.name,
            section.virtual_address,
            section.virtual_size,
            section.pointer_to_raw_data,
            section.size_of_raw_data,
            section.characteristics
        );
    }
    println!("[directories]");
    for directory in report
        .directories
        .iter()
        .filter(|directory| directory.is_present())
    {
        println!(
            "  {:<16} {:?}={:#X} size={:#X}",
            directory.name, directory.address_kind, directory.address, directory.size
        );
    }
    let import_symbols: usize = report
        .imports
        .iter()
        .map(|module| module.entries.len())
        .sum();
    println!(
        "[imports] {} modules, {} symbols",
        report.imports.len(),
        import_symbols
    );
    println!(
        "[exports] {} symbols",
        report
            .exports
            .as_ref()
            .map_or(0, |exports| exports.symbols.len())
    );
    println!(
        "[tls] {} callbacks",
        report.tls.as_ref().map_or(0, |tls| tls.callbacks.len())
    );
    println!(
        "[exceptions] {} runtime functions",
        report.exception_functions.len()
    );
    let relocation_entries: usize = report
        .relocations
        .iter()
        .map(|block| block.entries.len())
        .sum();
    println!(
        "[relocations] {} blocks, {} entries",
        report.relocations.len(),
        relocation_entries
    );
    if report.diagnostics.is_empty() {
        println!("[verify] no structural diagnostics");
    } else {
        println!(
            "[verify] {} structural diagnostics",
            report.diagnostics.len()
        );
        for diagnostic in &report.diagnostics {
            println!("  [{}] {}", diagnostic.stage, diagnostic.message);
        }
    }
}

fn summarize(path: &Path, data: &[u8], report: &PeReport) -> FileSummary {
    FileSummary {
        path: path.display().to_string(),
        sha256: sha256(data),
        file_size: report.file_size,
        kind: report.optional.kind,
        machine: report.coff.machine,
        image_base: report.optional.image_base,
        entry_point: report.optional.address_of_entry_point,
        size_of_image: report.optional.size_of_image,
        section_count: report.sections.len(),
        import_modules: report.imports.len(),
        import_symbols: report
            .imports
            .iter()
            .map(|module| module.entries.len())
            .sum(),
        exports: report
            .exports
            .as_ref()
            .map_or(0, |exports| exports.symbols.len()),
        tls_callbacks: report.tls.as_ref().map_or(0, |tls| tls.callbacks.len()),
        exception_functions: report.exception_functions.len(),
        relocation_blocks: report.relocations.len(),
        relocation_entries: report
            .relocations
            .iter()
            .map(|block| block.entries.len())
            .sum(),
        diagnostics: report.diagnostics.len(),
    }
}

fn compare_reports(left: &PeReport, right: &PeReport) -> Vec<String> {
    let mut differences = Vec::new();
    macro_rules! compare_field {
        ($label:literal, $left:expr, $right:expr) => {
            if $left != $right {
                differences.push(format!("{}: {:?} -> {:?}", $label, $left, $right));
            }
        };
    }
    compare_field!("file_size", left.file_size, right.file_size);
    compare_field!("PE kind", left.optional.kind, right.optional.kind);
    compare_field!("machine", left.coff.machine, right.coff.machine);
    compare_field!(
        "image_base",
        left.optional.image_base,
        right.optional.image_base
    );
    compare_field!(
        "entry_point",
        left.optional.address_of_entry_point,
        right.optional.address_of_entry_point
    );
    compare_field!(
        "size_of_image",
        left.optional.size_of_image,
        right.optional.size_of_image
    );
    compare_field!("section_count", left.sections.len(), right.sections.len());
    for index in 0..left.sections.len().max(right.sections.len()) {
        match (left.sections.get(index), right.sections.get(index)) {
            (Some(a), Some(b)) => {
                compare_field!("section name", (&index, &a.name), (&index, &b.name));
                compare_field!(
                    "section virtual geometry",
                    (&index, a.virtual_address, a.virtual_size),
                    (&index, b.virtual_address, b.virtual_size)
                );
                compare_field!(
                    "section raw geometry",
                    (&index, a.pointer_to_raw_data, a.size_of_raw_data),
                    (&index, b.pointer_to_raw_data, b.size_of_raw_data)
                );
                compare_field!(
                    "section characteristics",
                    (&index, a.characteristics),
                    (&index, b.characteristics)
                );
            }
            (Some(a), None) => differences.push(format!(
                "section {index} ({}) exists only in left image",
                a.name
            )),
            (None, Some(b)) => differences.push(format!(
                "section {index} ({}) exists only in right image",
                b.name
            )),
            (None, None) => {}
        }
    }
    compare_field!("data_directories", &left.directories, &right.directories);
    compare_field!("import_modules", left.imports.len(), right.imports.len());
    compare_field!(
        "import_symbols",
        left.imports
            .iter()
            .map(|module| module.entries.len())
            .sum::<usize>(),
        right
            .imports
            .iter()
            .map(|module| module.entries.len())
            .sum::<usize>()
    );
    compare_field!(
        "export_symbols",
        left.exports.as_ref().map_or(0, |value| value.symbols.len()),
        right
            .exports
            .as_ref()
            .map_or(0, |value| value.symbols.len())
    );
    compare_field!(
        "tls_callbacks",
        left.tls.as_ref().map_or(0, |value| value.callbacks.len()),
        right.tls.as_ref().map_or(0, |value| value.callbacks.len())
    );
    compare_field!(
        "exception_functions",
        left.exception_functions.len(),
        right.exception_functions.len()
    );
    differences
}

fn print_detection(report: &ProtectionReport) {
    println!(
        "[vmp] verdict={:?} confidence={} layout={:?}",
        report.verdict, report.confidence, report.image_layout
    );
    for item in &report.evidence {
        println!("  +{:>2} {}: {}", item.weight, item.id, item.statement);
    }
    let mode = &report.protection_mode;
    println!(
        "[mode] {:?} (probed={} clean_vm={} mutated_vm={} no_vm={})",
        mode.mode,
        mode.probed_entries,
        mode.clean_vm_entries,
        mode.mutated_vm_entries,
        mode.no_vm_entries
    );
    println!("[mode] signal: {}", mode.signal);
    let packer = &report.packer;
    println!(
        "[packer] {} (confidence {})",
        packer.kind.label(),
        packer.confidence
    );
    for statement in &packer.evidence {
        println!("  {statement}");
    }
    for region in &report.executable_regions {
        println!(
            "[region] {:<8} rva={} size={:#X} entropy={} entry={}",
            region.section_name,
            region.start,
            region.size,
            region
                .entropy
                .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}")),
            region.owns_entry_point
        );
    }
    for warning in &report.warnings {
        println!("[vmp] warning: {warning}");
    }
}

fn print_vm_discovery(report: &VmDiscoveryReport) {
    println!(
        "[vm] {} entries grouped into {} bootstrap profiles ({} stub candidates checked)",
        report.entries.len(),
        report.instances.len(),
        report.scanned_stub_candidates
    );
    for instance in &report.instances {
        println!(
            "[vm] instance {} bootstrap={} entries={} seeds={}",
            instance.id,
            instance.bootstrap_rva,
            instance.entry_rvas.len(),
            instance.distinct_seeds.len()
        );
    }
    for entry in &report.entries {
        println!(
            "  entry={} source={:?} reachability={:?} confidence={} seed={} call={} bootstrap={}",
            entry.rva,
            entry.source,
            entry.reachability,
            entry.confidence,
            entry
                .seed
                .map_or_else(|| "unknown".to_owned(), |value| format!("{value:#X}")),
            entry
                .call_target
                .map_or_else(|| "unknown".to_owned(), |value| value.to_string()),
            entry
                .bootstrap_rva
                .map_or_else(|| "unknown".to_owned(), |value| value.to_string())
        );
    }
    for diagnostic in &report.diagnostics {
        println!("[vm] warning: {diagnostic}");
    }
}

#[allow(clippy::too_many_lines)]
fn analyze_imports(pe: &PeImage<'_>, report: &PeReport) -> Result<ImportAnalysis> {
    let symbols = report
        .imports
        .iter()
        .map(|module| module.entries.len())
        .sum();
    let named_symbols = report
        .imports
        .iter()
        .flat_map(|module| &module.entries)
        .filter(|symbol| symbol.name.is_some())
        .count();
    let ordinal_symbols = symbols - named_symbols;
    let mut duplicate_counts = BTreeMap::new();
    let mut slots = HashMap::new();
    for module in &report.imports {
        for symbol in &module.entries {
            let identity = (
                module.name.to_ascii_lowercase(),
                symbol.name.clone(),
                symbol.ordinal,
            );
            *duplicate_counts.entry(identity).or_insert(0_usize) += 1;
            slots.insert(
                symbol.iat_rva,
                (module.name.clone(), symbol.name.clone(), symbol.ordinal),
            );
        }
    }
    let duplicate_symbol_groups = duplicate_counts
        .values()
        .filter(|count| **count > 1)
        .count();
    let functions: Vec<_> = report
        .exception_functions
        .iter()
        .filter(|function| function.begin < function.end)
        .map(|function| (function.begin, function.end))
        .collect();
    let analyzed_function_bytes = functions.iter().fold(0_u64, |total, (begin, end)| {
        total.saturating_add(u64::from(end.0.saturating_sub(begin.0)))
    });
    let executable_file_backed_bytes = pe
        .sections
        .iter()
        .filter(|section| section.characteristics & 0x2000_0000 != 0)
        .fold(0_u64, |total, section| {
            total.saturating_add(u64::from(section.size_of_raw_data))
        });
    let iat = pe.directory(vmpx_pe::IMAGE_DIRECTORY_ENTRY_IAT);
    let iat_source_range = iat.and_then(|directory| {
        directory
            .address
            .checked_add(directory.size)
            .map(|end| (vmpx_pe::Rva(directory.address), vmpx_pe::Rva(end)))
    });
    let (iat_rva, iat_size) = iat.map_or((None, 0), |directory| {
        (Some(vmpx_pe::Rva(directory.address)), directory.size)
    });
    let exact_slots: BTreeSet<_> = slots.keys().copied().collect();
    let function_resync =
        find_ip_relative_references_resync_in_ranges(pe, &exact_slots, &functions, 30_000_000)?;
    let mut fallback_excluded_ranges = functions.clone();
    fallback_excluded_ranges.extend(iat_source_range);
    let resync = find_ip_relative_references_resync(
        pe,
        &exact_slots,
        &fallback_excluded_ranges,
        30_000_000,
    )?;
    let mut references = BTreeMap::new();
    for reference in resync.references {
        references.insert(reference, "executable_resync_candidate");
    }
    for reference in function_resync.references {
        references.insert(reference, "exception_range_resync_candidate");
    }
    let mut referenced_slots = BTreeSet::new();
    let direct_native_references = references
        .into_iter()
        .map(|(reference, discovery)| {
            referenced_slots.insert(reference.target_rva);
            let (module, symbol, ordinal) = slots
                .get(&reference.target_rva)
                .cloned()
                .map_or((None, None, None), |(module, symbol, ordinal)| {
                    (Some(module), symbol, ordinal)
                });
            ImportReference {
                reference,
                discovery,
                module,
                symbol,
                ordinal,
            }
        })
        .collect();
    let mut warnings = vec![
        "absence of a direct RIP-relative reference does not prove an import is unused; VM/native indirection remains unresolved".to_owned(),
        "duplicate descriptors and symbols are preserved as evidence rather than collapsed".to_owned(),
        "overlapping exception ranges are merged and scanned as bounded independent starts; exception metadata alone does not prove reachability".to_owned(),
        "independent-start findings are decoded exact-slot candidates; reachability requires CFG and local def-use evidence".to_owned(),
    ];
    if function_resync.resource_limited {
        warnings.push(
            "the exception-range resynchronizing scan reached its candidate-decode budget; coverage is truncated"
                .to_owned(),
        );
    }
    if resync.resource_limited {
        warnings.push(
            "the resynchronizing executable scan reached its candidate-decode budget; coverage is truncated"
                .to_owned(),
        );
    }
    Ok(ImportAnalysis {
        schema_version: 1,
        modules: report.imports.len(),
        symbols,
        named_symbols,
        ordinal_symbols,
        duplicate_symbol_groups,
        iat_rva,
        iat_size,
        analyzed_function_ranges: functions.len(),
        analyzed_function_bytes,
        executable_file_backed_bytes,
        function_resync_candidate_decodes: function_resync.candidate_decodes,
        function_resync_resource_limited: function_resync.resource_limited,
        resync_candidate_decodes: resync.candidate_decodes,
        resync_resource_limited: resync.resource_limited,
        direct_native_references,
        slots_with_direct_native_references: referenced_slots.len(),
        slots_without_direct_native_references: symbols.saturating_sub(referenced_slots.len()),
        import_stubs: resolve_import_stubs(pe),
        warnings,
    })
}

fn analyze_oep(pe: &PeImage<'_>) -> Result<OepAnalysis> {
    let limits = VmDiscoveryLimits {
        scan_executable_stubs: false,
        ..VmDiscoveryLimits::default()
    };
    let vm = discover_vm_entries(pe, limits)?;
    let header_entry = pe.optional.address_of_entry_point;
    let header_vm = vm.entries.iter().find(|entry| entry.rva == header_entry);
    let native_tls_candidates = vm
        .rejected_roots
        .iter()
        .filter(|candidate| candidate.source == VmEntrySource::TlsCallback)
        .map(|candidate| candidate.rva)
        .collect();
    let mut evidence = Vec::new();
    let (mut assessment, confidence) = if let Some(entry) = header_vm {
        evidence.extend(
            entry
                .evidence
                .iter()
                .map(|item| format!("+{} {}", item.weight, item.statement)),
        );
        ("protector_vm_entry", Some(entry.confidence))
    } else {
        ("unresolved", None)
    };
    let mut warnings = Vec::new();
    let mut recovered_entry = None;
    if let Some(entry) = header_vm {
        if pe.coff.characteristics & clean::IMAGE_FILE_DLL == 0 {
            warnings.push(
                "OEP recovery from the entry continuation is only implemented for DLL entries"
                    .to_owned(),
            );
        } else {
            match clean::header_entry_continuations(pe, entry) {
                Ok((family_complete, paths)) => {
                    let decision = vmpx_vm::decide_oep(&paths, family_complete, |rva| {
                        clean::is_native_continuation(pe, rva)
                    });
                    evidence.extend(decision.evidence.iter().map(|item| format!("oep: {item}")));
                    if decision.recovered_entry.is_some() {
                        assessment = decision.assessment;
                    }
                    recovered_entry = decision.recovered_entry;
                }
                Err(error) => warnings.push(format!("header entry path recovery failed: {error}")),
            }
        }
    }
    if recovered_entry.is_none() {
        warnings.push(
            "no original native module entry is emitted until a VM-exit/native-transition path is decoded".to_owned(),
        );
    }
    warnings.push("the supplied workspace has no unprotected semantic oracle".to_owned());
    Ok(OepAnalysis {
        schema_version: 1,
        header_entry,
        header_entry_vm_confidence: confidence,
        header_entry_assessment: assessment,
        recovered_entry,
        native_tls_candidates,
        evidence,
        warnings,
    })
}

/// Sweep workers scale well to ~16; peak memory is far below the per-entry cap
/// times workers in practice.
fn default_sweep_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 16))
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<()> {
    init_mem_cap();
    quiet_cap_panics();
    let cli = Cli::parse();
    // `--symex`: turn on symbolic-execution decode across every subcommand by
    // setting the env toggle the recovery engine already honors
    // (symbolic_hook::symbolic_decode_enabled). Set before the provider install
    // and dispatch so the whole run -- auto included -- sees it.
    if cli.symex || cli.bf {
        vmpx_vm::set_symbolic_decode(true);
        vmpx_vm::set_multi_stage_codec(true);
    }
    // `--bf`: push past escalation/auto defaults to the most aggressive,
    // coverage-maximal (UNPROVEN) recovery. Implies --symex above.
    if cli.bf {
        vmpx_vm::set_aggressive_recovery(true);
    }
    // `--nativeexec`: arm NATIVE execution of the target (real CPU) for the
    // detonation path. Explicit opt-in only, with a loud warning -- this runs
    // untrusted code natively and drops the sandbox-only safety property.
    if cli.nativeexec {
        eprintln!(
            "!! --nativeexec: NATIVE execution of the target is ARMED. vmpx will run the\n\
             !! target on the real CPU (not the sandbox emulator) during detonation. This\n\
             !! EXECUTES UNTRUSTED CODE on your machine. Only use on samples you accept the\n\
             !! risk of running natively."
        );
        vmpx_vm::set_native_exec(true);
    }
    // `--fast`: skip the decompile roundtrip + ctext verification (~13x faster,
    // identical output; only the check fields read "skipped").
    if cli.fast {
        vmpx_decompile::set_fast(true);
    }
    // Provenance assertion: the caller states the input is a faithful post-init
    // mapped snapshot (e.g. a swept `*_mapped.bin`), so non-writable section
    // bytes are the runtime bytes and may be served SOUNDLY -- upgrading them
    // from the `--serve-ro` labelled assumption to proven-under-asserted-
    // provenance. Runtime mutation stays guarded per path (see immutable_image).
    if std::env::var_os("VMPX_TRUST_MAPPED_IMAGE").is_some() {
        vmpx_vm::set_trusted_mapped_image(true);
    }
    // Wire the symbolic-decode fallback (vmpx-mutation) into vmpx-vm's role-
    // assignment seam. Idempotent and inert unless `VMPX_SYMBOLIC_DECODE` is set,
    // when it surfaces a recovered decode codec for entries the pattern-matcher
    // rejects (VMProtect's mutation-saturated handlers).
    vmpx_mutation::install_symbolic_codec_provider();
    // The generic handler lift: an unrecognized / mutated / fused handler is
    // composed from its own native body into a ComposedTransform, so the walk and
    // the translator stop depending on the hardcoded `VmHandlerSemantic` catalogue.
    // Idempotent and inert unless the multi-stage opt-in (`--symex`) is set.
    vmpx_mutation::composed_lift::install_composed_transform_provider();
    // Bare `vmpx <input> [output]` (no subcommand) launches the guided menu.
    let Some(command) = cli.command else {
        let Some(input) = cli.input else {
            bail!("no input given; run `vmpx <file>` for the guided menu or `vmpx --help`");
        };
        return menu::run(menu::Options {
            input,
            output: cli.output,
            dir: None,
            ops: None,
            engine: None,
            exec: None,
            no_color: false,
            assume_yes: false,
        })
        .map_err(|e| anyhow::anyhow!(e));
    };
    match command {
        Command::Clean {
            input,
            output,
            report,
            reconstructed,
            experimental,
            decoded_lift,
            dynamic,
            dump_pe,
            strip,
            force,
        } => {
            if input == output {
                bail!("refusing to overwrite the input file");
            }
            if output.exists() && fs::canonicalize(&input).ok() == fs::canonicalize(&output).ok() {
                bail!("refusing to overwrite the input file through an alias");
            }
            if output.exists() {
                bail!("refusing to overwrite existing output {}", output.display());
            }
            if let Some(report_path) = &report
                && (report_path == &input
                    || report_path == &output
                    || (report_path.exists()
                        && fs::canonicalize(&input).ok() == fs::canonicalize(report_path).ok()))
            {
                bail!("report path aliases an input or output file");
            }
            if let Some(path) = &reconstructed
                && (path == &input || path == &output || report.as_ref() == Some(path))
            {
                bail!("reconstructed path aliases an input, output, or report file");
            }
            if let Some(path) = &experimental
                && (path == &input
                    || path == &output
                    || report.as_ref() == Some(path)
                    || reconstructed.as_ref() == Some(path)
                    || (path.exists()
                        && fs::canonicalize(&input).ok() == fs::canonicalize(path).ok()))
            {
                bail!("experimental path aliases an input, output, report, or reconstructed file");
            }
            if let Some(path) = &dump_pe
                && (path == &input
                    || path == &output
                    || report.as_ref() == Some(path)
                    || reconstructed.as_ref() == Some(path)
                    || experimental.as_ref() == Some(path)
                    || (path.exists()
                        && fs::canonicalize(&input).ok() == fs::canonicalize(path).ok()))
            {
                bail!(
                    "dump-pe path aliases an input, output, report, reconstructed, or experimental file"
                );
            }
            let input_data = read_file(&input)?;
            let (mut clean, conventional, reintegrated) = clean::analyze_clean_with_image(
                &input.display().to_string(),
                &input_data,
                decoded_lift,
                dynamic,
                force,
            )?;
            println!(
                "[clean] protection={:?} layout={:?} vm_entries={} routines={} blockers={}",
                clean.protection.verdict,
                clean.protection.image_layout,
                clean.vm_entries.len(),
                clean.virtualized_routines.len(),
                clean.blockers.len()
            );
            for path in &clean.virtualized_routines {
                println!(
                    "[decode] assignments={:?} operations={} stop={:?}",
                    path.assignments, path.decoded_operations, path.stop_reason
                );
            }
            for blocker in &clean.blockers {
                println!("[clean] blocker: {blocker}");
            }
            for diagnostic in &clean.layout.diagnostics {
                println!("[layout] {diagnostic}");
            }
            if let Some(summary) = &clean.layout.loader_summary {
                println!(
                    "[layout] loader validation {}: {summary}",
                    if clean.layout.loader_valid == Some(true) {
                        "passed"
                    } else {
                        "FAILED"
                    }
                );
            }
            if let Some(bytes) = &conventional
                && let Some(path) = &reconstructed
            {
                fs::write(path, bytes)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                let disk = read_file(path)?;
                PeImage::parse(&disk).with_context(|| {
                    format!(
                        "reconstructed output {} failed disk reparse",
                        path.display()
                    )
                })?;
                clean.validation.output_written = true;
                clean.validation.output_reparsed = true;
                println!(
                    "[layout] wrote {} bytes to {} (conventional layout, not devirtualized)",
                    bytes.len(),
                    path.display()
                );
                println!("[verify] reconstructed image reparsed successfully from disk");
            }
            clean.experimental = experimental.is_some();
            if let Some(path) = &experimental {
                match &reintegrated {
                    Some(bytes) => {
                        // Optional final strip stage: additive and non-regressing.
                        // It only ever runs on this experimental image and can only
                        // swap in a smaller image the sound checker approved and
                        // that validated. On refusal (the normal case for a still
                        // protected image) the original experimental bytes are
                        // written unchanged. The `output` path below is untouched.
                        let to_write: std::borrow::Cow<'_, [u8]> = if strip {
                            match strip_wiring::strip_protector_sections(bytes)? {
                                strip_wiring::CleanStripStage::Stripped {
                                    bytes: stripped,
                                    summary,
                                } => {
                                    println!(
                                        "[strip] removed {} protector section(s): {}",
                                        summary.removed.len(),
                                        summary.removed.join(", ")
                                    );
                                    println!(
                                        "[strip] {} file byte(s) removed, {} relocation entry/entries dropped, {} runtime function(s) dropped",
                                        summary.file_bytes_removed,
                                        summary.relocation_entries_dropped,
                                        summary.runtime_functions_dropped
                                    );
                                    std::borrow::Cow::Owned(stripped)
                                }
                                strip_wiring::CleanStripStage::Refused(failure) => {
                                    eprintln!(
                                        "[strip] protector sections retained (nothing removed): {failure}"
                                    );
                                    std::borrow::Cow::Borrowed(bytes.as_slice())
                                }
                                strip_wiring::CleanStripStage::NoProtectorSections => {
                                    println!("[strip] no non-standard sections to remove");
                                    std::borrow::Cow::Borrowed(bytes.as_slice())
                                }
                            }
                        } else {
                            std::borrow::Cow::Borrowed(bytes.as_slice())
                        };
                        // Neutralization stage (experimental image only, after any
                        // strip): force each residual guard thunk -- a `.text`
                        // tail-transfer into removed space whose virtualized body
                        // could not be lifted -- to its pass path, so the written
                        // image has no reference into removed space. Only matters
                        // once `.vmp` is gone (so a transfer into it dangles).
                        // Behaviour-changing; the sound `output` path is untouched.
                        let mut to_write = to_write.into_owned();
                        match auto_cmd::neutralize_dangling_guard_thunks(&mut to_write) {
                            Ok(done) if !done.is_empty() => {
                                for action in &done {
                                    println!(
                                        "[neutralize] guard {:#x}: thunk {:#x} forced to return 1 (pass), {} byte(s)",
                                        action.guard_rva, action.thunk_begin, action.thunk_bytes
                                    );
                                }
                                println!(
                                    "[neutralize] {} residual guard thunk(s) neutralized (behaviour-changing)",
                                    done.len()
                                );
                            }
                            Ok(_) => {}
                            Err(error) => eprintln!("[neutralize] skipped: {error}"),
                        }
                        fs::write(path, &to_write)
                            .with_context(|| format!("failed to write {}", path.display()))?;
                        // A stripped image is validated before being offered; the
                        // unstripped experimental image stays explicitly unverified.
                        let disk = read_file(path)?;
                        PeImage::parse(&disk).with_context(|| {
                            format!("experimental output {} failed disk reparse", path.display())
                        })?;
                        eprintln!(
                            "[experimental] WARNING: unverified devirtualized output written to {}; {} blocker(s) remain",
                            path.display(),
                            clean.blockers.len()
                        );
                        println!("[experimental] {}", path.display());
                    }
                    None => eprintln!(
                        "[experimental] no reintegrated image was produced; nothing written to {}",
                        path.display()
                    ),
                }
            }
            // EXPERIMENTAL dynamic-assist: rebuild a standalone PE from the
            // detonation memory dump. Observed-tier only; it never touches the
            // proof-gated `output` path below.
            if let Some(path) = &dump_pe {
                let outcome = clean::rebuild_dumped_pe(&input.display().to_string(), &input_data)?;
                fs::write(path, &outcome.bytes)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                let disk = read_file(path)?;
                PeImage::parse(&disk).with_context(|| {
                    format!("dump-pe output {} failed disk reparse", path.display())
                })?;
                eprintln!(
                    "[dump-pe] WARNING: OBSERVED artifact (one run's memory state), not a sound result"
                );
                println!(
                    "[dump-pe] detonation ran {} instr(s), stop={}, observed oep={}",
                    outcome.steps,
                    outcome.stop,
                    outcome
                        .observed_oep
                        .map_or_else(|| "none".to_owned(), |oep| format!("{oep:#X}"))
                );
                println!(
                    "[dump-pe] filtered module: {} of {} dumped region(s) are the module",
                    outcome.module_regions, outcome.total_regions
                );
                println!(
                    "[dump-pe] rebuilt standalone PE: {} bytes, {} section(s), size_of_image={:#X}",
                    outcome.file_size, outcome.sections, outcome.size_of_image
                );
                println!(
                    "[dump-pe] loader validation passed: {}",
                    outcome.loader_summary
                );
                println!("[dump-pe] {}", path.display());
                println!("[verify] dumped PE reparsed successfully from disk");
            }
            if !clean.ready_to_write {
                if let Some(report_path) = report {
                    fs::write(&report_path, serde_json::to_vec_pretty(&clean)?).with_context(
                        || format!("failed to write report {}", report_path.display()),
                    )?;
                    println!("[report] {}", report_path.display());
                }
                bail!(
                    "clean proof gate refused {}; output {} was not written",
                    input.display(),
                    output.display()
                );
            }
            if clean.protection.verdict != vmpx_detect::DetectionVerdict::NoStrongEvidence
                || clean.protection.image_layout != vmpx_detect::ImageLayout::ConventionalFile
            {
                bail!("clean report became write-ready without a completed reconstruction proof");
            }
            fs::write(&output, &input_data)
                .with_context(|| format!("failed to write {}", output.display()))?;
            let disk_data = read_file(&output)?;
            PeImage::parse(&disk_data).with_context(|| {
                format!("written output {} failed disk reparse", output.display())
            })?;
            clean.validation.output_written = true;
            clean.validation.output_reparsed = true;
            println!(
                "[clean] no strong protection evidence; preserved {} bytes in {}",
                input_data.len(),
                output.display()
            );
            println!("[verify] output reparsed successfully from disk");
            if let Some(report_path) = report {
                fs::write(&report_path, serde_json::to_vec_pretty(&clean)?)
                    .with_context(|| format!("failed to write report {}", report_path.display()))?;
                println!("[report] {}", report_path.display());
            }
        }
        Command::Report {
            input,
            json,
            sample,
            all,
            threads,
            dynamic,
            volatility_snapshot,
            serve_ro,
            serve_observed_ro,
        } => {
            let data = fs::read(&input).with_context(|| format!("read {}", input.display()))?;
            if let Some(snapshot) = &volatility_snapshot {
                let (ranges, bytes) =
                    report_cmd::install_volatility_veto(&data, snapshot, serve_observed_ro)?;
                eprintln!(
                    "[report] volatility veto: {bytes} byte(s) in {ranges} range(s) differ from the post-init snapshot"
                );
            }
            let mut opts = report_cmd::ReportOptions::new(sample, all, threads, dynamic);
            opts.serve_ro = serve_ro;
            opts.serve_observed_ro = serve_observed_ro;
            let report = report_cmd::build_report(&input.display().to_string(), &data, &opts)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", report_cmd::render(&report));
            }
        }
        Command::Info { input, json } => {
            let (data, report) = inspect(&input)?;
            let digest = sha256(&data);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&InfoOutput {
                        schema_version: 1,
                        path: input.display().to_string(),
                        sha256: digest,
                        pe: &report,
                    })?
                );
            } else {
                print_report(&input, &digest, &report);
            }
        }
        Command::VerifyEquiv {
            input,
            max_functions,
            rva,
            no_optimize,
            solver,
            exhaustive_bits,
            timeout_ms,
            instruction_limit,
            strict_memory,
            verbose,
        } => equiv_gate::run(&equiv_gate::GateOptions {
            input,
            optimize: !no_optimize,
            max_functions,
            only: rva,
            use_solver: solver,
            exhaustive_bits,
            timeout_ms,
            instruction_limit,
            strict_memory,
            verbose,
        })?,
        Command::DiffOriginal {
            protected,
            original,
            function,
            exhaustive_bits,
            timeout_ms,
            instruction_limit,
            strict_gates,
            max_blocks,
            max_paths,
            control,
        } => diff_original::run(diff_original::DiffOptions {
            protected,
            original,
            only: function,
            exhaustive_bits,
            timeout_ms,
            instruction_limit,
            strict_gates,
            max_blocks,
            max_paths,
            control,
        })?,
        Command::Decompile {
            input,
            function,
            rva,
            native,
            all,
            group,
            group_cats,
            original,
            probe,
            instruction_limit,
            readable,
            dialect,
            fold,
            emit_direct,
            closure_limit,
            dynamic,
            snapshot,
            wf,
            translate,
        } => decompile_cmd::run(decompile_cmd::Options {
            input,
            only: function,
            rvas: rva,
            all,
            group,
            group_cats,
            native,
            original,
            probe,
            instruction_limit,
            dialect: if readable && dialect == "c" {
                "rust".to_owned()
            } else {
                dialect
            },
            fold,
            emit_direct,
            closure_limit,
            dynamic,
            snapshot,
            wf,
            translate,
        })?,
        Command::Auto {
            input,
            output,
            dir,
            snapshot,
            log,
            log_file,
            unpack,
            no_prompt,
            detonate_steps,
            save_snapshot,
            emit_dwarf,
            force,
        } => auto_cmd::run(auto_cmd::Options {
            input,
            output,
            dir,
            snapshot,
            verbose: log,
            log_file,
            unpack,
            yes_to_all_defaults: no_prompt,
            detonate_steps,
            save_snapshot,
            emit_dwarf,
            guard_threads: None,
            force,
        })
        .map_err(|error| anyhow::anyhow!(error))?,
        Command::Menu { input, dir, ops, no_color } => menu::run(menu::Options {
            input,
            output: None,
            dir,
            ops,
            engine: None,
            exec: None,
            no_color,
            assume_yes: false,
        })
        .map_err(|error| anyhow::anyhow!(error))?,
        Command::Follow {
            input,
            rva,
            stubs,
            roles,
            enumerate,
            summarize,
            force_branch,
            max_steps,
            max_mem_cells,
            max_paths,
        } => follow_cmd::run(follow_cmd::Options {
            input,
            rva,
            stubs,
            roles,
            enumerate,
            summarize,
            force_branch,
            max_steps,
            max_mem_cells,
            max_paths,
        })?,
        Command::Batch {
            pairs,
            jobs,
            log,
            unpack,
            detonate_steps,
        } => auto_cmd::run_batch(auto_cmd::BatchOptions {
            pairs,
            jobs,
            verbose: log,
            unpack,
            detonate_steps,
        })
        .map_err(|error| anyhow::anyhow!(error))?,
        Command::Devirt {
            intact,
            stripped,
            output,
            rva,
            instruction_limit,
        } => devirt_cmd::run(devirt_cmd::Options {
            intact,
            stripped,
            output,
            rvas: rva,
            instruction_limit,
        })
        .map_err(|error| anyhow::anyhow!(error))?,
        Command::NativeDump { target, out } => native_exec::run_native_dump(&target, &out)?,
        Command::Instrument {
            config,
            apply,
            run_secs,
        } => instrument_cmd::run(&config, apply, run_secs)?,
        Command::Verify { input, json } => {
            let (data, report) = inspect(&input)?;
            let digest = sha256(&data);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&InfoOutput {
                        schema_version: 1,
                        path: input.display().to_string(),
                        sha256: digest,
                        pe: &report,
                    })?
                );
            } else {
                print_report(&input, &digest, &report);
            }
            if !report.diagnostics.is_empty() {
                bail!("structural verification reported diagnostics");
            }
        }
        Command::Compare { left, right, json } => {
            let (left_data, left_report) = inspect(&left)?;
            let (right_data, right_report) = inspect(&right)?;
            let comparison = Comparison {
                schema_version: 1,
                left: summarize(&left, &left_data, &left_report),
                right: summarize(&right, &right_data, &right_report),
                differences: compare_reports(&left_report, &right_report),
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&comparison)?);
            } else {
                println!("[compare] {}", left.display());
                println!("[compare] {}", right.display());
                if comparison.differences.is_empty() {
                    println!("[compare] no modeled structural differences");
                } else {
                    println!(
                        "[compare] {} modeled structural differences",
                        comparison.differences.len()
                    );
                    for difference in &comparison.differences {
                        println!("  {difference}");
                    }
                }
            }
        }
        Command::Unpack {
            input,
            output,
            report,
            conventional,
        } => {
            if input == output {
                bail!("refusing to overwrite the input file");
            }
            if output.exists() && fs::canonicalize(&input).ok() == fs::canonicalize(&output).ok() {
                bail!("refusing to overwrite the input file through an alias");
            }
            let input_data = read_file(&input)?;
            let mut result = unpack_to_mapped_image(&input_data, UnpackLimits::default())?;
            println!(
                "[unpack] {:?} PACKER_INFO at {} with {} blocks",
                result.report.packer_table.kind,
                result.report.packer_table.file_offset,
                result.report.blocks.len()
            );
            for (index, block) in result.report.blocks.iter().enumerate() {
                println!(
                    "  block {index}: {:<8} src={} dst={} size={:#X}/{:#X} (vsize={:#X})",
                    block.section_name,
                    block.source_rva,
                    block.destination_rva,
                    block.decompressed_size,
                    block.destination_capacity,
                    block.section_virtual_size
                );
            }
            for warning in &result.report.warnings {
                println!("[unpack] warning: {warning}");
            }
            if let Some(path) = &conventional {
                if path == &input || path == &output || report.as_ref() == Some(path) {
                    bail!("conventional path aliases an input, output, or report file");
                }
                let (bytes, layout) = vmpx_rebuild::relayout_conventional(&result.image)?;
                let validation = vmpx_rebuild::validate_for_loader(&bytes)?;
                fs::write(path, &bytes)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                let disk = read_file(path)?;
                PeImage::parse(&disk).with_context(|| {
                    format!("conventional output {} failed disk reparse", path.display())
                })?;
                println!(
                    "[unpack] loader validation: {} imports in {} modules, {} exports, {} TLS callbacks, {} relocations",
                    validation.import_symbols,
                    validation.import_modules,
                    validation.exports,
                    validation.tls_callbacks,
                    validation.relocation_entries
                );
                println!(
                    "[unpack] conventional layout: {} bytes, {} sections, {} zero-fill, headers={:#X}",
                    layout.file_size,
                    layout.sections.len(),
                    layout.zero_fill_sections,
                    layout.size_of_headers
                );
                println!("[verify] conventional image reparsed successfully from disk");
            }
            fs::write(&output, &result.image)
                .with_context(|| format!("failed to write {}", output.display()))?;
            let disk_data = read_file(&output)?;
            PeImage::parse(&disk_data).with_context(|| {
                format!("written output {} failed disk reparse", output.display())
            })?;
            result.report.disk_reparsed = true;
            println!(
                "[unpack] wrote {} bytes to {}",
                result.image.len(),
                output.display()
            );
            println!("[verify] output reparsed successfully from disk");
            if let Some(report_path) = report {
                let json = serde_json::to_vec_pretty(&result.report)?;
                fs::write(&report_path, json)
                    .with_context(|| format!("failed to write report {}", report_path.display()))?;
                println!("[report] {}", report_path.display());
            }
        }
        Command::Detect { input, json } => {
            let data = read_file(&input)?;
            let pe = PeImage::parse(&data).with_context(|| {
                format!(
                    "{} is not a supported, structurally parseable PE",
                    input.display()
                )
            })?;
            let report = detect_vmprotect(&pe);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_detection(&report);
            }
        }
        Command::GenericUnpack { input, output } => {
            if input == output {
                bail!("refusing to overwrite the input file");
            }
            if output.exists() && fs::canonicalize(&input).ok() == fs::canonicalize(&output).ok() {
                bail!("refusing to overwrite the input file through an alias");
            }
            if output.exists() {
                bail!("refusing to overwrite existing output {}", output.display());
            }
            let data = read_file(&input)?;
            let pe = PeImage::parse(&data).with_context(|| {
                format!(
                    "{} is not a supported, structurally parseable PE",
                    input.display()
                )
            })?;
            let detected = detect_packer(&pe);
            println!(
                "[packer] detected {} (confidence {})",
                detected.kind.label(),
                detected.confidence
            );
            for statement in &detected.evidence {
                println!("  {statement}");
            }
            // Bounded, contained dynamic unpack-to-OEP. OBSERVED artifact; real
            // packer samples are UNVALIDATED offline.
            match generic_unpack::route_generic_unpack(&pe, generic_unpack::PACKER_UNPACK_MAX_STEPS)
            {
                generic_unpack::UnpackOutcome::NoPacker => {
                    println!("[packer] no easy-packer signature detected; nothing to route");
                }
                generic_unpack::UnpackOutcome::Unsupported { kind, confidence } => {
                    println!(
                        "[packer] detected {} (confidence {confidence}); generic unpack is experimental/unsupported — refusing to fabricate output",
                        kind.label()
                    );
                }
                generic_unpack::UnpackOutcome::UnpackedToOep {
                    kind,
                    oep,
                    steps,
                    pe_bytes,
                } => {
                    fs::write(&output, &pe_bytes)
                        .with_context(|| format!("failed to write {}", output.display()))?;
                    let disk = read_file(&output)?;
                    PeImage::parse(&disk).with_context(|| {
                        format!("rebuilt output {} failed disk reparse", output.display())
                    })?;
                    println!(
                        "[packer] detected {}; reached OEP {oep:#X} in {steps} steps (bound {})",
                        kind.label(),
                        generic_unpack::PACKER_UNPACK_MAX_STEPS
                    );
                    println!(
                        "[packer] wrote {} bytes to {} — OBSERVED artifact from one contained run; UNVALIDATED on real samples offline",
                        pe_bytes.len(),
                        output.display()
                    );
                    println!("[verify] rebuilt output reparsed successfully from disk");
                }
                generic_unpack::UnpackOutcome::OepNotReached { kind, steps, stop } => {
                    bail!(
                        "detected {}; unpack did not reach OEP within bound ({steps} steps, stop={stop:?})",
                        kind.label()
                    );
                }
                generic_unpack::UnpackOutcome::NotStarted { kind, reason } => {
                    bail!(
                        "detected {}; contained detonation could not start: {reason}",
                        kind.label()
                    );
                }
                generic_unpack::UnpackOutcome::RebuildFailed { kind, reason } => {
                    bail!(
                        "detected {}; reached OEP but PE rebuild failed: {reason}",
                        kind.label()
                    );
                }
            }
        }
        Command::VmList {
            input,
            json,
            no_scan,
        } => {
            let data = read_file(&input)?;
            let pe = PeImage::parse(&data).with_context(|| {
                format!(
                    "{} is not a supported, structurally parseable PE",
                    input.display()
                )
            })?;
            let report = discover_vm_entries(
                &pe,
                VmDiscoveryLimits {
                    scan_executable_stubs: !no_scan,
                    ..VmDiscoveryLimits::default()
                },
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_vm_discovery(&report);
            }
        }
        Command::ProfileDevirt { input, count, limit, rva } => {
            let data = read_file(&input)?;
            let rvas: Vec<u32> = if rva.is_empty() {
                let pe = PeImage::parse(&data)
                    .with_context(|| format!("{} is not a parseable PE", input.display()))?;
                let report = discover_vm_entries(&pe, VmDiscoveryLimits::default())?;
                report.entries.iter().map(|e| e.rva.0).take(count).collect()
            } else {
                rva.into_iter().take(count).collect()
            };
            if rvas.is_empty() {
                anyhow::bail!("no VM entries discovered to profile");
            }
            // Phase timing on; the engine recurses deeply so run on a big stack.
            devirt_cmd::set_phase_profiling(true);
            let n = rvas.len();
            let handle = std::thread::Builder::new()
                .stack_size(1 << 30)
                .spawn(move || {
                    let pe = PeImage::parse(&data).expect("PE parse");
                    devirt_cmd::reset_phase_totals();
                    decoded_splice::reset_decode_stats();
                    vmpx_vm::reset_handler_recover_stats();
                    vmpx_vmlift::reset_nested_resolve_stats();
                    // kind: 0 = fold recovered, 1 = translate-fallback recovered, 2 = failed.
                    let mut per: Vec<(u32, u128, u8)> = Vec::new();
                    // Fingerprint of each recovered function's compiled bytes, at a
                    // fixed VA so two runs are comparable.
                    let mut fp: Vec<(u32, Option<(usize, u64)>)> = Vec::new();
                    let fp_of = |func: &vmpx_recompile::Function| {
                        devirt_cmd::compile_one(func, 0x1_4000_0000).ok().map(|bytes| {
                            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
                            for b in &bytes {
                                hash ^= u64::from(*b);
                                hash = hash.wrapping_mul(0x100_0000_01b3);
                            }
                            (bytes.len(), hash)
                        })
                    };
                    for &r in &rvas {
                        let w = std::time::Instant::now();
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            devirt_cmd::build_one_function(&pe, r, limit)
                        }));
                        let (kind, h) = if let Ok(Ok(func)) = &res {
                            (0u8, fp_of(func))
                        } else {
                            // Mirror auto's run_one: fold failed -> try translate lane.
                            let t = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                devirt_cmd::translate_one_function(&pe, r, limit)
                            }));
                            match &t {
                                Ok(Ok(func)) => (1u8, fp_of(func)),
                                _ => (2u8, None),
                            }
                        };
                        fp.push((r, h));
                        per.push((r, w.elapsed().as_millis(), kind));
                    }
                    if std::env::var_os("VMPX_PROFILE_FINGERPRINT").is_some() {
                        for (r, h) in &fp {
                            match h {
                                Some((len, hash)) => eprintln!("[fp] {r:#010x} len={len} hash={hash:016x}"),
                                None => eprintln!("[fp] {r:#010x} <compile failed>"),
                            }
                        }
                    }
                    (
                        per,
                        devirt_cmd::take_phase_totals(),
                        decoded_splice::decode_stats(),
                        vmpx_vm::handler_recover_stats(),
                    )
                })
                .context("spawn profile thread")?;
            let (mut per, (decode, roll, fold, build), (stream_ns, cfg_ns), (hrec_ns, hrec_n, cfg_miss)) =
                handle.join().map_err(|_| anyhow::anyhow!("profile thread panicked"))?;
            let folded = per.iter().filter(|(_, _, k)| *k == 0).count();
            let translated = per.iter().filter(|(_, _, k)| *k == 1).count();
            let failed = per.iter().filter(|(_, _, k)| *k == 2).count();
            let sum = decode + roll + fold + build;
            let pc = |x: u128| if sum == 0 { 0.0 } else { x as f64 * 100.0 / sum as f64 };
            let s = |x: u128| x as f64 / 1e9;
            println!(
                "profiled {n} function(s): {} recovered ({folded} fold + {translated} translate), {failed} failed",
                folded + translated
            );
            println!(
                "phase totals  decode {:.1}s ({:.0}%)   roll {:.1}s ({:.0}%)   fold {:.1}s ({:.0}%)   build {:.1}s ({:.0}%)   sum {:.1}s",
                s(decode), pc(decode), s(roll), pc(roll), s(fold), pc(fold), s(build), pc(build), s(sum)
            );
            println!(
                "  decode split: entry-stream {:.1}s ({:.0}%)   vm-cfg {:.1}s ({:.0}%)",
                s(stream_ns), pc(stream_ns), s(cfg_ns), pc(cfg_ns)
            );
            println!(
                "  handler recovery: {:.1}s ({:.0}% of total) over {hrec_n} recoveries, {cfg_miss} config-forced",
                s(hrec_ns), pc(hrec_ns)
            );
            per.sort_by_key(|&(_, ms, _)| std::cmp::Reverse(ms));
            println!("slowest functions:");
            for (r, ms, k) in per.iter().take(12) {
                let label = match k {
                    0 => "fold",
                    1 => "translate",
                    _ => "FAIL",
                };
                println!("  {r:#010x}  {ms:>7} ms  {label}");
            }
        }
        Command::Imports { input, json } => {
            let data = read_file(&input)?;
            let pe = PeImage::parse(&data).with_context(|| {
                format!(
                    "{} is not a supported, structurally parseable PE",
                    input.display()
                )
            })?;
            let pe_report = pe.report();
            let report = analyze_imports(&pe, &pe_report)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "[imports] {} modules, {} symbols ({} named, {} ordinal)",
                    report.modules, report.symbols, report.named_symbols, report.ordinal_symbols
                );
                println!(
                    "[imports] {} duplicate identity groups; {} IAT slots have direct native references",
                    report.duplicate_symbol_groups, report.slots_with_direct_native_references
                );
                println!(
                    "[imports] analyzed {} function ranges / {:#X} modeled bytes; file-backed executable sections total {:#X} bytes",
                    report.analyzed_function_ranges,
                    report.analyzed_function_bytes,
                    report.executable_file_backed_bytes
                );
                println!(
                    "[imports] exception-range recovery attempted {} independent candidate decodes (truncated={})",
                    report.function_resync_candidate_decodes,
                    report.function_resync_resource_limited
                );
                println!(
                    "[imports] remaining-executable fallback attempted {} independent candidate decodes (truncated={})",
                    report.resync_candidate_decodes, report.resync_resource_limited
                );
                for reference in &report.direct_native_references {
                    let identity = match (&reference.module, &reference.symbol, reference.ordinal) {
                        (Some(module), Some(symbol), _) => format!("{module}!{symbol}"),
                        (Some(module), None, Some(ordinal)) => {
                            format!("{module}!ordinal_{ordinal}")
                        }
                        _ => "unmapped_iat_slot".to_owned(),
                    };
                    println!(
                        "  {} -> {} ({identity}; {})",
                        reference.reference.instruction_rva,
                        reference.reference.target_rva,
                        reference.discovery
                    );
                }
                let stubs = &report.import_stubs;
                println!(
                    "[imports] stub sites: {} examined, {} stubs, {} resolved to a named import, {} unresolved",
                    stubs.sites_examined,
                    stubs.stubs_examined,
                    stubs.resolved.len(),
                    stubs.unresolved.len()
                );
                for site in &stubs.resolved {
                    let symbol = site
                        .symbol
                        .clone()
                        .unwrap_or_else(|| format!("ordinal_{}", site.ordinal.unwrap_or_default()));
                    println!(
                        "  {} -> {}!{symbol} (stub {}, {:?}{}, bump {})",
                        site.site,
                        site.module,
                        site.stub,
                        site.shape,
                        if site.tail_call { ", tail" } else { "" },
                        site.return_bump
                    );
                }
                for site in &stubs.unresolved {
                    println!(
                        "  {} unresolved (stub {}): {}",
                        site.site, site.stub, site.reason
                    );
                }
                for warning in &report.warnings {
                    println!("[imports] warning: {warning}");
                }
            }
        }
        Command::Oep { input, json } => {
            let data = read_file(&input)?;
            let pe = PeImage::parse(&data).with_context(|| {
                format!(
                    "{} is not a supported, structurally parseable PE",
                    input.display()
                )
            })?;
            let report = analyze_oep(&pe)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "[oep] header entry {} assessment={} confidence={}",
                    report.header_entry,
                    report.header_entry_assessment,
                    report
                        .header_entry_vm_confidence
                        .map_or_else(|| "unknown".to_owned(), |value| value.to_string())
                );
                println!(
                    "[oep] recovered native module entry: {}",
                    report
                        .recovered_entry
                        .map_or_else(|| "unresolved".to_owned(), |value| value.to_string())
                );
                for item in &report.evidence {
                    println!("  {item}");
                }
                for warning in &report.warnings {
                    println!("[oep] warning: {warning}");
                }
            }
        }
        Command::Strip {
            input,
            output,
            remove,
            drop_directory,
            rebuild_exports,
            rebuild_exceptions,
            rebuild_imports,
            rebuild_tls,
            accept_unverified_iat,
            rebuild_directories,
        } => {
            strip_wiring::run_strip(
                &input,
                &output,
                &remove,
                &drop_directory,
                rebuild_exports,
                rebuild_exceptions,
                rebuild_imports,
                rebuild_tls,
                accept_unverified_iat,
                rebuild_directories,
            )?;
        }
    }
    Ok(())
}
