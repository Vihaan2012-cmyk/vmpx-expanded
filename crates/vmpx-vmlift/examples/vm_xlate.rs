//! Benchmark harness: run the library's pure VM->x86 translator
//! (`vmpx_vmlift::translate_vm_cfg`) over real systems.xpl VM functions and
//! report coverage. All translation logic lives in the library; this only
//! recovers CFGs (in parallel), calls the translator, and tallies results.
//!
//! usage: vm_xlate <mapped_image> [sample]
//! env:  VX_WALL=<secs> VX_THREADS=<n> VX_RVA=<hex>

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vmpx_pe::PeImage;
use vmpx_vm::{
    EntryProfileRecoveryLimits, SymbolicExecutionLimits, VmCfgLimits, VmDiscoveryLimits,
    VmEntryCandidate, discover_vm_entries, recover_vm_cfg,
};
use vmpx_vmlift::{TranslateError, translate_vm_cfg};

enum Outcome {
    Error { rva: u32, reason: String },
    Incomplete { rva: u32, limit: String, nstalls: usize, stalls: String },
    Complete { rva: u32, blocks: usize, result: Result<(usize, usize), String>, sems: Vec<(String, usize)> },
}

impl Outcome {
    fn rva(&self) -> u32 {
        match self {
            Outcome::Error { rva, .. } | Outcome::Incomplete { rva, .. } | Outcome::Complete { rva, .. } => *rva,
        }
    }

    /// Short one-line tag for live progress.
    fn tag(&self) -> String {
        match self {
            Outcome::Error { rva, reason } => format!("{rva:#x} cfg-error: {reason}"),
            Outcome::Incomplete { rva, limit, stalls, .. } => {
                format!("{rva:#x} incomplete ({limit}) :: {}", stalls.chars().take(120).collect::<String>())
            }
            Outcome::Complete { rva, blocks, result: Ok((_, bytes)), .. } => {
                format!("{rva:#x} TRANSLATED {blocks} blk -> {bytes} B")
            }
            Outcome::Complete { rva, result: Err(reason), .. } => format!("{rva:#x} refused: {reason}"),
        }
    }
}

fn process_entry(pe: &PeImage, entry: &VmEntryCandidate, limits: &VmCfgLimits) -> Outcome {
    let rva = entry.rva.0;
    let cfg = match recover_vm_cfg(pe, entry, limits.clone()) {
        Ok(cfg) => cfg,
        Err(error) => return Outcome::Error { rva, reason: error.to_string() },
    };
    // Complete-translation mode accepts a CFG that closed with no stall and no
    // resource limit even when no block is a proven VM exit: such a function
    // leaves the VM purely through faithful indirect/computed transfers (0-edge
    // branches the translator lowers to indirect dispatch + return). The sound
    // path still requires a proven VM-exit block.
    let complete = if limits.indirect_on_unresolved {
        cfg.is_complete()
    } else {
        cfg.all_paths_reach_vm_exit()
    };
    if !complete {
        let stalls = cfg
            .stalls
            .iter()
            .take(3)
            .map(|s| s.reason.chars().take(90).collect::<String>())
            .collect::<Vec<_>>()
            .join(" | ");
        return Outcome::Incomplete {
            rva,
            limit: format!("{:?}", cfg.limit_hit),
            nstalls: cfg.stalls.len(),
            stalls,
        };
    }
    let mut sems: BTreeMap<String, usize> = BTreeMap::new();
    for block in cfg.blocks.values() {
        for instruction in &block.instructions {
            *sems.entry(format!("{:?}", instruction.semantic)).or_default() += 1;
        }
    }
    let result = translate_vm_cfg(&cfg)
        .map_err(|e| match e {
            TranslateError::Unsupported(s) => format!("unsupported semantic {s:?}"),
            TranslateError::UnsupportedCfg(r) => format!("cfg: {r}"),
            other => format!("translate: {other:?}"),
        })
        .and_then(|function| {
            vmpx_recompile::compile(&function, vmpx_recompile::CodeAddress(0x1000))
                .map(|compiled| (function.operations.len(), compiled.bytes.len()))
                .map_err(|e| format!("encode: {e:?}"))
        });
    Outcome::Complete { rva, blocks: cfg.blocks.len(), result, sems: sems.into_iter().collect() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: vm_xlate <mapped_image> [sample]");
        std::process::exit(2);
    }
    let sample: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    let bytes = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&bytes).expect("parse PE");

    let discovery = discover_vm_entries(&pe, VmDiscoveryLimits::default()).expect("discover");
    eprintln!("discovered {} VM entries", discovery.entries.len());

    // Fallback handler recovery: when static codec recovery cannot spec a
    // handler, recover its codec symbolically (the `--symex` path). Slower per
    // entry, but the global budget bounds the whole run regardless.
    vmpx_vm::set_symbolic_decode(true);
    vmpx_vm::set_multi_stage_codec(true);

    // Per-entry wall CAP (default 60s); the whole run is bounded by VX_BUDGET.
    let wall_secs: u64 = std::env::var("VX_WALL").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    // Global budget for the entire program (default 200s). Workers stop pulling
    // new entries once it elapses, and the last entry's wall shrinks to whatever
    // remains, so the program never overruns this.
    let budget_secs: u64 = std::env::var("VX_BUDGET").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
    let only: Option<u32> = std::env::var("VX_RVA")
        .ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    let base = VmCfgLimits::default();
    let mut limits = VmCfgLimits {
        max_wall_time: Some(std::time::Duration::from_secs(wall_secs)),
        follow_cross_vm_section: true,
        // Static CFG convergence: close loops/joins on (VIP,key) instead of
        // symbolic widening. The translator re-derives data itself, so it only
        // needs the control flow -- and this is what makes the non-convergent
        // entries terminate fast.
        cfg_converge: true,
        // Complete translation: keep unresolved-branch blocks (emit them as
        // faithful indirect dispatches) instead of stalling the function.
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
    // NOTE: raising the symbolic budgets (dispatch-proof states, visits) does NOT
    // help the slow entries -- they are non-convergent (the widening never
    // settles), so bigger budgets only explore longer and still fail closed.
    // Modest defaults + a low wall is both faster and no worse on coverage; the
    // real lever for those entries is engine convergence, not budget. Opt in with
    // VX_BUDGET_MUL for experiments only.
    if let Some(m) = std::env::var("VX_BUDGET_MUL").ok().and_then(|s| s.parse::<usize>().ok()) {
        limits.entry.dispatch_proof.max_states = limits.entry.dispatch_proof.max_states.saturating_mul(m);
        limits.max_visits = limits.max_visits.saturating_mul(m);
    }
    let selected: Vec<&VmEntryCandidate> = discovery
        .entries
        .iter()
        .filter(|e| only.is_none_or(|rva| e.rva.0 == rva))
        .take(if only.is_some() { 1 } else { sample })
        .collect();

    let threads = std::env::var("VX_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(16usize)
        .clamp(1, selected.len().max(1));
    let start = Instant::now();
    let deadline = start + Duration::from_secs(budget_secs);
    let cap = Duration::from_secs(wall_secs);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let total = selected.len();
    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (pe, limits, selected, next, done) = (&pe, &limits, &selected, &next, &done);
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let now = Instant::now();
                        // Global budget: stop pulling once it elapses.
                        let Some(remaining) = deadline.checked_duration_since(now) else { break };
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(entry) = selected.get(i) else { break };
                        // This entry's wall is the per-entry cap, clamped to what
                        // remains of the global budget, so the run never overruns.
                        let mut l = limits.clone();
                        l.max_wall_time = Some(remaining.min(cap));
                        let outcome = process_entry(pe, entry, &l);
                        // Live progress: one line per finished entry.
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        eprintln!("[{d}/{total} {}s] {}", start.elapsed().as_secs(), outcome.tag());
                        local.push(outcome);
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let elapsed = start.elapsed().as_secs();
    outcomes.sort_by_key(Outcome::rva);

    let mut complete = 0usize;
    let mut translated = 0usize;
    let mut refusals: BTreeMap<String, usize> = BTreeMap::new();
    let mut sem_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut first_ok: Option<(u32, usize)> = None;
    for outcome in &outcomes {
        match outcome {
            Outcome::Error { .. } => *refusals.entry("cfg recovery errored".to_owned()).or_default() += 1,
            Outcome::Incomplete { .. } => {
                *refusals.entry("cfg incomplete".to_owned()).or_default() += 1;
            }
            Outcome::Complete { rva, result, sems, .. } => {
                complete += 1;
                for (s, n) in sems {
                    *sem_hist.entry(s.clone()).or_default() += n;
                }
                match result {
                    Ok((_, len)) => {
                        translated += 1;
                        first_ok.get_or_insert((*rva, *len));
                    }
                    Err(reason) => *refusals.entry(reason.clone()).or_default() += 1,
                }
            }
        }
    }

    println!("sampled              : {}", selected.len());
    println!("threads              : {threads}");
    println!("elapsed / budget     : {elapsed}s / {budget_secs}s");
    println!("CFG-complete         : {complete}");
    println!("translated to x86    : {translated}");
    if let Some((rva, len)) = first_ok {
        println!("first full translate : rva {rva:#x} -> {len} bytes of x86");
    }
    println!("--- refusals (why not translated) ---");
    for (reason, count) in &refusals {
        println!("  {count:>4}  {reason}");
    }
    println!("--- semantic histogram over complete functions ---");
    let mut hist: Vec<(&String, &usize)> = sem_hist.iter().collect();
    hist.sort_by(|a, b| b.1.cmp(a.1));
    for (semantic, count) in hist.iter().take(40) {
        println!("  {count:>6}  {semantic}");
    }
}
