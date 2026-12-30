//! Lifts a VM entry from its decoded handler stream to native bytes, for
//! splicing into the experimental image. Any failure leaves the stub alone.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use vmpx_pe::{PeImage, Rva, Va};
use vmpx_recompile::CodeAddress;
use vmpx_vm::{
    BlockExit, CfgEdgeKind, EntryProfileRecoveryLimits, Expr, NativeCallImportResolution,
    NativeCallMemoryDecision, NativeFrameSource, ObservedImage, ObservedRun, ReadOnlyImage,
    SymbolicExecutionLimits, SymbolicMemorySource, SymbolicVmExecutionReport,
    SymbolicVmInitialState, VmCfg, VmCfgLimits, VmDiscoveryLimits, VmHandlerSemantic,
    analyze_vm_entry_at, execute_symbolic_linear_block_with_initial_state,
    execute_symbolic_native_call_boundary_with_initial_state, recover_entry_stream,
    recover_vm_cfg_with_observed, symbolic_pointer_offset,
};
use vmpx_vmlift::{
    DecodedCfgInput, DecodedLinearInput, frame_initial_state, lift_decoded_cfg,
    lift_decoded_linear, recover_entry_frame,
};

const MAX_WALK_BLOCKS: usize = 256;

#[derive(Debug)]
pub(crate) struct SplicedBody {
    pub bytes: Vec<u8>,
    pub kind: &'static str,
    /// `module!symbol` of each native call proven to reach exactly one import.
    pub imports: BTreeSet<String>,
}

/// `module!symbol` (or `module!#ordinal`) for a uniquely resolved import only.
fn import_label(resolution: &NativeCallImportResolution) -> Option<String> {
    let NativeCallImportResolution::Unique { import, .. } = resolution else {
        return None;
    };
    let symbol = match (&import.name, import.ordinal) {
        (Some(name), _) => name.clone(),
        (None, Some(ordinal)) => format!("#{ordinal}"),
        (None, None) => return None,
    };
    Some(format!("{}!{symbol}", import.module))
}

/// State after a call that cannot reach the VM stack: the call's own cells
/// replace what they cover, other VM-stack and context cells survive.
fn restore_vm_state(
    pre: &SymbolicVmInitialState,
    call: &SymbolicVmExecutionReport,
) -> SymbolicVmInitialState {
    let cells: BTreeMap<String, (Expr, Expr)> = pre
        .memory_values
        .iter()
        .filter(|(address, _)| symbolic_pointer_offset(address, "vsp_initial").is_some())
        .chain(call.memory_values.iter())
        .map(|cell| (format!("{:?}", cell.0), cell.clone()))
        .collect();
    let mut post = call.continuation_state();
    post.memory_values = cells.into_values().collect();
    post.context_values = pre.context_values.clone();
    post
}

/// Imports reached by the CFG's native calls, walking block by block from the
/// entry with the lifter's own state propagation. A call that is not proven to
/// hit one import, or whose block cannot be executed, contributes nothing.
fn resolved_imports(
    cfg: &VmCfg,
    frame: &[NativeFrameSource],
    top_offset: u64,
    memory: &dyn SymbolicMemorySource,
    limits: SymbolicExecutionLimits,
) -> BTreeSet<String> {
    let calls = cfg.native_calls();
    let mut found = BTreeSet::new();
    let mut budget = MAX_WALK_BLOCKS;
    let mut work: Vec<(Va, SymbolicVmInitialState, Vec<Va>)> = vec![(
        cfg.entry,
        frame_initial_state(frame, top_offset).0,
        Vec::new(),
    )];
    while let Some((mut key, mut state, mut trail)) = work.pop() {
        loop {
            if budget == 0 || trail.contains(&key) {
                break;
            }
            budget -= 1;
            trail.push(key);
            let Some(block) = cfg.blocks.get(&key) else {
                break;
            };
            let boundary = match block.exit {
                BlockExit::Branch => Some(VmHandlerSemantic::UnconditionalBranch),
                BlockExit::NativeCall => None,
                BlockExit::VmExit | BlockExit::Stalled => break,
            };
            let Ok(report) = execute_symbolic_linear_block_with_initial_state(
                &block.instructions,
                boundary,
                limits,
                &state,
                Some(memory),
            ) else {
                break;
            };
            let next = report.continuation_state();
            if block.exit == BlockExit::Branch {
                let mut targets = cfg.edges.iter().filter(|edge| {
                    edge.from == key
                        && matches!(edge.kind, CfgEdgeKind::Branch | CfgEdgeKind::GuardedBranch)
                });
                let Some(first) = targets.next() else { break };
                work.extend(targets.map(|edge| (edge.to, next.clone(), trail.clone())));
                key = first.to;
                state = next;
                continue;
            }
            let Some(outcome) = calls.get(&key) else {
                break;
            };
            let vip = block
                .instructions
                .last()
                .map_or(block.start.vip, |last| last.state_after.vip);
            let Ok(call) = execute_symbolic_native_call_boundary_with_initial_state(
                vip,
                outcome,
                limits,
                &next,
                Some(memory),
            ) else {
                break;
            };
            found.extend(
                call.native_calls
                    .iter()
                    .filter_map(|c| import_label(c.import_resolution.as_ref()?)),
            );
            let mut returns = cfg
                .edges
                .iter()
                .filter(|edge| edge.from == key && edge.kind == CfgEdgeKind::NativeCallReturn);
            let (Some(edge), None) = (returns.next(), returns.next()) else {
                break;
            };
            state = match call.native_calls.first().map(|c| &c.applied_effect.memory) {
                Some(NativeCallMemoryDecision::HavocTracked { .. }) => {
                    restore_vm_state(&next, &call)
                }
                _ => call.continuation_state(),
            };
            key = edge.to;
        }
    }
    found
}

/// Lifts the VM entry at `rva` to a callee-style native body placed at `address`.
///
/// `observed` is the EXPERIMENTAL observed-runtime seed (from a detonation):
/// concrete globals let recovery resolve provably-null image reads, and observed
/// recursion depths let a VSP-changing recursion with a proven constant delta
/// lift as a bounded unroll. Pass `None` for the sound path, which then recovers
/// exactly as before.
pub(crate) fn lift_entry(
    pe: &PeImage<'_>,
    rva: Rva,
    address: u64,
    observed: Option<&ObservedRun>,
) -> Result<SplicedBody, String> {
    let candidate = analyze_vm_entry_at(pe, rva, VmDiscoveryLimits::default())
        .ok_or_else(|| "no VM entry stub at this RVA".to_owned())?;
    let entry_limits = EntryProfileRecoveryLimits {
        instruction_limit: 100_000,
        ..EntryProfileRecoveryLimits::default()
    };
    let _stream_t = std::time::Instant::now();
    let stream = recover_entry_stream(pe, &candidate, entry_limits)
        .map_err(|error| format!("stream recovery failed: {error}"))?;
    DECODE_STATS.with(|c| {
        let (s, g) = c.get();
        c.set((s + _stream_t.elapsed().as_nanos(), g));
    });
    let (frame, top_offset) = recover_entry_frame(
        pe,
        candidate.rva,
        stream.profile.effect_roles.vsp,
        entry_limits.trace,
    )
    .map_err(|error| format!("entry frame not recovered: {error}"))?;
    let decode = &stream.decode.decode;
    let address = CodeAddress(address);
    // The symbolic memory source is the sound read-only image overlaid with the
    // observed memory seed (empty on the sound path, so the overlay is then
    // identical to a bare read-only image). `seeded` is flipped if an observed
    // value is ever consumed, but the labeling the recovery surfaces lives on the
    // CFG's `VmCfgAssumption::ObservedGlobal`. The observed loop depths and
    // observed branch targets ride along in the same run (threaded into
    // `recover_vm_cfg_with_observed` below) and feed the bounded-recursion unroll
    // and the observed-branch-target bridge respectively.
    let observed = observed.cloned().unwrap_or_default();
    let seeded = Cell::new(false);
    let overlay = ObservedImage::new(ReadOnlyImage(pe), &observed.memory, &seeded);
    let image = &overlay;

    let linear_error = match stream
        .decode
        .handler_recoveries
        .get(&decode.final_state.handler)
        .and_then(|recovery| recovery.vm_exit.as_ref())
    {
        Some(exit) => {
            let input = DecodedLinearInput {
                instructions: &decode.instructions,
                frame: &frame,
                top_offset,
                exit,
                memory: Some(image),
                limits: SymbolicExecutionLimits::default(),
            };
            match lift_decoded_linear(&input, address) {
                Ok(lifted) => {
                    return Ok(SplicedBody {
                        bytes: lifted.replacement.compiled.bytes,
                        kind: "linear",
                        imports: BTreeSet::new(),
                    });
                }
                Err(error) => error.to_string(),
            }
        }
        None => "stream does not end at a recovered VM-exit handler".to_owned(),
    };

    // Parity with `report`, taken from its own definition rather than a copy:
    // the cross-section follow was already shared this way, but every other
    // env-scaled cap was not, so raising one moved N1 and left this building a
    // different graph.
    let limits = VmCfgLimits {
        entry: entry_limits,
        ..crate::report_cmd::cfg_limits(
            entry_limits.instruction_limit,
            std::env::var_os("VMPX_DECOMPILE_SERVE_RO").is_some()
                || crate::auto_cmd::auto_settings(),
            false,
        )
    };
    let cfg = recover_vm_cfg_with_observed(pe, &candidate, limits, &observed)
        .map_err(|error| format!("linear: {linear_error}; cfg recovery failed: {error}"))?;
    if !cfg
        .blocks
        .values()
        .any(|block| block.exit == BlockExit::VmExit)
    {
        return Err(format!("linear: {linear_error}; cfg has no VM-exit block"));
    }
    let exits: BTreeMap<_, _> = stream
        .decode
        .handler_recoveries
        .iter()
        .filter_map(|(handler, recovery)| Some((*handler, recovery.vm_exit.clone()?)))
        .collect();
    let calls = cfg.native_calls();
    let input = DecodedCfgInput {
        cfg: &cfg,
        frame: &frame,
        top_offset,
        image_base: pe.optional.image_base.0,
        exits: &exits,
        native_calls: &calls,
        memory: Some(image),
        limits: SymbolicExecutionLimits::default(),
        target_limits: limits,
        max_expanded_blocks: 256,
    };
    let lifted = lift_decoded_cfg(&input, address)
        .map_err(|error| format!("linear: {linear_error}; cfg: {error}"))?;
    let imports = if lifted.native_calls > 0 {
        resolved_imports(
            &cfg,
            &frame,
            top_offset,
            image,
            SymbolicExecutionLimits::default(),
        )
    } else {
        BTreeSet::new()
    };
    Ok(SplicedBody {
        bytes: lifted.replacement.compiled.bytes,
        kind: "cfg",
        imports,
    })
}

/// Recovers `rva`'s CFG and lifts it through the CFG lifter only, returning the
/// lifted function (replacement IR plus the recovered decision tree) rather
/// than just its bytes. Used by the equivalence gate.
pub(crate) fn lift_entry_cfg(
    pe: &PeImage<'_>,
    rva: Rva,
    instruction_limit: usize,
) -> Result<vmpx_vmlift::LiftedCfgFunction, String> {
    with_entry_input(pe, rva, instruction_limit, |input| {
        lift_decoded_cfg(input, CodeAddress(0x1_8000_0000)).map_err(|error| error.to_string())
    })?
}

/// Recovers `rva`'s CFG and executes its single input-independent path (a
/// counted loop is unrolled), for the ground-truth differential.
pub(crate) fn unroll_entry_cfg(
    pe: &PeImage<'_>,
    rva: Rva,
    instruction_limit: usize,
    max_blocks: usize,
    max_paths: usize,
) -> Result<vmpx_vmlift::UnrolledFunction, String> {
    with_entry_input(pe, rva, instruction_limit, |input| {
        let resolver = vmpx_vmlift::PeNestedEntries {
            pe,
            limits: vmpx_vm::EntryProfileRecoveryLimits {
                instruction_limit,
                ..vmpx_vm::EntryProfileRecoveryLimits::default()
            },
        };
        vmpx_vmlift::unroll_decoded_cfg_with_nested(input, Some(&resolver), max_blocks, max_paths)
    })?
}

thread_local! {
    /// Seed for the next entry analyzed when its stub pushes a register, not an
    /// immediate (set by the native-chain follower from the proven exit state).
    static SEED_OVERRIDE: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Runs `f` with `seed` as the seed of a register-pushing entry stub.
pub(crate) fn with_seed_override<R>(seed: Option<u64>, f: impl FnOnce() -> R) -> R {
    let previous = SEED_OVERRIDE.replace(seed);
    let result = f();
    SEED_OVERRIDE.set(previous);
    result
}

/// Persistently set the seed override for this thread (used by `decompile
/// --dynamic`: the concrete VIP captured from the contained emulator seeds a
/// register-pushing VM entry whose VIP static analysis cannot resolve — exactly
/// the "VIP in rdi only known after VM_ENTER" case). `None` clears it.
pub(crate) fn set_seed_override(seed: Option<u64>) {
    SEED_OVERRIDE.set(seed);
}

thread_local! {
    /// Per-entry wall-clock budget (seconds) override for this thread, taking
    /// precedence over `VMPX_WALL_SECS` and the tight decompile default. `auto`
    /// sets it for a *payload* export (the user's own virtualized function, which
    /// needs far more budget than a small integrity guard) and clears it after.
    static WALL_SECS_OVERRIDE: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Runs `f` with `secs` as this thread's per-entry wall budget. `None` → default.
pub(crate) fn with_wall_secs_override<R>(secs: Option<u64>, f: impl FnOnce() -> R) -> R {
    let previous = WALL_SECS_OVERRIDE.replace(secs);
    let result = f();
    WALL_SECS_OVERRIDE.set(previous);
    result
}

thread_local! {
    /// (entry-stream recovery, VM CFG recovery) nanoseconds, for engine profiling.
    static DECODE_STATS: Cell<(u128, u128)> = const { Cell::new((0, 0)) };
}

/// (stream, cfg) nanoseconds accumulated in `with_entry_input` on this thread.
pub(crate) fn decode_stats() -> (u128, u128) {
    DECODE_STATS.with(Cell::get)
}

pub(crate) fn reset_decode_stats() {
    DECODE_STATS.with(|c| c.set((0, 0)));
}

pub(crate) fn with_entry_input<R>(
    pe: &PeImage<'_>,
    rva: Rva,
    instruction_limit: usize,
    f: impl FnOnce(&DecodedCfgInput<'_>) -> R,
) -> Result<R, String> {
    let mut candidate = analyze_vm_entry_at(pe, rva, VmDiscoveryLimits::default())
        .ok_or_else(|| "no VM entry stub at this RVA".to_owned())?;
    if candidate.seed.is_none() {
        candidate.seed = SEED_OVERRIDE.get();
    }
    // Per-guard wall cap. A guard the recovery can't close in this budget is
    // abandoned (left as a neutralized residual) rather than grinding one
    // thread for minutes on a 13-phi generalization. VMPX_WALL_SECS overrides;
    // the decompile default is far tighter than the report path's 400s net,
    // because here a timeout costs one residual, not a measured-coverage delta.
    // Covers BOTH entry-stream recovery (via symbolic.deadline below) and the
    // CFG walk (via max_wall_time below, which recover_vm_cfg folds into its own
    // symbolic deadline).
    let wall_secs = WALL_SECS_OVERRIDE
        .with(Cell::get)
        .or_else(|| {
            std::env::var("VMPX_WALL_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|s| *s >= 1)
        })
        .unwrap_or(20);
    let deadline = std::time::Instant::now()
        .checked_add(std::time::Duration::from_secs(wall_secs));
    let entry_limits = EntryProfileRecoveryLimits {
        instruction_limit,
        // Parity with `report --serve-ro`, which is the mode the lift census is
        // measured against: without it an entry counted CFG-complete there is
        // refused here as "the CFG is incomplete" purely because the image reads
        // it needs are withheld. Labeled exactly as `report` labels it — the CFG
        // carries `AssumesImageProtectionStable` — so this widens what can be
        // decompiled, never what is claimed proven.
        symbolic: vmpx_vm::SymbolicExecutionLimits {
            serve_read_only_when_suppressed: (std::env::var_os("VMPX_DECOMPILE_SERVE_RO")
                .is_some()
                || crate::auto_cmd::auto_settings()),
            deadline,
            ..vmpx_vm::SymbolicExecutionLimits::default()
        },
        ..EntryProfileRecoveryLimits::default()
    };
    let _stream_t = std::time::Instant::now();
    let stream = recover_entry_stream(pe, &candidate, entry_limits)
        .map_err(|error| format!("stream recovery failed: {error}"))?;
    DECODE_STATS.with(|c| {
        let (s, g) = c.get();
        c.set((s + _stream_t.elapsed().as_nanos(), g));
    });
    let (frame, top_offset) = recover_entry_frame(
        pe,
        candidate.rva,
        stream.profile.effect_roles.vsp,
        entry_limits.trace,
    )
    .map_err(|error| format!("entry frame not recovered: {error}"))?;
    // Parity with `report`, taken from its own definition rather than a copy:
    // the cross-section follow was already shared this way, but every other
    // env-scaled cap was not, so raising one moved N1 and left this building a
    // different graph.
    let limits = VmCfgLimits {
        entry: entry_limits,
        // The decompile path's own tight default, not cfg_limits' 400s report net.
        max_wall_time: Some(std::time::Duration::from_secs(wall_secs)),
        // CFG-only loop convergence: close a loop re-entry at the same (VIP,key)
        // immediately instead of widening the symbolic state to a fixpoint -- the
        // single most expensive part of the walk. Verified byte-identical recovered
        // output vs the widening path over the systems.xpl corpus (profile-devirt
        // --fingerprint A/B), for a ~2.7x speedup. Opt out with VMPX_NO_CFG_CONVERGE
        // if a target ever regresses.
        cfg_converge: std::env::var_os("VMPX_NO_CFG_CONVERGE").is_none(),
        ..crate::report_cmd::cfg_limits(
            entry_limits.instruction_limit,
            std::env::var_os("VMPX_DECOMPILE_SERVE_RO").is_some()
                || crate::auto_cmd::auto_settings(),
            false,
        )
    };
    let observed = ObservedRun::default();
    let seeded = Cell::new(false);
    let overlay = ObservedImage::new(ReadOnlyImage(pe), &observed.memory, &seeded);
    let _cfg_t = std::time::Instant::now();
    let cfg = recover_vm_cfg_with_observed(pe, &candidate, limits, &observed)
        .map_err(|error| format!("cfg recovery failed: {error}"))?;
    DECODE_STATS.with(|c| {
        let (s, g) = c.get();
        c.set((s, g + _cfg_t.elapsed().as_nanos()));
    });
    let exits: BTreeMap<_, _> = stream
        .decode
        .handler_recoveries
        .iter()
        .filter_map(|(handler, recovery)| Some((*handler, recovery.vm_exit.clone()?)))
        .collect();
    let calls = cfg.native_calls();
    let input = DecodedCfgInput {
        cfg: &cfg,
        frame: &frame,
        top_offset,
        image_base: pe.optional.image_base.0,
        exits: &exits,
        native_calls: &calls,
        memory: Some(&overlay),
        // Serve read-only image bytes under suppression during the rolled/
        // unrolled RE-EXECUTION too, not only during CFG recovery. Without it a
        // checksum POINTER read from a non-writable `.vmp` address stays an
        // opaque `memory_load_epoch`, so the checksum argument is not constant
        // and cannot be folded -- which is exactly what blocked two of the
        // guards. Matches the CFG-recovery setting above.
        limits: SymbolicExecutionLimits {
            serve_read_only_when_suppressed: std::env::var_os("VMPX_DECOMPILE_SERVE_RO").is_some()
                || crate::auto_cmd::auto_settings(),
            ..SymbolicExecutionLimits::default()
        },
        target_limits: limits,
        max_expanded_blocks: 256,
    };
    Ok(f(&input))
}

#[cfg(test)]
mod tests {
    use vmpx_pe::Rva;
    use vmpx_vm::NativeCallImportDescriptor;

    use super::*;

    fn descriptor(name: Option<&str>, ordinal: Option<u16>) -> NativeCallImportDescriptor {
        NativeCallImportDescriptor {
            module: "kernel32.dll".to_owned(),
            iat_rva: Rva(0x2000),
            lookup_value: 0,
            name: name.map(str::to_owned),
            ordinal,
            match_kinds: Vec::new(),
        }
    }

    #[test]
    fn only_unique_resolutions_are_labelled() {
        let unique = |import| NativeCallImportResolution::Unique { target: 1, import };
        assert_eq!(
            import_label(&unique(descriptor(Some("HeapFree"), None))).as_deref(),
            Some("kernel32.dll!HeapFree")
        );
        assert_eq!(
            import_label(&unique(descriptor(None, Some(7)))).as_deref(),
            Some("kernel32.dll!#7")
        );
        assert_eq!(import_label(&unique(descriptor(None, None))), None);
        assert_eq!(
            import_label(&NativeCallImportResolution::NoMatch { target: 1 }),
            None
        );
        assert_eq!(
            import_label(&NativeCallImportResolution::Ambiguous {
                target: 1,
                imports: vec![descriptor(Some("A"), None), descriptor(Some("B"), None)],
            }),
            None
        );
    }
}
