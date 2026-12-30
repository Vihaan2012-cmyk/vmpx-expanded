//! `vmpx devirt`: devirtualize guard functions to native code and reintegrate.
//!
//! The guard references that survive stripping are tail calls into virtualized
//! functions whose returned value is `f(args, checksum(.vmp2 region))`. Native
//! emission needs the function's exit register state; `recover_entry_paths`
//! sources it from the linear chain walker, which stops at the guards'
//! conditional branches. This sources it from the UNROLLED full graph instead
//! (`unroll_entry_cfg`, the same the decompiler uses), keeps the legit
//! callee-return path, folds the checksum to a constant against the intact
//! image (`concretize_with_immutable_image` -- the region is in the removed
//! `.vmp2`, so the constant is forced, not a choice), lowers to native, appends
//! it to the stripped image, and retargets the `.text` transfer.

use std::collections::BTreeMap;
use std::path::PathBuf;

use vmpx_pe::{PeImage, Rva};
use vmpx_rebuild::{
    AppendSection, append_section, next_section_rva, retarget_direct_branch, validate_for_loader,
};
use vmpx_recompile::{CodeAddress, PhysicalRegister};
use vmpx_vm::{
    Expr, ExprKind, ImageConcretizationLimits, X64NativeRegister, concretize_with_immutable_image,
};
use vmpx_vmlift::{EffectStore, RExit, RNode, RStore, ReplacementConfig, build_replacement};

pub struct Options {
    /// Intact image (the checksum regions in `.vmp2` must still be present).
    pub intact: PathBuf,
    /// Stripped image to emit into and retarget.
    pub stripped: PathBuf,
    pub output: Option<PathBuf>,
    pub rvas: Vec<u32>,
    pub instruction_limit: usize,
}

const RX: u32 = 0x6000_0020; // CODE | READ | EXECUTE
const EXEC: u32 = 0x2000_0000;

fn physical_for(register: X64NativeRegister) -> PhysicalRegister {
    use PhysicalRegister as P;
    use X64NativeRegister as R;
    match register {
        R::Rax => P::Rax,
        R::Rbx => P::Rbx,
        R::Rcx => P::Rcx,
        R::Rdx => P::Rdx,
        R::Rbp => P::Rbp,
        R::Rsi => P::Rsi,
        R::Rdi => P::Rdi,
        R::R8 => P::R8,
        R::R9 => P::R9,
        R::R10 => P::R10,
        R::R11 => P::R11,
        R::R12 => P::R12,
        R::R13 => P::R13,
        R::R14 => P::R14,
        R::R15 => P::R15,
    }
}

fn replacement_inputs() -> Vec<(String, PhysicalRegister)> {
    let mut inputs: Vec<(String, PhysicalRegister)> = X64NativeRegister::ALL
        .iter()
        .map(|r| (r.symbolic_name().to_owned(), physical_for(*r)))
        .collect();
    inputs.push(("vsp_initial".to_owned(), PhysicalRegister::Rbp));
    inputs.push((
        "native_return_address_initial".to_owned(),
        PhysicalRegister::Rbp,
    ));
    inputs.sort();
    inputs.dedup();
    inputs
}

/// One legit callee-return path: the ordered observable stores leading to it,
/// and its exit register state.
struct LegitPath<'a> {
    stores: Vec<&'a RStore>,
    exit: &'a RExit,
}

/// Walks the rolled tree collecting one `LegitPath` per legit callee-return
/// exit, carrying the stores seen along the way. Tamper arms (region exits),
/// dead arms and back-edges are dropped -- the same arms the decompiler drops
/// to render C. A guard whose environment gates leave exactly one legit path
/// needs no branch in its replacement.
fn collect_legit_paths<'a>(
    node: &'a RNode,
    stores: &mut Vec<&'a RStore>,
    has_loop: &mut bool,
    out: &mut Vec<LegitPath<'a>>,
) {
    match node {
        // Both callee returns and region exits (a computed continuation) are
        // kept: the region case emits a `Computed` continuation. Only dead and
        // back-edge nodes drop.
        RNode::Exit(exit) => out.push(LegitPath {
            stores: stores.clone(),
            exit,
        }),
        RNode::BackEdge { .. } | RNode::Dead(_) => {}
        RNode::Stores { stores: here, next } => {
            let added = here.len();
            stores.extend(here.iter());
            collect_legit_paths(next, stores, has_loop, out);
            stores.truncate(stores.len() - added);
        }
        RNode::Fork { arms, .. } => {
            for (_, arm) in arms {
                collect_legit_paths(arm, stores, has_loop, out);
            }
        }
        RNode::Loop { body, .. } => {
            *has_loop = true;
            collect_legit_paths(body, stores, has_loop, out);
        }
    }
}

/// One step of the loop body: either it reached a function exit with a constant
/// register state, or it took the back edge with new phi values.
enum LoopStep {
    Exit(BTreeMap<X64NativeRegister, Expr>),
    Back(BTreeMap<String, Expr>),
}

fn is_entry_value(expr: &Expr, register: &X64NativeRegister) -> bool {
    matches!(&expr.kind, ExprKind::Register { name } if *name == register.symbolic_name())
}

fn fold_store(
    store: &RStore,
    env: &BTreeMap<String, Expr>,
    fold: &dyn Fn(&Expr) -> Result<Expr, String>,
) -> Option<EffectStore> {
    Some(EffectStore {
        address: fold(&store.address.substitute(env).ok()?).ok()?,
        value: fold(&store.value.substitute(env).ok()?).ok()?,
        width: store.width,
    })
}

/// Evaluates one pass over the loop body with the phis bound to constants.
/// Returns `None` when a selector/exit/back-edge value does not fold to a
/// constant, which means the loop cannot be collapsed at build time.
fn eval_loop_body(
    node: &RNode,
    env: &BTreeMap<String, Expr>,
    phi_names: &[String],
    effects: &mut Vec<EffectStore>,
    fold: &dyn Fn(&Expr) -> Result<Expr, String>,
) -> Option<LoopStep> {
    match node {
        RNode::Stores { stores, next } => {
            for store in stores {
                effects.push(fold_store(store, env, fold)?);
            }
            eval_loop_body(next, env, phi_names, effects, fold)
        }
        RNode::Fork { selector, arms, .. } => {
            let selector = fold(&selector.substitute(env).ok()?).ok()?;
            let ExprKind::Const { value } = selector.kind else {
                return None;
            };
            let arm = arms
                .iter()
                .find(|(key, _)| *key == value)
                .map(|(_, arm)| arm)
                .or_else(|| arms.last().map(|(_, arm)| arm))?;
            eval_loop_body(arm, env, phi_names, effects, fold)
        }
        RNode::Exit(exit) => {
            if exit.region {
                return None;
            }
            let mut registers = BTreeMap::new();
            for (register, expr) in &exit.registers {
                let folded = fold(&expr.substitute(env).ok()?).ok()?;
                // A constant output, or a nonvolatile register left at its entry
                // value (preserved by the callee contract), is representable.
                if matches!(folded.kind, ExprKind::Const { .. }) || is_entry_value(&folded, register) {
                    registers.insert(*register, folded);
                } else {
                    return None;
                }
            }
            Some(LoopStep::Exit(registers))
        }
        RNode::BackEdge { next } => {
            if next.len() != phi_names.len() {
                return None;
            }
            let mut new_env = BTreeMap::new();
            for (name, expr) in phi_names.iter().zip(next) {
                let folded = fold(&expr.substitute(env).ok()?).ok()?;
                if !matches!(folded.kind, ExprKind::Const { .. }) {
                    return None;
                }
                new_env.insert(name.clone(), folded);
            }
            Some(LoopStep::Back(new_env))
        }
        RNode::Loop { .. } | RNode::Dead(_) => None,
    }
}

/// An integrity-checksum loop iterates a fixed number of times over fixed image
/// data; once its loop-carried accumulator is a constant, every expression
/// (the checksum intrinsic included) folds. Evaluate the loop at build time with
/// the phis bound to their constant inits: if it reaches an exit with a constant
/// register state, the whole loop collapses to that flat state and needs no back
/// edge. Returns the exit registers and the observable stores, or `None` when any
/// value stays symbolic (so the caller falls back to native loop emission).
fn try_fold_loop_to_constant(
    root: &RNode,
    fold: &dyn Fn(&Expr) -> Result<Expr, String>,
) -> Option<(BTreeMap<X64NativeRegister, Expr>, Vec<EffectStore>)> {
    // Descend through any pre-loop stores and constant-selector forks to the loop.
    let empty = BTreeMap::new();
    let mut effects = Vec::new();
    let mut cursor = root;
    loop {
        match cursor {
            RNode::Stores { stores, next } => {
                for store in stores {
                    effects.push(fold_store(store, &empty, fold)?);
                }
                cursor = next;
            }
            RNode::Fork { selector, arms, .. } => {
                let selector = fold(&selector.substitute(&empty).ok()?).ok()?;
                let ExprKind::Const { value } = selector.kind else {
                    return None;
                };
                cursor = arms
                    .iter()
                    .find(|(key, _)| *key == value)
                    .map(|(_, arm)| arm)
                    .or_else(|| arms.last().map(|(_, arm)| arm))?;
            }
            RNode::Loop { .. } => break,
            _ => return None,
        }
    }
    let RNode::Loop { phis, body, .. } = cursor else {
        return None;
    };
    let phi_names: Vec<String> = phis.iter().map(|phi| phi.name.clone()).collect();
    let mut env: BTreeMap<String, Expr> = BTreeMap::new();
    for phi in phis {
        let folded = fold(&phi.init).ok()?;
        if !matches!(folded.kind, ExprKind::Const { .. }) {
            return None;
        }
        env.insert(phi.name.clone(), folded);
    }
    // A fixed-region checksum terminates well within this bound; a loop that does
    // not is not a build-time-constant loop and falls back to native emission.
    for _ in 0..4_000_000_u32 {
        let mut iteration_effects = Vec::new();
        match eval_loop_body(body, &env, &phi_names, &mut iteration_effects, fold)? {
            LoopStep::Exit(registers) => {
                effects.extend(iteration_effects);
                return Some((registers, effects));
            }
            LoopStep::Back(next) => {
                // A store on a non-final iteration is a per-iteration side effect
                // the flat form cannot reproduce; fall back rather than drop it.
                if !iteration_effects.is_empty() {
                    return None;
                }
                env = next;
            }
        }
    }
    None
}

/// Native bytes for one devirtualized guard, built at its final VA.
/// Compile a prebuilt, VA-independent [`Function`] at `va`. The recovery work
/// lives in [`build_one_function`]; this is the cheap VA-dependent step, split
/// out so compact placement can build every guard in parallel and then compile
/// each one at its packed offset.
///
/// [`Function`]: vmpx_recompile::Function
///
/// # Errors
///
/// Fails when the compile fails.
pub(crate) fn compile_one(function: &vmpx_recompile::Function, va: u64) -> Result<Vec<u8>, String> {
    vmpx_recompile::compile(function, CodeAddress(va))
        .map(|compiled| compiled.bytes)
        .map_err(|error| format!("compile: {error}"))
}

pub(crate) fn build_one(
    intact: &PeImage<'_>,
    rva: u32,
    instruction_limit: usize,
    va: u64,
) -> Result<Vec<u8>, String> {
    let function = build_one_function(intact, rva, instruction_limit)?;
    compile_one(&function, va)
}

// --- devirt engine phase profiling (VMPX_GUARD_PHASE) ---

thread_local! {
    /// Cumulative (decode, roll, fold, build) nanoseconds across
    /// `build_one_function` calls on this thread, for the `profile-devirt`
    /// harness. Written only when phase profiling is on.
    static PHASE_TOTALS: std::cell::Cell<(u128, u128, u128, u128)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
}

/// Force phase profiling on without the `VMPX_GUARD_PHASE` env var (set by the
/// `profile-devirt` harness, which runs in a non-`unsafe` crate).
static PHASE_PROFILING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_phase_profiling(on: bool) {
    PHASE_PROFILING.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn phase_profiling_on() -> bool {
    std::env::var_os("VMPX_GUARD_PHASE").is_some()
        || PHASE_PROFILING.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn reset_phase_totals() {
    PHASE_TOTALS.with(|c| c.set((0, 0, 0, 0)));
}

/// (decode, roll, fold, build) nanoseconds accumulated since the last reset.
pub(crate) fn take_phase_totals() -> (u128, u128, u128, u128) {
    PHASE_TOTALS.with(std::cell::Cell::get)
}

/// Time `f`, adding the elapsed nanoseconds to `acc`.
fn timed<T>(acc: &std::cell::Cell<u128>, f: impl FnOnce() -> T) -> T {
    let s = std::time::Instant::now();
    let r = f();
    acc.set(acc.get() + s.elapsed().as_nanos());
    r
}

/// Prints and accumulates one function's phase breakdown on drop, so every
/// return path from `build_one_function` is covered. `build` = total - roll - fold.
struct PhaseGuard<'a> {
    rva: u32,
    t0: std::time::Instant,
    decode_ns: u128,
    roll_ns: u128,
    fold: &'a std::cell::Cell<u128>,
    on: bool,
}

impl Drop for PhaseGuard<'_> {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        let total = self.t0.elapsed().as_nanos();
        let fold = self.fold.get();
        let build = total
            .saturating_sub(self.decode_ns)
            .saturating_sub(self.roll_ns)
            .saturating_sub(fold);
        eprintln!(
            "[phase {:#x}] decode={}ms roll={}ms fold={}ms build={}ms total={}ms",
            self.rva,
            self.decode_ns / 1_000_000,
            self.roll_ns / 1_000_000,
            fold / 1_000_000,
            build / 1_000_000,
            total / 1_000_000
        );
        PHASE_TOTALS.with(|c| {
            let (d, r, f, b) = c.get();
            c.set((d + self.decode_ns, r + self.roll_ns, f + fold, b + build));
        });
    }
}

/// Recover a VM function's native [`Function`] via the TRANSLATE lane (per-op
/// VM->x86 with `indirect_on_unresolved`): the CFG pass resolves what branches it
/// can and whatever it can't is emitted as a faithful indirect jump, so this
/// produces a function even where the fold path ([`build_one_function`]) refuses.
/// Used as the fold fallback in `auto`. Mirrors the `decompile --translate`
/// recovery (proven CFG, follower-fed when incomplete) but returns the `Function`.
///
/// # Errors
///
/// Fails only when the entry is not a recognizable VM stub or CFG recovery
/// itself fails (not on unresolved branches -- those become indirect dispatch).
pub(crate) fn translate_one_function(
    intact: &PeImage<'_>,
    rva: u32,
    instruction_limit: usize,
) -> Result<vmpx_recompile::Function, String> {
    use vmpx_disasm::{FollowOptions, resolve_dispatch_oracle};
    use vmpx_vm::{
        EntryProfileRecoveryLimits, ObservedBranchTargets, ObservedRun, VmCfgLimits,
        VmDiscoveryLimits, analyze_vm_entry_at, recover_vm_cfg, recover_vm_cfg_with_observed,
    };
    let data = intact.data();
    let entry = analyze_vm_entry_at(intact, Rva(rva), VmDiscoveryLimits::default())
        .ok_or_else(|| "not a recognizable VM entry".to_owned())?;
    let base = VmCfgLimits::default();
    let limits = VmCfgLimits {
        max_wall_time: Some(std::time::Duration::from_secs(120)),
        cfg_converge: true,
        indirect_on_unresolved: true,
        entry: EntryProfileRecoveryLimits { instruction_limit, ..base.entry },
        ..base
    };
    // Proven static CFG first; if incomplete, let the follower resolve the real
    // dispatch edges by execution and re-drive (same as `decompile --translate`).
    let proven = recover_vm_cfg(intact, &entry, limits.clone());
    let cfg = match proven {
        Ok(c) if c.is_complete() => c,
        proven => {
            let opts = FollowOptions { collect_roles: true, ..Default::default() };
            let edges = resolve_dispatch_oracle(intact, data, entry.rva.0, &opts);
            let fed = (!edges.is_empty()).then(|| {
                let run = ObservedRun {
                    branch_targets: ObservedBranchTargets::from_sites(edges),
                    ..Default::default()
                };
                recover_vm_cfg_with_observed(intact, &entry, limits, &run)
            });
            match (fed, proven) {
                (Some(Ok(c)), _) => c,
                (_, Ok(c)) => c,
                (Some(Err(e2)), Err(e1)) => {
                    return Err(format!("cfg recovery failed (proven: {e1:?}; follower-fed: {e2:?})"));
                }
                (None, Err(e1)) => return Err(format!("cfg recovery failed: {e1:?}")),
            }
        }
    };
    vmpx_vmlift::translate_vm_cfg(&cfg).map_err(|error| format!("translate: {error:?}"))
}

/// Recover a guard's VA-independent native [`Function`] (everything but the
/// final compile): roll the CFG, fold the checksum, lower the tree. The returned
/// `Function` can be compiled at any address with [`compile_one`].
///
/// [`Function`]: vmpx_recompile::Function
///
/// # Errors
///
/// Fails when the CFG has no exit path or the lift cannot lower the tree.
pub(crate) fn build_one_function(
    intact: &PeImage<'_>,
    rva: u32,
    instruction_limit: usize,
) -> Result<vmpx_recompile::Function, String> {
    let _phase = phase_profiling_on();
    let _t0 = std::time::Instant::now();
    let inner_roll = std::cell::Cell::new(0u128);
    let rolled =
        crate::decoded_splice::with_entry_input(intact, Rva(rva), instruction_limit, |input| {
            let resolver = vmpx_vmlift::PeNestedEntries {
                pe: intact,
                limits: vmpx_vm::EntryProfileRecoveryLimits {
                    instruction_limit,
                    ..vmpx_vm::EntryProfileRecoveryLimits::default()
                },
            };
            let s = std::time::Instant::now();
            let r = vmpx_vmlift::roll_decoded_cfg_with_nested(input, Some(&resolver), 200_000);
            inner_roll.set(inner_roll.get() + s.elapsed().as_nanos());
            r
        })??;
    // `with_entry_input` = decode the VM entry stream (decode) + the CFG roll
    // (roll); split them so the profiler shows which dominates.
    let setup_ns = _t0.elapsed().as_nanos();
    let roll_ns = inner_roll.get();
    let decode_ns = setup_ns.saturating_sub(roll_ns);
    let fold_acc = std::cell::Cell::new(0u128);
    let _pg = PhaseGuard { rva, t0: _t0, decode_ns, roll_ns, fold: &fold_acc, on: _phase };
    let mut has_loop = false;
    let mut paths = Vec::new();
    collect_legit_paths(&rolled.root, &mut Vec::new(), &mut has_loop, &mut paths);
    if !has_loop && paths.is_empty() {
        return Err("no exit path (all nested, dead, or loop)".to_owned());
    }

    // Fold the checksum and resolve image reads against the intact image. The
    // byte cap covers the largest checksummed region a guard weaves in (one is
    // ~48 MiB); folding reads the region once and bakes the constant.
    let limits = ImageConcretizationLimits {
        max_expression_nodes: 400_000,
        max_checksum_bytes: 64 * 1024 * 1024,
    };
    let modulo_limits = vmpx_vm::ModuloImageTargetLimits {
        concretization: limits,
        ..vmpx_vm::ModuloImageTargetLimits::default()
    };

    // Memoize the fold. `concretize` is a pure function of (input expression,
    // intact image), but it is called once per path, per exit register, per store
    // -- and, in the CFG path, once per expression the lowerer visits. Collapsed
    // paths and shared subexpressions feed it the SAME inputs repeatedly, and
    // nothing cached it. One cache per function folds each distinct expression once.
    // Keys are interned `Expr`s (O(1) hash + pointer eq), so the lookup is far
    // cheaper than the fold. Sound: identical input -> identical fold. (A thread-
    // persistent variant was measured slower -- top-level exit exprs are per-
    // function-unique, so cross-function sharing did not materialize.)
    let fold_memo: std::cell::RefCell<std::collections::HashMap<Expr, Result<Expr, String>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    let do_fold = |expr: &Expr| -> Result<Expr, String> {
        if let Some(cached) = fold_memo.borrow().get(expr) {
            return cached.clone();
        }
        let result = (|| {
            let timing = timed(&fold_acc, || {
                vmpx_vm::fold_timing_invariant_loads(intact, expr, modulo_limits)
            })
            .map_err(|error| format!("timing fold: {error}"))?;
            let report = timed(&fold_acc, || {
                concretize_with_immutable_image(intact, &timing.expression, &BTreeMap::new(), limits)
            })
            .map_err(|error| format!("concretize: {error}"))?;
            report
                .expression
                .rewrite_intrinsics(&mut |width, name, args| {
                    (name.starts_with("memory_load_epoch_") && args.len() == 1)
                        .then(|| Expr::load(width, args[0].clone()))
                })
                .map(|expression| expression.fold_reads_through_register("exception_context"))
                .map_err(|error| format!("rewrite memory_load_epoch: {error}"))
        })();
        fold_memo.borrow_mut().insert(expr.clone(), result.clone());
        result
    };

    // A function with a back edge cannot collapse to one straight-line leg. Lower
    // its structured tree to native code WITH control flow, folding every
    // expression the same way the flat path folds each leg.
    if has_loop {
        // A fixed-iteration checksum loop collapses to a flat constant exit state
        // once its accumulator is bound to its constant init -- preferred, because
        // it reuses the proven flat emitter and leaves no runtime table read.
        if let Some((registers, effects)) = try_fold_loop_to_constant(&rolled.root, &do_fold) {
            let config = ReplacementConfig {
                inputs: replacement_inputs(),
                max_expression_nodes: 400_000,
                max_spill_slots: 128,
                import_calls: BTreeMap::new(),
                continuation: None,
                effects,
                effect_calls: Vec::new(),
                rflags: None,
                symbol_rewrites: BTreeMap::new(),
            };
            return build_replacement(&registers, &config, CodeAddress(0))
                .map(|replacement| replacement.function)
                .map_err(|error| format!("build: {error}"));
        }
        let config = ReplacementConfig {
            inputs: replacement_inputs(),
            max_expression_nodes: 400_000,
            max_spill_slots: 1024,
            import_calls: BTreeMap::new(),
            continuation: None,
            effects: Vec::new(),
            effect_calls: Vec::new(),
            rflags: None,
            symbol_rewrites: BTreeMap::new(),
        };
        return vmpx_vmlift::build_control_flow_function(&rolled.root, &config, &do_fold);
    }

    let mut folded = 0_usize;
    let mut unresolved = std::collections::BTreeSet::new();
    // Flat-path fold: same memoized fold, keeping the counter/unresolved params the
    // call sites pass (both are discarded downstream).
    let fold = |expr: &Expr,
                _folded: &mut usize,
                _unresolved: &mut std::collections::BTreeSet<String>|
     -> Result<Expr, String> { do_fold(expr) };

    // Concretize every legit path. The forks here are checksum-tamper gates:
    // the "corrupted" arm weaves the WRONG checksum into its return, but after
    // baking the CORRECT checksum (from the intact image) both arms compute the
    // same value, so the paths collapse to one. If after folding the paths are
    // NOT identical, the branch is genuinely input-dependent and this flat
    // emission cannot represent it -- reported, not guessed.
    struct FoldedPath {
        registers: BTreeMap<X64NativeRegister, Expr>,
        effects: Vec<EffectStore>,
        continuation: Option<Expr>,
        region: bool,
    }
    let mut folded_paths: Vec<FoldedPath> = Vec::new();
    // Win64 callee-saved registers. A function returning to a normal caller
    // must preserve them, so their exit value is their entry value regardless of
    // what the VM's internal bookkeeping tracked (the decompiler's
    // "callee-saved rNN not restored verbatim" note is this same mismatch: the
    // exit expr equals the input semantically but not syntactically).
    const NONVOLATILE: [X64NativeRegister; 8] = [
        X64NativeRegister::Rbx,
        X64NativeRegister::Rbp,
        X64NativeRegister::Rdi,
        X64NativeRegister::Rsi,
        X64NativeRegister::R12,
        X64NativeRegister::R13,
        X64NativeRegister::R14,
        X64NativeRegister::R15,
    ];
    for LegitPath { stores, exit } in &paths {
        let mut registers = BTreeMap::new();
        for (register, expr) in &exit.registers {
            registers.insert(*register, fold(expr, &mut folded, &mut unresolved)?);
        }
        for register in NONVOLATILE {
            registers.insert(
                register,
                Expr::register(vmpx_vm::BitWidth::W64, register.symbolic_name()),
            );
        }
        let mut effects = Vec::new();
        for store in stores {
            effects.push(EffectStore {
                address: fold(&store.address, &mut folded, &mut unresolved)?,
                value: fold(&store.value, &mut folded, &mut unresolved)?,
                width: store.width,
            });
        }
        // A region exit transfers to a computed continuation rather than
        // returning; fold its target too.
        let continuation = match (exit.region, &exit.continuation) {
            (true, Some(target)) => Some(fold(target, &mut folded, &mut unresolved)?),
            (true, None) => return Err("region exit with no recovered continuation".to_owned()),
            (false, _) => None,
        };
        folded_paths.push(FoldedPath {
            registers,
            effects,
            continuation,
            region: exit.region,
        });
    }
    let _ = (&unresolved, folded);
    // When a guard has both callee-return and region-exit arms, the region arms
    // are the tamper responses the decompiler drops; the callee returns are the
    // legit behaviour. Only when EVERY arm is a region exit is the function a
    // genuine trampoline, emitted with a computed continuation.
    let region_only = folded_paths.iter().all(|path| path.region);
    let chosen: Vec<&FoldedPath> = folded_paths
        .iter()
        .filter(|path| path.region == region_only)
        .collect();
    let first = chosen[0];
    if chosen.iter().any(|path| {
        path.registers != first.registers
            || path.effects != first.effects
            || path.continuation != first.continuation
    }) {
        // Genuinely input-dependent branches (a real user function, not a
        // checksum-tamper gate that collapses). Emit the recovered control flow
        // -- `Fork` -> compare/branch, `Exit` -> return -- instead of refusing.
        let config = ReplacementConfig {
            inputs: replacement_inputs(),
            max_expression_nodes: 400_000,
            max_spill_slots: 1024,
            import_calls: BTreeMap::new(),
            continuation: None,
            effects: Vec::new(),
            effect_calls: Vec::new(),
            rflags: None,
            symbol_rewrites: BTreeMap::new(),
        };
        return vmpx_vmlift::build_control_flow_function(&rolled.root, &config, &do_fold);
    }
    let (registers, effects) = (first.registers.clone(), first.effects.clone());
    // A region exit emits a `Computed` continuation: the replacement stages the
    // target and transfers through it, so the destination need not be known.
    let continuation = first
        .continuation
        .clone()
        .map(vmpx_vmlift::ReplacementContinuation::Computed);

    let config = ReplacementConfig {
        inputs: replacement_inputs(),
        max_expression_nodes: 400_000,
        max_spill_slots: 128,
        import_calls: BTreeMap::new(),
        continuation,
        effects,
        effect_calls: Vec::new(),
        rflags: None,
        symbol_rewrites: BTreeMap::new(),
    };
    build_replacement(&registers, &config, CodeAddress(0))
        .map(|replacement| replacement.function)
        .map_err(|error| format!("build: {error}"))
}

/// Retarget every direct `.text` transfer into `old` so it reaches `new`,
/// including transfers from executable bytes `.pdata` does not describe (the
/// thunk table). Returns the number retargeted.
pub(crate) fn retarget_sites(
    image: &mut Vec<u8>,
    mapping: &BTreeMap<u32, u32>,
) -> Result<usize, String> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};

    let pe = PeImage::parse(image).map_err(|e| e.to_string())?;
    let base = pe.optional.image_base.0;
    let mapped = |rva: u32| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(rva)));

    // `.pdata` extents plus each executable section's uncovered gaps.
    let mut ranges: Vec<(u32, u32)> = pe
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
            Some(last) if b <= last.1 => last.1 = last.1.max(e),
            _ => merged.push((b, e)),
        }
    }
    for section in pe.sections.iter().filter(|s| s.characteristics & EXEC != 0) {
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

    let mut sites: Vec<(u32, u32)> = Vec::new();
    for (begin, end) in ranges {
        if !mapped(begin) {
            continue;
        }
        let Ok(offset) = pe.rva_to_file_offset(Rva(begin)) else {
            continue;
        };
        let from = offset.0 as usize;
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
            if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::UnconditionalBranch
            ) && instruction.near_branch64() != 0
                && let Some(target) = instruction
                    .near_branch64()
                    .checked_sub(base)
                    .and_then(|v| u32::try_from(v).ok())
                && let Some(new) = mapping.get(&target)
            {
                sites.push((begin + u32::try_from(at).unwrap_or(0), *new));
            }
        }
    }

    let mut done = 0;
    for (site, new) in sites {
        *image = retarget_direct_branch(image, Rva(site), Rva(new))
            .map_err(|error| format!("retarget {site:#x}: {error}"))?;
        done += 1;
    }
    Ok(done)
}

pub fn run(o: Options) -> Result<(), String> {
    let intact_bytes = std::fs::read(&o.intact).map_err(|e| e.to_string())?;
    let intact = PeImage::parse(&intact_bytes).map_err(|e| e.to_string())?;
    let stripped_bytes = std::fs::read(&o.stripped).map_err(|e| e.to_string())?;
    let base = intact.optional.image_base.0;
    if base
        != PeImage::parse(&stripped_bytes)
            .map_err(|e| e.to_string())?
            .optional
            .image_base
            .0
    {
        return Err("intact and stripped image bases differ".to_owned());
    }
    let section_rva = next_section_rva(&stripped_bytes)
        .map_err(|e| e.to_string())?
        .0;

    // Emit each guard sequentially; x64 body size is position-independent, so
    // building at the running VA places each one correctly in one pass.
    let mut payload: Vec<u8> = Vec::new();
    let mut mapping: BTreeMap<u32, u32> = BTreeMap::new();
    let mut failed: Vec<(u32, String)> = Vec::new();
    for &rva in &o.rvas {
        while payload.len() % 16 != 0 {
            payload.push(0xCC);
        }
        let new_rva = section_rva + u32::try_from(payload.len()).map_err(|_| "offset overflow")?;
        let va = base + u64::from(new_rva);
        match build_one(&intact, rva, o.instruction_limit, va) {
            Ok(bytes) => {
                eprintln!("  {rva:#x}: {} native byte(s)", bytes.len());
                payload.extend_from_slice(&bytes);
                mapping.insert(rva, new_rva);
            }
            Err(reason) => {
                eprintln!("  {rva:#x}: SKIPPED -- {reason}");
                failed.push((rva, reason));
            }
        }
    }
    println!(
        "devirtualized {} of {} guard(s); {} byte(s) of native code",
        mapping.len(),
        o.rvas.len(),
        payload.len()
    );
    if mapping.is_empty() {
        return Err("no guard was devirtualized".to_owned());
    }

    let rebuilt = append_section(
        &stripped_bytes,
        AppendSection {
            name: *b".vmpxdv\0",
            data: &payload,
            characteristics: RX,
        },
    )
    .map_err(|e| e.to_string())?;
    if rebuilt.section.rva.0 != section_rva {
        return Err("appended section moved from the planned RVA".to_owned());
    }
    let mut image = rebuilt.bytes;
    let retargeted = retarget_sites(&mut image, &mapping)?;
    println!("retargeted {retargeted} .text transfer(s) into the devirtualized bodies");

    match validate_for_loader(&image) {
        Ok(report) => println!(
            "loader validation passed: {} sections, {} imports",
            report.sections, report.import_symbols
        ),
        Err(error) => return Err(format!("loader validation failed: {error}")),
    }
    if let Some(output) = &o.output {
        std::fs::write(output, &image).map_err(|e| e.to_string())?;
        println!("wrote {}", output.display());
    }
    Ok(())
}
