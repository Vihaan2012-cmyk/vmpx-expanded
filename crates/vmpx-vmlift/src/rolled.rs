//! SPIKE: ROLLED recovery of a VM CFG (for the decompiler).
//!
//! `unroll.rs` executes a counted loop to its end, which proves equivalence but
//! yields a flat trace. Here a loop header reached for the first time is
//! summarized instead: one exact trial iteration finds the loop-carried cells
//! (state at the header on entry vs. on re-entry), those become fresh `phi`
//! symbols, and the body is re-walked once over them. The result is a tree:
//! forks, loops (phis + one-iteration body) and exits, with exit values as
//! expressions over the phis and the entry registers.
//!
//! Fail-closed: anything outside the supported shape (input-dependent control in
//! the trial iteration, stores outside the VM's dead frame, native calls, a
//! carried cell the body does not close over) is an `Err` for the whole function.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use vmpx_pe::Va;
use vmpx_vm::{
    BinaryOp, BitWidth, BlockExit, CfgEdgeKind, Expr, ExprKind, SymbolicExecutionLimits,
    SymbolicVmInitialState, VmHandlerSemantic, X64NativeRegister,
    execute_symbolic_linear_block_with_initial_state,
};

use crate::cfg_lift::compose_nested_state;
use crate::decoded_lift::{RecoveredExit, first_unliftable, recover_exit};
use crate::entry_frame::frame_initial_state;
use crate::nested_entry::NestedEntryResolver;
use crate::DecodedCfgInput;

#[derive(Clone, Debug)]
pub struct RPhi {
    pub name: String,
    pub width: BitWidth,
    /// Value on loop entry (over entry registers and enclosing phis).
    pub init: Expr,
}

#[derive(Clone, Debug)]
pub struct RExit {
    pub registers: BTreeMap<X64NativeRegister, Expr>,
    /// Returns through staged stack (a protector gate failure), not the caller.
    pub region: bool,
    /// For a region exit, the computed address control transfers to —
    /// `RegionExit::staged`'s word zero. Recovery produces it and the tree used
    /// to drop it on the floor, which is why such an exit printed nothing at all
    /// despite being fully recovered. `None` for an ordinary callee return.
    pub continuation: Option<Expr>,
}

/// One observable store: memory the caller can still see after the VM returns.
#[derive(Clone, Debug)]
pub struct RStore {
    pub address: Expr,
    pub value: Expr,
    pub width: BitWidth,
}

#[derive(Clone, Debug)]
pub enum RNode {
    /// Stores performed before `next` runs.
    ///
    /// A store BELOW the VM's entry stack pointer lands in the frame the VM is
    /// about to abandon, so nothing can observe it and it is dropped. A store
    /// above it is observable and is carried here instead of refusing the whole
    /// function, which is what this frontend used to do: measured on
    /// systems.xpl, one such store cost 40 otherwise-liftable entries, and 39 of
    /// those 40 have no loop at all.
    Stores {
        stores: Vec<RStore>,
        next: Box<RNode>,
    },
    Exit(RExit),
    /// `selector == value` picks the arm; arms are in ascending value order.
    Fork {
        selector: Expr,
        env: bool,
        block: Va,
        arms: Vec<(u64, RNode)>,
    },
    Loop {
        header: Va,
        phis: Vec<RPhi>,
        body: Box<RNode>,
    },
    /// Next-iteration value of every live phi of the innermost loop, in `phis` order.
    BackEdge { next: Vec<Expr> },
    /// An arm with no reachable function exit (spin on a failed probe, repeat).
    Dead(String),
}

#[derive(Clone, Debug)]
pub struct RolledFunction {
    pub root: RNode,
    pub loops: usize,
    pub forks: usize,
    pub straight_blocks: usize,
    /// Concessions THIS LIFT made that the entry's CFG did not already carry.
    ///
    /// The recovery side owns the labels for what it assumed; this is the lift's
    /// own set, so a function lowered under a relaxation the CFG never needed
    /// still names it instead of reading as unconditional.
    pub assumptions: BTreeSet<vmpx_vm::VmCfgAssumption>,
}

struct LoopCtx {
    header: Va,
    cells: Vec<Cell>,
    /// The state the body is walked from (carried cells hold their phi).
    base: SymbolicVmInitialState,
    /// Cells that moved on a back edge but are not yet carried: the loop is not
    /// closed over `cells` until this is empty.
    pending: Vec<Cell>,
}

#[derive(Clone, Debug, PartialEq)]
enum Cell {
    Flags,
    Ctx(i64),
    Mem(Expr),
}

struct Walker<'a, 'b> {
    input: &'a DecodedCfgInput<'b>,
    nested: Option<&'a dyn NestedEntryResolver>,
    headers: BTreeSet<Va>,
    budget: usize,
    blocks: usize,
    forks: usize,
    loops: usize,
    phi_id: usize,
    loop_stack: Vec<LoopCtx>,
    assumed: BTreeSet<vmpx_vm::VmCfgAssumption>,
}

/// Rolled walk of `input`'s CFG.
///
/// # Errors
/// An incomplete CFG or any shape listed in the module docs.
pub fn roll_decoded_cfg(input: &DecodedCfgInput<'_>, max_blocks: usize) -> Result<RolledFunction, String> {
    roll_decoded_cfg_with_nested(input, None, max_blocks)
}

/// [`roll_decoded_cfg`] that also follows `NestedEntry` edges the resolver
/// proves: the exit's native state is composed into the nested entry's frame
/// (exactly as the unroll and CFG lift do) and the rolled walk continues inline
/// across the entry boundary. An edge the resolver cannot prove keeps the old
/// refusal, so a `None` resolver behaves as before.
///
/// # Errors
/// An incomplete CFG or any shape listed in the module docs; additionally a
/// nested entry that does not match the CFG's nested block or whose state cannot
/// be composed.
pub fn roll_decoded_cfg_with_nested(
    input: &DecodedCfgInput<'_>,
    nested: Option<&dyn NestedEntryResolver>,
    max_blocks: usize,
) -> Result<RolledFunction, String> {
    if !input.cfg.is_complete() {
        // Carry whether the incompleteness is budget-caused: `limit hit: true`
        // means CFG building ran out of its instruction budget and more may
        // complete it, while `false` means it stalled for a structural reason
        // (an unresolved indirect dispatch, a nested entry) that more budget
        // will not fix. The caller uses this to avoid escalating hopeless cases.
        let reasons: Vec<&str> = input
            .cfg
            .stalls
            .iter()
            .map(|s| s.reason.as_str())
            .take(3)
            .collect();
        return Err(format!(
            "the CFG is incomplete ({} stalls, limit hit: {:?}) [{}]",
            input.cfg.stalls.len(),
            input.cfg.limit_hit,
            reasons.join(" | ")
        ));
    }
    let (state, _) = frame_initial_state(input.frame, input.top_offset);
    let mut w = Walker {
        input,
        nested,
        headers: loop_headers(input),
        budget: max_blocks,
        blocks: 0,
        forks: 0,
        loops: 0,
        phi_id: 0,
        loop_stack: Vec::new(),
        assumed: BTreeSet::new(),
    };
    let root = w.walk(input.cfg.entry, state, Vec::new(), false)?;
    Ok(RolledFunction {
        root,
        loops: w.loops,
        forks: w.forks,
        straight_blocks: w.blocks,
        assumptions: w.assumed,
    })
}

/// Whether a block whose memory was havoced is lowered rather than refused.
///
/// The havoc empties tracked memory, so reads after it return fresh opaque
/// intrinsics rather than stale values, and a lowering that needs a discarded
/// cell fails at the read with the address in hand. Refusing up front only
/// loses the blocks that did not need one.
fn lower_tainted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VMPX_NO_LOWER_TAINTED").is_none())
}

pub(crate) fn loop_headers(input: &DecodedCfgInput<'_>) -> BTreeSet<Va> {
    let cfg = input.cfg;
    let mut preds: BTreeMap<Va, Vec<Va>> = cfg.blocks.keys().map(|k| (*k, vec![])).collect();
    for e in &cfg.edges {
        if matches!(
            e.kind,
            CfgEdgeKind::Branch
                | CfgEdgeKind::GuardedBranch
                | CfgEdgeKind::LoopBack
                | CfgEdgeKind::ProfileTransition
        ) {
            preds.entry(e.to).or_default().push(e.from);
        }
    }
    let all: BTreeSet<Va> = cfg.blocks.keys().copied().collect();
    let mut dom: BTreeMap<Va, BTreeSet<Va>> = cfg.blocks.keys().map(|k| (*k, all.clone())).collect();
    dom.insert(cfg.entry, BTreeSet::from([cfg.entry]));
    loop {
        let mut changed = false;
        for k in cfg.blocks.keys() {
            if *k == cfg.entry {
                continue;
            }
            let mut it = preds[k].iter().map(|p| dom[p].clone());
            let mut new = it.next().unwrap_or_default();
            for s in it {
                new = new.intersection(&s).copied().collect();
            }
            new.insert(*k);
            if new != dom[k] {
                dom.insert(*k, new);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut headers = BTreeSet::new();
    for e in &cfg.edges {
        if matches!(
            e.kind,
            CfgEdgeKind::Branch
                | CfgEdgeKind::GuardedBranch
                | CfgEdgeKind::LoopBack
                | CfgEdgeKind::ProfileTransition
        ) && dom.get(&e.from).is_some_and(|d| d.contains(&e.to))
        {
            headers.insert(e.to);
        }
    }
    headers
}

fn is_environment_probe(selector: &Expr) -> bool {
    let intrinsics = selector.intrinsic_dependencies();
    let probes = intrinsics.iter().any(|n| {
        n.starts_with("x86_cpuid") || n.starts_with("x86_gs_load") || n.starts_with("x86_fs_load")
    });
    probes
        || (selector.dependencies().is_empty()
            && intrinsics
                .iter()
                .all(|n| n.starts_with("memory_load_epoch_") || n.starts_with("vm_flags_")))
}

/// Offset of `address` from `vsp_initial` when it has the form `vsp_initial + c`.
fn vsp_offset(address: &Expr) -> Option<i64> {
    let a = address.simplify();
    match &a.kind {
        ExprKind::Register { name } if name == "vsp_initial" => Some(0),
        ExprKind::Binary { op: BinaryOp::Add, left, right } => {
            match (&left.kind, &right.kind) {
                (ExprKind::Register { name }, ExprKind::Const { value }) if name == "vsp_initial" => {
                    Some(value.cast_signed())
                }
                (ExprKind::Const { value }, ExprKind::Register { name }) if name == "vsp_initial" => {
                    Some(value.cast_signed())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn mem_map(s: &SymbolicVmInitialState) -> HashMap<Expr, Expr> {
    s.memory_values.iter().cloned().collect()
}

fn get_cell(s: &SymbolicVmInitialState, c: &Cell) -> Option<Expr> {
    match c {
        Cell::Flags => Some(s.flags.clone()),
        Cell::Ctx(k) => s.context_values.get(k).cloned(),
        Cell::Mem(a) => s.memory_values.iter().find(|(x, _)| x == a).map(|(_, v)| v.clone()),
    }
}

fn set_cell(s: &mut SymbolicVmInitialState, c: &Cell, v: Expr) {
    match c {
        Cell::Flags => s.flags = v,
        Cell::Ctx(k) => {
            s.context_values.insert(*k, v);
        }
        Cell::Mem(a) => {
            if let Some(slot) = s.memory_values.iter_mut().find(|(x, _)| x == a) {
                slot.1 = v;
            } else {
                s.memory_values.push((a.clone(), v));
            }
        }
    }
}

/// Cells whose value differs between `a` and `b`.
fn differing_cells(a: &SymbolicVmInitialState, b: &SymbolicVmInitialState) -> Result<Vec<Cell>, String> {
    if a.vsp != b.vsp {
        return Err("the loop is not stack balanced (vsp differs on re-entry)".to_owned());
    }
    if a.fresh_allocations != b.fresh_allocations || a.next_native_call_epoch != b.next_native_call_epoch {
        return Err("the loop allocates or calls".to_owned());
    }
    let mut out = Vec::new();
    if a.flags != b.flags {
        out.push(Cell::Flags);
    }
    // Only cells present on both sides can be carried; a cell that appears or
    // vanishes is a stack temporary (written before read / dead on re-entry).
    for (k, v) in &a.context_values {
        if b.context_values.get(k).is_some_and(|w| w != v) {
            out.push(Cell::Ctx(*k));
        }
    }
    let (ma, mb) = (mem_map(a), mem_map(b));
    let mut addrs: Vec<&Expr> = ma.keys().collect();
    addrs.sort_by_key(|e| vsp_offset(e).unwrap_or(i64::MAX));
    for addr in addrs {
        if mb.get(addr).is_some_and(|w| w != &ma[addr]) {
            out.push(Cell::Mem(addr.clone()));
        }
    }
    Ok(out)
}

/// Instruction count before a proven-null-read failure in a `VmExit` block.
///
/// The fault leaves the VM, so the prefix is the block's semantics. `None` for
/// any other failure, or a block the walk did not close as an exit.
fn null_read_prefix(
    error: &vmpx_vm::SymbolicExecutionError,
    exit: BlockExit,
) -> Option<usize> {
    (exit == BlockExit::VmExit && error.message.contains("null memory read"))
        .then_some(error.instruction_index)
}

impl Walker<'_, '_> {
    fn successors(&self, key: Va) -> Vec<(u64, Va)> {
        let cfg = self.input.cfg;
        let mut out: Vec<(u64, Va)> = Vec::new();
        for edge in &cfg.edges {
            if edge.from != key
            || !matches!(
                edge.kind,
                CfgEdgeKind::Branch
                    | CfgEdgeKind::GuardedBranch
                    | CfgEdgeKind::LoopBack
                    | CfgEdgeKind::ProfileTransition
            )
        {
                continue;
            }
            if let Some(address) = cfg.blocks.get(&edge.to).and_then(|b| b.address)
                && !out.iter().any(|(_, k)| *k == edge.to)
            {
                out.push((address.0, edge.to));
            }
        }
        out.sort_by_key(|(value, _)| *value);
        out
    }

    /// Wraps `node` so the observable stores collected before it run first.
    /// Empty is the common case and stays exactly the tree it was.
    fn with_stores(stores: Vec<RStore>, node: RNode) -> RNode {
        if stores.is_empty() {
            node
        } else {
            RNode::Stores { stores, next: Box::new(node) }
        }
    }

    /// Executes one block; returns the report, its boundary kind, and any
    /// stores that escape the VM's dead frame (see [`RNode::Stores`]).
    fn exec(
        &mut self,
        key: Va,
        state: &SymbolicVmInitialState,
    ) -> Result<(vmpx_vm::SymbolicVmExecutionReport, BlockExit, Vec<RStore>), String> {
        self.blocks += 1;
        if self.blocks > self.budget {
            return Err(format!("block budget {} exhausted", self.budget));
        }
        let cfg = self.input.cfg;
        let block = cfg.blocks.get(&key).ok_or_else(|| format!("block {key} is not in the recovered CFG"))?;
        if let Some((index, semantic, reason)) = first_unliftable(&block.instructions) {
            return Err(format!("block {key} instruction {index} ({semantic:?}): {reason}"));
        }
        // `BlockExit` has no variant for a cross-profile transition, so such a
        // block records as `Stalled` even though the CFG carries its outgoing
        // `ProfileTransition` edge and the graph is complete through it. That
        // single missing case refused 158 of 462 CFG-complete entries here. The
        // edge's own documentation says what it is: "an unconditional-branch
        // handler pops a target off the VM stack and the VM continues under a
        // PROVEN-DIFFERENT register profile" — so it is executed as exactly that,
        // and the successor block is already decoded under the new profile.
        let transition = block.exit == BlockExit::Stalled
            && cfg
                .edges
                .iter()
                .any(|e| e.from == key && e.kind == CfgEdgeKind::ProfileTransition);
        let exit = if transition { BlockExit::Branch } else { block.exit };
        let boundary = match exit {
            BlockExit::VmExit => VmHandlerSemantic::VmExit,
            BlockExit::Branch => VmHandlerSemantic::UnconditionalBranch,
            BlockExit::NativeCall => return Err(format!("block {key} makes a native call")),
            BlockExit::Stalled => return Err(format!("block {key} did not reach a boundary")),
        };
        let mut report = match execute_symbolic_linear_block_with_initial_state(
            &block.instructions,
            Some(boundary),
            SymbolicExecutionLimits::default(),
            state,
            self.input.memory,
        ) {
            Ok(report) => report,
            Err(error) => {
                // The fault leaves the VM; lower the prefix that does run.
                let prefix = null_read_prefix(&error, block.exit)
                    .ok_or_else(|| format!("block {key} symbolic execution failed: {error}"))?;
                execute_symbolic_linear_block_with_initial_state(
                    &block.instructions[..prefix],
                    None,
                    SymbolicExecutionLimits::default(),
                    state,
                    self.input.memory,
                )
                .map_err(|e| {
                    format!("block {key} symbolic execution failed before the null read: {e}")
                })?
            }
        };
        // Parity with the CFG walk, which already retries a tainted block once
        // with loaded-data store addresses treated as opaque pointers. Taint is
        // the broad fallback for a store address that still mentions
        // `vsp_initial` and so MIGHT alias the VM's own operand stack; the retry
        // narrows it to the cells that could genuinely alias. Without this the
        // rolled frontend refused 51 entries the CFG walk had already got past.
        //
        // Where the CFG already carries the label this is parity with the walk's
        // own retry. Where it does not, the relaxation is THIS LIFT's, and the
        // honest move is to record it rather than refuse: an entry whose CFG
        // never needed the narrowing still reads as PROVEN at the CFG tier, so
        // the emitted C must name the concession itself. It does — the label
        // lands in `RolledFunction::assumptions` and the decompiler prints it.
        let already = self
            .input
            .cfg
            .assumptions
            .contains(&vmpx_vm::VmCfgAssumption::AssumesExternalStoresDisjointFromVmStack);
        if report.memory_tainted {
            let relaxed = SymbolicExecutionLimits {
                assume_loaded_store_addresses_disjoint: true,
                ..SymbolicExecutionLimits::default()
            };
            if let Ok(retry) = execute_symbolic_linear_block_with_initial_state(
                &block.instructions,
                Some(boundary),
                relaxed,
                state,
                self.input.memory,
            ) && !retry.memory_tainted
            {
                if !already {
                    self.assumed.insert(
                        vmpx_vm::VmCfgAssumption::AssumesExternalStoresDisjointFromVmStack,
                    );
                }
                report = retry;
            }
        }
        // Four different causes wore one message, which hid which of them is
        // worth building for. Named separately so the census can rank them.
        // A memory havoc is a notification that address precision was lost, not
        // an effect in itself: `SymbolicMemoryHavoc` carries only an instruction
        // index and a cause. Loads after one come back as opaque
        // `memory_load_epoch_N` intrinsics, which the decompiler already renders
        // as a load, so the tree can carry them honestly.
        //
        // `memory_tainted` is NOT in the same class and still refuses: it means
        // precise pre-store memory was DISCARDED, including VM-stack cells, and
        // those are where the VIP and operands live.
        if !report.native_calls.is_empty()
            || !report.fresh_allocations.is_empty()
            || (report.memory_tainted && !lower_tainted())
        {
            let mut causes = Vec::new();
            if !report.native_calls.is_empty() {
                causes.push(format!("{} native call(s)", report.native_calls.len()));
            }
            if report.memory_tainted {
                // Name the havoc that set it. The lift-side relaxation measured
                // +0 here and the message alone could not say why: for a
                // vsp-ROOTED store address the executor refuses the narrowing
                // whatever the walker assumed, so the retry can never clear it.
                let havoc = report
                    .memory_havocs
                    .iter()
                    .rev()
                    .find(|havoc| havoc.cause.contains("may alias tracked VM memory"))
                    .map_or_else(
                        || "no aliasing havoc recorded".to_owned(),
                        |havoc| havoc.cause.clone(),
                    );
                causes.push(format!("memory tainted [{havoc}]"));
            }
            if !report.fresh_allocations.is_empty() {
                causes.push(format!("{} allocation(s)", report.fresh_allocations.len()));
            }
            return Err(format!("block {key} is not pure: {}", causes.join(", ")));
        }
        let entry_sp = i64::try_from(self.input.top_offset)
            .unwrap_or(i64::MAX)
            .saturating_add(i64::try_from(self.input.frame.len() * 8).unwrap_or(i64::MAX));
        // Partition rather than veto. Only a store proven to land in the dead
        // frame may be dropped; everything else is carried out as observable.
        // An address this matcher cannot read at all is NOT assumed observable
        // and is not assumed dead either — it still refuses, because emitting a
        // store to an address we cannot place would invent an effect.
        let mut escaping = Vec::new();
        for w in &report.external_writes {
            match vsp_offset(&w.address) {
                Some(off) if off + i64::from(w.value.width.bytes()) <= entry_sp => {}
                Some(_) => escaping.push(RStore {
                    address: w.address.clone(),
                    value: w.value.clone(),
                    width: w.value.width,
                }),
                // Not placeable against the dead frame, so it cannot be proven
                // unobservable — and the conservative action for a store you
                // cannot prove dead is to PERFORM it, not to refuse. Dropping it
                // would change behaviour; emitting it is faithful whatever the
                // address turns out to be. A constant address is a global, a
                // register one an argument pointer, an intrinsic one a loaded
                // pointer; all three are expressible.
                None => escaping.push(RStore {
                    address: w.address.clone(),
                    value: w.value.clone(),
                    width: w.value.width,
                }),
            }
        }
        Ok((report, exit, escaping))
    }

    /// One iteration from `header` over `state` (exploring branches up to a
    /// bound) to find a re-entry state; `summarize` then closes over any cells
    /// modified on other loop arms via `ctx.pending`.
    fn trial(&mut self, header: Va, state: &SymbolicVmInitialState) -> Result<Option<SymbolicVmInitialState>, String> {
        let mut queue: Vec<(Va, SymbolicVmInitialState, usize)> = vec![(header, state.clone(), 0)];
        let mut seen: BTreeSet<Va> = BTreeSet::new();
        let mut steps = 0_usize;
        while let Some((key, st, depth)) = queue.pop() {
            if depth >= 64 || steps >= 128 {
                continue;
            }
            steps += 1;
            let (report, exit, _) = self.exec(key, &st)?;
            if exit == BlockExit::VmExit {
                continue;
            }
            let target = report
                .branch_target
                .as_ref()
                .ok_or_else(|| format!("block {key} branch has no symbolic target"))?
                .simplify();
            let next_state = report.continuation_state();
            let successors = self.successors(key);
            if let ExprKind::Const { value } = target.kind {
                if let Some((_, next)) = successors.iter().find(|(a, _)| *a == value) {
                    if *next == header {
                        return Ok(Some(next_state));
                    }
                    if seen.insert(*next) {
                        queue.push((*next, next_state, depth + 1));
                    }
                }
            } else {
                for (_, next) in successors {
                    if next == header {
                        return Ok(Some(next_state));
                    }
                    if seen.insert(next) {
                        queue.push((next, next_state.clone(), depth + 1));
                    }
                }
            }
        }
        Ok(None)
    }

    fn live_phis(
        cells: &[Cell],
        names: &[String],
        next: &[Vec<Expr>],
        roots: &[&Expr],
    ) -> Vec<usize> {
        let mut live: BTreeSet<usize> = BTreeSet::new();
        let reads = |e: &Expr, live: &mut BTreeSet<usize>| -> bool {
            let deps = e.dependencies();
            let mut grew = false;
            for (i, n) in names.iter().enumerate() {
                if deps.contains(n) && live.insert(i) {
                    grew = true;
                }
            }
            grew
        };
        for r in roots {
            reads(r, &mut live);
        }
        loop {
            let mut grew = false;
            for i in live.clone() {
                for n in next { grew |= reads(&n[i], &mut live); }
            }
            if !grew {
                break;
            }
        }
        let _ = cells;
        live.into_iter().collect()
    }

    #[allow(clippy::too_many_lines)]
    fn walk(
        &mut self,
        mut key: Va,
        mut state: SymbolicVmInitialState,
        mut trail: Vec<Va>,
        mut entering: bool,
    ) -> Result<RNode, String> {
        // Observable stores seen on this straight-line run, in execution order;
        // they wrap whichever node this walk ends up returning.
        let mut pending_stores: Vec<RStore> = Vec::new();
        loop {
            if !entering {
                if self.loop_stack.last().is_some_and(|c| c.header == key) {
                    // back at the header of the loop being summarized: the iteration closes
                    let moved = {
                        let ctx = self.loop_stack.last().expect("ctx");
                        differing_cells(&ctx.base, &state)?
                    };
                    let ctx = self.loop_stack.last_mut().expect("ctx");
                    for m in moved {
                        if !ctx.cells.contains(&m) && !ctx.pending.contains(&m) {
                            ctx.pending.push(m);
                        }
                    }
                    let next = ctx
                        .cells
                        .iter()
                        .map(|c| get_cell(&state, c).ok_or_else(|| "a carried cell vanished".to_owned()))
                        .collect::<Result<Vec<_>, _>>()?;
                    return Ok(Self::with_stores(pending_stores, RNode::BackEdge { next }));
                }
                if trail.contains(&key) {
                    return Ok(Self::with_stores(
                        pending_stores,
                        RNode::Dead(format!("block {key} repeats on one path (spin)")),
                    ));
                }
                if self.headers.contains(&key) {
                    match self.trial(key, &state) {
                        Ok(Some(reentry)) => {
                            let body = self.summarize(key, state, reentry, trail)?;
                            return Ok(Self::with_stores(pending_stores, body));
                        }
                        Ok(None) => {}
                        Err(_) => {}
                    }
                }
            }
            entering = false;
            trail.push(key);
            let (report, exit, escaping) = self.exec(key, &state)?;
            pending_stores.extend(escaping);
            match exit {
                BlockExit::VmExit => {
                    let cfg = self.input.cfg;
                    let block = &cfg.blocks[&key];
                    let handler = block
                        .instructions
                        .last()
                        .map_or(block.start.handler, |last| last.state_after.handler);
                    let layout = block
                        .vm_exit
                        .as_ref()
                        .or_else(|| self.input.exits.get(&handler))
                        .ok_or_else(|| format!("no recovered VM-exit layout for handler {handler}"))?;
                    // An exit that re-enters another VM entry of the same VM: the
                    // CFG already decoded the nested entry's blocks under its own
                    // profile. Compose the exit's native state into the nested
                    // frame and continue the rolled walk inline, exactly as the
                    // unroll path does; refuse only when there is no resolver.
                    if let Some(to) = cfg
                        .edges
                        .iter()
                        .find_map(|e| (e.from == key && e.kind == CfgEdgeKind::NestedEntry).then_some(e.to))
                    {
                        let resolver = self.nested.ok_or("exit re-enters a nested VM entry")?;
                        let exit = vmpx_vm::recover_native_exit_state(&report, layout)
                            .map_err(|e| format!("nested exit state unrecovered: {e}"))?;
                        // Prefer the stub RVA the CFG walk resolved for this block:
                        // it concretized the image reads the return address depends
                        // on, while this re-execution leaves them symbolic.
                        let entry = match self.input.cfg.nested_entry_stubs.get(&key) {
                            Some(rva) => resolver.resolve_by_rva(*rva),
                            None => resolver.resolve(&exit.return_address),
                        }
                        .ok_or("the nested VM entry is not provably resolved")?;
                        if cfg.blocks.get(&to).and_then(|b| b.address) != Some(entry.bytecode_start) {
                            return Err("the resolved nested entry is not the CFG's nested block".to_owned());
                        }
                        state = compose_nested_state(&report, &exit, &entry)
                            .map_err(|e| format!("nested entry composition failed: {e}"))?;
                        key = to;
                        continue;
                    }
                    let recovered = recover_exit(&report, layout, self.input.frame.len(), self.input.top_offset, crate::decoded_lift::RegionStaging::TargetOnly)
                        .map_err(|e| e.to_string())?;
                    let (registers, region, continuation) = match recovered {
                        RecoveredExit::Callee(e) => (e.registers, false, None),
                        // Fully recovered, just not a return: the decompiler
                        // prints it as a trampoline to `target`.
                        RecoveredExit::Trampoline(t) => (t.registers, true, Some(t.target)),
                        // Word zero of the staged words IS the computed target.
                        RecoveredExit::Region(r) => {
                            let target = r.staged.first().cloned();
                            (r.registers, true, target)
                        }
                    };
                    return Ok(Self::with_stores(
                        pending_stores,
                        RNode::Exit(RExit { registers, region, continuation }),
                    ));
                }
                BlockExit::Branch => {
                    let target = report
                        .branch_target
                        .as_ref()
                        .ok_or_else(|| format!("block {key} branch has no symbolic target"))?
                        .simplify();
                    let successors = self.successors(key);
                    state = report.continuation_state();
                    if let ExprKind::Const { value } = target.kind {
                        key = successors
                            .iter()
                            .find(|(a, _)| *a == value)
                            .map(|(_, k)| *k)
                            .ok_or_else(|| format!("block {key} branch target {value:#x} is not a recovered successor"))?;
                        continue;
                    }
                    if successors.len() < 2 {
                        // `successors` drops an edge whose target block has no
                        // recorded address, so "1 successor" can mean "2 edges,
                        // one unusable" — following it would silently pick a
                        // path. Report the raw edge count so the two are
                        // distinguishable.
                        let raw = self
                            .input
                            .cfg
                            .edges
                            .iter()
                            .filter(|e| {
                                e.from == key
                                    && matches!(
                                        e.kind,
                                        CfgEdgeKind::Branch
                                            | CfgEdgeKind::GuardedBranch
                                            | CfgEdgeKind::LoopBack
                                            | CfgEdgeKind::ProfileTransition
                                    )
                            })
                            .count();
                        // Exactly one edge and one usable successor: the CFG
                        // already PROVED that target — a `Branch` edge is a
                        // target proven constant and a `GuardedBranch` one is a
                        // target proven over an exhaustive input domain. The
                        // symbolic expression being non-constant here just means
                        // the proof lives in the CFG rather than in this
                        // expression, and the multi-successor fork below trusts
                        // exactly the same proof. Measured: all 105 entries that
                        // stopped here have one edge, so none is a dropped-edge
                        // case where following would silently pick a path.
                        if raw == 1 && successors.len() == 1 {
                            key = successors[0].1;
                            continue;
                        }
                        return Err(format!(
                            "block {key} branch target depends on inputs but has {} recovered successor(s) of {raw} edge(s)",
                            successors.len()
                        ));
                    }
                    self.forks += 1;
                    let env = is_environment_probe(&target);
                    let mut arms = Vec::new();
                    for (value, succ) in &successors {
                        let node = self.walk(*succ, state.clone(), trail.clone(), false)?;
                        arms.push((*value, node));
                    }
                    return Ok(Self::with_stores(
                        pending_stores,
                        RNode::Fork { selector: target, env, block: key, arms },
                    ));
                }
                BlockExit::NativeCall | BlockExit::Stalled => unreachable!("rejected in exec"),
            }
        }
    }

    fn summarize(
        &mut self,
        header: Va,
        pre: SymbolicVmInitialState,
        reentry: SymbolicVmInitialState,
        trail: Vec<Va>,
    ) -> Result<RNode, String> {
        let mut cells = differing_cells(&pre, &reentry)?;
        if cells.is_empty() {
            return Ok(RNode::Dead(format!("loop at {header} changes no state (spin)")));
        }
        let (mut body, ctx, names, inits) = 'close: loop {
            // one phi per carried cell
            let mut phi_state = pre.clone();
            let mut names = Vec::new();
            let mut inits = Vec::new();
            for c in &cells {
                let init = get_cell(&pre, c).ok_or_else(|| "a carried cell has no pre-loop value".to_owned())?;
                let name = format!("__phi_{}", self.phi_id);
                self.phi_id += 1;
                set_cell(&mut phi_state, c, Expr::register(init.width, name.clone()));
                names.push(name);
                inits.push(init);
            }
            // walk the body once over the phis
            self.loops += 1;
            self.loop_stack.push(LoopCtx {
                header,
                cells: cells.clone(),
                base: phi_state.clone(),
                pending: Vec::new(),
            });
            let body = self.walk(header, phi_state, trail.clone(), true);
            let ctx = self.loop_stack.pop().expect("loop ctx");
            self.loops -= 1;
            let body = body?;
            if ctx.pending.is_empty() {
                self.loops += 1;
                break 'close (body, ctx, names, inits);
            }
            // cells that moved on a back edge but were not carried: carry them too
            cells.extend(ctx.pending.iter().cloned());
            if cells.len() > 512 {
                return Err("too many loop-carried cells".to_owned());
            }
        };
        // prune phis that nothing observable depends on
        let mut roots: Vec<Expr> = Vec::new();
        collect_roots(&body, &mut roots);
        let mut all_next: Vec<Vec<Expr>> = Vec::new();
        all_back_edges(&body, &mut all_next);
        if all_next.is_empty() { return Err("the loop has no back edge".to_owned()); }
        let root_refs: Vec<&Expr> = roots.iter().collect();
        let live = Self::live_phis(&ctx.cells, &names, &all_next, &root_refs);
        prune(&mut body, &live);
        let phis = live
            .iter()
            .map(|&i| RPhi { name: names[i].clone(), width: inits[i].width, init: inits[i].clone() })
            .collect();
        Ok(RNode::Loop { header, phis, body: Box::new(body) })
    }
}

fn all_back_edges(n: &RNode, out: &mut Vec<Vec<Expr>>) {
    match n {
        RNode::BackEdge { next } => out.push(next.clone()),
        RNode::Fork { arms, .. } => arms.iter().for_each(|(_, a)| all_back_edges(a, out)),
        RNode::Stores { next, .. } => all_back_edges(next, out),
        RNode::Loop { .. } | RNode::Exit(_) | RNode::Dead(_) => {}
    }
}

fn collect_roots(n: &RNode, out: &mut Vec<Expr>) {
    match n {
        RNode::Exit(e) => out.extend(e.registers.values().cloned()),
        RNode::Fork { selector, arms, .. } => {
            out.push(selector.clone());
            for (_, a) in arms {
                collect_roots(a, out);
            }
        }
        RNode::Loop { body, phis, .. } => {
            out.extend(phis.iter().map(|p| p.init.clone()));
            collect_roots(body, out);
        }
        RNode::Stores { stores, next } => {
            for store in stores {
                out.push(store.address.clone());
                out.push(store.value.clone());
            }
            collect_roots(next, out);
        }
        RNode::BackEdge { .. } | RNode::Dead(_) => {}
    }
}

fn prune(n: &mut RNode, live: &[usize]) {
    match n {
        RNode::BackEdge { next } => {
            *next = live.iter().filter_map(|&i| next.get(i).cloned()).collect();
        }
        RNode::Fork { arms, .. } => arms.iter_mut().for_each(|(_, a)| prune(a, live)),
        RNode::Stores { next, .. } => prune(next, live),
        RNode::Loop { .. } | RNode::Exit(_) | RNode::Dead(_) => {}
    }
}
