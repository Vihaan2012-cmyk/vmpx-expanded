//! The devirtualiser core: a per-instruction symbolic executor that follows and
//! resolves control flow from the running state.
//!
//! Each step decodes one instruction from the mutable image, lifts it through
//! the `Ge` algebra (reusing every ISA semantic the native lifter models),
//! composes it into the symbolic [`State`], and resolves the next IP from that
//! state. Direct branches follow their target; an indirect branch (VM dispatch,
//! flattening, `jmp reg`) resolves from the simplified operand -- a concrete
//! value is followed, a `select(cond, A, B)` of constants forks both arms (a
//! data-dependent virtual branch), and anything else is recorded on the
//! frontier. Walking a VM this way peels it: the dispatcher's `jmp handler`
//! resolves per decoded opcode, so the handlers execute and the residual trace
//! is the devirtualised function.

use std::collections::{HashMap, HashSet};

/// A rip revisited more than this many times triggers loop widening.
/// x64 TEB base for `gs:`-relative operands in the loader-entry model (matches
/// the emulator's TEB region). The loader model seeds the TEB/PEB fields here.
pub const GS_BASE: u64 = 0x0000_0030_0000_0000;
/// PEB base the TEB's `gs:[0x60]` slot points to.
pub const PEB_BASE: u64 = 0x0000_0030_1000_0000;

const WIDEN_AT: u32 = 128;
/// A data-dependent branch revisited more than this, still undecidable, is a
/// non-terminating loop: abandon the path rather than spin to the step budget.
const SPIN_LIMIT: u32 = 512;
/// Inlining deeper than this models the call opaquely (bounds recursion/blowup).
const MAX_CALL_DEPTH: usize = 48;

use iced_x86::{
    ConditionCode, Decoder, DecoderOptions, FlowControl, Formatter, Instruction, IntelFormatter,
    OpKind, Register,
};
use vmpx_disasm::{LiftOptions, lift_bytes_with};

use crate::bridge::Ge;
use crate::ir::{BinOp, Dag, Node, Ref, ResizeOp, Width};
use crate::mem::Image;
use crate::simplify::simplify;
use crate::state::{RSP, State};

pub struct Engine {
    pub ge: Ge,
    pub image: Image,
    /// Self-modifying-code byte overlay: concrete writes into the code region
    /// materialise here and the decoder consults it, so unpacked/patched bytes
    /// are executed.
    smc: std::cell::RefCell<HashMap<u64, u8>>,
    /// Memoised bottom-up call summaries: `None` = not summarisable (inline it);
    /// `Some` = the callee's net effect over its symbolic inputs, applied at a
    /// call site by substitution instead of re-walking the callee.
    summaries: std::cell::RefCell<HashMap<u64, Option<Summary>>>,
}

/// A callee's net effect over its symbolic inputs (`rcx_in`, loads, ...).
#[derive(Clone)]
struct Summary {
    writes: Vec<(Ref, Ref)>,
    /// The callee's final register vector, as functions of its symbolic input
    /// registers. `apply_summary` substitutes the caller's state in -- precise
    /// (equivalent to inlining), not a clobber. RSP is excluded on apply (a
    /// balanced call is rsp-neutral from the caller).
    regs: [Ref; 16],
}

#[derive(Debug)]
pub enum Stop {
    Budget,
    Returned,
    Unresolved(u64),
    External(u64),
    Decode(u64),
}

/// A typed unresolved leaf: the structured minimal-oracle residual. The set of
/// these is exactly what, if supplied, would let recovery close.
#[derive(Debug)]
pub enum Leaf {
    /// A computed jump whose target is a function of runtime data.
    IndirectBranch { rip: u64, target: String },
    /// A computed call whose target is a function of runtime data.
    IndirectCall { rip: u64, target: String },
    /// A call out of the analysed image (an import / external routine).
    ExternalCall { target: u64 },
    /// A software interrupt (`int`), e.g. `__fastfail` / a syscall boundary.
    Interrupt { rip: u64 },
    /// Decoding failed (data, or code not yet materialised).
    DecodeFail { rip: u64 },
}

#[derive(Default)]
pub struct Trace {
    /// `(ip, disassembly)` in execution order along the followed path(s).
    pub steps: Vec<(u64, String)>,
    /// Unresolved indirect targets / external leaves blocking full recovery.
    pub frontier: Vec<String>,
    /// The structured minimal-oracle residual (typed leaves).
    pub leaves: Vec<Leaf>,
    /// Explicit control-flow edges `(from_ip, to_ip)` discovered by symbolic
    /// execution -- the symex<->CFG connection as a first-class artifact. A
    /// `to_ip` with more than one distinct `from_ip` is a merge point.
    pub edges: Vec<(u64, u64)>,
    pub stops: Vec<Stop>,
    pub forks: usize,
    /// Fixpoint iterations (CFG abstract-interpretation mode).
    pub cfg_iters: usize,
    /// Distinct basic-block starts discovered (CFG mode).
    pub cfg_blocks: usize,
    /// Per-block recovered effect (CFG mode), for goto-form emission.
    pub cfg_recs: Vec<CfgRec>,
    /// Recovered net effect of each path that reached a clean return.
    pub results: Vec<PathResult>,
}

/// One basic block's recovered effect in CFG mode: the writes it made, its
/// branch condition (if any), successors, and return value (if it returns).
pub struct CfgRec {
    pub start: u64,
    pub writes: Vec<(Ref, Ref)>,
    pub cond: Option<Ref>,
    pub succs: Vec<u64>,
    pub ret: Option<Ref>,
}

/// One returning path: the ordered branch guards taken to reach it, the
/// coalesced non-frame writes, and the return value. Structured into clean C by
/// [`crate::format::render_function`].
pub struct PathResult {
    pub guards: Vec<(Ref, bool)>,
    pub writes: Vec<(Ref, Ref)>,
    pub ret: Ref,
    /// Final register vector on this returning path (for callee summaries).
    pub regs: [Ref; 16],
}

impl Engine {
    #[must_use]
    pub fn new(image: Image) -> Self {
        Engine {
            ge: Ge::new(),
            image,
            smc: std::cell::RefCell::new(HashMap::new()),
            summaries: std::cell::RefCell::new(HashMap::new()),
        }
    }

    /// Clear the expression arena between independent functions (bounds memory
    /// across a whole-binary batch); the mapped image is kept.
    pub fn reset(&mut self) {
        self.ge = Ge::new();
        self.smc.borrow_mut().clear();
        self.summaries.borrow_mut().clear();
    }

    /// Render the recovered paths as one structured, type-recovered C function.
    #[must_use]
    pub fn render(&self, trace: &Trace, name: &str) -> String {
        let dag = self.ge.dag.borrow();
        crate::format::render_function(&dag, name, &trace.results)
    }

    /// Render the recovered CFG (from [`run_cfg`]) as goto-form clean C.
    pub fn render_cfg(&self, trace: &Trace, name: &str) -> String {
        let dag = self.ge.dag.borrow();
        crate::format::render_cfg(&dag, name, &trace.cfg_recs)
    }

    fn opts() -> LiftOptions {
        LiftOptions {
            model_xmm: true,
            opaque_unprovable_load: true,
            assume_stack_disjoint: true,
            absolute_disjoint_from_frame: true,
            entry_args_disjoint_from_frame: true,
            ..LiftOptions::default()
        }
    }

    /// Symbolically execute from `entry`, following and resolving control flow.
    #[must_use]
    pub fn run(&self, entry: u64, budget: usize) -> Trace {
        let initial = {
            let mut dag = self.ge.dag.borrow_mut();
            State::entry(&mut dag, entry)
        };
        self.run_from(initial, budget)
    }

    /// Execute from the OS-loader entry model (see `State::entry_loader`): used to
    /// devirtualise packer bootstraps that depend on loader-committed stack state.
    pub fn run_loader(&self, entry: u64, budget: usize) -> Trace {
        let initial = {
            let mut dag = self.ge.dag.borrow_mut();
            State::entry_loader(&mut dag, entry)
        };
        self.run_from(initial, budget)
    }

    /// Loader entry model for a DLL: the OS calls `DllMain(hinstDLL, fdwReason,
    /// lpReserved)`, so rcx = the module's load base (its `HINSTANCE`), rdx =
    /// DLL_PROCESS_ATTACH (1), r8 = lpReserved. A packer that addresses its data
    /// relative to the module base reads it off rcx; without this it dereferences
    /// a null base.
    pub fn run_loader_dll(&self, entry: u64, budget: usize) -> Trace {
        let initial = {
            let mut dag = self.ge.dag.borrow_mut();
            let mut st = State::entry_loader(&mut dag, entry);
            st.regs[1] = dag.konst(Width::W64, self.image.base); // rcx = hinstDLL
            st.regs[2] = dag.konst(Width::W64, 1); // rdx = DLL_PROCESS_ATTACH
            st.regs[8] = dag.konst(Width::W64, 0); // r8  = lpReserved
            if let Ok(v) = std::env::var("VMPX_GE_R9")
                && let Ok(r9) = u64::from_str_radix(v.trim_start_matches("0x"), 16)
            {
                st.regs[9] = dag.konst(Width::W64, r9);
            } else {
                // r9 is not a DllMain argument; leaving it symbolic lets a dispatch
                // that indexes a table by it enumerate as a jump table instead of
                // collapsing to a single (often null) case.
                st.regs[9] = dag.input(Width::W64, "r9_in");
            }
            st
        };
        self.run_from(initial, budget)
    }

    /// Resolve an import stub: symex from its entry and return the concrete
    /// address it ultimately dispatches to. A VMProtect import thunk (a `call`/
    /// `jmp` into the stub region, or a `add [rsp],N; ret` computed-ret chain,
    /// possibly routed through the VM) ends by transferring to the real API --
    /// `jmp [iat_slot]`. The engine follows the whole dance and the terminal
    /// transfer target (an address outside the image / decode range) is that API
    /// dispatch. Returns `None` if the stub does not resolve to a single target.
    ///
    /// The returned address is the dispatch target; mapping it (or the IAT slot it
    /// is loaded from) to a `(DLL, name)` is the caller's naming step.
    pub fn resolve_import_stub(&self, entry: u64, budget: usize) -> Option<u64> {
        let trace = self.run(entry, budget);
        // The stub's net effect is a single transfer off the image (into the API,
        // whose address the loader supplies and which therefore is not decodable
        // here) -- reported as an External or Decode stop.
        let mut target = None;
        for s in &trace.stops {
            let a = match s {
                Stop::External(a) | Stop::Decode(a) => *a,
                _ => continue,
            };
            match target {
                None => target = Some(a),
                Some(t) if t == a => {}
                Some(_) => return None, // more than one distinct target -> not a clean stub
            }
        }
        target
    }

    /// Execute from an already-built (possibly concretely seeded) state.
    #[must_use]
    pub fn run_from(&self, initial: State, budget: usize) -> Trace {
        let mut trace = Trace::default();
        let mut work: Vec<State> = vec![initial];
        let mut visited: HashSet<(u64, u64)> = HashSet::new();
        let mut heads: HashMap<u64, [Ref; 16]> = HashMap::new();
        let mut revisits: HashMap<u64, u32> = HashMap::new();
        // Branch/jump sites already reported (spin-abandoned, fork-capped, or an
        // unresolved indirect jump): dedup the frontier and stops so a hot site
        // logs once, not once per iteration or per converging path.
        let mut reported_spins: HashSet<u64> = HashSet::new();
        let mut first_sym = false;
        let mut track_prev: Option<u64> = Some(0);
        let mut steps = 0usize;
        // Bound the path explosion. Past the fork cap a data-dependent branch stops
        // forking and follows one arm (the other is recorded as a frontier), and
        // past the DAG ceiling we stop gracefully instead of exhausting memory.
        let max_forks: usize = env_usize("VMPX_GE_MAXFORKS", 4096);
        let max_nodes: usize = env_usize("VMPX_GE_MAXNODES", 8_000_000);

        'paths: while let Some(mut st) = work.pop() {
            loop {
                if steps >= budget {
                    trace.stops.push(Stop::Budget);
                    break 'paths;
                }
                if self.ge.dag.borrow().len() >= max_nodes {
                    trace.frontier.push(format!("DAG node ceiling {max_nodes} reached"));
                    trace.stops.push(Stop::Budget);
                    break 'paths;
                }
                steps += 1;
                let rip = st.rip;
                // Loop widening: a rip revisited many times whose SYMBOLIC values
                // keep changing has a loop-carried variable -- widen it to a fresh
                // unknown so the analysis reaches a fixpoint. A concrete induction
                // variable (e.g. a VM VIP) is left alone, so VM unrolls proceed.
                let prev = heads.get(&rip).copied();
                let n = revisits.entry(rip).or_insert(0);
                *n += 1;
                if *n > WIDEN_AT
                    && let Some(prev) = prev
                {
                    let mut dag = self.ge.dag.borrow_mut();
                    for i in 0..16 {
                        if st.regs[i] != prev[i] && dag.as_const(st.regs[i]).is_none() {
                            let site = dag.konst(Width::W64, rip);
                            let idx = dag.konst(Width::W64, i as u64);
                            st.regs[i] = dag.intrinsic(Width::W64, "loop_var", vec![site, idx]);
                        }
                    }
                }
                heads.insert(rip, st.regs);
                if !visited.insert((rip, fingerprint(&st))) {
                    break; // already explored this exact state; path done
                }
                let Some((inst, bytes)) = self.decode(rip) else {
                    trace.leaves.push(Leaf::DecodeFail { rip });
                    trace.stops.push(Stop::Decode(rip));
                    break;
                };
                trace.steps.push((rip, text(&inst)));
                let len = inst.len();
                if std::env::var("VMPX_GE_DUMPREGS").is_ok() {
                    let dag = self.ge.dag.borrow();
                    let mut s = format!("{rip:x}");
                    for r in &st.regs {
                        match dag.as_const(*r) {
                            Some(c) => s.push_str(&format!(" {c:x}")),
                            None => s.push_str(" SYM"),
                        }
                    }
                    // flags [Cf,Pf,Af,Zf,Sf,Of] as 0/1/x
                    s.push_str(" F:");
                    for f in &st.flags {
                        match dag.as_const(*f) {
                            Some(0) => s.push('0'),
                            Some(_) => s.push('1'),
                            None => s.push('x'),
                        }
                    }
                    eprintln!("{s}");
                }
                if let Ok(w) = std::env::var("VMPX_GE_TRACK") {
                    let ri: usize = w.parse().unwrap_or(3);
                    let dag = self.ge.dag.borrow();
                    let cur = dag.as_const(st.regs[ri]);
                    if cur != track_prev {
                        eprintln!("[track r{ri} @ {rip:#x}] {}", fmt_ref(&dag, st.regs[ri]));
                        track_prev = cur;
                    }
                }
                if std::env::var("VMPX_GE_DBG_FIRSTSYM").is_ok() && !first_sym {
                    let dag = self.ge.dag.borrow();
                    for (i, r) in st.regs.iter().enumerate() {
                        if dag.as_const(*r).is_none() {
                            eprintln!("[firstsym] reg[{i}] non-const entering {rip:#x}: {}", fmt_ref(&dag, *r));
                            drop(dag);
                            first_sym = true;
                            break;
                        }
                    }
                }
                if let Ok(w) = std::env::var("VMPX_GE_WATCH")
                    && u64::from_str_radix(w.trim_start_matches("0x"), 16) == Ok(rip)
                {
                    let names = ["rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"];
                    {
                        let dag = self.ge.dag.borrow();
                        eprint!("[watch {rip:#x}]");
                        for (i, n) in names.iter().enumerate() {
                            eprint!(" {n}={}", fmt_ref(&dag, st.regs[i]));
                        }
                        eprintln!();
                    }
                    // If an env names a probe register-pair base+disp, assemble a load.
                    if let Ok(pr) = std::env::var("VMPX_GE_PROBE") {
                        // Format: "base_idx,disp_idx" e.g. "4,2" for [rsp+rdx]
                        let parts: Vec<&str> = pr.split(',').collect();
                        if parts.len() == 2
                            && let (Ok(bi), Ok(di)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                        {
                            let mut dag = self.ge.dag.borrow_mut();
                            let b = dag.as_const(st.regs[bi]);
                            let d = dag.as_const(st.regs[di]);
                            if let (Some(b), Some(d)) = (b, d) {
                                let a = b.wrapping_add(d);
                                let ar = dag.konst(Width::W64, a);
                                let v = st.mem.load(&mut dag, &self.image, ar, Width::W64);
                                eprintln!("[probe] [r{bi}+r{di}] = [{a:#x}] = {}", fmt_ref(&dag, v));
                            } else {
                                eprintln!("[probe] base/disp not concrete (b={b:?} d={d:?})");
                            }
                        }
                    }
                }

                match inst.flow_control() {
                    FlowControl::Next => {
                        if self.step_data(&mut st, &bytes[..len], rip).is_none() {
                            // unmodelled data op: effect opaque, but keep walking
                        }
                        st.rip = rip + len as u64;
                    }
                    FlowControl::UnconditionalBranch => {
                        st.rip = inst.near_branch_target();
                    }
                    FlowControl::ConditionalBranch => {
                        let taken = inst.near_branch_target();
                        let fall = rip + len as u64;
                        match self.eval_cc(&st, inst.condition_code()) {
                            Some(true) => st.rip = taken,
                            Some(false) => st.rip = fall,
                            None => {
                                let cond = self.cc_expr(&st, inst.condition_code());
                                // Spin detection: a data-dependent branch whose exit we
                                // cannot decide, revisited past the spin limit, is a
                                // non-terminating loop (e.g. a packer decompress loop
                                // whose bound went symbolic under widening). Abandon the
                                // path and report it once instead of looping to budget.
                                if revisits.get(&rip).copied().unwrap_or(0) > SPIN_LIMIT {
                                    if reported_spins.insert(rip) {
                                        let n = revisits[&rip];
                                        trace.frontier.push(format!(
                                            "loop @ {rip:#x}: undecidable exit after {n} iters, abandoned"
                                        ));
                                        trace.leaves.push(Leaf::IndirectBranch {
                                            rip,
                                            target: format!("undecidable loop exit (spun {n}x)"),
                                        });
                                        trace.stops.push(Stop::Unresolved(rip));
                                    }
                                    break;
                                }
                                // Opaque-predicate prune (sound, no solver): if this
                                // exact condition (or its negation) is already assumed
                                // on the path, the branch is not a real fork -- take
                                // the implied arm.
                                let implied = cond.and_then(|c| {
                                    st.guards.iter().find_map(|&(g, taken_before)| {
                                        if g == c {
                                            Some(taken_before)
                                        } else {
                                            None
                                        }
                                    })
                                });
                                if let Some(go_taken) = implied {
                                    st.rip = if go_taken { taken } else { fall };
                                } else if trace.forks >= max_forks {
                                    // Fork cap: follow the taken arm, leave the other
                                    // as an unexplored frontier instead of forking.
                                    if let Some(c) = cond {
                                        st.guards.push((c, true));
                                    }
                                    if reported_spins.insert(rip) {
                                        trace.frontier.push(format!(
                                            "branch @ {rip:#x}: fall-through {fall:#x} unexplored (fork cap)"
                                        ));
                                    }
                                    st.rip = taken;
                                } else {
                                    // Genuine data-dependent branch: explore both arms,
                                    // each carrying its guard.
                                    trace.forks += 1;
                                    let mut nt = st.fork(fall);
                                    if let Some(c) = cond {
                                        nt.guards.push((c, false));
                                        st.guards.push((c, true));
                                    }
                                    work.push(nt);
                                    st.rip = taken;
                                }
                            }
                        }
                    }
                    FlowControl::Call => {
                        let target = inst.near_branch_target();
                        if target == rip + len as u64 {
                            // `call $+5` (call the next instruction): a push-return
                            // obfuscation, not an ABI call. Push the return address and
                            // continue -- no call depth consumed, no register clobber.
                            // VMProtect chains these by the hundred; treating them as
                            // real calls exhausts the depth bound and then clobbers the
                            // caller-saved registers (destroying the VM's VIP/key).
                            self.model_call(&mut st, rip + len as u64);
                            st.rip = target;
                        } else if self.image.contains(target) {
                            // Inline when depth allows: executing the callee with the
                            // caller's concrete state folds far better than substituting
                            // into a pre-built summary expression (a VM decode subroutine
                            // only resolves its dispatch target under concrete inlining).
                            // Summaries are the memoised fallback past the depth bound.
                            if st.depth < MAX_CALL_DEPTH {
                                self.model_call(&mut st, rip + len as u64);
                                st.depth += 1;
                                st.rip = target; // follow in-image callee
                            } else if let Some(s) = self.summary_of(target) {
                                let mut dag = self.ge.dag.borrow_mut();
                                st.apply_summary(&mut dag, &self.image, &s.writes, &s.regs);
                                st.rip = rip + len as u64;
                            } else {
                                let t = self.ge.dag.borrow_mut().konst(Width::W64, target);
                                self.opaque_call(&mut st, rip, t);
                                st.rip = rip + len as u64;
                            }
                        } else {
                            let t = self.ge.dag.borrow_mut().konst(Width::W64, target);
                            self.opaque_call(&mut st, rip, t);
                            trace.leaves.push(Leaf::ExternalCall { target });
                            st.rip = rip + len as u64;
                        }
                    }
                    FlowControl::IndirectCall => {
                        match self.indirect_target(&mut st, &inst, rip, len) {
                            Some(t) if self.image.contains(t) && st.depth < MAX_CALL_DEPTH => {
                                self.model_call(&mut st, rip + len as u64);
                                st.depth += 1;
                                st.rip = t;
                            }
                            _ => {
                                // unresolved/external: opaque call, keep going
                                let v = self.operand_value(&mut st, &inst, rip, len);
                                let tgt = simplify(&mut self.ge.dag.borrow_mut(), v);
                                self.opaque_call(&mut st, rip, tgt);
                                let d = self.ge.dag.borrow().dump(tgt, 6);
                                trace.leaves.push(Leaf::IndirectCall { rip, target: d });
                                st.rip = rip + len as u64;
                            }
                        }
                    }
                    FlowControl::IndirectBranch => {
                        match self.resolve_indirect(&mut st, &inst, rip, len) {
                            Resolved::One(t) => st.rip = t,
                            Resolved::Fork(a, b) => {
                                trace.forks += 1;
                                work.push(st.fork(b));
                                st.rip = a;
                            }
                            Resolved::Multi(targets) => {
                                // Recovered jump table: explore every case.
                                trace.forks += targets.len().saturating_sub(1);
                                for &t in &targets[1..] {
                                    work.push(st.fork(t));
                                }
                                st.rip = targets[0];
                            }
                            Resolved::No => {
                                if reported_spins.insert(rip) {
                                    let d = self.dump_target(&mut st, &inst, rip, len);
                                    trace.frontier.push(format!("indirect jmp @ {rip:#x}: target = {d}"));
                                    trace.leaves.push(Leaf::IndirectBranch { rip, target: d });
                                    trace.stops.push(Stop::Unresolved(rip));
                                }
                                break;
                            }
                        }
                    }
                    FlowControl::Return => {
                        let (target, konst) = self.ret_target(&mut st);
                        if let Some(t) = konst {
                            // A `ret` with a concrete popped address: a computed jump
                            // (push addr; ret) or the return from an inlined callee.
                            self.pop_ret(&mut st);
                            if self.image.contains(t) {
                                st.depth = st.depth.saturating_sub(1);
                                st.rip = t;
                            } else {
                                trace.frontier.push(format!("ret -> external {t:#x}"));
                                trace.stops.push(Stop::External(t));
                                break;
                            }
                        } else if !self.ref_has_image_const(target) {
                            // Target is the symbolic caller return address (no concrete
                            // in-image base): a genuine function return.
                            self.emit_result(&mut st, &mut trace);
                            trace.stops.push(Stop::Returned);
                            break;
                        } else if let Some(targets) = {
                            let dag = self.ge.dag.borrow();
                            enumerate_targets(&dag, target)
                        } {
                            // A computed `ret` over a bounded index: a jump table.
                            self.pop_ret(&mut st);
                            trace.forks += targets.len().saturating_sub(1);
                            for &t in &targets[1..] {
                                work.push(st.fork(t));
                            }
                            st.rip = targets[0];
                        } else {
                            // A computed dispatch whose target carries a concrete
                            // in-image base but folds no further: it is gated on a
                            // runtime readout. Report the formula and the exact
                            // (concrete, out-of-image) memory reads that would close it.
                            let (fmt, reads) = {
                                let dag = self.ge.dag.borrow();
                                (fmt_ref(&dag, target), self.needed_readouts(&dag, target))
                            };
                            let reads_s: Vec<String> =
                                reads.iter().map(|a| format!("{a:#x}")).collect();
                            trace.frontier.push(format!(
                                "computed ret @ {rip:#x}: target = {fmt}; needs readout @ [{}]",
                                reads_s.join(", ")
                            ));
                            trace.leaves.push(Leaf::IndirectBranch { rip, target: fmt });
                            trace.stops.push(Stop::Unresolved(rip));
                            break;
                        }
                    }
                    FlowControl::Interrupt => {
                        trace.frontier.push(format!("interrupt @ {rip:#x}"));
                        trace.leaves.push(Leaf::Interrupt { rip });
                        trace.stops.push(Stop::External(rip));
                        break;
                    }
                    _ => {
                        trace.stops.push(Stop::Unresolved(rip));
                        break;
                    }
                }
                // Record a non-fall-through transfer as an explicit CFG edge.
                if st.rip != rip + len as u64 {
                    trace.edges.push((rip, st.rip));
                }
            }
        }
        trace
    }

    /// CFG abstract-interpretation mode: a worklist over basic blocks that
    /// JOINS predecessor states at merge points (via [`State::join`]) instead of
    /// forking every path. Reaches a fixpoint; re-convergent control flow is
    /// collapsed, so the block/merge count is bounded regardless of branch
    /// count. (Intraprocedural: calls are modelled opaque here.)
    #[must_use]
    pub fn run_cfg(&self, entry: u64, budget: usize) -> Trace {
        use std::collections::VecDeque;
        let mut trace = Trace::default();
        let mut state_in: HashMap<u64, State> = HashMap::new();
        {
            let mut dag = self.ge.dag.borrow_mut();
            state_in.insert(entry, State::entry(&mut dag, entry));
        }
        let mut worklist: VecDeque<u64> = VecDeque::from([entry]);
        let mut block_starts: HashSet<u64> = HashSet::from([entry]);
        let mut targets: HashSet<u64> = HashSet::new();
        let mut iters = 0usize;

        while let Some(bs) = worklist.pop_front() {
            if iters >= budget {
                trace.stops.push(Stop::Budget);
                break;
            }
            iters += 1;
            let mut st = state_in[&bs].clone();
            st.rip = bs;
            let base_stores = st.mem.snapshot_stores().len();
            let mut cond: Option<Ref> = None;
            let mut ret_val: Option<Ref> = None;
            // Execute the block's straight-line body until a terminator or the
            // start of another known block.
            let succs: Vec<u64> = loop {
                let rip = st.rip;
                let Some((inst, bytes)) = self.decode(rip) else { break vec![] };
                let len = inst.len();
                match inst.flow_control() {
                    FlowControl::Next => {
                        self.step_data(&mut st, &bytes[..len], rip);
                        st.rip = rip + len as u64;
                        if targets.contains(&st.rip) {
                            break vec![st.rip]; // fell into another block
                        }
                    }
                    FlowControl::Call => {
                        let t = self.ge.dag.borrow_mut().konst(Width::W64, inst.near_branch_target());
                        self.opaque_call(&mut st, rip, t);
                        st.rip = rip + len as u64;
                    }
                    FlowControl::IndirectCall => {
                        let v = self.operand_value(&mut st, &inst, rip, len);
                        let tgt = simplify(&mut self.ge.dag.borrow_mut(), v);
                        self.opaque_call(&mut st, rip, tgt);
                        st.rip = rip + len as u64;
                    }
                    FlowControl::UnconditionalBranch => break vec![inst.near_branch_target()],
                    FlowControl::ConditionalBranch => {
                        cond = self.cc_expr(&st, inst.condition_code());
                        break vec![inst.near_branch_target(), rip + len as u64];
                    }
                    FlowControl::IndirectBranch => {
                        break match self.resolve_indirect(&mut st, &inst, rip, len) {
                            Resolved::One(t) => vec![t],
                            Resolved::Fork(a, b) => vec![a, b],
                            Resolved::Multi(targets) => targets,
                            Resolved::No => vec![],
                        };
                    }
                    FlowControl::Return => {
                        let r = simplify(&mut self.ge.dag.borrow_mut(), st.regs[0]);
                        ret_val = Some(r);
                        self.emit_result(&mut st, &mut trace);
                        break vec![];
                    }
                    _ => break vec![],
                }
            };
            // Record this block's recovered effect (last write-set wins).
            let writes: Vec<(Ref, Ref)> = {
                let all = st.mem.snapshot_stores();
                let mut dag = self.ge.dag.borrow_mut();
                all[base_stores.min(all.len())..]
                    .iter()
                    .map(|(a, v, _)| (simplify(&mut dag, *a), simplify(&mut dag, *v)))
                    .collect()
            };
            trace.cfg_recs.retain(|r| r.start != bs);
            trace.cfg_recs.push(CfgRec { start: bs, writes, cond, succs: succs.clone(), ret: ret_val });
            for succ in succs {
                trace.edges.push((bs, succ));
                targets.insert(succ);
                block_starts.insert(succ);
                let mut out = st.clone();
                out.rip = succ;
                let changed = match state_in.get(&succ) {
                    None => {
                        state_in.insert(succ, out);
                        true
                    }
                    Some(existing) => {
                        let before = existing.reg_fingerprint();
                        let joined = {
                            let mut dag = self.ge.dag.borrow_mut();
                            existing.join(&mut dag, &out, succ)
                        };
                        if joined.reg_fingerprint() == before {
                            false
                        } else {
                            state_in.insert(succ, joined);
                            true
                        }
                    }
                };
                if changed {
                    worklist.push_back(succ);
                }
            }
        }
        trace.cfg_iters = iters;
        trace.cfg_blocks = block_starts.len();
        trace
    }

    fn decode(&self, rip: u64) -> Option<(Instruction, Vec<u8>)> {
        // Assemble the fetch window byte-by-byte: a written byte (SMC / code the
        // packer unpacked into an allocated or out-of-image buffer) takes priority
        // over the static image, so execution follows a jump into unpacked memory.
        let buf: Vec<u8> = {
            let smc = self.smc.borrow();
            let mut v = Vec::with_capacity(16);
            for i in 0..16u64 {
                if let Some(&byte) = smc.get(&(rip + i)) {
                    v.push(byte);
                } else if let Some(s) = self.image.read(rip + i, 1) {
                    v.push(s[0]);
                } else {
                    break;
                }
            }
            v
        };
        if buf.is_empty() {
            return None;
        }
        let mut dec = Decoder::with_ip(64, &buf, rip, DecoderOptions::NONE);
        if !dec.can_decode() {
            return None;
        }
        let inst = dec.decode();
        if inst.is_invalid() {
            return None;
        }
        Some((inst, buf))
    }

    /// Execute a concrete, counted `rep movs`/`rep stos` directly on the live
    /// state: a real forward byte copy (movs) or fill (stos), then advance
    /// rsi/rdi/rcx. Returns `true` when it handled the instruction; `false` (the
    /// count or a pointer is not concrete, the span is over the bound, or it is not
    /// a counted rep movs/stos) to leave it to the normal symbolic lift.
    fn try_rep_string(&self, st: &mut State, bytes: &[u8], rip: u64) -> bool {
        use iced_x86::Mnemonic;
        const REP_MAX: u64 = 0x4000; // bytes; hard cap on the unroll
        let mut dec = Decoder::with_ip(64, bytes, rip, DecoderOptions::NONE);
        let inst = dec.decode();
        if inst.is_invalid() || !inst.is_string_instruction() {
            return false;
        }
        if !(inst.has_rep_prefix() || inst.has_repe_prefix() || inst.has_repne_prefix()) {
            return false;
        }
        let (is_movs, size) = match inst.mnemonic() {
            Mnemonic::Movsb => (true, 1u64),
            Mnemonic::Movsw => (true, 2),
            Mnemonic::Movsd => (true, 4),
            Mnemonic::Movsq => (true, 8),
            Mnemonic::Stosb => (false, 1),
            Mnemonic::Stosw => (false, 2),
            Mnemonic::Stosd => (false, 4),
            Mnemonic::Stosq => (false, 8),
            _ => return false,
        };
        // Indices into st.regs: rax=0, rcx=1, rsi=6, rdi=7.
        let mut dag = self.ge.dag.borrow_mut();
        let Some(n) = dag.as_const(st.regs[1]) else { return false };
        let total = n.saturating_mul(size);
        if total == 0 || total > REP_MAX {
            return false;
        }
        let Some(di) = dag.as_const(st.regs[7]) else { return false };
        let si = if is_movs {
            match dag.as_const(st.regs[6]) {
                Some(a) => a,
                None => return false,
            }
        } else {
            0
        };
        // DF=0 (forward) -- the ABI guarantee compilers and this VM rely on. A
        // forward byte loop reads each source byte AFTER any earlier destination
        // write, so an overlapping copy replicates exactly as the hardware does.
        if is_movs {
            for i in 0..total {
                let saddr = dag.konst(Width::W64, si.wrapping_add(i));
                let v = st.mem.load(&mut dag, &self.image, saddr, Width::W8);
                let daddr = dag.konst(Width::W64, di.wrapping_add(i));
                st.mem.store(daddr, v, Width::W8);
            }
        } else {
            let fill = st.regs[0]; // rax pattern
            for i in 0..total {
                let shift = (i % size) * 8;
                let byte = if shift == 0 {
                    dag.resize(ResizeOp::Truncate, Width::W8, fill)
                } else {
                    let k = dag.konst(Width::W64, shift);
                    let sh = dag.bin(BinOp::Shr, fill, k);
                    dag.resize(ResizeOp::Truncate, Width::W8, sh)
                };
                let daddr = dag.konst(Width::W64, di.wrapping_add(i));
                st.mem.store(daddr, byte, Width::W8);
            }
        }
        // Advance rsi/rdi by count*size and zero rcx. Build folded constants
        // directly (the pointers and total are concrete here) rather than Add nodes,
        // which this path would not run through the simplifier.
        if is_movs {
            st.regs[6] = dag.konst(Width::W64, si.wrapping_add(total));
        }
        st.regs[7] = dag.konst(Width::W64, di.wrapping_add(total));
        st.regs[1] = dag.konst(Width::W64, 0);
        true
    }

    fn step_data(&self, st: &mut State, bytes: &[u8], rip: u64) -> Option<()> {
        // Concrete `rep movs`/`rep stos`: the lifter only sees symbolic inputs, so
        // it models these as a sound region clobber that loses the moved bytes. Here
        // the live state's count and pointers are concrete, so copy/fill the real
        // bytes instead -- VMProtect relocates its VM state (VIP et al.) with
        // `rep movsb`, and a later read of it must see the moved value.
        if self.try_rep_string(st, bytes, rip) {
            return Some(());
        }
        let sem = lift_bytes_with(&self.ge, bytes, rip, Self::opts()).ok()?;
        let concrete = {
            let mut dag = self.ge.dag.borrow_mut();
            st.apply(&mut dag, &self.image, &sem)
        };
        // Materialise concrete writes into the decode overlay so a later fetch
        // sees the new bytes -- both self-modifying image code and code the packer
        // decompresses/copies into an allocated or otherwise out-of-image buffer
        // (which it then jumps into).
        if !concrete.is_empty() {
            let mut smc = self.smc.borrow_mut();
            for (addr, val, w) in concrete {
                for i in 0..u64::from(w.0) {
                    smc.insert(addr + i, ((val >> (i * 8)) & 0xff) as u8);
                }
            }
        }
        Some(())
    }

    /// Model a call whose target cannot be followed (indirect/external) as an
    /// opaque `icall`: rax gets the result, the volatile registers are clobbered,
    /// rsp is unchanged (call+ret nets to zero), and execution continues after it
    /// -- exactly how a decompiler shows an unresolved call.
    fn opaque_call(&self, st: &mut State, rip: u64, target: Ref) {
        let mut dag = self.ge.dag.borrow_mut();
        // args in Win64 int order: rcx, rdx, r8, r9.
        let mut a = vec![target, st.regs[1], st.regs[2], st.regs[8], st.regs[9]];
        let _ = &mut a;
        let call = dag.intrinsic(Width::W64, "icall", a);
        let site = dag.konst(Width::W64, rip);
        // caller-saved: rax, rcx, rdx, r8, r9, r10, r11
        for i in [1usize, 2, 8, 9, 10, 11] {
            let idx = dag.konst(Width::W64, i as u64);
            st.regs[i] = dag.intrinsic(Width::W64, "clobber", vec![site, idx]);
        }
        st.regs[0] = call;
    }

    /// Recover (and memoise) a straight-line callee's summary, or `None` if it
    /// is not cleanly summarisable (branchy / unresolved) -- then inline it.
    fn summary_of(&self, target: u64) -> Option<Summary> {
        if let Some(s) = self.summaries.borrow().get(&target) {
            return s.clone();
        }
        // Reserve the slot first: a recursive callee then resolves to None.
        self.summaries.borrow_mut().insert(target, None);
        let initial = {
            let mut dag = self.ge.dag.borrow_mut();
            State::entry(&mut dag, target)
        };
        let trace = self.run_from(initial, 4000);
        let summary = if trace.frontier.is_empty()
            && trace.results.len() == 1
            && trace.results[0].guards.is_empty()
            && trace.stops.iter().all(|s| matches!(s, Stop::Returned))
        {
            let p = &trace.results[0];
            Some(Summary { writes: p.writes.clone(), regs: p.regs })
        } else {
            None
        };
        self.summaries.borrow_mut().insert(target, summary.clone());
        summary
    }

    fn model_call(&self, st: &mut State, ret_addr: u64) {
        let mut dag = self.ge.dag.borrow_mut();
        let eight = dag.konst(Width::W64, 8);
        let new_rsp = dag.bin(BinOp::Sub, st.regs[RSP], eight);
        let new_rsp = simplify(&mut dag, new_rsp);
        let ra = dag.konst(Width::W64, ret_addr);
        st.mem.store(new_rsp, ra, Width::W64);
        st.regs[RSP] = new_rsp;
    }

    fn indirect_target(&self, st: &mut State, inst: &Instruction, rip: u64, len: usize) -> Option<u64> {
        let addr = self.operand_value(st, inst, rip, len);
        let mut dag = self.ge.dag.borrow_mut();
        let a = simplify(&mut dag, addr);
        dag.as_const(a)
    }

    fn resolve_indirect(&self, st: &mut State, inst: &Instruction, rip: u64, len: usize) -> Resolved {
        let v = self.operand_value(st, inst, rip, len);
        let mut dag = self.ge.dag.borrow_mut();
        let v = simplify(&mut dag, v);
        if let Some(c) = dag.as_const(v) {
            return Resolved::One(c);
        }
        // SMT gate: a target the rewriter left symbolic may still be a constant
        // hidden behind obfuscation.
        #[cfg(feature = "smt")]
        if let Some(c) = crate::solver::is_constant(&dag, v) {
            return Resolved::One(c);
        }
        // select(cond, A, B) with A,B constant -> a data-dependent virtual branch.
        if let crate::ir::Node::Select { t, f, .. } = *dag.node(v)
            && let (Some(a), Some(b)) = (dag.as_const(t), dag.as_const(f))
        {
            return Resolved::Fork(a, b);
        }
        // Jump table / switch: the target is symbolic but a function of a few
        // small free inputs (a VM opcode byte, a bounded index). Enumerate them
        // and recover every concrete case -- the static jump table.
        if let Some(targets) = enumerate_targets(&dag, v) {
            return match targets.len() {
                0 => Resolved::No,
                1 => Resolved::One(targets[0]),
                2 => Resolved::Fork(targets[0], targets[1]),
                _ => Resolved::Multi(targets),
            };
        }
        // SMT all-SAT: an input-dependent dispatch (a name/opcode switch) whose
        // target RANGE is finite even though the input domain is not. Enumerate
        // the target's reachable values directly. Accept only when the complete
        // set is small AND every value is an in-image code address -- that is a
        // real recovered switch; an unbounded or off-image set is declined.
        #[cfg(feature = "smt")]
        if let Some(targets) = crate::solver::enumerate_values(&dag, v, 64)
            && targets.len() >= 2
            && targets.iter().all(|&t| self.image.contains(t))
        {
            return match targets.len() {
                2 => Resolved::Fork(targets[0], targets[1]),
                _ => Resolved::Multi(targets),
            };
        }
        // SMT, memory-aware: a dispatch keyed on an unknown value that reads an
        // image table (`target = base + f(key, mem[g(key)])`, e.g. a register the
        // loader provides and VMProtect decrypts a handler table with). Bind each
        // read to the real image bytes over its bounded address range and solve
        // `target in image` -- recovering the reachable handlers without the key.
        #[cfg(feature = "smt")]
        if let Some(targets) = self.keyed_targets(&dag, v)
            && (1..=256).contains(&targets.len())
        {
            return match targets.len() {
                1 => Resolved::One(targets[0]),
                2 => Resolved::Fork(targets[0], targets[1]),
                _ => Resolved::Multi(targets),
            };
        }
        Resolved::No
    }

    /// Resolve a memory-keyed dispatch via the SMT gate: bind each image read in
    /// `target` to the real bytes over its (bounded) address range, then enumerate
    /// the targets that land in the image. Recovers a handler table the protector
    /// decrypts with an unknown key, without solving for the key. `None` unless the
    /// reads have bounded, image-resolvable addresses.
    #[cfg(feature = "smt")]
    fn keyed_targets(&self, dag: &Dag, target: Ref) -> Option<Vec<u64>> {
        const CUT_BYTES: u8 = 2;
        const MAX_ADDR_DOMAIN: u64 = 1 << 12;
        let dbg = std::env::var("VMPX_GE_DBG_KEYED").is_ok();
        let mut loads = Vec::new();
        collect_loads(dag, target, &mut std::collections::HashSet::new(), &mut loads);
        if dbg {
            eprintln!("[keyed] {} load(s) in target", loads.len());
        }
        if loads.is_empty() {
            return None;
        }
        let mut models: Vec<(Ref, Ref, Vec<(u64, u64)>)> = Vec::new();
        for (lref, addr, w) in loads {
            let Some(cuts) = narrow_cuts(dag, addr, CUT_BYTES) else {
                if dbg {
                    eprintln!("[keyed] load {lref}: address has a wide free leaf -> bail");
                }
                return None;
            };
            if dbg {
                eprintln!("[keyed] load {lref} w{}: {} address cut(s)", w.0, cuts.len());
            }
            if cuts.is_empty() {
                // Address is already concrete: a single image read.
                let a = eval_concrete(dag, addr, &std::collections::HashMap::new())?;
                let v = self.image.read_uint(a, w)?;
                models.push((lref, addr, vec![(a, v)]));
                continue;
            }
            let widths: Vec<u32> = cuts.iter().map(|&c| u32::from(dag.width(c).0) * 8).collect();
            let mut domain: u64 = 1;
            for &b in &widths {
                domain = domain.checked_mul(1u64.checked_shl(b)?)?;
                if domain > MAX_ADDR_DOMAIN {
                    return None;
                }
            }
            let mut pairs: Vec<(u64, u64)> = Vec::new();
            let mut assign = std::collections::HashMap::new();
            for combo in 0..domain {
                let mut rem = combo;
                for (i, &c) in cuts.iter().enumerate() {
                    let span = 1u64 << widths[i];
                    assign.insert(c, rem % span);
                    rem /= span;
                }
                if let Some(a) = eval_concrete(dag, addr, &assign)
                    && let Some(v) = self.image.read_uint(a, w)
                {
                    pairs.push((a, v));
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            if dbg {
                eprintln!("[keyed] load {lref}: {} image addr/val pair(s)", pairs.len());
            }
            if pairs.is_empty() {
                return None;
            }
            models.push((lref, addr, pairs));
        }
        let lo = self.image.base;
        let hi = self.image.base + self.image.bytes.len() as u64;
        let r = crate::solver::solve_keyed(dag, target, &models, lo, hi, 256);
        if dbg {
            eprintln!("[keyed] solve -> {:?}", r.as_ref().map(std::vec::Vec::len));
        }
        r.filter(|t| t.iter().all(|&a| self.image.contains(a)))
    }

    /// The value of a jmp/call operand: a register's state value, or `[mem]`.
    fn operand_value(&self, st: &mut State, inst: &Instruction, rip: u64, len: usize) -> Ref {
        match inst.op0_kind() {
            OpKind::Register => {
                let idx = reg_index(inst.op0_register());
                idx.map_or_else(
                    || self.ge.dag.borrow_mut().intrinsic(Width::W64, "bad_reg", vec![]),
                    |i| st.regs[i],
                )
            }
            OpKind::Memory => {
                let addr = self.mem_operand_addr(st, inst, rip, len);
                let mut dag = self.ge.dag.borrow_mut();
                let addr = simplify(&mut dag, addr);
                st.mem.load(&mut dag, &self.image, addr, Width::W64)
            }
            _ => {
                // near-branch handled by caller; anything else is opaque
                self.ge.dag.borrow_mut().intrinsic(Width::W64, "bad_operand", vec![])
            }
        }
    }

    fn mem_operand_addr(&self, st: &mut State, inst: &Instruction, _rip: u64, _len: usize) -> Ref {
        let mut dag = self.ge.dag.borrow_mut();
        // iced's `memory_displacement64()` already folds the RIP into an absolute
        // address for RIP/EIP-relative operands, so the base is added only for a
        // real GPR base (adding RIP here would double-count it).
        let mut acc = dag.konst(Width::W64, inst.memory_displacement64());
        let base = inst.memory_base();
        if base != Register::RIP
            && base != Register::EIP
            && let Some(i) = reg_index(base)
        {
            acc = dag.bin(BinOp::Add, acc, st.regs[i]);
        }
        if let Some(i) = reg_index(inst.memory_index()) {
            let scale = dag.konst(Width::W64, u64::from(inst.memory_index_scale()));
            let idx = dag.bin(BinOp::Mul, st.regs[i], scale);
            acc = dag.bin(BinOp::Add, acc, idx);
        }
        // A `gs:`-relative operand addresses the TEB (x64). Add the TEB base so the
        // TEB/PEB the loader model populated is read (the PEB pointer at gs:[0x60],
        // stack bounds, etc.) instead of a near-null address.
        if inst.segment_prefix() == Register::GS {
            let gs = dag.konst(Width::W64, GS_BASE);
            acc = dag.bin(BinOp::Add, acc, gs);
        }
        acc
    }

    /// The popped return target `[rsp]` (simplified), with its concrete value if
    /// it folds to one. Does not advance rsp.
    fn ret_target(&self, st: &mut State) -> (Ref, Option<u64>) {
        let mut dag = self.ge.dag.borrow_mut();
        let t = st.mem.load(&mut dag, &self.image, st.regs[RSP], Width::W64);
        let t = simplify(&mut dag, t);
        let c = dag.as_const(t);
        (t, c)
    }

    /// Advance rsp past the popped return address.
    fn pop_ret(&self, st: &mut State) {
        let mut dag = self.ge.dag.borrow_mut();
        let eight = dag.konst(Width::W64, 8);
        let nr = dag.bin(BinOp::Add, st.regs[RSP], eight);
        st.regs[RSP] = simplify(&mut dag, nr);
    }

    /// True if any constant embedded in `r` is a VA inside the image: the mark of
    /// a computed address (handler/dispatch target) rather than a pure symbolic
    /// value such as the caller's return address.
    fn ref_has_image_const(&self, r: Ref) -> bool {
        let dag = self.ge.dag.borrow();
        let mut seen = std::collections::HashSet::new();
        self.walk_image_const(&dag, r, &mut seen)
    }

    fn walk_image_const(&self, dag: &Dag, r: Ref, seen: &mut std::collections::HashSet<Ref>) -> bool {
        if !seen.insert(r) {
            return false;
        }
        match dag.node(r).clone() {
            Node::Const { val, .. } => self.image.contains(val),
            Node::Input { .. } => false,
            Node::Unary { a, .. } | Node::Resize { a, .. } | Node::Load { addr: a, .. } => {
                self.walk_image_const(dag, a, seen)
            }
            Node::Bin { a, b, .. } => {
                self.walk_image_const(dag, a, seen) || self.walk_image_const(dag, b, seen)
            }
            Node::Select { cond, t, f, .. } => {
                self.walk_image_const(dag, cond, seen)
                    || self.walk_image_const(dag, t, seen)
                    || self.walk_image_const(dag, f, seen)
            }
            Node::Intrinsic { args, .. } => {
                args.iter().any(|&a| self.walk_image_const(dag, a, seen))
            }
        }
    }

    /// Concrete, out-of-image load addresses `r` depends on: exactly the runtime
    /// memory reads whose values, if supplied, would let the target fold.
    fn needed_readouts(&self, dag: &Dag, r: Ref) -> Vec<u64> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        self.walk_readouts(dag, r, &mut seen, &mut out);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn walk_readouts(
        &self,
        dag: &Dag,
        r: Ref,
        seen: &mut std::collections::HashSet<Ref>,
        out: &mut Vec<u64>,
    ) {
        if !seen.insert(r) {
            return;
        }
        match dag.node(r).clone() {
            Node::Const { .. } | Node::Input { .. } => {}
            Node::Load { addr, .. } => {
                if let Some(a) = dag.as_const(addr) {
                    if !self.image.contains(a) {
                        out.push(a);
                    }
                }
                self.walk_readouts(dag, addr, seen, out);
            }
            Node::Unary { a, .. } | Node::Resize { a, .. } => self.walk_readouts(dag, a, seen, out),
            Node::Bin { a, b, .. } => {
                self.walk_readouts(dag, a, seen, out);
                self.walk_readouts(dag, b, seen, out);
            }
            Node::Select { cond, t, f, .. } => {
                self.walk_readouts(dag, cond, seen, out);
                self.walk_readouts(dag, t, seen, out);
                self.walk_readouts(dag, f, seen, out);
            }
            Node::Intrinsic { args, .. } => {
                for a in args {
                    self.walk_readouts(dag, a, seen, out);
                }
            }
        }
    }

    /// On a clean return, record the path's net observable effect: writes to
    /// non-frame memory (coalesced, last-write-per-address) and the return value
    /// (rax), all simplified. Stack-frame scratch writes are dropped.
    fn emit_result(&self, st: &mut State, trace: &mut Trace) {
        let mut dag = self.ge.dag.borrow_mut();
        let mut coalesced: Vec<(Ref, Ref)> = Vec::new();
        for (a, v, _w) in st.mem.snapshot_stores() {
            let a = simplify(&mut dag, a);
            if is_rsp_base(&dag, a) {
                continue; // frame scratch, not observable output
            }
            let v = simplify(&mut dag, v);
            if let Some(slot) = coalesced.iter_mut().find(|(ea, _)| *ea == a) {
                slot.1 = v;
            } else {
                coalesced.push((a, v));
            }
        }
        let ret = simplify(&mut dag, st.regs[0]);
        let mut regs = st.regs;
        for r in &mut regs {
            *r = simplify(&mut dag, *r);
        }
        let guards: Vec<(Ref, bool)> =
            st.guards.iter().map(|(c, t)| (simplify(&mut dag, *c), *t)).collect();
        trace.results.push(PathResult { guards, writes: coalesced, ret, regs });
    }

    fn dump_target(&self, st: &mut State, inst: &Instruction, rip: u64, len: usize) -> String {
        let v = self.operand_value(st, inst, rip, len);
        let mut dag = self.ge.dag.borrow_mut();
        let v = simplify(&mut dag, v);
        let depth = std::env::var("VMPX_GE_DUMPDEPTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        dag.dump(v, depth)
    }

    fn eval_cc(&self, st: &State, cc: ConditionCode) -> Option<bool> {
        let r = self.cc_expr(st, cc)?;
        if let Some(c) = self.ge.dag.borrow().as_const(r) {
            return Some(c & 1 == 1);
        }
        // The rewriter couldn't fold it; ask the SMT gate whether the predicate
        // is actually constant (an opaque predicate) and resolve it if so.
        #[cfg(feature = "smt")]
        {
            let dag = self.ge.dag.borrow();
            if let Some(c) = crate::solver::is_constant(&dag, r) {
                return Some(c & 1 == 1);
            }
        }
        None
    }

    /// The simplified 0/1 condition expression for `cc`, over the flag slots.
    fn cc_expr(&self, st: &State, cc: ConditionCode) -> Option<Ref> {
        let mut dag = self.ge.dag.borrow_mut();
        let f = |i: usize| st.flags[i];
        let one = dag.konst(Width::W8, 1);
        let not = |dag: &mut crate::ir::Dag, x: Ref| dag.bin(BinOp::Xor, x, one);
        let (cf, pf, zf, sf, of) = (f(0), f(1), f(3), f(4), f(5));
        let expr = match cc {
            ConditionCode::o => of,
            ConditionCode::no => not(&mut dag, of),
            ConditionCode::b => cf,
            ConditionCode::ae => not(&mut dag, cf),
            ConditionCode::e => zf,
            ConditionCode::ne => not(&mut dag, zf),
            ConditionCode::be => dag.bin(BinOp::Or, cf, zf),
            ConditionCode::a => {
                let ncf = not(&mut dag, cf);
                let nzf = not(&mut dag, zf);
                dag.bin(BinOp::And, ncf, nzf)
            }
            ConditionCode::s => sf,
            ConditionCode::ns => not(&mut dag, sf),
            ConditionCode::p => pf,
            ConditionCode::np => not(&mut dag, pf),
            ConditionCode::l => dag.bin(BinOp::Xor, sf, of),
            ConditionCode::ge => {
                let x = dag.bin(BinOp::Xor, sf, of);
                not(&mut dag, x)
            }
            ConditionCode::le => {
                let x = dag.bin(BinOp::Xor, sf, of);
                dag.bin(BinOp::Or, zf, x)
            }
            ConditionCode::g => {
                let x = dag.bin(BinOp::Xor, sf, of);
                let nx = not(&mut dag, x);
                let nzf = not(&mut dag, zf);
                dag.bin(BinOp::And, nzf, nx)
            }
            ConditionCode::None => return None,
        };
        let s = simplify(&mut dag, expr);
        Some(s)
    }
}

enum Resolved {
    One(u64),
    Fork(u64, u64),
    /// A jump table / switch: every concrete target the dispatch can take,
    /// recovered by bounded enumeration of its small free inputs.
    Multi(Vec<u64>),
    No,
}

/// Recover a jump table: if `target` is symbolic but a function of a small set
/// of small-width free inputs (unresolved `Load`s / `Input`s), enumerate them
/// and return every distinct concrete target. `None` if the free domain is too
/// large or the expression doesn't evaluate concretely (e.g. an opaque
/// intrinsic). Sound: a VM switch/opcode dispatch is a pure function of a
/// bounded selector, so enumerating it recovers exactly its cases.
pub(crate) fn enumerate_targets(dag: &Dag, target: Ref) -> Option<Vec<u64>> {
    /// Largest product of free-input domains we will enumerate.
    const MAX_DOMAIN: u64 = 1 << 16;
    /// Most distinct targets we accept as a jump table.
    const MAX_TARGETS: usize = 256;

    /// A value this many bytes wide or narrower is a "cut": a bounded selector we
    /// enumerate (a VM opcode byte, a masked index, a word read). A wider free
    /// value reaching the target directly means it is not a bounded dispatch.
    const CUT_BYTES: u8 = 2;

    // Collect distinct bounded "cut" leaves, cutting the walk at each narrow
    // Load / Truncate / Input so the wide input beneath it is not counted. A
    // wide free Load/Input (not behind a cut) or an opaque intrinsic means the
    // target is genuinely unbounded -> decline.
    let mut leaves: Vec<Ref> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![target];
    while let Some(r) = stack.pop() {
        if !seen.insert(r) {
            continue;
        }
        match dag.node(r) {
            Node::Const { .. } => {}
            Node::Load { w, .. } | Node::Input { w, .. } => {
                if w.0 > CUT_BYTES {
                    return None; // a wide free value reaches the target directly
                }
                if !leaves.contains(&r) {
                    leaves.push(r);
                }
            }
            // A truncation to a narrow width is a cut: its value has only `w`
            // bytes of entropy regardless of the wide expression beneath it.
            Node::Resize { op: crate::ir::ResizeOp::Truncate, w, .. } if w.0 <= CUT_BYTES => {
                if !leaves.contains(&r) {
                    leaves.push(r);
                }
            }
            Node::Unary { a, .. } | Node::Resize { a, .. } => stack.push(*a),
            Node::Bin { a, b, .. } => {
                stack.push(*a);
                stack.push(*b);
            }
            Node::Select { cond, t, f, .. } => {
                stack.push(*cond);
                stack.push(*t);
                stack.push(*f);
            }
            // An opaque intrinsic can't be enumerated -> give up.
            Node::Intrinsic { .. } => return None,
        }
    }
    if leaves.is_empty() {
        return None; // pure-const should have folded already
    }
    // Each cut's domain is 2^(8*width); bound the total product.
    let mut domain: u64 = 1;
    for &l in &leaves {
        let bits = u32::from(dag.width(l).0) * 8;
        let d = 1u64.checked_shl(bits)?;
        domain = domain.checked_mul(d)?;
        if domain > MAX_DOMAIN {
            return None;
        }
    }
    // Enumerate the cartesian product of leaf values and collect distinct targets.
    let mut out: Vec<u64> = Vec::new();
    let widths: Vec<u32> = leaves.iter().map(|&l| u32::from(dag.width(l).0) * 8).collect();
    let mut assign: std::collections::HashMap<Ref, u64> = std::collections::HashMap::new();
    for combo in 0..domain {
        let mut rem = combo;
        for (i, &l) in leaves.iter().enumerate() {
            let bits = widths[i];
            let span = 1u64.checked_shl(bits).unwrap_or(0);
            let v = if span == 0 { rem } else { rem % span };
            rem = if span == 0 { 0 } else { rem / span };
            assign.insert(l, v);
        }
        let t = eval_concrete(dag, target, &assign)?;
        if !out.contains(&t) {
            out.push(t);
            if out.len() > MAX_TARGETS {
                return None;
            }
        }
    }
    out.sort_unstable();
    Some(out)
}

/// Collect the narrow "cut" leaves of `r` (Load/Input/Truncate of width
/// <= `cut_bytes`); `None` if a wide free Load/Input/Intrinsic reaches `r`
/// directly (its domain is then unbounded).
fn narrow_cuts(dag: &Dag, r: Ref, cut_bytes: u8) -> Option<Vec<Ref>> {
    let mut leaves = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![r];
    while let Some(c) = stack.pop() {
        if !seen.insert(c) {
            continue;
        }
        match dag.node(c) {
            Node::Const { .. } => {}
            Node::Load { w, .. } | Node::Input { w, .. } => {
                if w.0 > cut_bytes {
                    return None;
                }
                if !leaves.contains(&c) {
                    leaves.push(c);
                }
            }
            Node::Resize { op: crate::ir::ResizeOp::Truncate, w, .. } if w.0 <= cut_bytes => {
                if !leaves.contains(&c) {
                    leaves.push(c);
                }
            }
            Node::Unary { a, .. } | Node::Resize { a, .. } => stack.push(*a),
            Node::Bin { a, b, .. } => {
                stack.push(*a);
                stack.push(*b);
            }
            Node::Select { cond, t, f, .. } => {
                stack.push(*cond);
                stack.push(*t);
                stack.push(*f);
            }
            Node::Intrinsic { .. } => return None,
        }
    }
    Some(leaves)
}

/// Collect every `Load` node reachable from `r` as `(load_ref, addr_ref, width)`.
fn collect_loads(dag: &Dag, r: Ref, seen: &mut std::collections::HashSet<Ref>, out: &mut Vec<(Ref, Ref, Width)>) {
    if !seen.insert(r) {
        return;
    }
    match dag.node(r).clone() {
        Node::Load { w, addr } => {
            out.push((r, addr, w));
            collect_loads(dag, addr, seen, out);
        }
        Node::Const { .. } | Node::Input { .. } => {}
        Node::Unary { a, .. } | Node::Resize { a, .. } => collect_loads(dag, a, seen, out),
        Node::Bin { a, b, .. } => {
            collect_loads(dag, a, seen, out);
            collect_loads(dag, b, seen, out);
        }
        Node::Select { cond, t, f, .. } => {
            collect_loads(dag, cond, seen, out);
            collect_loads(dag, t, seen, out);
            collect_loads(dag, f, seen, out);
        }
        Node::Intrinsic { args, .. } => {
            for a in args {
                collect_loads(dag, a, seen, out);
            }
        }
    }
}

/// Concretely evaluate `r` with the free leaves fixed by `assign`. `None` if a
/// node can't be evaluated (an opaque intrinsic, or a leaf not in `assign`).
fn eval_concrete(dag: &Dag, r: Ref, assign: &std::collections::HashMap<Ref, u64>) -> Option<u64> {
    if let Some(&v) = assign.get(&r) {
        return Some(v & dag.width(r).mask());
    }
    match dag.node(r) {
        Node::Const { val, w } => Some(val & w.mask()),
        Node::Input { .. } | Node::Load { .. } => None, // free, but not assigned
        Node::Unary { op, w, a } => Some(crate::simplify::eval_un(*op, *w, eval_concrete(dag, *a, assign)?)),
        Node::Bin { op, w, a, b } => Some(crate::simplify::eval_bin(
            *op,
            *w,
            eval_concrete(dag, *a, assign)?,
            eval_concrete(dag, *b, assign)?,
        )),
        Node::Resize { op, w, a } => {
            let from = dag.width(*a);
            Some(crate::simplify::eval_resize(*op, *w, from, eval_concrete(dag, *a, assign)?))
        }
        Node::Select { cond, t, f, .. } => {
            if eval_concrete(dag, *cond, assign)? & 1 == 1 {
                eval_concrete(dag, *t, assign)
            } else {
                eval_concrete(dag, *f, assign)
            }
        }
        Node::Intrinsic { .. } => None,
    }
}

/// Whether `addr` is a pure stack-frame slot (`rsp_in +/- constants`).
fn is_rsp_base(dag: &Dag, addr: Ref) -> bool {
    let mut cur = addr;
    loop {
        match dag.node(cur) {
            Node::Bin { op: BinOp::Add | BinOp::Sub, a, b, .. } => {
                if dag.as_const(*b).is_some() {
                    cur = *a;
                } else if dag.as_const(*a).is_some() {
                    cur = *b;
                } else {
                    return false;
                }
            }
            Node::Input { name, .. } => return dag.str_name(*name) == "rsp_in",
            _ => return false,
        }
    }
}

fn reg_index(r: Register) -> Option<usize> {
    let full = r.full_register();
    let names = [
        Register::RAX, Register::RCX, Register::RDX, Register::RBX, Register::RSP, Register::RBP,
        Register::RSI, Register::RDI, Register::R8, Register::R9, Register::R10, Register::R11,
        Register::R12, Register::R13, Register::R14, Register::R15,
    ];
    names.iter().position(|x| *x == full)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn fingerprint(st: &State) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for r in &st.regs {
        h = (h ^ u64::from(*r)).wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn text(inst: &Instruction) -> String {
    let mut s = String::new();
    IntelFormatter::new().format(inst, &mut s);
    s
}

fn fmt_ref(dag: &crate::ir::Dag, r: crate::ir::Ref) -> String {
    let d: u32 = std::env::var("VMPX_GE_DEBUG_DEPTH").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    fmt_ref_d(dag, r, d)
}
fn fmt_ref_d(dag: &crate::ir::Dag, r: crate::ir::Ref, d: u32) -> String {
    use crate::ir::Node;
    if d == 0 {
        return "..".into();
    }
    match dag.node(r).clone() {
        Node::Const { val, .. } => format!("{val:#x}"),
        Node::Input { name, .. } => dag.str_name(name).to_owned(),
        Node::Unary { op, a, .. } => format!("{op:?}({})", fmt_ref_d(dag, a, d - 1)),
        Node::Bin { op, a, b, .. } => {
            format!("{op:?}({},{})", fmt_ref_d(dag, a, d - 1), fmt_ref_d(dag, b, d - 1))
        }
        Node::Resize { op, a, .. } => format!("{op:?}({})", fmt_ref_d(dag, a, d - 1)),
        Node::Select { cond, t, f, .. } => format!(
            "ite({},{},{})",
            fmt_ref_d(dag, cond, d - 1),
            fmt_ref_d(dag, t, d - 1),
            fmt_ref_d(dag, f, d - 1)
        ),
        Node::Load { addr, w } => format!("load{:?}[{}]", w, fmt_ref_d(dag, addr, d - 1)),
        Node::Intrinsic { name, args, .. } => {
            let a: Vec<String> = args.iter().map(|&x| fmt_ref_d(dag, x, d - 1)).collect();
            format!("{}({})", dag.str_name(name), a.join(","))
        }
    }
}
