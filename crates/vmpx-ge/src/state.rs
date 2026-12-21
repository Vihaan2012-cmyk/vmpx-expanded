//! Symbolic machine state and the substitution that composes a single lifted
//! instruction's effect into the running state.
//!
//! Each instruction is lifted (through the `Ge` algebra) into a block semantics
//! expressed over block-entry inputs (`rax_in`, `cf_in`, memory `Load`s). To
//! advance the state we substitute the *current* state's expressions for those
//! inputs and resolve the loads against the current memory, then simplify. The
//! result is each register/flag/memory value expressed over the function-entry
//! inputs -- whole-function symbolic propagation, one instruction at a time.

use std::collections::HashMap;

use crate::ir::{Dag, Node, Ref, Width};
use crate::mem::{AbstractMem, Image};
use crate::simplify::simplify;

pub const REG_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
pub const FLAG_NAMES: [&str; 6] = ["cf", "pf", "af", "zf", "sf", "of"];
pub const RSP: usize = 4;

#[derive(Clone)]
pub struct State {
    pub regs: [Ref; 16],
    pub flags: [Ref; 6],
    pub mem: AbstractMem,
    pub rip: u64,
    /// Branch conditions taken to reach this state: `(condition, was_taken)`.
    pub guards: Vec<(Ref, bool)>,
    /// Inlined-call nesting depth (bounds interprocedural following/recursion).
    pub depth: usize,
}

impl State {
    /// Fresh entry state: every register/flag is its symbolic `*_in` input.
    pub fn entry(dag: &mut Dag, rip: u64) -> State {
        let mut regs = [0u32; 16];
        for (i, name) in REG_NAMES.iter().enumerate() {
            regs[i] = dag.input(Width::W64, &format!("{name}_in"));
        }
        // Concrete, page-aligned entry RSP. A VM addresses its own stack frame
        // RELATIVE to the entry RSP (translation-invariant), and some protectors
        // mask it (`(rsp-k) & ~0xff | ...`) -- a symbolic base never folds, so the
        // VIP/operand reads stay opaque and dispatch can't resolve. A concrete
        // aligned base makes the VM's self-writes and reads fold self-consistently
        // (sound: the recovered semantics don't depend on the absolute value), far
        // above the image so caller/arg slots above entry stay distinct.
        regs[RSP] = dag.konst(Width::W64, 0x0000_7fff_0000_0000);
        let mut flags = [0u32; 6];
        for (i, name) in FLAG_NAMES.iter().enumerate() {
            flags[i] = dag.input(Width::W8, &format!("{name}_in"));
        }
        State { regs, flags, mem: AbstractMem::new(), rip, guards: Vec::new(), depth: 0 }
    }

    pub fn fork(&self, rip: u64) -> State {
        State {
            regs: self.regs,
            flags: self.flags,
            mem: self.mem.fork(),
            rip,
            guards: self.guards.clone(),
            depth: self.depth,
        }
    }

    /// Join two predecessor states at a merge point: a register/flag that
    /// differs becomes a `phi` of the merge site (SSA-style), and memory joins
    /// soundly. This is the primitive the CFG abstract-interpretation fixpoint
    /// uses to collapse re-convergent paths instead of forking them.
    #[must_use]
    pub fn join(&self, dag: &mut Dag, other: &State, rip: u64) -> State {
        let site = dag.konst(Width::W64, rip);
        let mut regs = self.regs;
        for i in 0..16 {
            if regs[i] != other.regs[i] {
                let idx = dag.konst(Width::W64, i as u64);
                regs[i] = dag.intrinsic(Width::W64, "phi", vec![site, idx]);
            }
        }
        let mut flags = self.flags;
        for i in 0..6 {
            if flags[i] != other.flags[i] {
                let idx = dag.konst(Width::W64, 100 + i as u64);
                flags[i] = dag.intrinsic(Width::W8, "phi", vec![site, idx]);
            }
        }
        State {
            regs,
            flags,
            mem: self.mem.join(&other.mem),
            rip,
            guards: Vec::new(),
            depth: self.depth.min(other.depth),
        }
    }

    /// A fingerprint of the register file (for fixpoint change detection).
    #[must_use]
    pub fn reg_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for r in &self.regs {
            h = (h ^ u64::from(*r)).wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    /// Map an input name id to the current state slot it refers to.
    fn lookup(&self, dag: &Dag, name_id: u32) -> Option<Ref> {
        let s = dag.str_name(name_id);
        let base = s.strip_suffix("_in")?;
        if let Some(i) = REG_NAMES.iter().position(|r| *r == base) {
            return Some(self.regs[i]);
        }
        if let Some(i) = FLAG_NAMES.iter().position(|f| *f == base) {
            return Some(self.flags[i]);
        }
        None
    }

    /// Substitute current state into an expression over block-entry inputs,
    /// resolving memory loads against the current memory. Memoised per call.
    fn subst(&self, dag: &mut Dag, image: &Image, r: Ref, memo: &mut HashMap<Ref, Ref>) -> Ref {
        if let Some(&v) = memo.get(&r) {
            return v;
        }
        let out = match dag.node(r).clone() {
            Node::Const { .. } => r,
            Node::Input { name, .. } => self.lookup(dag, name).unwrap_or(r),
            Node::Unary { op, a, .. } => {
                let a = self.subst(dag, image, a, memo);
                dag.unary(op, a)
            }
            Node::Bin { op, a, b, .. } => {
                let a = self.subst(dag, image, a, memo);
                let b = self.subst(dag, image, b, memo);
                dag.bin(op, a, b)
            }
            Node::Resize { op, w, a } => {
                let a = self.subst(dag, image, a, memo);
                dag.resize(op, w, a)
            }
            Node::Select { cond, t, f, .. } => {
                let cond = self.subst(dag, image, cond, memo);
                let t = self.subst(dag, image, t, memo);
                let f = self.subst(dag, image, f, memo);
                dag.select(cond, t, f)
            }
            Node::Load { w, addr } => {
                let addr = self.subst(dag, image, addr, memo);
                let addr = simplify(dag, addr);
                self.mem.load(dag, image, addr, w)
            }
            Node::Intrinsic { w, name, args } => {
                let args: Vec<Ref> = args.iter().map(|&a| self.subst(dag, image, a, memo)).collect();
                let name = dag.str_name(name).to_owned();
                dag.intrinsic(w, &name, args)
            }
        };
        let out = simplify(dag, out);
        memo.insert(r, out);
        out
    }

    /// Apply a memoised callee summary at a call site: substitute the caller's
    /// current state for the callee's symbolic inputs (and resolve the
    /// summary's loads against caller memory), commit the writes, clobber the
    /// caller-saved registers, and set the return value in rax.
    pub fn apply_summary(
        &mut self,
        dag: &mut Dag,
        image: &Image,
        writes: &[(Ref, Ref)],
        regs: &[Ref; 16],
    ) {
        let mut memo = HashMap::new();
        let subbed: Vec<(Ref, Ref)> = writes
            .iter()
            .map(|(a, v)| (self.subst(dag, image, *a, &mut memo), self.subst(dag, image, *v, &mut memo)))
            .collect();
        // Substitute the callee's final registers (functions of its input
        // registers) with the caller's current state: precise, not a clobber.
        // RSP is left as the caller's -- a balanced call is rsp-neutral.
        let new_regs: [Ref; 16] = std::array::from_fn(|i| {
            if i == RSP {
                self.regs[RSP]
            } else {
                self.subst(dag, image, regs[i], &mut memo)
            }
        });
        for (a, v) in subbed {
            self.mem.store(a, v, Width::W64);
        }
        self.regs = new_regs;
    }

    /// Compose a lifted single-instruction block into this state. Returns the
    /// stores whose address AND value are fully concrete (for self-modifying
    /// code: the engine materialises these into the decode overlay).
    pub fn apply(
        &mut self,
        dag: &mut Dag,
        image: &Image,
        sem: &vmpx_disasm::BlockSemantics<Ref>,
    ) -> Vec<(u64, u64, Width)> {
        let mut memo = HashMap::new();
        // New register values (substitute all 16; unwritten ones map back to self).
        let mut new_regs = self.regs;
        for (g, e) in &sem.regs {
            let idx = *g as usize;
            if idx < 16 {
                new_regs[idx] = self.subst(dag, image, *e, &mut memo);
            }
        }
        // Flags.
        let mut new_flags = self.flags;
        for (flag, fs) in &sem.flags {
            let idx = flag_index(*flag);
            match fs {
                vmpx_disasm::FlagState::Value(e) => {
                    new_flags[idx] = self.subst(dag, image, *e, &mut memo);
                }
                vmpx_disasm::FlagState::Clobbered => {
                    new_flags[idx] = dag.intrinsic(Width::W8, "clobbered_flag", vec![]);
                }
            }
        }
        // Stores, in program order (addresses/values over the pre-instruction state).
        let writes: Vec<(Ref, Ref, Width)> = sem
            .writes
            .iter()
            .map(|w| {
                let a = self.subst(dag, image, w.address, &mut memo);
                let v = self.subst(dag, image, w.value, &mut memo);
                (a, v, map_width(w.width))
            })
            .collect();
        self.regs = new_regs;
        self.flags = new_flags;
        let mut concrete = Vec::new();
        for (a, v, wd) in writes {
            if let (Some(ca), Some(cv)) = (dag.as_const(a), dag.as_const(v)) {
                concrete.push((ca, cv, wd));
            }
            self.mem.store(a, v, wd);
        }
        concrete
    }
}

fn flag_index(f: vmpx_disasm::Flag) -> usize {
    use vmpx_disasm::Flag;
    match f {
        Flag::Cf => 0,
        Flag::Pf => 1,
        Flag::Af => 2,
        Flag::Zf => 3,
        Flag::Sf => 4,
        Flag::Of => 5,
    }
}

pub fn map_width(w: vmpx_disasm::Width) -> Width {
    use vmpx_disasm::Width as W;
    match w {
        W::W8 => Width::W8,
        W::W16 => Width::W16,
        W::W32 => Width::W32,
        W::W64 => Width::W64,
    }
}
