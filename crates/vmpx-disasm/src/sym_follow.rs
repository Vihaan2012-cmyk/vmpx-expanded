//! Symbolic computed-ret / VM follower (library form of the `stubsym` prototype).
//!
//! Seeds a caller's GPRs/flags as SYMBOLIC inputs (`rax_in`, ...), keeps only
//! `rsp` concrete, and carries every register, flag and memory cell as a
//! [`NativeExpr`]. It steps one instruction at a time through
//! [`lift_block_with`] (reusing the full instruction + flag model, and
//! sidestepping intra-block aliasing since a 1-instruction block has none),
//! composes each step into persistent state with [`NativeExpr::substitute`], and
//! decides every control transfer by folding the target/condition via `as_const`.
//! Opaque predicates built from concrete material collapse and decide their
//! branch; a transfer that genuinely needs caller context stays symbolic and is
//! reported verbatim. `rsp` being concrete resolves VMProtect's `add r11, rsp`
//! stack-relative handler tables with no host.
//!
//! Hard bounds (`max_steps`, `max_mem_cells`) are mandatory: pointed at a whole
//! VM-interpreted program the byte-granular memory grows without limit, so the
//! follower fails closed with [`FollowOutcome::MemoryCapped`] rather than OOM.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind, Register};
use vmpx_pe::{PeImage, Rva};

use crate::native_expr::{NativeAlgebra, NativeExpr, NativeNode};
use crate::native_lift::{Algebra, BinOp, Flag, FlagState, Gpr, LiftOptions, Resize, Width, lift_block_with};

const FLAGS: [Flag; 6] = [Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of];

/// Tunables for a follow run. The two caps are safety-critical (OOM guard).
#[derive(Clone, Copy, Debug)]
pub struct FollowOptions {
    pub max_steps: usize,
    /// Hard cap on tracked byte-memory cells. Whole-program runs grow unbounded;
    /// hitting this yields [`FollowOutcome::MemoryCapped`] instead of exhausting RAM.
    pub max_mem_cells: usize,
    pub stack_base: u64,
    pub caller_ret: u64,
    /// Treat a store to a symbolic address as a decoy (skip) rather than soundly
    /// clearing all tracked memory. Unsound; only to probe decoy writes.
    pub skip_sym_stores: bool,
    /// Record indirect-dispatch register snapshots for VM role classification.
    pub collect_roles: bool,
    /// Oracle forcing: when a conditional branch stays undecidable (its predicate
    /// depends on symbolic caller/PC-state), take this fixed arm instead of
    /// stopping -- `Some(true)` = taken, `Some(false)` = fall through. This is the
    /// clean-machine / anti-tamper lever: force the "not-debugged / pass" outcome
    /// rather than guess the input. `None` = fail closed (ContextDependent).
    pub force_branch: Option<bool>,
}

impl Default for FollowOptions {
    fn default() -> Self {
        Self {
            max_steps: 2_000_000,
            max_mem_cells: 4_000_000,
            stack_base: 0x7fff_0000_0000,
            caller_ret: 0xCA11_0000_0000,
            skip_sym_stores: false,
            collect_roles: false,
            force_branch: None,
        }
    }
}

/// Terminus of a follow run.
#[derive(Clone, Debug)]
pub enum FollowOutcome {
    /// A computed dispatch target folded to a concrete value.
    Resolved {
        target: u64,
        in_image: bool,
        /// If the target equals the contents of an image data slot that was read,
        /// that slot (rva, width-bits) -- this stub's import entry.
        import_slot: Option<(u64, u32)>,
    },
    /// `jmp/call [rip+disp]` IAT thunk; the slot rva identifies the import.
    IatThunk { slot_rva: u64 },
    /// A GS/FS access -- PEB/TEB walk (environment-dependent).
    Segment { seg: String, disp: u64 },
    /// A transfer/condition that stayed symbolic, with the dependence rendered.
    ContextDependent { what: String, needs: String },
    /// The function returned to the caller sentinel -- a clean function exit.
    Returned,
    /// Enumeration only: an undecidable branch at this rva; the driver forks it.
    ForkNeeded { branch_rva: u32 },
    Blocked(String),
    Budget,
    MemoryCapped,
}

/// The discovered output domain of a devirted function (its `rax` on return).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputDomain {
    /// Folded to a single concrete value.
    Constant(u64),
    /// Shaped like a 0/1 flag (a CPU-flag intrinsic, `x & 1`, ...): enumerable as {0,1}.
    Boolean,
    /// A genuine function of the inputs (rendered); keep symbolic / parameterized.
    Symbolic(String),
    /// The function did not cleanly return within budget.
    DidNotReturn,
}

/// A devirted function's output summary.
#[derive(Clone, Debug)]
pub struct FunctionSummary {
    pub fn_rva: u32,
    pub returned: bool,
    pub domain: OutputDomain,
    pub steps: usize,
    pub transfers: usize,
}

/// One VM instance recovered from dispatch snapshots (distinct role-signature).
#[derive(Clone, Debug)]
pub struct VmInstance {
    pub dispatch_sites: Vec<(u32, String)>,
    pub virtual_instrs: usize,
    pub handlers: usize,
    pub vip: Option<String>,
    pub vsp: Option<String>,
    pub key: Option<String>,
    pub consts: Vec<(String, u64)>,
}

/// Result of a follow run.
#[derive(Clone, Debug)]
pub struct FollowReport {
    pub outcome: FollowOutcome,
    pub transfers: usize,
    pub steps: usize,
    /// Image-backed data reads with a concrete value: (rva, width-bits, value).
    pub data_reads: Vec<(u64, u32, u64)>,
    pub sym_store_count: usize,
    /// Recovered VM instances (empty unless `collect_roles`); >1 ⇒ nested VMs.
    pub vms: Vec<VmInstance>,
    /// Classified domain of `rax` at the stop point (its output if `Returned`).
    pub return_domain: Option<OutputDomain>,
}

fn gpr_of(r: Register) -> Option<Gpr> {
    Some(match r.full_register() {
        Register::RAX => Gpr::Rax,
        Register::RCX => Gpr::Rcx,
        Register::RDX => Gpr::Rdx,
        Register::RBX => Gpr::Rbx,
        Register::RSP => Gpr::Rsp,
        Register::RBP => Gpr::Rbp,
        Register::RSI => Gpr::Rsi,
        Register::RDI => Gpr::Rdi,
        Register::R8 => Gpr::R8,
        Register::R9 => Gpr::R9,
        Register::R10 => Gpr::R10,
        Register::R11 => Gpr::R11,
        Register::R12 => Gpr::R12,
        Register::R13 => Gpr::R13,
        Register::R14 => Gpr::R14,
        Register::R15 => Gpr::R15,
        _ => return None,
    })
}

fn image_byte(pe: &PeImage<'_>, data: &[u8], base: u64, va: u64) -> Option<u8> {
    let rva = u32::try_from(va.checked_sub(base)?).ok()?;
    let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
    if s.pointer_to_raw_data.0 == 0 {
        return None;
    }
    let off = u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0));
    data.get(usize::try_from(off).ok()?).copied()
}

/// Page size for the concrete byte shadow.
const PAGE: u64 = 4096;

/// One concrete 4 KiB page: raw bytes + a per-byte "known" bitmap. A megabyte of
/// decrypted VM output costs ~a megabyte here, not millions of `Arc` expr nodes --
/// which is what let a whole-program run trip the allocator cap before.
struct Page {
    bytes: Box<[u8; PAGE as usize]>,
    known: Box<[u64; PAGE as usize / 64]>,
}

impl Page {
    fn new() -> Self {
        Self { bytes: Box::new([0u8; PAGE as usize]), known: Box::new([0u64; PAGE as usize / 64]) }
    }
    fn is_known(&self, off: usize) -> bool {
        self.known[off / 64] & (1 << (off % 64)) != 0
    }
    fn set(&mut self, off: usize, b: u8) {
        self.bytes[off] = b;
        self.known[off / 64] |= 1 << (off % 64);
    }
    fn unset(&mut self, off: usize) {
        self.known[off / 64] &= !(1 << (off % 64));
    }
}

/// Two-tier follower memory: concrete bytes live in page-granular raw storage (so
/// a bulk decrypt loop is cheap and never trips the allocator cap), and only
/// genuinely-symbolic bytes live in a sparse map (bounded by `max_mem_cells`).
#[derive(Default)]
struct Mem {
    pages: HashMap<u64, Page>,
    sym: BTreeMap<u64, NativeExpr>,
}

enum ByteVal {
    Concrete(u8),
    Symbolic(NativeExpr),
}

impl Mem {
    fn store_const(&mut self, a: u64, b: u8) {
        self.sym.remove(&a);
        let off = (a % PAGE) as usize;
        self.pages.entry(a - a % PAGE).or_insert_with(Page::new).set(off, b);
    }
    fn store_sym(&mut self, a: u64, e: NativeExpr) {
        if let Some(p) = self.pages.get_mut(&(a - a % PAGE)) {
            p.unset((a % PAGE) as usize);
        }
        self.sym.insert(a, e);
    }
    fn get(&self, a: u64) -> Option<ByteVal> {
        if let Some(e) = self.sym.get(&a) {
            return Some(ByteVal::Symbolic(e.clone()));
        }
        let p = self.pages.get(&(a - a % PAGE))?;
        let off = (a % PAGE) as usize;
        p.is_known(off).then(|| ByteVal::Concrete(p.bytes[off]))
    }
    fn clear(&mut self) {
        self.pages.clear();
        self.sym.clear();
    }
    /// Only symbolic cells count toward `max_mem_cells`; concrete pages are raw.
    fn sym_cells(&self) -> usize {
        self.sym.len()
    }
}

/// A memory read whose every covered byte is a prior store or fixed image byte,
/// reassembled little-endian. A fully-concrete read folds to one constant; a read
/// covering a symbolic byte yields a symbolic expression; `None` if any byte is
/// unknown (neither stored nor image-backed) -> the read stays a symbolic `load`.
fn mem_read_known(
    a: u64,
    width: Width,
    mem: &Mem,
    pe: &PeImage<'_>,
    data: &[u8],
    base: u64,
    alg: &NativeAlgebra,
) -> Option<NativeExpr> {
    let n = width.bits() / 8;
    let mut acc = alg.constant(width, 0);
    for i in 0..n {
        let addr = a + u64::from(i);
        let byte = match mem.get(addr) {
            Some(ByteVal::Symbolic(e)) => e,
            Some(ByteVal::Concrete(b)) => alg.constant(Width::W8, u64::from(b)),
            None => alg.constant(Width::W8, u64::from(image_byte(pe, data, base, addr)?)),
        };
        let wide = alg.resize(Resize::ZeroExtend, width, byte).ok()?;
        let shifted = alg.binary(BinOp::Shl, wide, alg.constant(width, u64::from(8 * i))).ok()?;
        acc = alg.binary(BinOp::Or, acc, shifted).ok()?;
    }
    Some(acc)
}

/// Compact renderer for a symbolic dependence.
fn render(e: &NativeExpr) -> String {
    match e.node() {
        NativeNode::Const { value, .. } => format!("{value:#x}"),
        NativeNode::Input { name, .. } => name.clone(),
        NativeNode::Load { width, address } => format!("[{}]:{}", render(address), width.bits()),
        NativeNode::Unary { op, value } => format!("{op:?}({})", render(value)),
        NativeNode::Binary { op, left, right } => format!("({} {op:?} {})", render(left), render(right)),
        NativeNode::Resize { kind, width, value } => format!("{kind:?}{}({})", width.bits(), render(value)),
        NativeNode::Intrinsic { name, args, .. } => {
            format!("{name}({})", args.iter().map(render).collect::<Vec<_>>().join(", "))
        }
    }
}

struct Follower<'a> {
    alg: NativeAlgebra,
    pe: &'a PeImage<'a>,
    data: &'a [u8],
    base: u64,
    opts: FollowOptions,
    regs: BTreeMap<Gpr, NativeExpr>,
    flags: BTreeMap<Flag, NativeExpr>,
    mem: Mem,
    capped: bool,
    sym_store_count: usize,
    data_reads: Vec<(u64, u32, u64)>,
    dispatch_log: Vec<(u32, Gpr, [Option<u64>; 16])>,
}

impl<'a> Follower<'a> {
    fn rsp(&self) -> Option<u64> {
        self.regs.get(&Gpr::Rsp)?.as_const()
    }

    fn reg_const(&self, r: Register) -> Option<u64> {
        if r == Register::None {
            return Some(0);
        }
        let v = self.regs.get(&gpr_of(r)?)?.as_const()?;
        Some(match r.size() {
            1 => v & 0xff,
            2 => v & 0xffff,
            4 => v & 0xffff_ffff,
            _ => v,
        })
    }

    fn eval_addr(&self, ins: &Instruction) -> Option<u64> {
        if ins.is_ip_rel_memory_operand() {
            return Some(ins.ip_rel_memory_address());
        }
        let base = self.reg_const(ins.memory_base())?;
        let index = if ins.memory_index() == Register::None {
            0
        } else {
            self.reg_const(ins.memory_index())?.wrapping_mul(u64::from(ins.memory_index_scale()))
        };
        Some(base.wrapping_add(index).wrapping_add(ins.memory_displacement64()))
    }

    fn flag_bool(&self, f: Flag) -> Option<bool> {
        self.flags.get(&f)?.as_const().map(|v| v & 1 == 1)
    }

    fn mem_store(&mut self, a: u64, width: Width, val: &NativeExpr) {
        let n = width.bits() / 8;
        for i in 0..n {
            let shifted = self
                .alg
                .binary(BinOp::Shr, val.clone(), self.alg.constant(width, u64::from(8 * i)))
                .expect("shr by in-range const");
            let byte = self.alg.resize(Resize::Truncate, Width::W8, shifted).expect("truncate to byte");
            let addr = a + u64::from(i);
            match byte.as_const() {
                Some(b) => self.mem.store_const(addr, b as u8),
                None => self.mem.store_sym(addr, byte),
            }
        }
        // Symbolic cells are the costly tier and are capped directly; concrete
        // pages are raw bytes, bounded generously so a bulk decrypt can run but a
        // runaway cannot exhaust RAM before the global allocator cap.
        if self.mem.sym_cells() > self.opts.max_mem_cells
            || self.mem.pages.len() > self.opts.max_mem_cells / 64
        {
            self.capped = true;
        }
    }

    fn store_const(&mut self, a: u64, width: Width, v: u64) {
        let e = self.alg.constant(width, v);
        self.mem_store(a, width, &e);
    }

    fn mem_read(&self, a: u64, width: Width) -> NativeExpr {
        mem_read_known(a, width, &self.mem, self.pe, self.data, self.base, &self.alg)
            .unwrap_or_else(|| self.alg.load(width, self.alg.constant(Width::W64, a)))
    }

    /// Lifts one data instruction and composes it into persistent state.
    fn step_data(&mut self, ins: &Instruction) -> Result<(), String> {
        let sem = lift_block_with(&self.alg, std::slice::from_ref(ins), LiftOptions::default())
            .map_err(|e| format!("lift: {e}"))?;

        let (new_regs, new_flags, writes, img_reads) = {
            let regs = &self.regs;
            let flags = &self.flags;
            let mem = &self.mem;
            let (pe, data, base, alg) = (self.pe, self.data, self.base, &self.alg);
            let input = |name: &str, _w: Width| -> Option<NativeExpr> {
                if let Some(g) = Gpr::ALL.iter().find(|g| g.input_name() == name) {
                    return regs.get(g).cloned();
                }
                FLAGS.iter().find(|f| format!("{}_in", f.name()) == name).and_then(|f| flags.get(f).cloned())
            };
            let load = |addr: &NativeExpr, w: Width| -> Option<NativeExpr> {
                mem_read_known(addr.as_const()?, w, mem, pe, data, base, alg)
            };

            let mut new_regs = Vec::new();
            for g in &sem.written {
                if let Some(e) = sem.regs.get(g) {
                    new_regs.push((*g, e.substitute(&input, &load).map_err(|e| e.0)?));
                }
            }
            let mut new_flags = Vec::new();
            for (f, st) in &sem.flags {
                match st {
                    FlagState::Value(e) => new_flags.push((*f, Some(e.substitute(&input, &load).map_err(|e| e.0)?))),
                    FlagState::Clobbered => new_flags.push((*f, None)),
                }
            }
            let mut writes = Vec::new();
            for w in &sem.writes {
                let addr = w.address.substitute(&input, &load).map_err(|e| e.0)?;
                let val = w.value.substitute(&input, &load).map_err(|e| e.0)?;
                writes.push((addr, w.width, val));
            }
            let mut img_reads = Vec::new();
            for r in &sem.reads {
                if let Ok(a) = r.address.substitute(&input, &load)
                    && let Some(addr) = a.as_const()
                    && image_byte(pe, data, base, addr).is_some()
                    && let Some(val) =
                        mem_read_known(addr, r.width, mem, pe, data, base, alg).and_then(|e| e.as_const())
                {
                    img_reads.push((addr.wrapping_sub(base), r.width.bits(), val));
                }
            }
            (new_regs, new_flags, writes, img_reads)
        };

        self.data_reads.extend(img_reads);
        for (g, e) in new_regs {
            self.regs.insert(g, e);
        }
        for (f, v) in new_flags {
            match v {
                Some(e) => {
                    self.flags.insert(f, e);
                }
                None => {
                    self.flags.remove(&f);
                }
            }
        }
        for (addr, width, val) in writes {
            match addr.as_const() {
                Some(a) => self.mem_store(a, width, &val),
                None => {
                    self.sym_store_count += 1;
                    if !self.opts.skip_sym_stores {
                        self.mem.clear();
                    }
                }
            }
        }
        Ok(())
    }
}

fn cond_taken(m: &Follower, code: Code) -> Option<bool> {
    use Code::*;
    Some(match code {
        Jo_rel8_64 | Jo_rel32_64 => m.flag_bool(Flag::Of)?,
        Jno_rel8_64 | Jno_rel32_64 => !m.flag_bool(Flag::Of)?,
        Je_rel8_64 | Je_rel32_64 => m.flag_bool(Flag::Zf)?,
        Jne_rel8_64 | Jne_rel32_64 => !m.flag_bool(Flag::Zf)?,
        Jb_rel8_64 | Jb_rel32_64 => m.flag_bool(Flag::Cf)?,
        Jae_rel8_64 | Jae_rel32_64 => !m.flag_bool(Flag::Cf)?,
        Jbe_rel8_64 | Jbe_rel32_64 => m.flag_bool(Flag::Cf)? || m.flag_bool(Flag::Zf)?,
        Ja_rel8_64 | Ja_rel32_64 => !m.flag_bool(Flag::Cf)? && !m.flag_bool(Flag::Zf)?,
        Js_rel8_64 | Js_rel32_64 => m.flag_bool(Flag::Sf)?,
        Jns_rel8_64 | Jns_rel32_64 => !m.flag_bool(Flag::Sf)?,
        Jp_rel8_64 | Jp_rel32_64 => m.flag_bool(Flag::Pf)?,
        Jnp_rel8_64 | Jnp_rel32_64 => !m.flag_bool(Flag::Pf)?,
        Jl_rel8_64 | Jl_rel32_64 => m.flag_bool(Flag::Sf)? != m.flag_bool(Flag::Of)?,
        Jge_rel8_64 | Jge_rel32_64 => m.flag_bool(Flag::Sf)? == m.flag_bool(Flag::Of)?,
        Jle_rel8_64 | Jle_rel32_64 => m.flag_bool(Flag::Zf)? || (m.flag_bool(Flag::Sf)? != m.flag_bool(Flag::Of)?),
        Jg_rel8_64 | Jg_rel32_64 => !m.flag_bool(Flag::Zf)? && (m.flag_bool(Flag::Sf)? == m.flag_bool(Flag::Of)?),
        _ => return None,
    })
}

/// Runs the symbolic follower from `start_rva`. Never panics on hostile input;
/// bounded by `opts.max_steps` and `opts.max_mem_cells`.
#[must_use]
pub fn follow(pe: &PeImage<'_>, data: &[u8], start_rva: u32, opts: &FollowOptions) -> FollowReport {
    follow_impl(pe, data, start_rva, opts, &BTreeMap::new(), &BTreeMap::new(), false)
}

/// [`follow`] with a summary cache: a near-call to a summarized function applies
/// its output (compositional / enumeration engine) instead of descending in.
#[must_use]
pub fn follow_with_summaries(
    pe: &PeImage<'_>,
    data: &[u8],
    start_rva: u32,
    opts: &FollowOptions,
    summaries: &BTreeMap<u32, FunctionSummary>,
) -> FollowReport {
    follow_impl(pe, data, start_rva, opts, summaries, &BTreeMap::new(), false)
}

fn follow_impl(
    pe: &PeImage<'_>,
    data: &[u8],
    start_rva: u32,
    opts: &FollowOptions,
    summaries: &BTreeMap<u32, FunctionSummary>,
    forced_branches: &BTreeMap<u32, bool>,
    enumerate: bool,
) -> FollowReport {
    let alg = NativeAlgebra;
    let base = pe.optional.image_base.0;
    let mut m = Follower {
        alg,
        pe,
        data,
        base,
        opts: *opts,
        regs: BTreeMap::new(),
        flags: BTreeMap::new(),
        mem: Mem::default(),
        capped: false,
        sym_store_count: 0,
        data_reads: Vec::new(),
        dispatch_log: Vec::new(),
    };
    for g in Gpr::ALL {
        m.regs.insert(g, alg.input(Width::W64, &g.input_name()));
    }
    m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, opts.stack_base));
    for f in FLAGS {
        m.flags.insert(f, alg.input(Width::W8, &format!("{}_in", f.name())));
    }
    m.store_const(opts.stack_base, Width::W64, opts.caller_ret);

    let fetch = |rva: u32| -> Option<Vec<u8>> {
        let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
        if s.pointer_to_raw_data.0 == 0 {
            return None;
        }
        let off = u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0));
        let off = usize::try_from(off).ok()?;
        Some(data.get(off..(off + 16).min(data.len()))?.to_vec())
    };
    let in_image = |va: u64| {
        u32::try_from(va.wrapping_sub(base))
            .ok()
            .is_some_and(|r| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(r))))
    };

    let mut rip = base + u64::from(start_rva);
    let mut transfers = 0usize;
    let mut steps = 0usize;

    let outcome = loop {
        if steps >= opts.max_steps {
            break FollowOutcome::Budget;
        }
        if m.capped {
            break FollowOutcome::MemoryCapped;
        }
        steps += 1;
        if rip == opts.caller_ret {
            break FollowOutcome::Returned;
        }
        let Ok(rva) = u32::try_from(rip.wrapping_sub(base)) else {
            break make_resolved(&m, rip, base, &pe);
        };
        let Some(bytes) = fetch(rva) else {
            break make_resolved(&m, rip, base, &pe);
        };
        let ins = Decoder::with_ip(64, &bytes, rip, DecoderOptions::NONE).decode();
        if ins.is_invalid() {
            break FollowOutcome::Blocked(format!("invalid instruction at {rva:#x}"));
        }
        let next = rip + ins.len() as u64;
        let Some(rsp) = m.rsp() else {
            break FollowOutcome::Blocked(format!("rsp became symbolic at {rva:#x}"));
        };

        match ins.flow_control() {
            FlowControl::Call if ins.op0_kind() == OpKind::NearBranch64 => {
                let target = ins.near_branch_target();
                let trva = u32::try_from(target.wrapping_sub(base)).ok();
                if let Some(sum) = trva.and_then(|r| summaries.get(&r)) {
                    // Compositional step: apply the callee's recovered output
                    // instead of descending. A constant folds straight in; any
                    // other domain becomes a named oracle whose value is decided
                    // (or enumerated) at the branch that consumes it.
                    let rax = match sum.domain {
                        OutputDomain::Constant(v) => alg.constant(Width::W64, v),
                        _ => alg.input(Width::W64, &format!("ret_{:#x}", trva.unwrap_or(0))),
                    };
                    m.regs.insert(Gpr::Rax, rax);
                    rip = next;
                } else {
                    m.store_const(rsp - 8, Width::W64, next);
                    m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, rsp - 8));
                    transfers += 1;
                    rip = target;
                }
            }
            FlowControl::Return => {
                let target = m.mem_read(rsp, Width::W64);
                let pop = if ins.code() == Code::Retnq_imm16 { 8 + u64::from(ins.immediate16()) } else { 8 };
                m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, rsp + pop));
                match target.as_const() {
                    Some(t) => {
                        transfers += 1;
                        rip = t;
                    }
                    None => {
                        break FollowOutcome::ContextDependent {
                            what: format!("computed-ret target at {rva:#x}"),
                            needs: render(&target),
                        };
                    }
                }
            }
            FlowControl::UnconditionalBranch if ins.op0_kind() == OpKind::NearBranch64 => {
                rip = ins.near_branch_target();
            }
            FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                let is_call = ins.flow_control() == FlowControl::IndirectCall;
                if ins.op0_kind() == OpKind::Register {
                    let g = gpr_of(ins.op_register(0)).unwrap();
                    if opts.collect_roles {
                        let snap = Gpr::ALL.map(|gg| m.regs.get(&gg).and_then(|e| e.as_const()));
                        m.dispatch_log.push((rva, g, snap));
                    }
                    let e = m.regs.get(&g).unwrap().clone();
                    match e.as_const() {
                        Some(t) => {
                            if is_call {
                                m.store_const(rsp - 8, Width::W64, next);
                                m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, rsp - 8));
                            }
                            transfers += 1;
                            rip = t;
                        }
                        None => {
                            break FollowOutcome::ContextDependent {
                                what: format!("indirect branch via {} at {rva:#x}", g.name()),
                                needs: render(&e),
                            };
                        }
                    }
                } else if ins.op0_kind() == OpKind::Memory {
                    if matches!(ins.memory_segment(), Register::GS | Register::FS) {
                        break FollowOutcome::Segment {
                            seg: format!("{:?}", ins.memory_segment()),
                            disp: ins.memory_displacement64(),
                        };
                    }
                    if ins.is_ip_rel_memory_operand() {
                        break FollowOutcome::IatThunk {
                            slot_rva: ins.ip_rel_memory_address().wrapping_sub(base),
                        };
                    }
                    let Some(a) = m.eval_addr(&ins) else {
                        break FollowOutcome::ContextDependent {
                            what: format!("indirect branch via symbolic address at {rva:#x}"),
                            needs: "address depends on caller registers".into(),
                        };
                    };
                    let target = m.mem_read(a, Width::W64);
                    match target.as_const() {
                        Some(t) => {
                            if is_call {
                                m.store_const(rsp - 8, Width::W64, next);
                                m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, rsp - 8));
                            }
                            transfers += 1;
                            rip = t;
                        }
                        None => {
                            break FollowOutcome::ContextDependent {
                                what: format!("indirect branch via [{a:#x}] at {rva:#x}"),
                                needs: render(&target),
                            };
                        }
                    }
                } else {
                    break FollowOutcome::Blocked(format!("odd indirect branch at {rva:#x}"));
                }
            }
            FlowControl::ConditionalBranch => {
                let decided = cond_taken(&m, ins.code())
                    .or_else(|| forced_branches.get(&rva).copied())
                    .or(opts.force_branch);
                match decided {
                    Some(true) => rip = ins.near_branch_target(),
                    Some(false) => rip = next,
                    // Enumeration: report the undecidable branch so the driver can
                    // fork both arms. Otherwise fail closed (context-dependent).
                    None if enumerate => break FollowOutcome::ForkNeeded { branch_rva: rva },
                    None => {
                        break FollowOutcome::ContextDependent {
                            what: format!("conditional branch {:?} at {rva:#x}", ins.code()),
                            needs: FLAGS
                                .iter()
                                .filter_map(|f| m.flags.get(f).map(|e| format!("{}={}", f.name(), render(e))))
                                .collect::<Vec<_>>()
                                .join(", "),
                        };
                    }
                }
            }
            _ if matches!(ins.code(), Code::Rdtsc | Code::Rdtscp) => {
                // Anti-timing oracle: clean machine -> 0 timestamp (fast path).
                m.regs.insert(Gpr::Rax, alg.constant(Width::W64, 0));
                m.regs.insert(Gpr::Rdx, alg.constant(Width::W64, 0));
                if ins.code() == Code::Rdtscp {
                    m.regs.insert(Gpr::Rcx, alg.constant(Width::W64, 0));
                }
                rip = next;
            }
            _ => {
                let seg = (0..ins.op_count()).any(|i| {
                    ins.op_kind(i) == OpKind::Memory && matches!(ins.memory_segment(), Register::GS | Register::FS)
                });
                if seg {
                    break FollowOutcome::Segment {
                        seg: format!("{:?}", ins.memory_segment()),
                        disp: ins.memory_displacement64(),
                    };
                }
                if let Err(why) = m.step_data(&ins) {
                    break FollowOutcome::Blocked(format!("{why} at {rva:#x}"));
                }
                rip = next;
            }
        }
    };

    let vms = if opts.collect_roles { classify_roles(&m.dispatch_log, pe, base) } else { Vec::new() };
    let _ = in_image;
    let return_domain = m.regs.get(&Gpr::Rax).map(classify_output);
    FollowReport {
        outcome,
        transfers,
        steps,
        data_reads: m.data_reads,
        sym_store_count: m.sym_store_count,
        vms,
        return_domain,
    }
}

/// Classifies a register's expression into an output domain (devirt step that
/// DISCOVERS the possible outputs so a caller can enumerate instead of guess).
fn classify_output(e: &NativeExpr) -> OutputDomain {
    if let Some(v) = e.as_const() {
        return OutputDomain::Constant(v);
    }
    if is_boolean(e) {
        return OutputDomain::Boolean;
    }
    OutputDomain::Symbolic(render(e))
}

/// A 0/1-valued shape: a CPU-flag intrinsic, `x & 1`, or a resize of such.
fn is_boolean(e: &NativeExpr) -> bool {
    match e.node() {
        NativeNode::Intrinsic { name, .. } => {
            matches!(name.as_str(), "zf" | "sf" | "pf")
                || name.starts_with("cf_")
                || name.starts_with("of_")
                || name.starts_with("af_")
        }
        NativeNode::Binary { op: BinOp::And, right, .. } => right.as_const() == Some(1),
        NativeNode::Resize { value, .. } => is_boolean(value),
        _ => false,
    }
}

/// Devirts a function from `fn_rva` to its return and summarizes its output
/// domain (`rax`). Bottom-up: summarize callees before callers. Honest about
/// functions that do not cleanly return within budget (`DidNotReturn`).
#[must_use]
pub fn summarize_function(pe: &PeImage<'_>, data: &[u8], fn_rva: u32, opts: &FollowOptions) -> FunctionSummary {
    let rep = follow(pe, data, fn_rva, opts);
    let returned = matches!(rep.outcome, FollowOutcome::Returned);
    let domain = if returned {
        rep.return_domain.unwrap_or(OutputDomain::DidNotReturn)
    } else {
        OutputDomain::DidNotReturn
    };
    FunctionSummary { fn_rva, returned, domain, steps: rep.steps, transfers: rep.transfers }
}

/// Enumerates (devirts + summarizes) a set of functions BOTTOM-UP: each is
/// devirted with the summaries recovered so far applied at its call sites, so a
/// caller consumes its callees' discovered outputs rather than re-descending.
/// Pass `fn_rvas` in callee-before-caller (reverse-topological) order for full
/// composition; any order still yields per-function summaries.
#[must_use]
pub fn enumerate_functions(
    pe: &PeImage<'_>,
    data: &[u8],
    fn_rvas: &[u32],
    opts: &FollowOptions,
) -> BTreeMap<u32, FunctionSummary> {
    let mut cache: BTreeMap<u32, FunctionSummary> = BTreeMap::new();
    for &rva in fn_rvas {
        let rep = follow_with_summaries(pe, data, rva, opts, &cache);
        let returned = matches!(rep.outcome, FollowOutcome::Returned);
        let domain = if returned {
            rep.return_domain.clone().unwrap_or(OutputDomain::DidNotReturn)
        } else {
            OutputDomain::DidNotReturn
        };
        cache.insert(
            rva,
            FunctionSummary { fn_rva: rva, returned, domain, steps: rep.steps, transfers: rep.transfers },
        );
    }
    cache
}

/// Enumerates ALL reachable termini by forking every undecidable branch (both
/// arms), bounded by `max_paths`. Each path re-runs `follow_impl` with that
/// path's branch decisions fixed -- so there is no mid-execution cloning and the
/// proven single-path engine is reused verbatim. Returns one outcome per explored
/// path (deduplicated), so a caller sees the full enumerated output set.
#[must_use]
pub fn follow_enumerate(
    pe: &PeImage<'_>,
    data: &[u8],
    start_rva: u32,
    opts: &FollowOptions,
    summaries: &BTreeMap<u32, FunctionSummary>,
    max_paths: usize,
) -> Vec<FollowOutcome> {
    let mut worklist: Vec<BTreeMap<u32, bool>> = vec![BTreeMap::new()];
    let mut outcomes: Vec<FollowOutcome> = Vec::new();
    let mut explored = 0usize;
    while let Some(forced) = worklist.pop() {
        if explored >= max_paths {
            break;
        }
        explored += 1;
        let rep = follow_impl(pe, data, start_rva, opts, summaries, &forced, true);
        match rep.outcome {
            FollowOutcome::ForkNeeded { branch_rva } if explored + worklist.len() < max_paths => {
                let mut taken = forced.clone();
                taken.insert(branch_rva, true);
                let mut not_taken = forced;
                not_taken.insert(branch_rva, false);
                worklist.push(taken);
                worklist.push(not_taken);
            }
            other => {
                // Collapse ForkNeeded-at-budget into a context-dependent note.
                let o = match other {
                    FollowOutcome::ForkNeeded { branch_rva } => FollowOutcome::ContextDependent {
                        what: format!("undecidable branch at {branch_rva:#x} (fork budget exhausted)"),
                        needs: "more paths than max_paths".into(),
                    },
                    o => o,
                };
                if !outcomes.iter().any(|e| format!("{e:?}") == format!("{o:?}")) {
                    outcomes.push(o);
                }
            }
        }
    }
    outcomes
}

fn make_resolved(m: &Follower, target: u64, base: u64, pe: &PeImage<'_>) -> FollowOutcome {
    let in_img = u32::try_from(target.wrapping_sub(base))
        .ok()
        .is_some_and(|r| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(r))));
    let import_slot = m
        .data_reads
        .iter()
        .rev()
        .find(|(_, _, v)| *v == target)
        .map(|&(rva, bits, _)| (rva, bits));
    FollowOutcome::Resolved { target, in_image: in_img, import_slot }
}

/// Classifies VM roles from indirect-dispatch snapshots, grouped by role-signature
/// (distinct signatures ⇒ nested/multiple VMs).
fn classify_roles(log: &[(u32, Gpr, [Option<u64>; 16])], pe: &PeImage<'_>, base: u64) -> Vec<VmInstance> {
    if log.is_empty() {
        return Vec::new();
    }
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for (site, _, _) in log {
        *counts.entry(*site).or_default() += 1;
    }
    let hot: Vec<(u32, usize)> = counts.into_iter().filter(|&(_, c)| c >= 4).collect();
    let idx = |g: Gpr| Gpr::ALL.iter().position(|x| *x == g).unwrap();
    let in_img = |v: u64| {
        u32::try_from(v.wrapping_sub(base))
            .ok()
            .is_some_and(|r| pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(r))))
    };
    let in_stack = |v: u64| (0x7f00_0000_0000..=0x7fff_ffff_ffff).contains(&v);

    struct Loop {
        site: u32,
        n: usize,
        dreg: Gpr,
        handlers: usize,
        vip: Option<Gpr>,
        vip_range: (u64, u64),
        vsp: Option<Gpr>,
        vsp_range: (u64, u64),
        key: Option<Gpr>,
        consts: Vec<(Gpr, u64)>,
    }
    let mut loops: Vec<Loop> = Vec::new();
    for &(site, n) in &hot {
        let snaps: Vec<&[Option<u64>; 16]> =
            log.iter().filter(|(s, _, _)| *s == site).map(|(_, _, r)| r).collect();
        let dreg = log.iter().find(|(s, _, _)| *s == site).unwrap().1;
        let handlers: BTreeSet<u64> = snaps.iter().filter_map(|s| s[idx(dreg)]).collect();
        let (mut vip, mut vip_range, mut vsp, mut vsp_range, mut key, mut vipd) =
            (None, (0, 0), None, (0, 0), None, u64::MAX);
        let mut consts = Vec::new();
        for g in Gpr::ALL {
            if g == dreg || g == Gpr::Rsp {
                continue;
            }
            let vals: Vec<u64> = snaps.iter().filter_map(|s| s[idx(g)]).collect();
            if vals.len() != snaps.len() {
                continue;
            }
            if vals.iter().all(|v| *v == vals[0]) {
                consts.push((g, vals[0]));
            } else if vals.iter().all(|v| in_img(*v)) {
                let maxd = vals.windows(2).map(|w| w[0].abs_diff(w[1])).max().unwrap_or(0);
                if maxd < vipd {
                    vipd = maxd;
                    vip = Some(g);
                    vip_range = (vals[0], vals[vals.len() - 1]);
                }
            } else if vals.iter().all(|v| in_stack(*v)) {
                vsp = Some(g);
                vsp_range = (vals[0], vals[vals.len() - 1]);
            } else if vals.iter().all(|v| *v > 0xffff_ffff_ffff) {
                key = Some(g);
            }
        }
        loops.push(Loop {
            site,
            n,
            dreg,
            handlers: handlers.len(),
            vip,
            vip_range,
            vsp,
            vsp_range,
            key,
            consts,
        });
    }

    let sig = |l: &Loop| (l.vip, l.vsp, l.key);
    let signatures: BTreeSet<_> = loops.iter().map(sig).collect();
    signatures
        .iter()
        .map(|s| {
            let members: Vec<&Loop> = loops.iter().filter(|l| sig(l) == *s).collect();
            let rep = members[0];
            VmInstance {
                dispatch_sites: members.iter().map(|l| (l.site, l.dreg.name().to_string())).collect(),
                virtual_instrs: members.iter().map(|l| l.n).sum(),
                handlers: members.iter().map(|l| l.handlers).sum(),
                vip: rep.vip.map(|g| format!("{} ({:#x}->{:#x})", g.name(), rep.vip_range.0, rep.vip_range.1)),
                vsp: rep.vsp.map(|g| format!("{} ({:#x}->{:#x})", g.name(), rep.vsp_range.0, rep.vsp_range.1)),
                key: rep.key.map(|g| g.name().to_string()),
                consts: rep.consts.iter().map(|(g, v)| (g.name().to_string(), *v)).collect(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concrete_pages_are_cheap_and_symbolic_overrides_concrete() {
        let alg = NativeAlgebra;
        let mut mem = Mem::default();
        // A bulk "decrypt" of 100k concrete bytes costs ZERO symbolic cells --
        // this is exactly what used to balloon the old per-byte expr map.
        for a in 0..100_000u64 {
            mem.store_const(a, (a & 0xff) as u8);
        }
        assert_eq!(mem.sym_cells(), 0);
        assert!(matches!(mem.get(1234), Some(ByteVal::Concrete(b)) if b == (1234u64 & 0xff) as u8));
        // A symbolic store shadows the concrete byte and counts as one cell.
        mem.store_sym(1234, alg.input(Width::W8, "x"));
        assert_eq!(mem.sym_cells(), 1);
        assert!(matches!(mem.get(1234), Some(ByteVal::Symbolic(_))));
        // Storing concrete again clears the symbolic cell.
        mem.store_const(1234, 7);
        assert_eq!(mem.sym_cells(), 0);
        assert!(matches!(mem.get(1234), Some(ByteVal::Concrete(7))));
    }

    /// Minimal file-backed PE64, image base 0x1_4000_0000, one `.text` at rva
    /// 0x1000 (raw 0x200), `code` copied there.
    fn pe64(code: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; 0x400];
        d[0..2].copy_from_slice(&0x5A4D_u16.to_le_bytes());
        d[0x3C..0x40].copy_from_slice(&0x80_u32.to_le_bytes());
        d[0x80..0x84].copy_from_slice(&0x0000_4550_u32.to_le_bytes());
        let coff = 0x84;
        d[coff..coff + 2].copy_from_slice(&0x8664_u16.to_le_bytes());
        d[coff + 2..coff + 4].copy_from_slice(&1_u16.to_le_bytes());
        d[coff + 16..coff + 18].copy_from_slice(&0xF0_u16.to_le_bytes());
        d[coff + 18..coff + 20].copy_from_slice(&0x2022_u16.to_le_bytes());
        let opt = coff + 20;
        d[opt..opt + 2].copy_from_slice(&0x20B_u16.to_le_bytes());
        d[opt + 16..opt + 20].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[opt + 24..opt + 32].copy_from_slice(&0x1_4000_0000_u64.to_le_bytes());
        d[opt + 32..opt + 36].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[opt + 36..opt + 40].copy_from_slice(&0x200_u32.to_le_bytes());
        d[opt + 56..opt + 60].copy_from_slice(&0x2000_u32.to_le_bytes());
        d[opt + 60..opt + 64].copy_from_slice(&0x200_u32.to_le_bytes());
        d[opt + 68..opt + 70].copy_from_slice(&3_u16.to_le_bytes());
        d[opt + 108..opt + 112].copy_from_slice(&16_u32.to_le_bytes());
        let sec = opt + 0xF0;
        d[sec..sec + 5].copy_from_slice(b".text");
        d[sec + 8..sec + 12].copy_from_slice(&0x200_u32.to_le_bytes());
        d[sec + 12..sec + 16].copy_from_slice(&0x1000_u32.to_le_bytes());
        d[sec + 16..sec + 20].copy_from_slice(&0x200_u32.to_le_bytes());
        d[sec + 20..sec + 24].copy_from_slice(&0x200_u32.to_le_bytes());
        d[sec + 36..sec + 40].copy_from_slice(&0x6000_0020_u32.to_le_bytes());
        d[0x200..0x200 + code.len()].copy_from_slice(code);
        d
    }

    #[test]
    fn resolves_a_computed_ret() {
        // mov rax, 0x2_0000_0000 ; push rax ; ret   -> computed-ret to that target.
        let code = [0x48, 0xb8, 0, 0, 0, 0, 0x02, 0, 0, 0, 0x50, 0xc3];
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let rep = follow(&pe, &data, 0x1000, &FollowOptions::default());
        match rep.outcome {
            FollowOutcome::Resolved { target, in_image, .. } => {
                assert_eq!(target, 0x2_0000_0000);
                assert!(!in_image, "target is outside the one .text section");
            }
            other => panic!("expected Resolved, got {other:?}"),
        }
        assert!(rep.transfers >= 1);
    }

    #[test]
    fn force_branch_pushes_through_an_undecidable_gate() {
        // je +0xc (undecidable: entry flags are symbolic) ; fall-through:
        //   mov rax,0x2_0000_0000 ; push rax ; ret   ; taken target: jmp $ (would hang).
        // force_branch=Some(false) forces the fall-through -> resolves.
        let code = [
            0x74, 0x0c, 0x48, 0xb8, 0, 0, 0, 0, 0x02, 0, 0, 0, 0x50, 0xc3, 0xeb, 0xfe,
        ];
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        // Without forcing: undecidable -> context-dependent.
        let base = follow(&pe, &data, 0x1000, &FollowOptions::default());
        assert!(matches!(base.outcome, FollowOutcome::ContextDependent { .. }));
        // Forcing the clean (fall-through) arm resolves it.
        let opts = FollowOptions { force_branch: Some(false), ..FollowOptions::default() };
        let forced = follow(&pe, &data, 0x1000, &opts);
        assert!(
            matches!(forced.outcome, FollowOutcome::Resolved { target: 0x2_0000_0000, .. }),
            "got {:?}",
            forced.outcome
        );
    }

    #[test]
    fn summarizes_constant_return() {
        let code = [0xb8, 0x34, 0x12, 0x00, 0x00, 0xc3]; // mov eax,0x1234 ; ret
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let s = summarize_function(&pe, &data, 0x1000, &FollowOptions::default());
        assert!(s.returned);
        assert_eq!(s.domain, OutputDomain::Constant(0x1234));
    }

    #[test]
    fn applies_callee_summary_in_caller() {
        // caller@0x1000: call 0x1100 ; push rax ; ret
        // callee@0x1100: mov eax,0xdeadbeef ; ret
        let mut code = vec![0u8; 0x110];
        code[0..5].copy_from_slice(&[0xe8, 0xfb, 0x00, 0x00, 0x00]);
        code[5] = 0x50;
        code[6] = 0xc3;
        code[0x100..0x106].copy_from_slice(&[0xb8, 0xef, 0xbe, 0xad, 0xde, 0xc3]);
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let opts = FollowOptions::default();
        let callee = summarize_function(&pe, &data, 0x1100, &opts);
        assert_eq!(callee.domain, OutputDomain::Constant(0xdead_beef));
        let cache = enumerate_functions(&pe, &data, &[0x1100, 0x1000], &opts);
        assert_eq!(cache.len(), 2);
        let rep = follow_with_summaries(&pe, &data, 0x1000, &opts, &cache);
        match rep.outcome {
            FollowOutcome::Resolved { target, .. } => assert_eq!(target, 0xdead_beef),
            other => panic!("expected Resolved(0xdeadbeef), got {other:?}"),
        }
    }

    #[test]
    fn enumerate_forks_both_arms() {
        // je +0xc (undecidable) ; fallthrough: mov eax,0x01111111;push;ret
        //                        ; taken@0x100e: mov eax,0x02222222;push;ret
        let mut code = vec![0xcc_u8; 0x15];
        code[0..2].copy_from_slice(&[0x74, 0x0c]);
        code[2..7].copy_from_slice(&[0xb8, 0x11, 0x11, 0x11, 0x01]);
        code[7] = 0x50;
        code[8] = 0xc3;
        code[0x0e..0x13].copy_from_slice(&[0xb8, 0x22, 0x22, 0x22, 0x02]);
        code[0x13] = 0x50;
        code[0x14] = 0xc3;
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let outs =
            follow_enumerate(&pe, &data, 0x1000, &FollowOptions::default(), &BTreeMap::new(), 16);
        let targets: BTreeSet<u64> = outs
            .iter()
            .filter_map(|o| match o {
                FollowOutcome::Resolved { target, .. } => Some(*target),
                _ => None,
            })
            .collect();
        assert!(targets.contains(&0x0111_1111), "missing fallthrough arm: {outs:?}");
        assert!(targets.contains(&0x0222_2222), "missing taken arm: {outs:?}");
    }

    #[test]
    fn summary_reports_did_not_return() {
        let code = [0xeb, 0xfe]; // jmp $
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let opts = FollowOptions { max_steps: 500, ..FollowOptions::default() };
        let s = summarize_function(&pe, &data, 0x1000, &opts);
        assert!(!s.returned);
        assert_eq!(s.domain, OutputDomain::DidNotReturn);
    }

    #[test]
    fn step_cap_fires_on_infinite_loop() {
        let code = [0xeb, 0xfe]; // jmp $  (tight infinite loop)
        let data = pe64(&code);
        let pe = PeImage::parse(&data).expect("pe");
        let opts = FollowOptions { max_steps: 1000, ..FollowOptions::default() };
        let rep = follow(&pe, &data, 0x1000, &opts);
        assert!(matches!(rep.outcome, FollowOutcome::Budget));
        assert_eq!(rep.steps, 1000);
    }
}
