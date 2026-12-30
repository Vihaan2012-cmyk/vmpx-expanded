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

use crate::native_expr::{NativeAlgebra, NativeExpr, NativeNode, set_relax_recompose};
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
    /// Record every executed native instruction into [`FollowReport::trace`]. Off
    /// by default (a whole-program run would record millions). Set only for a
    /// bounded prepass -- e.g. recovering ONE entry's bootstrap faithfully to the
    /// `jmp reg` dispatch, which the static/semantic tracers cannot reach.
    pub record_trace: bool,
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
            record_trace: false,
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
    /// Classified domain of `xmm0` low lane at the stop (an FP function returns
    /// its scalar result here).
    pub xmm0_domain: Option<OutputDomain>,
    /// Stores through a symbolic (e.g. pointer-arg / sret) address, retained for
    /// output recovery: (rendered address, width-bits, value domain). A
    /// struct-return function's body is these writes as f(inputs).
    pub output_stores: Vec<(String, u32, OutputDomain)>,
    /// Concrete indirect-dispatch edges resolved along the followed path:
    /// dispatch-site VA -> the handler-target VAs taken. This is the follower's
    /// STATIC readout of VMProtect's stack-relative handler table, usable to seed
    /// the wf engine's `symbolic_hook` dispatch oracle (no detonation).
    pub dispatch_edges: std::collections::BTreeMap<u64, Vec<u64>>,
    /// Every executed native instruction, in order (empty unless
    /// [`FollowOptions::record_trace`]). The faithful bootstrap trace: following
    /// the encrypted computed-`ret` jumps the static/semantic tracers cannot.
    pub trace: Vec<crate::DecodedInstruction>,
    /// Per register-indirect dispatch (empty unless `collect_roles`): the
    /// dispatch-site rva, the dispatch register name, and the concrete GPR file
    /// at that point as `(reg_name, value)` pairs. The decode state the codec
    /// recovery needs: VIP base/index, rolling key, and handler per step.
    pub dispatch_log: Vec<(u32, String, Vec<(String, Option<u64>)>)>,
    /// Parallel to `trace` (empty unless `record_trace`): the concrete GPR file
    /// BEFORE each executed instruction, so a codec recovery can read the exact
    /// state at the bytecode-decode load.
    pub trace_regs: Vec<Vec<(String, Option<u64>)>>,
    /// Per dispatch (empty unless `collect_roles`): the rendered symbolic VM
    /// operand-stack top cells -- the value a handler pushed = its semantic.
    pub stack_log: Vec<(u32, Vec<String>)>,
    /// SSA definitions `(t{N}, deep-refolded expr)` for every value abstracted at
    /// the widen ceiling, in order. A handler whose inlined value overflowed reads
    /// as `push t{N}` with its definition here -- the full computation in SSA
    /// form. Exprs (not strings) so a consumer with the SMT gate can prove a gate
    /// equivalent to a minimal form before rendering. Render with
    /// [`render_native_cse`].
    pub widen_defs: Vec<(String, NativeExpr)>,
    /// Per dispatch `(rva, pushed expr)` -- the VM program for the C emitter.
    pub push_exprs: Vec<(u32, NativeExpr)>,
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

/// Concrete value of an address expression that depends on NO symbolic input:
/// loads resolve against prior stores + image bytes, arithmetic folds. Returns
/// `None` the instant an `Input` leaf or an unresolvable (symbolic-byte) load is
/// hit, so a genuinely input-dependent address is never concretized. VMProtect's
/// VIP decode and handler dispatch read `table + load(vip)*k` shaped addresses
/// that are runtime-concrete but not literal `Const` nodes; folding them here is
/// what keeps the VIP tree from accumulating hundreds of symbolic loads and
/// widening. Sound: it reproduces exactly the byte the real execution reads.
fn eval_addr_const(
    e: &NativeExpr,
    mem: &Mem,
    pe: &PeImage<'_>,
    data: &[u8],
    base: u64,
    alg: &NativeAlgebra,
) -> Option<u64> {
    let ok = std::cell::Cell::new(true);
    let input = |_name: &str| -> u64 {
        ok.set(false);
        0
    };
    let load = |a: u64, w: Width| -> u64 {
        match mem_read_known(a, w, mem, pe, data, base, alg).and_then(|e| e.as_const()) {
            Some(v) => v,
            None => {
                ok.set(false);
                0
            }
        }
    };
    let v = e.eval(&input, &load)?;
    ok.get().then_some(v)
}

/// Compact renderer for a symbolic dependence.
/// One-shot deep re-fold of a FINAL output expression with the relaxed
/// byte-recompose enabled. Rebuilds through `NativeAlgebra` (re-running every
/// fold) so a recompose of a wider base -- too slow to allow in the hot build
/// loop -- collapses here, where bases are temp leaves and distribution cannot
/// recurse. Display-only; never touches live follower state.
fn node_count(e: &NativeExpr, cap: usize) -> usize {
    fn go(e: &NativeExpr, n: &mut usize, cap: usize) {
        if *n >= cap {
            return;
        }
        *n += 1;
        match e.node() {
            NativeNode::Load { address, .. } => go(address, n, cap),
            NativeNode::Unary { value, .. } => go(value, n, cap),
            NativeNode::Binary { left, right, .. } => {
                go(left, n, cap);
                go(right, n, cap);
            }
            NativeNode::Resize { value, .. } => go(value, n, cap),
            NativeNode::Intrinsic { args, .. } => args.iter().for_each(|a| go(a, n, cap)),
            NativeNode::Const { .. } | NativeNode::Input { .. } => {}
        }
    }
    let mut n = 0;
    go(e, &mut n, cap);
    n
}

fn deep_refold(e: &NativeExpr) -> NativeExpr {
    set_relax_recompose(true);
    let r = e.substitute(&|_, _| None, &|_, _| None).unwrap_or_else(|_| e.clone());
    set_relax_recompose(false);
    // Keep the re-fold only if it did not inflate the tree: the relaxed recompose
    // can feed `Truncate_W(bigbase)` into truncate-distribution and expand a
    // non-leaf base. Comparing bounded node counts captures the collapses (leaf
    // bases shrink) and discards the blow-ups.
    let cap = 16384;
    if node_count(&r, cap) <= node_count(e, cap) {
        r
    } else {
        e.clone()
    }
}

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

fn node_ptr(e: &NativeExpr) -> *const NativeNode {
    std::ptr::from_ref::<NativeNode>(e.node())
}

fn children<'a>(e: &'a NativeExpr) -> Vec<&'a NativeExpr> {
    match e.node() {
        NativeNode::Load { address, .. } => vec![address],
        NativeNode::Unary { value, .. } => vec![value],
        NativeNode::Binary { left, right, .. } => vec![left, right],
        NativeNode::Resize { value, .. } => vec![value],
        NativeNode::Intrinsic { args, .. } => args.iter().collect(),
        NativeNode::Const { .. } | NativeNode::Input { .. } => Vec::new(),
    }
}

/// Structural hash of a node combined from its children's (already memoized)
/// hashes -- O(1) per node, so a whole tree hashes in O(nodes).
fn combine_hash(e: &NativeExpr, child_hashes: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::mem::discriminant(e.node()).hash(&mut h);
    match e.node() {
        NativeNode::Const { value, width } => {
            value.hash(&mut h);
            width.bits().hash(&mut h);
        }
        NativeNode::Input { name, width } => {
            name.hash(&mut h);
            width.bits().hash(&mut h);
        }
        NativeNode::Load { width, .. } => width.bits().hash(&mut h),
        NativeNode::Unary { op, .. } => format!("{op:?}").hash(&mut h),
        NativeNode::Binary { op, .. } => format!("{op:?}").hash(&mut h),
        NativeNode::Resize { kind, width, .. } => {
            format!("{kind:?}").hash(&mut h);
            width.bits().hash(&mut h);
        }
        NativeNode::Intrinsic { name, width, .. } => {
            name.hash(&mut h);
            width.bits().hash(&mut h);
        }
    }
    for c in child_hashes {
        c.hash(&mut h);
    }
    h.finish()
}

/// Render with common-subexpression elimination keyed by STRUCTURE: a
/// subexpression that occurs two or more times (and is big enough to name)
/// becomes `uK`, defined once. Collapses the per-occurrence blow-up where
/// VMProtect reuses a decoded operand / recompose blob across a handler -- a
/// ≤widen-limit DAG that prints as hundreds of KB becomes a compact `uK = …`
/// list plus a short body. Sound: presentation only. Uses bottom-up memoized
/// hashing (O(distinct `Arc` nodes)) so it stays cheap on the biggest functions.
/// Public entry: render a recovered `NativeExpr` (e.g. a threaded-VM SSA temp
/// definition) as compact CSE'd text (`uK = …` sub-defs + body). For consumers
/// (the CLI) that hold the exprs and want to render after an optional SMT
/// simplification.
#[must_use]
pub fn render_native_cse(e: &NativeExpr) -> String {
    render_cse(e)
}

fn render_cse(e: &NativeExpr) -> String {
    use std::collections::HashMap;
    const CSE_MIN_NODES: usize = 6;
    // Single descend-once traversal: memoize a structural hash per Arc, count
    // parent-edge reaches, and record post-order (children before parents).
    let mut hash: HashMap<*const NativeNode, u64> = HashMap::new();
    let mut reach: HashMap<*const NativeNode, usize> = HashMap::new();
    let mut post: Vec<(*const NativeNode, NativeExpr)> = Vec::new();
    fn visit(
        e: &NativeExpr,
        hash: &mut HashMap<*const NativeNode, u64>,
        reach: &mut HashMap<*const NativeNode, usize>,
        post: &mut Vec<(*const NativeNode, NativeExpr)>,
    ) -> u64 {
        let p = node_ptr(e);
        *reach.entry(p).or_insert(0) += 1;
        if let Some(&hv) = hash.get(&p) {
            return hv;
        }
        let child_hashes: Vec<u64> = children(e).iter().map(|c| visit(c, hash, reach, post)).collect();
        let hv = combine_hash(e, &child_hashes);
        hash.insert(p, hv);
        post.push((p, e.clone()));
        hv
    }
    visit(e, &mut hash, &mut reach, &mut post);
    // Structural occurrences: sum parent-edge reaches over all Arcs sharing a
    // structural hash (distinct Arcs of equal structure count together).
    let mut occ: HashMap<u64, usize> = HashMap::new();
    for (p, _) in &post {
        *occ.entry(hash[p]).or_insert(0) += reach[p];
    }
    // Name a structure (by its hash) the first time a worthy instance is seen in
    // post-order -- children before parents, so defs are in dependency order.
    let mut name_by_hash: HashMap<u64, String> = HashMap::new();
    let mut order: Vec<(String, NativeExpr)> = Vec::new();
    for (p, e) in &post {
        let hv = hash[p];
        if name_by_hash.contains_key(&hv) {
            continue;
        }
        let worthy = occ[&hv] >= 2
            && node_count(e, CSE_MIN_NODES + 1) > CSE_MIN_NODES
            && !matches!(e.node(), NativeNode::Const { .. } | NativeNode::Input { .. });
        if worthy {
            let nm = format!("u{}", order.len());
            name_by_hash.insert(hv, nm.clone());
            order.push((nm, e.clone()));
        }
    }
    if order.is_empty() {
        return render(e);
    }
    // Render, emitting the name for any node whose structure is named -- except
    // the one currently being defined (`skip`). Memoized by Arc ptr.
    fn rw(
        e: &NativeExpr,
        hash: &HashMap<*const NativeNode, u64>,
        name_by_hash: &HashMap<u64, String>,
        memo: &mut HashMap<*const NativeNode, String>,
        skip: u64,
    ) -> String {
        let p = node_ptr(e);
        let hv = hash.get(&p).copied().unwrap_or(0);
        if hv != skip && let Some(nm) = name_by_hash.get(&hv) {
            return nm.clone();
        }
        if let Some(s) = memo.get(&p) {
            return s.clone();
        }
        let s = match e.node() {
            NativeNode::Const { value, .. } => format!("{value:#x}"),
            NativeNode::Input { name, .. } => name.clone(),
            NativeNode::Load { width, address } => {
                format!("[{}]:{}", rw(address, hash, name_by_hash, memo, skip), width.bits())
            }
            NativeNode::Unary { op, value } => format!("{op:?}({})", rw(value, hash, name_by_hash, memo, skip)),
            NativeNode::Binary { op, left, right } => format!(
                "({} {op:?} {})",
                rw(left, hash, name_by_hash, memo, skip),
                rw(right, hash, name_by_hash, memo, skip)
            ),
            NativeNode::Resize { kind, width, value } => {
                format!("{kind:?}{}({})", width.bits(), rw(value, hash, name_by_hash, memo, skip))
            }
            NativeNode::Intrinsic { name, args, .. } => format!(
                "{name}({})",
                args.iter().map(|a| rw(a, hash, name_by_hash, memo, skip)).collect::<Vec<_>>().join(", ")
            ),
        };
        memo.insert(p, s.clone());
        s
    }
    let mut memo: HashMap<*const NativeNode, String> = HashMap::new();
    let mut out = String::new();
    for (nm, sub) in &order {
        let body = rw(sub, &hash, &name_by_hash, &mut memo, hash[&node_ptr(sub)]);
        out.push_str(&format!("\n//      {nm} = {body}"));
    }
    let root = rw(e, &hash, &name_by_hash, &mut memo, hash[&node_ptr(e)]);
    format!("{root}{out}")
}

/// Rewrite `e` so that any subtree equal to one of the `prior` VM operand-stack
/// cells is replaced by a named leaf `s{j}` (stack depth `j` at handler entry).
/// A handler's pushed value is composed from the cells it popped, so this turns
/// the whole inlined expression into a shallow operation over its stack inputs
/// -- the form a devirtualized VM program should read as. Top-down (stops at the
/// first match) and depth-bounded, so it stays cheap even on a large tree; only
/// non-trivial cells (>= `NAME_MIN_NODES`) are named, leaving clean constants and
/// simple loads inline.
const NAME_MIN_NODES: usize = 4;
const NAME_MAX_DEPTH: usize = 24;

fn name_operands(
    alg: &NativeAlgebra,
    e: &NativeExpr,
    prior: &std::collections::HashMap<NativeExpr, usize>,
    depth: usize,
) -> NativeExpr {
    if let Some(&j) = prior.get(e) {
        return alg.input(e.width(), &format!("s{j}"));
    }
    if depth >= NAME_MAX_DEPTH {
        return e.clone();
    }
    let d = depth + 1;
    let rebuilt = match e.node() {
        NativeNode::Const { .. } | NativeNode::Input { .. } => return e.clone(),
        NativeNode::Load { width, address } => {
            Ok(alg.load(*width, name_operands(alg, address, prior, d)))
        }
        NativeNode::Unary { op, value } => alg.unary(*op, name_operands(alg, value, prior, d)),
        NativeNode::Binary { op, left, right } => alg.binary(
            *op,
            name_operands(alg, left, prior, d),
            name_operands(alg, right, prior, d),
        ),
        NativeNode::Resize { kind, width, value } => {
            alg.resize(*kind, *width, name_operands(alg, value, prior, d))
        }
        NativeNode::Intrinsic { width, name, args } => {
            let new_args = args.iter().map(|a| name_operands(alg, a, prior, d)).collect();
            Ok(alg.intrinsic(*width, name, new_args))
        }
    };
    rebuilt.unwrap_or_else(|_| e.clone())
}

/// Node-count ceiling for a single register/flag/stored expression. A tight VM
/// loop that keeps composing an unfolded symbolic value doubles its expression
/// tree each turn; past this it is widened to a fresh symbolic leaf (abstraction)
/// so the run stays bounded instead of exhausting memory. Sound for the follower:
/// widening only loses precision -- it turns a would-be concrete decision into an
/// honest CONTEXT-DEPENDENT stop, never a wrong answer.
const EXPR_WIDEN_LIMIT: usize = 4096;

/// The effective widen ceiling, overridable via `VMPX_WIDEN_LIMIT`. Raising it
/// only improves precision (widening is a sound abstraction), at a bounded
/// memory/time cost -- the per-occurrence node count is still capped at this
/// value, so an exponentially-doubling tree is still caught, just a few
/// doublings later. Lets a handler that a nest of folds would collapse survive
/// long enough for those folds to run before it is abstracted to a leaf.
fn widen_limit() -> usize {
    std::env::var("VMPX_WIDEN_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 64)
        .unwrap_or(EXPR_WIDEN_LIMIT)
}


/// Whether `e`'s node tree reaches `limit` nodes (early-out). `Arc`-shared
/// subtrees are counted per occurrence, so this over-estimates -- exactly the
/// right bias for a growth guard (it fires on the blow-up shapes).
fn tree_reaches(e: &NativeExpr, limit: usize) -> bool {
    fn go(e: &NativeExpr, n: &mut usize, limit: usize) -> bool {
        *n += 1;
        if *n >= limit {
            return true;
        }
        match e.node() {
            NativeNode::Load { address, .. } => go(address, n, limit),
            NativeNode::Unary { value, .. } => go(value, n, limit),
            NativeNode::Binary { left, right, .. } => go(left, n, limit) || go(right, n, limit),
            NativeNode::Resize { value, .. } => go(value, n, limit),
            NativeNode::Intrinsic { args, .. } => args.iter().any(|a| go(a, n, limit)),
            NativeNode::Const { .. } | NativeNode::Input { .. } => false,
        }
    }
    let mut n = 0;
    go(e, &mut n, limit)
}

/// Diagnostic: collect the distinct `Input` leaf names and count `Load` nodes in
/// an expression (what a widened VIP/flag tree actually depends on).
fn collect_leaves(
    e: &NativeExpr,
    inputs: &mut std::collections::BTreeSet<String>,
    loads: &mut usize,
    intrinsics: &mut std::collections::BTreeSet<String>,
) {
    match e.node() {
        NativeNode::Const { .. } => {}
        NativeNode::Input { name, .. } => {
            inputs.insert(name.clone());
        }
        NativeNode::Load { address, .. } => {
            *loads += 1;
            collect_leaves(address, inputs, loads, intrinsics);
        }
        NativeNode::Unary { value, .. } => collect_leaves(value, inputs, loads, intrinsics),
        NativeNode::Binary { left, right, .. } => {
            collect_leaves(left, inputs, loads, intrinsics);
            collect_leaves(right, inputs, loads, intrinsics);
        }
        NativeNode::Resize { value, .. } => collect_leaves(value, inputs, loads, intrinsics),
        NativeNode::Intrinsic { name, args, .. } => {
            intrinsics.insert(name.clone());
            for a in args {
                collect_leaves(a, inputs, loads, intrinsics);
            }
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
    /// `(low, high)` 64-bit lanes of the 16 XMM registers, so scalar SSE/FP
    /// computation is modeled (not dropped) and an FP function's result reaches the
    /// stop. Unwritten lanes stay their `xmm<n>_{lo,hi}_in` input.
    xmm: BTreeMap<u8, (NativeExpr, NativeExpr)>,
    mem: Mem,
    capped: bool,
    widen_count: usize,
    xmm_writes: usize,
    sym_store_count: usize,
    /// Symbolic-address stores retained for OUTPUT recovery: (addr, width-bits,
    /// value). A struct-return (`sret`) function writes its result through a
    /// pointer arg (a symbolic address), so these are the recovered body; kept
    /// newest-last. (Memory is still cleared for READ soundness; this list is a
    /// write-only record for the final output, never read back.)
    out_stores: Vec<(NativeExpr, u32, NativeExpr)>,
    data_reads: Vec<(u64, u32, u64)>,
    dispatch_log: Vec<(u32, Gpr, [Option<u64>; 16])>,
    /// Per dispatch: the rendered symbolic VM operand-stack top cells (relative to
    /// the VSP candidate rbp). The value a handler PUSHES is its semantic -- its
    /// top-level operation (`nor`/`add`/const/…) over the operands it popped.
    stack_log: Vec<(u32, Vec<String>)>,
    /// The raw (un-named) VM operand-stack cell expressions captured at the
    /// previous dispatch. A handler's pushed value is built by reading these
    /// cells, so any subtree of the new top equal to one of these IS that popped
    /// operand -- naming it `s{j}` renders the handler as a shallow operation
    /// over its stack inputs instead of the whole inlined history.
    prev_stack_cells: Vec<NativeExpr>,
    /// SSA record of every value the follower had to abstract at the widen
    /// ceiling: `(t{N}, defining expr)`. The defining expr references PRIOR
    /// `t{M}` leaves (earlier widens flowed forward), so each is bounded by the
    /// widen limit -- together they are the full computation in SSA form, so a
    /// handler whose inlined value was too big still reads as `push t{N}` with
    /// `t{N} = <bounded op over t's / inputs>` recorded here. The whole program
    /// is thus fully devirted (no opaque `__widened` black holes).
    widen_defs: Vec<(String, NativeExpr)>,
    /// Per dispatch `(rva, top-of-stack expr)` -- the value each handler pushed,
    /// deep-refolded, no operand-naming. The C emitter walks these as the VM
    /// program (temps keep each bounded).
    push_exprs: Vec<(u32, NativeExpr)>,
    /// Under concretize mode, force a Clobbered flag to concrete 0 (so an
    /// unmodeled-AF read folds) instead of dropping it to an unresolved input.
    force_concrete_flags: bool,
    /// Seed entry flags concrete, and force a Clobbered flag to 0 on read, so the
    /// caller's don't-care EFLAGS (and the undefined AF) never leak into the VIP
    /// via VMProtect's `pushf` obfuscation. Flag-only (does NOT concretize memory
    /// like `force_concrete_flags`). Default on; `VMPX_FOLLOW_SYMBOLIC_FLAGS=1` off.
    concretize_flags: bool,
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
        mem_read_known(a, width, &self.mem, self.pe, self.data, self.base, &self.alg).unwrap_or_else(
            || {
                if self.force_concrete_flags {
                    // Concretize mode: an unwritten, non-image cell (uninitialized TEB
                    // or stack scratch) reads 0 rather than a fresh symbolic Load, so
                    // the trace stays fully concrete and the VIP keeps folding.
                    self.alg.constant(width, 0)
                } else {
                    self.alg.load(width, self.alg.constant(Width::W64, a))
                }
            },
        )
    }

    /// Widen an over-large expression to a fresh symbolic leaf (see
    /// [`EXPR_WIDEN_LIMIT`]) so a tight VM loop cannot grow a register/flag tree
    /// without bound. Lossy but sound: the value becomes an honest unknown.
    /// Flag-MBA solver: an over-large bitwise/flag expression over a few symbolic
    /// variables that evaluates to the SAME constant across a battery of test
    /// vectors is data-independent (VMProtect's flag-MBA obfuscation cancels), so
    /// fold it to that constant instead of widening to an opaque leaf. Gated to
    /// expressions that actually contain flag intrinsics + a small variable set,
    /// and confirmed over {0, ~0, and mixed} values per variable to avoid folding a
    /// genuinely input-dependent expression.
    fn fold_data_independent(&self, e: &NativeExpr) -> Option<NativeExpr> {
        let mut vars = std::collections::BTreeSet::new();
        let mut loads = 0usize;
        let mut intrinsics = std::collections::BTreeSet::new();
        collect_leaves(e, &mut vars, &mut loads, &mut intrinsics);
        // An opaque-zero / opaque-constant predicate is a (possibly large) tree
        // over a few symbolic inputs -- and, for VMProtect's computed-return and
        // VIP obfuscation, loads from addresses that become concrete once those
        // inputs are fixed (an image/TEB table indexed by a dead register). We
        // decide constancy by exhaustive sampling over the inputs, resolving each
        // load at its now-concrete address from image + prior stores. Bail when
        // that set is too large to sample, or when a load does not resolve
        // (fail-closed: never invent a value). `_loads`/`_intrinsics` only gate
        // size; the sampling itself is the test.
        let _ = &intrinsics;
        const MAX_VARS: usize = 7;
        if vars.is_empty() || vars.len() > MAX_VARS {
            return None;
        }
        let _ = loads;
        let vars: Vec<String> = vars.into_iter().collect();
        let width = e.width();
        let mask = if width.bits() >= 64 { u64::MAX } else { (1u64 << width.bits()) - 1 };
        // A flag input is a single bit: sample it only as {0, 1}. Everything else
        // gets diverse wide values. This both shrinks the space (6 flags + a GPR
        // is 2^6*4 = 256, not 4^7 = 16384) and is semantically exact for flags.
        let is_flag = |n: &str| {
            matches!(n, "cf_in" | "pf_in" | "af_in" | "zf_in" | "sf_in" | "of_in" | "df_in")
        };
        let wide = [0u64, mask, 0x5555_5555_5555_5555, 0x0123_4567_89ab_cdef];
        let per_var: Vec<&[u64]> = vars
            .iter()
            .map(|v| if is_flag(v) { &[0u64, 1u64][..] } else { &wide[..] })
            .collect();
        let total = per_var.iter().try_fold(1usize, |acc, s| acc.checked_mul(s.len()))?;
        if total > 100_000 {
            return None;
        }
        let mut result: Option<u64> = None;
        for i in 0..total {
            let mut idx = i;
            let assign: std::collections::BTreeMap<String, u64> = vars
                .iter()
                .zip(&per_var)
                .map(|(v, vals)| {
                    let val = vals[idx % vals.len()];
                    idx /= vals.len();
                    (v.clone(), val)
                })
                .collect();
            let input = |name: &str| assign.get(name).copied().unwrap_or(0);
            // A load whose (now-concrete) address is backed by image or a prior
            // store takes its real value. Any OTHER address is UNINTERPRETED
            // memory: give it a fresh-but-consistent value per (address, sample)
            // -- a different pseudo-random function of memory each sample. A target
            // that stays constant across all samples therefore does NOT depend on
            // that memory, so it is genuinely opaque-constant (sound to fold);
            // one that varies with the memory function fails the fold and stops,
            // instead of being mis-resolved to a wrong "constant" (the old
            // fix-to-0 bug that spun the dispatch loop on garbage).
            let seed = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0xD1B5);
            let load = |a: u64, w: Width| -> u64 {
                if let Some(v) = mem_read_known(a, w, &self.mem, self.pe, self.data, self.base, &self.alg)
                    .and_then(|e| e.as_const())
                {
                    return v;
                }
                let mut x = a ^ seed;
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let wm = if w.bits() >= 64 { u64::MAX } else { (1u64 << w.bits()) - 1 };
                (x ^ (x >> 31)) & wm
            };
            let v = e.eval(&input, &load)?;
            match result {
                None => result = Some(v),
                Some(r) if r != v => return None,
                _ => {}
            }
        }
        result.map(|v| self.alg.constant(width, v))
    }

    /// Resolve a transfer target to a concrete address: a literal constant, an
    /// input-free evaluation against image + stores, or -- for VMProtect's
    /// opaque-constant computed return/dispatch -- a value proven constant by
    /// exhaustive sampling over its symbolic inputs ([`fold_data_independent`]).
    fn resolve_const_target(&self, e: &NativeExpr) -> Option<u64> {
        e.as_const()
            .or_else(|| eval_addr_const(e, &self.mem, self.pe, self.data, self.base, &self.alg))
            .or_else(|| self.fold_data_independent(e).and_then(|c| c.as_const()))
    }

    fn widen(&mut self, e: NativeExpr) -> NativeExpr {
        if tree_reaches(&e, widen_limit()) {
            // A big tree with NO symbolic input is data-independent: VMProtect's
            // VIP decode / integrity checksum folds hundreds of concrete image
            // bytes through flag arithmetic. Evaluate it against image + prior
            // stores; if it resolves it is a constant, not something to abstract.
            // (Fails closed on any symbolic input or unknown byte -> sound.)
            if let Some(v) = eval_addr_const(&e, &self.mem, self.pe, self.data, self.base, &self.alg)
            {
                return self.alg.constant(e.width(), v);
            }
            if let Some(folded) = self.fold_data_independent(&e) {
                return folded;
            }
            self.widen_count += 1;
            if self.widen_count <= 6 && std::env::var_os("VMPX_FOLLOW_DEBUG").is_some() {
                let mut inputs = std::collections::BTreeSet::new();
                let mut loads = 0usize;
                let mut intrinsics = std::collections::BTreeSet::new();
                collect_leaves(&e, &mut inputs, &mut loads, &mut intrinsics);
                eprintln!(
                    "[widen #{}] width={:?} inputs={:?} loads={} intrinsics={:?}",
                    self.widen_count,
                    e.width(),
                    inputs,
                    loads,
                    intrinsics
                );
            }
            // Record the abstracted value as an SSA temp whose definition is `e`
            // (bounded: it references prior `t{M}` temps as leaves). `push t{N}`
            // plus this definition keeps the handler fully devirted instead of an
            // opaque `__widened` leaf.
            let name = format!("t{}", self.widen_count);
            let leaf = self.alg.input(e.width(), &name);
            self.widen_defs.push((name, e));
            leaf
        } else {
            e
        }
    }

    /// Lifts one data instruction and composes it into persistent state.
    fn step_data(&mut self, ins: &Instruction) -> Result<(), String> {
        let sem = lift_block_with(
            &self.alg,
            std::slice::from_ref(ins),
            LiftOptions { model_xmm: true, serve_teb: true, ..LiftOptions::default() },
        )
        .map_err(|e| format!("lift: {e}"))?;

        let concrete = self.force_concrete_flags;
        let (new_regs, new_flags, new_xmm, writes, img_reads) = {
            let regs = &self.regs;
            let flags = &self.flags;
            let xmm = &self.xmm;
            let mem = &self.mem;
            let (pe, data, base, alg) = (self.pe, self.data, self.base, &self.alg);
            let input = |name: &str, _w: Width| -> Option<NativeExpr> {
                if let Some(g) = Gpr::ALL.iter().find(|g| g.input_name() == name) {
                    return regs.get(g).cloned();
                }
                if let Some((n, hi)) = parse_xmm_lane(name) {
                    return xmm.get(&n).map(|(lo, h)| if hi { h.clone() } else { lo.clone() });
                }
                FLAGS.iter().find(|f| format!("{}_in", f.name()) == name).and_then(|f| flags.get(f).cloned())
            };
            let load = |addr: &NativeExpr, w: Width| -> Option<NativeExpr> {
                // Resolve the address: a literal const, else a data-independent
                // (input-free) address evaluated against image + prior stores.
                // The latter folds VMProtect's `table + load(vip)*k` dispatch and
                // VIP-decode reads, which are runtime-concrete but not `Const`
                // nodes, so they would otherwise stay symbolic Loads and widen.
                let a = addr
                    .as_const()
                    .or_else(|| eval_addr_const(addr, mem, pe, data, base, alg))?;
                if std::env::var_os("VMPX_DIAG_ADDR").is_some() && a < 0x1_0000 {
                    let r = render(addr);
                    eprintln!("[addrdiag] @{:#x} read [{:#x}] w={:?} from expr {}", ins.ip(), a, w, if r.len() > 260 { format!("{}...", &r[..260]) } else { r });
                }
                // Concretize mode: an unwritten, non-image cell (uninitialized VM
                // stack / scratch) reads 0 rather than staying a symbolic Load that
                // accumulates and widens the VIP tree.
                mem_read_known(a, w, mem, pe, data, base, alg)
                    .or_else(|| concrete.then(|| alg.constant(w, 0)))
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
            let mut new_xmm = Vec::new();
            for n in &sem.xmm_written {
                if let Some((lo, hi)) = sem.xmm.get(n) {
                    let lo = lo.substitute(&input, &load).map_err(|e| e.0)?;
                    let hi = hi.substitute(&input, &load).map_err(|e| e.0)?;
                    new_xmm.push((*n, lo, hi));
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
            (new_regs, new_flags, new_xmm, writes, img_reads)
        };

        self.data_reads.extend(img_reads);
        for (n, lo, hi) in new_xmm {
            self.xmm_writes += 1;
            let lo = self.widen(lo);
            let hi = self.widen(hi);
            self.xmm.insert(n, (lo, hi));
        }
        let rsi_before = self.regs.get(&Gpr::Rsi).and_then(|e| e.as_const());
        for (g, e) in new_regs {
            let e = self.widen(e);
            self.regs.insert(g, e);
        }
        if std::env::var_os("VMPX_DIAG_KEY").is_some()
            && rsi_before.is_some()
            && self.regs.get(&Gpr::Rsi).and_then(|e| e.as_const()).is_none()
        {
            let r = render(self.regs.get(&Gpr::Rsi).unwrap());
            eprintln!(
                "[rsiflip] @{:#x} `{}` rsi {:#x} -> SYMBOLIC {}",
                ins.ip(),
                ins,
                rsi_before.unwrap(),
                if r.len() > 200 { format!("{}...", &r[..200]) } else { r },
            );
        }
        for (f, v) in new_flags {
            match v {
                Some(e) => {
                    let e = self.widen(e);
                    self.flags.insert(f, e);
                }
                None => {
                    if self.force_concrete_flags || self.concretize_flags {
                        self.flags.insert(f, self.alg.constant(Width::W8, 0));
                    } else {
                        self.flags.remove(&f);
                    }
                }
            }
        }
        for (addr, width, val) in writes {
            let val = self.widen(val);
            match addr.as_const() {
                Some(a) => self.mem_store(a, width, &val),
                None => {
                    self.sym_store_count += 1;
                    // Retain the store for OUTPUT recovery (an sret function writes
                    // its result through a pointer arg = a symbolic address) before
                    // the conservative read-soundness clear below.
                    let addr = self.widen(addr);
                    self.out_stores.push((addr, width.bits(), val));
                    if !self.opts.skip_sym_stores {
                        self.mem.clear();
                    }
                }
            }
        }
        Ok(())
    }
}

/// Parse a lifter XMM-lane input name `xmm<n>_lo_in` / `xmm<n>_hi_in` -> (n, is_high).
fn parse_xmm_lane(name: &str) -> Option<(u8, bool)> {
    let rest = name.strip_prefix("xmm")?;
    let (num, hi) = rest
        .strip_suffix("_lo_in")
        .map(|n| (n, false))
        .or_else(|| rest.strip_suffix("_hi_in").map(|n| (n, true)))?;
    Some((num.parse::<u8>().ok()?, hi))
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
    // Experiment (VMPX_FOLLOW_CONCRETE_CTX): the VM's VIP is an MBA expression over
    // the entry CONTEXT registers (rsi/rbp/rdi/rbx/...) which NativeExpr can't fold,
    // so it grows and widens. Concretize the non-arg context/scratch registers and
    // flags so the MBA collapses to a concrete VIP; keep the Win64 data args
    // (rcx/rdx/r8/r9 + xmm) symbolic so the recovered body stays f(inputs).
    let concrete_ctx = std::env::var_os("VMPX_FOLLOW_CONCRETE_CTX").is_some();
    let concrete_all = std::env::var_os("VMPX_FOLLOW_CONCRETE_ALL").is_some();
    let mut m = Follower {
        alg,
        pe,
        data,
        base,
        opts: *opts,
        regs: BTreeMap::new(),
        flags: BTreeMap::new(),
        xmm: BTreeMap::new(),
        mem: Mem::default(),
        capped: false,
        widen_count: 0,
        xmm_writes: 0,
        sym_store_count: 0,
        out_stores: Vec::new(),
        data_reads: Vec::new(),
        dispatch_log: Vec::new(),
        stack_log: Vec::new(),
        prev_stack_cells: Vec::new(),
        widen_defs: Vec::new(),
        push_exprs: Vec::new(),
        // Under concretize mode, a flag the lifter can't model (Clobbered, e.g. the
        // unmodeled AF) is forced to concrete 0 rather than dropped, so a later read
        // folds instead of reintroducing an unresolved `af_in` leaf that re-grows
        // the VIP tree.
        force_concrete_flags: concrete_ctx || concrete_all,
        concretize_flags: concrete_ctx
            || concrete_all
            || std::env::var_os("VMPX_FOLLOW_SYMBOLIC_FLAGS").is_none(),
    };
    // Scratch callee-saved regs (r12-r15, rbx): not VM roles (rsi=VIP/rbp=VSP) and
    // not data args, but the VIP's MBA mixes their entry values as obfuscation that
    // cancels. NativeExpr can't prove the cancellation, so they re-grow the VIP tree;
    // concretizing just these to 0 (any value, since they cancel) lets it fold while
    // keeping the roles and the DATA args symbolic for a real f(inputs).
    let concrete_scratch = std::env::var_os("VMPX_FOLLOW_CONCRETE_SCRATCH").is_some();
    for g in Gpr::ALL {
        let name = g.input_name();
        let is_arg = matches!(name.as_str(), "rcx_in" | "rdx_in" | "r8_in" | "r9_in");
        let is_scratch = matches!(name.as_str(), "r12_in" | "r13_in" | "r14_in" | "r15_in" | "rbx_in");
        if (concrete_ctx && !is_arg) || concrete_all || (concrete_scratch && is_scratch) {
            m.regs.insert(g, alg.constant(Width::W64, 0));
        } else {
            m.regs.insert(g, alg.input(Width::W64, &name));
        }
    }
    m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, opts.stack_base));
    // Entry flags are seeded CONCRETE (0), not symbolic. A function's observable
    // behavior never depends on the caller's incoming arithmetic flags (no ABI
    // passes data in EFLAGS), so VMProtect's `pushf` of the entry flags into the
    // VM stack is pure obfuscation. Left symbolic, that pushf word (`0x202 |
    // cf_in | pf_in<<2 | ...`) propagates into the VIP when a handler reloads it
    // (`mov rsi,[rbp]`), turning the VIP symbolic and stalling every later
    // dispatch. Concrete 0 collapses it and keeps the VIP concrete. Flags
    // COMPUTED during the run stay precise, so flag-driven branches are
    // unaffected. `VMPX_FOLLOW_SYMBOLIC_FLAGS=1` restores the old symbolic seed.
    let symbolic_flags = std::env::var_os("VMPX_FOLLOW_SYMBOLIC_FLAGS").is_some();
    for f in FLAGS {
        if concrete_ctx || concrete_all || !symbolic_flags {
            m.flags.insert(f, alg.constant(Width::W8, 0));
        } else {
            m.flags.insert(f, alg.input(Width::W8, &format!("{}_in", f.name())));
        }
    }
    for n in 0..16u8 {
        if concrete_all {
            m.xmm.insert(n, (alg.constant(Width::W64, 0), alg.constant(Width::W64, 0)));
        } else {
            m.xmm.insert(
                n,
                (
                    alg.input(Width::W64, &format!("xmm{n}_lo_in")),
                    alg.input(Width::W64, &format!("xmm{n}_hi_in")),
                ),
            );
        }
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
    let mut trace: Vec<crate::DecodedInstruction> = Vec::new();
    let mut trace_regs: Vec<Vec<(String, Option<u64>)>> = Vec::new();
    let mut visits: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();

    let outcome = loop {
        if steps >= opts.max_steps {
            break FollowOutcome::Budget;
        }
        if m.capped {
            break FollowOutcome::MemoryCapped;
        }
        steps += 1;
        if std::env::var_os("VMPX_FOLLOW_DEBUG").is_some() {
            *visits.entry(rip).or_default() += 1;
        }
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
        if opts.record_trace {
            trace.push(crate::DecodedInstruction {
                rva: Rva(rva),
                va: vmpx_pe::Va(rip),
                bytes: bytes[..ins.len().min(bytes.len())].to_vec(),
                instruction: ins,
            });
            // Pre-execution concrete GPR file, so a codec recovery can read the
            // EXACT decode state (VIP base/index, rolling key) at the bytecode
            // load -- the dispatch snapshot is taken later (after operands are
            // consumed) and has the wrong VIP.
            trace_regs.push(
                Gpr::ALL
                    .iter()
                    .map(|g| (g.name().to_string(), m.regs.get(g).and_then(|e| e.as_const())))
                    .collect(),
            );
        }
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
                match m.resolve_const_target(&target) {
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
                        if std::env::var_os("VMPX_DIAG_KEY").is_some() {
                            let tgt = m.regs.get(&g).and_then(|e| e.as_const());
                            let rsi = m.regs.get(&Gpr::Rsi).and_then(|e| e.as_const());
                            // Log the dispatch index, the target-reg concreteness,
                            // and rsi (VIP) -- so the concrete->symbolic VIP
                            // transition is visible.
                            if tgt.is_none() || m.dispatch_log.len() % 200 == 0 {
                                eprintln!(
                                    "[keydiag] disp#{} @{rva:#x} via {}: target={} rsi={}",
                                    m.dispatch_log.len(), g.name(),
                                    tgt.map_or("SYMBOLIC".to_string(), |t| format!("{t:#x}")),
                                    rsi.map_or("SYMBOLIC".to_string(), |v| format!("{v:#x}")),
                                );
                            }
                        }
                        m.dispatch_log.push((rva, g, snap));
                        // Symbolic VM operand-stack top (VSP candidate rbp): the
                        // value the just-run handler PUSHED is its semantic.
                        if let Some(vsp) = m.regs.get(&Gpr::Rbp).and_then(|e| e.as_const()) {
                            let cap = std::env::var("VMPX_CELL_CAP")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(72);
                            // Raw cell exprs (top 6 of the VM operand stack).
                            let raw: Vec<NativeExpr> = (0..6u64)
                                .map(|k| m.mem_read(vsp.wrapping_add(k * 8), Width::W64))
                                .collect();
                            // Name any subtree equal to a prior-dispatch cell `s{j}`
                            // so the pushed value reads as an op over its operands.
                            let prior: std::collections::HashMap<NativeExpr, usize> = m
                                .prev_stack_cells
                                .iter()
                                .enumerate()
                                .filter(|(_, c)| tree_reaches(c, NAME_MIN_NODES))
                                .map(|(j, c)| (c.clone(), j))
                                .collect();
                            let cells: Vec<String> = raw
                                .iter()
                                .map(|c| {
                                    let named = name_operands(&m.alg, c, &prior, 0);
                                    let s = render(&deep_refold(&named));
                                    if s.chars().count() > cap {
                                        format!("{}…", s.chars().take(cap).collect::<String>())
                                    } else {
                                        s
                                    }
                                })
                                .collect();
                            m.stack_log.push((rva, cells));
                            // Raw top-of-stack expr (no operand-naming), deep-
                            // refolded: the value this snapshot's handler left on
                            // top, for the C emitter (temps cap its size).
                            m.push_exprs.push((rva, deep_refold(&raw[0])));
                            m.prev_stack_cells = raw;
                        }
                    }
                    let e = m.regs.get(&g).unwrap().clone();
                    // Resolve a dispatch target: plain const, input-free image/store
                    // eval, else the opaque-constant proof (now sound -- unresolved
                    // memory is modeled as an uninterpreted per-sample function, so a
                    // target that depends on memory fails the fold instead of being
                    // mis-folded to garbage). Guarded: the proven target must be a
                    // DIFFERENT executable address, never a self-loop back here.
                    let in_exec = |t: u64| {
                        u32::try_from(t.wrapping_sub(m.base)).ok().is_some_and(|r| {
                            m.pe.sections.iter().any(|s| s.contains_mapped_rva(Rva(r)) && s.characteristics & 0x2000_0000 != 0)
                        })
                    };
                    let here = u64::from(rva).wrapping_add(m.base);
                    let resolved = e
                        .as_const()
                        .or_else(|| eval_addr_const(&e, &m.mem, m.pe, m.data, m.base, &m.alg))
                        .or_else(|| {
                            m.fold_data_independent(&e)
                                .and_then(|c| c.as_const())
                                .filter(|&t| t != here && t != rip && in_exec(t))
                        });
                    match resolved {
                        Some(t) => {
                            if is_call {
                                m.store_const(rsp - 8, Width::W64, next);
                                m.regs.insert(Gpr::Rsp, alg.constant(Width::W64, rsp - 8));
                            }
                            transfers += 1;
                            rip = t;
                        }
                        None => {
                            if std::env::var_os("VMPX_DIAG_EXIT").is_some() {
                                let rbp = m.regs.get(&Gpr::Rbp).and_then(|e| e.as_const());
                                eprintln!("[exitdiag] unresolved dispatch @{rva:#x} via {}; rbp(VSP)={:?} rsp={:?}", g.name(), rbp.map(|v| format!("{v:#x}")), m.rsp().map(|v| format!("{v:#x}")));
                                let mut dump = |label: &str, base: u64, lo: i64, hi: i64| {
                                    for off in (lo..hi).step_by(8) {
                                        let a = base.wrapping_add(off as u64);
                                        match mem_read_known(a, Width::W64, &m.mem, m.pe, m.data, m.base, &m.alg) {
                                            Some(e) => match e.as_const() {
                                                Some(0) => {}
                                                Some(v) => eprintln!("[exitdiag]   [{label}{off:+#x}] = {v:#x}"),
                                                None => { let r = render(&e); eprintln!("[exitdiag]   [{label}{off:+#x}] = SYM {}", if r.len()>120 {&r[..120]} else {&r}); }
                                            },
                                            None => {}
                                        }
                                    }
                                };
                                if let Some(vsp) = rbp { dump("VSP", vsp, -0x20, 0x180); }
                                if let Some(sp) = m.rsp() { dump("RSP", sp, 0, 0x100); }
                            }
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
                // GS/FS (TEB/PEB) data operands are served from a synthetic TEB by
                // the lifter (serve_teb), so they no longer abort the follow.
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
    let xmm0_domain = m.xmm.get(&0).map(|(lo, _)| classify_output(lo));
    if std::env::var_os("VMPX_FOLLOW_DEBUG").is_some() {
        eprintln!(
            "[follow-dbg] {start_rva:#x}: outcome={outcome:?} steps={steps} xmm_writes={} out_stores={} widen={} xmm0={:?}",
            m.xmm_writes,
            m.out_stores.len(),
            m.widen_count,
            xmm0_domain,
        );
        let mut hot: Vec<(u64, u32)> = visits.into_iter().collect();
        hot.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
        let top: Vec<String> = hot.iter().take(6).map(|(a, c)| format!("{a:#x}×{c}")).collect();
        eprintln!("[follow-dbg] hottest rvas: {}", top.join(" "));
    }
    // Retained symbolic-address stores = the body of a struct-return function.
    // Keep the LAST write to each distinct address (a slot's final value).
    let mut by_addr: std::collections::BTreeMap<String, (u32, OutputDomain)> =
        std::collections::BTreeMap::new();
    for (addr, bits, val) in &m.out_stores {
        by_addr.insert(render(addr), (*bits, classify_output(val)));
    }
    let output_stores: Vec<(String, u32, OutputDomain)> =
        by_addr.into_iter().map(|(a, (b, d))| (a, b, d)).collect();
    // Concrete dispatch edges resolved along the path (site VA -> handler VAs):
    // the dispatch register's concrete value at each indirect-dispatch snapshot.
    let gidx = |g: Gpr| Gpr::ALL.iter().position(|x| *x == g).unwrap();
    let mut edges: std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> =
        std::collections::BTreeMap::new();
    for (site, dreg, snap) in &m.dispatch_log {
        if let Some(t) = snap[gidx(*dreg)] {
            edges.entry(base + u64::from(*site)).or_default().insert(t);
        }
    }
    let dispatch_edges: std::collections::BTreeMap<u64, Vec<u64>> =
        edges.into_iter().map(|(k, v)| (k, v.into_iter().collect())).collect();
    let dispatch_log: Vec<(u32, String, Vec<(String, Option<u64>)>)> = m
        .dispatch_log
        .iter()
        .map(|(site, dreg, snap)| {
            let regs = Gpr::ALL
                .iter()
                .zip(snap.iter())
                .map(|(g, v)| (g.name().to_string(), *v))
                .collect();
            (*site, dreg.name().to_string(), regs)
        })
        .collect();
    FollowReport {
        outcome,
        transfers,
        steps,
        data_reads: m.data_reads,
        sym_store_count: m.sym_store_count,
        vms,
        return_domain,
        xmm0_domain,
        output_stores,
        dispatch_edges,
        trace,
        dispatch_log,
        trace_regs,
        stack_log: m.stack_log,
        widen_defs: m
            .widen_defs
            .iter()
            .map(|(n, e)| (n.clone(), deep_refold(e)))
            .collect(),
        push_exprs: m.push_exprs,
    }
}

/// Run the follower purely to read out VMProtect's stack-relative handler-table
/// dispatch STATICALLY, returning the concrete (dispatch-site VA -> handler VAs)
/// edges it resolved. Seeds the wf engine's dispatch oracle with no detonation.
/// `collect_roles` is forced on (the dispatch log drives this).
#[must_use]
pub fn resolve_dispatch_oracle(
    pe: &PeImage<'_>,
    data: &[u8],
    entry_rva: u32,
    opts: &FollowOptions,
) -> std::collections::BTreeMap<u64, Vec<u64>> {
    let o = FollowOptions { collect_roles: true, ..opts.clone() };
    follow(pe, data, entry_rva, &o).dispatch_edges
}

/// Follower PREPASS for bootstrap recovery. Execute a VM entry's bootstrap
/// FAITHFULLY -- following the encrypted `push <enc> ; …decrypt… ; ret` computed
/// jumps that the static and semantic tracers cannot (they stop at the first
/// `ret` or mismodel the in-place decryption) -- and return the executed trace
/// from the entry up to and including the first register-indirect dispatch
/// (`jmp reg`), as a single-fragment [`crate::DirectJumpTrace`] the proven codec
/// recovery consumes directly. `None` if the run reaches no `jmp reg`.
/// The follower prepass result: the faithful bootstrap trace to the first
/// register-indirect dispatch, and the concrete GPR snapshot at every dispatch
/// the run reached (for the codec recovery's initial state + verification).
pub struct FollowerBootstrap {
    pub trace: crate::DirectJumpTrace,
    pub dispatch_log: Vec<(u32, String, Vec<(String, Option<u64>)>)>,
    /// The FULL executed instruction list (not truncated at the first dispatch)
    /// and the GPR file before each, so the codec recovery can read the exact
    /// per-decode state across every dispatch pass.
    pub full_trace: Vec<crate::DecodedInstruction>,
    pub trace_regs: Vec<Vec<(String, Option<u64>)>>,
    /// The operand-stack-pointer (VSP) register the follower classified by
    /// execution (e.g. "rbp"), when the static native-frame analysis cannot.
    pub vsp: Option<String>,
    /// Per dispatch: rendered symbolic VM operand-stack top cells (the pushed
    /// value is the handler's semantic).
    pub stack_log: Vec<(u32, Vec<String>)>,
    /// SSA definitions `(t{N}, deep-refolded expr)` for values abstracted at the
    /// widen ceiling -- the devirted body backing any `push t{N}`. Render with
    /// [`render_native_cse`]; a consumer with the SMT gate may simplify first.
    pub widen_defs: Vec<(String, NativeExpr)>,
    /// Per dispatch `(rva, pushed expr)` -- the VM program for the C emitter.
    pub push_exprs: Vec<(u32, NativeExpr)>,
}

#[must_use]
pub fn follower_bootstrap_trace(
    pe: &PeImage<'_>,
    data: &[u8],
    entry_rva: u32,
    max_steps: usize,
) -> Option<FollowerBootstrap> {
    let opts = FollowOptions {
        collect_roles: true,
        record_trace: true,
        max_steps,
        ..FollowOptions::default()
    };
    let report = follow(pe, data, entry_rva, &opts);
    let end = report.trace.iter().position(|d| {
        matches!(
            d.instruction.flow_control(),
            FlowControl::IndirectBranch | FlowControl::IndirectCall
        ) && d.instruction.op0_kind() == OpKind::Register
    })?;
    let instructions: Vec<crate::DecodedInstruction> = report.trace[..=end].to_vec();
    let start = instructions.first()?.rva;
    let at = instructions.last()?.rva;
    let trace = crate::DirectJumpTrace {
        entry: Rva(entry_rva),
        fragments: vec![crate::DirectJumpFragment {
            start,
            end: at,
            instructions,
            next_fragment: None,
        }],
        stop: crate::DirectJumpTraceStop {
            kind: crate::DirectJumpTraceStopKind::IndirectBranch,
            at,
            direct_target: None,
            fallthrough: None,
            detail: Some("follower-bootstrap".to_owned()),
        },
        decoded_instructions: report.steps,
        conditional_continuations: Vec::new(),
    };
    let vsp = report.vms.first().and_then(|v| v.vsp.clone());
    Some(FollowerBootstrap {
        trace,
        dispatch_log: report.dispatch_log,
        full_trace: report.trace,
        trace_regs: report.trace_regs,
        vsp,
        stack_log: report.stack_log,
        widen_defs: report.widen_defs,
        push_exprs: report.push_exprs,
    })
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

/// True when the follow stopped at the function's own return -- either a clean
/// return to `caller_ret`, or a computed-ret whose target depends on the caller
/// (which IS a normal return; the target being the caller is not a failure).
fn is_function_return(outcome: &FollowOutcome) -> bool {
    match outcome {
        FollowOutcome::Returned => true,
        FollowOutcome::ContextDependent { what, .. } => what.contains("computed-ret"),
        _ => false,
    }
}

/// The expression text of a domain, for inlining into a reconstructed store.
fn domain_expr(d: &OutputDomain) -> String {
    match d {
        OutputDomain::Constant(v) => format!("{v:#x}"),
        OutputDomain::Boolean => "0 /*{0,1}*/".to_owned(),
        OutputDomain::Symbolic(s) => s.clone(),
        OutputDomain::DidNotReturn => "?".to_owned(),
    }
}

/// Recover a function's output from a stop at its return: the struct-return
/// stores through the pointer arg (`output_stores`) if any, else the scalar FP
/// result in `xmm0`, else the integer result in `rax`. A still-`xmm<n>_in` /
/// `rax_in` domain is the untouched input = not a real output.
fn recover_output_domain(rep: &FollowReport) -> OutputDomain {
    if !rep.output_stores.is_empty() {
        let body: Vec<String> = rep
            .output_stores
            .iter()
            .map(|(addr, bits, d)| format!("*(u{bits} *)({addr}) = {};", domain_expr(d)))
            .collect();
        return OutputDomain::Symbolic(body.join(" "));
    }
    // Not a real output: an untouched input (`*_in`), or a value the follow
    // abstracted to a widening leaf (`__widened_N`) because the VM's VIP/dispatch
    // expression blew past the widen limit -- reporting that as the body would be
    // faking a recovery.
    let untouched =
        |d: &OutputDomain| matches!(d, OutputDomain::Symbolic(s) if s.ends_with("_in") || s.contains("__widened"));
    if let Some(d) = &rep.xmm0_domain
        && !untouched(d)
        && !matches!(d, OutputDomain::DidNotReturn)
    {
        return d.clone();
    }
    match &rep.return_domain {
        Some(d) if !untouched(d) => d.clone(),
        _ => OutputDomain::DidNotReturn,
    }
}

/// Devirts a function from `fn_rva` to its return and summarizes its output: the
/// struct-return stores, the FP result (`xmm0`), or the integer result (`rax`).
/// Bottom-up: summarize callees before callers. Honest about functions that do
/// not cleanly return within budget (`DidNotReturn`).
#[must_use]
pub fn summarize_function(pe: &PeImage<'_>, data: &[u8], fn_rva: u32, opts: &FollowOptions) -> FunctionSummary {
    let rep = follow(pe, data, fn_rva, opts);
    summarize_report(fn_rva, &rep)
}

/// Derive a [`FunctionSummary`] from a follow report the caller already has,
/// avoiding a second symbolic run when roles and body are both wanted for the
/// same `fn_rva`. Identical result to [`summarize_function`] for that report.
#[must_use]
pub fn summarize_report(fn_rva: u32, rep: &FollowReport) -> FunctionSummary {
    let returned = is_function_return(&rep.outcome);
    let domain = if returned { recover_output_domain(rep) } else { OutputDomain::DidNotReturn };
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
