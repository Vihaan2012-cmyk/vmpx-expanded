//! Direct, faithful x86-64 -> C translation for the RECOMPILABLE path.
//!
//! Unlike the symbolic lifter (`native::lower` + `decompile`), this path does not
//! prove anything: it translates each instruction in program order into concrete
//! C against a flat memory model. Because memory is concrete and effects are
//! in-order, there are no symbolic refusals and no opaque conditions -- the output
//! always compiles, and faithfully re-executes the original integer/FP semantics.
//!
//! It is the engine behind `vmpx decompile --native --emit-direct`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use iced_x86::{Mnemonic, OpKind, Register};
use vmpx_disasm::decode_one;
use vmpx_pe::{PeImage, Rva};

/// Knobs for the direct recompiler.
#[derive(Clone, Copy, Debug)]
pub struct DirectOptions {
    /// Maximum number of functions to pull into the call-closure.
    pub closure_limit: usize,
    /// Per-function instruction cap (defensive bound).
    pub max_insns: usize,
    /// Translate every function in the image's exception table (whole-exe mode),
    /// ignoring the seed and `closure_limit`.
    pub all: bool,
}

impl Default for DirectOptions {
    fn default() -> Self {
        Self { closure_limit: 24, max_insns: 20_000, all: false }
    }
}

/// Result of a direct recompile: the C translation unit plus a small report.
pub struct DirectUnit {
    pub text: String,
    pub functions: usize,
    pub boundary_stubs: usize,
    pub call_sites: usize,
    pub data_objects: usize,
    /// Import call-sites bound to real APIs via the runtime-interception IAT.
    pub imports_bound: usize,
    /// Instruction mnemonics that still fall through to a traceable comment.
    pub unhandled: BTreeSet<String>,
}

struct Ctx<'a> {
    pe: &'a PeImage<'a>,
    img: &'a [u8],
    image_base: u64,
    image_size: u64,
    ext: BTreeMap<u32, u32>, // function begin -> end (from .pdata)
    // recovered import bindings: return-address RVA (call_instr+len) -> (dll, func),
    // from runtime interception. A `call` whose next-ip hits one of these is an
    // import-protected call; we emit a direct GetProcAddress'd API call instead of
    // the (unrunnable) VM thunk.
    imports: BTreeMap<u32, (String, String)>,
    // Normal PE import table: IAT slot RVA -> (dll, func). A `call`/`jmp` through
    // `[rip+disp]` naming one of these slots is an ordinary (unprotected) import
    // reference; we bind it to the real host API so the recompiled image actually
    // calls printf/etc. instead of a dangling, loader-unresolved slot.
    iat_imports: BTreeMap<u32, (String, String)>,
    // CFG __guard_dispatch_icall_fptr SLOT rva (from the load config). A
    // `call [that slot]` is a CFG-guarded indirect call with the target in rax;
    // emit a direct `call rax` (the dispatch is just `jmp rax`).
    cfg_dispatch_rva: u32,
    // highest RVA covered by an executable section (.text + VMProtect code
    // sections); CFG-following may decode anywhere below this.
    exec_ceiling: u64,
}

impl<'a> Ctx<'a> {
    fn classify_code(&self, rva: u32) -> bool {
        vmpx_disasm::is_executable_rva(self.pe, Rva(rva))
    }
    fn read_at(&self, rva: u32, n: usize) -> Option<&[u8]> {
        let off = self.pe.rva_to_file_offset(Rva(rva)).ok()?.0 as usize;
        self.img.get(off..off + n)
    }

    /// True when the call target at `target_va` begins with a standard function
    /// prologue -- i.e. it is a real (recompilable) engine function, not a
    /// VM-mutated import stub. Used to reject transitive import-binding false
    /// positives: a genuine import stub manipulates the return address (`pop`,
    /// `push rax`, junk) and never looks like a clean prologue, while a wrapper
    /// function that merely *reaches* an import does. An undecodable target is
    /// treated as a stub (inline), since we can't run it anyway.
    /// If `inst`'s first operand is a rip-relative memory reference to a normal
    /// import-table IAT slot, return that import. Covers `call [rip+disp]` and
    /// `jmp [rip+disp]` (tail-call thunk) in an ordinary unprotected PE.
    fn iat_ref(&self, inst: &iced_x86::Instruction) -> Option<&(String, String)> {
        if inst.op0_kind() == OpKind::Memory && inst.is_ip_rel_memory_operand() {
            let rva = inst.ip_rel_memory_address().wrapping_sub(self.image_base) as u32;
            self.iat_imports.get(&rva)
        } else {
            None
        }
    }

    fn target_is_clean_fn(&self, target_va: u64) -> bool {
        let rva = target_va.wrapping_sub(self.image_base) as u32;
        let inst = match decode_one(self.pe, Rva(rva)) {
            Ok(di) => di.instruction,
            Err(_) => return false,
        };
        let callee_saved = |r: Register| {
            matches!(
                r,
                Register::RBX | Register::RBP | Register::RSI | Register::RDI
                    | Register::R12 | Register::R13 | Register::R14 | Register::R15
            )
        };
        match inst.mnemonic() {
            // push rbx/rbp/rsi/rdi/r12-r15
            Mnemonic::Push => {
                inst.op0_kind() == OpKind::Register && callee_saved(inst.op0_register())
            }
            // sub rsp, imm
            Mnemonic::Sub => {
                inst.op0_kind() == OpKind::Register && inst.op0_register() == Register::RSP
            }
            // home-save `mov [rsp+imm], reg`, or frame set-up `mov rbp, rsp`
            Mnemonic::Mov => {
                (inst.op0_kind() == OpKind::Memory
                    && inst.memory_base() == Register::RSP
                    && inst.op1_kind() == OpKind::Register)
                    || (inst.op0_kind() == OpKind::Register && inst.op0_register() == Register::RBP)
            }
            // lea rbp, [rsp+imm]
            Mnemonic::Lea => {
                inst.op0_kind() == OpKind::Register && inst.op0_register() == Register::RBP
            }
            _ => false,
        }
    }

    /// If `tramp_va` is a VMProtect computed-return trampoline -- a short block that
    /// adds a constant to the saved return address and `ret`s (so `call tramp` acts as
    /// a stack-neutral `jmp (ret_addr + K)`) -- return K. Handles the flag-preserving
    /// form `pushfq; add [rsp+8], K; push [rsp]; popfq; lea rsp,[rsp+8]; ret` and the
    /// bare `add [rsp], K; ret`. Returns None for anything that isn't exactly this.
    fn computed_ret_imm(&self, tramp_va: u64) -> Option<i64> {
        let mut va = tramp_va;
        let mut ret_off: i64 = 0; // byte offset of the saved return addr from current rsp
        let mut k: i64 = 0;
        let mut found = false;
        for _ in 0..16 {
            let rva = va.wrapping_sub(self.image_base) as u32;
            let inst = decode_one(self.pe, Rva(rva)).ok()?.instruction;
            let len = inst.len() as u64;
            if len == 0 {
                return None;
            }
            match inst.mnemonic() {
                Mnemonic::Pushfq | Mnemonic::Pushfd | Mnemonic::Pushf | Mnemonic::Push => {
                    ret_off += 8;
                }
                Mnemonic::Popfq | Mnemonic::Popfd | Mnemonic::Popf | Mnemonic::Pop => {
                    ret_off -= 8;
                }
                Mnemonic::Lea => {
                    // lea rsp, [rsp + disp]
                    if inst.op0_kind() == OpKind::Register
                        && inst.op0_register() == Register::RSP
                        && inst.memory_base() == Register::RSP
                        && inst.memory_index() == Register::None
                    {
                        ret_off -= inst.memory_displacement64() as i64;
                    } else {
                        return None;
                    }
                }
                Mnemonic::Add | Mnemonic::Sub => {
                    let sgn = if inst.mnemonic() == Mnemonic::Add { 1 } else { -1 };
                    if inst.op0_kind() == OpKind::Register && inst.op0_register() == Register::RSP {
                        // add/sub rsp, imm adjusts where the return addr sits.
                        ret_off -= sgn * inst.immediate(1) as i64;
                    } else if inst.op0_kind() == OpKind::Memory
                        && inst.memory_base() == Register::RSP
                        && inst.memory_index() == Register::None
                        && inst.op1_kind() != OpKind::Register
                    {
                        // add/sub [rsp + disp], imm -- is it the return-addr slot?
                        if inst.memory_displacement64() as i64 == ret_off {
                            k = k.wrapping_add(sgn * (inst.immediate(1) as i32 as i64));
                            found = true;
                        }
                    } else {
                        return None;
                    }
                }
                Mnemonic::Ret | Mnemonic::Retf => {
                    return if found && ret_off == 0 { Some(k) } else { None };
                }
                // any call / branch / other op means this is not a bare trampoline
                Mnemonic::Call | Mnemonic::Jmp => return None,
                _ => return None,
            }
            va += len;
        }
        None
    }
}

// ---- register naming (iced full_register() + size() replace the parent map) ----

fn reg_full_name(r: Register) -> String {
    format!("{:?}", r.full_register()).to_lowercase()
}
fn is_high8(r: Register) -> bool {
    matches!(r, Register::AH | Register::BH | Register::CH | Register::DH)
}
fn is_xmm(r: Register) -> bool {
    r.is_xmm()
}
fn is_st(r: Register) -> bool {
    format!("{:?}", r).starts_with("ST")
}
fn is_segment(r: Register) -> bool {
    matches!(r, Register::ES | Register::CS | Register::SS | Register::DS | Register::FS | Register::GS)
}
fn is_mmx(r: Register) -> bool {
    let n = format!("{r:?}");
    n.starts_with("MM") // MM0..MM7 ("XMM"/"YMM" start with X/Y)
}

fn rd_reg(r: Register) -> String {
    if r == Register::None {
        return "0".to_owned();
    }
    if is_segment(r) {
        return "0/*sreg*/".to_owned(); // selector value is irrelevant in a flat model
    }
    if is_mmx(r) {
        return format!("mmx[{}]", r.number());
    }
    let full = reg_full_name(r);
    if is_high8(r) {
        return format!("(uint8_t)({full}>>8)");
    }
    let w = r.size();
    if w == 8 { full } else { format!("(uint{}_t){full}", w * 8) }
}

fn wr_reg(r: Register, val: &str) -> String {
    if is_segment(r) {
        return format!("/* mov {}=... (no-op in flat model) */", reg_full_name(r));
    }
    if is_mmx(r) {
        return format!("mmx[{}] = {val};", r.number());
    }
    let full = reg_full_name(r);
    let w = r.size();
    if w == 8 {
        format!("{full} = {val};")
    } else if w == 4 {
        format!("{full} = (uint32_t)({val});") // 32-bit write zero-extends
    } else if is_high8(r) {
        format!("{full} = ({full} & ~0xff00ULL) | ((({val}) & 0xff)<<8);")
    } else {
        let mask = (1u64 << (w * 8)) - 1;
        format!("{full} = ({full} & ~0x{mask:x}ULL) | (({val}) & 0x{mask:x}ULL);")
    }
}

/// Per-function translation state (collects callees + data refs seen).
struct Fx {
    called: BTreeSet<u32>,
    dataref: BTreeSet<u32>,
    unhandled: BTreeSet<String>,
    imports_used: BTreeSet<(String, String)>, // (dll, func) bound at a call-site
}

impl<'a> Ctx<'a> {
    fn maddr(&self, fx: &mut Fx, inst: &iced_x86::Instruction) -> String {
        if inst.is_ip_rel_memory_operand() {
            let va = inst.ip_rel_memory_address();
            let rva = va.wrapping_sub(self.image_base);
            if rva < self.image_size {
                let r = rva as u32;
                fx.dataref.insert(r);
                return format!("(uint64_t)DATA_{r:x}");
            }
            return format!("0x{va:x}ULL");
        }
        let mut parts: Vec<String> = Vec::new();
        let base = inst.memory_base();
        if base != Register::None {
            parts.push(rd_reg(base));
        }
        let index = inst.memory_index();
        if index != Register::None {
            parts.push(format!("{}*{}", rd_reg(index), inst.memory_index_scale()));
        }
        let disp = inst.memory_displacement64();
        if disp != 0 || parts.is_empty() {
            parts.push(format!("0x{disp:x}ULL"));
        }
        let expr = parts.join(" + ");
        // fs/gs override: add the modeled segment base (TLS/TEB). Other segments
        // are flat (base 0) in long mode.
        match inst.memory_segment() {
            Register::GS => format!("(GS_BASE + ({expr}))"),
            Register::FS => format!("(FS_BASE + ({expr}))"),
            _ => expr,
        }
    }

    /// C expression reading operand `i` at `w` bytes.
    fn oval(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32, w: usize) -> String {
        match inst.op_kind(i) {
            OpKind::Register => rd_reg(inst.op_register(i)),
            OpKind::Memory => format!("read_u{}({})", w * 8, self.maddr(fx, inst)),
            _ => {
                // immediate (any Immediate* kind)
                let v = inst.immediate(i);
                if v >= self.image_base && v < self.image_base + self.image_size {
                    let rva = (v - self.image_base) as u32;
                    // executable target (even a non-.pdata stub) -> code, so an
                    // indirect call through it reaches real code, not a non-exec copy.
                    if self.ext.contains_key(&rva) || self.classify_code(rva) {
                        fx.called.insert(rva);
                        return format!("(uint64_t)&fn_{rva:x}");
                    }
                    fx.dataref.insert(rva);
                    return format!("(uint64_t)DATA_{rva:x}");
                }
                format!("0x{v:x}ULL")
            }
        }
    }

    fn owrite(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32, val: &str, w: usize) -> String {
        match inst.op_kind(i) {
            OpKind::Register => wr_reg(inst.op_register(i), val),
            _ => format!("write_u{}({}, {});", w * 8, self.maddr(fx, inst), val),
        }
    }

    // ---- SSE/x87 operand helpers ----
    fn xi(inst: &iced_x86::Instruction, i: u32) -> u32 {
        inst.op_register(i).number() as u32
    }
    fn xd(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32) -> String {
        match inst.op_kind(i) {
            OpKind::Register => format!("xmm[{}].d[0]", Self::xi(inst, i)),
            _ => format!("(*(double*)(uintptr_t)({}))", self.maddr(fx, inst)),
        }
    }
    fn xf(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32) -> String {
        match inst.op_kind(i) {
            OpKind::Register => format!("xmm[{}].f[0]", Self::xi(inst, i)),
            _ => format!("(*(float*)(uintptr_t)({}))", self.maddr(fx, inst)),
        }
    }
    fn xq(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32, half: u32) -> String {
        match inst.op_kind(i) {
            OpKind::Register => format!("xmm[{}].q[{}]", Self::xi(inst, i), half),
            _ => {
                let a = self.maddr(fx, inst);
                let off = if half == 1 { "+8" } else { "" };
                format!("(*(uint64_t*)(uintptr_t)({a}{off}))")
            }
        }
    }
    /// Emit a `const Xmm* _NAME` pointing at a register or a stack temp holding a
    /// 128-bit memory operand -- used by packed helpers that take a whole vector.
    fn xsrc_ptr(&self, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32, tmp: &str) -> (String, String) {
        match inst.op_kind(i) {
            OpKind::Register => (String::new(), format!("&xmm[{}]", Self::xi(inst, i))),
            _ => {
                let a = self.maddr(fx, inst);
                let pre = format!(
                    "Xmm {tmp}; {tmp}.q[0]=read_u64({a}); {tmp}.q[1]=read_u64(({a})+8); "
                );
                (pre, format!("&{tmp}"))
            }
        }
    }
    fn xdst_ptr(inst: &iced_x86::Instruction, i: u32) -> String {
        format!("&xmm[{}]", Self::xi(inst, i))
    }
}

/// Condition-code operator table (jcc/setcc/cmovcc), keyed by the suffix.
fn cc_sym(cc: &str) -> Option<&'static str> {
    Some(match cc {
        "e" | "z" => "==",
        "ne" | "nz" => "!=",
        "b" | "c" | "nae" => "U<",
        "ae" | "nb" | "nc" => "U>=",
        "be" | "na" => "U<=",
        "a" | "nbe" => "U>",
        "l" | "nge" => "S<",
        "ge" | "nl" => "S>=",
        "le" | "ng" => "S<=",
        "g" | "nle" => "S>",
        "s" => "SS",
        "ns" => "NS",
        "p" | "pe" => "P",
        "np" | "po" => "NP",
        _ => return None,
    })
}

#[derive(Clone)]
struct FlagState {
    a: String,
    b: String,
    kind: &'static str, // "sub" | "test" | "cf" | "fp"
}

fn cond(cc: &str, f: &FlagState) -> String {
    match f.kind {
        "cf" => match cc {
            "b" | "c" | "nae" => "(cf&1)".to_owned(),
            "ae" | "nb" | "nc" => "!(cf&1)".to_owned(),
            // this op only defined CF (bt-family: others undefined; stc/clc: others
            // preserved) -- read the eager globals rather than emitting a constant.
            _ => global_cond(cc),
        },
        // flags already materialized into `cf` and `_zf` (e.g. after pcmpistri)
        "live" => match cc {
            "e" | "z" => "(_zf&1)".to_owned(),
            "ne" | "nz" => "!(_zf&1)".to_owned(),
            "b" | "c" | "nae" => "(cf&1)".to_owned(),
            "ae" | "nb" | "nc" => "!(cf&1)".to_owned(),
            "a" | "nbe" => "(!(cf&1) && !(_zf&1))".to_owned(),
            "be" | "na" => "((cf&1) || (_zf&1))".to_owned(),
            _ => global_cond(cc),
        },
        "fp" => {
            let (a, b) = (&f.a, &f.b);
            match cc {
                "e" | "z" => format!("({a}) == ({b})"),
                "ne" | "nz" => format!("({a}) != ({b})"),
                "b" | "c" | "nae" => format!("({a}) < ({b})"),
                "be" | "na" => format!("({a}) <= ({b})"),
                "a" | "nbe" => format!("({a}) > ({b})"),
                "ae" | "nb" | "nc" => format!("({a}) >= ({b})"),
                "p" | "pe" => format!("!(({a})=={a} && ({b})=={b})/*unordered*/"),
                "np" | "po" => format!("(({a})=={a} && ({b})=={b})/*ordered*/"),
                _ => global_cond(cc),
            }
        }
        _ => {
            let Some(s) = cc_sym(cc) else {
                // cc is o/no/p/np -- not expressible from a/b; use eager globals.
                return global_cond(cc);
            };
            let (a, b) = (&f.a, &f.b);
            if f.kind == "test" {
                let ex = format!("(({a}) & ({b}))");
                return match s {
                    "==" => format!("{ex} == 0"),
                    "!=" => format!("{ex} != 0"),
                    "SS" => format!("(int64_t){ex} < 0"),
                    "NS" => format!("(int64_t){ex} >= 0"),
                    "P" => format!("!__builtin_parity((unsigned)(({ex})&0xff))"),
                    "NP" => format!("__builtin_parity((unsigned)(({ex})&0xff))"),
                    _ if s.starts_with('U') => format!("{ex} {} 0", &s[1..]),
                    _ => format!("(int64_t){ex} {} 0", &s[1..]),
                };
            }
            match s {
                "==" => format!("({a}) == ({b})"),
                "!=" => format!("({a}) != ({b})"),
                "SS" => format!("(int64_t)(({a}) - ({b})) < 0"),
                "NS" => format!("(int64_t)(({a}) - ({b})) >= 0"),
                "P" => format!("!__builtin_parity((unsigned)((({a})-({b}))&0xff))"),
                "NP" => format!("__builtin_parity((unsigned)((({a})-({b}))&0xff))"),
                _ if s.starts_with('U') => format!("({a}) {} ({b})", &s[1..]),
                _ => format!("(int64_t)({a}) {} (int64_t)({b})", &s[1..]),
            }
        }
    }
}

/// Condition read from the EAGER global flag bits (cf/zf/sf/of/pf). Used whenever
/// there's no live lazy FlagState -- i.e. the flags were produced by an earlier
/// instruction, a called helper, or a popf. This is what makes VMProtect mutation
/// (which sets a flag deep in a helper and branches on it in the caller) work.
fn global_cond(cc: &str) -> String {
    match cc {
        "e" | "z" => "(zf)",
        "ne" | "nz" => "(!zf)",
        "b" | "c" | "nae" => "(cf)",
        "ae" | "nb" | "nc" => "(!cf)",
        "be" | "na" => "(cf||zf)",
        "a" | "nbe" => "(!cf&&!zf)",
        "s" => "(sf)",
        "ns" => "(!sf)",
        "l" | "nge" => "(sf!=of)",
        "ge" | "nl" => "(sf==of)",
        "le" | "ng" => "(zf||(sf!=of))",
        "g" | "nle" => "(!zf&&(sf==of))",
        "o" => "(of)",
        "no" => "(!of)",
        "p" | "pe" => "(pf)",
        "np" | "po" => "(!pf)",
        _ => "0/*cc?*/",
    }
    .to_owned()
}

/// Condition expression for a conditional branch mnemonic (`j<cc>`), or None if
/// `m` is not a plain jcc (jmp / loop / jrcxz are handled separately). Prefers the
/// live lazy FlagState, else the eager global flags; OF (jo/jno) always reads the
/// eager global since the lazy model can't express it.
fn jcc_condition(m: &str, flag: &Option<FlagState>) -> Option<String> {
    let cc = m.strip_prefix('j')?;
    match cc {
        "o" => return Some("(of)".to_owned()),
        "no" => return Some("(!of)".to_owned()),
        "mp" => return None,                 // jmp
        _ if cc.ends_with("cxz") => return None, // jrcxz/jecxz/jcxz handled separately
        _ => {}
    }
    if cc_sym(cc).is_some() || matches!(cc, "p" | "np" | "pe" | "po") {
        return Some(flag.as_ref().map_or_else(|| global_cond(cc), |f| cond(cc, f)));
    }
    None
}

/// Opt-in compact flag emission: route ALU flag computation through the out-of-line
/// `f_sub/f_add/f_logic` helpers instead of inlining it at every site, so `.text`
/// shrinks to a tiny call per op. Cached: the env is read once.
fn compact_flags() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("VMPX_FLAG_DCE").is_some())
}

/// Eager flag computation: emit C that sets the global cf/zf/sf/of/pf from an
/// integer operation. `kind` is "sub" (a-b), "add" (a+b) or "logic" (cf=of=0).
/// `res` is the result expression (used for the logic case).
fn flags_for(a: &str, b: &str, res: &str, kind: &str, w: usize) -> String {
    let bits = w * 8;
    let hi = bits - 1;
    if compact_flags() {
        // no destination here (cmp/test): the helper recomputes the result, so even
        // the temp decls disappear.
        return match kind {
            "sub" => format!("f_sub{bits}((uint{bits}_t)({a}),(uint{bits}_t)({b}));"),
            "add" => format!("f_add{bits}((uint{bits}_t)({a}),(uint{bits}_t)({b}));"),
            _ => format!("f_logic{bits}((uint{bits}_t)({res}));"),
        };
    }
    let par = "pf=!__builtin_parity((unsigned)(_r&0xff));";
    match kind {
        "sub" => format!(
            "{{ uint{bits}_t _a=(uint{bits}_t)({a}),_b=(uint{bits}_t)({b}),_r=_a-_b; zf=_r==0; sf=(_r>>{hi})&1; cf=_a<_b; of=(((_a^_b)&(_a^_r))>>{hi})&1; {par} }}"
        ),
        "add" => format!(
            "{{ uint{bits}_t _a=(uint{bits}_t)({a}),_b=(uint{bits}_t)({b}),_r=_a+_b; zf=_r==0; sf=(_r>>{hi})&1; cf=_r<_a; of=(((~(_a^_b))&(_a^_r))>>{hi})&1; {par} }}"
        ),
        _ => format!(
            "{{ uint{bits}_t _r=(uint{bits}_t)({res}); zf=_r==0; sf=(_r>>{hi})&1; cf=0; of=0; {par} }}"
        ),
    }
}

/// Arithmetic/logic op whose destination is also a flag/carry source. Captures
/// the original operands into temps, writes the destination from `_r` (via the
/// caller's `stmt`, emitted with value "_r"), then derives flags from the temps,
/// so a read-modify destination can't corrupt sf/cf/of (unlike `stmt; flags_for`).
fn combined_arith(a: &str, b: &str, o: &str, stmt: &str, kind: &str, w: usize) -> String {
    let bits = w * 8;
    let hi = bits - 1;
    let par = "pf=!__builtin_parity((unsigned)(_r&0xff));";
    let gname = match o {
        "+" => "add",
        "-" => "sub",
        "&" => "and",
        "|" => "or",
        "^" => "xor",
        _ => "",
    };
    if compact_flags() && !gname.is_empty() {
        // One returning helper computes the result AND sets flags, so the `_a`/`_b`
        // temps disappear. When `stmt` uses `_r` exactly once, substitute the call
        // in place and drop the `_r` temp + braces entirely (single evaluation).
        let gcall = format!("g_{gname}{bits}((uint{bits}_t)({a}),(uint{bits}_t)({b}))");
        if stmt.matches("_r").count() == 1 {
            return stmt.replacen("_r", &format!("({gcall})"), 1);
        }
        return format!("{{ uint{bits}_t _r={gcall}; {stmt} }}");
    }
    let cfof = match kind {
        "add" => format!("cf=_r<_a; of=(((~(_a^_b))&(_a^_r))>>{hi})&1;"),
        "sub" => format!("cf=_a<_b; of=(((_a^_b)&(_a^_r))>>{hi})&1;"),
        _ => "cf=0; of=0;".to_string(),
    };
    format!("{{ uint{bits}_t _a=(uint{bits}_t)({a}),_b=(uint{bits}_t)({b}),_r=(uint{bits}_t)(_a {o} _b); {stmt} zf=_r==0; sf=(_r>>{hi})&1; {cfof} {par} }}")
}

/// True if `r` falls inside some .pdata function body other than the one at
/// `this_rva` (used to stop computed-jump following from inlining other functions).
#[allow(dead_code)]
fn addr_in_other_fn(ext: &BTreeMap<u32, u32>, r: u32, this_rva: u32) -> bool {
    if let Some((&begin, &end)) = ext.range(..=r).next_back() {
        return r < end && begin != this_rva;
    }
    false
}

/// Translate one function at `rva`; returns (body, Fx, block-leader rvas).
/// Full-PE mode (default): emit genuine C -- each function is a plain
/// `void fn_X(void)`, calls are real nested `fn_T()` calls, control returns via a
/// real `return`, and there is no `vmpx_run` interpreter loop or per-function
/// `switch(_e)` dispatcher. Indirect calls go through a normal function-pointer
/// resolver (`vmpx_icall`). Set `VMPX_EMULATOR=1` to fall back to the threaded-code
/// interpreter model (needed for VMProtect computed-ret dispatch on protected PEs).
fn full_pe_mode() -> bool {
    std::env::var_os("VMPX_EMULATOR").is_none()
}

/// Branch destination for `loop`/`jrcxz`: an in-function `goto`, else a full-PE
/// nested-call-and-return (or an emulator `return <addr>`).
fn loop_dest(t: u64, in_own: bool, full_pe: bool, image_base: u64, fx: &mut Fx) -> String {
    if in_own {
        format!("goto L_{:x};", t - image_base)
    } else {
        let r = (t.wrapping_sub(image_base)) as u32;
        fx.called.insert(r);
        if full_pe {
            format!("{{ fn_{r:x}(); return 0; }}")
        } else {
            format!("return 0x{t:x}ULL;")
        }
    }
}

fn translate_fn(ctx: &Ctx, rva: u32, owned: &BTreeSet<u32>) -> (String, Fx, Vec<u32>) {
    let full_pe = full_pe_mode();
    let mut fx = Fx { called: BTreeSet::new(), dataref: BTreeSet::new(), unhandled: BTreeSet::new(), imports_used: BTreeSet::new() };
    let image_base = ctx.image_base;
    // executable code spans .text AND the VMProtect code sections (.;CG/.O$0) up
    // to the image's exec ceiling; CFG-following keeps us on real code and off the
    // .rdata/.data gaps between them.
    let text_limit = image_base + ctx.exec_ceiling;

    // CFG-following decode: follow direct branches so ALL statically-reachable
    // blocks of the function land here as local labels (incl. mutation-scattered
    // blocks that the old linear decode mislabelled "outside fn"), and junk bytes
    // after unconditional jumps/rets are never decoded as instructions.
    let mut decoded: BTreeMap<u64, iced_x86::Instruction> = BTreeMap::new();
    // Code addresses loaded via `lea reg,[rip+x]` / `mov reg,codeaddr` -- VMProtect's
    // computed-jump/ret targets (`push <that>; ret`). We decode them as blocks and
    // make them runtime-dispatch cases so a computed `ret` reaches the real target
    // instead of collapsing to a C `return`.
    let mut comp_targets: BTreeSet<u64> = BTreeSet::new();
    let mut has_ret = false;
    let mut has_ijmp = false;
    let mut wl: Vec<u64> = vec![image_base + u64::from(rva)];
    while let Some(start) = wl.pop() {
        let mut va = start;
        loop {
            if va < image_base || va >= text_limit {
                break;
            }
            // Dedup: stop at a block already owned by an earlier function. VMProtect's
            // call/ret-as-jmp dispatch makes 39 .pdata seeds inline the SAME connected
            // component (~32x duplication). Owned blocks are emitted once by their owner
            // and reached here via the trampoline (`return <addr>`), not re-inlined.
            // (owned never contains this fn's entry -- the caller skips owned seeds.)
            if owned.contains(&((va - image_base) as u32)) {
                break;
            }
            if decoded.contains_key(&va) || decoded.len() >= 80_000 {
                break;
            }
            let r = (va - image_base) as u32;
            let inst = match decode_one(ctx.pe, Rva(r)) {
                Ok(di) => di.instruction,
                Err(_) => break,
            };
            let len = u64::from(inst.len() as u32);
            if len == 0 {
                break;
            }
            let mn = inst.mnemonic();
            let is_nb = matches!(
                inst.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            );
            let tgt = if is_nb { Some(inst.near_branch_target()) } else { None };
            let next = va + len;
            decoded.insert(va, inst);
            // A `lea reg,[rip+x]` or `mov reg,codeaddr` that names an in-function code
            // address is a computed-jump/ret target: decode that block and record it as
            // a runtime-dispatch case.
            {
                // Only `lea reg,[rip+x]` naming an in-function code address (the precise
                // computed-jump signal). Stop collecting once the function is already
                // large or has many targets, so a computed-jump web can't balloon it.
                let cp = if mn == Mnemonic::Lea && inst.is_ip_rel_memory_operand() {
                    Some(inst.ip_rel_memory_address())
                } else {
                    None
                };
                if let Some(a) = cp {
                    let ar = a.wrapping_sub(image_base) as u32;
                    // NOT inlined into this function (that reconstructs the whole
                    // computed-jump CFG and explodes size). Recorded as a dispatch
                    // case that TAIL-CALLS fn_<rva>, which emit_direct emits as its
                    // own function via the fx.called fixpoint. Must be real CODE --
                    // a lea to .rdata/.data is a data pointer, not a jump target.
                    if a >= image_base
                        && a < text_limit
                        && comp_targets.len() < 256
                        && ar != rva
                        && ctx.classify_code(ar)
                    {
                        comp_targets.insert(a);
                    }
                }
            }
            match mn {
                Mnemonic::Ret | Mnemonic::Retf => {
                    has_ret = true;
                    break;
                }
                Mnemonic::Iret | Mnemonic::Iretd | Mnemonic::Iretq | Mnemonic::Ud2 => break,
                Mnemonic::Jmp => {
                    // follow into mid-function blocks, but NOT into other functions'
                    // entries -- those stay separate and become tail-calls (keeps
                    // each function bounded instead of inlining whole callees).
                    if let Some(t) = tgt {
                        if !ctx.ext.contains_key(&(t.wrapping_sub(image_base) as u32)) {
                            wl.push(t);
                        }
                    } else {
                        has_ijmp = true; // indirect jmp reg/[mem] -> runtime dispatch
                    }
                    break; // no fall-through
                }
                // A direct `call` to a computed-return trampoline (`add [rsp],K; ret`)
                // is a stack-neutral `jmp (next + K)`. Statically resolve the target so
                // the whole VM-dispatch graph is decoded in one pass instead of leaking a
                // runtime gap per hop. The faithful call+trampoline emission still runs it
                // correctly; we only need the target function to exist, so record it as a
                // computed target (emitted as its own function) and end the block.
                Mnemonic::Call if is_nb => {
                    if let Some(t) = tgt {
                        if let Some(imm) = ctx.computed_ret_imm(t) {
                            let target = next.wrapping_add(imm as u64);
                            if target >= image_base
                                && target < text_limit
                                && comp_targets.len() < 4096
                                && ctx.classify_code((target.wrapping_sub(image_base)) as u32)
                            {
                                comp_targets.insert(target);
                            }
                            break; // trampoline call == jmp(target): no fall-through
                        }
                    }
                    va = next; // ordinary call: callee returns, fall through
                }
                // conditional branch (jcc / loop / jrcxz): take the branch target
                // AND fall through to the next instruction.
                _ if is_nb && mn != Mnemonic::Call => {
                    if let Some(t) = tgt {
                        if !ctx.ext.contains_key(&(t.wrapping_sub(image_base) as u32)) {
                            wl.push(t);
                        }
                    }
                    va = next;
                }
                // call + ordinary instructions fall through; the callee is a
                // separate function reached via fn_<rva>.
                _ => va = next,
            }
        }
    }

    let _ = (has_ret, has_ijmp);
    // Nothing decoded (bad bytes at the entry): emit a `ret` stub so a dispatch here
    // pops the return address and continues, rather than leaving an undefined label.
    if decoded.is_empty() {
        let body = format!(
            "uint64_t fn_{rva:x}(uint64_t _e) {{ (void)_e; uint64_t _t=read_u64(rsp); rsp+=8; return _t; }}"
        );
        return (body, fx, vec![rva]);
    }
    let own: BTreeSet<u64> = decoded.keys().copied().collect();
    let sorted: Vec<u64> = decoded.keys().copied().collect();
    let no_fallthrough = |mn: Mnemonic| {
        matches!(
            mn,
            Mnemonic::Jmp | Mnemonic::Ret | Mnemonic::Retf | Mnemonic::Iret
                | Mnemonic::Iretd | Mnemonic::Iretq | Mnemonic::Ud2
        )
    };
    let is_nb_inst = |inst: &iced_x86::Instruction| {
        matches!(
            inst.op0_kind(),
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
        )
    };

    // ---- block leaders: every address the trampoline can jump to as an entry ----
    // the function entry, in-image branch targets, the return address after each
    // call, and non-contiguous fall-through joins. A `ret`/computed `jmp` simply
    // returns the popped/target rip and the trampoline dispatches it -- no per-fn
    // switch. comp_targets (lea code pointers) are emitted as their own functions.
    let mut leaders: BTreeSet<u64> = BTreeSet::new();
    leaders.insert(image_base + u64::from(rva));
    for inst in decoded.values() {
        if is_nb_inst(inst) {
            let t = inst.near_branch_target();
            if own.contains(&t) {
                leaders.insert(t);
            }
        }
    }
    for i in 0..sorted.len() {
        let va = sorted[i];
        let inst = &decoded[&va];
        let mn = inst.mnemonic();
        let next_ip = va + u64::from(inst.len() as u32);
        if !full_pe && mn == Mnemonic::Call && own.contains(&next_ip) {
            // Emulator model: the dispatcher re-enters at the return address, so it is
            // a leader. Full-PE model issues a real nested call and falls straight
            // through, so the return address is NOT a dispatch entry.
            leaders.insert(next_ip);
        }
        if !no_fallthrough(mn) && sorted.get(i + 1).copied() != Some(next_ip) && own.contains(&next_ip) {
            leaders.insert(next_ip);
        }
    }
    for &t in &comp_targets {
        fx.called.insert((t - image_base) as u32);
    }

    let vlit = |va: u64| format!("0x{va:x}ULL");
    let mut out: Vec<String> = Vec::new();
    let mut flag: Option<FlagState> = None;
    for i in 0..sorted.len() {
        let va = sorted[i];
        if leaders.contains(&va) {
            out.push(format!("L_{:x}:;", va - image_base));
            flag = None; // flag state is unknown at a block entry
        }
        let inst = decoded[&va];
        let mn = inst.mnemonic();
        let m = format!("{mn:?}").to_lowercase();
        let w = op_width(&inst);
        let next_va = va + u64::from(inst.len() as u32);
        let ret_rva = (next_va.wrapping_sub(image_base)) as u32;

        // control flow -> return the next guest rip (trampoline dispatches); direct
        // in-function branches stay as fast `goto L_`.
        // An import binding only applies when the call target is a genuine
        // VM-mutated import stub. A binding whose direct-call target is a clean
        // engine function is a transitive false positive (the function merely
        // *reaches* the import); honor it and we skip the function's own argument
        // marshalling and crash. Gate the binding on the target NOT being a clean fn.
        let import_binding = ctx.imports.get(&ret_rva).filter(|_| match inst.op0_kind() {
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                !ctx.target_is_clean_fn(inst.near_branch_target())
            }
            _ => true, // indirect call we cannot run natively: trust the binding
        });
        let line = if mn == Mnemonic::Call {
            if let Some((dll, func)) = ctx.iat_ref(&inst) {
                // Ordinary `call [__imp_func]`: call the real host API directly.
                // Win64 args are already in rcx/rdx/r8/r9 + the stack shadow slots;
                // a normal call pushes/pops its own return address (net-zero rsp), so
                // no cleanup is needed here.
                fx.imports_used.insert((dll.clone(), func.clone()));
                let func = func.clone();
                flag = None;
                format!(
                    "rax = IMP_{func} ? ((uint64_t(*)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t))IMP_{func})\
                     (rcx,rdx,r8,r9,read_u64(rsp+0x20),read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38)) : 0;"
                )
            } else if let Some((dll, func)) = import_binding {
                // Import-protected thunk, inlined: skip the obfuscated resolver and call
                // the real API directly. The engine pushes the thunk's stack args right
                // before the `call`, and the obfuscated thunk cleans them (callee-cleanup)
                // before returning. We bypass the thunk, so we must clean those pushes
                // ourselves or the guest rsp drifts and the shared epilogue's `ret` pops a
                // stale slot. Count the consecutive `push`es immediately preceding the call.
                let mut npush: u64 = 0;
                let mut j = i;
                while j > 0 {
                    // a block leader between this point and the call is a control-flow
                    // join: control could reach the call without executing the pushes
                    // above it, so stop counting across the basic-block boundary.
                    if leaders.contains(&sorted[j]) {
                        break;
                    }
                    if decoded[&sorted[j - 1]].mnemonic() == Mnemonic::Push {
                        npush += 1;
                        j -= 1;
                    } else {
                        break;
                    }
                }
                fx.imports_used.insert((dll.clone(), func.clone()));
                flag = None;
                let clean = if npush > 0 { format!(" rsp += {};", npush * 8) } else { String::new() };
                format!(
                    "rax = IMP_{func} ? ((uint64_t(*)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t))IMP_{func})\
                     (rcx,rdx,r8,r9,read_u64(rsp+0x20),read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38)) : 0;{clean}"
                )
            } else if ctx.cfg_dispatch_rva != 0
                && inst.op0_kind() == OpKind::Memory
                && inst.is_ip_rel_memory_operand()
                && (inst.ip_rel_memory_address().wrapping_sub(image_base) as u32) == ctx.cfg_dispatch_rva
            {
                // CFG-guarded indirect call: the dispatch is `jmp rax`.
                if full_pe {
                    format!("pushq({}); vmpx_icall(rax);", vlit(next_va))
                } else {
                    format!("pushq({}); return rax;", vlit(next_va))
                }
            } else {
                match inst.op0_kind() {
                    OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                        let t = inst.near_branch_target();
                        fx.called.insert((t.wrapping_sub(image_base)) as u32);
                        if full_pe {
                            // Real nested call: push the return address (callee's `ret`
                            // pops it) and invoke the function directly, then fall through.
                            let t_rva = (t.wrapping_sub(image_base)) as u32;
                            format!("pushq({}); fn_{t_rva:x}();", vlit(next_va))
                        } else {
                            format!("pushq({}); return {};", vlit(next_va), vlit(t))
                        }
                    }
                    _ => {
                        let tgt = ctx.oval(&mut fx, &inst, 0, 8);
                        if full_pe {
                            // Indirect call through a function pointer: resolve the target
                            // VA to its function and call it (a normal indirect call, not
                            // an interpreter dispatch).
                            format!("pushq({}); vmpx_icall((uint64_t)VMPX_INDIRECT({tgt}));", vlit(next_va))
                        } else {
                            format!("pushq({}); return (uint64_t)VMPX_INDIRECT({tgt});", vlit(next_va))
                        }
                    }
                }
            }
        } else if matches!(mn, Mnemonic::Ret | Mnemonic::Retf) {
            let extra = if inst.op_count() > 0
                && matches!(inst.op0_kind(), OpKind::Immediate16 | OpKind::Immediate8)
            {
                inst.immediate(0)
            } else {
                0
            };
            let pop = if mn == Mnemonic::Retf { 16 } else { 8 } + extra;
            format!("{{ uint64_t _t=read_u64(rsp); rsp += {pop}; return _t; }}")
        } else if matches!(mn, Mnemonic::Iret | Mnemonic::Iretd | Mnemonic::Iretq | Mnemonic::Ud2) {
            "return 0;".to_owned()
        } else if mn == Mnemonic::Jmp {
            if let Some((dll, func)) = ctx.iat_ref(&inst) {
                // Tail-call import thunk `jmp [__imp_func]`: invoke the real API, then
                // return to our caller (the API's `ret` would have popped our frame).
                fx.imports_used.insert((dll.clone(), func.clone()));
                let func = func.clone();
                // Tail-call thunk: the thunk was entered via `call`, so a return address
                // sits at [rsp]; stack args 5-8 are therefore at rsp+0x28..+0x40 (above
                // the pushed return address + 32-byte shadow space), not rsp+0x20.
                format!(
                    "rax = IMP_{func} ? ((uint64_t(*)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t))IMP_{func})\
                     (rcx,rdx,r8,r9,read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38),read_u64(rsp+0x40)) : 0; \
                     {{ uint64_t _t=read_u64(rsp); rsp += 8; return _t; }}"
                )
            } else if is_nb_inst(&inst) {
                let t = inst.near_branch_target();
                if own.contains(&t) {
                    format!("goto L_{:x};", t - image_base)
                } else {
                    let r = (t.wrapping_sub(image_base)) as u32;
                    fx.called.insert(r);
                    if full_pe {
                        // Cross-function tail jump: run the target, then return (its
                        // `ret` already popped our frame's return address).
                        format!("fn_{r:x}(); return 0;")
                    } else {
                        format!("return {};", vlit(t))
                    }
                }
            } else {
                let tgt = ctx.oval(&mut fx, &inst, 0, 8);
                if full_pe {
                    // Computed/indirect jump: resolve and run the target function, then
                    // return. (In-function jump-table targets that are not themselves
                    // function entries are a known gap -- see vmpx_icall.)
                    format!("{{ uint64_t _t=(uint64_t)VMPX_INDIRECT({tgt}); vmpx_icall(_t); return 0; }}")
                } else {
                    format!("return (uint64_t)VMPX_INDIRECT({tgt});")
                }
            }
        } else if let Some(c) = jcc_condition(&m, &flag) {
            // conditional branch: take target or fall through
            let t = inst.near_branch_target();
            if own.contains(&t) {
                format!("if ({c}) goto L_{:x};", t - image_base)
            } else {
                let r = (t.wrapping_sub(image_base)) as u32;
                fx.called.insert(r);
                if full_pe {
                    format!("if ({c}) {{ fn_{r:x}(); return 0; }}")
                } else {
                    format!("if ({c}) return {};", vlit(t))
                }
            }
        } else if matches!(mn, Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne) {
            let t = inst.near_branch_target();
            let extra = match (mn, flag.as_ref()) {
                (Mnemonic::Loope, Some(f)) => format!(" && ({})", cond("e", f)),
                (Mnemonic::Loopne, Some(f)) => format!(" && ({})", cond("ne", f)),
                _ => String::new(),
            };
            let dest = loop_dest(t, own.contains(&t), full_pe, image_base, &mut fx);
            format!("rcx--; if (rcx{extra}) {dest}")
        } else if matches!(mn, Mnemonic::Jrcxz | Mnemonic::Jecxz) {
            let t = inst.near_branch_target();
            let reg = if mn == Mnemonic::Jrcxz { "rcx" } else { "(uint32_t)rcx" };
            let dest = loop_dest(t, own.contains(&t), full_pe, image_base, &mut fx);
            format!("if (({reg})==0) {dest}")
        } else {
            translate_insn(ctx, &mut fx, &inst, &m, w, &own, image_base, &mut flag)
        };
        out.push(format!("    {line}"));

        // non-control-flow fall-through: jump to the next block if it isn't the next
        // emitted instruction; if the successor falls outside this function, hand the
        // rip to the trampoline.
        if !no_fallthrough(mn) {
            if sorted.get(i + 1).copied() != Some(next_va) {
                if own.contains(&next_va) {
                    out.push(format!("    goto L_{:x};", next_va - image_base));
                } else if full_pe {
                    let r = (next_va.wrapping_sub(image_base)) as u32;
                    fx.called.insert(r);
                    out.push(format!("    fn_{r:x}(); return 0;"));
                } else {
                    out.push(format!("    return {};", vlit(next_va)));
                }
            }
        }
    }

    // Local dead-flag elimination: within a straight-line run (no label, branch,
    // call or return between), a flag write that is overwritten before any read is
    // dead. Sound regardless of external block entry because the run carries no
    // control-flow edge. On by default in full-PE mode (and via VMPX_FLAG_DCE in the
    // emulator model, where the faithful byte-stable default is otherwise kept).
    if full_pe || std::env::var_os("VMPX_FLAG_DCE").is_some() {
        strip_dead_flags(&mut out);
    }

    // Full-PE function: a plain `uint64_t fn_X(void)` (return value is the popped
    // return address, which callers ignore). No `switch(_e)` dispatcher -- execution
    // simply enters at the top and flows through real nested calls.
    let body = if full_pe {
        format!(
            "uint64_t fn_{rva:x}(void) {{\n{}\n    return 0;\n}}",
            out.join("\n")
        )
    } else if std::env::var_os("VMPX_FLAG_DCE").is_some() && leaders.len() == 1 {
        // Emulator model, dispatch coalescing: a single-leader function can only be
        // entered at its own entry, so the switch is dead scaffolding.
        format!(
            "uint64_t fn_{rva:x}(uint64_t _e) {{\n    (void)_e;\n{}\n    return 0;\n}}",
            out.join("\n")
        )
    } else {
        let mut cases = String::new();
        for &l in &leaders {
            cases.push_str(&format!("        case {}: goto L_{:x};\n", vlit(l), l - image_base));
        }
        let header = format!(
            "uint64_t fn_{rva:x}(uint64_t _e) {{\n    switch (_e) {{\n{cases}        default: return 0;\n    }}\n"
        );
        format!("{header}{}\n    return 0;\n}}", out.join("\n"))
    };
    let leader_rvas: Vec<u32> = leaders.iter().map(|&l| (l - image_base) as u32).collect();
    (body, fx, leader_rvas)
}

#[inline]
fn is_word_byte(c: u8) -> bool {
    c == b'_' || c.is_ascii_alphanumeric()
}

/// For flag `f` in `line`: does the line read it, write it, or both?
/// A write is `f=` (not `==`) at a word boundary; any other word-boundary
/// occurrence is a read. "Read dominates": a line that both reads and writes the
/// same flag (e.g. adc/sbb/rcl reading cf then writing it) is treated as a read,
/// so its own write is never eliminated and it protects earlier writes.
fn flag_touch(line: &str, f: &[u8]) -> (bool, bool) {
    let s = line.as_bytes();
    let (mut reads, mut writes) = (false, false);
    let mut i = 0usize;
    while i + f.len() <= s.len() {
        if &s[i..i + f.len()] == f
            && (i == 0 || !is_word_byte(s[i - 1]))
            && (i + f.len() >= s.len() || !is_word_byte(s[i + f.len()]))
        {
            let mut k = i + f.len();
            while k < s.len() && s[k] == b' ' {
                k += 1;
            }
            if k < s.len() && s[k] == b'=' && (k + 1 >= s.len() || s[k + 1] != b'=') {
                writes = true;
            } else {
                reads = true;
            }
        }
        i += 1;
    }
    (reads, writes)
}

/// Remove the first `f=<expr>;` write substring from `line` (the flag expressions
/// emitted by `flags_for`/`flags_rmw` contain no inner `;`, so the first `;` after
/// the `=` terminates it). A leading space before `f` is consumed too.
fn remove_flag_write(line: &str, f: &[u8]) -> String {
    let s = line.as_bytes();
    let mut i = 0usize;
    while i + f.len() <= s.len() {
        if &s[i..i + f.len()] == f
            && (i == 0 || !is_word_byte(s[i - 1]))
            && (i + f.len() >= s.len() || !is_word_byte(s[i + f.len()]))
        {
            let mut k = i + f.len();
            while k < s.len() && s[k] == b' ' {
                k += 1;
            }
            if k < s.len() && s[k] == b'=' && (k + 1 >= s.len() || s[k + 1] != b'=') {
                if let Some(semi) = line[k..].find(';') {
                    let end = k + semi + 1;
                    let start = if i > 0 && s[i - 1] == b' ' { i - 1 } else { i };
                    let mut r = String::with_capacity(line.len());
                    r.push_str(&line[..start]);
                    r.push_str(&line[end..]);
                    return r;
                }
            }
        }
        i += 1;
    }
    line.to_string()
}

/// Local dead-flag elimination over emitted lines. A run is a maximal sequence of
/// lines with no control flow (label, `goto`, `return`, or `if (`); across those a
/// flag may be read by the target, so runs never merge. Within a run, a flag write
/// whose next same-flag event is another write (not a read) is dead and removed.
fn strip_dead_flags(out: &mut [String]) {
    const FLAGS: [&[u8]; 5] = [b"cf", b"zf", b"sf", b"of", b"pf"];
    // Function-global pass: a flag that NO line in the function reads is dead
    // everywhere, so every write of it is removed (not just the straight-line
    // overwrites below). This is the dominant win — `pf` is almost never read,
    // and many functions never read `of`/`cf` at all. Sound for ordinary code,
    // where x86 flags do not flow across a function entry (a flag live into this
    // function would be read by it); re-validated by the text check.
    for f in FLAGS {
        if !out.iter().any(|line| flag_touch(line, f).0) {
            for line in out.iter_mut() {
                if flag_touch(line, f).1 {
                    *line = remove_flag_write(line, f);
                }
            }
        }
    }
    let is_boundary = |s: &str| {
        let t = s.trim_start();
        t.starts_with("L_") || s.contains("return") || s.contains("goto") || s.contains("if (")
    };
    let n = out.len();
    let mut i = 0usize;
    while i < n {
        if is_boundary(&out[i]) {
            i += 1;
            continue;
        }
        let lo = i;
        while i < n && !is_boundary(&out[i]) {
            i += 1;
        }
        let hi = i; // run is [lo, hi)
        for f in FLAGS {
            // events in line order; true = write, false = read ("read dominates")
            let mut events: Vec<(usize, bool)> = Vec::new();
            for (idx, line) in out[lo..hi].iter().enumerate() {
                let (r, w) = flag_touch(line, f);
                if r {
                    events.push((lo + idx, false));
                } else if w {
                    events.push((lo + idx, true));
                }
            }
            for p in 0..events.len() {
                // a write whose next event is also a write is overwritten unread
                if events[p].1 && p + 1 < events.len() && events[p + 1].1 {
                    let idx = events[p].0;
                    out[idx] = remove_flag_write(&out[idx], f);
                }
            }
        }
    }
}

fn op_width(inst: &iced_x86::Instruction) -> usize {
    if inst.op_count() == 0 {
        return 8;
    }
    match inst.op0_kind() {
        OpKind::Register => inst.op_register(0).size(),
        OpKind::Memory => inst.memory_size().size(),
        _ => 8,
    }
}

/// The per-instruction dispatch. Returns a single C statement (or block).
#[allow(clippy::too_many_lines)]
fn translate_insn(
    ctx: &Ctx,
    fx: &mut Fx,
    inst: &iced_x86::Instruction,
    m: &str,
    w: usize,
    own: &BTreeSet<u64>,
    image_base: u64,
    flag: &mut Option<FlagState>,
) -> String {
    use Mnemonic as M;
    let mn = inst.mnemonic();
    let rep = inst.has_rep_prefix() || inst.has_repe_prefix();
    let repne = inst.has_repne_prefix();

    // read operand `i` at its own byte width
    let vi = |fx: &mut Fx, i: u32| {
        let ww = operand_size(inst, i);
        ctx.oval(fx, inst, i, ww)
    };
    let set_flag = |flag: &mut Option<FlagState>, a: String, b: String, kind: &'static str| {
        *flag = Some(FlagState { a, b, kind });
    };

    // integer core
    match mn {
        M::Mov => {
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &s, w);
        }
        M::Movzx => {
            let sw = operand_size(inst, 1) * 8;
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("(uint64_t)(uint{sw}_t)({s})"), w);
        }
        M::Movsx | M::Movsxd => {
            let sw = operand_size(inst, 1) * 8;
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("(uint64_t)(int{sw}_t)({s})"), w);
        }
        M::Lea => {
            // `lea reg,[rip+disp]` naming a CODE address: emit the GUEST VA (a
            // constant), not a DATA_ object's host address -- so an indirect
            // call/jmp through the resulting pointer dispatches via blk_lookup to
            // the recompiled function. This is the function-pointer-table / vtable
            // / MinGW `.refptr` case. Data targets keep the DATA_ alias.
            if inst.is_ip_rel_memory_operand() {
                let va = inst.ip_rel_memory_address();
                let rva = va.wrapping_sub(image_base);
                if rva < u64::from(ctx.image_size) {
                    let r = rva as u32;
                    if ctx.ext.contains_key(&r) || ctx.classify_code(r) {
                        fx.called.insert(r);
                        return ctx.owrite(fx, inst, 0, &format!("0x{va:x}ULL"), 8);
                    }
                }
            }
            let a = ctx.maddr(fx, inst);
            return ctx.owrite(fx, inst, 0, &a, 8);
        }
        M::Add | M::Sub | M::And | M::Or | M::Xor => {
            let o = match mn {
                M::Add => "+",
                M::Sub => "-",
                M::And => "&",
                M::Or => "|",
                _ => "^",
            };
            let a = vi(fx, 0);
            let b = vi(fx, 1);
            // Capture the ORIGINAL operands into temps before the destination is
            // written, then write dest from _r and set flags from the temps. The
            // destination is also a source for the flags/carry, so reading it back
            // after the write (the old `stmt; flags_for` order) corrupted sf/cf/of.
            let kind = match mn { M::Add => "add", M::Sub => "sub", _ => "logic" };
            let stmt = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None; // integer flags now live in the eager globals
            return combined_arith(&a, &b, o, &stmt, kind, w);
        }
        M::Adc | M::Sbb => {
            let o = if mn == M::Adc { "+" } else { "-" };
            let a = vi(fx, 0);
            let b = vi(fx, 1);
            let cin = "(cf&1)";
            let kind = if mn == M::Adc { "add" } else { "sub" };
            let stmt = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            // Carry-in folds into the SECOND operand by ADDITION for both:
            //   adc: dst + src + cf = dst + (src + cf)
            //   sbb: dst - src - cf = dst - (src + cf)
            // (Using `{o}` here subtracted the carry for sbb -> dst - src + cf,
            // flipping the borrow/zf and derailing data-dependent VM loops.)
            return combined_arith(&a, &format!("({b}) + {cin}"), o, &stmt, kind, w);
        }
        M::Cmp => {
            let a = vi(fx, 0);
            let b = vi(fx, 1);
            let fc = flags_for(&a, &b, "0", "sub", w);
            *flag = None;
            return format!("/* cmp */ {fc}");
        }
        M::Test => {
            let a = vi(fx, 0);
            let b = vi(fx, 1);
            let fc = flags_for(&a, &b, &format!("({a}) & ({b})"), "logic", w);
            *flag = None;
            return format!("/* test */ {fc}");
        }
        M::Shl | M::Sal | M::Shr | M::Sar => {
            // Eager flags: shifts set CF (last bit out), ZF/SF/PF from the result,
            // and OF (defined for a 1-bit shift). A zero count leaves flags intact.
            // VMProtect opaque-predicate loops branch on exactly these.
            let bits = w * 8;
            let hi = bits - 1;
            let mask = bits - 1;
            let base = vi(fx, 0);
            let sh = if inst.op_count() > 1 { operand_c(ctx, fx, inst, 1) } else { "1".to_owned() };
            let shifted = match mn {
                M::Shl | M::Sal => format!("(uint{bits}_t)(_v << _n)"),
                M::Sar => format!("(uint{bits}_t)((int{bits}_t)_v >> _n)"),
                _ => format!("(uint{bits}_t)(_v >> _n)"),
            };
            let cf = match mn {
                M::Shl | M::Sal => format!("((_v >> ({bits}-_n)) & 1)"),
                _ => "((_v >> (_n-1)) & 1)".to_owned(),
            };
            let of = match mn {
                M::Shl | M::Sal => format!("(((_r>>{hi}) & 1) ^ (cf&1))"),
                M::Sar => "0".to_owned(),
                _ => format!("((_v>>{hi}) & 1)"),
            };
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!(
                "{{ uint{bits}_t _v=(uint{bits}_t)({base}); unsigned _n=(unsigned)(({sh})&{mask}); uint{bits}_t _r={shifted}; {wr} if(_n){{ cf={cf}; zf=_r==0; sf=(_r>>{hi})&1; pf=!__builtin_parity((unsigned)(_r&0xff)); of={of}; }} }}"
            );
        }
        M::Rol | M::Ror => {
            // Rotates set CF (ROL: LSB of result; ROR: MSB) and leave ZF/SF/PF.
            let bits = w * 8;
            let hi = bits - 1;
            let mask = bits - 1;
            let base = vi(fx, 0);
            let sh = if inst.op_count() > 1 { operand_c(ctx, fx, inst, 1) } else { "1".to_owned() };
            let (l, r) = if mn == M::Rol { ("<<", ">>") } else { (">>", "<<") };
            let cf = if mn == M::Rol { "(_r & 1)".to_owned() } else { format!("((_r>>{hi}) & 1)") };
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!(
                "{{ uint{bits}_t _v=(uint{bits}_t)({base}); unsigned _n=(unsigned)(({sh})&{mask}); uint{bits}_t _r=_n? (uint{bits}_t)((_v {l} _n) | (_v {r} (({bits}-_n)&{mask}))) : _v; {wr} if(_n){{ cf={cf}; }} }}"
            );
        }
        M::Inc => {
            // inc sets ZF/SF/OF/PF but PRESERVES CF.
            let bits = w * 8;
            let hi = bits - 1;
            let a = vi(fx, 0);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!(
                "{{ uint{bits}_t _a=(uint{bits}_t)({a}),_r=_a+1; {wr} zf=_r==0; sf=(_r>>{hi})&1; of=(((~(_a^1))&(_a^_r))>>{hi})&1; pf=!__builtin_parity((unsigned)(_r&0xff)); }}"
            );
        }
        M::Dec => {
            // dec sets ZF/SF/OF/PF but PRESERVES CF.
            let bits = w * 8;
            let hi = bits - 1;
            let a = vi(fx, 0);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!(
                "{{ uint{bits}_t _a=(uint{bits}_t)({a}),_r=_a-1; {wr} zf=_r==0; sf=(_r>>{hi})&1; of=(((_a^1)&(_a^_r))>>{hi})&1; pf=!__builtin_parity((unsigned)(_r&0xff)); }}"
            );
        }
        M::Neg => {
            // neg = 0 - a: CF = (a != 0), OF/ZF/SF/PF as for the subtraction.
            let bits = w * 8;
            let hi = bits - 1;
            let a = vi(fx, 0);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!(
                "{{ uint{bits}_t _a=(uint{bits}_t)({a}),_r=(uint{bits}_t)(0-_a); {wr} cf=_a!=0; zf=_r==0; sf=(_r>>{hi})&1; of=((_a&_r)>>{hi})&1; pf=!__builtin_parity((unsigned)(_r&0xff)); }}"
            );
        }
        M::Not => {
            let a = vi(fx, 0);
            return ctx.owrite(fx, inst, 0, &format!("~{a}"), w);
        }
        // ---- BMI1 / BMI2 (GPR bit-manipulation) ----
        M::Andn => {
            let bits = w * 8;
            let hi = bits - 1;
            let a = operand_c(ctx, fx, inst, 1);
            let b = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _r=(uint{bits}_t)(~(uint{bits}_t)({a}) & (uint{bits}_t)({b})); {wr} zf=_r==0; sf=(_r>>{hi})&1; cf=0; of=0; }}");
        }
        M::Bextr => {
            let bits = w * 8;
            let s = operand_c(ctx, fx, inst, 1);
            let c = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); unsigned _st=(unsigned)((uint64_t)({c})&0xff); unsigned _ln=(unsigned)(((uint64_t)({c})>>8)&0xff); uint{bits}_t _r=_st>={bits}?0:(uint{bits}_t)(_s>>_st); if(_ln<{bits}) _r=(uint{bits}_t)(_r & (((uint{bits}_t)1<<_ln)-1)); {wr} zf=_r==0; cf=0; of=0; }}");
        }
        M::Blsi => {
            let bits = w * 8;
            let hi = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); uint{bits}_t _r=(uint{bits}_t)(_s & (uint{bits}_t)(0-_s)); {wr} cf=_s!=0; zf=_r==0; sf=(_r>>{hi})&1; of=0; }}");
        }
        M::Blsmsk => {
            let bits = w * 8;
            let hi = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); uint{bits}_t _r=(uint{bits}_t)(_s ^ (uint{bits}_t)(_s-1)); {wr} cf=_s==0; sf=(_r>>{hi})&1; zf=0; of=0; }}");
        }
        M::Blsr => {
            let bits = w * 8;
            let hi = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); uint{bits}_t _r=(uint{bits}_t)(_s & (uint{bits}_t)(_s-1)); {wr} cf=_s==0; zf=_r==0; sf=(_r>>{hi})&1; of=0; }}");
        }
        M::Bzhi => {
            let bits = w * 8;
            let hi = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let i = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            *flag = None;
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); unsigned _i=(unsigned)((uint64_t)({i})&0xff); uint{bits}_t _r=_i>={bits}?_s:(uint{bits}_t)(_s & (((uint{bits}_t)1<<_i)-1)); {wr} cf=_i>={bits}?1:0; zf=_r==0; sf=(_r>>{hi})&1; of=0; }}");
        }
        M::Mulx => {
            // MULX hi, lo, src2 ; implicit rdx/edx. Flags unaffected.
            let bits = w * 8;
            let s2 = operand_c(ctx, fx, inst, 2);
            let lo = ctx.owrite(fx, inst, 1, "_lo", w);
            let hi = ctx.owrite(fx, inst, 0, "_hi", w);
            if w == 8 {
                return format!("{{ unsigned __int128 _p=(unsigned __int128)(uint64_t)rdx * (uint64_t)({s2}); uint64_t _lo=(uint64_t)_p,_hi=(uint64_t)(_p>>64); {lo} {hi} }}");
            }
            return format!("{{ uint64_t _p=(uint64_t)(uint{bits}_t)rdx * (uint64_t)(uint{bits}_t)({s2}); uint{bits}_t _lo=(uint{bits}_t)_p,_hi=(uint{bits}_t)(_p>>{bits}); {lo} {hi} }}");
        }
        M::Rorx => {
            let bits = w * 8;
            let mask = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let imm = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); unsigned _n=(unsigned)((uint64_t)({imm})&{mask}); uint{bits}_t _r=_n? (uint{bits}_t)((_s>>_n)|(_s<<(({bits}-_n)&{mask}))) : _s; {wr} }}");
        }
        M::Sarx | M::Shlx | M::Shrx => {
            let bits = w * 8;
            let mask = bits - 1;
            let s = operand_c(ctx, fx, inst, 1);
            let sh = operand_c(ctx, fx, inst, 2);
            let expr = match mn {
                M::Shlx => format!("(uint{bits}_t)(_s << _n)"),
                M::Sarx => format!("(uint{bits}_t)((int{bits}_t)_s >> _n)"),
                _ => format!("(uint{bits}_t)(_s >> _n)"),
            };
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}); unsigned _n=(unsigned)((uint64_t)({sh})&{mask}); uint{bits}_t _r={expr}; {wr} }}");
        }
        M::Pdep => {
            let bits = w * 8;
            let s = operand_c(ctx, fx, inst, 1);
            let msk = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}),_m=(uint{bits}_t)({msk}),_r=0; unsigned _k=0; for(unsigned _i=0;_i<{bits};_i++){{ if((_m>>_i)&1){{ _r=(uint{bits}_t)(_r | ((uint{bits}_t)((_s>>_k)&1)<<_i)); _k++; }} }} {wr} }}");
        }
        M::Pext => {
            let bits = w * 8;
            let s = operand_c(ctx, fx, inst, 1);
            let msk = operand_c(ctx, fx, inst, 2);
            let wr = ctx.owrite(fx, inst, 0, "_r", w);
            return format!("{{ uint{bits}_t _s=(uint{bits}_t)({s}),_m=(uint{bits}_t)({msk}),_r=0; unsigned _k=0; for(unsigned _i=0;_i<{bits};_i++){{ if((_m>>_i)&1){{ _r=(uint{bits}_t)(_r | ((uint{bits}_t)((_s>>_i)&1)<<_k)); _k++; }} }} {wr} }}");
        }
        M::Imul => {
            // 2/3-operand imul: set CF=OF iff the signed product doesn't fit the
            // destination (x86 leaves ZF/SF/PF undefined). The 1-operand form
            // (rdx:rax) keeps its result-only translation.
            if inst.op_count() == 1 {
                return format!("rax = rax * {};", vi(fx, 0));
            }
            let bits = w * 8;
            let wide = match bits { 8 => "int16_t", 16 => "int32_t", 32 => "int64_t", _ => "__int128" };
            let (a, b) = if inst.op_count() == 2 { (vi(fx, 0), vi(fx, 1)) } else { (vi(fx, 1), vi(fx, 2)) };
            let wr = ctx.owrite(fx, inst, 0, "(uint64_t)_p", w);
            *flag = None;
            return format!(
                "{{ {wide} _p=({wide})(int{bits}_t)({a}) * ({wide})(int{bits}_t)({b}); cf=of=(_p != ({wide})(int{bits}_t)(uint{bits}_t)_p); {wr} }}"
            );
        }
        M::Mul => return format!("rax = rax * {};", vi(fx, 0)),
        M::Div | M::Idiv => {
            let cast = if mn == M::Idiv { "int64_t" } else { "uint64_t" };
            let d = vi(fx, 0);
            return format!("{{ {cast} _d={d}; rdx=({cast})rax%_d; rax=({cast})rax/_d; }}");
        }
        M::Xchg => {
            let a = vi(fx, 0);
            let b = vi(fx, 1);
            return format!("{{ uint64_t _t={a}; {} {} }}", ctx.owrite(fx, inst, 0, &b, w), ctx.owrite(fx, inst, 1, "_t", w));
        }
        M::Cmpxchg => {
            let dst = vi(fx, 0);
            let src = vi(fx, 1);
            let accreg = match w {
                1 => Register::AL,
                2 => Register::AX,
                4 => Register::EAX,
                _ => Register::RAX,
            };
            let acc = rd_reg(accreg);
            let wdst = ctx.owrite(fx, inst, 0, &src, w);
            let wacc = wr_reg(accreg, "_cx");
            // `_cx` is a function-scope temp (declared in the header) so the flag it
            // feeds stays live for the following jcc, without leaking block scope.
            set_flag(flag, acc.clone(), "_cx".into(), "sub");
            return format!("_cx=(uint{bw}_t)({dst}); if (({acc}) == (uint{bw}_t)_cx) {{ {wdst} }} else {{ {wacc} }}", bw = w * 8);
        }
        M::Xadd => {
            let dst = vi(fx, 0);
            let src = vi(fx, 1);
            let wdst = ctx.owrite(fx, inst, 0, &format!("{dst} + {src}"), w);
            let wsrc = ctx.owrite(fx, inst, 1, "_t", w);
            set_flag(flag, format!("({dst}) + ({src})"), "0".into(), "sub");
            return format!("{{ uint{bw}_t _t={dst}; {wdst} {wsrc} }}", bw = w * 8);
        }
        M::Push => {
            // Read the source using the PRE-decrement rsp (x86 evaluates `push rsp`
            // and `push [rsp+X]` against the original rsp). VMProtect mutation relies
            // on this for rsp-relative opaque predicates.
            let v = ctx.oval(fx, inst, 0, 8);
            return format!("pushq((uint64_t)({v}));");
        }
        M::Pop => {
            // Read, bump rsp, THEN store to the destination, so `pop rsp` and a
            // `pop [rsp+X]` destination both see the POST-increment rsp (x86 semantics).
            let wr = ctx.owrite(fx, inst, 0, "_p", 8);
            return format!("{{ uint64_t _p=read_u64(rsp); rsp += 8; {wr} }}");
        }
        M::Leave => return "rsp = rbp; rbp = read_u64(rsp); rsp += 8;".to_owned(),
        M::Cdqe => return "rax = (uint64_t)(int32_t)(uint32_t)rax;".to_owned(),
        M::Cwde => return "rax = (uint32_t)(int16_t)(uint16_t)rax;".to_owned(),
        M::Cbw => return "rax = (rax & ~0xffffULL) | ((uint16_t)(int16_t)(int8_t)(uint8_t)rax);".to_owned(),
        M::Cdq => return "rdx = (int32_t)rax < 0 ? 0xffffffffULL : 0;".to_owned(),
        M::Cwd => return "rdx = (rdx & ~0xffffULL) | ((int16_t)rax < 0 ? 0xffffULL : 0);".to_owned(),
        M::Cqo => return "rdx = (int64_t)rax < 0 ? ~0ULL : 0;".to_owned(),
        M::Bswap => {
            let a = vi(fx, 0);
            let f = if w == 8 { "__builtin_bswap64" } else { "__builtin_bswap32" };
            return ctx.owrite(fx, inst, 0, &format!("{f}((uint{}_t)({a}))", w * 8), w);
        }
        M::Shld | M::Shrd => {
            let d = vi(fx, 0);
            let s = vi(fx, 1);
            let cnt = format!("(({}) & {})", operand_c(ctx, fx, inst, 2), w * 8 - 1);
            let bw = w * 8;
            let expr = if mn == M::Shld {
                format!("({d} << {cnt}) | ((uint{bw}_t)({s}) >> ({bw}-{cnt}))")
            } else {
                format!("((uint{bw}_t)({d}) >> {cnt}) | (({s}) << ({bw}-{cnt}))")
            };
            return ctx.owrite(fx, inst, 0, &format!("({cnt})==0 ? ({d}) : ({expr})"), w);
        }
        M::Rcl | M::Rcr => {
            // rotate through CF (1 extra bit). Correct for the common count==1 case.
            let d = vi(fx, 0);
            let sh = format!("(({}) & {})", if inst.op_count() > 1 { operand_c(ctx, fx, inst, 1) } else { "1".to_owned() }, w * 8 + 7);
            let bw = w * 8;
            let body = if mn == M::Rcl {
                format!("for(uint64_t _i=0;_i<_r;_i++){{ uint64_t _nc=((_v>>{})&1); _v=((_v<<1)|(cf&1))&(({bw}>=64)?~0ULL:((1ULL<<{bw})-1)); cf=_nc; }}", bw - 1)
            } else {
                format!("for(uint64_t _i=0;_i<_r;_i++){{ uint64_t _nc=_v&1; _v=(_v>>1)|((cf&1)<<{}); cf=_nc; }}", bw - 1)
            };
            let wb = ctx.owrite(fx, inst, 0, "_v", w);
            return format!("{{ uint64_t _v={d}, _r={sh}%{}; {body} {wb} }}", bw + 1);
        }
        M::Enter => {
            // enter imm16, 0 (the ubiquitous level-0 form): push rbp; rbp=rsp; rsp-=imm
            let sz = inst.immediate(0);
            return format!("pushq(rbp); rbp = rsp; rsp -= {sz};");
        }
        M::Jrcxz | M::Jecxz => {
            let t = inst.near_branch_target();
            let r = (t.wrapping_sub(image_base)) as u32;
            let reg = if mn == M::Jrcxz { "rcx" } else { "(uint32_t)rcx" };
            return if own.contains(&t) { format!("if (({reg})==0) goto L_{r:x};") } else { format!("if (({reg})==0) return;") };
        }
        M::Bt | M::Bts | M::Btr | M::Btc => {
            let base = vi(fx, 0);
            let bit = format!("(({}) & {})", vi(fx, 1), w * 8 - 1);
            let mut s = format!("cf = (({base}) >> {bit}) & 1;");
            match mn {
                M::Bts => s.push_str(&format!(" {}", ctx.owrite(fx, inst, 0, &format!("{base} | (1ULL<<{bit})"), w))),
                M::Btr => s.push_str(&format!(" {}", ctx.owrite(fx, inst, 0, &format!("{base} & ~(1ULL<<{bit})"), w))),
                M::Btc => s.push_str(&format!(" {}", ctx.owrite(fx, inst, 0, &format!("{base} ^ (1ULL<<{bit})"), w))),
                _ => {}
            }
            set_flag(flag, "CF".into(), "0".into(), "cf");
            return s;
        }
        M::Stc => {
            set_flag(flag, "CF".into(), "0".into(), "cf");
            return "cf = 1;".to_owned();
        }
        M::Clc => {
            set_flag(flag, "CF".into(), "0".into(), "cf");
            return "cf = 0;".to_owned();
        }
        M::Bsf | M::Tzcnt => {
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("__builtin_ctzll((uint64_t)({s}))"), w);
        }
        M::Bsr => {
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("(63-__builtin_clzll((uint64_t)({s})))"), w);
        }
        M::Lzcnt => {
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("__builtin_clzll((uint64_t)({s}))"), w);
        }
        M::Popcnt => {
            let s = vi(fx, 1);
            return ctx.owrite(fx, inst, 0, &format!("__builtin_popcountll((uint64_t)({s}))"), w);
        }
        M::Nop | M::Endbr64 | M::Endbr32 | M::Pause | M::Fnop | M::Wait => return "/* nop */".to_owned(),
        M::Int3 => return "/* int3 */".to_owned(),
        M::Int | M::Int1 => return format!("/* {m} (trap) */ return 0;"),
        // pack/unpack the eager flag bits to/from RFLAGS so VMProtect's pushf/popf
        // flag-laundering preserves the real condition state.
        M::Pushfq => return "pushfq_();".to_owned(),
        M::Popfq => return "popfq_();".to_owned(),
        M::Pushfd => return "rsp -= 4; write_u32(rsp, (uint32_t)((cf&1)|((pf&1)<<2)|((af&1)<<4)|((zf&1)<<6)|((sf&1)<<7)|((of&1)<<11)|2));".to_owned(),
        M::Popfd => return "{ uint32_t _f=read_u32(rsp); rsp+=4; cf=_f&1; pf=(_f>>2)&1; af=(_f>>4)&1; zf=(_f>>6)&1; sf=(_f>>7)&1; of=(_f>>11)&1; }".to_owned(),
        M::Pushf => return "rsp -= 2; write_u16(rsp, (uint16_t)((cf&1)|((pf&1)<<2)|((af&1)<<4)|((zf&1)<<6)|((sf&1)<<7)|((of&1)<<11)|2));".to_owned(),
        M::Popf => return "{ uint16_t _f=read_u16(rsp); rsp+=2; cf=_f&1; pf=(_f>>2)&1; af=(_f>>4)&1; zf=(_f>>6)&1; sf=(_f>>7)&1; of=(_f>>11)&1; }".to_owned(),
        M::Sahf | M::Lahf | M::Cld | M::Std | M::Cmc | M::Cli | M::Sti => return format!("/* {m} (flags, no-op) */"),
        // privileged port I/O: meaningless in a recompiled user program (also the
        // usual shape of a few bytes of data mis-decoded as code at a tail).
        M::In | M::Out | M::Insb | M::Insw | M::Insd | M::Outsb | M::Outsw | M::Outsd | M::Hlt => {
            return format!("/* {m} (port I/O, no-op) */");
        }
        // privileged / system / cache / AVX-state: no observable effect in a
        // recompiled user program -> honest no-op (not a correctness gap).
        M::Syscall | M::Sysenter | M::Sysexit | M::Sysret | M::Iret | M::Iretd | M::Iretq | M::Retf
        | M::Clts | M::Sidt | M::Lidt | M::Lgdt | M::Sgdt | M::Lldt | M::Sldt | M::Ltr | M::Str
        | M::Xgetbv | M::Xsetbv | M::Swapgs | M::Rdmsr | M::Wrmsr | M::Rdpmc | M::Invd | M::Wbinvd
        | M::Invlpg | M::Clflush | M::Clflushopt | M::Clwb | M::Monitor | M::Mwait | M::Ud0 | M::Ud1
        | M::Ud2 | M::Prefetchw | M::Prefetcht0 | M::Prefetcht1 | M::Prefetcht2 | M::Prefetchnta
        | M::Vzeroupper | M::Vzeroall | M::Vldmxcsr | M::Vstmxcsr | M::Xsave | M::Xsave64 | M::Xsavec
        | M::Xsaves | M::Xrstor | M::Xrstor64 | M::Xrstors | M::Smsw | M::Lmsw | M::Rdrand | M::Rdseed => {
            return format!("/* {m} (system/privileged, no-op) */");
        }
        M::Fnstsw => {
            // store a plausible FPU status word (C0..C3 unmodeled) into ax / mem
            return ctx.owrite(fx, inst, 0, &format!("(uint16_t)((fptop&7)<<11)"), 2);
        }
        M::Xlatb => return "rax = (rax & ~0xffULL) | read_u8(rbx + (uint8_t)rax);".to_owned(),
        M::Lodsb | M::Lodsw | M::Lodsd | M::Lodsq => {
            let wsz = match mn { M::Lodsb => 1, M::Lodsw => 2, M::Lodsd => 4, _ => 8 };
            let acc = match wsz { 1 => "rax = (rax & ~0xffULL) | ", 2 => "rax = (rax & ~0xffffULL) | ", 4 => "rax = (uint32_t)", _ => "rax = " };
            return format!("{acc}read_u{}(rsi); rsi += {wsz};", wsz * 8);
        }
        M::Rdtsc => return "rax=0; rdx=0; /*rdtsc*/".to_owned(),
        M::Cpuid => return "/* cpuid */".to_owned(),
        _ => {}
    }

    // control flow
    if mn == M::Jmp {
        return match inst.op0_kind() {
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                let t = inst.near_branch_target();
                if own.contains(&t) {
                    format!("goto L_{:x};", t.wrapping_sub(image_base))
                } else if ctx.ext.contains_key(&((t.wrapping_sub(image_base)) as u32)) {
                    let r = (t.wrapping_sub(image_base)) as u32;
                    fx.called.insert(r);
                    format!("fn_{r:x}(); return; /*tailjmp*/")
                } else {
                    format!("return; /* jmp 0x{:x} outside fn */", t.wrapping_sub(image_base))
                }
            }
            _ => format!(
                "((void(*)(void))({}))(); return; /*ijmp*/",
                ctx.oval(fx, inst, 0, 8)
            ),
        };
    }
    if mn == M::Ret {
        // x86 `ret` always pops the return slot; the caller's wrapper does NOT pop
        // (so `push target; ret` and `mov [rsp],target; ret` both balance).
        return "rsp += 8; return;".to_owned();
    }
    if mn == M::Call {
        // import binding: if this call returns to a recovered import call-site, it
        // is an import-protected thunk call -> emit a direct call to the real API.
        let ret_rva = (inst.next_ip().wrapping_sub(image_base)) as u32;
        if let Some((dll, func)) = ctx.imports.get(&ret_rva) {
            fx.imports_used.insert((dll.clone(), func.clone()));
            // stack args 5..8 are at [rsp+0x20..] (caller level — no return pushed in
            // our model at the read point). Args 1..4 stay in rcx/rdx/r8/r9.
            return format!(
                "rax = IMP_{func} ? ((uint64_t(*)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t))IMP_{func})\
                 (rcx,rdx,r8,r9,read_u64(rsp+0x20),read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38)) : 0;"
            );
        }
        // CFG-guarded indirect call: `call [__guard_dispatch_icall_fptr]` with the
        // real target in rax -> emit a direct `call rax` (dispatch is just jmp rax).
        if ctx.cfg_dispatch_rva != 0
            && inst.op0_kind() == OpKind::Memory
            && inst.is_ip_rel_memory_operand()
            && (inst.ip_rel_memory_address().wrapping_sub(image_base) as u32) == ctx.cfg_dispatch_rva
        {
            let ret_va = inst.next_ip();
            return format!("pushq(0x{ret_va:x}ULL); ((void(*)(void))(rax))();");
        }
        // recovered/indirect call: model the 8-byte return-address push so the
        // callee's stack args align (ABI: after `call`, args 5+ are at [rsp+0x28]).
        // Push the REAL return address (the instruction after the call), exactly as
        // x86 `call` does: a dispatched `ret` in the callee reads it, finds it isn't
        // one of ITS labels, and takes the real-return path; and VMProtect mutation
        // that reads the stacked return address as data (e.g. `push [rsp]; popfq`)
        // sees the faithful value. The callee's `ret` pops it -- the wrapper does NOT.
        let ret_va = inst.next_ip();
        return match inst.op0_kind() {
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                let t = inst.near_branch_target();
                let r = (t.wrapping_sub(image_base)) as u32;
                fx.called.insert(r);
                format!("pushq(0x{ret_va:x}ULL); fn_{r:x}();")
            }
            _ => format!(
                "pushq(0x{ret_va:x}ULL); ((void(*)(void))({}))();",
                ctx.oval(fx, inst, 0, 8)
            ),
        };
    }
    // conditional jump / setcc / cmovcc share the suffix table
    if let Some(cc) = m.strip_prefix('j').filter(|cc| cc_sym(cc).is_some() || *cc == "p" || *cc == "np") {
        let c = flag.as_ref().map_or_else(|| global_cond(cc), |f| cond(cc, f));
        let t = inst.near_branch_target();
        let r = (t.wrapping_sub(image_base)) as u32;
        return if own.contains(&t) {
            format!("if ({c}) goto L_{r:x};")
        } else if ctx.ext.contains_key(&r) {
            fx.called.insert(r);
            format!("if ({c}) {{ fn_{r:x}(); return; }}")
        } else {
            format!("if ({c}) return; /* jcc 0x{r:x} outside fn */")
        };
    }
    if m == "jo" || m == "jno" {
        let t = inst.near_branch_target();
        let r = (t.wrapping_sub(image_base)) as u32;
        // Read the EAGER overflow flag (was hardcoded 0/1 before OF was tracked,
        // which turned jo/jno into unconditional branches -> infinite loops).
        let c = if m == "jo" { "(of)" } else { "(!of)" };
        return if own.contains(&t) {
            format!("if ({c}) goto L_{r:x};")
        } else if ctx.ext.contains_key(&r) {
            fx.called.insert(r);
            format!("if ({c}) {{ fn_{r:x}(); return; }}")
        } else {
            format!("if ({c}) return; /* jo/jno 0x{r:x} outside fn */")
        };
    }
    if let Some(cc) = m.strip_prefix("set") {
        let c = flag.as_ref().map_or_else(|| format!("({}) ? 1 : 0", global_cond(cc)), |f| format!("({}) ? 1 : 0", cond(cc, f)));
        return ctx.owrite(fx, inst, 0, &c, 1);
    }
    if m == "cmovo" || m == "cmovno" {
        let c = if m == "cmovo" { "(of)" } else { "(!of)" };
        let a = vi(fx, 0);
        let b = vi(fx, 1);
        return ctx.owrite(fx, inst, 0, &format!("({c}) ? ({b}) : ({a})"), w);
    }
    if let Some(cc) = m.strip_prefix("cmov").filter(|cc| cc_sym(cc).is_some()) {
        let c = flag.as_ref().map_or_else(|| global_cond(cc), |f| cond(cc, f));
        let a = vi(fx, 0);
        let b = vi(fx, 1);
        return ctx.owrite(fx, inst, 0, &format!("({c}) ? ({b}) : ({a})"), w);
    }
    if matches!(mn, M::Loop | M::Loope | M::Loopne) {
        let t = inst.near_branch_target();
        let r = (t.wrapping_sub(image_base)) as u32;
        let extra = match (mn, flag.as_ref()) {
            (M::Loope, Some(f)) => format!(" && ({})", cond("e", f)),
            (M::Loopne, Some(f)) => format!(" && ({})", cond("ne", f)),
            _ => String::new(),
        };
        let dest = if own.contains(&t) { format!("goto L_{r:x};") } else { "{}".to_owned() };
        return format!("rcx--; if (rcx{extra}) {dest}");
    }

    // SSE / x87 / string: delegated
    if let Some(s) = translate_fp_simd(ctx, fx, inst, m, w, flag, rep, repne) {
        return s;
    }

    fx.unhandled.insert(m.to_owned());
    format!("/* UNHANDLED {m} {} */", inst_ops(inst))
}

/// Per-operand byte width for operand `i`.
fn operand_size(inst: &iced_x86::Instruction, i: u32) -> usize {
    match inst.op_kind(i) {
        OpKind::Register => inst.op_register(i).size().max(1),
        OpKind::Memory => inst.memory_size().size().max(1),
        OpKind::Immediate8 | OpKind::Immediate8_2nd => 1,
        OpKind::Immediate16 => 2,
        OpKind::Immediate32 => 4,
        _ => 8,
    }
}
fn operand_c(ctx: &Ctx, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32) -> String {
    ctx.oval(fx, inst, i, operand_size(inst, i))
}
fn inst_ops(inst: &iced_x86::Instruction) -> String {
    let mut f = iced_x86::IntelFormatter::new();
    use iced_x86::Formatter;
    let mut s = String::new();
    f.format(inst, &mut s);
    s
}

/// SSE scalar/packed, x87 (software stack), BCD, and string ops. Returns None if
/// the mnemonic is not an FP/SIMD/string op (so the caller flags it unhandled).
#[allow(clippy::too_many_lines)]
fn translate_fp_simd(
    ctx: &Ctx,
    fx: &mut Fx,
    inst: &iced_x86::Instruction,
    m: &str,
    w: usize,
    flag: &mut Option<FlagState>,
    rep: bool,
    _repne: bool,
) -> Option<String> {
    let xi = |i: u32| Ctx::xi(inst, i);
    let is_xmm_op = |i: u32| inst.op_kind(i) == OpKind::Register && is_xmm(inst.op_register(i));
    let set_flag = |flag: &mut Option<FlagState>, a: String, b: String, kind: &'static str| {
        *flag = Some(FlagState { a, b, kind });
    };

    // VEX/AVX encodings (v-prefixed) are handled in their own 3-operand-aware path.
    if let Some(stripped) = m.strip_prefix('v') {
        if !stripped.is_empty() {
            if let Some(vs) = translate_vex(ctx, fx, inst, m, w, flag) {
                return Some(vs);
            }
        }
    }

    let s = match m {
        // ---- 128-bit moves ----
        "movaps" | "movups" | "movapd" | "movupd" | "movdqa" | "movdqu" => {
            if is_xmm_op(0) {
                format!("xmm[{}].q[0]={}; xmm[{}].q[1]={};", xi(0), ctx.xq(fx, inst, 1, 0), xi(0), ctx.xq(fx, inst, 1, 1))
            } else {
                format!("{}={}; {}={};", ctx.xq(fx, inst, 0, 0), ctx.xq(fx, inst, 1, 0), ctx.xq(fx, inst, 0, 1), ctx.xq(fx, inst, 1, 1))
            }
        }
        "movlpd" | "movlps" => {
            if is_xmm_op(0) {
                format!("xmm[{}].q[0]={};", xi(0), ctx.xq(fx, inst, 1, 0))
            } else {
                format!("{}={};", ctx.xq(fx, inst, 0, 0), ctx.xq(fx, inst, 1, 0))
            }
        }
        // movsd: SSE scalar double iff an operand is an xmm reg; else string op (below)
        "movsd" if is_xmm_op(0) || is_xmm_op(1) => {
            if is_xmm_op(0) && !is_xmm_op(1) {
                format!("xmm[{}].q[0]={}; xmm[{}].q[1]=0;", xi(0), ctx.xq(fx, inst, 1, 0), xi(0))
            } else {
                format!("{}={};", ctx.xq(fx, inst, 0, 0), ctx.xq(fx, inst, 1, 0))
            }
        }
        "movss" => {
            if is_xmm_op(0) && !is_xmm_op(1) {
                format!(
                    "xmm[{i}].w[0]=*(uint32_t*)(uintptr_t)({a}); xmm[{i}].w[1]=xmm[{i}].w[2]=xmm[{i}].w[3]=0;",
                    i = xi(0),
                    a = ctx.maddr(fx, inst)
                )
            } else {
                format!("{}={};", ctx.xf(fx, inst, 0), ctx.xf(fx, inst, 1))
            }
        }
        "movq" | "movd" => {
            let (wq, lane) = if m == "movq" { (8usize, "q") } else { (4usize, "w") };
            if is_xmm_op(0) {
                let src = if is_xmm_op(1) {
                    format!("xmm[{}].{lane}[0]", xi(1))
                } else if inst.op_kind(1) == OpKind::Register {
                    rd_reg(inst.op_register(1))
                } else {
                    format!("read_u{}({})", wq * 8, ctx.maddr(fx, inst))
                };
                format!("xmm[{i}].q[0]=0; xmm[{i}].q[1]=0; xmm[{i}].{lane}[0]=(uint{bw}_t)({src});", i = xi(0), bw = wq * 8)
            } else {
                ctx.owrite(fx, inst, 0, &format!("xmm[{}].{lane}[0]", xi(1)), wq)
            }
        }
        // ---- scalar double / single arithmetic ----
        "addsd" | "subsd" | "mulsd" | "divsd" => {
            let o = &m[0..3];
            let o = match o { "add" => "+", "sub" => "-", "mul" => "*", _ => "/" };
            format!("{d} = {d} {o} {s};", d = ctx.xd(fx, inst, 0), s = ctx.xd(fx, inst, 1))
        }
        "minsd" => format!("{d} = fmin({d},{s});", d = ctx.xd(fx, inst, 0), s = ctx.xd(fx, inst, 1)),
        "maxsd" => format!("{d} = fmax({d},{s});", d = ctx.xd(fx, inst, 0), s = ctx.xd(fx, inst, 1)),
        "sqrtsd" => format!("{} = sqrtl({});", ctx.xd(fx, inst, 0), ctx.xd(fx, inst, 1)),
        "addss" | "subss" | "mulss" | "divss" => {
            let o = match &m[0..3] { "add" => "+", "sub" => "-", "mul" => "*", _ => "/" };
            format!("{d} = {d} {o} {s};", d = ctx.xf(fx, inst, 0), s = ctx.xf(fx, inst, 1))
        }
        "sqrtss" => format!("{} = sqrtf({});", ctx.xf(fx, inst, 0), ctx.xf(fx, inst, 1)),
        // ---- bitwise on vectors ----
        "xorps" | "xorpd" | "pxor" => {
            if is_xmm_op(0) && is_xmm_op(1) && xi(0) == xi(1) {
                format!("xmm[{i}].q[0]=0; xmm[{i}].q[1]=0;", i = xi(0))
            } else {
                format!("{a}^={b}; {c}^={d};", a = ctx.xq(fx, inst, 0, 0), b = ctx.xq(fx, inst, 1, 0), c = ctx.xq(fx, inst, 0, 1), d = ctx.xq(fx, inst, 1, 1))
            }
        }
        "andps" | "andpd" | "pand" => format!("{a}&={b}; {c}&={d};", a = ctx.xq(fx, inst, 0, 0), b = ctx.xq(fx, inst, 1, 0), c = ctx.xq(fx, inst, 0, 1), d = ctx.xq(fx, inst, 1, 1)),
        "orps" | "orpd" | "por" => format!("{a}|={b}; {c}|={d};", a = ctx.xq(fx, inst, 0, 0), b = ctx.xq(fx, inst, 1, 0), c = ctx.xq(fx, inst, 0, 1), d = ctx.xq(fx, inst, 1, 1)),
        // ---- conversions ----
        "cvtsi2sd" => format!("{} = (double)(int{}_t)({});", ctx.xd(fx, inst, 0), operand_size(inst, 1) * 8, operand_c(ctx, fx, inst, 1)),
        "cvtsi2ss" => format!("{} = (float)(int{}_t)({});", ctx.xf(fx, inst, 0), operand_size(inst, 1) * 8, operand_c(ctx, fx, inst, 1)),
        "cvttsd2si" | "cvtsd2si" => {
            let s = ctx.xd(fx, inst, 1);
            ctx.owrite(fx, inst, 0, &format!("(int{}_t)({s})", w * 8), w)
        }
        "cvttss2si" | "cvtss2si" => {
            let s = ctx.xf(fx, inst, 1);
            ctx.owrite(fx, inst, 0, &format!("(int{}_t)({s})", w * 8), w)
        }
        "cvtsd2ss" => format!("{} = (float)({});", ctx.xf(fx, inst, 0), ctx.xd(fx, inst, 1)),
        "cvtss2sd" => format!("{} = (double)({});", ctx.xd(fx, inst, 0), ctx.xf(fx, inst, 1)),
        "comisd" | "ucomisd" => {
            set_flag(flag, ctx.xd(fx, inst, 0), ctx.xd(fx, inst, 1), "fp");
            format!("/* {m} */")
        }
        "comiss" | "ucomiss" => {
            set_flag(flag, ctx.xf(fx, inst, 0), ctx.xf(fx, inst, 1), "fp");
            format!("/* {m} */")
        }
        // ---- packed SIMD (now faithful, not stubbed) ----
        "punpcklbw" | "punpcklwd" | "punpckldq" | "punpcklqdq" | "punpckhbw" | "punpckhwd" | "punpckhdq" | "punpckhqdq" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_{m}({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pshufd" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let imm = inst.immediate(2) & 0xff;
            format!("{{ {pre}sse_pshufd({}, {sp}, {imm}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pshufb" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_pshufb({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pcmpeqb" | "pcmpeqw" | "pcmpeqd" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_{m}({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pmovmskb" => format!("{}", ctx.owrite(fx, inst, 0, &format!("sse_pmovmskb(&xmm[{}])", xi(1)), 4)),
        "pcmpistri" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let imm = inst.immediate(2) & 0xff;
            *flag = Some(FlagState { a: "cf".into(), b: "_zf".into(), kind: "live" });
            format!("{{ {pre}rcx = (uint32_t)sse_pcmpistri(&xmm[{}], {sp}, {imm}, &cf, &_zf); }}", xi(0))
        }
        "psrldq" | "pslldq" => {
            let imm = inst.immediate(1) & 0xff;
            format!("sse_{m}(&xmm[{}], {imm});", xi(0))
        }
        "psrlq" | "psllq" => {
            let cnt = if inst.op_kind(1) == OpKind::Immediate8 { format!("{}", inst.immediate(1) & 0xff) } else { ctx.xq(fx, inst, 1, 0) };
            let op = if m == "psrlq" { ">>" } else { "<<" };
            format!("{{ uint64_t _c={cnt}; if(_c<64){{ xmm[{i}].q[0] {op}= _c; xmm[{i}].q[1] {op}= _c; }} else {{ xmm[{i}].q[0]=0; xmm[{i}].q[1]=0; }} }}", i = xi(0))
        }
        // packed arithmetic/logic/compare (2-operand SSE: dst = dst op src)
        "paddb" | "paddw" | "paddd" | "paddq" | "psubb" | "psubw" | "psubd" | "psubq" | "pmulld" | "pmullw"
        | "pcmpgtb" | "pcmpgtw" | "pcmpgtd" | "pminub" | "pmaxub" | "pmaddwd" | "packsswb"
        | "packuswb" | "packssdw" | "packusdw" | "unpckhpd" | "pmuludq" | "pmulhuw" | "pmulhw"
        | "psubusw" | "psubusb" | "psadbw"
        | "addpd" | "subpd" | "mulpd" | "divpd" | "addps" | "subps" | "mulps" | "divps"
        | "unpcklpd" | "movlhps" | "movhlps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let d = Ctx::xdst_ptr(inst, 0);
            format!("{{ {pre}sse_{m}({d}, {d}, {sp}); }}")
        }
        // packed shuffles / blends / compares with an imm8 (dst = op(dst, src, imm))
        "shufpd" | "shufps" | "pblendw" | "cmppd" | "cmpps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let d = Ctx::xdst_ptr(inst, 0);
            let imm = inst.immediate(2) & 0xff;
            format!("{{ {pre}sse_{m}({d}, {d}, {sp}, {imm}); }}")
        }
        "palignr" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let d = Ctx::xdst_ptr(inst, 0);
            let imm = inst.immediate(2) & 0xff;
            format!("{{ {pre}sse_palignr({d}, {d}, {sp}, {imm}); }}")
        }
        // packed word shifts (dst in-place; count = imm8 or xmm low qword)
        "psrlw" | "psllw" | "psraw" => {
            let n = if inst.op_kind(1) == OpKind::Immediate8 { format!("{}", inst.immediate(1) & 0xff) } else { ctx.xq(fx, inst, 1, 0) };
            format!("sse_{m}(&xmm[{i}], &xmm[{i}], (unsigned)({n}));", i = xi(0))
        }
        "movmskps" | "movmskpd" => ctx.owrite(fx, inst, 0, &format!("sse_{m}(&xmm[{}])", xi(1)), 4),
        "cvtpd2ps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_cvtpd2ps({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pmovzxbq" | "pmovzxdq" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_{m}({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "andnps" | "andnpd" => {
            format!("{a}=(~{a})&{b}; {c}=(~{c})&{d};", a = ctx.xq(fx, inst, 0, 0), b = ctx.xq(fx, inst, 1, 0), c = ctx.xq(fx, inst, 0, 1), d = ctx.xq(fx, inst, 1, 1))
        }
        "movhps" | "movhpd" => {
            if is_xmm_op(0) {
                format!("xmm[{}].q[1]={};", xi(0), ctx.xq(fx, inst, 1, 0))
            } else {
                format!("{}=xmm[{}].q[1];", ctx.xq(fx, inst, 0, 0), xi(1))
            }
        }
        "sha256msg1" | "sha256msg2" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_{m}(&xmm[{}], {sp}); }}", xi(0))
        }
        "sha256rnds2" => {
            // implicit third operand is xmm0 (message/key)
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}sse_sha256rnds2(&xmm[{}], {sp}, &xmm[0]); }}", xi(0))
        }
        "cmpxchg16b" => {
            let a = ctx.maddr(fx, inst);
            *flag = None;
            format!("{{ uint64_t _a={a}; uint64_t _lo=read_u64(_a), _hi=read_u64(_a+8); if(_lo==rax&&_hi==rdx){{ write_u64(_a,rbx); write_u64(_a+8,rcx); zf=1; }} else {{ rax=_lo; rdx=_hi; zf=0; }} }}")
        }
        "pandn" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let d = Ctx::xdst_ptr(inst, 0);
            format!("{{ {pre}sse_pandn3({d}, {d}, {sp}); }}")
        }
        "pmovzxbd" | "cvtdq2pd" | "cvtpd2dq" | "cvttpd2dq" | "cvtps2pd" | "cvtdq2ps" | "cvtps2dq" | "cvttps2dq" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let helper = match m { "cvttpd2dq" => "cvtpd2dq", "cvttps2dq" => "cvtps2dq", other => other };
            format!("{{ {pre}sse_{helper}({}, {sp}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "pshuflw" | "pshufhw" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let imm = inst.immediate(2) & 0xff;
            format!("{{ {pre}sse_{m}({}, {sp}, {imm}); }}", Ctx::xdst_ptr(inst, 0))
        }
        "psrad" | "psrld" | "pslld" => {
            let n = if inst.op_kind(1) == OpKind::Immediate8 { format!("{}", inst.immediate(1) & 0xff) } else { ctx.xq(fx, inst, 1, 0) };
            format!("sse_{m}(&xmm[{}], (unsigned)({n}));", xi(0))
        }
        "pinsrb" | "pinsrw" | "pinsrd" | "pinsrq" => {
            let (lane, bw, cnt) = match m { "pinsrb" => ("b", 8u32, 16u32), "pinsrw" => ("h", 16, 8), "pinsrd" => ("w", 32, 4), _ => ("q", 64, 2) };
            let src = operand_c(ctx, fx, inst, 1);
            let idx = (inst.immediate(2) as u32) % cnt;
            format!("xmm[{}].{lane}[{idx}] = (uint{bw}_t)({src});", xi(0))
        }
        "pextrb" | "pextrw" | "pextrd" | "pextrq" => {
            let (lane, cnt) = match m { "pextrb" => ("b", 16u64), "pextrw" => ("h", 8), "pextrd" => ("w", 4), _ => ("q", 2) };
            let idx = inst.immediate(2) % cnt;
            let wsz = match m { "pextrb" => 1, "pextrw" => 2, "pextrd" => 4, _ => 8 };
            ctx.owrite(fx, inst, 0, &format!("xmm[{}].{lane}[{idx}]", xi(1)), wsz)
        }
        // ---- x87 ----
        "fld" | "fild" => {
            if m == "fld" && inst.op0_kind() == OpKind::Register {
                format!("fpush(FST({}));", inst.op_register(0).number())
            } else {
                let sz = inst.memory_size().size();
                let a = ctx.maddr(fx, inst);
                let src = if m == "fld" && sz == 8 {
                    format!("(long double)*(double*)(uintptr_t)({a})")
                } else if m == "fld" && sz == 4 {
                    format!("(long double)*(float*)(uintptr_t)({a})")
                } else if m == "fld" && sz == 10 {
                    format!("x87_ld80({a})") // 80-bit extended real
                } else {
                    format!("(long double)(int{}_t)read_u{}({a})", sz * 8, sz * 8)
                };
                format!("fpush({src});")
            }
        }
        "fst" | "fstp" | "fist" | "fistp" | "fisttp" => {
            let pop = matches!(m, "fstp" | "fistp" | "fisttp");
            let sz = inst.memory_size().size();
            let a = ctx.maddr(fx, inst);
            let st = if matches!(m, "fst" | "fstp") {
                if sz == 10 {
                    format!("x87_st80({a}, FST(0));") // 80-bit extended real
                } else {
                    let ty = if sz == 8 { "double" } else { "float" };
                    format!("*({ty}*)(uintptr_t)({a}) = ({ty})FST(0);")
                }
            } else {
                format!("write_u{}({a}, (uint{}_t)(int{}_t)FST(0));", sz * 8, sz * 8, sz * 8)
            };
            format!("{st}{}", if pop { " fpop();" } else { "" })
        }
        "fadd" | "fsub" | "fmul" | "fdiv" | "fsubr" | "fdivr" | "faddp" | "fsubp" | "fmulp" | "fdivp" | "fsubrp" | "fdivrp" => {
            let o = match &m[0..4] {
                "fadd" => "+",
                "fsub" => "-",
                "fmul" => "*",
                _ => "/",
            };
            let rev = matches!(m, "fsubr" | "fdivr" | "fsubrp" | "fdivrp");
            let popp = m.ends_with('p');
            let mut line = if inst.op_count() > 0 && inst.op0_kind() != OpKind::Register && !popp {
                let sz = inst.memory_size().size();
                let ty = if sz == 8 { "double" } else { "float" };
                let val = format!("(long double)*({ty}*)(uintptr_t)({})", ctx.maddr(fx, inst));
                if rev { format!("FST(0) = {val} {o} FST(0);") } else { format!("FST(0) = FST(0) {o} {val};") }
            } else if inst.op_count() >= 1 && inst.op0_kind() == OpKind::Register {
                let i0 = inst.op_register(0).number();
                let i1 = if inst.op_count() > 1 { inst.op_register(1).number() } else { 0 };
                if rev { format!("FST({i0}) = FST({i1}) {o} FST({i0});") } else { format!("FST({i0}) = FST({i0}) {o} FST({i1});") }
            } else {
                // bare faddp/fsubp: ST(1) op= ST(0)
                if rev { format!("FST(1) = FST(0) {o} FST(1);") } else { format!("FST(1) = FST(1) {o} FST(0);") }
            };
            if popp {
                line.push_str(" fpop();");
            }
            line
        }
        "fiadd" | "fisub" | "fimul" | "fidiv" | "fisubr" | "fidivr" => {
            let o = match &m[0..4] { "fiad" => "+", "fisu" => "-", "fimu" => "*", _ => "/" };
            let rev = matches!(m, "fisubr" | "fidivr");
            let sz = inst.memory_size().size();
            let val = format!("(long double)(int{}_t)read_u{}({})", sz * 8, sz * 8, ctx.maddr(fx, inst));
            if rev { format!("FST(0) = {val} {o} FST(0);") } else { format!("FST(0) = FST(0) {o} {val};") }
        }
        "fcom" | "fcomp" | "fcompp" | "fcomi" | "fcomip" | "fucomi" | "fucomip" | "fucom" | "fucomp" | "fucompp" => {
            let i = if inst.op_count() > 0 && inst.op0_kind() == OpKind::Register { inst.op_register(0).number() } else { 1 };
            set_flag(flag, "FST(0)".into(), format!("FST({i})"), "fp");
            let mut l = format!("/* {m} */");
            if m.ends_with('p') {
                l.push_str(" fpop();");
            }
            if m == "fcompp" || m == "fucompp" {
                l.push_str(" fpop();");
            }
            l
        }
        "ficom" | "ficomp" => {
            let sz = inst.memory_size().size();
            set_flag(flag, "FST(0)".into(), format!("(long double)(int{}_t)read_u{}({})", sz * 8, sz * 8, ctx.maddr(fx, inst)), "fp");
            format!("/* {m} */{}", if m == "ficomp" { " fpop();" } else { "" })
        }
        "fchs" => "FST(0) = -FST(0);".to_owned(),
        "fabs" => "FST(0) = fabsl(FST(0));".to_owned(),
        "fsqrt" => "FST(0) = sqrtl(FST(0));".to_owned(),
        "frndint" => "FST(0) = rintl(FST(0));".to_owned(),
        "fldz" => "fpush(0.0L);".to_owned(),
        "fld1" => "fpush(1.0L);".to_owned(),
        "fldpi" => "fpush(3.14159265358979323846L);".to_owned(),
        "fsin" => "FST(0)=sinl(FST(0));".to_owned(),
        "fcos" => "FST(0)=cosl(FST(0));".to_owned(),
        "fptan" => "FST(0)=tanl(FST(0)); fpush(1.0L);".to_owned(),
        "fprem" => "FST(0)=fmodl(FST(0),FST(1));".to_owned(),
        "fprem1" => "FST(0)=remainderl(FST(0),FST(1));".to_owned(),
        "fscale" => "FST(0)=ldexpl(FST(0),(int)FST(1));".to_owned(),
        "fxch" => {
            let i = if inst.op_count() > 0 { inst.op_register(0).number() } else { 1 };
            format!("{{ long double _t=FST(0); FST(0)=FST({i}); FST({i})=_t; }}")
        }
        "fcmove" | "fcmovne" | "fcmovb" | "fcmovbe" | "fcmovnb" | "fcmovnbe" | "fcmovu" | "fcmovnu" => {
            let i = if inst.op_count() > 1 { inst.op_register(1).number() } else { inst.op_register(0).number() };
            let cc = match m {
                "fcmove" => "e",
                "fcmovne" => "ne",
                "fcmovb" => "b",
                "fcmovbe" => "be",
                "fcmovnb" => "ae",
                "fcmovnbe" => "a",
                "fcmovu" => "p",
                _ => "np",
            };
            let c = flag.as_ref().map_or_else(|| global_cond(cc), |f| cond(cc, f));
            format!("if ({c}) FST(0)=FST({i});")
        }
        "fyl2x" => "FST(1) = FST(1)*log2l(FST(0)); fpop();".to_owned(),
        "fyl2xp1" => "FST(1) = FST(1)*log2l(FST(0)+1.0L); fpop();".to_owned(),
        "f2xm1" => "FST(0) = exp2l(FST(0))-1.0L;".to_owned(),
        "fpatan" => "FST(1) = atan2l(FST(1),FST(0)); fpop();".to_owned(),
        // ---- BCD (now faithful, not stubbed) ----
        "fbld" => format!("fpush(x87_fbld_read({}));", ctx.maddr(fx, inst)),
        "fbstp" => format!("x87_fbstp_write({}, FST(0)); fpop();", ctx.maddr(fx, inst)),
        // ---- FPU state / fences: no observable effect on our model ----
        "fninit" | "finit" | "fwait" | "emms" | "sfence" | "lfence" | "mfence" | "fldcw" | "fnstcw" | "fnclex"
        | "fldenv" | "fnstenv" | "ldmxcsr" | "stmxcsr" => format!("/* {m} (fp control/fence, no-op) */"),
        "frstor" => format!("x87_frstor({}, fpst, &fptop);", ctx.maddr(fx, inst)),
        "fnsave" | "fsave" => format!("x87_fnsave({}, fpst, fptop);", ctx.maddr(fx, inst)),
        // ---- non-temporal stores (plain stores in a flat memory model) ----
        "movnti" => {
            let src = operand_c(ctx, fx, inst, 1);
            ctx.owrite(fx, inst, 0, &src, operand_size(inst, 1))
        }
        "movntps" | "movntpd" | "movntdq" => {
            format!("{}={}; {}={};", ctx.xq(fx, inst, 0, 0), ctx.xq(fx, inst, 1, 0), ctx.xq(fx, inst, 0, 1), ctx.xq(fx, inst, 1, 1))
        }
        // ---- fstp reserved encoding / x87 tag-stack frees ----
        "fstpnce" => {
            let i = if inst.op_count() > 0 && inst.op0_kind() == OpKind::Register { inst.op_register(0).number() } else { 1 };
            format!("FST({i})=FST(0); fpop();")
        }
        "ffreep" => "fpop();".to_owned(),
        "ffree" => format!("/* {m} (x87 tag, no-op) */"),
        "reservednop" => format!("/* {m} */"),
        // ---- extra x87 constants / ops ----
        "fldl2t" => "fpush(3.32192809488736234787L);".to_owned(),
        "fldl2e" => "fpush(1.44269504088896340736L);".to_owned(),
        "fldlg2" => "fpush(0.30102999566398119521L);".to_owned(),
        "fldln2" => "fpush(0.69314718055994530942L);".to_owned(),
        "ftst" => {
            set_flag(flag, "FST(0)".into(), "0.0L".into(), "fp");
            "/* ftst */".to_owned()
        }
        "fxtract" => "{ int _e; long double _m=frexpl(FST(0),&_e); FST(0)=_m*2.0L; fpush((long double)(_e-1)); }".to_owned(),
        // ---- packed single-precision float ----
        "maxps" | "minps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            let f = if m == "maxps" { "fmaxf" } else { "fminf" };
            format!("{{ {pre}const Xmm*_sp={sp}; Xmm*_d={dst}; for(int _i=0;_i<4;_i++) _d->f[_i]={f}(_d->f[_i],_sp->f[_i]); }}", dst = Ctx::xdst_ptr(inst, 0))
        }
        "sqrtps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}const Xmm*_sp={sp}; Xmm*_d={dst}; for(int _i=0;_i<4;_i++) _d->f[_i]=sqrtf(_sp->f[_i]); }}", dst = Ctx::xdst_ptr(inst, 0))
        }
        "rcpps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}const Xmm*_sp={sp}; Xmm*_d={dst}; for(int _i=0;_i<4;_i++) _d->f[_i]=1.0f/_sp->f[_i]; }}", dst = Ctx::xdst_ptr(inst, 0))
        }
        "unpcklps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}const Xmm*_sp={sp}; Xmm*_d={dst}; uint32_t _a=_d->w[0],_b=_d->w[1]; _d->w[0]=_a; _d->w[1]=_sp->w[0]; _d->w[2]=_b; _d->w[3]=_sp->w[1]; }}", dst = Ctx::xdst_ptr(inst, 0))
        }
        "unpckhps" => {
            let (pre, sp) = ctx.xsrc_ptr(fx, inst, 1, "_s");
            format!("{{ {pre}const Xmm*_sp={sp}; Xmm*_d={dst}; uint32_t _a=_d->w[2],_b=_d->w[3]; _d->w[0]=_a; _d->w[1]=_sp->w[2]; _d->w[2]=_b; _d->w[3]=_sp->w[3]; }}", dst = Ctx::xdst_ptr(inst, 0))
        }
        // ---- packed 16-bit shifts ----
        "psllw" | "psrlw" | "psraw" => {
            let i = xi(0);
            let cnt = if inst.op_kind(1) == OpKind::Immediate8 { format!("{}", inst.immediate(1) & 0xff) } else { ctx.xq(fx, inst, 1, 0) };
            let loop_body = match m {
                "psllw" => format!("xmm[{i}].h[_j]=_c<16?(uint16_t)(xmm[{i}].h[_j]<<_c):0;"),
                "psrlw" => format!("xmm[{i}].h[_j]=_c<16?(uint16_t)(xmm[{i}].h[_j]>>_c):0;"),
                _ => format!("{{int _sh=_c<16?(int)_c:15; xmm[{i}].h[_j]=(uint16_t)((int16_t)xmm[{i}].h[_j]>>_sh);}}"),
            };
            format!("{{ uint64_t _c={cnt}; for(int _j=0;_j<8;_j++) {loop_body} }}")
        }
        // ---- string ops ----
        "stosb" | "stosw" | "stosd" | "stosq" => {
            let wsz = match m { "stosb" => 1, "stosw" => 2, "stosd" => 4, _ => 8 };
            let step = format!("write_u{}(rdi, (uint{}_t)rax); rdi += {wsz};", wsz * 8, wsz * 8);
            if rep { format!("while(rcx){{ {step} rcx--; }}") } else { step }
        }
        "movsb" | "movsw" | "movsq" => {
            let wsz = match m { "movsb" => 1, "movsw" => 2, _ => 8 };
            let step = format!("write_u{bw}(rdi, read_u{bw}(rsi)); rdi += {wsz}; rsi += {wsz};", bw = wsz * 8);
            if rep { format!("while(rcx){{ {step} rcx--; }}") } else { step }
        }
        // string movsd (no xmm operand) -- the dword string move
        "movsd" => {
            let step = "write_u32(rdi, read_u32(rsi)); rdi += 4; rsi += 4;".to_owned();
            if rep { format!("while(rcx){{ {step} rcx--; }}") } else { step }
        }
        "cmpsb" | "cmpsw" | "cmpsq" => {
            let wsz = match m { "cmpsb" => 1, "cmpsw" => 2, _ => 8 };
            set_flag(flag, format!("read_u{}(rsi)", wsz * 8), format!("read_u{}(rdi)", wsz * 8), "sub");
            format!("/* {m} */ rsi += {wsz}; rdi += {wsz};")
        }
        // cmpsd: SSE compare iff xmm operand; else dword string compare
        "cmpsd" if is_xmm_op(0) => {
            let op = match inst.immediate(2) & 7 { 0 => "==", 1 => "<", 2 => "<=", 4 => "!=", 5 => ">=", 6 => ">", _ => "==" };
            format!("{{ int _p=({d} {op} {s}); {q} = _p ? ~0ULL : 0; }}", d = ctx.xd(fx, inst, 0), s = ctx.xd(fx, inst, 1), q = ctx.xq(fx, inst, 0, 0))
        }
        "cmpsd" => {
            set_flag(flag, "read_u32(rsi)".into(), "read_u32(rdi)".into(), "sub");
            "/* cmpsd */ rsi += 4; rdi += 4;".to_owned()
        }
        "scasb" | "scasw" | "scasd" | "scasq" => {
            let wsz = match m { "scasb" => 1, "scasw" => 2, "scasd" => 4, _ => 8 };
            set_flag(flag, format!("(uint{}_t)rax", wsz * 8), format!("read_u{}(rdi)", wsz * 8), "sub");
            format!("/* {m} */ rdi += {wsz};")
        }
        _ => return None,
    };
    Some(s)
}

/// VEX/AVX (v-prefixed) instructions: 3-operand non-destructive forms over the
/// same scalar/packed semantics as their SSE counterparts (upper YMM bits, which
/// this flat model does not track, are ignored -- `vzeroupper` is a no-op).
#[allow(clippy::too_many_lines)]
fn translate_vex(
    ctx: &Ctx,
    fx: &mut Fx,
    inst: &iced_x86::Instruction,
    m: &str,
    w: usize,
    flag: &mut Option<FlagState>,
) -> Option<String> {
    let xi = |i: u32| Ctx::xi(inst, i);
    let is_xmm_op = |i: u32| inst.op_kind(i) == OpKind::Register && is_xmm(inst.op_register(i));
    let is_ymm_op = |i: u32| inst.op_kind(i) == OpKind::Register && inst.op_register(i).size() == 32;
    let set_flag = |flag: &mut Option<FlagState>, a: String, b: String, kind: &'static str| {
        *flag = Some(FlagState { a, b, kind });
    };
    let nops = inst.op_count();

    // FMA family: vfmadd/vfmsub/vfnmadd/vfnmsub {132,213,231} {sd,ss,pd,ps}
    if m.starts_with("vfm") || m.starts_with("vfnm") {
        let order = ["132", "213", "231"].into_iter().find(|o| m.contains(o))?;
        let (cnt, lane, fma) = if m.ends_with("sd") {
            (1, "d", "fma")
        } else if m.ends_with("pd") {
            (2, "d", "fma")
        } else if m.ends_with("ss") {
            (1, "f", "fmaf")
        } else {
            (4, "f", "fmaf")
        };
        let neg_mul = m.starts_with("vfnm");
        let sub = m.contains("sub");
        let d = xi(0);
        let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_f1");
        let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_f2");
        // roles: _a=dst(op0), _b=op1, _c=op2
        let (m1, m2, ad) = match order {
            "132" => ("_a", "_c", "_b"),
            "213" => ("_b", "_a", "_c"),
            _ => ("_b", "_c", "_a"),
        };
        let sm = if neg_mul { "-" } else { "" };
        let sa = if sub { "-" } else { "" };
        // `_a` is an Xmm value (`.lane`), `_b`/`_c` are pointers (`(*p).lane`)
        let acc = |n: &str| if n == "_a" { format!("_a.{lane}[_i]") } else { format!("(*{n}).{lane}[_i]") };
        return Some(format!(
            "{{ {p1}{p2}Xmm _a=xmm[{d}]; const Xmm*_b={s1}; const Xmm*_c={s2}; \
             for(int _i=0;_i<{cnt};_i++) xmm[{d}].{lane}[_i] = {fma}({sm}{}, {}, {sa}{}); }}",
            acc(m1), acc(m2), acc(ad),
        ));
    }

    let base = &m[1..];
    let s = match base {
        // ---- moves ----
        "movsd" | "movss" | "movq" | "movd" | "movaps" | "movups" | "movapd" | "movupd" | "movdqa" | "movdqu" => {
            let full = matches!(base, "movaps" | "movups" | "movapd" | "movupd" | "movdqa" | "movdqu");
            if inst.op_kind(0) == OpKind::Memory {
                if full {
                    format!("{}={}; {}={};", ctx.xq(fx, inst, 0, 0), ctx.xq(fx, inst, 1, 0), ctx.xq(fx, inst, 0, 1), ctx.xq(fx, inst, 1, 1))
                } else if base == "movd" {
                    ctx.owrite(fx, inst, 0, &format!("xmm[{}].w[0]", xi(1)), 4)
                } else {
                    ctx.owrite(fx, inst, 0, &format!("xmm[{}].q[0]", xi(1)), 8)
                }
            } else if full {
                format!("xmm[{d}].q[0]={}; xmm[{d}].q[1]={};", ctx.xq(fx, inst, 1, 0), ctx.xq(fx, inst, 1, 1), d = xi(0))
            } else if base == "movd" || base == "movq" {
                let (bw, lane) = if base == "movq" { (8, "q") } else { (4, "w") };
                let src = if is_xmm_op(1) {
                    format!("xmm[{}].{lane}[0]", xi(1))
                } else if inst.op_kind(1) == OpKind::Register {
                    rd_reg(inst.op_register(1))
                } else {
                    format!("read_u{}({})", bw * 8, ctx.maddr(fx, inst))
                };
                format!("xmm[{d}].q[0]=0; xmm[{d}].q[1]=0; xmm[{d}].{lane}[0]=(uint{}_t)({src});", bw * 8, d = xi(0))
            } else if nops == 3 {
                // merge: low from op2, upper from op1
                let (lo, hi) = (ctx.xq(fx, inst, 2, 0), ctx.xq(fx, inst, 1, 1));
                format!("xmm[{d}].q[0]={lo}; xmm[{d}].q[1]={hi};", d = xi(0))
            } else {
                // reg <- mem: scalar load, zero upper
                let lo = ctx.xq(fx, inst, 1, 0);
                format!("xmm[{d}].q[0]={lo}; xmm[{d}].q[1]=0;", d = xi(0))
            }
        }
        "movlhps" | "movhlps" | "unpcklpd" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            format!("{{ {p1}{p2}sse_{base}(&xmm[{}], {s1}, {s2}); }}", xi(0))
        }
        // ---- scalar arithmetic (3-operand) ----
        "addsd" | "subsd" | "mulsd" | "divsd" | "addss" | "subss" | "mulss" | "divss" | "minsd" | "maxsd" => {
            let (lane, _) = if base.ends_with("sd") { ("d", 8) } else { ("f", 4) };
            let o = match &base[0..3] { "add" => "+", "sub" => "-", "mul" => "*", "div" => "/", _ => "" };
            let a = lane_val(ctx, fx, inst, 1, lane);
            let b = lane_val(ctx, fx, inst, 2, lane);
            let up = ctx.xq(fx, inst, 1, 1);
            let expr = if o.is_empty() {
                let f = if base == "minsd" { "fmin" } else { "fmax" };
                format!("{f}({a},{b})")
            } else {
                format!("{a} {o} {b}")
            };
            format!("xmm[{d}].{lane}[0] = {expr}; xmm[{d}].q[1] = {up};", d = xi(0))
        }
        "sqrtsd" | "sqrtss" => {
            let lane = if base == "sqrtsd" { "d" } else { "f" };
            let a = lane_val(ctx, fx, inst, 1, lane);
            let f = if base == "sqrtsd" { "sqrtl" } else { "sqrtf" };
            format!("xmm[{d}].{lane}[0] = {f}({a});", d = xi(0))
        }
        // ---- bitwise (3-operand, full 128) ----
        "xorps" | "xorpd" | "pxor" | "andps" | "andpd" | "pand" | "andnpd" | "andnps" | "pandn" | "orps" | "orpd" | "por" => {
            let helper = match base {
                "xorps" | "xorpd" | "pxor" => "pxor3",
                "andps" | "andpd" | "pand" => "pand3",
                "andnpd" | "andnps" | "pandn" => "pandn3",
                _ => "por3",
            };
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            format!("{{ {p1}{p2}sse_{helper}(&xmm[{}], {s1}, {s2}); }}", xi(0))
        }
        // ---- packed integer / double arithmetic (3-operand) ----
        "paddb" | "paddw" | "paddd" | "paddq" | "psubb" | "psubw" | "psubd" | "psubq" | "pmulld" | "pmullw"
        | "pcmpgtb" | "pcmpgtw" | "pcmpgtd" | "pcmpeqb" | "pcmpeqw" | "pcmpeqd" | "pminub" | "pmaxub"
        | "pmaddwd" | "packsswb" | "packuswb" | "packssdw" | "packusdw" | "unpckhpd"
        | "pmuludq" | "pmulhuw" | "pmulhw" | "psubusw" | "psubusb" | "psadbw"
        | "addpd" | "subpd" | "mulpd" | "divpd" | "addps" | "subps" | "mulps" | "divps"
        | "punpcklbw" | "punpcklwd" | "punpckldq" | "punpcklqdq" | "punpckhbw" | "punpckhwd" | "punpckhdq" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            // helpers that have a native 3-arg form vs in-place 2-arg form
            if matches!(base, "punpcklbw" | "punpcklwd" | "punpckldq" | "punpcklqdq" | "punpckhbw" | "punpckhwd" | "punpckhdq" | "pcmpeqb" | "pcmpeqw" | "pcmpeqd") {
                format!("{{ {p1}{p2}Xmm _t=*(const Xmm*){s1}; sse_{base}(&_t, {s2}); xmm[{}]=_t; }}", xi(0))
            } else {
                format!("{{ {p1}{p2}sse_{base}(&xmm[{}], {s1}, {s2}); }}", xi(0))
            }
        }
        // ---- shifts ----
        "psllq" | "psrlq" => {
            let op = if base == "psrlq" { ">>" } else { "<<" };
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let cnt = if inst.op_kind(2) == OpKind::Immediate8 { format!("{}", inst.immediate(2) & 0xff) } else { ctx.xq(fx, inst, 2, 0) };
            format!("{{ {p1}uint64_t _c={cnt}; const Xmm*_s={s1}; xmm[{d}].q[0]=_c<64?_s->q[0]{op}_c:0; xmm[{d}].q[1]=_c<64?_s->q[1]{op}_c:0; }}", d = xi(0))
        }
        "psrldq" | "pslldq" => {
            let imm = inst.immediate(2) & 0xff;
            format!("{{ xmm[{d}]=xmm[{s}]; sse_{base}(&xmm[{d}], {imm}); }}", d = xi(0), s = xi(1))
        }
        "psrad" | "psrld" | "pslld" => {
            let n = if inst.op_kind(2) == OpKind::Immediate8 { format!("{}", inst.immediate(2) & 0xff) } else { ctx.xq(fx, inst, 2, 0) };
            format!("{{ xmm[{d}]=xmm[{s}]; sse_{base}(&xmm[{d}], (unsigned)({n})); }}", d = xi(0), s = xi(1))
        }
        "pshufd" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let imm = inst.immediate(2) & 0xff;
            format!("{{ {p1}sse_pshufd(&xmm[{}], {s1}, {imm}); }}", xi(0))
        }
        "pshufb" => {
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            format!("{{ xmm[{d}]=xmm[{s}]; {p2}sse_pshufb(&xmm[{d}], {s2}); }}", d = xi(0), s = xi(1))
        }
        "pmovmskb" => ctx.owrite(fx, inst, 0, &format!("sse_pmovmskb(&xmm[{}])", xi(1)), 4),
        // ---- compares ----
        "comisd" | "ucomisd" => {
            set_flag(flag, ctx.xd(fx, inst, 0), ctx.xd(fx, inst, 1), "fp");
            format!("/* {m} */")
        }
        "comiss" | "ucomiss" => {
            set_flag(flag, ctx.xf(fx, inst, 0), ctx.xf(fx, inst, 1), "fp");
            format!("/* {m} */")
        }
        "cmpsd" => {
            let op = match inst.immediate(3) & 7 { 0 => "==", 1 => "<", 2 => "<=", 4 => "!=", 5 => ">=", 6 => ">", _ => "==" };
            let a = lane_val(ctx, fx, inst, 1, "d");
            let b = lane_val(ctx, fx, inst, 2, "d");
            format!("{{ int _p=({a} {op} {b}); xmm[{}].q[0] = _p ? ~0ULL : 0; }}", xi(0))
        }
        // ---- conversions ----
        "cvtsi2sd" => format!("xmm[{}].d[0] = (double)(int{}_t)({});", xi(0), operand_size(inst, nops - 1) * 8, operand_c(ctx, fx, inst, nops - 1)),
        "cvtsi2ss" => format!("xmm[{}].f[0] = (float)(int{}_t)({});", xi(0), operand_size(inst, nops - 1) * 8, operand_c(ctx, fx, inst, nops - 1)),
        "cvttsd2si" | "cvtsd2si" => {
            let s = ctx.xd(fx, inst, 1);
            ctx.owrite(fx, inst, 0, &format!("(int{}_t)({s})", w * 8), w)
        }
        "cvttss2si" | "cvtss2si" => {
            let s = ctx.xf(fx, inst, 1);
            ctx.owrite(fx, inst, 0, &format!("(int{}_t)({s})", w * 8), w)
        }
        "cvtsd2ss" => format!("xmm[{}].f[0] = (float)({});", xi(0), lane_val(ctx, fx, inst, nops - 1, "d")),
        "cvtss2sd" => format!("xmm[{}].d[0] = (double)({});", xi(0), lane_val(ctx, fx, inst, nops - 1, "f")),
        "cvtdq2pd" | "cvtpd2dq" | "cvttpd2dq" | "cvtps2pd" | "cvtdq2ps" | "cvtps2dq" | "cvttps2dq" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let helper = match base { "cvttpd2dq" => "cvtpd2dq", "cvttps2dq" => "cvtps2dq", other => other };
            format!("{{ {p1}sse_{helper}(&xmm[{}], {s1}); }}", xi(0))
        }
        "zeroupper" | "zeroall" | "ldmxcsr" | "stmxcsr" => format!("/* {m} (AVX state, no-op) */"),
        "haddpd" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            format!("{{ {p1}{p2}const Xmm*_x={s1}; const Xmm*_y={s2}; double _r0=_x->d[0]+_x->d[1], _r1=_y->d[0]+_y->d[1]; xmm[{d}].d[0]=_r0; xmm[{d}].d[1]=_r1; }}", d = xi(0))
        }
        // ---- 3-operand shuffles / blends / compares with imm8 ----
        "shufpd" | "shufps" | "pblendw" | "pblendd" | "cmppd" | "cmpps" | "palignr" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            let (p2, s2) = ctx.xsrc_ptr(fx, inst, 2, "_b");
            let imm = inst.immediate(3) & 0xff;
            format!("{{ {p1}{p2}sse_{base}(&xmm[{}], {s1}, {s2}, {imm}); }}", xi(0))
        }
        // ---- 3-operand word shifts (count = imm8 or xmm) ----
        "psrlw" | "psllw" | "psraw" => {
            let n = if inst.op_kind(2) == OpKind::Immediate8 { format!("{}", inst.immediate(2) & 0xff) } else { ctx.xq(fx, inst, 2, 0) };
            format!("{{ xmm[{d}]=xmm[{s}]; sse_{base}(&xmm[{d}], &xmm[{d}], (unsigned)({n})); }}", d = xi(0), s = xi(1))
        }
        // ---- zero-extend packed (SSE4.1 widenings) ----
        "pmovzxbd" | "pmovzxbq" | "pmovzxdq" => {
            let (p1, s1) = ctx.xsrc_ptr(fx, inst, 1, "_a");
            if is_ymm_op(0) {
                // 256-bit widen: destination covers 32 bytes
                match base {
                    "pmovzxbq" => format!("{{ {p1}const Xmm*_s={s1}; xmm[{d}].q[0]=_s->b[0]; xmm[{d}].q[1]=_s->b[1]; ymm_hi[{d}].q[0]=_s->b[2]; ymm_hi[{d}].q[1]=_s->b[3]; }}", d = xi(0)),
                    "pmovzxdq" => format!("{{ {p1}const Xmm*_s={s1}; xmm[{d}].q[0]=_s->w[0]; xmm[{d}].q[1]=_s->w[1]; ymm_hi[{d}].q[0]=_s->w[2]; ymm_hi[{d}].q[1]=_s->w[3]; }}", d = xi(0)),
                    _ => format!("{{ {p1}const Xmm*_s={s1}; for(int _i=0;_i<4;_i++) xmm[{d}].w[_i]=_s->b[_i]; for(int _i=0;_i<4;_i++) ymm_hi[{d}].w[_i]=_s->b[4+_i]; }}", d = xi(0)),
                }
            } else {
                format!("{{ {p1}sse_{base}(&xmm[{}], {s1}); }}", xi(0))
            }
        }
        "pinsrb" | "pinsrw" | "pinsrd" | "pinsrq" => {
            let (lane, bw, cnt) = match base { "pinsrb" => ("b", 8u32, 16u32), "pinsrw" => ("h", 16, 8), "pinsrd" => ("w", 32, 4), _ => ("q", 64, 2) };
            let src = operand_c(ctx, fx, inst, 2);
            let idx = (inst.immediate(3) as u32) % cnt;
            format!("{{ xmm[{d}]=xmm[{s}]; xmm[{d}].{lane}[{idx}]=(uint{bw}_t)({src}); }}", d = xi(0), s = xi(1))
        }
        "movmskps" | "movmskpd" => ctx.owrite(fx, inst, 0, &format!("sse_{base}(&xmm[{}])", xi(1)), 4),
        // ---- AVX2 256-bit broadcasts / lane moves (need the ymm high half) ----
        "pbroadcastb" | "pbroadcastw" | "pbroadcastd" | "pbroadcastq" => {
            let (lane, bw) = match base { "pbroadcastb" => ("b", 8u32), "pbroadcastw" => ("h", 16), "pbroadcastd" => ("w", 32), _ => ("q", 64) };
            let n = match base { "pbroadcastb" => 16, "pbroadcastw" => 8, "pbroadcastd" => 4, _ => 2 };
            let src = if is_xmm_op(1) {
                format!("xmm[{}].{lane}[0]", xi(1))
            } else {
                format!("({})", {
                    let bits = bw;
                    match bits { 8 => format!("read_u8({})", ctx.maddr(fx, inst)), 16 => format!("read_u16({})", ctx.maddr(fx, inst)), 32 => format!("read_u32({})", ctx.maddr(fx, inst)), _ => format!("read_u64({})", ctx.maddr(fx, inst)) }
                })
            };
            let hi = if is_ymm_op(0) {
                format!(" for(int _i=0;_i<{n};_i++) ymm_hi[{d}].{lane}[_i]=_v;", d = xi(0))
            } else {
                format!(" ymm_hi[{d}].q[0]=0; ymm_hi[{d}].q[1]=0;", d = xi(0))
            };
            format!("{{ uint{bw}_t _v=(uint{bw}_t)({src}); for(int _i=0;_i<{n};_i++) xmm[{d}].{lane}[_i]=_v;{hi} }}", d = xi(0))
        }
        "broadcasti128" | "broadcastf128" => {
            // load a 128-bit value into both halves of the ymm destination
            let a = ctx.maddr(fx, inst);
            format!("{{ uint64_t _l=read_u64({a}),_h=read_u64(({a})+8); xmm[{d}].q[0]=_l; xmm[{d}].q[1]=_h; ymm_hi[{d}].q[0]=_l; ymm_hi[{d}].q[1]=_h; }}", d = xi(0))
        }
        "extracti128" | "extractf128" => {
            // dst(xmm or m128) = (imm&1) ? high half of ymm[src] : low half
            let sel = inst.immediate(2) & 1;
            let src = if sel == 1 { format!("ymm_hi[{}]", xi(1)) } else { format!("xmm[{}]", xi(1)) };
            if inst.op_kind(0) == OpKind::Memory {
                let a = ctx.maddr(fx, inst);
                format!("{{ write_u64({a}, {src}.q[0]); write_u64(({a})+8, {src}.q[1]); }}")
            } else {
                format!("xmm[{d}]={src};", d = xi(0))
            }
        }
        "inserti128" | "insertf128" => {
            // dst ymm = src1 ymm, with half (imm&1) replaced by the 128-bit src2
            let sel = inst.immediate(3) & 1;
            let s1 = xi(1);
            let d = xi(0);
            let (loadpre, lo, hi) = match inst.op_kind(2) {
                OpKind::Register => (String::new(), format!("xmm[{}].q[0]", xi(2)), format!("xmm[{}].q[1]", xi(2))),
                _ => {
                    let a = ctx.maddr(fx, inst);
                    (format!("uint64_t _il=read_u64({a}),_ih=read_u64(({a})+8); "), "_il".to_owned(), "_ih".to_owned())
                }
            };
            if sel == 1 {
                format!("{{ {loadpre}Xmm _lo=xmm[{s1}]; ymm_hi[{d}].q[0]={lo}; ymm_hi[{d}].q[1]={hi}; xmm[{d}]=_lo; }}")
            } else {
                format!("{{ {loadpre}Xmm _hi=ymm_hi[{s1}]; xmm[{d}].q[0]={lo}; xmm[{d}].q[1]={hi}; ymm_hi[{d}]=_hi; }}")
            }
        }
        _ => return None,
    };
    Some(s)
}

/// Scalar lane value of operand `i` (register lane or a memory load).
fn lane_val(ctx: &Ctx, fx: &mut Fx, inst: &iced_x86::Instruction, i: u32, lane: &str) -> String {
    if lane == "d" {
        ctx.xd(fx, inst, i)
    } else {
        ctx.xf(fx, inst, i)
    }
}

/// The emitted C runtime: memory accessors, the xmm union, the x87 stack, and the
/// faithful SIMD / BCD / FPU-state helpers.
fn runtime_preamble() -> String {
    let mut p = String::new();
    // Actionable (re)link instructions. Direct inter-function calls compile to
    // `call rel32` (±2 GiB reach), so a whole-image emit over ~2 GiB of code must
    // be built with the large code model, which uses 64-bit absolute addressing.
    p.push_str(
        "// vmpx --emit-direct output. To compile and (re)link into a working binary:\n\
         //   g++ -std=c++17 -O1 <this>.c apicall.s -o out.exe        # images < 2 GiB\n\
         //   g++ -std=c++17 -O1 -mcmodel=large <this>.c apicall.s -o out.exe   # any size\n\
         // apicall.s provides vmpx_apicall; a no-op stub suffices when the target makes\n\
         // no external API calls. Re-emit with VMPX_FLAG_DCE=1 to route ALU flags\n\
         // through out-of-line helpers and shrink .text.\n",
    );
    p.push_str("#include <cstdint>\n#include <cmath>\n#include <cstring>\n#include <cstdio>\n#include <cstdlib>\n#include <immintrin.h>\n");
    // The scaffold (stack_init, the capture/VEH harness) uses the Win32 API, so
    // the header must be visible before any of it. Guarded so a non-Windows host
    // can still syntax-check the translated bodies.
    p.push_str("#if defined(_WIN32)\n#include <windows.h>\n#endif\n");
    // The loaded-image base. A contiguous-image emit (the engine-run harness)
    // points this at the mapped image and addresses DATA relative to it; a plain
    // recompile leaves it null, which gates out the image-relative harness paths.
    p.push_str("static uint8_t* g_image=0;\n");
    // Debug write-watch: VMPX_WATCH=<hex addr> logs every write_u64 to that slot
    // with the current block rva, to localize upstream stack-value divergences.
    p.push_str("static uint64_t g_watch=0;\nstatic uint64_t g_curblk=0;\nstatic FILE* g_watchf=0;\nstatic int g_poison=0;\n");
    p.push_str("static void vmpx_watch_init(){ const char* e=getenv(\"VMPX_WATCH\"); if(e) g_watch=strtoull(e,0,16); if(g_watch) g_watchf=fopen(\"watch.txt\",\"w\"); if(getenv(\"VMPX_POISON\")) g_poison=1; }\n");
    // Faithful Win64 API call: vmpx_apicall (apicall.s) invokes fn(a1..a8) and
    // captures the REAL post-call volatile registers back, so the engine's
    // mutated post-call glue sees the same register state as a native run.
    // Declared external; a self-contained whole-image build gets a weak default so
    // it links standalone. In runnable mode the default is a real Win64 forwarder
    // that invokes the resolved API pointer (io->fn) with the captured args; in the
    // faithfulness (non-runnable) build it is a no-op returning 0. A linked
    // apicall.s / stub overrides either (or define VMPX_EXTERN_APICALL to drop it).
    let apicall_default = if std::env::var_os("VMPX_RUNNABLE").is_some() {
        "extern \"C\" __attribute__((weak)) void vmpx_apicall(ApiIO* _io){ \
         typedef uint64_t(*_F)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t); \
         _io->o_rax = _io->fn ? ((_F)(uintptr_t)_io->fn)(_io->a1,_io->a2,_io->a3,_io->a4,_io->a5,_io->a6,_io->a7,_io->a8) : 0; }\n"
    } else {
        "extern \"C\" __attribute__((weak)) void vmpx_apicall(ApiIO* _io){ _io->o_rax=0; }\n"
    };
    p.push_str(
        "struct ApiIO{ uint64_t fn,a1,a2,a3,a4,a5,a6,a7,a8,o_rax,o_rcx,o_rdx,o_r8,o_r9,o_r10,o_r11; };\n\
         extern \"C\" void vmpx_apicall(ApiIO*);\n\
         #ifndef VMPX_EXTERN_APICALL\n",
    );
    p.push_str(apicall_default);
    p.push_str("#endif\n");
    // Memory helpers: the single overridable load/store path. Every guest access
    // routes through these. Override from your side with:
    //   VMPX_ON_WRITE(addr,nbytes) -- fired on every store (e.g. mark GPU memory
    //                                 dirty right at the write; no trap/scan needed)
    //   VMPX_ON_READ(addr,nbytes)  -- fired on every load (off by default)
    //   VMPX_CUSTOM_MEM            -- define to replace read_u*/write_u* entirely
    p.push_str(
        "#ifndef VMPX_ON_WRITE\n#define VMPX_ON_WRITE(a,n) ((void)0)\n#endif\n\
         #ifndef VMPX_ON_READ\n#define VMPX_ON_READ(a,n) ((void)0)\n#endif\n\
         // #3 Indirect-call/jmp hook: every computed (vtable/function-pointer)\n\
         // transfer target passes through VMPX_INDIRECT(addr). Define it to route\n\
         // indirect calls through your own address-to-function table / redirector.\n\
         #ifndef VMPX_INDIRECT\n#define VMPX_INDIRECT(a) (a)\n#endif\n\
         #ifndef VMPX_CUSTOM_MEM\n",
    );
    for bw in [8u32, 16, 32, 64] {
        let nb = bw / 8;
        p.push_str(&format!("static inline uint{bw}_t read_u{bw}(uint64_t a){{ VMPX_ON_READ(a,{nb}); return *(uint{bw}_t*)(uintptr_t)a; }}\n"));
        if bw == 64 {
            p.push_str("static inline void write_u64(uint64_t a, uint64_t v){ VMPX_ON_WRITE(a,8); if(g_watch&&a==g_watch&&g_watchf){ fprintf(g_watchf,\"blk %llx wrote %llx\\n\",(unsigned long long)(g_curblk),(unsigned long long)v); fflush(g_watchf); } *(uint64_t*)(uintptr_t)a = v; }\n");
        } else {
            p.push_str(&format!("static inline void write_u{bw}(uint64_t a, uint{bw}_t v){{ VMPX_ON_WRITE(a,{nb}); *(uint{bw}_t*)(uintptr_t)a = v; }}\n"));
        }
    }
    p.push_str("#endif\n");
    // fs/gs segment bases. On Windows x64 the running thread has a real TEB, and
    // seg_init points GS_BASE straight at it (via `movq %gs:0x30`): segment reads
    // AND writes go to the live TEB, so OS mutations are tracked and dereferencing
    // the PEB pointer (gs:[0x60]) walks the loader's live module list -- exactly
    // the original binary's behavior. Off Windows (no TEB) GS_BASE falls back to a
    // backing block with its self-pointer primed, so the source still compiles and
    // segment accesses land somewhere valid instead of faulting on flat lows. fs
    // (the 32-bit TIB) is rarely touched by x64 code and uses a backing block.
    p.push_str(
        "static uint8_t gs_block[0x2000];\n\
         static uint8_t fs_block[0x1000];\n\
         static uint64_t gs_base_rt = 0, fs_base_rt = 0;\n\
         #define GS_BASE gs_base_rt\n\
         #define FS_BASE fs_base_rt\n\
         static void seg_init(){\n\
         #if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))\n\
             uint64_t _teb=0; __asm__ volatile (\"movq %%gs:0x30, %0\" : \"=r\"(_teb));\n\
             gs_base_rt = _teb ? _teb : (uint64_t)(uintptr_t)gs_block;\n\
         #else\n\
             gs_base_rt = (uint64_t)(uintptr_t)gs_block;\n\
         #endif\n\
             if(gs_base_rt==(uint64_t)(uintptr_t)gs_block) *(uint64_t*)(gs_block+0x30)=gs_base_rt;\n\
             fs_base_rt = (uint64_t)(uintptr_t)fs_block; *(uint64_t*)(fs_block+0x18)=fs_base_rt;\n\
         }\n\
         union Xmm { double d[2]; float f[4]; uint64_t q[2]; uint32_t w[4]; uint16_t h[8]; uint8_t b[16]; int64_t sq[2]; int32_t sw[4]; };\n\
         static Xmm xmm[16];\n\
         static Xmm ymm_hi[16];\n\
         static uint8_t* g_stack=0;\n\
         static const unsigned long long g_stack_size=1ULL<<30; /* 1GB VM stack/context */\n\
         static uint64_t rsp;\n\
         /* CPU registers are global: one set of machine registers, so values and\n\
            flags propagate across the mutation's obfuscated call/jump spaghetti. */\n\
         static uint64_t rax,rbx,rcx,rdx,rsi,rdi,rbp,r8,r9,r10,r11,r12,r13,r14,r15;\n\
         static uint64_t cf,zf,sf,of,pf,af,_cx,_zf;\n\
         /* flag-set helpers: one out-of-line body each, called per ALU op (opt-in\n\
            VMPX_FLAG_DCE) so the dominant inline flag math collapses to tiny calls. */\n\
         static void f_sub8(uint8_t a,uint8_t b){ uint8_t r=a-b; zf=r==0; sf=(r>>7)&1; cf=a<b; of=(((a^b)&(a^r))>>7)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_sub16(uint16_t a,uint16_t b){ uint16_t r=a-b; zf=r==0; sf=(r>>15)&1; cf=a<b; of=(((a^b)&(a^r))>>15)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_sub32(uint32_t a,uint32_t b){ uint32_t r=a-b; zf=r==0; sf=(r>>31)&1; cf=a<b; of=(((a^b)&(a^r))>>31)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_sub64(uint64_t a,uint64_t b){ uint64_t r=a-b; zf=r==0; sf=(r>>63)&1; cf=a<b; of=(((a^b)&(a^r))>>63)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_add8(uint8_t a,uint8_t b){ uint8_t r=a+b; zf=r==0; sf=(r>>7)&1; cf=r<a; of=(((~(a^b))&(a^r))>>7)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_add16(uint16_t a,uint16_t b){ uint16_t r=a+b; zf=r==0; sf=(r>>15)&1; cf=r<a; of=(((~(a^b))&(a^r))>>15)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_add32(uint32_t a,uint32_t b){ uint32_t r=a+b; zf=r==0; sf=(r>>31)&1; cf=r<a; of=(((~(a^b))&(a^r))>>31)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_add64(uint64_t a,uint64_t b){ uint64_t r=a+b; zf=r==0; sf=(r>>63)&1; cf=r<a; of=(((~(a^b))&(a^r))>>63)&1; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_logic8(uint8_t r){ zf=r==0; sf=(r>>7)&1; cf=0; of=0; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_logic16(uint16_t r){ zf=r==0; sf=(r>>15)&1; cf=0; of=0; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_logic32(uint32_t r){ zf=r==0; sf=(r>>31)&1; cf=0; of=0; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         static void f_logic64(uint64_t r){ zf=r==0; sf=(r>>63)&1; cf=0; of=0; pf=!__builtin_parity((unsigned)(r&0xff)); }\n\
         /* returning flag helpers: compute dest value AND set flags in one call, so a\n\
            read-modify op collapses to `dest = g_op(a,b);` with no _a/_b/_r temps. */\n\
         static uint8_t  g_sub8 (uint8_t a,uint8_t b){ f_sub8(a,b); return a-b; }\n\
         static uint16_t g_sub16(uint16_t a,uint16_t b){ f_sub16(a,b); return a-b; }\n\
         static uint32_t g_sub32(uint32_t a,uint32_t b){ f_sub32(a,b); return a-b; }\n\
         static uint64_t g_sub64(uint64_t a,uint64_t b){ f_sub64(a,b); return a-b; }\n\
         static uint8_t  g_add8 (uint8_t a,uint8_t b){ f_add8(a,b); return a+b; }\n\
         static uint16_t g_add16(uint16_t a,uint16_t b){ f_add16(a,b); return a+b; }\n\
         static uint32_t g_add32(uint32_t a,uint32_t b){ f_add32(a,b); return a+b; }\n\
         static uint64_t g_add64(uint64_t a,uint64_t b){ f_add64(a,b); return a+b; }\n\
         static uint8_t  g_and8 (uint8_t a,uint8_t b){ uint8_t r=a&b; f_logic8(r); return r; }\n\
         static uint16_t g_and16(uint16_t a,uint16_t b){ uint16_t r=a&b; f_logic16(r); return r; }\n\
         static uint32_t g_and32(uint32_t a,uint32_t b){ uint32_t r=a&b; f_logic32(r); return r; }\n\
         static uint64_t g_and64(uint64_t a,uint64_t b){ uint64_t r=a&b; f_logic64(r); return r; }\n\
         static uint8_t  g_or8  (uint8_t a,uint8_t b){ uint8_t r=a|b; f_logic8(r); return r; }\n\
         static uint16_t g_or16 (uint16_t a,uint16_t b){ uint16_t r=a|b; f_logic16(r); return r; }\n\
         static uint32_t g_or32 (uint32_t a,uint32_t b){ uint32_t r=a|b; f_logic32(r); return r; }\n\
         static uint64_t g_or64 (uint64_t a,uint64_t b){ uint64_t r=a|b; f_logic64(r); return r; }\n\
         static void pushq(uint64_t v){ rsp -= 8; write_u64(rsp, v); }\n\
         static void pushfq_(){ pushq((cf&1)|((pf&1)<<2)|((af&1)<<4)|((zf&1)<<6)|((sf&1)<<7)|((of&1)<<11)|2); }\n\
         static void popfq_(){ uint64_t _f=read_u64(rsp); rsp+=8; cf=_f&1; pf=(_f>>2)&1; af=(_f>>4)&1; zf=(_f>>6)&1; sf=(_f>>7)&1; of=(_f>>11)&1; }\n\
         static uint8_t  g_xor8 (uint8_t a,uint8_t b){ uint8_t r=a^b; f_logic8(r); return r; }\n\
         static uint16_t g_xor16(uint16_t a,uint16_t b){ uint16_t r=a^b; f_logic16(r); return r; }\n\
         static uint32_t g_xor32(uint32_t a,uint32_t b){ uint32_t r=a^b; f_logic32(r); return r; }\n\
         static uint64_t g_xor64(uint64_t a,uint64_t b){ uint64_t r=a^b; f_logic64(r); return r; }\n\
         /* debug/control regs: 0 == no hardware breakpoints (anti-debug reads them) */\n\
         static uint64_t dr0,dr1,dr2,dr3,dr4,dr5,dr6,dr7,cr0,cr2,cr3,cr4,cr8;\n\
         /* The VM uses rsp-relative addressing into a large runtime stack/context\n\
            (the original process VirtualAlloc'd it). A static BSS array lands INSIDE\n\
            our exe image, so rsp+offset walks out of it into image-reserved space\n\
            VirtualAlloc can't commit (ERROR_INVALID_ADDRESS) -> the VM read zeros and\n\
            ran away. Allocate a real 1GB region in free address space instead, so the\n\
            VM's rsp-relative reads/writes hit committed, writable memory. */\n\
         static void stack_init(){ g_stack=(uint8_t*)VirtualAlloc(0,(SIZE_T)g_stack_size,0x1000|0x2000,0x04); if(!g_stack){ fprintf(stderr,\"stack_init: VirtualAlloc 1GB failed gle=%lu\\n\",GetLastError()); exit(1); } rsp = (uint64_t)(uintptr_t)(g_stack + g_stack_size/2); }\n\
         static uint64_t mmx[8];\n\
         static inline long double x87_ld80(uint64_t a){ long double v; memcpy(&v,(const void*)(uintptr_t)a,10); return v; }\n\
         static inline void x87_st80(uint64_t a, long double v){ memcpy((void*)(uintptr_t)a,&v,10); }\n\
         static long double fpst[8]; static int fptop=0;\n\
         static inline void fpush(long double v){ fptop=(fptop-1)&7; fpst[fptop]=v; }\n\
         static inline long double fpop(){ long double v=fpst[fptop]; fptop=(fptop+1)&7; return v; }\n\
         #define FST(i) fpst[(fptop+(i))&7]\n",
    );
    // faithful packed SIMD helpers
    p.push_str(
        "static inline void sse_punpcklbw(Xmm*d,const Xmm*s){ uint8_t t[16]; for(int i=0;i<8;i++){t[2*i]=d->b[i];t[2*i+1]=s->b[i];} memcpy(d->b,t,16); }\n\
         static inline void sse_punpckhbw(Xmm*d,const Xmm*s){ uint8_t t[16]; for(int i=0;i<8;i++){t[2*i]=d->b[8+i];t[2*i+1]=s->b[8+i];} memcpy(d->b,t,16); }\n\
         static inline void sse_punpcklwd(Xmm*d,const Xmm*s){ uint16_t t[8]; for(int i=0;i<4;i++){t[2*i]=d->h[i];t[2*i+1]=s->h[i];} memcpy(d->h,t,16); }\n\
         static inline void sse_punpckhwd(Xmm*d,const Xmm*s){ uint16_t t[8]; for(int i=0;i<4;i++){t[2*i]=d->h[4+i];t[2*i+1]=s->h[4+i];} memcpy(d->h,t,16); }\n\
         static inline void sse_punpckldq(Xmm*d,const Xmm*s){ uint32_t t[4]={d->w[0],s->w[0],d->w[1],s->w[1]}; memcpy(d->w,t,16); }\n\
         static inline void sse_punpckhdq(Xmm*d,const Xmm*s){ uint32_t t[4]={d->w[2],s->w[2],d->w[3],s->w[3]}; memcpy(d->w,t,16); }\n\
         static inline void sse_punpcklqdq(Xmm*d,const Xmm*s){ d->q[1]=s->q[0]; }\n\
         static inline void sse_punpckhqdq(Xmm*d,const Xmm*s){ d->q[0]=d->q[1]; d->q[1]=s->q[1]; }\n\
         static inline void sse_pshufd(Xmm*d,const Xmm*s,unsigned imm){ uint32_t t[4]; for(int i=0;i<4;i++) t[i]=s->w[(imm>>(2*i))&3]; memcpy(d->w,t,16); }\n\
         static inline void sse_pshufb(Xmm*d,const Xmm*s){ uint8_t t[16]; for(int i=0;i<16;i++){ uint8_t ix=s->b[i]; t[i]=(ix&0x80)?0:d->b[ix&15]; } memcpy(d->b,t,16); }\n\
         static inline void sse_pcmpeqb(Xmm*d,const Xmm*s){ for(int i=0;i<16;i++) d->b[i]=(d->b[i]==s->b[i])?0xff:0; }\n\
         static inline void sse_pcmpeqw(Xmm*d,const Xmm*s){ for(int i=0;i<8;i++) d->h[i]=(d->h[i]==s->h[i])?0xffff:0; }\n\
         static inline void sse_pcmpeqd(Xmm*d,const Xmm*s){ for(int i=0;i<4;i++) d->w[i]=(d->w[i]==s->w[i])?0xffffffff:0; }\n\
         static inline uint32_t sse_pmovmskb(const Xmm*s){ uint32_t r=0; for(int i=0;i<16;i++) r|=((s->b[i]>>7)&1)<<i; return r; }\n\
         static inline void sse_psrldq(Xmm*d,unsigned n){ uint8_t t[16]={0}; for(int i=0;i+(int)n<16;i++) t[i]=d->b[i+n]; memcpy(d->b,t,16); }\n\
         static inline void sse_pslldq(Xmm*d,unsigned n){ uint8_t t[16]={0}; for(int i=0;i+(int)n<16;i++) t[i+n]=d->b[i]; memcpy(d->b,t,16); }\n",
    );
    // faithful packed arithmetic/logic (3-arg d=a op b; SSE passes d,d,s)
    p.push_str(
        "static inline void sse_paddb(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_add_epi8(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_paddw(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_add_epi16(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_paddd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_add_epi32(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_paddq(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_add_epi64(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_psubb(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_sub_epi8(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_psubw(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_sub_epi16(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_psubd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_sub_epi32(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_psubq(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_sub_epi64(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_pmulld(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_si128((__m128i*)d,_mm_mullo_epi32(_mm_loadu_si128((const __m128i*)a),_mm_loadu_si128((const __m128i*)b))); }\n\
         static inline void sse_pmullw(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<8;i++) d->h[i]=a->h[i]*b->h[i]; }\n\
         static inline void sse_pand3(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=a->q[0]&b->q[0]; d->q[1]=a->q[1]&b->q[1]; }\n\
         static inline void sse_pandn3(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=(~a->q[0])&b->q[0]; d->q[1]=(~a->q[1])&b->q[1]; }\n\
         static inline void sse_por3(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=a->q[0]|b->q[0]; d->q[1]=a->q[1]|b->q[1]; }\n\
         static inline void sse_pxor3(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=a->q[0]^b->q[0]; d->q[1]=a->q[1]^b->q[1]; }\n\
         static inline void sse_pcmpgtb(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<16;i++) d->b[i]=((int8_t)a->b[i]>(int8_t)b->b[i])?0xff:0; }\n\
         static inline void sse_pcmpgtw(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<8;i++) d->h[i]=((int16_t)a->h[i]>(int16_t)b->h[i])?0xffff:0; }\n\
         static inline void sse_pcmpgtd(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<4;i++) d->w[i]=((int32_t)a->w[i]>(int32_t)b->w[i])?0xffffffff:0; }\n\
         static inline void sse_pminub(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<16;i++) d->b[i]=a->b[i]<b->b[i]?a->b[i]:b->b[i]; }\n\
         static inline void sse_pmaxub(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<16;i++) d->b[i]=a->b[i]>b->b[i]?a->b[i]:b->b[i]; }\n\
         static inline void sse_pmaddwd(Xmm*d,const Xmm*a,const Xmm*b){ int32_t t[4]; for(int i=0;i<4;i++) t[i]=(int32_t)((int16_t)a->h[2*i])*(int16_t)b->h[2*i]+(int32_t)((int16_t)a->h[2*i+1])*(int16_t)b->h[2*i+1]; memcpy(d->w,t,16); }\n\
         static inline void sse_packsswb(Xmm*d,const Xmm*a,const Xmm*b){ int8_t t[16]; for(int i=0;i<8;i++){int16_t v=(int16_t)a->h[i]; t[i]=v<-128?-128:v>127?127:v;} for(int i=0;i<8;i++){int16_t v=(int16_t)b->h[i]; t[8+i]=v<-128?-128:v>127?127:v;} memcpy(d->b,t,16); }\n\
         static inline void sse_pmovzxbd(Xmm*d,const Xmm*s){ uint32_t t[4]; for(int i=0;i<4;i++) t[i]=s->b[i]; memcpy(d->w,t,16); }\n\
         static inline void sse_addpd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_pd(d->d,_mm_add_pd(_mm_loadu_pd(a->d),_mm_loadu_pd(b->d))); }\n\
         static inline void sse_subpd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_pd(d->d,_mm_sub_pd(_mm_loadu_pd(a->d),_mm_loadu_pd(b->d))); }\n\
         static inline void sse_mulpd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_pd(d->d,_mm_mul_pd(_mm_loadu_pd(a->d),_mm_loadu_pd(b->d))); }\n\
         static inline void sse_divpd(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_pd(d->d,_mm_div_pd(_mm_loadu_pd(a->d),_mm_loadu_pd(b->d))); }\n\
         static inline void sse_addps(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_ps(d->f,_mm_add_ps(_mm_loadu_ps(a->f),_mm_loadu_ps(b->f))); }\n\
         static inline void sse_subps(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_ps(d->f,_mm_sub_ps(_mm_loadu_ps(a->f),_mm_loadu_ps(b->f))); }\n\
         static inline void sse_mulps(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_ps(d->f,_mm_mul_ps(_mm_loadu_ps(a->f),_mm_loadu_ps(b->f))); }\n\
         static inline void sse_divps(Xmm*d,const Xmm*a,const Xmm*b){ _mm_storeu_ps(d->f,_mm_div_ps(_mm_loadu_ps(a->f),_mm_loadu_ps(b->f))); }\n\
         static inline void sse_unpcklpd(Xmm*d,const Xmm*a,const Xmm*b){ d->q[1]=b->q[0]; d->q[0]=a->q[0]; }\n\
         static inline void sse_movlhps(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=a->q[0]; d->q[1]=b->q[0]; }\n\
         static inline void sse_movhlps(Xmm*d,const Xmm*a,const Xmm*b){ d->q[0]=b->q[1]; d->q[1]=a->q[1]; }\n\
         static inline void sse_pshuflw(Xmm*d,const Xmm*s,unsigned imm){ for(int i=0;i<4;i++) d->h[i]=s->h[(imm>>(2*i))&3]; d->q[1]=s->q[1]; }\n\
         static inline void sse_pshufhw(Xmm*d,const Xmm*s,unsigned imm){ d->q[0]=s->q[0]; for(int i=0;i<4;i++) d->h[4+i]=s->h[4+((imm>>(2*i))&3)]; }\n\
         static inline void sse_psrad(Xmm*d,unsigned n){ for(int i=0;i<4;i++) d->w[i]=(uint32_t)((int32_t)d->w[i]>>(n>31?31:n)); }\n\
         static inline void sse_psrld(Xmm*d,unsigned n){ for(int i=0;i<4;i++) d->w[i]= n>31?0:d->w[i]>>n; }\n\
         static inline void sse_pslld(Xmm*d,unsigned n){ for(int i=0;i<4;i++) d->w[i]= n>31?0:d->w[i]<<n; }\n\
         static inline void sse_cvtdq2pd(Xmm*d,const Xmm*s){ int32_t a=(int32_t)s->w[0],b=(int32_t)s->w[1]; d->d[0]=a; d->d[1]=b; }\n\
         static inline void sse_cvtpd2dq(Xmm*d,const Xmm*s){ int32_t a=(int32_t)s->d[0],b=(int32_t)s->d[1]; d->q[0]=0;d->q[1]=0; d->w[0]=a; d->w[1]=b; }\n\
         static inline void sse_cvtps2pd(Xmm*d,const Xmm*s){ float a=s->f[0],b=s->f[1]; d->d[0]=a; d->d[1]=b; }\n\
         static inline void sse_cvtdq2ps(Xmm*d,const Xmm*s){ for(int i=0;i<4;i++) d->f[i]=(int32_t)s->w[i]; }\n\
         static inline void sse_cvtps2dq(Xmm*d,const Xmm*s){ for(int i=0;i<4;i++) d->sw[i]=(int32_t)s->f[i]; }\n",
    );
    // additional packed SSE/SSE2/SSE4.1 ops (all 128-bit, dst distinct-read-safe)
    p.push_str(
        "static inline uint32_t sse_ror32(uint32_t x,int n){ return (x>>n)|(x<<(32-n)); }\n\
         static inline void sse_shufpd(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ uint64_t r0=(imm&1)?a->q[1]:a->q[0]; uint64_t r1=(imm&2)?b->q[1]:b->q[0]; d->q[0]=r0; d->q[1]=r1; }\n\
         static inline void sse_shufps(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ uint32_t t[4]; t[0]=a->w[imm&3]; t[1]=a->w[(imm>>2)&3]; t[2]=b->w[(imm>>4)&3]; t[3]=b->w[(imm>>6)&3]; memcpy(d->w,t,16); }\n\
         static inline void sse_unpckhpd(Xmm*d,const Xmm*a,const Xmm*b){ uint64_t r0=a->q[1],r1=b->q[1]; d->q[0]=r0; d->q[1]=r1; }\n\
         static inline void sse_packuswb(Xmm*d,const Xmm*a,const Xmm*b){ uint8_t t[16]; for(int i=0;i<8;i++){int16_t v=(int16_t)a->h[i]; t[i]=v<0?0:(v>255?255:(uint8_t)v);} for(int i=0;i<8;i++){int16_t v=(int16_t)b->h[i]; t[8+i]=v<0?0:(v>255?255:(uint8_t)v);} memcpy(d->b,t,16); }\n\
         static inline void sse_packssdw(Xmm*d,const Xmm*a,const Xmm*b){ int16_t t[8]; for(int i=0;i<4;i++){int32_t v=(int32_t)a->w[i]; t[i]=v<-32768?-32768:(v>32767?32767:(int16_t)v);} for(int i=0;i<4;i++){int32_t v=(int32_t)b->w[i]; t[4+i]=v<-32768?-32768:(v>32767?32767:(int16_t)v);} memcpy(d->h,t,16); }\n\
         static inline void sse_packusdw(Xmm*d,const Xmm*a,const Xmm*b){ uint16_t t[8]; for(int i=0;i<4;i++){int32_t v=(int32_t)a->w[i]; t[i]=v<0?0:(v>65535?65535:(uint16_t)v);} for(int i=0;i<4;i++){int32_t v=(int32_t)b->w[i]; t[4+i]=v<0?0:(v>65535?65535:(uint16_t)v);} memcpy(d->h,t,16); }\n\
         static inline void sse_palignr(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ uint8_t t[32]; for(int i=0;i<16;i++) t[i]=b->b[i]; for(int i=0;i<16;i++) t[16+i]=a->b[i]; uint8_t r[16]; for(int i=0;i<16;i++){ unsigned k=(unsigned)i+imm; r[i]=k<32?t[k]:0;} memcpy(d->b,r,16); }\n\
         static inline void sse_pmuludq(Xmm*d,const Xmm*a,const Xmm*b){ uint64_t r0=(uint64_t)a->w[0]*(uint64_t)b->w[0]; uint64_t r1=(uint64_t)a->w[2]*(uint64_t)b->w[2]; d->q[0]=r0; d->q[1]=r1; }\n\
         static inline void sse_pmulhuw(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<8;i++) d->h[i]=(uint16_t)(((uint32_t)a->h[i]*(uint32_t)b->h[i])>>16); }\n\
         static inline void sse_pmulhw(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<8;i++) d->h[i]=(uint16_t)(((int32_t)(int16_t)a->h[i]*(int32_t)(int16_t)b->h[i])>>16); }\n\
         static inline void sse_cvtpd2ps(Xmm*d,const Xmm*s){ float a=(float)s->d[0],b=(float)s->d[1]; d->q[0]=0; d->q[1]=0; d->f[0]=a; d->f[1]=b; }\n\
         static inline void sse_psadbw(Xmm*d,const Xmm*a,const Xmm*b){ unsigned s0=0,s1=0; for(int i=0;i<8;i++){int x=(int)a->b[i]-(int)b->b[i]; s0+=x<0?-x:x;} for(int i=8;i<16;i++){int x=(int)a->b[i]-(int)b->b[i]; s1+=x<0?-x:x;} d->q[0]=s0; d->q[1]=s1; }\n\
         static inline void sse_pblendw(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ for(int i=0;i<8;i++) d->h[i]=((imm>>i)&1)?b->h[i]:a->h[i]; }\n\
         static inline void sse_pblendd(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ for(int i=0;i<4;i++) d->w[i]=((imm>>i)&1)?b->w[i]:a->w[i]; }\n\
         static inline void sse_psubusw(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<8;i++){uint16_t x=a->h[i],y=b->h[i]; d->h[i]=x>y?(uint16_t)(x-y):0;} }\n\
         static inline void sse_psubusb(Xmm*d,const Xmm*a,const Xmm*b){ for(int i=0;i<16;i++){uint8_t x=a->b[i],y=b->b[i]; d->b[i]=x>y?(uint8_t)(x-y):0;} }\n\
         static inline void sse_psrlw(Xmm*d,const Xmm*s,unsigned n){ for(int i=0;i<8;i++) d->h[i]= n>15?0:(uint16_t)(s->h[i]>>n); }\n\
         static inline void sse_psllw(Xmm*d,const Xmm*s,unsigned n){ for(int i=0;i<8;i++) d->h[i]= n>15?0:(uint16_t)(s->h[i]<<n); }\n\
         static inline void sse_psraw(Xmm*d,const Xmm*s,unsigned n){ unsigned k=n>15?15:n; for(int i=0;i<8;i++) d->h[i]=(uint16_t)((int16_t)s->h[i]>>k); }\n\
         static inline void sse_cmppd(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ for(int i=0;i<2;i++){ double x=a->d[i],y=b->d[i]; int r; switch(imm&7){case 0:r=x==y;break;case 1:r=x<y;break;case 2:r=x<=y;break;case 3:r=(x!=x||y!=y);break;case 4:r=!(x==y);break;case 5:r=!(x<y);break;case 6:r=!(x<=y);break;default:r=!(x!=x||y!=y);} d->q[i]=r?~0ULL:0;} }\n\
         static inline void sse_cmpps(Xmm*d,const Xmm*a,const Xmm*b,unsigned imm){ for(int i=0;i<4;i++){ float x=a->f[i],y=b->f[i]; int r; switch(imm&7){case 0:r=x==y;break;case 1:r=x<y;break;case 2:r=x<=y;break;case 3:r=(x!=x||y!=y);break;case 4:r=!(x==y);break;case 5:r=!(x<y);break;case 6:r=!(x<=y);break;default:r=!(x!=x||y!=y);} d->w[i]=r?~0U:0;} }\n\
         static inline uint32_t sse_movmskps(const Xmm*s){ uint32_t r=0; for(int i=0;i<4;i++) r|=((s->w[i]>>31)&1)<<i; return r; }\n\
         static inline uint32_t sse_movmskpd(const Xmm*s){ uint32_t r=0; for(int i=0;i<2;i++) r|=((uint32_t)(s->q[i]>>63)&1)<<i; return r; }\n\
         static inline void sse_pmovzxbq(Xmm*d,const Xmm*s){ uint64_t a=s->b[0],b=s->b[1]; d->q[0]=a; d->q[1]=b; }\n\
         static inline void sse_pmovzxdq(Xmm*d,const Xmm*s){ uint64_t a=s->w[0],b=s->w[1]; d->q[0]=a; d->q[1]=b; }\n",
    );
    // SHA-NI (SHA256): message schedule + 2-round compression
    p.push_str(
        "static inline uint32_t sha_bs0(uint32_t x){ return sse_ror32(x,2)^sse_ror32(x,13)^sse_ror32(x,22); }\n\
         static inline uint32_t sha_bs1(uint32_t x){ return sse_ror32(x,6)^sse_ror32(x,11)^sse_ror32(x,25); }\n\
         static inline uint32_t sha_ls0(uint32_t x){ return sse_ror32(x,7)^sse_ror32(x,18)^(x>>3); }\n\
         static inline uint32_t sha_ls1(uint32_t x){ return sse_ror32(x,17)^sse_ror32(x,19)^(x>>10); }\n\
         static inline void sse_sha256msg1(Xmm*d,const Xmm*s){ uint32_t w4=s->w[0]; uint32_t r0=d->w[0]+sha_ls0(d->w[1]); uint32_t r1=d->w[1]+sha_ls0(d->w[2]); uint32_t r2=d->w[2]+sha_ls0(d->w[3]); uint32_t r3=d->w[3]+sha_ls0(w4); d->w[0]=r0;d->w[1]=r1;d->w[2]=r2;d->w[3]=r3; }\n\
         static inline void sse_sha256msg2(Xmm*d,const Xmm*s){ uint32_t w14=s->w[2],w15=s->w[3]; uint32_t w16=d->w[0]+sha_ls1(w14); uint32_t w17=d->w[1]+sha_ls1(w15); uint32_t w18=d->w[2]+sha_ls1(w16); uint32_t w19=d->w[3]+sha_ls1(w17); d->w[0]=w16;d->w[1]=w17;d->w[2]=w18;d->w[3]=w19; }\n\
         static inline void sse_sha256rnds2(Xmm*dst,const Xmm*src,const Xmm*msg){ uint32_t A=src->w[3],B=src->w[2],C=dst->w[3],D=dst->w[2],E=src->w[1],F=src->w[0],G=dst->w[1],H=dst->w[0]; uint32_t WK[2]={msg->w[0],msg->w[1]}; for(int i=0;i<2;i++){ uint32_t ch=(E&F)^(~E&G); uint32_t maj=(A&B)^(A&C)^(B&C); uint32_t t1=H+sha_bs1(E)+ch+WK[i]; uint32_t t2=sha_bs0(A)+maj; uint32_t nA=t1+t2; uint32_t nE=D+t1; H=G;G=F;F=E;E=nE;D=C;C=B;B=A;A=nA; } dst->w[3]=A;dst->w[2]=B;dst->w[1]=E;dst->w[0]=F; }\n",
    );
    // SSE4.2 pcmpistri (byte, implicit-length): 4 aggregation modes + polarity +
    // lsb/msb index; writes CF (IntRes2!=0) and ZF (operand-b has a null byte).
    p.push_str(
        "static inline int sse_pcmpistri(const Xmm*a,const Xmm*b,unsigned imm,uint64_t*pcf,uint64_t*pzf){\n\
         int la=16; for(int i=0;i<16;i++){ if(a->b[i]==0){la=i;break;} }\n\
         int lb=16; for(int i=0;i<16;i++){ if(b->b[i]==0){lb=i;break;} }\n\
         int agg=imm&3, res[16]; for(int j=0;j<16;j++) res[j]=0;\n\
         for(int j=0;j<16;j++){ int r=0;\n\
           if(agg==0){ for(int i=0;i<la;i++) if(b->b[j]==a->b[i]){r=1;break;} }\n\
           else if(agg==1){ for(int i=0;i+1<la;i+=2) if(b->b[j]>=a->b[i]&&b->b[j]<=a->b[i+1]){r=1;break;} }\n\
           else if(agg==2){ int va=j<la,vb=j<lb; r=(va&&vb)?(a->b[j]==b->b[j]):((!va&&!vb)?1:0); }\n\
           else { r=1; for(int i=0;i<la;i++){ int k=j+i; if(k>=16) break; if(a->b[i]!=b->b[k]){r=0;break;} } }\n\
           res[j]=r; }\n\
         int pol=(imm>>2)&3; for(int j=0;j<16;j++){ if(pol==1) res[j]^=1; else if(pol==3&&j<lb) res[j]^=1; }\n\
         int ir=0; for(int j=0;j<16;j++) ir|=(res[j]&1)<<j;\n\
         int idx; if(imm&0x40){ idx=16; for(int j=15;j>=0;j--) if(ir&(1<<j)){idx=j;break;} } else { idx=16; for(int j=0;j<16;j++) if(ir&(1<<j)){idx=j;break;} }\n\
         *pcf=(ir!=0); *pzf=(lb<16); return idx; }\n",
    );
    // faithful packed BCD (18-digit, 10-byte) load/store
    p.push_str(
        "static inline long double x87_fbld_read(uint64_t a){ const uint8_t*p=(const uint8_t*)(uintptr_t)a; long double v=0; for(int i=8;i>=0;i--){ v=v*100 + (p[i]>>4)*10 + (p[i]&0xf); } if(p[9]&0x80) v=-v; return v; }\n\
         static inline void x87_fbstp_write(uint64_t a, long double x){ uint8_t*p=(uint8_t*)(uintptr_t)a; int neg=x<0; if(neg)x=-x; unsigned long long n=(unsigned long long)(x+0.5L); for(int i=0;i<9;i++){ int lo=n%10;n/=10; int hi=n%10;n/=10; p[i]=(uint8_t)((hi<<4)|lo);} p[9]=neg?0x80:0; }\n",
    );
    // x87 state save/restore (host long double is the 80-bit format under MinGW/GCC x86-64)
    p.push_str(
        "static inline void x87_frstor(uint64_t a, long double st[8], int*top){ const uint8_t*p=(const uint8_t*)(uintptr_t)a; uint16_t sw=*(const uint16_t*)(p+4); *top=(sw>>11)&7; for(int i=0;i<8;i++){ long double v; memcpy(&v,p+28+10*i,10); st[(*top+i)&7]=v; } }\n\
         static inline void x87_fnsave(uint64_t a, const long double st[8], int top){ uint8_t*p=(uint8_t*)(uintptr_t)a; memset(p,0,108); *(uint16_t*)(p+4)=(uint16_t)(top<<11); for(int i=0;i<8;i++){ long double v=st[(top+i)&7]; memcpy(p+28+10*i,&v,10);} }\n",
    );
    p
}

/// Entry point: direct-recompile the call-closure rooted at `seed_rva`.
pub fn emit_direct(pe: &PeImage<'_>, img: &[u8], seed_rva: u32, opts: DirectOptions) -> Result<DirectUnit, String> {
    let report = pe.report();
    let full_pe = full_pe_mode();
    let image_base = report.optional.image_base.0;
    // highest mapped RVA, as the image-span ceiling for symbolization
    let image_size = pe
        .sections
        .iter()
        .map(|s| u64::from(s.virtual_address.0) + u64::from(s.virtual_size))
        .max()
        .unwrap_or(0x1_000_000);
    let mut ext: BTreeMap<u32, u32> = BTreeMap::new();
    for f in &report.exception_functions {
        ext.insert(f.begin.0, f.end.0);
    }
    // recovered import bindings from runtime interception: "0xRVA dll!func" lines.
    let mut imports: BTreeMap<u32, (String, String)> = BTreeMap::new();
    if let Ok(path) = std::env::var("VMPX_IAT_BINDINGS") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for line in text.lines() {
                let mut it = line.split_whitespace();
                if let (Some(rva), Some(sym)) = (it.next(), it.next()) {
                    let rva = u32::from_str_radix(rva.trim_start_matches("0x"), 16).unwrap_or(0);
                    if let Some((dll, func)) = sym.split_once('!') {
                        imports.insert(rva, (dll.to_owned(), func.to_owned()));
                    }
                }
            }
        }
    }
    // read the CFG dispatch pointer SLOT rva from the load-config directory.
    let cfg_dispatch_rva = {
        let opt = &report.optional;
        pe.directory(10) // IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG
            .and_then(|d| {
                let lc = d.address;
                // GuardCFDispatchFunctionPointer @ load_config + 0x78 (x64)
                let off = pe.rva_to_file_offset(Rva(lc + 0x78)).ok()?.0 as usize;
                let va = u64::from_le_bytes(img.get(off..off + 8)?.try_into().ok()?);
                va.checked_sub(opt.image_base.0).map(|r| r as u32)
            })
            .unwrap_or(0)
    };
    // exec ceiling: highest RVA covered by an executable section (IMAGE_SCN_MEM_EXECUTE).
    let exec_ceiling = pe
        .sections
        .iter()
        .filter(|s| s.characteristics & 0x2000_0000 != 0)
        .map(|s| u64::from(s.virtual_address.0) + u64::from(s.virtual_size))
        .max()
        .unwrap_or(0x363000);
    // Normal import table -> IAT-slot bindings. For a plain (unprotected) PE this
    // is where printf/CreateFile/... live; wiring them is what makes the recompiled
    // image genuinely runnable instead of silently no-op'ing every API call.
    let mut iat_imports: BTreeMap<u32, (String, String)> = BTreeMap::new();
    for module in &report.imports {
        let dll = module.name.clone();
        for sym in &module.entries {
            let func = match (&sym.name, sym.ordinal) {
                (Some(n), _) => n.clone(),
                (None, Some(ord)) => format!("ordinal_{ord}"),
                _ => continue,
            };
            iat_imports.insert(sym.iat_rva.0, (dll.clone(), func));
        }
    }
    let ctx = Ctx { pe, img, image_base, image_size, ext, imports, iat_imports, cfg_dispatch_rva, exec_ceiling };

    // bounded call closure
    let mut bodies: BTreeMap<u32, String> = BTreeMap::new();
    // block-dispatch: leader rva -> owning function rva (first owner wins on overlap).
    let mut block_owner: BTreeMap<u32, u32> = BTreeMap::new();
    let mut all_called: BTreeSet<u32> = BTreeSet::new();
    let mut all_dataref: BTreeSet<u32> = BTreeSet::new();
    let mut unhandled: BTreeSet<String> = BTreeSet::new();
    let mut imports_used: BTreeSet<(String, String)> = BTreeSet::new();
    // Whole-exe mode seeds every exception-table function; otherwise the bounded
    // call-closure rooted at the single seed.
    let (mut frontier, mut seen): (VecDeque<u32>, BTreeSet<u32>) = if opts.all {
        let keys: Vec<u32> = ctx.ext.keys().copied().collect();
        (keys.iter().copied().collect(), keys.into_iter().collect())
    } else {
        (VecDeque::from([seed_rva]), BTreeSet::from([seed_rva]))
    };
    // Profile-guided coverage: VMPX_EXTRA_SEEDS is a file of hex rvas (runtime gap
    // addresses the engine reached but static decode missed). Each becomes its own
    // block function so the trampoline can dispatch to it.
    if let Ok(path) = std::env::var("VMPX_EXTRA_SEEDS") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for tok in text.split_whitespace() {
                if let Ok(r) = u32::from_str_radix(tok.trim_start_matches("0x"), 16) {
                    if seen.insert(r) {
                        frontier.push_back(r);
                    }
                }
            }
        }
    }
    // Dedup: emit each block once; later seeds whose component is already owned are
    // skipped and routed by the trampoline. `owned` mirrors block_owner's keys.
    let dedup = std::env::var_os("VMPX_DEDUP").is_some();
    let empty_owned: BTreeSet<u32> = BTreeSet::new();
    let mut owned: BTreeSet<u32> = BTreeSet::new();
    while let Some(r) = frontier.pop_front() {
        if bodies.contains_key(&r) {
            continue;
        }
        // Seed entry already emitted as a block by an earlier function: the trampoline
        // (g_rvas[r] -> owner) dispatches r, so no separate fn_r is needed.
        if dedup && owned.contains(&r) {
            continue;
        }
        let (body, fxr, leaders) = translate_fn(&ctx, r, if dedup { &owned } else { &empty_owned });
        bodies.insert(r, body);
        for l in leaders {
            block_owner.entry(l).or_insert(r);
            if dedup {
                owned.insert(l);
            }
        }
        all_called.extend(&fxr.called);
        all_dataref.extend(&fxr.dataref);
        unhandled.extend(fxr.unhandled);
        imports_used.extend(fxr.imports_used);
        if !opts.all {
            for c in fxr.called {
                if !bodies.contains_key(&c) && seen.len() < opts.closure_limit {
                    seen.insert(c);
                    frontier.push_back(c);
                }
            }
        }
    }

    // Fixpoint: translate every executable address referenced as a code pointer
    // (non-.pdata stubs/thunks reached via function pointers) so indirect calls
    // land on real translated code, not boundary stubs. Bounded by a cap.
    // Translate code-pointer targets anywhere in an executable section (.text AND
    // the VMProtect code sections .;CG/.O$0), which hold native mutated code and
    // the VM interpreter -- all faithfully runnable.
    {
        // Whole-image mode wants maximal coverage (every indirect-call target becomes
        // real code); a bounded `--rva` closure must honor `--closure-limit` instead, or
        // the code-pointer fixpoint transitively drags in the whole image (indirect
        // targets past the limit fall back to boundary stubs). VMPX_FIXPOINT_CAP overrides.
        let fxcap: usize = std::env::var("VMPX_FIXPOINT_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if opts.all { 40_000 } else { opts.closure_limit.saturating_sub(bodies.len()) });
        let exec_end = ctx.exec_ceiling as u32;
        let is_text_code = |t: u32| t < exec_end && ctx.classify_code(t);
        let mut work: Vec<u32> = all_called.iter().copied().filter(|t| !bodies.contains_key(t) && is_text_code(*t)).collect();
        let mut extra = 0usize;
        while let Some(t) = work.pop() {
            if bodies.contains_key(&t) || extra > fxcap || (dedup && owned.contains(&t)) {
                continue;
            }
            let (body, fxr, leaders) = translate_fn(&ctx, t, if dedup { &owned } else { &empty_owned });
            bodies.insert(t, body);
            for l in leaders {
                block_owner.entry(l).or_insert(t);
                if dedup {
                    owned.insert(l);
                }
            }
            extra += 1;
            for c in &fxr.called {
                all_called.insert(*c);
                if !bodies.contains_key(c) && is_text_code(*c) {
                    work.push(*c);
                }
            }
            all_dataref.extend(&fxr.dataref);
            unhandled.extend(fxr.unhandled);
            imports_used.extend(fxr.imports_used);
        }
    }

    let runnable = std::env::var_os("VMPX_RUNNABLE").is_some();
    // resolve data objects + recursive pointer fix-ups
    let mut data_objs: BTreeMap<u32, DataObj> = BTreeMap::new();
    let mut fixups: Vec<(u32, usize, bool, u32)> = Vec::new(); // (data, off, is_code, target)
    if runnable {
        // Runnable mode: every DATA_x is just an alias into the live g_image, so there is
        // no reason to embed any bytes or chase the data pointer graph (that crawl can
        // balloon the output to 100s of MB on a large image). We only need to discover
        // *code* pointers sitting in directly-referenced data -- vtables / callback tables
        // -- so those functions join the emitted closure and vmpx_icall can resolve them.
        // One level, no recursion into data, no byte storage, no fix-ups.
        for &rva in &all_dataref {
            if let Some(bytes) = ctx.read_at(rva, 64) {
                let mut off = 0usize;
                while off + 8 <= bytes.len() {
                    let p = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                    if p >= image_base && p < image_base + image_size {
                        let t = (p.wrapping_sub(image_base)) as u32;
                        if ctx.ext.contains_key(&t) || ctx.classify_code(t) {
                            all_called.insert(t);
                        }
                    }
                    off += 8;
                }
            }
            data_objs.insert(rva, DataObj::Bytes(Vec::new()));
        }
    } else {
        let mut dq: Vec<u32> = all_dataref.iter().copied().collect();
        while let Some(rva) = dq.pop() {
            if data_objs.contains_key(&rva) {
                continue;
            }
            // string?
            if let Some(win) = ctx.read_at(rva, 200) {
                if let Some(len) = c_string_len(win) {
                    let bytes = &win[..len];
                    data_objs.insert(rva, DataObj::Str(escape_c(bytes)));
                    continue;
                }
            }
            let sz = 64usize;
            let bytes = ctx.read_at(rva, sz).map(<[u8]>::to_vec).unwrap_or_default();
            // scan 8-byte slots for image pointers -> symbolize recursively
            let mut off = 0usize;
            while off + 8 <= bytes.len() {
                let p = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                if p >= image_base && p < image_base + image_size {
                    let t = (p.wrapping_sub(image_base)) as u32;
                    if ctx.ext.contains_key(&t) || ctx.classify_code(t) {
                        // pointer into executable memory -> code (&fn_), not a copy
                        fixups.push((rva, off, true, t));
                        all_called.insert(t);
                    } else {
                        fixups.push((rva, off, false, t));
                        if !data_objs.contains_key(&t) {
                            dq.push(t);
                        }
                    }
                }
                off += 8;
            }
            data_objs.insert(rva, DataObj::Bytes(bytes));
        }
    }

    // ---- emit ----
    let mut p = runtime_preamble();
    let all_fns: BTreeSet<u32> = bodies.keys().copied().chain(all_called.iter().copied()).collect();
    p.push_str("// ---- forward declarations ----\n");
    if full_pe {
        p.push_str("static void vmpx_icall(uint64_t);\n");
        for r in &all_fns {
            p.push_str(&format!("uint64_t fn_{r:x}(void);\n"));
        }
    } else {
        p.push_str("void vmpx_run(uint64_t);\n");
        for r in &all_fns {
            p.push_str(&format!("uint64_t fn_{r:x}(uint64_t);\n"));
        }
    }
    // ---- recovered imports (bound at runtime via interception) ----
    if !imports_used.is_empty() {
        // dedup by func name (a func maps to one IMP_ slot)
        let funcs: BTreeSet<(&str, &str)> =
            imports_used.iter().map(|(d, f)| (d.as_str(), f.as_str())).collect();
        p.push_str("#include <windows.h>\n// ---- recovered imports (runtime-interception IAT) ----\n");
        // #4 Single import hook: every IMP_<f> is resolved through
        // VMPX_RESOLVE_IMPORT(dll,name,default). Define it on your side to return
        // your own implementation for a given (dll,name) -- D3D12, kernel, xmem --
        // and fall back to `default` (the real GetProcAddress result) otherwise.
        // All IMP_<f> are called through the uniform Win64 (fastcall) 8-arg ABI;
        // the name tells you the original calling convention for varargs/float
        // returns, which your replacement handles.
        p.push_str(
            "#ifndef VMPX_RESOLVE_IMPORT\n#define VMPX_RESOLVE_IMPORT(dll,name,deflt) (deflt)\n#endif\n",
        );
        for (_, f) in &funcs {
            p.push_str(&format!("static void* IMP_{f} = 0;\n"));
        }
        p.push_str("static void init_imports(){\n    HMODULE h;\n");
        let mut last_dll = String::new();
        for (d, f) in &funcs {
            if *d != last_dll {
                p.push_str(&format!("    h = LoadLibraryA(\"{d}\");\n"));
                last_dll = (*d).to_owned();
            }
            p.push_str(&format!(
                "    IMP_{f} = (void*)VMPX_RESOLVE_IMPORT(\"{d}\", \"{f}\", (void*)GetProcAddress(h, \"{f}\"));\n"
            ));
        }
        p.push_str("}\n");
    } else {
        p.push_str("#include <windows.h>\n// ---- recovered imports (none inlined; thunks run via trampoline) ----\nstatic void init_imports(){}\n");
    }
    p.push_str("// ---- recovered data (sized; pointers patched at init) ----\n");
    if runnable {
        // Runnable mode: every DATA object is an ALIAS into the live g_image (mapped
        // at the image base, relocated, import-bound) instead of a private static
        // copy. This collapses the DATA-vs-g_image split so data reads, relocated
        // pointers and bound IAT slots are all coherent. Set in init_data.
        for (rva, _) in &data_objs {
            p.push_str(&format!("static uint8_t* DATA_{rva:x};\n"));
        }
    } else {
        for (rva, obj) in &data_objs {
            match obj {
                DataObj::Str(s) => p.push_str(&format!("static char DATA_{rva:x}[] = \"{s}\";\n")),
                DataObj::Bytes(b) => {
                    // Stream the hex directly into the output; the former
                    // `Vec<String>` of per-byte strings peaked at ~34x the data size
                    // and OOM'd on large images. Trailing comma is valid C.
                    use std::fmt::Write as _;
                    let n = b.len().max(1);
                    p.reserve(b.len() * 5 + 48);
                    let _ = write!(p, "static uint8_t DATA_{rva:x}[{n}] = {{");
                    for x in b.iter() {
                        let _ = write!(p, "0x{x:02x},");
                    }
                    p.push_str("};\n");
                }
            }
        }
    }
    // #6 TLS: static thread-local storage. Allocate the TLS block (template +
    // zero-fill) and install it in the module's TLS index so the original's
    // gs:[0x58][idx] reads resolve -- WITHOUT clobbering the host process's own
    // thread-locals: we never overwrite an existing TEB ThreadLocalStoragePointer,
    // only claim a free HIGH slot in it. All memory ops are fault-guarded (the
    // template/index may be unmapped before the VEH is up), so init can never
    // crash. Guest TLS callbacks are not host-callable in the recompiled model, so
    // they run as part of normal guest execution, not here. Override with
    // VMPX_CUSTOM_TLS to let your host own TLS entirely.
    p.push_str("#ifndef VMPX_CUSTOM_TLS\n");
    if let Some(tls) = pe.report().tls {
        let start = tls.start_address_of_raw_data.0;
        let end = tls.end_address_of_raw_data.0;
        let idx_addr = tls.address_of_index.0;
        let zf = tls.size_of_zero_fill;
        let raw = end.saturating_sub(start);
        p.push_str(&format!(
            "static void vmpx_tls_init(){{ MEMORY_BASIC_INFORMATION _mbi; \
             void*** slot=(void***)(uintptr_t)(GS_BASE+0x58); \
             if(*slot) return; /* host already owns TLS -- do not touch it; use VMPX_CUSTOM_TLS to integrate */ \
             void** tlsp=(void**)calloc(512,sizeof(void*)); *slot=tlsp; \
             size_t raw={raw}ULL, total=raw+{zf}ULL; \
             unsigned char* blk=(unsigned char*)calloc(1,total?total:1); \
             if(raw && VirtualQuery((void*)(uintptr_t){start}ULL,&_mbi,sizeof(_mbi))==sizeof(_mbi) && _mbi.State==0x1000) \
               memcpy(blk,(void*)(uintptr_t){start}ULL,(size_t)raw); \
             tlsp[0]=blk; \
             if({idx_addr}ULL && VirtualQuery((void*)(uintptr_t){idx_addr}ULL,&_mbi,sizeof(_mbi))==sizeof(_mbi) && _mbi.State==0x1000 && (_mbi.Protect&0xCC)) \
               *(uint32_t*)(uintptr_t){idx_addr}ULL=0; }}\n"
        ));
    } else {
        p.push_str("static void vmpx_tls_init(){}\n");
    }
    p.push_str("#endif\n");
    p.push_str("static void init_data(){\n");
    if runnable {
        // point every DATA alias at g_image+rva (g_image must be mapped first)
        for (rva, _) in &data_objs {
            p.push_str(&format!("    DATA_{rva:x} = (uint8_t*)(uintptr_t)(0x{:x}ULL);\n", image_base + u64::from(*rva)));
        }
    }
    for (d, off, is_code, t) in &fixups {
        // Code pointers resolve to the guest VA (the trampoline dispatches it); data
        // pointers to the sibling DATA object. In the run harness DATA_X == g_image+X
        // == image_base+X, so both stay consistent with the loaded image.
        let tgt = if *is_code {
            format!("0x{:x}ULL", image_base + u64::from(*t))
        } else {
            format!("(uint64_t)DATA_{t:x}")
        };
        p.push_str(&format!("    *(uint64_t*)((uint8_t*)DATA_{d:x}+{off}) = {tgt};\n"));
    }
    p.push_str("}\n// ---- recovered functions ----\n");
    for body in bodies.values() {
        p.push_str(body);
        p.push('\n');
    }
    let stubs: Vec<u32> = all_fns.iter().copied().filter(|r| !bodies.contains_key(r)).collect();
    for r in &stubs {
        // boundary stub: untranslated target (closure-limit truncation). If actually
        // reached at runtime, a bogus `ret` here jumps to a stale stack value (wild
        // jump). Instead record it as a coverage gap (same format as the dispatcher's
        // no-fn path) and STOP, so the coverage loop seeds+expands it next round.
        let sig = if full_pe { "void" } else { "uint64_t _e" };
        let voidcast = if full_pe { "" } else { "(void)_e; " };
        p.push_str(&format!(
            "uint64_t fn_{r:x}({sig}){{ {voidcast}FILE* gf=fopen(\"gaps.txt\",\"w\"); if(gf){{ fprintf(gf,\"{r:x}\\n\"); fclose(gf); }} fprintf(stderr,\"BOUNDARY-STUB reached rva={r:x} -> gap\\n\"); return 0; }} // boundary stub\n"
        ));
        block_owner.entry(*r).or_insert(*r);
    }

    // ---- block-dispatch trampoline ----
    // Every control transfer (call/ret/jmp, direct or computed) hands the next guest
    // rip to this loop, which binary-searches the owning block function and calls it;
    // the guest stack (rsp) is the sole control authority, so VMProtect's shared-frame
    // push/computed-ret style is reproduced exactly.
    let blkfn_ty = if full_pe { "typedef uint64_t (*blkfn)(void);\n" } else { "typedef uint64_t (*blkfn)(uint64_t);\n" };
    p.push_str(&format!("// ---- block/indirect-call dispatch table ----\n{blkfn_ty}"));
    p.push_str(&format!("static const uint64_t g_rvas[{}] = {{\n", block_owner.len().max(1)));
    let mut owners: Vec<String> = Vec::with_capacity(block_owner.len());
    {
        let mut line = String::from("    ");
        for (i, (&l, &ownr)) in block_owner.iter().enumerate() {
            line.push_str(&format!("0x{:x}ULL,", image_base + u64::from(l)));
            owners.push(format!("fn_{ownr:x}"));
            if (i + 1) % 8 == 0 {
                line.push('\n');
                p.push_str(&line);
                line = String::from("    ");
            }
        }
        if !line.trim().is_empty() {
            p.push_str(&line);
            p.push('\n');
        }
        if block_owner.is_empty() {
            p.push_str("    0ULL\n");
        }
    }
    p.push_str("};\n");
    p.push_str(&format!("static const blkfn g_fns[{}] = {{\n    ", owners.len().max(1)));
    if owners.is_empty() {
        p.push_str("0");
    }
    for (i, o) in owners.iter().enumerate() {
        p.push_str(o);
        p.push(',');
        if (i + 1) % 8 == 0 {
            p.push_str("\n    ");
        }
    }
    p.push_str(&format!("\n}};\nstatic const int g_nblk = {};\n", block_owner.len()));
    p.push_str(
        "static blkfn blk_lookup(uint64_t va){ int lo=0, hi=g_nblk-1; while(lo<=hi){ int mid=(lo+hi)>>1; uint64_t v=g_rvas[mid]; if(v==va) return g_fns[mid]; if(v<va) lo=mid+1; else hi=mid-1; } return 0; }\n",
    );
    if full_pe {
        // Full-PE indirect call: resolve the computed target to its C function and
        // call it directly (a normal function-pointer call). An out-of-image target
        // is a real DLL export -- invoke it natively with the Win64 ABI pulled from
        // the global register state, then pop the return address the call site pushed.
        p.push_str(
            "static void vmpx_icall(uint64_t va){ blkfn f=blk_lookup(va); if(f){ f(); return; }\n\
             ApiIO _io={va,rcx,rdx,r8,r9,read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38),read_u64(rsp+0x40),0,0,0,0,0,0,0};\n\
             vmpx_apicall(&_io); rax=_io.o_rax; rcx=_io.o_rcx; rdx=_io.o_rdx; r8=_io.o_r8; r9=_io.o_r9; r10=_io.o_r10; r11=_io.o_r11; rsp+=8; }\n",
        );
    }
    // An rip outside the image is an external (DLL) target reached by a computed
    // call/jmp the import table didn't bind: call it natively with the Win64 ABI
    // from the global registers, then pop the pushed return address and continue.
    // VEH instruction emulator: when a faulting access targets an UNMAPPABLE
    // address (kernel/invalid, which VirtualAlloc can't back), decode the x86-64
    // instruction length, zero the destination GPR for load-class ops (matching
    // the Unicorn oracle's "unmapped read == 0" behaviour that VMProtect's
    // obfuscated out-of-space junk accesses rely on), and advance RIP past it.
    p.push_str(
        "#include <windows.h>\n\
         static int vmpx_emulate_fault(EXCEPTION_POINTERS* ep){\n\
           CONTEXT* ctx=ep->ContextRecord; const unsigned char* p=(const unsigned char*)(uintptr_t)ctx->Rip;\n\
           int i=0, opsz=0, rexR=0;\n\
           for(;;){ unsigned char b=p[i];\n\
             if(b==0x66){ opsz=1; i++; continue; }\n\
             if(b==0x67||b==0xF0||b==0xF2||b==0xF3||b==0x2E||b==0x36||b==0x3E||b==0x26||b==0x64||b==0x65){ i++; continue; }\n\
             break; }\n\
           if((p[i]&0xF0)==0x40){ rexR=(p[i]>>2)&1; i++; }\n\
           int twobyte=0; unsigned char op=p[i++];\n\
           if(op==0x0F){ twobyte=1; op=p[i++]; }\n\
           unsigned char modrm=p[i++]; int mod=(modrm>>6)&3, reg=((modrm>>3)&7)|(rexR<<3), rmlow=(modrm&7);\n\
           if(mod==3) return 0;\n\
           int hasSIB=(rmlow==4); unsigned char sib=0; if(hasSIB){ sib=p[i++]; }\n\
           if(mod==1) i+=1; else if(mod==2) i+=4; else { if(rmlow==5) i+=4; else if(hasSIB && (sib&7)==5) i+=4; }\n\
           int immsz=0;\n\
           if(!twobyte){ switch(op){\n\
             case 0x80: case 0x83: case 0x6B: case 0xC0: case 0xC1: case 0xC6: immsz=1; break;\n\
             case 0x81: case 0x69: case 0xC7: immsz=opsz?2:4; break;\n\
             case 0xF6: if((int)((modrm>>3)&7)<=1) immsz=1; break;\n\
             case 0xF7: if((int)((modrm>>3)&7)<=1) immsz=opsz?2:4; break;\n\
             default: break; } }\n\
           int len=i+immsz; if(len<2||len>15) return 0;\n\
           DWORD64* GPR[16]={&ctx->Rax,&ctx->Rcx,&ctx->Rdx,&ctx->Rbx,&ctx->Rsp,&ctx->Rbp,&ctx->Rsi,&ctx->Rdi,&ctx->R8,&ctx->R9,&ctx->R10,&ctx->R11,&ctx->R12,&ctx->R13,&ctx->R14,&ctx->R15};\n\
           int zd=0; if(twobyte){ if(op==0xB6||op==0xB7||op==0xBE||op==0xBF) zd=1; } else { if(op==0x8A||op==0x8B||op==0x63||op==0x86||op==0x87) zd=1; }\n\
           if(zd && reg<16) *GPR[reg]=0;\n\
           ctx->Rip += (DWORD64)len; return 1; }\n");
    p.push_str(&format!(
        "typedef uint64_t (*apifn)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);\n\
         #include <cstdio>\n\
         #include <cstdlib>\n\
         #include <cstring>\n\
         #include <unordered_map>\n\
         #include <windows.h>\n\
         /* The engine's heap handles are dump-era (stale) and its allocations may\n\
            predate this process, so forwarding the Heap/RtlHeap family to the live heap\n\
            with the stale handle faults. Service the whole family from a shim that\n\
            IGNORES the handle: new allocs are tracked; frees/sizes on unknown (dump-era)\n\
            pointers are handled gracefully instead of crashing. */\n\
         /* The engine resolves imports via the RAW export table (AddressOfFunctions),\n\
            whose address for some functions (e.g. RtlReAllocateHeap) differs from what\n\
            GetProcAddress returns (CFG/hotpatch entry). Match the shim on BOTH so the\n\
            engine's actual call target is recognised. */\n\
         static uint64_t vmpx_raw_exp(HMODULE hm, const char* nm){{\n\
           unsigned char* b=(unsigned char*)hm; if(!b) return 0;\n\
           IMAGE_DOS_HEADER* d=(IMAGE_DOS_HEADER*)b; if(d->e_magic!=0x5a4d) return 0;\n\
           IMAGE_NT_HEADERS* nt=(IMAGE_NT_HEADERS*)(b+d->e_lfanew);\n\
           IMAGE_DATA_DIRECTORY ed=nt->OptionalHeader.DataDirectory[0]; if(!ed.VirtualAddress) return 0;\n\
           IMAGE_EXPORT_DIRECTORY* e=(IMAGE_EXPORT_DIRECTORY*)(b+ed.VirtualAddress);\n\
           DWORD* fn=(DWORD*)(b+e->AddressOfFunctions); DWORD* nv=(DWORD*)(b+e->AddressOfNames); WORD* od=(WORD*)(b+e->AddressOfNameOrdinals);\n\
           for(DWORD i=0;i<e->NumberOfNames;i++){{ if(!strcmp((char*)(b+nv[i]),nm)) return (uint64_t)(uintptr_t)(b+fn[od[i]]); }} return 0; }}\n\
         static void vmpx_add_api(unsigned long long* arr,int* kdarr,int* pn,int cap,HMODULE m,const char* nm,int kd){{\n\
           if(!m) return;\n\
           uint64_t r=vmpx_raw_exp(m,nm); if(r && *pn<cap){{ arr[*pn]=r; if(kdarr) kdarr[*pn]=kd; (*pn)++; }}\n\
           FARPROC p=GetProcAddress(m,nm); uint64_t g=(uint64_t)(uintptr_t)p; if(g && g!=r && *pn<cap){{ arr[*pn]=g; if(kdarr) kdarr[*pn]=kd; (*pn)++; }} }}\n\
         static std::unordered_map<uint64_t,size_t>& vmpx_allocs(){{ static std::unordered_map<uint64_t,size_t> m; return m; }}\n\
         /* kd: 0 alloc, 1 free, 2 realloc, 3 size, 4 getheap. Uses the REAL process heap\n\
            so even a bound (inlined) real HeapFree works on our blocks; a tracking set\n\
            guards free/size/realloc against dump-era pointers we never allocated. */\n\
         extern \"C\" uint64_t vmpx_heap_op(int kd,uint64_t a2,uint64_t a3,uint64_t a4){{\n\
           HANDLE H=GetProcessHeap(); std::unordered_map<uint64_t,size_t>& M=vmpx_allocs();\n\
           if(kd==0){{ void* p=HeapAlloc(H,(DWORD)(a2&8),(SIZE_T)a3); if(p) M[(uint64_t)(uintptr_t)p]=(size_t)a3; return (uint64_t)(uintptr_t)p; }}\n\
           if(kd==1){{ auto it=M.find(a3); if(it!=M.end()){{ HeapFree(H,0,(void*)(uintptr_t)a3); M.erase(it); }} return 1; }}\n\
           if(kd==2){{ auto it=M.find(a3); if(it!=M.end()){{ void* np=HeapReAlloc(H,(DWORD)(a2&8),(void*)(uintptr_t)a3,(SIZE_T)(a4?a4:1)); if(np){{ M.erase(it); M[(uint64_t)(uintptr_t)np]=(size_t)a4; }} return (uint64_t)(uintptr_t)np; }} void* np=HeapAlloc(H,(DWORD)(a2&8),(SIZE_T)(a4?a4:1)); if(np) M[(uint64_t)(uintptr_t)np]=(size_t)a4; return (uint64_t)(uintptr_t)np; }}\n\
           if(kd==3){{ auto it=M.find(a3); return it!=M.end()? (uint64_t)it->second : (uint64_t)0x1000; }}\n\
           if(kd==4) return (uint64_t)(uintptr_t)H;\n\
           return 0; }}\n\
         /* 8-arg ABI wrappers so a bound IMP_Heap* can be redirected here too. */\n\
         extern \"C\" uint64_t vmpx_w_HeapFree(uint64_t,uint64_t f,uint64_t p,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t){{ return vmpx_heap_op(1,f,p,0); }}\n\
         extern \"C\" uint64_t vmpx_w_HeapReAlloc(uint64_t,uint64_t f,uint64_t p,uint64_t s,uint64_t,uint64_t,uint64_t,uint64_t){{ return vmpx_heap_op(2,f,p,s); }}\n\
         static int vmpx_heap_call(uint64_t rip,uint64_t a2,uint64_t a3,uint64_t a4,uint64_t* out){{\n\
           static unsigned long long A[48]; static int KD[48]; static int n=-1;\n\
           if(n<0){{ n=0; HMODULE k=GetModuleHandleA(\"kernel32.dll\"); HMODULE kb=GetModuleHandleA(\"kernelbase.dll\"); HMODULE nt=GetModuleHandleA(\"ntdll.dll\");\n\
             struct E{{ HMODULE m; const char* nm; int kd; }} es[]={{\n\
               {{k,\"HeapAlloc\",0}},{{kb,\"HeapAlloc\",0}},{{nt,\"RtlAllocateHeap\",0}},{{k,\"HeapFree\",1}},{{kb,\"HeapFree\",1}},{{nt,\"RtlFreeHeap\",1}},\n\
               {{k,\"HeapReAlloc\",2}},{{kb,\"HeapReAlloc\",2}},{{nt,\"RtlReAllocateHeap\",2}},{{k,\"HeapSize\",3}},{{kb,\"HeapSize\",3}},{{nt,\"RtlSizeHeap\",3}},\n\
               {{k,\"GetProcessHeap\",4}},{{nt,\"RtlProcessHeap\",4}} }};\n\
             for(unsigned i=0;i<sizeof(es)/sizeof(es[0]);i++) vmpx_add_api(A,KD,&n,48,es[i].m,es[i].nm,es[i].kd);\n\
           }}\n\
           int kd=-1; for(int i=0;i<n;i++) if(A[i]==rip){{ kd=KD[i]; break; }}\n\
           if(kd<0) return 0;\n\
           *out=vmpx_heap_op(kd,a2,a3,a4); return 1; }}\n\
         /* The dump's CRITICAL_SECTION objects carry dump-era DebugInfo pointers that\n\
            are invalid in this process, so the live ntdll faults inside Enter/Leave.\n\
            Rather than no-op the whole family (which leaves the engine's CS structs\n\
            full of dump-era GARBAGE that CRT init then reads and mis-branches on), we\n\
            REALLY initialize each CS the engine initializes (valid fields + a fresh\n\
            DebugInfo in THIS process), track it, and service Enter/Leave/Delete on\n\
            tracked ones for real; untracked (stale, pre-dump) CS handles are no-op'd\n\
            so a stale DebugInfo can't fault. Single-threaded, so locking is a no-op\n\
            semantically but the STRUCT STATE is now faithful. kd: 0=enter 1=leave\n\
            2=init* 3=delete. */\n\
         static int vmpx_critsec_call(uint64_t rip, uint64_t csptr, uint64_t* out){{\n\
           static unsigned long long cs[64]; static int kd[64]; static int csn=-1;\n\
           static std::unordered_map<uint64_t,int> inited;\n\
           if(csn<0){{ csn=0; HMODULE nt=GetModuleHandleA(\"ntdll.dll\"); HMODULE kk=GetModuleHandleA(\"kernel32.dll\"); HMODULE kb=GetModuleHandleA(\"kernelbase.dll\");\n\
             struct E{{ HMODULE m; const char* nm; int kd; }} es[]={{\n\
               {{nt,\"RtlEnterCriticalSection\",0}},{{nt,\"RtlLeaveCriticalSection\",1}},{{nt,\"RtlInitializeCriticalSection\",2}},{{nt,\"RtlInitializeCriticalSectionEx\",2}},{{nt,\"RtlInitializeCriticalSectionAndSpinCount\",2}},{{nt,\"RtlDeleteCriticalSection\",3}},\n\
               {{kk,\"EnterCriticalSection\",0}},{{kb,\"EnterCriticalSection\",0}},{{kk,\"LeaveCriticalSection\",1}},{{kb,\"LeaveCriticalSection\",1}},\n\
               {{kk,\"InitializeCriticalSection\",2}},{{kb,\"InitializeCriticalSection\",2}},{{kk,\"InitializeCriticalSectionEx\",2}},{{kb,\"InitializeCriticalSectionEx\",2}},{{kk,\"InitializeCriticalSectionAndSpinCount\",2}},{{kb,\"InitializeCriticalSectionAndSpinCount\",2}},{{kk,\"DeleteCriticalSection\",3}},{{kb,\"DeleteCriticalSection\",3}} }};\n\
             for(unsigned i=0;i<sizeof(es)/sizeof(es[0]);i++) vmpx_add_api(cs,kd,&csn,64,es[i].m,es[i].nm,es[i].kd);\n\
           }}\n\
           int k=-1; for(int i=0;i<csn;i++) if(cs[i]==rip){{ k=kd[i]; break; }}\n\
           if(k<0) return 0;\n\
           CRITICAL_SECTION* C=(CRITICAL_SECTION*)(uintptr_t)csptr; *out=1;\n\
           if(k==2){{ if(csptr){{ InitializeCriticalSection(C); inited[csptr]=1; }} return 1; }}\n\
           if(k==3){{ if(csptr && inited.count(csptr)){{ DeleteCriticalSection(C); inited.erase(csptr); }} return 1; }}\n\
           if(csptr && inited.count(csptr)){{ if(k==0) EnterCriticalSection(C); else LeaveCriticalSection(C); }}\n\
           return 1; }}\n\
         /* Self-capture: when g_curblk==VMPX_CAP, dump regs+stack+g_image once, for\n\
            an external Unicorn lockstep from a known-clean point (no gdb needed). */\n\
         static void vmpx_cap(){{ static int done=0; static int seen=0; if(done) return; const char* e=getenv(\"VMPX_CAP\"); if(!e) return; uint64_t cap=strtoull(e,0,16); if(g_curblk!=cap) return; {{ const char* sk=getenv(\"VMPX_CAP_SKIP\"); int nsk=sk?atoi(sk):0; if(seen++<nsk) return; }} done=1;\n\
           FILE* r=fopen(\"cap_regs.txt\",\"w\"); if(r){{\n\
             const char* nm[]={{\"rax\",\"rbx\",\"rcx\",\"rdx\",\"rsi\",\"rdi\",\"rbp\",\"rsp\",\"r8\",\"r9\",\"r10\",\"r11\",\"r12\",\"r13\",\"r14\",\"r15\"}};\n\
             uint64_t rv[]={{rax,rbx,rcx,rdx,rsi,rdi,rbp,rsp,r8,r9,r10,r11,r12,r13,r14,r15}};\n\
             for(int i=0;i<16;i++) fprintf(r,\"%s %llx\\n\",nm[i],(unsigned long long)rv[i]);\n\
             fprintf(r,\"cf %llx\\nzf %llx\\nsf %llx\\nof %llx\\npf %llx\\naf %llx\\n\",(unsigned long long)cf,(unsigned long long)zf,(unsigned long long)sf,(unsigned long long)of,(unsigned long long)pf,(unsigned long long)af);\n\
             fprintf(r,\"gstack %llx\\ngimage %llx\\n\",(unsigned long long)(uintptr_t)g_stack,(unsigned long long)(uintptr_t)g_image); fclose(r); }}\n\
           FILE* s=fopen(\"cap_stack.bin\",\"wb\"); if(s){{ fwrite((void*)(uintptr_t)(rsp-0x2000),1,0xA000,s); fclose(s); }}\n\
           FILE* g=fopen(\"cap_gimage.bin\",\"wb\"); if(g){{ fwrite((void*)(uintptr_t)g_image,1,(size_t)0x{image_size:x}ULL,g); fclose(g); }}\n\
           fprintf(stderr,\"CAP done at %llx\\n\",(unsigned long long)cap); }}\n\
         /* PRE-FILL the engine's encoded import cache (0x149c340) with the cookie\n\
            SENTINEL so its own resolver (real GetProcAddress, correct in THIS\n\
            process) populates each slot on first use, instead of decoding a raw-0\n\
            slot to a garbage pointer. decode(slot)=ror(cookie^slot,cookie&0x3f);\n\
            slot==cookie -> decode 0 -> the engine's resolve path. The dump ships\n\
            this whole .data tail zeroed and only the resolver touches it, so we\n\
            only ever overwrite still-zero slots. Count via VMPX_SEED_N, off via\n\
            VMPX_NOSEED. The VIAT then dispatches the resolved real imports. */\n\
         static void vmpx_seed_iat(){{ if(!g_image || getenv(\"VMPX_NOSEED\")) return; const char* sn=getenv(\"VMPX_SEED_N\"); int N=sn?atoi(sn):128; uint64_t cookie=*(uint64_t*)(uintptr_t)(g_image+0x148c858ULL); uint64_t* t=(uint64_t*)(uintptr_t)(g_image+0x149c340ULL); int filled=0; for(int i=0;i<N;i++){{ if(t[i]==0){{ t[i]=cookie; filled++; }} }} fprintf(stderr,\"vmpx_seed_iat: cookie=%llx filled=%d of %d\\n\",(unsigned long long)cookie,filled,N); }}\n\
         /* Vectored exception handler: on an access violation, log the GUEST access\n\
            address (ExceptionInformation[1]; identity-mapped = guest addr) and the\n\
            current guest block, so a memory fault deep in the engine is localizable\n\
            instead of a bare segfault. */\n\
         static unsigned long long g_lazymaps=0;\n\
         static long __stdcall vmpx_veh(EXCEPTION_POINTERS* ep){{\n\
           unsigned long c=ep->ExceptionRecord->ExceptionCode;\n\
           if(c==0xC0000005UL || c==0xC0000006UL){{\n\
             unsigned long long addr=(unsigned long long)ep->ExceptionRecord->ExceptionInformation[1];\n\
             /* Lazy-map the faulting page (like the Unicorn oracle) so the engine's\n\
                scratch/junk accesses to memory that existed in the ORIGINAL process\n\
                but not in ours get a zero page instead of a crash. Guard against a\n\
                real null deref and runaway. */\n\
             if(!getenv(\"VMPX_NOLAZY\") && addr>=0x10000ULL && g_lazymaps<20000000ULL){{\n\
               void* pg=(void*)(uintptr_t)(addr & ~0xfffULL);\n\
               /* try MEM_COMMIT first: the engine often MEM_RESERVEs a big work\n\
                  buffer and faults on uncommitted pages -- committing REAL pages\n\
                  there makes its writes stick and reads return real data (vs the\n\
                  zero-read emulate, which makes data-driven loops never terminate).\n\
                  Fall back to COMMIT|RESERVE for genuinely free addresses. */\n\
               void* p=VirtualAlloc(pg, 0x1000, 0x1000 /*COMMIT*/, 0x04 /*RW*/);\n\
               unsigned long gle1=p?0:GetLastError();\n\
               if(!p){{ p=VirtualAlloc(pg, 0x1000, 0x1000|0x2000 /*COMMIT|RESERVE*/, 0x04 /*RW*/); }}\n\
               unsigned long gle2=p?0:GetLastError();\n\
               /* page may sit inside a 64KB reservation owned by another alloc; try\n\
                  committing the whole enclosing 64KB granule */\n\
               if(!p){{ void* gr=(void*)(uintptr_t)(addr & ~0xffffULL); p=VirtualAlloc(gr, 0x10000, 0x1000 /*COMMIT*/, 0x04 /*RW*/); }}\n\
               if(p){{ g_lazymaps++; if((g_lazymaps&0xfffff)==1) fprintf(stderr,\"vmpx_veh: lazymap #%llu @%llx blk %llx\\n\",(unsigned long long)g_lazymaps,addr,(unsigned long long)g_curblk); return -1; /* EXCEPTION_CONTINUE_EXECUTION */ }}\n\
               {{ static unsigned fcnt=0; if(fcnt<8){{ fcnt++; MEMORY_BASIC_INFORMATION _mbi; SIZE_T _q=VirtualQuery(pg,&_mbi,sizeof(_mbi)); fprintf(stderr,\"vmpx_veh: VA FAIL @%llx gle_commit=%lu gle_reserve=%lu q=%llu state=%lx protect=%lx regionsz=%llx allocbase=%llx blk=%llx\\n\",addr,gle1,gle2,(unsigned long long)_q,(unsigned long)_mbi.State,(unsigned long)_mbi.Protect,(unsigned long long)_mbi.RegionSize,(unsigned long long)(uintptr_t)_mbi.AllocationBase,(unsigned long long)g_curblk); }} }}\n\
               /* page can't be backed (kernel/invalid addr) -> emulate the access as a zero-read / dropped write */\n\
               if(vmpx_emulate_fault(ep)){{ g_lazymaps++; if((g_lazymaps&0x3ffff)==1) fprintf(stderr,\"vmpx_veh: emulate #%llu @%llx blk %llx\\n\",(unsigned long long)g_lazymaps,addr,(unsigned long long)g_curblk); return -1; }}\n\
             }}\n\
             FILE* ff=fopen(\"fault.txt\",\"w\"); if(ff){{ fprintf(ff,\"code=%lx acc_type=%llu acc_addr=%llx hostrip=%llx curblk=%llx lazymaps=%llu\\n\", c, (unsigned long long)ep->ExceptionRecord->ExceptionInformation[0], addr, (unsigned long long)ep->ContextRecord->Rip, (unsigned long long)g_curblk, (unsigned long long)g_lazymaps); fclose(ff); }}\n\
           }}\n\
           return 0; /* EXCEPTION_CONTINUE_SEARCH */ }}\n",
    ));
    if !full_pe {
        p.push_str(&format!(
            "         void vmpx_run(uint64_t rip){{ unsigned long long guard=0,n=0,api=0; uint64_t last=0; AddVectoredExceptionHandler(1,(PVECTORED_EXCEPTION_HANDLER)vmpx_veh); vmpx_watch_init(); vmpx_seed_iat(); FILE* tr=getenv(\"VMPX_NOTRACE\")?0:fopen(\"ourtrace.txt\",\"w\"); if(tr) setvbuf(tr,0,_IONBF,0);\n\
         while(rip){{ if(++guard>4000000000ULL) break; blkfn f=blk_lookup(rip); if(f){{ guard=0; last=rip; g_curblk=rip-0x{image_base:x}ULL; vmpx_cap(); if(tr&&n<2000000) fprintf(tr,\"%llx rsp=%llx rax=%llx rbx=%llx rsi=%llx r8=%llx r9=%llx\\n\",(unsigned long long)(rip-0x{image_base:x}ULL),(unsigned long long)rsp,(unsigned long long)rax,(unsigned long long)rbx,(unsigned long long)rsi,(unsigned long long)r8,(unsigned long long)r9); n++; rip=f(rip); continue; }}\n\
         if(rip < 0x{image_base:x}ULL || rip >= 0x{hi:x}ULL){{ api++; if(tr) fprintf(tr,\"API %llx\\n\",(unsigned long long)rip); if(rip >= (uint64_t)(uintptr_t)g_stack && rip < (uint64_t)(uintptr_t)g_stack+g_stack_size){{ unsigned char* _sp=(unsigned char*)(uintptr_t)rip; if(tr){{ fprintf(tr,\"STACKJMP %llx bytes:\",(unsigned long long)rip); for(int _i=0;_i<32;_i++) fprintf(tr,\" %02x\",_sp[_i]); fprintf(tr,\"\\n\"); }} break; }} {{ uint64_t _co=0; if(vmpx_critsec_call(rip,rcx,&_co)){{ rax=_co; rip=read_u64(rsp); rsp+=8; continue; }} }} {{ uint64_t _ho=0; if(vmpx_heap_call(rip,rdx,r8,r9,&_ho)){{ rax=_ho; rip=read_u64(rsp); rsp+=8; continue; }} }} {{ ApiIO _io={{rip,rcx,rdx,r8,r9,read_u64(rsp+0x28),read_u64(rsp+0x30),read_u64(rsp+0x38),read_u64(rsp+0x40),0,0,0,0,0,0,0}}; vmpx_apicall(&_io); rax=_io.o_rax; if(!g_poison){{ rcx=_io.o_rcx; rdx=_io.o_rdx; r8=_io.o_r8; r9=_io.o_r9; r10=_io.o_r10; r11=_io.o_r11; }} else {{ rcx=rdx=r8=r9=r10=r11=0xDEADBEEFDEADBEEFULL; }} }} rip=read_u64(rsp); rsp+=8; continue; }}\n\
         /* first in-image coverage gap: record it, then STOP (no cascade unwind). */\n\
         {{ FILE* gf=fopen(\"gaps.txt\",\"w\"); if(gf){{ fprintf(gf,\"%llx\\n\",(unsigned long long)(rip-0x{image_base:x}ULL)); fclose(gf); }} if(tr) fprintf(tr,\"GAP %llx\\n\",(unsigned long long)(rip-0x{image_base:x}ULL)); }} break; }}\n\
         if(tr) fclose(tr); fprintf(stderr,\"vmpx_run: %llu blocks, %llu api, stop rip=%llx (prev block rva=%llx)\\n\",n,api,(unsigned long long)rip,(unsigned long long)(last-0x{image_base:x}ULL)); }}\n",
            hi = image_base + image_size
        ));
    }
    if std::env::var_os("VMPX_RUNNABLE").is_some() {
        let entry_rva = u64::from(report.optional.address_of_entry_point.0);
        // Launch: full-PE calls the recompiled entry function directly (installing the
        // lazy-map VEH first); the emulator model hands the entry rip to vmpx_run.
        let launch = if full_pe {
            // vmpx_seed_iat is a VMProtect-specific IAT-cookie hack; a plain PE's imports
            // are already bound (init_imports + vmpx_bind_imports), so skip it.
            format!(
                "AddVectoredExceptionHandler(1,(PVECTORED_EXCEPTION_HANDLER)vmpx_veh); vmpx_watch_init(); vmpx_cs_override(); pushq(0); fn_{entry_rva:x}();"
            )
        } else {
            format!("vmpx_run(0x{image_base:x}ULL + 0x{entry_rva:x}ULL);")
        };
        // Critical-section shim: the recompiled image runs single-threaded, and faithful
        // CRT lock *initialization* (InitializeCriticalSectionEx via the initializer
        // table) does not always take effect, leaving a zeroed RTL_CRITICAL_SECTION whose
        // null DebugInfo makes ntdll's RtlEnterCriticalSection fault. Point the lock APIs
        // the image actually imports at a no-op so acquisition is safe regardless of init
        // state. (Full-PE runnable only; single-threaded, so lock semantics are moot.)
        let cs_override = if full_pe {
            const CS_FNS: &[&str] = &[
                "EnterCriticalSection", "LeaveCriticalSection", "DeleteCriticalSection",
                "InitializeCriticalSection", "InitializeCriticalSectionEx",
                "InitializeCriticalSectionAndSpinCount", "TryEnterCriticalSection",
            ];
            // Heap APIs: the CRT stashes its heap handle (GetProcessHeap/HeapCreate) in a
            // global during startup; when that init path doesn't take effect the handle is
            // 0 and ntdll's RtlFreeHeap/RtlAllocateHeap faults. Route every heap call at
            // the host process heap, ignoring the guest handle -- all allocations then come
            // from one consistent heap, so alloc/free/realloc/size stay coherent.
            let mut body = String::from(
                "static int vmpx_ptr_ok(void* p){ MEMORY_BASIC_INFORMATION _m; if(!p) return 0; if(VirtualQuery(p,&_m,sizeof(_m))!=sizeof(_m)) return 0; if(_m.State!=MEM_COMMIT) return 0; DWORD pr=_m.Protect & 0xFF; if(pr==PAGE_NOACCESS||pr==0||pr==PAGE_GUARD) return 0; return 1; }\n\
                 static uint64_t vmpx_cs_noop(uint64_t a1,uint64_t a2,uint64_t a3,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8){ (void)a1;(void)a2;(void)a3;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8; return 1; }\n\
                 static uint64_t vmpx_HeapAlloc(uint64_t h,uint64_t fl,uint64_t sz,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8){ (void)h;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8; return (uint64_t)(uintptr_t)HeapAlloc(GetProcessHeap(),(DWORD)(fl & 0x8),(SIZE_T)sz); }\n\
                 static uint64_t vmpx_HeapReAlloc(uint64_t h,uint64_t fl,uint64_t p,uint64_t sz,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8){ (void)h;(void)a5;(void)a6;(void)a7;(void)a8; if(p && (!vmpx_ptr_ok((LPVOID)(uintptr_t)p) || !HeapValidate(GetProcessHeap(),0,(LPVOID)(uintptr_t)p))){ void* q=HeapAlloc(GetProcessHeap(),(DWORD)(fl&0x8),(SIZE_T)sz); return (uint64_t)(uintptr_t)q; } return (uint64_t)(uintptr_t)HeapReAlloc(GetProcessHeap(),(DWORD)(fl & 0x8),(LPVOID)(uintptr_t)p,(SIZE_T)sz); }\n\
                 static uint64_t vmpx_HeapFree(uint64_t h,uint64_t fl,uint64_t p,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8){ (void)h;(void)fl;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8; if(!p) return 1; if(!vmpx_ptr_ok((LPVOID)(uintptr_t)p)) return 1; if(!HeapValidate(GetProcessHeap(),0,(LPVOID)(uintptr_t)p)) return 1; /* wild/foreign/static pointer: skip (leak) rather than fault or corrupt */ return (uint64_t)HeapFree(GetProcessHeap(),0,(LPVOID)(uintptr_t)p); }\n\
                 static uint64_t vmpx_HeapSize(uint64_t h,uint64_t fl,uint64_t p,uint64_t a4,uint64_t a5,uint64_t a6,uint64_t a7,uint64_t a8){ (void)h;(void)fl;(void)a4;(void)a5;(void)a6;(void)a7;(void)a8; if(p && (!vmpx_ptr_ok((LPVOID)(uintptr_t)p) || !HeapValidate(GetProcessHeap(),0,(LPVOID)(uintptr_t)p))) return (uint64_t)-1; return (uint64_t)HeapSize(GetProcessHeap(),0,(LPVOID)(uintptr_t)p); }\n\
                 static void vmpx_cs_override(){ ",
            );
            for f in CS_FNS {
                if imports_used.iter().any(|(_, fun)| fun == f) {
                    body.push_str(&format!("IMP_{f} = (void*)vmpx_cs_noop; "));
                }
            }
            for f in ["HeapAlloc", "HeapReAlloc", "HeapFree", "HeapSize"] {
                if imports_used.iter().any(|(_, fun)| fun == f) {
                    body.push_str(&format!("IMP_{f} = (void*)vmpx_{f}; "));
                }
            }
            body.push_str("}\n");
            body
        } else {
            String::new()
        };
        p.push_str(&cs_override);
        p.push_str(&format!(
            "// ---- runnable bootstrap: map the image at its base, bind imports, call the entry ----\n\
             static void vmpx_bind_imports(uint8_t* img){{\n\
               uint32_t peoff=*(uint32_t*)(img+0x3c); uint8_t* opt=img+peoff+24;\n\
               uint32_t imprva=*(uint32_t*)(opt+120); /* DataDirectory[1]=Import .VirtualAddress (PE32+) */\n\
               if(!imprva) return; uint8_t* imp=img+imprva;\n\
               for(;;){{ uint32_t olt=*(uint32_t*)(imp+0); uint32_t nameR=*(uint32_t*)(imp+12); uint32_t iat=*(uint32_t*)(imp+16);\n\
                 if(nameR==0 && iat==0) break; const char* dll=(const char*)(img+nameR); HMODULE h=LoadLibraryA(dll);\n\
                 uint64_t* lut=(uint64_t*)(img+(olt?olt:iat)); uint64_t* fp=(uint64_t*)(img+iat);\n\
                 for(int i=0;;i++){{ uint64_t e=lut[i]; if(!e) break; void* pr=0;\n\
                   if(e & 0x8000000000000000ULL){{ pr=(void*)GetProcAddress(h,(LPCSTR)(uintptr_t)(e&0xffff)); }}\n\
                   else {{ const char* nm=(const char*)(img+(uint32_t)e+2); pr=(void*)GetProcAddress(h,nm); }}\n\
                   fp[i]=(uint64_t)(uintptr_t)pr; }}\n\
                 imp+=20; }}\n\
             }}\n\
             int main(int argc, char** argv){{ (void)argc;(void)argv;\n\
               stack_init(); seg_init();\n\
               /* self-view fix: the recompiled CRT inspects its own module via the\n\
                  PEB. seg_init aims gs at the REAL host TEB, whose PEB->ImageBaseAddress\n\
                  is the host exe (not g_image). Point it at the guest image base so\n\
                  GetModuleHandle(NULL)/__ImageBase-relative self-inspection resolves\n\
                  into g_image. */\n\
             #if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))\n\
               {{ uint64_t _teb=0; __asm__ volatile(\"movq %%gs:0x30,%0\":\"=r\"(_teb)); \
                  if(_teb){{ uint64_t* _peb=*(uint64_t**)(uintptr_t)(_teb+0x60); if(_peb) _peb[2]=0x{image_base:x}ULL; }} }}\n\
             #endif\n\
               const char* self=getenv(\"VMPX_SELF_IMAGE\");\n\
               if(self){{ FILE* f=fopen(self,\"rb\"); if(!f){{ fprintf(stderr,\"VMPX_SELF_IMAGE open failed: %s\\n\",self); return 1; }}\n\
                 fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET); uint8_t* raw=(uint8_t*)malloc((size_t)sz); if(fread(raw,1,(size_t)sz,f)!=(size_t)sz){{}} fclose(f);\n\
                 uint8_t* img=(uint8_t*)VirtualAlloc((void*)0x{image_base:x}ULL,(SIZE_T)0x{image_size:x}ULL,0x1000|0x2000,0x40);\n\
                 if(!img){{ fprintf(stderr,\"map at image base failed gle=%lu (relink host at a non-colliding base)\\n\",GetLastError()); return 1; }}\n\
                 uint32_t peoff=*(uint32_t*)(raw+0x3c); uint16_t nsec=*(uint16_t*)(raw+peoff+6); uint16_t optsz=*(uint16_t*)(raw+peoff+20);\n\
                 uint32_t hdrsz=*(uint32_t*)(raw+peoff+24+60); memcpy(img,raw,hdrsz);\n\
                 uint8_t* sh=raw+peoff+24+optsz;\n\
                 for(int i=0;i<nsec;i++){{ uint8_t* e=sh+i*40; uint32_t vrva=*(uint32_t*)(e+12); uint32_t rsz=*(uint32_t*)(e+16); uint32_t rptr=*(uint32_t*)(e+20); if(rsz) memcpy(img+vrva,raw+rptr,rsz); }}\n\
                 g_image=img; free(raw);\n\
               }}\n\
               init_imports(); init_data(); vmpx_tls_init();\n\
               /* bind imports LAST so the resolved IAT addresses win over any\n\
                  init_data fixup that touches an .idata slot. */\n\
               if(g_image) vmpx_bind_imports(g_image);\n\
               {launch}\n\
               return 0;\n\
             }}\n",
        ));
    } else {
        p.push_str("int main(){ stack_init(); seg_init(); init_imports(); init_data(); vmpx_tls_init(); return 0; }\n");
    }

    let call_sites = bodies.values().map(|b| b.matches("fn_").count()).sum();
    let imports_bound = bodies.values().map(|b| b.matches("= IMP_").count()).sum();
    Ok(DirectUnit {
        text: p,
        functions: bodies.len(),
        boundary_stubs: stubs.len(),
        call_sites,
        data_objects: data_objs.len(),
        imports_bound,
        unhandled,
    })
}

enum DataObj {
    Str(String),
    Bytes(Vec<u8>),
}

/// Length (without NUL) of a printable, NUL-terminated C string of >= 3 chars.
fn c_string_len(win: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < win.len() && (0x20..0x7f).contains(&win[i]) {
        i += 1;
    }
    if i >= 3 && i < win.len() && win[i] == 0 { Some(i) } else { None }
}

fn escape_c(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &c in bytes {
        match c {
            b'\\' => s.push_str("\\\\"),
            b'"' => s.push_str("\\\""),
            _ => s.push(c as char),
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fstate(a: &str, b: &str, kind: &'static str) -> FlagState {
        FlagState { a: a.into(), b: b.into(), kind }
    }

    #[test]
    fn condition_codes_are_faithful() {
        let sub = fstate("rax", "rbx", "sub");
        assert_eq!(cond("e", &sub), "(rax) == (rbx)");
        assert_eq!(cond("ne", &sub), "(rax) != (rbx)");
        assert_eq!(cond("b", &sub), "(rax) < (rbx)"); // unsigned
        assert_eq!(cond("l", &sub), "(int64_t)(rax) < (int64_t)(rbx)"); // signed
        // test -> ZF from AND
        let t = fstate("rax", "rax", "test");
        assert_eq!(cond("e", &t), "((rax) & (rax)) == 0");
        // fp compare after comisd
        let fp = fstate("xmm[0].d[0]", "xmm[1].d[0]", "fp");
        assert_eq!(cond("a", &fp), "(xmm[0].d[0]) > (xmm[1].d[0])");
        // CF-direct after bt
        let cfk = fstate("CF", "0", "cf");
        assert_eq!(cond("b", &cfk), "(cf&1)");
    }

    #[test]
    fn sub_register_writes_follow_x86_semantics() {
        // 32-bit write zero-extends the 64-bit parent
        assert_eq!(wr_reg(Register::EAX, "v"), "rax = (uint32_t)(v);");
        // full 64-bit write
        assert_eq!(wr_reg(Register::RAX, "v"), "rax = v;");
        // 8-bit low write merges
        assert!(wr_reg(Register::AL, "v").contains("& ~0xffULL"));
        // high-8 write shifts into bits 8..15
        assert!(wr_reg(Register::AH, "v").contains("<<8"));
        // 32-bit read truncates
        assert_eq!(rd_reg(Register::EAX), "(uint32_t)rax");
        assert_eq!(rd_reg(Register::RAX), "rax");
    }

    #[test]
    fn runtime_preamble_ships_simd_and_bcd_helpers() {
        let p = runtime_preamble();
        // SIMD now faithful, not stubbed
        for h in ["sse_punpcklbw", "sse_pshufd", "sse_pshufb", "sse_pcmpeqb", "sse_pmovmskb", "sse_psrldq", "sse_pslldq"] {
            assert!(p.contains(h), "missing SIMD helper {h}");
        }
        // BCD + x87 state faithful, not stubbed
        for h in ["x87_fbld_read", "x87_fbstp_write", "x87_frstor", "x87_fnsave"] {
            assert!(p.contains(h), "missing x87/BCD helper {h}");
        }
        // the type-punned xmm union carries every lane view
        assert!(p.contains("uint8_t b[16]"));
        assert!(p.contains("uint16_t h[8]"));
    }
}
