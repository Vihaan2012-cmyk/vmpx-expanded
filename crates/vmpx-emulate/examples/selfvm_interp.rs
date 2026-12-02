//! Self-VM INTERPRETER / semantics validator. The static canonicalization gave 44
//! opcode signatures (ADD/NAND/SHL/SHR/push/load...). This EXECUTES that ISA: it
//! detonates the image, snapshots the VM-stack window at every `jmp rbx` dispatch,
//! and for each fold handler independently RE-DERIVES the arithmetic from the
//! concrete operands->result it observed -- the operation (over ADD/SUB/NAND/AND/
//! OR/XOR/SHL/SHR, at the operand position the data reveals) that reproduces the
//! result on every instance. A match on pure runtime values is a second,
//! orthogonal proof of the opcode's semantics beyond the static structure; a
//! mismatch names a handler whose assigned semantics is wrong.
//! usage: selfvm_interp <image> <dispatch_va_hex> [max_steps] [canon_map.txt]
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use iced_x86::Register;
use vmpx_emulate::{Access, MemEvent, 
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, Memory, Perm, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

/// One dispatch observation: which handler we are entering, the VSP (r9), and a
/// window of the VM operand stack as absolute (address,value) qwords.
struct Snap {
    handler: u64,
    vsp: u64,
    // window[k] is the qword at vsp + WIN_LO + 8*k.
    window: Vec<u64>,
}

const WIN_LO: i64 = -0x20; // bytes below vsp captured
const WIN_QWORDS: usize = 24; // 24 qwords = 0xC0 span from vsp-0x20

struct Trace {
    dispatch: u64,
    snaps: Rc<RefCell<Vec<Snap>>>,
    mapped: std::cell::Cell<bool>,
}
impl Hook for Trace {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, read_all: true, ..Interest::NONE }
    }
    fn on_mem(&mut self, ev: &MemEvent, _cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        // during handler 4's cycle, dump qword reads in the native-scratch window
        // so we can diff the value the diverging `sal [rsp+rdx+0x10]` read.
        if std::env::var("INTERP_READ").is_ok() && self.snaps.borrow().len() == 5
            && ev.access == Access::Read
            && (0x100003ec00..0x100003ed00).contains(&ev.addr)
        {
            eprintln!("GREAD {:#x} = {:#x}", ev.addr, ev.value.unwrap_or(0));
        }
        HookAction::Continue
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, m: &mut Memory) -> HookAction {
        // INTERP_MAPWORK: pre-map the VM work-buffer regions (0x5/0x6/0x7/0x8 ×10^9)
        // RWX on first flow, so the bootstrap's write-before-read scratch there doesn't
        // fault the detonation (same fix as selfvm_replay's GT_MAPAT).
        if std::env::var("INTERP_MAPWORK").is_ok() && !self.mapped.get() {
            self.mapped.set(true);
            for b in [0x5000000000u64, 0x6000000000, 0x7000000000, 0x8000000000] {
                let mut p = b;
                while p < b + 0x400000 { let _ = m.map(p, 0x1000, Perm::RWX); p += 0x1000; }
            }
        }
        // ground-truth rsp/rbp when the real VM reaches the fork site 0x27dd710.
        if std::env::var("INTERP_GT").is_ok()
            && ev.to == self.dispatch.wrapping_sub(0x2807fdb).wrapping_add(0x27dd710)
        {
            use iced_x86::Register::*;
            eprintln!("GTFORK @0x27dd710 rsp={:#x} rbp={:#x}", cpu.reg(RSP).unwrap_or(0), cpu.reg(RBP).unwrap_or(0));
        }
        // record the real VM's control-flow path for handler 4's cycle (between
        // the 5th and 6th dispatch) so we can diff it against the symbolic path.
        if std::env::var("INTERP_FLOW").is_ok() {
            let n = self.snaps.borrow().len();
            if n == 5 {
                use iced_x86::Register::*;
                let base = self.dispatch.wrapping_sub(0x2807fdb);
                eprintln!("FLOW {:#x} rsp={:#x} rbp={:#x} rdx={:#x} rax={:#x} rbx={:#x} r8={:#x} rsi={:#x} rdi={:#x} rcx={:#x}",
                    ev.from.wrapping_sub(base), cpu.reg(RSP).unwrap_or(0), cpu.reg(RBP).unwrap_or(0), cpu.reg(RDX).unwrap_or(0),
                    cpu.reg(RAX).unwrap_or(0), cpu.reg(RBX).unwrap_or(0), cpu.reg(R8).unwrap_or(0),
                    cpu.reg(RSI).unwrap_or(0), cpu.reg(RDI).unwrap_or(0), cpu.reg(RCX).unwrap_or(0));
            }
        }
        if ev.from == self.dispatch {
            // per-dispatch ground-truth data registers (first 8 dispatches) to diff
            // against the symbolic executor and pinpoint where a register diverges.
            if std::env::var("INTERP_GT").is_ok() && self.snaps.borrow().len() < 8 {
                use iced_x86::Register::*;
                let n = self.snaps.borrow().len();
                eprintln!("GT[{n}] h={:#x} rbp={:#x} rcx={:#x} r8={:#x} rdx={:#x} rax={:#x} rdi={:#x} rsp={:#x} rbx={:#x} rsi={:#x} r9={:#x} r10={:#x} r11={:#x}",
                    ev.to, cpu.reg(RBP).unwrap_or(0), cpu.reg(RCX).unwrap_or(0),
                    cpu.reg(R8).unwrap_or(0), cpu.reg(RDX).unwrap_or(0),
                    cpu.reg(RAX).unwrap_or(0), cpu.reg(RDI).unwrap_or(0), cpu.reg(RSP).unwrap_or(0),
                    cpu.reg(RBX).unwrap_or(0), cpu.reg(RSI).unwrap_or(0), cpu.reg(R9).unwrap_or(0),
                    cpu.reg(R10).unwrap_or(0), cpu.reg(R11).unwrap_or(0));
            }
            // INTERP_SEED dumps at the first dispatch; INTERP_SEED_AT=<n>[,<n>...]
            // targets those dispatch indices (segment entries), each writing
            // selfvm_seed_dN.txt (via the SEED@ line) + selfvm_mem_dN.txt.
            let targets: Vec<usize> = std::env::var("INTERP_SEED_AT").ok()
                .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
                .unwrap_or_else(|| vec![0]);
            let here = self.snaps.borrow().len();
            if targets.contains(&here) && std::env::var("INTERP_SEED").is_ok() {
                use iced_x86::Register::*;
                let suffix = if std::env::var("INTERP_SEED_MULTI").is_ok() {
                    format!("_d{here}")
                } else { std::env::var("INTERP_SEED_SUFFIX").unwrap_or_default() };
                eprint!("SEED@disp{here} handler={:#x}", ev.to);
                for (nm, r) in [("rax",RAX),("rbx",RBX),("rcx",RCX),("rdx",RDX),("rsi",RSI),
                    ("rdi",RDI),("rbp",RBP),("rsp",RSP),("r8",R8),("r9",R9),("r10",R10),
                    ("r11",R11),("r12",R12),("r13",R13),("r14",R14),("r15",R15)] {
                    eprint!(" {nm}={:#x}", cpu.reg(r).unwrap_or(0));
                }
                eprintln!();
                // dump the VM-stack/frame memory window so a static decode can seed it.
                // dump the full VM working set around VSP (r9), 2MB window.
                let r9 = cpu.reg(Register::R9).unwrap_or(0);
                let mut blob = String::new();
                // capture the VM scratch/stack around r9 AND the operand stream the
                // handlers read (near rsi and its aliases) -- both are fixed function
                // structure the static decode must see.
                let mut regions: Vec<u64> = vec![
                    (r9 & !0xf_ffffu64).wrapping_sub(0x10_0000),
                    0x1_4280_0000, // operand stream region (0x14293a2xx reads)
                    0xffe0_0000,   // low region (0xffffffxx reg-file reads)
                    0x0,           // null-page-adjacent reads
                ];
                for r in [Register::RSI, Register::RBP, Register::RSP, Register::RDI, Register::RBX] {
                    let base = (cpu.reg(r).unwrap_or(0) & !0xf_ffffu64).wrapping_sub(0x10_0000);
                    if base != 0 { regions.push(base); }
                }
                // low window (0xffff0000..0x100000000): capture EVERY MAPPED byte
                // incl zeros, so a static read there resolves to the real (often 0)
                // value instead of an unknown symbolic.
                for off in (0..0x1_0000u64).step_by(8) {
                    let a = 0xffff_0000u64.wrapping_add(off);
                    let mut b = [0u8; 8];
                    if m.read(a, &mut b).is_ok() {
                        blob.push_str(&format!("{a:x}={:x}\n", u64::from_le_bytes(b)));
                    }
                }
                regions.sort_unstable();
                regions.dedup();
                for lo in regions {
                    for off in (0..0x30_0000u64).step_by(8) {
                        let mut b = [0u8; 8];
                        let a = lo.wrapping_add(off);
                        let v = if m.read(a, &mut b).is_ok() { u64::from_le_bytes(b) } else { 0 };
                        if v != 0 { blob.push_str(&format!("{a:x}={v:x}\n")); }
                    }
                }
                let mempath = format!("E:\\VMPX\\native_dump\\selfvm_mem{suffix}.txt");
                std::fs::write(&mempath, blob).ok();
                eprintln!("MEMDUMP written to {mempath}");
            }
            let vsp = cpu.reg(Register::R9).unwrap_or(0);
            let mut window = Vec::with_capacity(WIN_QWORDS);
            for k in 0..WIN_QWORDS {
                let addr = vsp.wrapping_add((WIN_LO + 8 * k as i64) as u64);
                let mut buf = [0u8; 8];
                let v = if m.read(addr, &mut buf).is_ok() { u64::from_le_bytes(buf) } else { 0 };
                window.push(v);
            }
            if std::env::var("INTERP_DISPSEQ").is_ok() {
                let base = self.dispatch.wrapping_sub(0x2807fdb);
                eprintln!("D {} h={:#x} vsp={:#x}", self.snaps.borrow().len(),
                    ev.to.wrapping_sub(base), vsp & 0xffffff);
            }
            self.snaps.borrow_mut().push(Snap { handler: ev.to, vsp, window });
        }
        HookAction::Continue
    }
}

/// Read qword at absolute address from a snapshot's window, if covered.
fn at(s: &Snap, addr: u64) -> Option<u64> {
    let lo = s.vsp.wrapping_add(WIN_LO as u64);
    let off = addr.wrapping_sub(lo) as i64;
    if off < 0 || off % 8 != 0 { return None; }
    s.window.get((off / 8) as usize).copied()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op { Add, Sub, Nand, And, Or, Xor, Shl, Shr }
const OPS: [Op; 8] = [Op::Add, Op::Sub, Op::Nand, Op::And, Op::Or, Op::Xor, Op::Shl, Op::Shr];

fn mask(width: u32, v: u64) -> u64 {
    if width >= 64 { v } else { v & ((1u64 << width) - 1) }
}
fn apply(op: Op, a: u64, b: u64, width: u32) -> u64 {
    let sh = (b & u64::from(width - 1)) as u32;
    let r = match op {
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::Nand => !a | !b,
        Op::And => a & b,
        Op::Or => a | b,
        Op::Xor => a ^ b,
        Op::Shl => mask(width, a).wrapping_shl(sh),
        Op::Shr => mask(width, a).wrapping_shr(sh),
    };
    mask(width, r)
}

/// Short family tag for a canonical signature, for cross-checking the re-derived op.
fn sig_family(sig: &str) -> &'static str {
    if sig == "<no-stack-effect>" { return "ctrl/pop/vmexit"; }
    if sig.contains("BOr(UNot(") { return "NAND"; }
    if sig.contains("BAdd(L(IMM),L(IMM))") { return "ADD"; }
    if sig.contains("BShl(") { return "SHL"; }
    if sig.contains("BShr(") { return "SHR"; }
    if sig.contains("Icf_sbb") || sig.contains("sbb") { return "SUB"; }
    if sig.starts_with("stW") && sig.contains("=L(") && !sig.contains('B') { return "LOAD"; }
    // pure immediate pushes (possibly multi-width), no stack-load combinator.
    if !sig.contains("L(IMM)") { return "PUSH"; }
    "binop?"
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch va");
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let canon_path = a.get(4).cloned();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

    // rva(hex-less) -> canonical signature, from `H 0x.. ... sig=...` dump lines.
    let mut sig_of: BTreeMap<u64, String> = BTreeMap::new();
    if let Some(p) = &canon_path {
        if let Ok(txt) = std::fs::read_to_string(p) {
            for line in txt.lines() {
                let Some(rest) = line.strip_prefix("H ") else { continue };
                let rva = rest.split_whitespace().next().and_then(|t| {
                    u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()
                });
                let sig = line.split("sig=").nth(1).unwrap_or("").to_string();
                if let Some(r) = rva { sig_of.insert(r, sig); }
            }
        }
    }

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let snaps = Rc::new(RefCell::new(Vec::new()));
    let hook = Trace { dispatch, snaps: Rc::clone(&snaps), mapped: std::cell::Cell::new(false) };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    let snaps = snaps.borrow();
    println!("stop={:?} steps={} dispatches={}", r.stop, r.steps, snaps.len());

    // For each handler, gather the indices of consecutive dispatch pairs it drove.
    let mut evs: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for i in 0..snaps.len().saturating_sub(1) {
        evs.entry(snaps[i].handler).or_default().push(i);
    }

    // PROBE one handler's concrete before/after layout.
    if let Some(p) = std::env::var("INTERP_PROBE").ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
    {
        let h = base.wrapping_add(p);
        if let Some(list) = evs.get(&h) {
            eprintln!("PROBE {p:#x}: {} instances", list.len());
            for &i in list.iter().take(6) {
                let s = &snaps[i];
                let n = &snaps[i + 1];
                let row = |sn: &Snap| -> String {
                    (-0x18..=0x28).step_by(8).map(|o: i64| {
                        at(sn, sn.vsp.wrapping_add(o as u64)).map_or("--".into(), |v| format!("{o:+#05x}:{v:#018x}"))
                    }).collect::<Vec<_>>().join(" ")
                };
                eprintln!("  before vsp={:#x} dvsp={:+}", s.vsp, n.vsp.wrapping_sub(s.vsp) as i64);
                eprintln!("    pre : {}", row(s));
                eprintln!("    post: {}", row(n));
            }
        }
    }

    // Operand positions searched relative to the PRE-handler VSP, result position
    // relative to the POST-handler VSP. Mutation varies exact slots, so we search
    // a small grid and let the data fix them. Steps of 2 bytes to catch the
    // sub-word (W16/W32) operand packing VMProtect uses.
    let op_offs: Vec<i64> = (-0x10..=0x28).step_by(2).collect();
    let res_offs: Vec<i64> = (-0x10..=0x18).step_by(2).collect();
    let widths: [u32; 3] = [64, 32, 16];

    // Per handler: the (op, a_off, b_off, res_off, width) that reproduces the
    // observed result on the most instances -- the opcode's arithmetic re-derived
    // purely from runtime values.
    // Ops the family predicts (fix them, so we VALIDATE the ISA rather than
    // free-fitting any op that happens to match). "binop?" has no prediction, so
    // all ops are searched and the result is flagged as derived, not validated.
    let predicted = |fam: &str| -> Vec<Op> {
        match fam {
            "ADD" => vec![Op::Add],
            "SUB" => vec![Op::Sub],
            "NAND" => vec![Op::Nand],
            "SHL" => vec![Op::Shl],
            "SHR" => vec![Op::Shr],
            _ => OPS.to_vec(),
        }
    };
    let mut rows: Vec<(u64, String, usize, usize, Option<(Op, i64, i64, i64, u32)>)> = Vec::new();
    for (h, list) in &evs {
        let rva = h.wrapping_sub(base);
        let sig = sig_of.get(&rva).cloned().unwrap_or_else(|| "<unknown>".into());
        let fam = sig_family(&sig);
        let total = list.len();
        let mut best: Option<(Op, i64, i64, i64, u32)> = None;
        let mut best_hits = 0usize;
        if matches!(fam, "ADD" | "SUB" | "NAND" | "SHL" | "SHR" | "binop?") {
            for &w in &widths {
                for &ro in &res_offs {
                    for &op in &predicted(fam) {
                        for &oa in &op_offs {
                            for &ob in &op_offs {
                                // A real binop consumes two DISTINCT stack slots;
                                // equal slots admit trivial identities (And(x,x)=x
                                // on an unchanged cell), so exclude them.
                                if oa == ob { continue; }
                                let mut hits = 0usize;
                                for &i in list {
                                    let s = &snaps[i];
                                    let n = &snaps[i + 1];
                                    let ra = n.vsp.wrapping_add(ro as u64);
                                    let aa = s.vsp.wrapping_add(oa as u64);
                                    let ba = s.vsp.wrapping_add(ob as u64);
                                    if let (Some(res), Some(av), Some(bv)) =
                                        (at(n, ra), at(s, aa), at(s, ba))
                                        && apply(op, av, bv, w) == mask(w, res)
                                    {
                                        hits += 1;
                                    }
                                }
                                let better = hits > best_hits
                                    || (hits == best_hits
                                        && best.is_some_and(|(_, _, _, _, bw)| w > bw));
                                if hits > 0 && better {
                                    best_hits = hits;
                                    best = Some((op, oa, ob, ro, w));
                                }
                            }
                        }
                    }
                }
            }
        }
        rows.push((rva, fam.to_string(), total, best_hits, best));
    }

    rows.sort_by(|a, b| b.2.cmp(&a.2));
    println!("\nhandler re-derivation (fold families): rva  fam  n  matched  op[a,b->r,w]");
    // A SOLID proof reproduces the op on a meaningful sample (n>=8) at >=99% and
    // width>=32 (narrow widths + tiny n admit coincidence). n<8 at w>=32 is
    // anecdotal; w16-only is weak corroboration; the rest are composed/control
    // handlers whose net transform no single fixed-slot op reproduces.
    let (mut solid, mut anec, mut weak, mut attempted) = (0usize, 0usize, 0usize, 0usize);
    let mut validated_table: Vec<String> = Vec::new();
    for (rva, fam, n, hits, best) in &rows {
        if !matches!(fam.as_str(), "ADD" | "SUB" | "NAND" | "SHL" | "SHR" | "binop?") { continue; }
        attempted += 1;
        let rate = if *n > 0 { 100.0 * *hits as f64 / *n as f64 } else { 0.0 };
        let (desc, width, opname) = best.map_or(("-".into(), 0, String::new()), |(op, oa, ob, ro, w)| {
            (format!("{op:?}[{oa:+#x},{ob:+#x}->{ro:+#x},w{w}]"), w, format!("{op:?}"))
        });
        let ok99 = rate >= 99.0 && *hits > 0;
        let tag = if ok99 && width >= 32 && *n >= 8 {
            solid += 1;
            validated_table.push(format!("{rva:#09x}  {opname:<4} w{width}  (n={n}, {rate:.1}%)"));
            "SOLID"
        } else if ok99 && width >= 32 {
            anec += 1; "anec "
        } else if ok99 { weak += 1; "weak " } else { "comp " };
        println!("  {tag} {:#09x}  {:<6} n={:<4} match={:<4} ({rate:5.1}%) {desc}", rva, fam, n, hits);
    }
    println!(
        "\nfold handlers: {solid} SOLID (op proven, n>=8, w>=32, >=99%), \
         {anec} anecdotal (n<8), {weak} weak (w16), of {attempted}"
    );
    println!("\n=== runtime-validated self-VM ALU opcodes ===");
    for line in &validated_table { println!("  {line}"); }

    // Family census over ALL observed handlers.
    let mut fam_count: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, fam, _, _, _) in &rows {
        *fam_count.entry(match fam.as_str() {
            "ADD"=>"ADD","SUB"=>"SUB","NAND"=>"NAND","SHL"=>"SHL","SHR"=>"SHR",
            "LOAD"=>"LOAD","PUSH"=>"PUSH","ctrl/pop/vmexit"=>"ctrl/pop/vmexit", _=>"other"
        }).or_default() += 1;
    }
    println!("\nobserved-handler family census:");
    for (f, c) in &fam_count { println!("  {f:<16} {c}"); }
}
