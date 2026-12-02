//! Dynamic self-VM decode: detonate the image and hook the VM dispatch site so we
//! observe each handler the VM jumps to WITH the real runtime VM state (VIP, keys)
//! the emulator carries — the decode the static codec model can't represent.
//! usage: vm_trace <image> <dispatch_va_hex> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

type Access3 = (i64, u64, bool); // (vsp-relative offset, value, is_write)

struct Trace {
    dispatch: u64,
    hits: Rc<RefCell<Vec<(u64, u64, u64, u64)>>>, // (handler rbx, vip rsi, key r10, vsp r9)
    cur_handler: u64,
    cur_vsp: u64,
    // first-seen VM-stack access pattern per handler (the operand/result shape).
    effects: Rc<RefCell<std::collections::BTreeMap<u64, Vec<Access3>>>>,
    recording: Vec<Access3>,
    // per-dispatch sequence: (handler, vsp, vip, top-of-stack) = the VM program trace.
    seq: Rc<RefCell<Vec<(u64, u64, u64, u64)>>>,
    // VMTRACE_LIC: watch the licensing region (rva 0xe000-0x17000); log the VM-dispatch
    // index when native control enters it, to correlate the license check with the VM.
    base: u64,
    lic_watch: bool,
    lic_lo: u64,
    lic_hi: u64,
    guards_passed: u64,
}
impl Hook for Trace {
    fn interest(&self) -> Interest { Interest { flow_all: true, read_all: true, write_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, m: &mut Memory) -> HookAction {
        // Integrity-guard neutralization (from oep_pass): every failed guard funnels
        // to RaiseHardError via the shared trampoline with rbx = the raise target;
        // undo the offset (rbx -= rax) so it takes the PASS continuation instead of
        // bailing to ExitProcess. One rule covers every guard on this path.
        const TRAMP: u64 = 0x1433e5ddf;
        const RAISE: u64 = 0x143585011;
        if ev.to == TRAMP && cpu.reg(Register::RBX) == Some(RAISE) {
            self.guards_passed += 1;
            if self.guards_passed <= 4 {
                // Full-state diagnostic: dump every register + the source of the jump,
                // so we can see which register (if any) is the real guard offset and
                // what the correct pass target is.
                use Register::*;
                let g = |r| cpu.reg(r).unwrap_or(0);
                eprintln!(
                    "GUARD-HIT #{} from={:#x} rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} rsp={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                    self.guards_passed, ev.from, g(RAX), g(RBX), g(RCX), g(RDX), g(RSI), g(RDI), g(RBP), g(RSP), g(R8), g(R9), g(R10), g(R11), g(R12), g(R13), g(R14), g(R15)
                );
            }
            if std::env::var("VMTRACE_NOFIX").is_err() {
                if let (Some(rbx), Some(rax)) = (cpu.reg(Register::RBX), cpu.reg(Register::RAX)) {
                    cpu.set_reg(Register::RBX, rbx.wrapping_sub(rax));
                }
            }
        }
        if ev.from == self.dispatch {
            if self.cur_handler != 0 {
                let mut eff = self.effects.borrow_mut();
                eff.entry(self.cur_handler).or_insert_with(|| std::mem::take(&mut self.recording));
            }
            self.recording.clear();
            let rbx = cpu.reg(Register::RBX).unwrap_or(0);
            let rsi = cpu.reg(Register::RSI).unwrap_or(0);
            let r10 = cpu.reg(Register::R10).unwrap_or(0);
            let r9 = cpu.reg(Register::R9).unwrap_or(0);
            // top-of-VM-stack qword (the just-pushed / result value).
            let mut buf = [0u8; 8];
            let tos = if m.read(r9, &mut buf).is_ok() { u64::from_le_bytes(buf) } else { 0 };
            self.hits.borrow_mut().push((rbx, rsi, r10, r9));
            self.seq.borrow_mut().push((ev.to, r9, rsi, tos));
            self.cur_handler = ev.to;
            self.cur_vsp = r9;
        }
        if self.lic_watch {
            let rva = ev.to.wrapping_sub(self.base);
            if (self.lic_lo..=self.lic_hi).contains(&rva) {
                eprintln!(
                    "LIC rva={rva:#x} at dispatch #{} step={}",
                    self.seq.borrow().len(),
                    0u64, // step not tracked on flow; presence is the signal
                );
            }
        }
        HookAction::Continue
    }
    fn on_mem(&mut self, ev: &MemEvent, _cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        // record only VM-stack-window accesses, only while we have not yet stored
        // this handler's effect (first occurrence).
        if self.cur_handler != 0 && !self.effects.borrow().contains_key(&self.cur_handler) {
            let off = ev.addr.wrapping_sub(self.cur_vsp) as i64;
            if (-0x80..=0x80).contains(&off) {
                self.recording.push((off, ev.value.unwrap_or(0), ev.access == Access::Write));
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let dispatch = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("dispatch va");
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let pe = PeImage::parse(&bytes).unwrap();
    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let hits = Rc::new(RefCell::new(Vec::new()));
    let effects = Rc::new(RefCell::new(std::collections::BTreeMap::new()));
    let seq = Rc::new(RefCell::new(Vec::new()));
    let hook = Trace {
        dispatch,
        hits: Rc::clone(&hits),
        cur_handler: 0,
        cur_vsp: 0,
        effects: Rc::clone(&effects),
        recording: Vec::new(),
        seq: Rc::clone(&seq),
        base: pe.optional.image_base.0,
        lic_watch: std::env::var("VMTRACE_LIC").is_ok(),
        lic_lo: std::env::var("VMTRACE_LIC_LO").ok().and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()).unwrap_or(0xe000),
        lic_hi: std::env::var("VMTRACE_LIC_HI").ok().and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()).unwrap_or(0x17000),
        guards_passed: 0,
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
    let hits = hits.borrow();
    println!("VM dispatches observed: {}", hits.len());
    let base = pe.optional.image_base.0;
    // per-handler: count + the VSP delta it produced (next dispatch's r9 - this r9),
    // which classifies the VM op: -8 push, +8 pop, 0 unary/branch, +8..+N binop fold.
    let mut stat: std::collections::BTreeMap<u64, (u64, std::collections::BTreeMap<i64, u64>)> =
        std::collections::BTreeMap::new();
    for w in hits.windows(2) {
        let (rbx, _, _, r9) = w[0];
        let next_r9 = w[1].3;
        let delta = next_r9.wrapping_sub(r9) as i64;
        let e = stat.entry(rbx).or_default();
        e.0 += 1;
        *e.1.entry(delta).or_default() += 1;
    }
    println!("distinct handlers (VM opcodes): {}", stat.len());
    let mut by_freq: Vec<_> = stat.into_iter().collect();
    by_freq.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    // Devirtualized program: classify each dispatch by its handler's dominant
    // VSP delta and emit a readable op stream, segmenting at VIP discontinuities
    // (a new bytecode range = a new VM function run).
    let kind_of: std::collections::BTreeMap<u64, i64> = by_freq
        .iter()
        .map(|(h, (_, d))| (*h, d.iter().max_by_key(|(_, c)| **c).map(|(k, _)| *k).unwrap_or(0)))
        .collect();
    let seq = seq.borrow();
    println!("\n=== devirtualized op stream (first VM function) ===");
    let mut prev_vip = 0u64;
    let mut emitted = 0;
    for (i, (h, vsp, vip, tos)) in seq.iter().enumerate() {
        if i > 0 && prev_vip != 0 && vip.abs_diff(prev_vip) > 0x400 {
            println!("  ---- VM function boundary (VIP {prev_vip:#x} -> {vip:#x}) ----");
            if emitted > 60 { break; }
        }
        prev_vip = *vip;
        let d = kind_of.get(h).copied().unwrap_or(0);
        let op = match d {
            -8 => format!("push.q   {tos:#018x}"),
            -4 => format!("push.d   {:#010x}", *tos as u32),
            -2 => format!("push.w   {:#06x}", *tos as u16),
            0 => format!("reg/ld   tos={tos:#x}"),
            d if d < 0 => format!("push{d}  {tos:#x}"),
            d if d >= 112 => format!("vmexit/restore (+{d})"),
            d => format!("binop{d:+}  -> {tos:#x}"),
        };
        println!("  [{i:4}] h={:#08x} vsp={:#06x} {op}", h.wrapping_sub(base) & 0xffffff, *vsp & 0xffff);
        emitted += 1;
        if emitted > 80 { break; }
    }
    // Full machine-readable opcode table (ALL handlers) for the coverage-union
    // driver: `OPC rva=.. n=.. dvsp=.. kind=.. reads=.. writes=..`.
    println!("\n=== opcode inventory ({} handlers) ===", by_freq.len());
    let eff = effects.borrow();
    for (rbx, (n, deltas)) in by_freq.iter() {
        let dom = deltas.iter().max_by_key(|(_, c)| **c).map(|(d, _)| *d).unwrap_or(0);
        let kind = match dom { d if d < 0 => "push", 0 => "unary", _ => "fold" };
        let (reads, writes) = eff.get(rbx).map_or((0, 0), |v| {
            (v.iter().filter(|(_, _, w)| !w).count(), v.iter().filter(|(_, _, w)| *w).count())
        });
        println!(
            "OPC rva={:#08x} n={n} dvsp={dom} kind={kind} reads={reads} writes={writes}",
            rbx.wrapping_sub(base)
        );
    }
}
