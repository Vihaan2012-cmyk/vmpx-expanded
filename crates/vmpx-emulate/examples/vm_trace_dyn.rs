//! Dynamic VM dispatch tracer (devirt step 2).
//!
//! Detonates deep (set VMPX_LENIENT / VMPX_MSGBOX_OK / VMPX_OEP_KEEP_RUNNING +
//! VMPX_CMDLINE/VMPX_PROTECT_INPUT to drive the app past init) and records every
//! threaded dispatch that stays inside the VM region (.winlice): the handler it
//! jumps to, the dispatch site, and the live VM context base (rbp) and VM stack
//! pointer (rsp). The handler histogram is the VM's opcode set; the per-context
//! grouping separates the individual virtualized functions. No hardcoded
//! addresses -- the VM region is read from the section table.
//!
//! usage: vm_trace_dyn <module> [max_steps]   (env drives the deep run)
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use vmpx_emulate::{
    DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

const RSP: usize = 4;
const RBP: usize = 5;

#[derive(Clone, Copy)]
struct Dispatch {
    n: u64,
    from: u64,
    to: u64,
    rbp: u64,
    rsp: u64,
}

struct Tracer {
    lo: u64,
    hi: u64,
    n: u64,
    cap: usize,
    ring: Rc<RefCell<VecDeque<Dispatch>>>,
    hist: Rc<RefCell<BTreeMap<u64, u64>>>,
    ctxs: Rc<RefCell<BTreeMap<u64, u64>>>, // rbp -> dispatch count (one per function activation)
}

impl Hook for Tracer {
    fn interest(&self) -> Interest {
        Interest { flow: [(self.lo, self.hi), (0, 0)], flow_pages: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        // Only threaded dispatches *within* the VM region (handler -> handler).
        let inside = |v: u64| v >= self.lo && v < self.hi;
        if !inside(ev.to) || !inside(ev.from) || !matches!(ev.kind, FlowKind::Jmp | FlowKind::Ret) {
            return HookAction::Continue;
        }
        self.n += 1;
        *self.hist.borrow_mut().entry(ev.to).or_default() += 1;
        let rbp = cpu.regs[RBP];
        *self.ctxs.borrow_mut().entry(rbp).or_default() += 1;
        let d = Dispatch { n: self.n, from: ev.from, to: ev.to, rbp, rsp: cpu.regs[RSP] };
        let mut r = self.ring.borrow_mut();
        if r.len() == self.cap {
            r.pop_front();
        }
        r.push_back(d);
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(1_500_000_000);
    let cap: usize = std::env::var("VMPX_VM_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(400_000);

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let wl = pe
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".winlice"))
        .expect(".winlice section");
    let (lo, hi) = (base + u64::from(wl.virtual_address.0), base + u64::from(wl.virtual_address.0) + u64::from(wl.virtual_size));
    println!("VM region .winlice = [{lo:#x},{hi:#x})  max_steps={max_steps} ring={cap}");

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let ring = Rc::new(RefCell::new(VecDeque::with_capacity(cap)));
    let hist = Rc::new(RefCell::new(BTreeMap::new()));
    let ctxs = Rc::new(RefCell::new(BTreeMap::new()));
    let tracer = Tracer {
        lo,
        hi,
        n: 0,
        cap,
        ring: Rc::clone(&ring),
        hist: Rc::clone(&hist),
        ctxs: Rc::clone(&ctxs),
    };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let r = detonate_with(&pe, &opts, Some(Box::new(tracer))).expect("detonate");
    println!("stop={:?} steps={} final_rip={:#x}", r.stop, r.steps, r.rip);

    let hist = hist.borrow();
    let ctxs = ctxs.borrow();
    let total: u64 = hist.values().sum();
    println!("in-VM dispatches={total}  unique handlers={}  distinct contexts(rbp)={}", hist.len(), ctxs.len());
    let mut hv: Vec<_> = hist.iter().collect();
    hv.sort_by(|a, b| b.1.cmp(a.1));
    println!("--- top handlers (handler rva x count) ---");
    for (h, c) in hv.iter().take(20) {
        println!("  {:#x} (rva {:#x})  x{c}", **h, (**h).wrapping_sub(base));
    }
    println!("--- top contexts (rbp x dispatches = per-function activations) ---");
    let mut cv: Vec<_> = ctxs.iter().collect();
    cv.sort_by(|a, b| b.1.cmp(a.1));
    for (rbp, c) in cv.iter().take(12) {
        println!("  rbp={:#x}  x{c}", **rbp);
    }
    // Dump the recent dispatch ring for offline analysis.
    let mut out = String::new();
    for d in ring.borrow().iter() {
        out.push_str(&format!(
            "{} from={:#x} h={:#x}(rva {:#x}) rbp={:#x} rsp={:#x}\n",
            d.n, d.from, d.to, d.to.wrapping_sub(base), d.rbp, d.rsp
        ));
    }
    let prog = format!("{path}.vmtrace.txt");
    std::fs::write(&prog, &out).unwrap();
    println!("WROTE dispatch ring -> {prog} ({} entries)", ring.borrow().len());
}
