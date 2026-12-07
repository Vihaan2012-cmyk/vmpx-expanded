//! Capture one complete VM function's handler sequence (devirt step 4 input).
//!
//! Detonates deep and records the FIRST virtualized function executed: from the
//! native `call` that enters `.winlice` to the `ret` that leaves it, every in-VM
//! dispatch target (the ordered handler sequence) is logged, then the run stops.
//! That ordered handler list is the program `vm_compose` chains into the
//! function's net semantics.
//!
//! usage: vm_func_capture <module> [max_steps]   (env drives the deep run)
use std::cell::RefCell;
use std::rc::Rc;

use vmpx_emulate::{
    DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

struct Capture {
    lo: u64,
    hi: u64,
    base: u64,
    started: bool,
    done: bool,
    entry_from: u64,
    entry_to: u64,
    seq: Rc<RefCell<Vec<u64>>>, // ordered handler VAs
    rbp0: u64,
}

impl Hook for Capture {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        if self.done {
            return HookAction::Continue;
        }
        let inside = |v: u64| v >= self.lo && v < self.hi;
        if !self.started {
            // Function entry: a transfer from native code into the VM region.
            if inside(ev.to) && !inside(ev.from) && matches!(ev.kind, FlowKind::Call | FlowKind::Jmp) {
                self.started = true;
                self.entry_from = ev.from;
                self.entry_to = ev.to;
                self.rbp0 = cpu.regs[5];
                self.seq.borrow_mut().push(ev.to);
            }
            return HookAction::Continue;
        }
        // Recording: log every dispatch that stays in the VM region.
        if inside(ev.to) && inside(ev.from) && matches!(ev.kind, FlowKind::Jmp | FlowKind::Ret) {
            self.seq.borrow_mut().push(ev.to);
            // Safety cap.
            if self.seq.borrow().len() > 2_000_000 {
                self.done = true;
                return HookAction::Stop;
            }
        }
        // Exit: the first transfer that leaves the VM region back to native code.
        if inside(ev.from) && !inside(ev.to) && matches!(ev.kind, FlowKind::Ret | FlowKind::Jmp) {
            self.done = true;
            return HookAction::Stop;
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(1_500_000_000);

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let wl = pe.sections.iter().find(|s| s.name.eq_ignore_ascii_case(".winlice")).expect(".winlice");
    let lo = base + u64::from(wl.virtual_address.0);
    let hi = lo + u64::from(wl.virtual_size);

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

    let seq = Rc::new(RefCell::new(Vec::new()));
    let cap = Capture {
        lo,
        hi,
        base,
        started: false,
        done: false,
        entry_from: 0,
        entry_to: 0,
        seq: Rc::clone(&seq),
        rbp0: 0,
    };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let r = detonate_with(&pe, &opts, Some(Box::new(cap))).expect("detonate");
    let seq = seq.borrow();
    println!("stop={:?} steps={} captured handlers={}", r.stop, r.steps, seq.len());
    if seq.is_empty() {
        println!("(no VM function entered -- raise steps / check env)");
        return;
    }
    // Distinct handlers used + the ordered program (as RVAs).
    let distinct: std::collections::BTreeSet<u64> = seq.iter().copied().collect();
    println!("entry handler rva {:#x}  distinct handlers {}", seq[0].wrapping_sub(base), distinct.len());
    let out = format!("{path}.vmfunc.txt");
    let mut s = String::new();
    for h in seq.iter() {
        s.push_str(&format!("{:#x}\n", h.wrapping_sub(base)));
    }
    std::fs::write(&out, &s).unwrap();
    println!("WROTE ordered handler sequence ({} entries) -> {out}", seq.len());
}
