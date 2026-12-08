//! Capture EVERY virtualized function's handler sequence in one detonation
//! (devirt step 4 input, all-entries variant of `vm_func_capture`).
//!
//! Detonates deep and records every entry->exit span that passes through the
//! `.winlice` VM region: each native `call`/`jmp` into the region opens a span,
//! each `ret`/`jmp` back out closes it (a `call` out to a native API and its
//! return do NOT -- the span continues). Spans are grouped by entry RVA, so each
//! distinct virtualized function gets its own ordered handler list. The run does
//! not stop at the first exit, so one detonation yields all the entries the
//! program actually exercises.
//!
//! usage: vm_func_capture_all <module> [max_steps]   (env drives the deep run)
use std::cell::RefCell;
use std::rc::Rc;

use vmpx_emulate::{
    DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

const RBP: usize = 5;

struct Capture {
    lo: u64,
    hi: u64,
    total: usize,
    cap: usize,
    // Live VM context base (rbp) -> (first handler seen, distinct handler set,
    // ordered handler sequence capped at SEQ_CAP). The Oreans VM switches rbp per
    // function activation, so grouping by rbp recovers every virtualized function
    // the run exercises; the ordered sequence is what vm_cfg needs to recover the
    // function's CFG (consecutive transitions = edges).
    ctx: Rc<
        RefCell<
            std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u64>, Vec<u64>)>,
        >,
    >,
}

const SEQ_CAP: usize = 200_000;

impl Hook for Capture {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        let inside = |v: u64| v >= self.lo && v < self.hi;
        // Threaded dispatch that stays inside the VM region: handler -> handler.
        if inside(ev.to) && inside(ev.from) && matches!(ev.kind, FlowKind::Jmp | FlowKind::Ret) {
            let rbp = cpu.regs[RBP];
            let mut m = self.ctx.borrow_mut();
            let slot = m
                .entry(rbp)
                .or_insert_with(|| (ev.to, std::collections::BTreeSet::new(), Vec::new()));
            slot.1.insert(ev.to);
            if slot.2.len() < SEQ_CAP {
                slot.2.push(ev.to);
            }
            self.total += 1;
            if self.total > self.cap {
                return HookAction::Stop;
            }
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

    use std::collections::BTreeSet;
    let ctx = Rc::new(RefCell::new(std::collections::BTreeMap::new()));
    let cap = Capture { lo, hi, total: 0, cap: 300_000_000, ctx: Rc::clone(&ctx) };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let r = detonate_with(&pe, &opts, Some(Box::new(cap))).expect("detonate");
    let ctx = ctx.borrow();
    println!("stop={:?} steps={} VM contexts(rbp)={}", r.stop, r.steps, ctx.len());
    if ctx.is_empty() {
        println!("(no VM dispatch seen -- raise steps / check env)");
        return;
    }

    // Each distinct rbp is one virtualized-function activation. Dedupe the set of
    // handler sets so functions that only differ by stack depth collapse, and
    // union everything for the full handler pool.
    let mut all_handlers: BTreeSet<u64> = BTreeSet::new();
    // (entry rva, rbp, distinct handler rvas, ordered handler rva sequence)
    let mut funcs: Vec<(u64, u64, BTreeSet<u64>, Vec<u64>)> = Vec::new();
    for (rbp, (first, handlers, seq)) in ctx.iter() {
        let hset: BTreeSet<u64> = handlers.iter().map(|h| h.wrapping_sub(base)).collect();
        for &h in &hset {
            all_handlers.insert(h);
        }
        let oseq: Vec<u64> = seq.iter().map(|h| h.wrapping_sub(base)).collect();
        funcs.push((first.wrapping_sub(base), *rbp, hset, oseq));
    }
    funcs.sort_by(|a, b| b.2.len().cmp(&a.2.len()));
    println!(
        "VM FUNCTION ACTIVATIONS (rbp contexts): {}   TOTAL DISTINCT HANDLERS: {}",
        funcs.len(),
        all_handlers.len()
    );

    let out_dir = format!("{path}.vmfuncs");
    std::fs::create_dir_all(&out_dir).unwrap();
    let mut index = String::new();
    for (i, (entry, rbp, handlers, oseq)) in funcs.iter().enumerate() {
        index.push_str(&format!(
            "ctx{i:03} entry~0x{entry:x} rbp=0x{rbp:x}: {} distinct handlers, {} dispatches\n",
            handlers.len(),
            oseq.len()
        ));
        // distinct set (for classification) + ordered sequence (for vm_cfg / lift)
        let mut s = String::new();
        for h in handlers {
            s.push_str(&format!("{h:#x}\n"));
        }
        std::fs::write(format!("{out_dir}/ctx{i:03}.txt"), &s).unwrap();
        let mut os = String::new();
        for h in oseq {
            os.push_str(&format!("{h:#x}\n"));
        }
        std::fs::write(format!("{out_dir}/ctx{i:03}.seq.txt"), &os).unwrap();
    }
    std::fs::write(format!("{out_dir}/index.txt"), &index).unwrap();
    let mut combined = String::new();
    for h in &all_handlers {
        combined.push_str(&format!("{h:#x}\n"));
    }
    std::fs::write(format!("{out_dir}/all_handlers.txt"), &combined).unwrap();
    println!("WROTE per-context handler sets + all_handlers.txt + index.txt -> {out_dir}");
    for line in index.lines().take(15) {
        println!("  {line}");
    }
}
