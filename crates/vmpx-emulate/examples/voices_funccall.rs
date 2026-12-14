//! Call one internal VM function directly in the CONTAINED emulator (entry_override)
//! and record the in-image control-flow transfers. Tests whether starting at the
//! function entry -- so the `push-seed; call bootstrap` stub derives the VIP
//! concretely -- threads the VM dispatch where a cold static start cannot.
//!
//! usage: voices_funccall <module> <rva_hex> [max_steps] [--snap]
//! With --snap: run DllMain first to a snapshot, then call from that state.
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use vmpx_emulate::{
    Cpu, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, detonate, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

struct Trace {
    lo: u64,
    hi: u64,
    base: u64,
    seq: Rc<RefCell<Vec<(u64, FlowKind)>>>,
    first: Rc<RefCell<Option<[u64; 16]>>>,
    cap: usize,
}
impl Hook for Trace {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        let inside = |v: u64| v >= self.lo && v < self.hi;
        if self.first.borrow().is_none() {
            *self.first.borrow_mut() = Some(cpu.regs);
        }
        if matches!(ev.kind, FlowKind::Jmp | FlowKind::Ret | FlowKind::Call) && inside(ev.to) {
            self.seq.borrow_mut().push((ev.to, ev.kind));
            if self.seq.borrow().len() > self.cap {
                return HookAction::Stop;
            }
        }
        HookAction::Continue
    }
}

fn exref(pe: &PeImage) -> std::collections::BTreeMap<String, Vec<vmpx_emulate::SymbolOrOrdinal>> {
    let mut r = export_reference_from_imports(pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    mods.extend(r.keys().cloned());
    for m in mods {
        if let Some(n) = db.exports(&m) {
            r.insert(m, n);
        }
    }
    r
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(5_000_000);
    let use_snap = a.iter().any(|x| x == "--snap");

    let bytes = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let lo = base;
    let hi = base + u64::from(pe.optional.size_of_image);
    let fn_va = base + rva;

    let snap = PathBuf::from(format!("{path}.dllmain.snap"));
    if use_snap && !snap.exists() {
        let o1 = DetonateOptions {
            max_steps,
            export_reference: exref(&pe),
            save_snapshot: Some(snap.clone()),
            ..Default::default()
        };
        let r1 = detonate(&pe, &o1).expect("phase1");
        eprintln!("[snap] stop={:?} steps={} written={}", r1.stop, r1.steps, snap.exists());
    }

    let seq = Rc::new(RefCell::new(Vec::new()));
    let first = Rc::new(RefCell::new(None));
    let tr = Trace { lo, hi, base, seq: Rc::clone(&seq), first: Rc::clone(&first), cap: 200_000 };

    let opts = DetonateOptions {
        max_steps,
        export_reference: exref(&pe),
        entry_override: Some(fn_va),
        args: vec![0, 0, 0, 0],
        start_from_snapshot: if use_snap && snap.exists() { Some(snap.clone()) } else { None },
        ..Default::default()
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(tr))).expect("detonate");
    let seq = seq.borrow();
    let distinct: std::collections::BTreeSet<u64> = seq.iter().map(|(t, _)| *t).collect();
    eprintln!(
        "fn {rva:#x}: stop={:?} steps={} in-image transfers={} distinct={}",
        r.stop, r.steps, seq.len(), distinct.len()
    );
    if let Some(regs) = *first.borrow() {
        eprintln!(
            "  first-event regs: rdx={:#x} rsp={:#x} rbp={:#x} r8={:#x} r9={:#x} r10={:#x}",
            regs[2], regs[4], regs[5], regs[8], regs[9], regs[10]
        );
    }
    // The ordered handler RVAs (dispatch targets), for devirt.
    if !seq.is_empty() {
        let out = format!("{path}.{rva:x}.vmseq.txt");
        let mut s = String::new();
        for (t, k) in seq.iter() {
            s.push_str(&format!("{:#x} {:?}\n", t.wrapping_sub(base), k));
        }
        std::fs::write(&out, &s).unwrap();
        eprintln!("  WROTE {} transfers -> {out}", seq.len());
    }
}
