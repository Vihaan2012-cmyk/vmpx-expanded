//! Find the ROOT VM function: call each candidate RVA cold in the contained
//! emulator and count how many times its trace reaches the TRUE VM dispatcher
//! (a `jmp r10` site, default 0x82565c). A real VM root sets up its own context
//! (VIP/handler) from seed+image, so cold execution threads the dispatcher many
//! times; an interior continuation faults, and a non-VM function never hits it.
//!
//! usage: voices_vmroot <module> <dispatcher_rva_hex> <rvas_file> [max_steps]
//!   rvas_file: one RVA per line (hex, "0x" optional; trailing tokens ignored).
use std::cell::RefCell;
use std::rc::Rc;

use vmpx_emulate::{
    Cpu, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

struct Count {
    disp_va: u64,
    lo: u64,
    hi: u64,
    hits: Rc<RefCell<u64>>,
    xfers: Rc<RefCell<u64>>,
    cap: u64,
}
impl Hook for Count {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, _cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        let inside = |v: u64| v >= self.lo && v < self.hi;
        if inside(ev.to) && matches!(ev.kind, FlowKind::Jmp | FlowKind::Ret | FlowKind::Call) {
            *self.xfers.borrow_mut() += 1;
        }
        if ev.from == self.disp_va || ev.to == self.disp_va {
            *self.hits.borrow_mut() += 1;
        }
        if *self.xfers.borrow() > self.cap {
            return HookAction::Stop;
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
    let disp_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let rvas_file = a[3].clone();
    let max_steps: u64 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1_500_000);

    let bytes = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let lo = base;
    let hi = base + u64::from(pe.optional.size_of_image);
    let disp_va = base + disp_rva;
    let xref = exref(&pe);

    let mut rvas: Vec<u64> = Vec::new();
    for line in std::fs::read_to_string(&rvas_file).unwrap().lines() {
        let tok = line.split_whitespace().next().unwrap_or("");
        if let Ok(v) = u64::from_str_radix(tok.trim_start_matches("0x"), 16) {
            rvas.push(v);
        }
    }
    rvas.sort_unstable();
    rvas.dedup();
    eprintln!("testing {} candidate RVAs for dispatcher {disp_rva:#x} ...", rvas.len());

    let mut scored: Vec<(u64, u64, u64, String)> = Vec::new();
    for rva in rvas {
        let hits = Rc::new(RefCell::new(0u64));
        let xfers = Rc::new(RefCell::new(0u64));
        let c = Count {
            disp_va,
            lo,
            hi,
            hits: Rc::clone(&hits),
            xfers: Rc::clone(&xfers),
            cap: 100_000,
        };
        let opts = DetonateOptions {
            max_steps,
            export_reference: xref.clone(),
            entry_override: Some(base + rva),
            args: vec![0, 0, 0, 0],
            ..Default::default()
        };
        let stop = match detonate_with(&pe, &opts, Some(Box::new(c))) {
            Ok(r) => format!("{:?}", r.stop),
            Err(e) => format!("Err({e:?})"),
        };
        let h = *hits.borrow();
        let x = *xfers.borrow();
        // Record every candidate; rank by threading depth (transfers). A decodable
        // standalone root threads deeply AND returns cleanly (stop=Reached); a
        // host-gated/interior one faults early.
        if x > 500 {
            eprintln!("  [deep] rva={rva:#x} transfers={x} disp_hits={h} stop={stop}");
        }
        scored.push((x, h, rva, stop));
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    eprintln!("=== candidates ranked by VM threading depth (transfers, disp_hits, rva, stop) ===");
    for (x, h, rva, stop) in scored.iter().take(30) {
        eprintln!("  transfers={x:<7} disp_hits={h:<6} rva={rva:#x} stop={stop}");
    }
    let clean_deep = scored.iter().filter(|(x, _, _, s)| *x > 500 && s.contains("Reached")).count();
    let any_disp = scored.iter().filter(|(_, h, _, _)| *h > 0).count();
    eprintln!("--- summary: {clean_deep} candidate(s) threaded >500 transfers AND returned cleanly; {any_disp} reached dispatcher {disp_rva:#x} ---");
}
