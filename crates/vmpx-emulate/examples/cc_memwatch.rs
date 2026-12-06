//! Capture the integrity VM's memory traffic in the final window before the
//! "File corrupted" box, to identify the checksummed region and the expected-value
//! read that produces the mismatch. Memory recording is gated by a flow-event
//! threshold via state-dependent interest(), so the first ~88M flow events cost
//! nothing extra.
//! usage: cc_memwatch <module> [max_steps]
//!   env: VMPX_REC_AFTER (flow-event count to begin recording; default 88200000)
//!        VMPX_MEMRING (n reads/writes to keep; default 500)
//!        VMPX_FIND (hex value to flag in reads/writes)
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

#[derive(Clone, Copy)]
struct M {
    flow: u64,
    rip: u64,
    addr: u64,
    size: u32,
    write: bool,
    val: u64,
}

struct Watch {
    flow: u64,
    after: u64,
    cap: usize,
    find: Option<u64>,
    ring: Rc<RefCell<VecDeque<M>>>,
    hits: Rc<RefCell<Vec<M>>>,
}

impl Hook for Watch {
    fn interest(&self) -> Interest {
        let rec = self.flow > self.after;
        Interest { flow_all: true, read_all: rec, write_all: rec, ..Interest::NONE }
    }
    fn on_flow(&mut self, _ev: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        self.flow += 1;
        HookAction::Continue
    }
    fn on_mem(&mut self, ev: &MemEvent, cpu: &mut Cpu, mem: &mut Memory) -> HookAction {
        if self.flow <= self.after {
            return HookAction::Continue;
        }
        let write = matches!(ev.access, Access::Write);
        // Reads are reported pre-commit (ev.value is None); fetch the value.
        let val = ev
            .value
            .unwrap_or_else(|| mem.read_uint(ev.addr, (ev.size as usize).min(8)).unwrap_or(0));
        let m = M { flow: self.flow, rip: cpu.rip, addr: ev.addr, size: ev.size, write, val };
        {
            let mut r = self.ring.borrow_mut();
            if r.len() == self.cap {
                r.pop_front();
            }
            r.push_back(m);
        }
        if let Some(f) = self.find {
            if val == f || ev.addr == f {
                self.hits.borrow_mut().push(m);
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(450_000_000);
    let after: u64 = std::env::var("VMPX_REC_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(88_200_000);
    let cap: usize = std::env::var("VMPX_MEMRING").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
    let find = std::env::var("VMPX_FIND")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(vmpx_emulate::DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let accel = std::env::var_os("VMPX_NO_ACCEL").is_none();
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        accelerate_protector_loops: accel,
        ..Default::default()
    };

    let ring = Rc::new(RefCell::new(VecDeque::with_capacity(cap)));
    let hits = Rc::new(RefCell::new(Vec::new()));
    let hook = Watch {
        flow: 0,
        after,
        cap,
        find,
        ring: Rc::clone(&ring),
        hits: Rc::clone(&hits),
    };
    println!("rec_after_flow={after} memring={cap} find={find:?} max_steps={max_steps}");

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={} final_rip={:#x}", r.stop, r.steps, r.rip);
            if let Some(f) = find {
                let h = hits.borrow();
                println!("--- {} hits for {:#x} ---", h.len(), f);
                for m in h.iter() {
                    let k = if m.write { "W" } else { "R" };
                    println!("  flow {} rip={:#x} {k}{} [{:#x}] = {:#x}", m.flow, m.rip, m.size, m.addr, m.val);
                }
            }
            let ring = ring.borrow();
            println!("--- last {} mem events ---", ring.len());
            for m in ring.iter() {
                let k = if m.write { "W" } else { "R" };
                println!("flow {} rip={:#x} {k}{} [{:#x}] = {:#x}", m.flow, m.rip, m.size, m.addr, m.val);
            }
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
