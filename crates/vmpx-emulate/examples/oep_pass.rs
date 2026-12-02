//! Neutralize VMProtect self-integrity guards during detonation so the packer
//! reaches the OEP. A guard computes `rbx = base + offset` (offset nonzero when a
//! hash check fails) then dispatches via the shared trampoline 0x1433e5ddf; a
//! failed guard lands rbx on the RaiseHardError target. We undo the offset
//! (rbx -= rax) at that dispatch so rbx = base = the PASS continuation. One rule
//! covers every guard that funnels to the same RaiseHardError via the same
//! trampoline. usage: oep_pass <exe> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;

use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const RAISE: u64 = 0x143585011; // the integrity-failure RaiseHardError target
const TRAMP: u64 = 0x1433e5ddf; // shared dispatch trampoline

struct Pass {
    hits: Rc<RefCell<u64>>,
}
impl Hook for Pass {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if ev.to == TRAMP && cpu.reg(Register::RBX) == Some(RAISE) {
            let rbx = cpu.reg(Register::RBX).unwrap();
            let rax = cpu.reg(Register::RAX).unwrap();
            cpu.set_reg(Register::RBX, rbx.wrapping_sub(rax)); // base = pass target
            let mut h = self.hits.borrow_mut();
            *h += 1;
            if *h <= 20 {
                eprintln!("PASS: neutralized integrity guard #{} (rbx {rbx:#x} -> {:#x})", *h, rbx.wrapping_sub(rax));
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(2_000_000_000);
    let pe = PeImage::parse(&bytes).unwrap();

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        ..Default::default()
    };
    let hits = Rc::new(RefCell::new(0u64));
    let hook = Pass { hits: Rc::clone(&hits) };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    println!("stop={:?} steps={} rip={:#x} oep={:?} guards_neutralized={}", r.stop, r.steps, r.rip, r.observed.oep, *hits.borrow());
}
