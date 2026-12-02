//! Capture esi (the CRC accumulator) at ENTRY and EXIT of the 388-byte guard loop
//! @0x14374be72..0x14374bee2, to decide if the loop is seeded 0 or chained.
//! usage: guard_esi <exe> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const TOP: u64 = 0x1_4374_be72;
const JNE: u64 = 0x1_4374_bee2;

struct Probe {
    entry: Rc<RefCell<Option<u64>>>,
    last_body: Rc<RefCell<Option<u64>>>,
    iters: Rc<RefCell<u64>>,
}
impl Hook for Probe {
    fn interest(&self) -> Interest { Interest { flow_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        let esi = cpu.reg(Register::ESI).unwrap_or(0) & 0xffff_ffff;
        if ev.to == TOP && self.entry.borrow().is_none() {
            *self.entry.borrow_mut() = Some(esi);
        }
        if ev.from == JNE {
            *self.last_body.borrow_mut() = Some(esi);
            *self.iters.borrow_mut() += 1;
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let pe = PeImage::parse(&bytes).unwrap();
    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let entry = Rc::new(RefCell::new(None));
    let last_body = Rc::new(RefCell::new(None));
    let iters = Rc::new(RefCell::new(0));
    let hook = Probe { entry: Rc::clone(&entry), last_body: Rc::clone(&last_body), iters: Rc::clone(&iters) };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
    println!("loop entry esi = {:?}", entry.borrow().map(|v| format!("{v:#010x}")));
    println!("loop last-body esi = {:?}", last_body.borrow().map(|v| format!("{v:#010x}")));
    println!("iterations counted = {}", iters.borrow());
}
