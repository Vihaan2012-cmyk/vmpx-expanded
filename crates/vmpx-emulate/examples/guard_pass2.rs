//! Neutralize the 0x1435d068a integrity guard by undoing ALL hash-derived register
//! corruption at the shared trampoline, not just rbx (which is why oep_pass faulted).
//! Compare block: `sbb eax,0xA3DB48E; xor r9,rax; movsxd rax,eax; adc rbx,rax; jmp TRAMP`.
//! rax (hash error) corrupts BOTH r9 (xor, zero-ext eax) and rbx (adc, sign-ext eax).
//! xor is self-inverse, so at TRAMP undo: rbx -= rax ; r9 ^= (rax & 0xffffffff).
//! usage: guard_pass2 <exe> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const RAISE: u64 = 0x1_4358_5011;
const TRAMP: u64 = 0x1_433e_5ddf;

struct Pass { hits: Rc<RefCell<u64>>, ring: Rc<RefCell<Vec<(u64, u64, u64)>>> }
impl Hook for Pass {
    fn interest(&self) -> Interest { Interest { flow_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        {
            let mut r = self.ring.borrow_mut();
            r.push((ev.from, ev.to, cpu.reg(Register::RAX).unwrap_or(0)));
            if r.len() > 48 { r.remove(0); }
        }
        if ev.to == TRAMP && cpu.reg(Register::RBX) == Some(RAISE) {
            let rbx = cpu.reg(Register::RBX).unwrap();
            let rax = cpu.reg(Register::RAX).unwrap();
            let r9 = cpu.reg(Register::R9).unwrap();
            cpu.set_reg(Register::RBX, rbx.wrapping_sub(rax));   // undo adc rbx,rax
            cpu.set_reg(Register::R9, r9 ^ (rax & 0xffff_ffff)); // undo xor r9,rax (zero-ext eax)
            let mut h = self.hits.borrow_mut(); *h += 1;
            if *h <= 10 {
                eprintln!("PASS#{}: rbx {rbx:#x}->{:#x}  r9 {r9:#x}->{:#x}",
                          *h, rbx.wrapping_sub(rax), r9 ^ (rax & 0xffff_ffff));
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
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) { export_reference.insert((*m).to_owned(), n); }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let hits = Rc::new(RefCell::new(0));
    let ring = Rc::new(RefCell::new(Vec::new()));
    let hook = Pass { hits: Rc::clone(&hits), ring: Rc::clone(&ring) };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    println!("stop={:?} steps={} rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
    println!("guards neutralized: {}", hits.borrow());
    println!("=== last flow transfers before stop (from -> to | rax) ===");
    for (f, t, rax) in ring.borrow().iter() {
        println!("  {f:#014x} -> {t:#014x}   rax={rax:#x}");
    }
}
