//! Pass the 0x1435d068a integrity guard AT THE SOURCE: the compare block loads the
//! chained-CRC result via `mov eax,[r11]` @0x14375840d, then
//!   eax^=r9d; eax^=0xA62D8438; eax^=ebp; bswap; ror 2; sbb eax,0xA3DB48E
//! For a PASS the pre-sbb eax must be 0xA3DB48E (CF=0 -> eax=0, so the downstream
//! `xor r9,rax` and `adc rbx,rax` are no-ops AND the key stays correct). Invert the
//! transform and overwrite [r11] at the read (the hook fires before the load commits):
//!   [r11] = bswap(rol(0xA3DB48E,2)) ^ r9d ^ 0xA62D8438 ^ ebp
//! usage: guard_pass3 <exe> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, Hook, HookAction,
    Interest, MemEvent, Memory, SysDllDb, Access, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const READ_RIP: u64 = 0x1_4375_840d; // mov eax,[r11]
const EXPECT: u32 = 0x0a3d_b48e;
const MIX: u32 = 0xa62d_8438;

struct Fix { hits: Rc<RefCell<u64>> }
impl Hook for Fix {
    fn interest(&self) -> Interest { Interest { read_all: true, ..Interest::NONE } }
    fn on_mem(&mut self, ev: &MemEvent, cpu: &mut Cpu, mem: &mut Memory) -> HookAction {
        if ev.access == Access::Read && ev.size == 4 && cpu.rip == READ_RIP {
            let r9d = cpu.reg(Register::R9).unwrap_or(0) as u32;
            let ebp = cpu.reg(Register::RBP).unwrap_or(0) as u32;
            let target = EXPECT.rotate_left(2).swap_bytes(); // bswap(rol(EXPECT,2))
            let val = target ^ r9d ^ MIX ^ ebp;
            let _ = mem.write(ev.addr, &val.to_le_bytes());
            let mut h = self.hits.borrow_mut(); *h += 1;
            if *h <= 10 {
                eprintln!("FIX#{}: [r11={:#x}] <- {:#010x}  (r9d={r9d:#010x} ebp={ebp:#010x})",
                          *h, ev.addr, val);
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
    let hook = Fix { hits: Rc::clone(&hits) };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    println!("stop={:?} steps={} rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
    println!("guard-reads fixed: {}", hits.borrow());
}
