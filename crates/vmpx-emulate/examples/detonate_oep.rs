//! Statically unpack a packed PE, override the entry to the OEP, and detonate
//! from there — bypassing the virtualized loader (its anti-emulation bail AND its
//! packed-data CRC) to validate whether a NATIVE graft in the unpacked image runs.
//! usage: detonate_oep <packed.exe> <oep_rva_hex> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use vmpx_emulate::{
    Access, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook, HookAction, MemEvent, Memory,
    detonate_with,
};
use vmpx_pe::PeImage;

const BASE: u64 = 0x1_4000_0000;

#[derive(Default)]
struct State {
    exec_stub: bool,
    rdata_flip: Option<u8>,
    exec_text: bool,
    wrote: Vec<String>,
}
struct Watch(Rc<RefCell<State>>);
impl Hook for Watch {
    fn on_mem(&mut self, ev: &MemEvent, _c: &mut Cpu, m: &mut Memory) -> HookAction {
        if ev.access == Access::Write {
            let rva = ev.addr.wrapping_sub(BASE);
            if rva == 0x505e {
                self.0.borrow_mut().rdata_flip = ev.value.map(|v| v as u8);
            }
            // Capture stdout-ish writes: a WriteFile buffer often passes through a
            // byte copy; instead just sniff "TOKEN=" wherever it is written.
            let _ = m;
        }
        HookAction::Continue
    }
    fn on_flow(&mut self, ev: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        let to = ev.to.wrapping_sub(BASE);
        let mut s = self.0.borrow_mut();
        if (0x3f300..0x3f320).contains(&to) {
            s.exec_stub = true;
        }
        if (0x1000..0x4000).contains(&to) {
            s.exec_text = true;
        }
        let _ = FlowKind::Jmp;
        HookAction::Continue
    }
}

fn main() {
    let mut a = std::env::args().skip(1);
    let path = a.next().expect("usage: detonate_oep <packed.exe> <oep_rva_hex> [max_steps]");
    let oep = u32::from_str_radix(a.next().expect("oep").trim_start_matches("0x"), 16).unwrap();
    let max_steps: u64 = a.next().map_or(40_000_000, |s| s.parse().unwrap());
    let packed = std::fs::read(&path).expect("read");
    let mut img = vmpx_unpack::unpack_to_mapped_image(&packed, vmpx_unpack::UnpackLimits::default())
        .expect("static unpack")
        .image;
    // Override AddressOfEntryPoint -> OEP.
    let pe_off = u32::from_le_bytes(img[0x3c..0x40].try_into().unwrap()) as usize;
    img[pe_off + 40..pe_off + 44].copy_from_slice(&oep.to_le_bytes());
    let pe = PeImage::parse(&img).expect("parse unpacked");
    println!("entry now rva {:#x}", pe.optional.address_of_entry_point.0);

    let state = Rc::new(RefCell::new(State::default()));
    let watch = Box::new(Watch(Rc::clone(&state)));
    let opts = DetonateOptions { max_steps, accelerate_protector_loops: false, ..Default::default() };
    match detonate_with(&pe, &opts, Some(watch)) {
        Ok(r) => {
            let s = state.borrow();
            println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
            println!("reached .text   : {}", s.exec_text);
            println!("EXECUTED stub   : {}", s.exec_stub);
            println!(".rdata[505e]<-  : {:?}  ('A'=0x41, 'B'=0x42)", s.rdata_flip);
            let _ = &s.wrote;
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
