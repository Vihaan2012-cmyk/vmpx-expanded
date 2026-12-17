//! From-entry detonation probe with a watch hook that proves whether our graft
//! (detour @0x1764, stub @0x3f300, .rdata flip @0x505e) is decompressed and
//! executed inside the sandbox.
//! usage: detonate_probe <packed.exe> [max_steps_dec]
use std::cell::RefCell;
use std::rc::Rc;
use vmpx_emulate::{
    Access, Cpu, DetonateOptions, FlowEvent, Hook, HookAction, MemEvent, Memory, detonate_with,
};
use vmpx_pe::PeImage;

const BASE: u64 = 0x1_4000_0000;

#[derive(Default)]
struct State {
    wrote_detour: bool,
    wrote_stub: bool,
    wrote_rdata_flip: Option<u8>,
    exec_stub: bool,
    exec_detour_site: bool,
    exec_text: bool,
    min_text_rva: u64,
    ring: std::collections::VecDeque<(u8, u64, u64)>,
    kusd_reads: std::collections::BTreeMap<u64, u64>,
}

struct Watch(Rc<RefCell<State>>);

impl Hook for Watch {
    fn on_mem(&mut self, ev: &MemEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        if ev.access == Access::Read && (0x7FFE_0000..0x7FFE_1000).contains(&ev.addr) {
            *self.0.borrow_mut().kusd_reads.entry(ev.addr - 0x7FFE_0000).or_insert(0) += 1;
        }
        if ev.access == Access::Write {
            let rva = ev.addr.wrapping_sub(BASE);
            let mut s = self.0.borrow_mut();
            if (0x1764..0x1769).contains(&rva) {
                s.wrote_detour = true;
            }
            if (0x3f300..0x3f320).contains(&rva) {
                s.wrote_stub = true;
            }
            if rva == 0x505e {
                s.wrote_rdata_flip = ev.value.map(|v| v as u8);
            }
        }
        HookAction::Continue
    }
    fn on_flow(&mut self, ev: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        let to = ev.to.wrapping_sub(BASE);
        let from = ev.from.wrapping_sub(BASE);
        let mut s = self.0.borrow_mut();
        let k = match ev.kind {
            vmpx_emulate::FlowKind::Jmp => 0,
            vmpx_emulate::FlowKind::Jcc { taken } => {
                if taken {
                    1
                } else {
                    2
                }
            }
            vmpx_emulate::FlowKind::Call => 3,
            vmpx_emulate::FlowKind::Ret => 4,
        };
        s.ring.push_back((k, ev.from, ev.to));
        if s.ring.len() > 48 {
            s.ring.pop_front();
        }
        if (0x3f300..0x3f320).contains(&to) {
            s.exec_stub = true;
        }
        if (0x1764..0x1769).contains(&from) {
            s.exec_detour_site = true;
        }
        // Did execution ever enter the real program's .text (rva 0x1000..0x4000)?
        if (0x1000..0x4000).contains(&to) {
            s.exec_text = true;
            if to < s.min_text_rva {
                s.min_text_rva = to;
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let mut a = std::env::args().skip(1);
    let path = a.next().expect("usage: detonate_probe <packed.exe> [max_steps]");
    let max_steps: u64 = a.next().map_or(20_000_000, |s| s.parse().expect("steps"));
    let bytes = std::fs::read(&path).expect("read");
    let pe = PeImage::parse(&bytes).expect("parse");
    // Acceleration OFF: interpret protector loops (unpack + CRC) byte by byte so
    // the guest really decompresses our streams and runs its integrity check.
    let opts = DetonateOptions { max_steps, accelerate_protector_loops: false, ..Default::default() };
    let state = Rc::new(RefCell::new(State { min_text_rva: u64::MAX, ..State::default() }));
    let watch = Box::new(Watch(Rc::clone(&state)));
    match detonate_with(&pe, &opts, Some(watch)) {
        Ok(r) => {
            println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
            let w = state.borrow();
            println!("decompressed detour@0x1764 : {}", w.wrote_detour);
            println!("decompressed stub@0x3f300  : {}", w.wrote_stub);
            println!("EXECUTED stub@0x3f300      : {}", w.exec_stub);
            println!("executed detour site 0x1764: {}", w.exec_detour_site);
            println!("stub wrote .rdata[0x505e]  : {:?}", w.wrote_rdata_flip);
            println!("reached program .text      : {} (min rva {:#x})", w.exec_text, w.min_text_rva);
            if !w.kusd_reads.is_empty() {
                println!("KUSER_SHARED_DATA reads (offset: count):");
                for (off, cnt) in &w.kusd_reads {
                    let name = match off {
                        0x0 => " TickCountLow",
                        0x8 | 0x14 => " SystemTime/InterruptTime",
                        0x320 => " TickCount(QPC)",
                        0x2d4 => " KdDebuggerEnabled",
                        _ => "",
                    };
                    println!("   +{off:#05x} x{cnt}{name}");
                }
            }
            println!("-- last 48 flow transitions before stop (kind from->to) --");
            let kn = |k: u8| ["jmp", "jcc-T", "jcc-N", "call", "ret"][k as usize];
            for (k, f, t) in &w.ring {
                println!("  {:6} {:#x} -> {:#x}", kn(*k), f, t);
            }
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
