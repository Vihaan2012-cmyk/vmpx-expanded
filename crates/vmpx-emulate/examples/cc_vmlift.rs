//! Devirtualizer foundation for the Themida CISC VM: reconstruct the VM program
//! (handler + VIP + raw opcode bytes + VM-stack top) as executed, for the final
//! (integrity) invocation. Recording is gated by a flow-event threshold so only the
//! tail is captured. The handler-indexed opcode stream is the substrate for finding
//! the integrity verify and, later, for lifting `test`.
//! usage: cc_vmlift <module> [max_steps]
//!   env: VMPX_VM_AFTER (flow threshold; default 88000000)
//!        VMPX_VM_RING  (dispatches to keep; default 300000)
//!        VMPX_VIP_CELL (hex; VIP storage cell; default 0x180578614)
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const DISPATCH: u64 = 0x1_8052_2343; // `jmp r10`

#[derive(Clone, Copy)]
struct D {
    flow: u64,
    vip: u64,
    handler: u64,
    op: [u8; 16],
    vsp: u64,
    top: u64,
}

struct VmLift {
    flow: u64,
    after: u64,
    cap: usize,
    vip_cell: u64,
    ring: Rc<RefCell<VecDeque<D>>>,
}

impl Hook for VmLift {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, mem: &mut Memory) -> HookAction {
        self.flow += 1;
        if self.flow <= self.after || ev.from != DISPATCH {
            return HookAction::Continue;
        }
        let vip = mem.read_uint(self.vip_cell, 8).unwrap_or(0);
        let mut op = [0u8; 16];
        let _ = mem.read(vip, &mut op);
        // VM stack: rbp holds the VM context; [rbp] is the VM stack pointer in this
        // build. rbp = vip_cell - 0x132.
        let rbp = self.vip_cell.wrapping_sub(0x132);
        let vsp = mem.read_uint(rbp, 8).unwrap_or(0);
        let top = mem.read_uint(vsp, 8).unwrap_or(0);
        let d = D { flow: self.flow, vip, handler: ev.to, op, vsp, top };
        let mut r = self.ring.borrow_mut();
        if r.len() == self.cap {
            r.pop_front();
        }
        r.push_back(d);
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(450_000_000);
    let after: u64 = std::env::var("VMPX_VM_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(88_000_000);
    let cap: usize = std::env::var("VMPX_VM_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000);
    let vip_cell: u64 = std::env::var("VMPX_VIP_CELL")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x1_8057_8614);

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
    let hook = VmLift { flow: 0, after, cap, vip_cell, ring: Rc::clone(&ring) };
    println!("vip_cell={vip_cell:#x} after={after} ring={cap}");

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={} final_rip={:#x}", r.stop, r.steps, r.rip);
            let ring = ring.borrow();
            // Handler histogram over the captured window.
            let mut hist: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
            for d in ring.iter() {
                *hist.entry(d.handler).or_default() += 1;
            }
            println!("captured {} dispatches, {} unique handlers", ring.len(), hist.len());
            let mut hv: Vec<_> = hist.into_iter().collect();
            hv.sort_by(|a, b| b.1.cmp(&a.1));
            println!("--- top handlers (handler x count) ---");
            for (h, c) in hv.iter().take(25) {
                println!("  {h:#x}  x{c}");
            }
            // Dump the full captured VM program to a file.
            let mut out = String::new();
            for d in ring.iter() {
                let ob: String = d.op.iter().map(|b| format!("{b:02x}")).collect();
                out.push_str(&format!("{} vip={:#x} h={:#x} op={ob} vsp={:#x} top={:#x}\n", d.flow, d.vip, d.handler, d.vsp, d.top));
            }
            let prog = format!("{path}.vmprog.txt");
            std::fs::write(&prog, &out).unwrap();
            println!("WROTE full VM program -> {prog} ({} dispatches)", ring.len());
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
