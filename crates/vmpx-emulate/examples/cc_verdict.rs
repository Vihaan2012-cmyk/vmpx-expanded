//! Locate the Themida "File corrupted" integrity verdict: detonate in the sandbox
//! and keep a ring of the most recent control-flow edges + key GPRs, then halt the
//! instant flow reaches the box call site. The ring shows the dispatch that SELECTS
//! the error path (and the register that selects it), so the clean target can be
//! identified and the verdict neutralized (redirect, not devirt) — the same tactic
//! as vmp_neutralize, but for this sample's dispatch.
//! usage: cc_verdict <module> [max_steps]   env: VMPX_BOX_SITE (hex), VMPX_RING (n)
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

#[derive(Clone, Copy)]
struct Rec {
    step: u64,
    from: u64,
    to: u64,
    next: u64,
    kind: FlowKind,
    rax: u64,
    rcx: u64,
    rdx: u64,
    rbx: u64,
    rsi: u64,
    rdi: u64,
    r8: u64,
    r9: u64,
}

struct VerdictHook {
    ring: Rc<RefCell<VecDeque<Rec>>>,
    cap: usize,
    step: u64,
    target: u64,
    fired: Rc<RefCell<bool>>,
}

impl Hook for VerdictHook {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        self.step += 1;
        let g = |r| cpu.reg(r).unwrap_or(0);
        let rec = Rec {
            step: self.step,
            from: ev.from,
            to: ev.to,
            next: ev.next,
            kind: ev.kind,
            rax: g(Register::RAX),
            rcx: g(Register::RCX),
            rdx: g(Register::RDX),
            rbx: g(Register::RBX),
            rsi: g(Register::RSI),
            rdi: g(Register::RDI),
            r8: g(Register::R8),
            r9: g(Register::R9),
        };
        {
            let mut ring = self.ring.borrow_mut();
            if ring.len() == self.cap {
                ring.pop_front();
            }
            ring.push_back(rec);
        }
        if ev.to == self.target || ev.from == self.target {
            *self.fired.borrow_mut() = true;
            return HookAction::Stop;
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(500_000_000);
    let target = std::env::var("VMPX_BOX_SITE")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x1_8057_39a7);
    let cap = std::env::var("VMPX_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(400usize);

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
    let fired = Rc::new(RefCell::new(false));
    let hook = VerdictHook {
        ring: Rc::clone(&ring),
        cap,
        step: 0,
        target,
        fired: Rc::clone(&fired),
    };
    println!("box-site target={target:#x} ring={cap} max_steps={max_steps}");

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={} final_rip={:#x} fired={}", r.stop, r.steps, r.rip, *fired.borrow());
            let ring = ring.borrow();
            println!("--- last {} flow edges before box-site ---", ring.len());
            for e in ring.iter() {
                let k = match e.kind {
                    FlowKind::Jmp => "jmp",
                    FlowKind::Jcc { taken } => if taken { "jcc+" } else { "jcc-" },
                    FlowKind::Call => "call",
                    FlowKind::Ret => "ret",
                };
                println!(
                    "{:>4} {:>4} {:#x} -> {:#x} (next {:#x}) rax={:#x} rcx={:#x} rdx={:#x} rbx={:#x} rsi={:#x} rdi={:#x} r8={:#x} r9={:#x}",
                    e.step, k, e.from, e.to, e.next, e.rax, e.rcx, e.rdx, e.rbx, e.rsi, e.rdi, e.r8, e.r9
                );
            }
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
