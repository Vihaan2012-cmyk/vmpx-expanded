//! Detonate a (VMProtect-packed) image in the sandboxed emulator and capture the
//! live register context the first time control reaches a target VA (a VM entry).
//! This is the VM context (VIP / handler base / key) that a cold static walk of
//! the entry cannot supply. Sandbox only: bytes are interpreted, never run native.
//! usage: vmctx <image> <target_rva_hex> [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

struct Capture {
    target: u64,
    hits: Rc<RefCell<u64>>,
    snapshot: Rc<RefCell<Option<(u64, Vec<(Register, u64)>)>>>,
    from: Rc<RefCell<u64>>,
    ring: Rc<RefCell<std::collections::VecDeque<(u64, u64)>>>,
    image_base: u64,
    // reads of sensitive regions (self-header / KUSER_SHARED_DATA / PEB area)
    sensitive: Rc<RefCell<Vec<(u64, u64, u32, u64)>>>, // (rip?, addr, size, value) - rip unknown here so from=0
    mem_ring: Rc<RefCell<std::collections::VecDeque<(u64, u32, u64)>>>,
    // VMCTX_SEED="idx:hex,.." seeds VM-context GPRs (rbx=3,r8=8,..) on the first
    // flow event, so a nested VM continuation can run with the context an outer
    // VM_ENTER would have established. Observed what-if; never sound.
    seed: Vec<(usize, u64)>,
    seeded: Rc<RefCell<bool>>,
}
impl Hook for Capture {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, read_all: true, ..Interest::NONE }
    }
    fn on_mem(&mut self, ev: &MemEvent, _cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if ev.access != Access::Read {
            return HookAction::Continue;
        }
        let val = ev.value.unwrap_or(0);
        {
            let mut r = self.mem_ring.borrow_mut();
            r.push_back((ev.addr, ev.size, val));
            if r.len() > 40 {
                r.pop_front();
            }
        }
        let a = ev.addr;
        let hdr = self.image_base..self.image_base + 0x1000;
        let kusd = 0x7ffe_0000u64..0x7fff_0000u64;
        let ldr = 0x40_0000_0000u64..0x49_0000_0000u64; // preload_ldr LDR_ENTRIES region
        let teb = 0x30_0000_0000u64..0x30_0100_0000u64; // gs_base TEB/PEB region
        let base_val = (self.image_base..self.image_base + 0x500000).contains(&val);
        if hdr.contains(&a)
            || kusd.contains(&a)
            || ldr.contains(&a)
            || teb.contains(&a)
            || (0x7000_0000_0000..0x8000_0000_0000).contains(&a)
            || base_val
        {
            self.sensitive.borrow_mut().push((a, a, ev.size, val));
        }
        HookAction::Continue
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if !*self.seeded.borrow() {
            for &(idx, val) in &self.seed {
                if idx < 16 {
                    cpu.regs[idx] = val;
                }
            }
            *self.seeded.borrow_mut() = true;
        }
        {
            let mut r = self.ring.borrow_mut();
            r.push_back((ev.from, ev.to));
            if r.len() > 32 {
                r.pop_front();
            }
        }
        if ev.to != self.target {
            return HookAction::Continue;
        }
        *self.hits.borrow_mut() += 1;
        if self.snapshot.borrow().is_none() {
            *self.from.borrow_mut() = ev.from;
            let regs = [
                Register::RAX, Register::RBX, Register::RCX, Register::RDX,
                Register::RSI, Register::RDI, Register::RBP, Register::RSP,
                Register::R8, Register::R9, Register::R10, Register::R11,
                Register::R12, Register::R13, Register::R14, Register::R15,
            ]
            .into_iter()
            .map(|r| (r, cpu.reg(r).unwrap_or(0)))
            .collect();
            *self.snapshot.borrow_mut() = Some((cpu.reg(Register::RIP).unwrap_or(0), regs));
        }
        // Stop at the first arrival so we snapshot the entry context cleanly.
        HookAction::Stop
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let target_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let target = base + target_rva;

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    for m in DEFAULT_SYSTEM_MODULES {
        if let Some(n) = db.exports(m) {
            export_reference.insert((*m).to_owned(), n);
        }
    }
    // Optional: begin at an exported function (e.g. CreateInterface) instead of
    // DllMain, to reach a VM entry via the export rather than the host-coupled init.
    // VMCTX_ENTRY=<rva_hex>  VMCTX_ARGS=rcx,rdx,r8,r9 (hex, optional).
    let entry_override = std::env::var("VMCTX_ENTRY")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .map(|rva| base + rva);
    let call_args: Vec<u64> = std::env::var("VMCTX_ARGS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                .collect()
        })
        .unwrap_or_default();
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        entry_override,
        args: call_args,
        ..Default::default()
    };
    if let Some(e) = entry_override {
        println!("entry override: {e:#x}");
    }

    let hits = Rc::new(RefCell::new(0u64));
    let snapshot = Rc::new(RefCell::new(None));
    let from = Rc::new(RefCell::new(0u64));
    let ring = Rc::new(RefCell::new(std::collections::VecDeque::new()));
    let sensitive = Rc::new(RefCell::new(Vec::new()));
    let mem_ring = Rc::new(RefCell::new(std::collections::VecDeque::new()));
    let hook = Capture {
        target,
        hits: Rc::clone(&hits),
        snapshot: Rc::clone(&snapshot),
        from: Rc::clone(&from),
        ring: Rc::clone(&ring),
        image_base: base,
        sensitive: Rc::clone(&sensitive),
        mem_ring: Rc::clone(&mem_ring),
        seed: std::env::var("VMCTX_SEED")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|p| {
                        let (i, v) = p.split_once(':')?;
                        Some((
                            i.trim().parse::<usize>().ok()?,
                            u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()?,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default(),
        seeded: Rc::new(RefCell::new(false)),
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");

    println!("image_base={base:#x} target VA={target:#x} (rva {target_rva:#x})");
    println!("stop={:?} steps={} final_rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
    println!("target reached {} time(s)", hits.borrow());
    if !r.audit.is_empty() {
        println!("audit (API model / anti-analysis):");
        for (k, v) in &r.audit {
            println!("  {k}  x{v}");
        }
    }
    match &*snapshot.borrow() {
        Some((rip, regs)) => {
            println!("\n=== VM context at first arrival (from {:#x}) rip={rip:#x} ===", *from.borrow());
            for (reg, val) in regs {
                println!("  {:<5} = {val:#018x}", format!("{reg:?}"));
            }
        }
        None => {
            println!("\n(target never reached — see stop reason above)");
            println!("last {} flow transfers before stop (from -> to):", ring.borrow().len());
            for (f, t) in ring.borrow().iter() {
                println!("  {f:#x} -> {t:#x}");
            }
            println!("\nlast {} memory reads before stop (addr sz = value):", mem_ring.borrow().len());
            for (addr, sz, val) in mem_ring.borrow().iter() {
                println!("  {addr:#x} [{sz}] = {val:#x}");
            }
            let s = sensitive.borrow();
            println!("\nsensitive-region reads (header/KUSER/PEB): {}", s.len());
            for (_, addr, sz, val) in s.iter().take(60) {
                println!("  {addr:#x} [{sz}] = {val:#x}");
            }
        }
    }
}
