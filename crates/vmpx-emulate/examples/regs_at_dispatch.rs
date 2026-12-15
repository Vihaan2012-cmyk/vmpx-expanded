//! Dump all GP registers at a dispatch site across its first N hits, so the VSP
//! (stack-ish address, small per-step delta) and VIP (image/bytecode address,
//! small delta) registers of a 3.12 self-VM can be identified for selfvm_synth.
//! usage: regs_at_dispatch <image> <dispatch-va-hex> [hits] [max_steps]
use std::cell::RefCell;
use std::rc::Rc;
use iced_x86::Register;
use vmpx_emulate::{
    detonate_with, DetonateOptions, FlowEvent, Hook, HookAction, Interest, Memory, Cpu,
    SysDllDb, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, export_reference_from_imports,
};
use vmpx_pe::PeImage;

const GP: [(&str, Register); 16] = [
    ("rax", Register::RAX), ("rcx", Register::RCX), ("rdx", Register::RDX), ("rbx", Register::RBX),
    ("rsp", Register::RSP), ("rbp", Register::RBP), ("rsi", Register::RSI), ("rdi", Register::RDI),
    ("r8", Register::R8), ("r9", Register::R9), ("r10", Register::R10), ("r11", Register::R11),
    ("r12", Register::R12), ("r13", Register::R13), ("r14", Register::R14), ("r15", Register::R15),
];

struct Cap { site: u64, hits: usize, cap: usize, rows: Rc<RefCell<Vec<[u64;16]>>>, to: Rc<RefCell<Vec<u64>>> }
impl Hook for Cap {
    fn interest(&self) -> Interest { Interest { flow_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        if ev.from == self.site {
            let mut row = [0u64; 16];
            for (i, (_, r)) in GP.iter().enumerate() { row[i] = cpu.reg(*r).unwrap_or(0); }
            self.rows.borrow_mut().push(row);
            self.to.borrow_mut().push(ev.to);
            self.hits += 1;
            if self.hits >= self.cap { return HookAction::Stop; }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let site = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let cap: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(12);
    let max_steps: u64 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(200_000_000);

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods { if let Some(n) = db.exports(&m) { export_reference.insert(m, n); } }

    let rows = Rc::new(RefCell::new(Vec::new()));
    let to = Rc::new(RefCell::new(Vec::new()));
    let hook = Cap { site, hits: 0, cap, rows: Rc::clone(&rows), to: Rc::clone(&to) };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let _ = detonate_with(&pe, &opts, Some(Box::new(hook)));

    let rows = rows.borrow();
    let to = to.borrow();
    let imghi = base + u64::from(pe.optional.size_of_image);
    println!("site {site:#x}: {} hits", rows.len());
    print!("{:>4}", "hit");
    for (n, _) in GP { print!("  {n:>12}"); }
    println!("  {:>12}", "->to");
    for (h, row) in rows.iter().enumerate() {
        print!("{h:>4}");
        for v in row { print!("  {v:>12x}"); }
        println!("  {:>12x}", to[h]);
    }
    // Per-register delta + classification across hits.
    println!("\nregister behaviour across hits:");
    for (i, (n, _)) in GP.iter().enumerate() {
        let vals: Vec<u64> = rows.iter().map(|r| r[i]).collect();
        let in_img = vals.iter().all(|&v| v >= base && v < imghi);
        let near_stack = vals.iter().all(|&v| v > 0x100000 && v < 0x8000_0000_0000 && !(v >= base && v < imghi));
        let deltas: Vec<i64> = vals.windows(2).map(|w| w[1].wrapping_sub(w[0]) as i64).collect();
        let small = deltas.iter().all(|d| d.abs() < 0x400);
        println!("  {n:>4} in_image={in_img} offimg_addr={near_stack} small_deltas={small} first={:#x} deltas={:?}",
            vals.first().copied().unwrap_or(0), &deltas[..deltas.len().min(6)]);
    }
}
