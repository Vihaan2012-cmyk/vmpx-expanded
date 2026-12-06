//! Watch for ANY write into the protected .text [0x1000,0x394db8] during the run —
//! i.e., Themida decrypting a code page. If test's page (rva 0x10e530) is ever
//! written, capture its bytes directly, bypassing the integrity gate. Reports the
//! first write to each 4KB .text page + a focused dump of test's page if touched.
//! usage: cc_textwrite <module> [max_steps]
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const TEXT_LO: u64 = 0x1000;
const TEXT_HI: u64 = 0x394db8;
const TEST_RVA: u64 = 0x10e530;

struct Watch {
    base: u64,
    flow: u64,
    pages: Rc<RefCell<BTreeMap<u64, (u64, u64)>>>, // page_rva -> (first_flow, first_value)
    test_hit: Rc<RefCell<bool>>,
}

impl Hook for Watch {
    fn interest(&self) -> Interest {
        Interest { flow_all: true, write_all: true, ..Interest::NONE }
    }
    fn on_flow(&mut self, _e: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        self.flow += 1;
        HookAction::Continue
    }
    fn on_mem(&mut self, ev: &MemEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        if !matches!(ev.access, Access::Write) {
            return HookAction::Continue;
        }
        let rva = ev.addr.wrapping_sub(self.base);
        if (TEXT_LO..TEXT_HI).contains(&rva) {
            let page = rva & !0xfff;
            let mut p = self.pages.borrow_mut();
            p.entry(page).or_insert((self.flow, ev.value.unwrap_or(0)));
            if (TEST_RVA & !0xfff) == page {
                *self.test_hit.borrow_mut() = true;
            }
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(450_000_000);
    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;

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

    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        accelerate_protector_loops: std::env::var_os("VMPX_NO_ACCEL").is_none(),
        ..Default::default()
    };
    let pages = Rc::new(RefCell::new(BTreeMap::new()));
    let test_hit = Rc::new(RefCell::new(false));
    let hook = Watch { base, flow: 0, pages: Rc::clone(&pages), test_hit: Rc::clone(&test_hit) };

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={}", r.stop, r.steps);
            let p = pages.borrow();
            println!(".text pages written (decrypted): {}", p.len());
            for (page, (flow, val)) in p.iter().take(40) {
                println!("  rva {:#x} first_write@flow {} val={:#x}", page, flow, val);
            }
            println!("test page (rva {:#x}) ever written: {}", TEST_RVA, *test_hit.borrow());
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
