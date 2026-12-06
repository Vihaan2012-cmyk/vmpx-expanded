//! Map which bytes of the image the run READS, to identify the integrity-hash
//! region. The protected .text is never executed during unpacking, so any
//! systematic read of it is the self-integrity scan. Also tallies reads of the
//! volatile/environment regions (API stubs, TEB/PEB/KUSER) that differ from a
//! native process and could poison an integrity hash.
//! usage: cc_readcov <module> [max_steps]
//!   env: VMPX_COV_AFTER (flow-event count to begin coverage; default 0)
use std::cell::RefCell;
use std::rc::Rc;

use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

struct Cov {
    base: u64,
    soi: u64,
    bitmap: Vec<u64>, // 1 bit per image byte: was it read
    flow: u64,
    after: u64,
    // environment-region read tallies
    stub_reads: Rc<RefCell<u64>>,
    teb_reads: Rc<RefCell<u64>>,
    kuser_reads: Rc<RefCell<u64>>,
    other_hi_reads: Rc<RefCell<u64>>,
}

impl Cov {
    fn mark(&mut self, addr: u64, size: u32) {
        let lo = addr.saturating_sub(self.base);
        for i in 0..size as u64 {
            let off = lo + i;
            if addr + i >= self.base && off < self.soi {
                let w = (off / 64) as usize;
                self.bitmap[w] |= 1u64 << (off % 64);
            }
        }
    }
}

impl Hook for Cov {
    fn interest(&self) -> Interest {
        let rec = self.flow >= self.after;
        Interest { flow_all: true, read_all: rec, ..Interest::NONE }
    }
    fn on_flow(&mut self, _ev: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        self.flow += 1;
        HookAction::Continue
    }
    fn on_mem(&mut self, ev: &MemEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        if self.flow < self.after || !matches!(ev.access, Access::Read) {
            return HookAction::Continue;
        }
        let a = ev.addr;
        if a >= self.base && a < self.base + self.soi {
            self.mark(a, ev.size);
        } else if (0x70_0000_0000..0x80_0000_0000).contains(&a) {
            *self.stub_reads.borrow_mut() += 1;
        } else if (0x30_0000_0000..0x31_0000_0000).contains(&a) {
            *self.teb_reads.borrow_mut() += 1;
        } else if (0x7ffe_0000..0x7fff_0000).contains(&a) {
            *self.kuser_reads.borrow_mut() += 1;
        } else if a >= 0x1_0000_0000 {
            *self.other_hi_reads.borrow_mut() += 1;
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(450_000_000);
    let after: u64 = std::env::var("VMPX_COV_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0);

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let soi = pe.optional.size_of_image as u64;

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

    let stub = Rc::new(RefCell::new(0));
    let teb = Rc::new(RefCell::new(0));
    let kuser = Rc::new(RefCell::new(0));
    let other = Rc::new(RefCell::new(0));
    let hook = Cov {
        base,
        soi,
        bitmap: vec![0u64; ((soi + 63) / 64) as usize],
        flow: 0,
        after,
        stub_reads: Rc::clone(&stub),
        teb_reads: Rc::clone(&teb),
        kuser_reads: Rc::clone(&kuser),
        other_hi_reads: Rc::clone(&other),
    };
    println!("base={base:#x} soi={soi:#x} cov_after_flow={after} max_steps={max_steps}");

    // We need the bitmap back; wrap via Rc<RefCell> would fight the &mut self API,
    // so instead re-extract by downcast is not available — rerun coalescing here by
    // moving the hook into a Box and reading it after. detonate_with consumes the
    // box, so stash the bitmap behind an Rc.
    // (Simplenss: recompute spans inside a shared buffer.)
    let shared = Rc::new(RefCell::new(Vec::<u64>::new()));
    let hook = CovShare { inner: hook, out: Rc::clone(&shared) };

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={} final_rip={:#x}", r.stop, r.steps, r.rip);
            println!(
                "env-region reads: stub(0x70..)={} teb(0x30..)={} kuser(0x7ffe)={} other_hi={}",
                stub.borrow(), teb.borrow(), kuser.borrow(), other.borrow()
            );
            let bm = shared.borrow();
            // Coalesce set bits into [lo,hi) spans (as RVAs), print spans >= 64 bytes.
            let mut spans: Vec<(u64, u64)> = Vec::new();
            let mut cur: Option<(u64, u64)> = None;
            for off in 0..soi {
                let w = (off / 64) as usize;
                let set = w < bm.len() && (bm[w] >> (off % 64)) & 1 == 1;
                match (&mut cur, set) {
                    (None, true) => cur = Some((off, off + 1)),
                    (Some(s), true) => s.1 = off + 1,
                    (Some(s), false) => {
                        spans.push(*s);
                        cur = None;
                    }
                    (None, false) => {}
                }
            }
            if let Some(s) = cur {
                spans.push(s);
            }
            // Merge spans separated by small gaps (<256 bytes) for readability.
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for s in spans {
                if let Some(last) = merged.last_mut() {
                    if s.0 <= last.1 + 256 {
                        last.1 = s.1.max(last.1);
                        continue;
                    }
                }
                merged.push(s);
            }
            let total: u64 = merged.iter().map(|(l, h)| h - l).sum();
            println!("--- image read spans (RVA), {} spans, {:#x} bytes total ---", merged.len(), total);
            for (l, h) in merged.iter().filter(|(l, h)| h - l >= 64) {
                println!("  rva {:#x}-{:#x}  ({:#x} bytes)", l, h, h - l);
            }
            // Specifically: how much of protected .text [0x1000, 0x394db8] was read?
            let (tl, th) = (0x1000u64, 0x394db8u64);
            let mut tb = 0u64;
            for off in tl..th {
                let w = (off / 64) as usize;
                if w < bm.len() && (bm[w] >> (off % 64)) & 1 == 1 {
                    tb += 1;
                }
            }
            println!(".text [0x1000-0x394db8]: {:#x} / {:#x} bytes read ({:.1}%)", tb, th - tl, 100.0 * tb as f64 / (th - tl) as f64);
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}

// Wrapper that copies the bitmap out at the end of the run. Because detonate_with
// consumes the hook, we publish the bitmap into a shared cell on drop.
struct CovShare {
    inner: Cov,
    out: Rc<RefCell<Vec<u64>>>,
}
impl Hook for CovShare {
    fn interest(&self) -> Interest {
        self.inner.interest()
    }
    fn on_flow(&mut self, ev: &FlowEvent, c: &mut Cpu, m: &mut Memory) -> HookAction {
        self.inner.on_flow(ev, c, m)
    }
    fn on_mem(&mut self, ev: &MemEvent, c: &mut Cpu, m: &mut Memory) -> HookAction {
        self.inner.on_mem(ev, c, m)
    }
}
impl Drop for CovShare {
    fn drop(&mut self) {
        *self.out.borrow_mut() = std::mem::take(&mut self.inner.bitmap);
    }
}
