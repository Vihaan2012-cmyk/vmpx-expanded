//! Dynamic load-address observation (static+dynamic assist for alias resolution).
//!
//! Detonates a module and records, per reading-instruction IP, the concrete
//! addresses each load actually reads. The decompiler's static alias analysis
//! marks a load that may alias an earlier frame store as an opaque
//! `unmodeled_aliased_load`; the observations here say what that load really
//! reads, so a load that is always image memory (or always a fixed cell, or a
//! fixed stack offset) can be resolved concretely instead of left opaque.
//!
//! Writes `<module>.loadobs`: one line per observed load IP,
//!   <ip_rva_hex> <class> <detail>
//! where class is const|rsprel|image|stack|varies. The value is OBSERVED over the
//! exercised paths, not proven -- the consumer labels resolved loads accordingly.
//!
//! usage: load_observe <module> [max_steps]   (detonation env drives the run)
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use vmpx_emulate::{
    Access, Cpu, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, DetonateOptions, Hook, HookAction,
    Interest, MemEvent, Memory, SysDllDb, detonate_with, export_reference_from_imports,
};
use vmpx_pe::PeImage;

#[derive(Default, Clone)]
struct Obs {
    count: u64,
    first_addr: u64,
    all_same: bool,
    // rsp-relative: addr - rsp constant?
    first_rel: i64,
    all_rel_same: bool,
    in_image_always: bool,
    in_stack_always: bool,
}

struct Cap {
    img_lo: u64,
    img_hi: u64,
    cap: usize,
    seen: usize,
    // IP (runtime VA) -> observation summary
    obs: Rc<RefCell<BTreeMap<u64, Obs>>>,
}

impl Hook for Cap {
    fn interest(&self) -> Interest {
        Interest { read_all: true, ..Interest::NONE }
    }
    fn on_mem(&mut self, ev: &MemEvent, cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        if ev.access != Access::Read {
            return HookAction::Continue;
        }
        let ip = cpu.rip;
        let rsp = cpu.regs[4];
        let addr = ev.addr;
        let in_image = addr >= self.img_lo && addr < self.img_hi;
        // Stack grows down; the live frame is near rsp. Treat a read within 1 MiB
        // above/below rsp as a stack/frame access (heuristic classification only).
        let in_stack = addr.abs_diff(rsp) < (1 << 20);
        let rel = addr.wrapping_sub(rsp) as i64;
        let mut m = self.obs.borrow_mut();
        let e = m.entry(ip).or_insert_with(|| Obs {
            count: 0,
            first_addr: addr,
            all_same: true,
            first_rel: rel,
            all_rel_same: true,
            in_image_always: true,
            in_stack_always: true,
        });
        e.count += 1;
        if addr != e.first_addr {
            e.all_same = false;
        }
        if rel != e.first_rel {
            e.all_rel_same = false;
        }
        e.in_image_always &= in_image;
        e.in_stack_always &= in_stack;
        self.seen += 1;
        if self.seen > self.cap {
            return HookAction::Stop;
        }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(1_500_000_000);

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let img_lo = base;
    let img_hi = base + u64::from(pe.optional.size_of_image);

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }

    let obs = Rc::new(RefCell::new(BTreeMap::new()));
    let cap = Cap { img_lo, img_hi, cap: 200_000_000, seen: 0, obs: Rc::clone(&obs) };
    // Optionally also save the post-run detonation state as a reusable VMPXSNP1
    // snapshot (env LOADOBS_SNAPSHOT=<path>), so ONE detonation yields BOTH the
    // memory-aliasing loadobs AND the import snapshot grouping/import-binding needs.
    let save_snapshot = std::env::var("LOADOBS_SNAPSHOT").ok().map(std::path::PathBuf::from);
    if let Some(p) = &save_snapshot {
        eprintln!("will save snapshot -> {}", p.display());
    }
    // Lifecycle mode (env LOADOBS_FROM_SNAPSHOT=<post-init snapshot>): instead of
    // detonating the ~27B-step init, restore the snapshot and DRIVE the X-Plane
    // plugin lifecycle (XPluginStart/Enable + registered flight-loop/draw
    // callbacks) with the XPLM SDK stubbed, so the observer records the loads in
    // the REAL virtualized functions -- not just DllMain/CRT init. This breaks the
    // init-only aliasing-coverage ceiling.
    let from_snapshot = std::env::var("LOADOBS_FROM_SNAPSHOT").ok().map(std::path::PathBuf::from);
    let lifecycle = from_snapshot.as_ref().map(|_| {
        let budget = std::env::var("LOADOBS_LIFECYCLE_BUDGET")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5_000_000_000u64);
        vmpx_emulate::LifecycleOptions {
            max_steps: budget,
            force_after_false_entry: std::env::var("LOADOBS_LIFECYCLE_FORCE").is_ok(),
            ..Default::default()
        }
    });
    if from_snapshot.is_some() {
        eprintln!("lifecycle mode: restoring snapshot + driving XPLM plugin lifecycle");
    }
    let xplm = from_snapshot.is_some();
    let opts = DetonateOptions {
        max_steps,
        export_reference,
        dump: false,
        save_snapshot,
        start_from_snapshot: from_snapshot,
        lifecycle,
        xplm,
        ..Default::default()
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(cap))).expect("detonate");
    if let Some(lc) = &r.lifecycle {
        eprintln!(
            "lifecycle: skipped={:?} calls={} steps={} name={:?} sig={:?}",
            lc.skipped,
            lc.calls.len(),
            lc.steps,
            lc.plugin_name,
            lc.plugin_sig
        );
    } else if opts.lifecycle.is_some() {
        eprintln!("lifecycle: NO report produced (driver did not run)");
    }
    let obs = obs.borrow();
    println!("stop={:?} steps={} observed load IPs={}", r.stop, r.steps, obs.len());

    let mut out = String::new();
    let (mut c_const, mut c_rsp, mut c_img, mut c_stk, mut c_var) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for (ip, e) in obs.iter() {
        let rva = ip.wrapping_sub(base);
        let (class, detail) = if e.all_same {
            c_const += 1;
            ("const", format!("{:#x}", e.first_addr))
        } else if e.in_image_always {
            c_img += 1;
            ("image", format!("x{}", e.count))
        } else if e.all_rel_same {
            c_rsp += 1;
            ("rsprel", format!("{:+}", e.first_rel))
        } else if e.in_stack_always {
            c_stk += 1;
            ("stack", format!("x{}", e.count))
        } else {
            c_var += 1;
            ("varies", format!("x{}", e.count))
        };
        out.push_str(&format!("{rva:#x} {class} {detail}\n"));
    }
    let outp = format!("{path}.loadobs");
    std::fs::write(&outp, &out).unwrap();
    println!(
        "classes: const={c_const} image={c_img} rsprel={c_rsp} stack={c_stk} varies={c_var}  -> {outp}"
    );
}
