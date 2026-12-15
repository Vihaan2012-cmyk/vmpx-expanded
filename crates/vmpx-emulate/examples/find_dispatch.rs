//! Find a threaded VM dispatcher: the indirect-branch site that transfers to the
//! MOST DISTINCT in-image targets (a real dispatcher threads to many handlers; a
//! hot loop keeps one target). Reports top sites by distinct-target count, with a
//! sample of targets. usage: find_dispatch <image> [max_steps]
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use vmpx_emulate::{
    detonate_with, DetonateOptions, FlowEvent, FlowKind, Hook, HookAction, Interest, Memory, Cpu,
    SysDllDb, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES, export_reference_from_imports,
};
use vmpx_pe::PeImage;

struct Site { hits: u64, targets: BTreeSet<u64> }
struct Cap { lo: u64, hi: u64, sites: Rc<RefCell<HashMap<u64, Site>>> }
impl Hook for Cap {
    fn interest(&self) -> Interest { Interest { flow_all: true, ..Interest::NONE } }
    fn on_flow(&mut self, ev: &FlowEvent, _cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        // Transfers within the image; a dispatcher self-selects by having many
        // distinct targets (direct jmp/call have one, so they never rank).
        if !matches!(ev.kind, FlowKind::Jmp | FlowKind::Call) { return HookAction::Continue; }
        if ev.from < self.lo || ev.from >= self.hi { return HookAction::Continue; }
        if ev.to < self.lo || ev.to >= self.hi { return HookAction::Continue; }
        let mut m = self.sites.borrow_mut();
        let e = m.entry(ev.from).or_insert_with(|| Site { hits: 0, targets: BTreeSet::new() });
        e.hits += 1;
        if e.targets.len() < 4096 { e.targets.insert(ev.to); }
        HookAction::Continue
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let hi = base + u64::from(pe.optional.size_of_image);
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(120_000_000);

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods { if let Some(n) = db.exports(&m) { export_reference.insert(m, n); } }

    let sites = Rc::new(RefCell::new(HashMap::new()));
    let hook = Cap { lo: base, hi, sites: Rc::clone(&sites) };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, ..Default::default() };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook)));
    let stop = r.map(|x| format!("{:?} steps={}", x.stop, x.steps)).unwrap_or_else(|e| format!("err {e:?}"));

    let sites = sites.borrow();
    let mut v: Vec<(u64, u64, usize)> = sites.iter().map(|(from, s)| (*from, s.hits, s.targets.len())).collect();
    v.sort_by_key(|(_, _, distinct)| std::cmp::Reverse(*distinct));
    println!("stop={stop}  indirect sites={}", v.len());
    println!("top sites by DISTINCT targets (dispatcher = many distinct):");
    for (from, hits, distinct) in v.iter().take(15) {
        let s = &sites[from];
        let sample: Vec<String> = s.targets.iter().take(6).map(|t| format!("{:#x}", t.wrapping_sub(base))).collect();
        println!("  from rva={:#x} hits={hits} distinct_targets={distinct}  sample_rvas=[{}]", from.wrapping_sub(base), sample.join(","));
    }
}
