//! Dynamic import grouping for GetProcAddress-resolved binaries (VMProtect self-
//! protected, no static .idata). Detonates the image, attributes every resolved
//! API call to its CALLER function (the .pdata function containing the call site),
//! categorizes each function by the imports it actually calls, and writes a
//! grouped manifest -- the "group by use" view keyed on REAL (observed) imports,
//! which the static-IAT classifier cannot produce here.
//! usage: group_dynamic <image> <out-manifest> [max_steps]
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Cpu, DetonateOptions, FlowEvent, FlowKind, Hook,
    HookAction, Interest, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

struct Call { from: u64, to: u64 }
struct Cap { lo: u64, hi: u64, calls: Rc<RefCell<Vec<Call>>> }
impl Hook for Cap {
    // Only transfers whose TARGET is OUTSIDE the image (import stubs / native) are
    // interesting -- the two spans below/above the image. This avoids the per-jmp
    // flow_all tax across billions of steps, so the detonation runs near full speed.
    fn interest(&self) -> Interest {
        Interest { flow: [(0, self.lo), (self.hi, u64::MAX)], ..Interest::NONE }
    }
    fn on_flow(&mut self, ev: &FlowEvent, _c: &mut Cpu, _m: &mut Memory) -> HookAction {
        if matches!(ev.kind, FlowKind::Call | FlowKind::Jmp)
            && ev.from >= self.lo && ev.from < self.hi
            && (ev.to < self.lo || ev.to >= self.hi)
        {
            self.calls.borrow_mut().push(Call { from: ev.from, to: ev.to });
        }
        HookAction::Continue
    }
}

/// Category for one `dll!api`, mirroring the static classifier's intent.
fn categorize(dll: &str, api: &str) -> &'static str {
    let d = dll.to_ascii_lowercase();
    let a = api.to_ascii_lowercase();
    let has = |ks: &[&str]| ks.iter().any(|k| a.contains(k) || d.contains(k));
    if d.contains("ws2_32") || d.contains("wininet") || d.contains("winhttp") || d.contains("dnsapi")
        || has(&["socket", "connect", "wsa", "http", "internet", "recv", "send"]) { return "network"; }
    if d.contains("crypt") || d.contains("bcrypt") || d.contains("ncrypt")
        || has(&["crypt", "hash", "rsa", "aes", "sha", "md5", "sign", "cert"]) { return "license"; }
    if d.contains("advapi32") && has(&["reg", "license", "token", "privilege"]) { return "license"; }
    if d.contains("gdi32") || d.contains("d3d") || d.contains("opengl") || d.contains("dwmapi")
        || has(&["draw", "bitblt", "createwindow", "beginpaint", "gl"]) { return "render"; }
    if has(&["getproc", "loadlibrary", "getmodulehandle", "virtual", "heap", "exitprocess",
             "freelibrary", "getlasterror", "tls", "fls", "getcommandline", "getstartup"])
        || d.contains("ntdll") || d.contains("ucrtbase") || d.contains("vcruntime")
        || d.contains("msvcp") { return "runtime"; }
    if has(&["createfile", "readfile", "writefile", "findfirst", "findnext", "deletefile",
             "movefile", "getfilesize", "setfilepointer", "findresource"]) { return "sim"; }
    "other"
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 { eprintln!("usage: group_dynamic <image> <out-manifest> [max_steps]"); std::process::exit(2); }
    let bytes = std::fs::read(&a[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let hi = base + u64::from(pe.optional.size_of_image);
    let max_steps: u64 = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1_500_000_000);

    // Function ranges (rva begin -> end) from the exception table.
    let report = pe.report();
    let mut funcs: Vec<(u32, u32)> = report.exception_functions.iter().map(|f| (f.begin.0, f.end.0)).collect();
    funcs.sort_unstable();
    let fn_of = |rva: u32| -> Option<u32> {
        let i = funcs.partition_point(|&(b, _)| b <= rva);
        if i == 0 { return None; }
        let (b, e) = funcs[i - 1];
        (rva >= b && rva < e).then_some(b)
    };

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: BTreeSet<String> = DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    mods.extend(DYNAMIC_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()));
    for m in mods { if let Some(n) = db.exports(&m) { export_reference.insert(m, n); } }

    let calls = Rc::new(RefCell::new(Vec::new()));
    let hook = Cap { lo: base, hi, calls: Rc::clone(&calls) };
    let opts = DetonateOptions { max_steps, export_reference, dump: false, discover_iat: true, ..Default::default() };
    let r = detonate_with(&pe, &opts, Some(Box::new(hook))).expect("detonate");
    let stub: BTreeMap<u64, (String, String)> = r.observed.imports.iter().map(|im| {
        let name = match &im.symbol {
            vmpx_emulate::SymbolOrOrdinal::Name(s) => s.clone(),
            vmpx_emulate::SymbolOrOrdinal::Ordinal(o) => format!("#{o}"),
        };
        (im.stub_va_or_slot, (im.module.clone(), name))
    }).collect();

    // Attribute each external call to (caller fn, dll!api).
    let mut fn_apis: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    let mut unresolved = 0u64;
    for c in calls.borrow().iter() {
        let Some((dll, api)) = stub.get(&c.to) else { unresolved += 1; continue };
        if let Some(f) = fn_of((c.from - base) as u32) {
            fn_apis.entry(f).or_default().insert(format!("{dll}!{api}"));
        }
    }
    // Categorize each function by its dominant import category.
    let mut by_cat: BTreeMap<&str, Vec<(u32, Vec<String>)>> = BTreeMap::new();
    for (f, apis) in &fn_apis {
        let mut votes: BTreeMap<&str, usize> = BTreeMap::new();
        for ap in apis {
            let (dll, api) = ap.split_once('!').unwrap_or(("", ap.as_str()));
            *votes.entry(categorize(dll, api)).or_default() += 1;
        }
        let cat = votes.iter().max_by_key(|(_, n)| **n).map(|(c, _)| *c).unwrap_or("other");
        by_cat.entry(cat).or_default().push((*f, apis.iter().cloned().collect()));
    }

    let mut out = String::new();
    out.push_str(&format!("# dynamic import grouping (detonation {} steps, stop {:?})\n", r.steps, r.stop));
    out.push_str(&format!("# {} external calls, {} API stubs observed, {} functions attributed\n\n",
        calls.borrow().len(), stub.len(), fn_apis.len()));
    for (cat, fns) in &by_cat {
        out.push_str(&format!("== {cat}: {} functions ==\n", fns.len()));
        for (f, apis) in fns {
            out.push_str(&format!("  fn_{f:x}  [{}]\n", apis.join(", ")));
        }
        out.push('\n');
    }
    std::fs::write(&a[2], &out).unwrap();
    println!("{} API stubs, {} ext calls ({unresolved} unresolved), {} functions attributed -> {}",
        stub.len(), calls.borrow().len(), fn_apis.len(), a[2]);
    for (cat, fns) in &by_cat { println!("  {cat:<10} {} functions", fns.len()); }
}
