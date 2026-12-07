//! Decrypt-trap: recover a JIT/encrypt-on-return code region that no single
//! snapshot (static or dynamic) captures. We detonate in-process, run PAST OEP
//! (set VMPX_OEP_KEEP_RUNNING=1) so the entry logic JIT-decrypts function bodies,
//! and a flow hook snapshots each page of the target block the instant execution
//! enters it (when it is necessarily decrypted in memory).
//!
//! usage: cv_decrypttrap <module> <block_lo_rva> <block_hi_rva> [max_steps] [exe-args...]
//!   e.g. cv_decrypttrap Virtualizer_console.exe 0x1000 0x37EF08 1200000000
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES, DYNAMIC_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const PG: u64 = 0x1000;
const CAPTURE_PAGES: u64 = 8; // snapshot 8 pages (32 KiB) from the entered page

struct DecryptTrap {
    lo: u64,
    hi: u64,
    pages: Rc<RefCell<BTreeMap<u64, Vec<u8>>>>,
    enters: Rc<RefCell<u64>>,
    writes: Rc<RefCell<u64>>,
}

impl Hook for DecryptTrap {
    fn on_flow(&mut self, ev: &FlowEvent, _cpu: &mut Cpu, mem: &mut Memory) -> HookAction {
        if ev.to >= self.lo && ev.to < self.hi {
            *self.enters.borrow_mut() += 1;
            let base = ev.to & !(PG - 1);
            let mut map = self.pages.borrow_mut();
            for i in 0..CAPTURE_PAGES {
                let p = base + i * PG;
                if p < self.lo || p >= self.hi {
                    continue;
                }
                // First-seen wins: the page is decrypted when first executed;
                // a later encrypt-on-return pass must not overwrite our plaintext.
                if map.contains_key(&p) {
                    continue;
                }
                let mut buf = vec![0u8; PG as usize];
                if mem.read(p, &mut buf).is_ok() {
                    map.insert(p, buf);
                }
            }
        }
        HookAction::Continue
    }

    fn on_mem(&mut self, ev: &MemEvent, _cpu: &mut Cpu, _mem: &mut Memory) -> HookAction {
        if ev.access == Access::Write && ev.addr >= self.lo && ev.addr < self.hi {
            *self.writes.borrow_mut() += 1;
        }
        HookAction::Continue
    }

    fn interest(&self) -> Interest {
        Interest {
            flow: [(self.lo, self.hi), (0, 0)],
            write: [(self.lo, self.hi), (0, 0)],
            flow_pages: true,
            write_pages: true,
            ..Interest::NONE
        }
    }
}

fn entropy(b: &[u8]) -> f64 {
    if b.is_empty() {
        return 0.0;
    }
    let mut f = [0u64; 256];
    for &x in b {
        f[x as usize] += 1;
    }
    let n = b.len() as f64;
    -f.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / n; p * p.log2() }).sum::<f64>()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = a[1].clone();
    let lo_rva = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let hi_rva = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let max_steps: u64 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1_200_000_000);
    let exe_args: Vec<u64> = Vec::new(); // (string args not wired here; coverage via no-arg path)

    let bytes = std::fs::read(&path).expect("read module");
    let pe = PeImage::parse(&bytes).unwrap();
    let base = pe.optional.image_base.0;
    let (lo, hi) = (base + lo_rva, base + hi_rva);
    println!(
        "base={base:#x} block=[{lo:#x},{hi:#x}) ({} KiB) max_steps={max_steps}",
        (hi - lo) / 1024
    );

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

    let pages = Rc::new(RefCell::new(BTreeMap::<u64, Vec<u8>>::new()));
    let enters = Rc::new(RefCell::new(0u64));
    let writes = Rc::new(RefCell::new(0u64));
    let trap = DecryptTrap {
        lo,
        hi,
        pages: Rc::clone(&pages),
        enters: Rc::clone(&enters),
        writes: Rc::clone(&writes),
    };

    let opts = DetonateOptions {
        max_steps,
        args: exe_args,
        export_reference,
        dump: true,
        ..Default::default()
    };
    let r = detonate_with(&pe, &opts, Some(Box::new(trap))).expect("detonate");
    println!("stop={:?} steps={} final_rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
    println!(
        "flow-enters into block: {}   writes into block: {}",
        enters.borrow(),
        writes.borrow()
    );
    if !r.audit.is_empty() {
        let hot = |k: &str| {
            let k = k.to_lowercase();
            ["stop", "unmod", "unlist", "network", "blocked", "lenient", "exittrail", "fault", "unsupported"]
                .iter().any(|m| k.contains(m))
        };
        println!("--- audit: STOP-SIGNALLING entries ---");
        for (k, n) in r.audit.iter().filter(|(k, _)| hot(k)) {
            println!("  {k}  x{n}");
        }
    }
    if let Some(dump) = r.dump.as_ref() {
        if let Some(code) = dump.read(r.rip, 24) {
            print!("bytes @ final_rip {:#x}:", r.rip);
            for b in &code { print!(" {b:02X}"); }
            println!();
            let mut d = iced_x86::Decoder::with_ip(64, &code, r.rip, iced_x86::DecoderOptions::NONE);
            for _ in 0..4 { if !d.can_decode() { break; } let i = d.decode(); println!("  {:#x}  {:?}  len={}", i.ip(), i.code(), i.len()); }
        }
    }

    let map = pages.borrow();
    let span = (hi - lo) as usize;
    let mut flat = vec![0u8; span];
    let mut covered = 0usize;
    for (&p, buf) in map.iter() {
        let off = (p - lo) as usize;
        if off + buf.len() <= span {
            flat[off..off + buf.len()].copy_from_slice(buf);
            covered += buf.len();
        }
    }
    println!(
        "captured {} pages, {} bytes = {:.1}% of block; captured-bytes entropy={:.2}",
        map.len(),
        covered,
        100.0 * covered as f64 / span as f64,
        entropy(&flat.iter().copied().filter(|&b| b != 0).collect::<Vec<_>>())
    );

    if !map.is_empty() {
        // Disassemble the first captured page as a plaintext sanity check.
        let (&p0, b0) = map.iter().next().unwrap();
        println!("first captured page {p0:#x} (entropy {:.2}):", entropy(b0));
        let mut d = iced_x86::Decoder::with_ip(64, b0, p0, iced_x86::DecoderOptions::NONE);
        for _ in 0..8 {
            if !d.can_decode() {
                break;
            }
            let i = d.decode();
            println!("  {:#x}  {:?}  len={}", i.ip(), i.code(), i.len());
        }
        let out = format!("{path}.trapped.bin");
        std::fs::write(&out, &flat).unwrap();
        println!("WROTE captured block -> {out} ({span} bytes, zero where uncovered)");
    }
}
