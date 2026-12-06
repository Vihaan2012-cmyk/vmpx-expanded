//! Test apparatus for neutralizing the Themida integrity verdict: apply configured
//! memory patches and/or control-flow redirects during the sandboxed run, continue
//! past the verdict, then dump and measure the entropy of `test`'s page (RVA
//! 0x10e530) and a .text sample — the direct check for whether .text actually
//! decrypted (entropy drops from ~7.9 toward ~6 or lower for real code).
//! usage: cc_neutralize <module> [max_steps]
//!   env:
//!     VMPX_PATCH=addr:size:value[,...]   (hex) write value (size bytes) at addr,
//!                                         re-applied whenever the guest reads it
//!     VMPX_REDIR=from:to:good[,...]      (hex) when flow goes from->to, force ->good
//!     VMPX_DUMP_AT=rva                   dump trigger step is the natural stop
use std::cell::RefCell;
use std::rc::Rc;

use vmpx_emulate::{
    detonate_with, export_reference_from_imports, Access, Cpu, DetonateOptions, FlowEvent, Hook,
    HookAction, Interest, MemEvent, Memory, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

fn parse_hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
}

struct Patch {
    addr: u64,
    size: u32,
    value: u64,
}

struct Neutralize {
    patches: Vec<Patch>,
    redirs: Vec<(u64, u64, u64)>,
    applied: Rc<RefCell<u64>>,
    redir_hits: Rc<RefCell<u64>>,
}

impl Hook for Neutralize {
    fn interest(&self) -> Interest {
        Interest {
            flow_all: !self.redirs.is_empty(),
            read_all: !self.patches.is_empty(),
            write_all: !self.patches.is_empty(),
            ..Interest::NONE
        }
    }
    fn on_flow(&mut self, ev: &FlowEvent, cpu: &mut Cpu, _m: &mut Memory) -> HookAction {
        for &(from, to, good) in &self.redirs {
            if ev.from == from && ev.to == to {
                cpu.rip = good;
                *self.redir_hits.borrow_mut() += 1;
                return HookAction::Redirect;
            }
        }
        HookAction::Continue
    }
    fn on_mem(&mut self, ev: &MemEvent, _c: &mut Cpu, mem: &mut Memory) -> HookAction {
        // Re-assert patched values on read, so a value recomputed/overwritten by
        // the guest is forced to our target whenever it is consumed.
        if matches!(ev.access, Access::Read) {
            for p in &self.patches {
                if ev.addr == p.addr {
                    let bytes = p.value.to_le_bytes();
                    let _ = mem.write(p.addr, &bytes[..p.size as usize]);
                    *self.applied.borrow_mut() += 1;
                }
            }
        }
        HookAction::Continue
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
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(450_000_000);

    let patches: Vec<Patch> = std::env::var("VMPX_PATCH")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|p| {
                    let f: Vec<&str> = p.split(':').collect();
                    match f.as_slice() {
                        [addr, size, value] => Some(Patch {
                            addr: parse_hex(addr)?,
                            size: parse_hex(size)? as u32,
                            value: parse_hex(value)?,
                        }),
                        _ => None,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let redirs: Vec<(u64, u64, u64)> = std::env::var("VMPX_REDIR")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|p| {
                    let f: Vec<&str> = p.split(':').collect();
                    match f.as_slice() {
                        [a, b, c] => Some((parse_hex(a)?, parse_hex(b)?, parse_hex(c)?)),
                        _ => None,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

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
        dump: true,
        accelerate_protector_loops: accel,
        ..Default::default()
    };

    let applied = Rc::new(RefCell::new(0));
    let redir_hits = Rc::new(RefCell::new(0));
    let hook = Neutralize {
        patches,
        redirs,
        applied: Rc::clone(&applied),
        redir_hits: Rc::clone(&redir_hits),
    };
    println!("patches/redirs configured; max_steps={max_steps}");

    match detonate_with(&pe, &opts, Some(Box::new(hook))) {
        Ok(r) => {
            println!("stop={:?} steps={} final_rip={:#x} oep={:?}", r.stop, r.steps, r.rip, r.observed.oep);
            println!("patch-applies={} redir-hits={}", applied.borrow(), redir_hits.borrow());
            if let Some(dump) = r.dump.as_ref() {
                let probe = |rva: u64, n: usize, label: &str| {
                    match dump.read(base + rva, n) {
                        Some(b) => println!("  {label} rva {:#x}: entropy {:.2} first8={:02x?}", rva, entropy(&b), &b[..8.min(b.len())]),
                        None => println!("  {label} rva {:#x}: not captured", rva),
                    }
                };
                println!("--- decryption check ---");
                probe(0x10e530, 0x400, "test");
                probe(0x1000, 0x1000, ".text@0x1000");
                probe(0x80000, 0x1000, ".text@0x80000");
                probe(0x200000, 0x1000, ".text@0x200000");
            } else {
                println!("no dump");
            }
        }
        Err(e) => println!("detonate error: {e:?}"),
    }
}
