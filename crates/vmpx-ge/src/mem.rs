//! The unified mutable-memory address space.
//!
//! One flat image (sections mapped at their RVAs) is both the instruction
//! source and read-only data: a read of a known image address returns concrete
//! bytes, which is what lets the engine decode unpacked / self-modifying code
//! and fold image-closed values. A symbolic store list over it provides
//! store-to-load forwarding for the stack and heap.

use crate::ir::{BinOp, Dag, Node, Ref, ResizeOp, Width};
use crate::simplify::simplify;

/// A flat virtual image: `va -> byte`, mutable so unpacker/JIT writes take
/// effect and later fetches see the materialised bytes. An optional page
/// overlay carries live snapshot memory (stack/heap/self-modified code), which
/// takes priority over the static section bytes.
pub struct Image {
    pub base: u64,
    pub bytes: Vec<u8>,
    pub overlay: std::collections::HashMap<u64, Vec<u8>>,
}

impl Image {
    /// Map a PE's sections into a flat image addressed by VA.
    #[must_use]
    pub fn from_pe(file: &[u8]) -> Option<Image> {
        let pe = vmpx_pe::PeImage::parse(file).ok()?;
        let base = pe.optional.image_base.checked_add_rva(vmpx_pe::Rva(0))?.0;
        let size = pe
            .sections
            .iter()
            .map(|s| s.virtual_address.0 as usize + s.virtual_size as usize)
            .max()
            .unwrap_or(0);
        let mut bytes = vec![0u8; size];
        for s in &pe.sections {
            let rva = s.virtual_address.0 as usize;
            let raw = s.pointer_to_raw_data.0 as usize;
            let avail = file.len().saturating_sub(raw);
            let n = (s.size_of_raw_data as usize).min(avail);
            let end = (rva + n).min(bytes.len());
            if rva < bytes.len() && raw < file.len() && end > rva {
                let n = end - rva;
                bytes[rva..end].copy_from_slice(&file[raw..raw + n]);
            }
        }
        Some(Image { base, bytes, overlay: std::collections::HashMap::new() })
    }

    /// A buffer already mapped so offset == RVA (e.g. `xpl_mapped.bin`).
    #[must_use]
    pub fn from_mapped(bytes: Vec<u8>, base: u64) -> Image {
        Image { base, bytes, overlay: std::collections::HashMap::new() }
    }

    /// Overlay a live memory page (snapshot stack/heap/self-modified code).
    pub fn set_page(&mut self, page_base: u64, data: Vec<u8>) {
        self.overlay.insert(page_base & !0xFFF, data);
    }

    #[must_use]
    pub fn read(&self, va: u64, n: usize) -> Option<&[u8]> {
        // Overlay (live snapshot memory) takes priority when it covers the span.
        let page = va & !0xFFF;
        if let Some(p) = self.overlay.get(&page) {
            let off = (va & 0xFFF) as usize;
            if off + n <= p.len() {
                return Some(&p[off..off + n]);
            }
        }
        let off = va.checked_sub(self.base)? as usize;
        self.bytes.get(off..off + n)
    }

    #[must_use]
    pub fn read_uint(&self, va: u64, w: Width) -> Option<u64> {
        let b = self.read(va, w.0 as usize)?;
        let mut v = 0u64;
        for (i, &byte) in b.iter().enumerate() {
            v |= u64::from(byte) << (i * 8);
        }
        Some(v)
    }

    pub fn write(&mut self, va: u64, data: &[u8]) {
        if let Some(off) = va.checked_sub(self.base)
            && let Some(slot) = self.bytes.get_mut(off as usize..off as usize + data.len())
        {
            slot.copy_from_slice(data);
        }
    }

    #[must_use]
    pub fn contains(&self, va: u64) -> bool {
        self.overlay.contains_key(&(va & !0xFFF))
            || va.checked_sub(self.base).is_some_and(|o| (o as usize) < self.bytes.len())
    }
}

/// A symbolic store: `width` bytes of `value` at `addr`, in program order.
#[derive(Clone)]
struct Store {
    addr: Ref,
    value: Ref,
    width: Width,
}

/// Abstract memory for execution: concrete image reads + a symbolic store list.
#[derive(Default, Clone)]
pub struct AbstractMem {
    stores: Vec<Store>,
    /// Store-list length at the last compaction (compact again only once it has
    /// grown materially past this, keeping compaction amortised O(1) per store).
    compacted_len: usize,
    /// A `[lo, hi)` window the OS loader commits zero-filled (the thread's
    /// committed stack / scratch below entry rsp). A concrete read in this window
    /// that no store covers reads as zero rather than an opaque symbolic load --
    /// the loader-entry model. `None` outside loader mode.
    zero_window: Option<(u64, u64)>,
}

impl AbstractMem {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `[lo, hi)` as loader-committed zero-filled memory.
    pub fn set_zero_window(&mut self, lo: u64, hi: u64) {
        self.zero_window = Some((lo, hi));
    }

    pub fn store(&mut self, addr: Ref, value: Ref, width: Width) {
        self.stores.push(Store { addr, value, width });
        // A prior store to the identical (address, width) is fully shadowed by a
        // later one for every reverse-scan load, so it is dead weight. Append is
        // O(1); periodically compact (drop shadowed stores, keep newest in order)
        // once the list outgrows the live set. Bounds the per-path store list to
        // the distinct live addresses -- the dominant live-memory sink when a
        // packer rewrites the same VM scratch slots across a long run.
        const COMPACT_AT: usize = 4096;
        if self.stores.len() >= COMPACT_AT && self.stores.len() >= 2 * self.compacted_len {
            self.compact();
        }
    }

    /// Drop stores fully shadowed by a later store to the same (addr, width),
    /// keeping the newest at its position (program order among survivors intact).
    fn compact(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let mut keep = vec![true; self.stores.len()];
        for i in (0..self.stores.len()).rev() {
            let s = &self.stores[i];
            if !seen.insert((s.addr, s.width)) {
                keep[i] = false;
            }
        }
        let mut i = 0;
        self.stores.retain(|_| {
            let k = keep[i];
            i += 1;
            k
        });
        self.compacted_len = self.stores.len();
    }

    /// Load `width` bytes at `addr`, with `base + displacement` alias reasoning.
    ///
    /// Two addresses `B + d1` and `B + d2` over the same symbolic base `B` (e.g.
    /// a stack pointer `rsp_in + k`) are compared by their constant
    /// displacements: an exact same-width hit forwards, a disjoint range is
    /// skipped (scan continues deeper -- this is what forwards a VM handler
    /// table built by a run of `push`es to a later `[rsp+idx]` load), and a
    /// partial overlap or an unprovable different base stops at an opaque load.
    pub fn load(&self, dag: &mut Dag, image: &Image, addr: Ref, width: Width) -> Ref {
        // Concrete address: byte-granular assembly. A wide read gathers each of its
        // bytes from the newest store covering that byte (image / committed-stack
        // zero-fill for the rest), so a qword read over several narrow stores -- the
        // way a packer writes VM scratch byte-by-byte -- resolves instead of
        // blocking on the lack of a single fully-containing store.
        if let Some(a) = dag.as_const(addr) {
            return self.load_concrete(dag, image, a, width);
        }
        // Symbolic base (e.g. `reg + k`): displacement reasoning against stores over
        // the SAME symbolic base. Forwards an exact / contained read, skips a
        // provably-disjoint store, and stops opaque on any unprovable overlap.
        let (lbase, ld) = decompose(dag, addr);
        for s in self.stores.iter().rev() {
            let (sbase, sd) = decompose(dag, s.addr);
            if lbase == sbase {
                let shi = sd.wrapping_add(i64::from(s.width.0));
                let lhi = ld.wrapping_add(i64::from(width.0));
                if ld >= sd && lhi <= shi {
                    let shift = (ld - sd) as u64 * 8;
                    let v = if shift == 0 {
                        s.value
                    } else {
                        let k = dag.konst(s.width, shift);
                        dag.bin(BinOp::Shr, s.value, k)
                    };
                    return if shift == 0 && width.0 == s.width.0 {
                        v
                    } else {
                        dag.resize(ResizeOp::Truncate, width, v)
                    };
                }
                if disjoint(ld, width, sd, s.width) {
                    continue;
                }
                break;
            }
            break; // incomparable base -> opaque
        }
        dag.load(width, addr)
    }

    /// Assemble a load at a concrete address from the per-byte newest writer.
    /// Returns an opaque load if any byte is shadowed by a symbolic-address store
    /// or comes from unmodelled memory (sound: never invents a value).
    fn load_concrete(&self, dag: &mut Dag, image: &Image, a: u64, width: Width) -> Ref {
        let w = u64::from(width.0);
        let mut bytes: Vec<Ref> = Vec::with_capacity(w as usize);
        for i in 0..w {
            match self.resolve_byte(dag, image, a.wrapping_add(i)) {
                Some(b) => bytes.push(b),
                None => {
                    if std::env::var("VMPX_GE_DBG_OPAQUE").is_ok() {
                        eprintln!("[opaque-load] {a:#x} w{} (byte {:#x} unresolved)", width.0, a.wrapping_add(i));
                    }
                    let ar = dag.konst(Width::W64, a);
                    return dag.load(width, ar);
                }
            }
        }
        // Little-endian concatenation; folds to a constant when every byte is one.
        let mut acc = dag.konst(width, 0);
        for (i, b) in bytes.into_iter().enumerate() {
            let ext = dag.resize(ResizeOp::ZeroExtend, width, b);
            let piece = if i == 0 {
                ext
            } else {
                let k = dag.konst(width, 8 * i as u64);
                dag.bin(BinOp::Shl, ext, k)
            };
            acc = dag.bin(BinOp::Or, acc, piece);
        }
        simplify(dag, acc)
    }

    /// The W8 value of the byte at concrete address `b`: the newest store covering
    /// it (concrete value folded, symbolic value byte-extracted), else an image
    /// byte, else committed-stack zero. `None` when a symbolic-address store might
    /// shadow it or the address is unmodelled -> the containing load is opaque.
    fn resolve_byte(&self, dag: &mut Dag, image: &Image, b: u64) -> Option<Ref> {
        for s in self.stores.iter().rev() {
            if let Some(sc) = dag.as_const(s.addr) {
                let sw = u64::from(s.width.0);
                if b >= sc && b < sc + sw {
                    let off = b - sc;
                    if let Some(cv) = dag.as_const(s.value) {
                        return Some(dag.konst(Width::W8, (cv >> (8 * off)) & 0xff));
                    }
                    let shr = if off == 0 {
                        s.value
                    } else {
                        let k = dag.konst(s.width, 8 * off);
                        dag.bin(BinOp::Shr, s.value, k)
                    };
                    return Some(dag.resize(ResizeOp::Truncate, Width::W8, shr));
                }
                // concrete store not covering b: keep scanning older stores
            } else {
                return None; // symbolic address might cover b -> opaque
            }
        }
        if let Some(v) = image.read_uint(b, Width::W8) {
            return Some(dag.konst(Width::W8, v));
        }
        if let Some((lo, hi)) = self.zero_window
            && b >= lo
            && b < hi
        {
            return Some(dag.konst(Width::W8, 0));
        }
        None
    }

    /// A fresh copy at a control-flow fork.
    #[must_use]
    pub fn fork(&self) -> AbstractMem {
        AbstractMem { stores: self.stores.clone(), compacted_len: self.compacted_len, zero_window: self.zero_window }
    }

    /// Sound join at a control-flow merge: keep the stores both predecessors
    /// made identically (their common prefix). A store on only one path is not
    /// guaranteed after the merge, so it is dropped and its slot reads opaque.
    #[must_use]
    pub fn join(&self, other: &AbstractMem) -> AbstractMem {
        let n = self
            .stores
            .iter()
            .zip(&other.stores)
            .take_while(|(a, b)| a.addr == b.addr && a.value == b.value && a.width == b.width)
            .count();
        AbstractMem { stores: self.stores[..n].to_vec(), compacted_len: 0, zero_window: self.zero_window }
    }

    /// The program-order store list as `(addr, value, width)` for emission.
    #[must_use]
    pub fn snapshot_stores(&self) -> Vec<(Ref, Ref, Width)> {
        self.stores.iter().map(|s| (s.addr, s.value, s.width)).collect()
    }
}

/// Split an address into a symbolic base and a constant displacement, folding
/// `base + c` / `base - c` / a bare constant. `None` base = absolute address.
fn decompose(dag: &Dag, addr: Ref) -> (Option<Ref>, i64) {
    match *dag.node(addr) {
        Node::Const { val, .. } => (None, val as i64),
        Node::Bin { op: BinOp::Add, a, b, .. } => {
            if let Some(c) = dag.as_const(b) {
                let (base, d) = decompose(dag, a);
                (base, d.wrapping_add(c as i64))
            } else if let Some(c) = dag.as_const(a) {
                let (base, d) = decompose(dag, b);
                (base, d.wrapping_add(c as i64))
            } else {
                (Some(addr), 0)
            }
        }
        Node::Bin { op: BinOp::Sub, a, b, .. } if dag.as_const(b).is_some() => {
            let c = dag.as_const(b).unwrap() as i64;
            let (base, d) = decompose(dag, a);
            (base, d.wrapping_sub(c))
        }
        _ => (Some(addr), 0),
    }
}

/// Whether `[d1, d1+w1)` and `[d2, d2+w2)` do not overlap.
fn disjoint(d1: i64, w1: Width, d2: i64, w2: Width) -> bool {
    let e1 = d1 + i64::from(w1.0);
    let e2 = d2 + i64::from(w2.0);
    e1 <= d2 || e2 <= d1
}

/// Resolve `addr` against memory with a prior simplify pass.
#[must_use]
pub fn load_simplified(dag: &mut Dag, mem: &AbstractMem, image: &Image, addr: Ref, w: Width) -> Ref {
    let a = simplify(dag, addr);
    let v = mem.load(dag, image, a, w);
    simplify(dag, v)
}
