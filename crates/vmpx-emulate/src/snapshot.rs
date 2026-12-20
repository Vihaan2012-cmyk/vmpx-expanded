//! Full emulator state checkpoint: CPU + paged memory to a single file, so a
//! costly init (e.g. the ~27B-step `.xpl` startup) is run once and restored in
//! seconds per experiment.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::cpu::Cpu;
use crate::memory::Memory;

const MAGIC: &[u8; 8] = b"VMPXSNP1";

/// Write `cpu` + `mem` to `path`.
pub fn save(cpu: &Cpu, mem: &Memory, path: &Path) -> std::io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(MAGIC)?;
    cpu.save(&mut w)?;
    mem.save(&mut w)?;
    w.flush()
}

/// Restore a `(Cpu, Memory)` written by [`save`].
pub fn load(path: &Path) -> std::io::Result<(Cpu, Memory)> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a vmpx snapshot",
        ));
    }
    let cpu = Cpu::load(&mut r)?;
    let mem = Memory::load(&mut r)?;
    Ok((cpu, mem))
}

/// The register-level difference between two CPU states: which GPRs changed
/// (index into `Cpu::regs`, with old/new values), whether `rip`/`rflags`
/// changed, and which XMM lanes differ. The building block for a differential
/// oracle -- run a recovered function and the native original from the same
/// entry snapshot, then `diff_cpu` the two exit states.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuDiff {
    pub regs: Vec<(usize, u64, u64)>,
    pub rip: Option<(u64, u64)>,
    pub rflags: Option<(u64, u64)>,
    pub xmm: Vec<(usize, u128, u128)>,
}

impl CpuDiff {
    /// `true` when the two CPU states are register-identical.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.regs.is_empty() && self.rip.is_none() && self.rflags.is_none() && self.xmm.is_empty()
    }
}

/// Diff two CPU states. `rflags` comparison masks out `undef_flags` bits (an
/// instruction that leaves a flag undefined must not count as a difference).
#[must_use]
pub fn diff_cpu(a: &Cpu, b: &Cpu) -> CpuDiff {
    let mut d = CpuDiff::default();
    for i in 0..a.regs.len() {
        if a.regs[i] != b.regs[i] {
            d.regs.push((i, a.regs[i], b.regs[i]));
        }
    }
    for i in 0..a.xmm.len() {
        if a.xmm[i] != b.xmm[i] {
            d.xmm.push((i, a.xmm[i], b.xmm[i]));
        }
    }
    if a.rip != b.rip {
        d.rip = Some((a.rip, b.rip));
    }
    let defined = !(a.undef_flags | b.undef_flags);
    if (a.rflags & defined) != (b.rflags & defined) {
        d.rflags = Some((a.rflags, b.rflags));
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Perm, PAGE_SIZE};

    #[test]
    fn round_trip_preserves_cpu_and_memory() {
        let dir = std::env::temp_dir();
        let path = dir.join("vmpx_snap_test.bin");

        let mut cpu = Cpu {
            regs: [0; 16],
            rip: 0x1400,
            rflags: 0x246,
            undef_flags: 0,
            gs_base: 0x7fff_0000,
            xmm: [0; 16],
            mxcsr: 0x1f80,
        };
        for (i, r) in cpu.regs.iter_mut().enumerate() {
            *r = 0xdead_0000 + i as u64;
        }
        cpu.xmm[3] = 0x1122_3344_5566_7788_9900_aabb_ccdd_eeff;

        let mut mem = Memory::new();
        let a = 0x10_0000u64;
        mem.map(a, PAGE_SIZE, Perm::RW).unwrap();
        mem.map(a + PAGE_SIZE * 4, PAGE_SIZE, Perm::RX).unwrap();
        mem.write_uint(a, 8, 0xcafe_babe_dead_beef).unwrap();
        mem.write_uint(a + 0x20, 4, 0x1234_5678).unwrap();

        save(&cpu, &mem, &path).unwrap();
        let (cpu2, mut mem2) = load(&path).unwrap();

        assert_eq!(cpu, cpu2);
        assert_eq!(mem2.read_uint(a, 8).unwrap(), 0xcafe_babe_dead_beef);
        assert_eq!(mem2.read_uint(a + 0x20, 4).unwrap(), 0x1234_5678);
        // RX page restored with its perm (reads ok, writes fault).
        assert!(mem2.write_uint(a + PAGE_SIZE * 4, 8, 1).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn diff_cpu_reports_reg_rip_and_masks_undef_flags() {
        let base = Cpu {
            regs: [0; 16],
            rip: 0x1000,
            rflags: 0x202,
            undef_flags: 0,
            gs_base: 0,
            xmm: [0; 16],
            mxcsr: 0x1f80,
        };
        let mut other = base.clone();
        other.regs[3] = 0x42;
        other.rip = 0x1005;
        other.xmm[1] = 0xdead;
        let d = diff_cpu(&base, &other);
        assert_eq!(d.regs, vec![(3, 0, 0x42)]);
        assert_eq!(d.rip, Some((0x1000, 0x1005)));
        assert_eq!(d.xmm, vec![(1, 0, 0xdead)]);
        assert!(!d.is_empty());

        // A flag that both sides leave undefined is not a difference.
        let mut a = base.clone();
        let mut b = base.clone();
        a.rflags |= 0x800; // OF set on one side only…
        a.undef_flags |= 0x800; // …but declared undefined on a
        b.undef_flags |= 0x800;
        assert!(diff_cpu(&a, &b).rflags.is_none(), "undefined flag bits must be masked out");
        assert!(diff_cpu(&base, &base).is_empty());
    }
}
