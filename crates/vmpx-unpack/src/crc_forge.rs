//! Forge a reflected CRC-32 continuation so an edited packed PE passes the
//! VMProtect loader's self-integrity check.
//!
//! The loader runs one reflected CRC-32 over its own bytes in a fixed read order
//! (captured as a trace) and *consumes* the running value at a few checkpoints to
//! drive later execution ("checksum as continuation"). Because the CRC byte-step
//! `crc = (crc>>8) ^ T[(crc^byte)&0xff]` is GF(2)-linear (the table map `x->T[x]`
//! is linear), the running value is an affine function of the input bytes, so the
//! *delta* between the edited and original running CRC is a pure linear function
//! of the byte deltas -- independent of the actual byte values (image reads carry
//! zero delta and only propagate state).
//!
//! To forge: pick a set of program-irrelevant "donor" bytes (header/section
//! padding that the CRC covers but the loader never interprets) and solve, over
//! GF(2), for donor values that zero the running-CRC delta at every consume
//! point. Zeroing the delta at the end of the file-read run is enough for an edit
//! confined to the final checkpoint slice: the propagation map is a bijection, so
//! delta=0 there forces delta=0 at every later position too.

const POLY: u32 = 0xEDB8_8320;

fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

/// A GF(2)-linear 32x32 map, stored as 32 column images (col[i] = M applied to
/// the i-th basis vector 1<<i). Applying M to v = XOR of col[i] for set bits i.
type Mat = [u32; 32];

fn mat_identity() -> Mat {
    let mut m = [0u32; 32];
    for i in 0..32 {
        m[i] = 1 << i;
    }
    m
}

fn mat_apply(m: &Mat, mut v: u32) -> u32 {
    let mut r = 0u32;
    let mut b = 0;
    while v != 0 {
        if v & 1 != 0 {
            r ^= m[b];
        }
        v >>= 1;
        b += 1;
    }
    r
}

/// Compose: result applies `a` then `b`.
fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let mut r = [0u32; 32];
    for i in 0..32 {
        r[i] = mat_apply(b, mat_apply(a, 1 << i));
    }
    r
}

fn mat_pow(base: &Mat, mut e: u64) -> Mat {
    let mut r = mat_identity();
    let mut b = *base;
    while e != 0 {
        if e & 1 != 0 {
            r = mat_mul(&r, &b);
        }
        b = mat_mul(&b, &b);
        e >>= 1;
    }
    r
}

/// One zero-byte propagation step as a matrix: delta' = (delta>>8) ^ T[delta&0xff].
fn zero_step_mat(t: &[u32; 256]) -> Mat {
    let mut m = [0u32; 32];
    for i in 0..32 {
        let e = 1u32 << i;
        m[i] = (e >> 8) ^ t[(e & 0xff) as usize];
    }
    m
}

/// A captured read-order trace: one entry per CRC byte-step, in order.
/// `tag` 1 = a file byte read at file offset `off`; any other tag = a non-file
/// (image) read whose byte is identical in original and edited files.
pub struct Trace {
    pub entries: Vec<(u8, u32)>,
}

impl Trace {
    /// Parse the `(u8 tag, u32 le offset)` record stream emitted by the resume
    /// harness (`TRACE_CSUM`).
    #[must_use]
    pub fn from_bytes(buf: &[u8]) -> Self {
        let mut entries = Vec::with_capacity(buf.len() / 5);
        let mut i = 0;
        while i + 5 <= buf.len() {
            let tag = buf[i];
            let off = u32::from_le_bytes([buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]]);
            entries.push((tag, off));
            i += 5;
        }
        Self { entries }
    }

    /// Index one past the last file (tag==1) read -- the natural single consume
    /// point for an edit confined to the final checkpoint slice.
    #[must_use]
    pub fn file_read_end(&self) -> usize {
        self.entries.iter().rposition(|(t, _)| *t == 1).map_or(0, |i| i + 1)
    }

    /// First entry index at which file offset `off` is read, if any.
    #[must_use]
    pub fn first_read_index(&self, off: u32) -> Option<usize> {
        self.entries.iter().position(|(t, o)| *t == 1 && *o == off)
    }
}

/// Running-CRC delta (edited XOR original) after processing trace entries
/// `[0, cons)`, given per-file-offset byte deltas looked up by `delta_at`.
fn graft_delta(
    trace: &Trace,
    cons: usize,
    t: &[u32; 256],
    delta_at: &dyn Fn(u32) -> u8,
) -> u32 {
    let mut delta: u32 = 0;
    for &(tag, off) in &trace.entries[..cons] {
        let db = if tag == 1 { u32::from(delta_at(off)) } else { 0 };
        delta = (delta >> 8) ^ t[((delta ^ db) & 0xff) as usize];
    }
    delta
}

/// Solve, over GF(2), for donor byte values that zero the running-CRC delta at
/// each consume point in `cons_points`.
///
/// `orig` / `edited` are the two files (same length); their byte diffs are the
/// forge target. `donor_offsets` are file offsets whose bytes are free to set
/// (program-irrelevant padding, covered by the CRC). On success the donor bytes
/// are written into `edited` and `Ok(())` is returned.
///
/// # Errors
/// If a donor/consume index is out of range, or the linear system is
/// inconsistent or rank-deficient (not enough independent donors).
pub fn forge(
    orig: &[u8],
    edited: &mut [u8],
    trace: &Trace,
    cons_points: &[usize],
    donor_offsets: &[usize],
) -> Result<(), String> {
    if orig.len() != edited.len() {
        return Err("file length changed".into());
    }
    let t = crc_table();
    let mz = zero_step_mat(&t);

    // Current graft delta at each consume point (donors still at original value).
    let delta_fn = |off: u32| -> u8 {
        let o = off as usize;
        edited[o] ^ orig[o]
    };
    let mut targets: Vec<u32> = cons_points
        .iter()
        .map(|&c| graft_delta(trace, c, &t, &delta_fn))
        .collect();

    // Donor contribution matrix. Column = (donor d, bit b). For consume point i,
    // the contribution of flipping bit b of donor d is MZ^(cons_i-1-j_d)(T[1<<b]),
    // where j_d is the donor's read index; zero if j_d >= cons_i.
    struct Col {
        donor: usize,
        bit: u8,
        per_cons: Vec<u32>,
    }
    let mut cols: Vec<Col> = Vec::new();
    // Precompute, per (donor, consume), the propagation matrix MZ^(cons-1-j).
    for (d, &off) in donor_offsets.iter().enumerate() {
        let j = trace
            .first_read_index(u32::try_from(off).map_err(|_| "donor offset too large")?)
            .ok_or_else(|| format!("donor {off:#x} not read in trace"))?;
        // one matrix per consume point for this donor
        let mats: Vec<Option<Mat>> = cons_points
            .iter()
            .map(|&c| {
                if j + 1 <= c {
                    Some(mat_pow(&mz, (c - 1 - j) as u64))
                } else {
                    None
                }
            })
            .collect();
        for b in 0..8u8 {
            let tv = t[(1usize << b) & 0xff];
            let per_cons = mats
                .iter()
                .map(|m| m.as_ref().map_or(0, |mm| mat_apply(mm, tv)))
                .collect();
            cols.push(Col { donor: d, bit: b, per_cons });
        }
    }

    // Build and solve the GF(2) system: XOR of selected columns == targets, over
    // all 32*len(cons) constraint bits. Column masks are Vec<u64> bitsets so the
    // donor count is unbounded (free tails can supply hundreds of donor bits).
    let ncol = cols.len();
    let words = ncol.div_ceil(64).max(1);
    let get = |m: &[u64], i: usize| (m[i / 64] >> (i % 64)) & 1 != 0;
    let xor_into = |dst: &mut [u64], src: &[u64]| {
        for (d, s) in dst.iter_mut().zip(src) {
            *d ^= *s;
        }
    };
    let lowest_set = |m: &[u64]| -> Option<usize> {
        m.iter().enumerate().find(|(_, w)| **w != 0).map(|(wi, w)| wi * 64 + w.trailing_zeros() as usize)
    };
    // (pivot col, col-mask bitset, rhs bit)
    let mut basis: Vec<(usize, Vec<u64>, u8)> = Vec::new();
    for (ci, &_c) in cons_points.iter().enumerate() {
        for bit in 0..32u32 {
            let mut mask = vec![0u64; words];
            for (k, col) in cols.iter().enumerate() {
                if (col.per_cons[ci] >> bit) & 1 != 0 {
                    mask[k / 64] |= 1u64 << (k % 64);
                }
            }
            let mut rhs = ((targets[ci] >> bit) & 1) as u8;
            for (pc, pmask, prhs) in &basis {
                if get(&mask, *pc) {
                    xor_into(&mut mask, pmask);
                    rhs ^= *prhs;
                }
            }
            match lowest_set(&mask) {
                None => {
                    if rhs != 0 {
                        return Err("CRC system inconsistent (edit touches a slice with no donors)".into());
                    }
                }
                Some(pc) => basis.push((pc, mask, rhs)),
            }
        }
    }
    // Back-substitute with free columns = 0.
    let mut x = vec![0u8; ncol];
    let mut sorted = basis.clone();
    sorted.sort_by(|a, b| b.0.cmp(&a.0));
    for (pc, mask, rhs) in sorted {
        let mut val = rhs;
        for b in 0..ncol {
            if b != pc && get(&mask, b) {
                val ^= x[b];
            }
        }
        x[pc] = val;
    }

    // Assemble donor byte values and write them in.
    let mut donor_vals = vec![0u8; donor_offsets.len()];
    for (k, col) in cols.iter().enumerate() {
        if x[k] != 0 {
            donor_vals[col.donor] |= 1 << col.bit;
        }
    }
    for (d, &off) in donor_offsets.iter().enumerate() {
        edited[off] = donor_vals[d];
    }

    // Verify: recompute the delta at every consume point -> must be zero.
    let verify = |off: u32| -> u8 {
        let o = off as usize;
        edited[o] ^ orig[o]
    };
    for (i, &c) in cons_points.iter().enumerate() {
        let d = graft_delta(trace, c, &t, &verify);
        if d != 0 {
            return Err(format!("forge verify failed at consume {i}: delta {d:#010x}"));
        }
        targets[i] = d;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_table_is_linear() {
        let t = crc_table();
        // T[a^b] == T[a]^T[b] for the reflected table (the property forge relies on).
        for a in 0u32..256 {
            for b in 0u32..256 {
                assert_eq!(t[(a ^ b) as usize], t[a as usize] ^ t[b as usize]);
            }
        }
    }

    #[test]
    fn zero_step_matrix_matches_scalar() {
        let t = crc_table();
        let m = zero_step_mat(&t);
        for &v in &[0u32, 1, 0xdead_beef, 0xffff_ffff, 0x1234_5678] {
            let scalar = (v >> 8) ^ t[(v & 0xff) as usize];
            assert_eq!(mat_apply(&m, v), scalar);
        }
    }
}
