//! Transform synthesis (M2): recover a VM's decode transform from observed
//! `(raw VIP-indexed value -> decoded value)` pairs, with no hand-coded codec.
//!
//! The decode chains `VMProtect` favours -- `xor key`, `rol`/`ror`, `bswap`, `not`,
//! `xor K` -- are every one **affine over GF(2)**: `decoded = M · raw ⊕ c`, where
//! `M` is a bit-matrix and `c` a constant. So rather than searching an op DSL, we
//! recover `M` and `c` directly by Gaussian elimination over GF(2) from the
//! observed samples, then validate on held-out samples. Anything the data does
//! NOT fit affinely (e.g. a true `add` with carries, or a table lookup) makes the
//! system inconsistent and we report no transform -- fail-closed, never guessed.

/// An affine map over `GF(2)^width`: `decoded_bit_j = parity(matrix[j] & raw) ⊕
/// c_j`. `matrix[j]` is the input-bit mask for output bit `j`; `constant` holds
/// the `c_j`. Bits at or above `width` are zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineGf2 {
    pub width: u8,
    /// `matrix[j]` = which input bits XOR into output bit `j`.
    pub matrix: Vec<u64>,
    pub constant: u64,
}

impl AffineGf2 {
    /// Apply the transform to one raw value.
    #[must_use]
    pub fn apply(&self, raw: u64) -> u64 {
        let raw = raw & width_mask(self.width);
        let mut out = 0u64;
        for (j, &row) in self.matrix.iter().enumerate() {
            let parity = u64::from((row & raw).count_ones() & 1);
            let bit = parity ^ ((self.constant >> j) & 1);
            out |= bit << j;
        }
        out & width_mask(self.width)
    }

    /// `true` if the transform is a pure bit-permutation of the input plus a
    /// constant (each output bit copies exactly one input bit) -- i.e. a
    /// composition of only `rol`/`ror`/`bswap`/`not` with no bit-mixing `xor`
    /// between input bits. A quick, honest structural label for the result.
    #[must_use]
    pub fn is_permutation_plus_constant(&self) -> bool {
        self.matrix.iter().take(self.width as usize).all(|&row| row.is_power_of_two())
    }
}

fn width_mask(w: u8) -> u64 {
    if w >= 64 { u64::MAX } else { (1u64 << w) - 1 }
}

/// Recover an [`AffineGf2`] of the given bit width from `(raw, decoded)` samples,
/// or `None` if the data does not fit an affine map (inconsistent system).
///
/// Each output bit `j` satisfies `decoded_i[j] = (Σ_k M[j][k]·raw_i[k]) ⊕ c_j`,
/// one linear system over GF(2) whose coefficient rows `[raw_i bits, 1]` are
/// shared across all output bits -- so we eliminate the shared coefficient matrix
/// once, carrying every output bit as a right-hand side. Free (unexercised) input
/// columns are set to 0; callers should hold out samples to confirm the fit
/// generalises (see [`recover_and_validate`]).
///
/// # Panics
/// Panics if `width` is not in `1..=64`.
#[must_use]
#[allow(clippy::needless_range_loop)] // indices drive bit shifts, not just element access
pub fn recover_affine_gf2(samples: &[(u64, u64)], width: u8) -> Option<AffineGf2> {
    assert!((1..=64).contains(&width), "width must be 1..=64");
    let w = width as usize;
    let mask = width_mask(width);
    // Augmented rows: coef has input bits 0..w then the constant term at bit w
    // (always 1 for a sample); rhs carries all w output bits at once.
    let mut rows: Vec<(u128, u64)> = samples
        .iter()
        .map(|&(raw, dec)| {
            let coef = (u128::from(raw & mask)) | (1u128 << w);
            (coef, dec & mask)
        })
        .collect();
    if rows.is_empty() {
        return None;
    }
    let ncols = w + 1;
    let mut pivot_of_col: Vec<Option<usize>> = vec![None; ncols];
    let mut r = 0usize;
    for col in 0..ncols {
        let Some(sel) = (r..rows.len()).find(|&i| (rows[i].0 >> col) & 1 == 1) else {
            continue;
        };
        rows.swap(r, sel);
        for i in 0..rows.len() {
            if i != r && (rows[i].0 >> col) & 1 == 1 {
                rows[i].0 ^= rows[r].0;
                rows[i].1 ^= rows[r].1;
            }
        }
        pivot_of_col[col] = Some(r);
        r += 1;
    }
    // Consistency: a row with no coefficients but a non-zero rhs is 0 = 1 for some
    // output bit -> the data is not affine. Fail closed.
    for &(coef, rhs) in &rows {
        if coef == 0 && rhs != 0 {
            return None;
        }
    }
    // Read the solution. A pivot row for column `col` reduces to `x_col = rhs`
    // (its only coefficient is `col`); free columns take 0.
    let mut matrix = vec![0u64; 64];
    for col in 0..w {
        if let Some(pr) = pivot_of_col[col] {
            let xcol = rows[pr].1; // bit j = value of x_col for output bit j
            for j in 0..w {
                if (xcol >> j) & 1 == 1 {
                    matrix[j] |= 1u64 << col;
                }
            }
        }
    }
    let constant = pivot_of_col[w].map_or(0, |pr| rows[pr].1 & mask);
    matrix.truncate(w.max(1));
    Some(AffineGf2 { width, matrix, constant })
}

/// Recover a transform from a train split and confirm it reproduces every
/// held-out sample. Returns the transform only if it generalises exactly.
#[must_use]
pub fn recover_and_validate(samples: &[(u64, u64)], width: u8) -> Option<AffineGf2> {
    if samples.len() < 2 {
        return None;
    }
    let split = samples.len().saturating_sub(samples.len() / 4).max(1);
    let (train, held) = samples.split_at(split);
    let t = recover_affine_gf2(train, width)?;
    // Validate on held-out (and on train, which it fits by construction).
    let ok = held.iter().chain(train.iter()).all(|&(raw, dec)| t.apply(raw) == dec & width_mask(width));
    ok.then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rol32(x: u64, n: u32) -> u64 {
        (((x as u32).rotate_left(n)) as u64) & 0xffff_ffff
    }

    /// The real shape of the systems.xpl 0xc82c4c1 decode: a chain of
    /// `xor key; rol; bswap; rol; xor K; not; rol` -- all GF(2)-affine. The
    /// recoverer must reconstruct it exactly from samples alone.
    fn ground_truth(raw: u64) -> u64 {
        let k1 = 0xB4BF_9764u64;
        let k2 = 0x1234_5678u64;
        let mut x = raw & 0xffff_ffff;
        x ^= k1;
        x = rol32(x, 1);
        x = ((x as u32).swap_bytes() as u64) & 0xffff_ffff; // bswap32
        x = rol32(x, 2);
        x ^= k2;
        x = (!x) & 0xffff_ffff; // not
        x = rol32(x, 1);
        x
    }

    fn samples(f: impl Fn(u64) -> u64, n: usize) -> Vec<(u64, u64)> {
        // Deterministic LCG so the test is stable; 32-bit raws, >w for full rank.
        let mut s = 0x1234_5678u64;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let raw = (s >> 16) & 0xffff_ffff;
                (raw, f(raw))
            })
            .collect()
    }

    #[test]
    fn recovers_a_vmprotect_style_decode_chain() {
        let s = samples(ground_truth, 80);
        let t = recover_affine_gf2(&s, 32).expect("affine fit");
        // Reproduces ground truth on fresh inputs it never saw.
        for raw in [0u64, 1, 0xffff_ffff, 0xdead_beef, 0x0badf00d, 0x55555555] {
            assert_eq!(t.apply(raw), ground_truth(raw), "raw={raw:#x}");
        }
    }

    #[test]
    fn pure_xor_is_affine_and_flagged_permutation() {
        let f = |x: u64| (x ^ 0xABCD_1234) & 0xffff_ffff;
        let s = samples(f, 80);
        let t = recover_affine_gf2(&s, 32).unwrap();
        assert_eq!(t.constant, 0xABCD_1234);
        assert!(t.is_permutation_plus_constant(), "xor-const is a permutation (identity) + c");
        assert_eq!(t.apply(0x1111_2222), f(0x1111_2222));
    }

    #[test]
    fn rotate_is_a_bit_permutation() {
        let f = |x: u64| rol32(x, 7);
        let t = recover_affine_gf2(&samples(f, 80), 32).unwrap();
        assert!(t.is_permutation_plus_constant());
        assert_eq!(t.apply(0x8001_0002), f(0x8001_0002));
    }

    #[test]
    fn non_affine_data_is_rejected() {
        // Integer add has carries -> not GF(2)-affine -> no fit.
        let f = |x: u64| (x.wrapping_add(0x1000_0001)) & 0xffff_ffff;
        assert!(recover_affine_gf2(&samples(f, 80), 32).is_none());
    }

    #[test]
    fn validate_holds_out_samples() {
        let s = samples(ground_truth, 80);
        assert!(recover_and_validate(&s, 32).is_some());
        // A rank-deficient sample set that happens to fit train but is ambiguous
        // should still validate here because ground truth IS affine; the guard is
        // against a non-affine fit, covered above.
    }
}
