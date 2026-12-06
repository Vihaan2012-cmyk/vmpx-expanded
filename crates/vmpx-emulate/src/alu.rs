//! Pure ALU/shift semantics with exact flag results.

use crate::cpu::{AF, CF, OF, PF, SF, ZF, mask};

const ALL: u64 = CF | PF | AF | ZF | SF | OF;

/// Flag update: bits in `def` take `val`; bits in `undef` become undefined;
/// all other flags are preserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flags {
    pub def: u64,
    pub val: u64,
    pub undef: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alu {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Shl,
    Shr,
    Sar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotate {
    Rol,
    Ror,
    Rcl,
    Rcr,
}

/// Sign-extend the low `bytes` of `v` to 64 bits.
fn sext(v: u64, bytes: u32) -> u64 {
    if bytes >= 8 {
        v
    } else {
        let sh = 64 - bytes * 8;
        (((v << sh) as i64) >> sh) as u64
    }
}

fn bit(v: u64, n: u32) -> u64 {
    (v >> n) & 1
}

/// PF (bit 2) for each low result byte: set when it has an even number of 1 bits.
const PARITY: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = if (i as u32).count_ones() % 2 == 0 { 4 } else { 0 };
        i += 1;
    }
    t
};

#[inline(always)]
fn szp(res: u64, bits: u32) -> u64 {
    // Branchless; PF is the even parity of the low byte (nibble-fold + table).
    (u64::from(res == 0) << 6) | (((res >> (bits - 1)) & 1) << 7) | u64::from(PARITY[(res & 0xff) as usize])
}

fn pick(cond: bool, f: u64) -> u64 {
    if cond { f } else { 0 }
}

/// Two-operand ALU op over `bytes` (1/2/4/8) wide operands.
#[must_use]
#[inline(always)]
pub fn arith(op: Alu, a: u64, b: u64, bytes: u32) -> (u64, Flags) {
    let sh = 64 - bytes * 8;
    // Operands left-aligned in 64 bits: the native carry/overflow of the wide
    // add/sub is exactly the narrow operation's CF/OF.
    let (xa, xb) = (a << sh, b << sh);
    match op {
        Alu::Add => {
            let (x, cf) = xa.overflowing_add(xb);
            let (_, of) = (xa as i64).overflowing_add(xb as i64);
            let r = x >> sh;
            let val = szp(r, bytes * 8) | u64::from(cf) | (u64::from(of) << 11) | ((a ^ b ^ r) & AF);
            (r, Flags { def: ALL, val, undef: 0 })
        }
        Alu::Sub => {
            let (x, cf) = xa.overflowing_sub(xb);
            let (_, of) = (xa as i64).overflowing_sub(xb as i64);
            let r = x >> sh;
            let val = szp(r, bytes * 8) | u64::from(cf) | (u64::from(of) << 11) | ((a ^ b ^ r) & AF);
            (r, Flags { def: ALL, val, undef: 0 })
        }
        Alu::And | Alu::Or | Alu::Xor => {
            let r = match op {
                Alu::And => a & b,
                Alu::Or => a | b,
                _ => a ^ b,
            } & (u64::MAX >> sh);
            (r, Flags { def: CF | OF | SF | ZF | PF, val: szp(r, bytes * 8), undef: AF })
        }
    }
}

/// `inc`/`dec`: like add/sub of 1 but CF is preserved.
#[must_use]
pub fn incdec(a: u64, dec: bool, bytes: u32) -> (u64, Flags) {
    let (r, f) = arith(if dec { Alu::Sub } else { Alu::Add }, a, 1, bytes);
    (r, Flags { def: ALL & !CF, val: f.val & !CF, undef: 0 })
}

#[must_use]
pub fn neg(a: u64, bytes: u32) -> (u64, Flags) {
    arith(Alu::Sub, 0, a, bytes)
}

/// Shift with x64 count masking. `None` when the masked count is zero (no
/// register or flag change).
#[must_use]
#[inline(always)]
pub fn shift(kind: Shift, a: u64, count: u64, bytes: u32) -> Option<(u64, Flags)> {
    let m = mask(bytes);
    let bits = bytes * 8;
    let a = a & m;
    let c = u32::try_from(count & if bytes == 8 { 63 } else { 31 }).ok()?;
    if c == 0 {
        return None;
    }
    // Intel marks CF "undefined" for SHL/SHR once the count reaches the operand
    // width, but the hardware result is deterministic (and VMProtect's mutator
    // relies on it): a shift register that has pushed out every original bit
    // carries a 0, so CF == 0 for a count past the width. We model that exact
    // value. SAR shifts in the sign bit, so its CF is the sign bit for any
    // count at/over the width.
    let (res, cf) = match kind {
        Shift::Shl => ((a << c) & m, Some(if c <= bits { bit(a, bits - c) } else { 0 })),
        Shift::Shr => (a >> c, Some(if c <= bits { bit(a, c - 1) } else { 0 })),
        Shift::Sar => {
            let sa = ((a << (64 - bits)) as i64) >> (64 - bits);
            (((sa >> c.min(63)) as u64) & m, Some(bit(sa as u64, (c - 1).min(63))))
        }
    };
    // OF is architecturally defined only for a 1-bit shift. For a multi-bit
    // shift it is left undefined, but real silicon produces a deterministic
    // value: the same 1-bit formula evaluated on the final state (observed-tier,
    // matches the common QEMU/Unicorn result). We always compute that value and
    // carry it in `val`; it only becomes a *defined* flag for the 1-bit case
    // (otherwise it stays in `undef`, so the default fail-closed path is
    // byte-for-byte unchanged and only the detonation mode reads it).
    let of_det = match kind {
        Shift::Shl => bit(res, bits - 1) ^ cf.unwrap_or(0),
        Shift::Shr => bit(a, bits - 1),
        Shift::Sar => 0,
    };
    let mut def = SF | ZF | PF;
    let mut undef = AF; // AF deterministic value is 0 (absent from `val`).
    let mut val = szp(res, bits) | pick(of_det != 0, OF);
    match cf {
        Some(v) => {
            def |= CF;
            val |= pick(v != 0, CF);
        }
        None => undef |= CF,
    }
    if c == 1 {
        def |= OF;
    } else {
        undef |= OF;
    }
    Some((res, Flags { def, val, undef }))
}

/// `adc`: `a + b + carry`, exact flags (same model as `Alu::Add`).
#[must_use]
#[inline(always)]
pub fn adc(a: u64, b: u64, carry: bool, bytes: u32) -> (u64, Flags) {
    let bits = bytes * 8;
    let sh = 64 - bits;
    let (x1, c1) = (a << sh).overflowing_add(b << sh);
    let (x2, c2) = x1.overflowing_add(u64::from(carry) << sh);
    let r = x2 >> sh;
    let of = (((a ^ r) & (b ^ r)) >> (bits - 1)) & 1;
    let val = szp(r, bits) | u64::from(c1 | c2) | (of << 11) | ((a ^ b ^ r) & AF);
    (r, Flags { def: ALL, val, undef: 0 })
}

/// `sbb`: `a - b - borrow`, exact flags (same model as `Alu::Sub`).
#[must_use]
#[inline(always)]
pub fn sbb(a: u64, b: u64, borrow: bool, bytes: u32) -> (u64, Flags) {
    let bits = bytes * 8;
    let m = u64::MAX >> (64 - bits);
    let (a, b) = (a & m, b & m);
    let r = a.wrapping_sub(b).wrapping_sub(u64::from(borrow)) & m;
    let cf = u64::from(a < b || (a == b && borrow));
    let of = (((a ^ b) & (a ^ r)) >> (bits - 1)) & 1;
    let val = szp(r, bits) | cf | (of << 11) | ((a ^ b ^ r) & AF);
    (r, Flags { def: ALL, val, undef: 0 })
}

// mul/imul leave SF, ZF, AF, PF architecturally undefined; only CF/OF are set.
// For the detonation mode the deterministic silicon value of the undefined bits
// (observed-tier, matching QEMU) is SF/ZF/PF derived from the LOW result half
// and AF = 0; each producer carries that in `Flags.val` (masked out of the
// default path by `def`), via `szp` on that result half.
const MULDEF: u64 = CF | OF;
const MULUNDEF: u64 = SF | ZF | AF | PF;

/// Unsigned 1-operand `mul`: returns `(low, high)` halves and flags. CF=OF when
/// the high half is non-zero (result does not fit the low half).
#[must_use]
pub fn mul(a: u64, b: u64, bytes: u32) -> (u64, u64, Flags) {
    let m = mask(bytes);
    let bits = bytes * 8;
    let p = u128::from(a & m) * u128::from(b & m);
    let lo = (p as u64) & m;
    let hi = ((p >> bits) as u64) & m;
    let val = pick(hi != 0, MULDEF) | szp(lo, bits);
    (lo, hi, Flags { def: MULDEF, val, undef: MULUNDEF })
}

/// Signed 1-operand `imul`: returns `(low, high)` halves and flags. CF=OF when
/// the full product does not fit a signed `bytes`-wide value.
#[must_use]
pub fn imul1(a: u64, b: u64, bytes: u32) -> (u64, u64, Flags) {
    let m = mask(bytes);
    let bits = bytes * 8;
    let p = i128::from(sext(a, bytes) as i64) * i128::from(sext(b, bytes) as i64);
    let lo = (p as u64) & m;
    let hi = ((p >> bits) as u64) & m;
    let fits = p >= -(1i128 << (bits - 1)) && p < (1i128 << (bits - 1));
    let val = pick(!fits, MULDEF) | szp(lo, bits);
    (lo, hi, Flags { def: MULDEF, val, undef: MULUNDEF })
}

/// Signed 2/3-operand `imul`: truncated result with CF=OF on signed overflow.
#[must_use]
pub fn imul_n(a: u64, b: u64, bytes: u32) -> (u64, Flags) {
    let m = mask(bytes);
    let bits = bytes * 8;
    let p = i128::from(sext(a, bytes) as i64) * i128::from(sext(b, bytes) as i64);
    let r = (p as u64) & m;
    let fits = p >= -(1i128 << (bits - 1)) && p < (1i128 << (bits - 1));
    let val = pick(!fits, MULDEF) | szp(r, bits);
    (r, Flags { def: MULDEF, val, undef: MULUNDEF })
}

/// `div`/`idiv` of the double-wide dividend `hi:lo` by `divisor`. For byte
/// operands pass `hi = AH`, `lo = AL`. Returns `(quotient, remainder)` or
/// `None` for #DE (divide-by-zero or quotient out of range) — never traps.
/// All status flags are left undefined by the caller.
#[must_use]
pub fn divmod(hi: u64, lo: u64, divisor: u64, bytes: u32, signed: bool) -> Option<(u64, u64)> {
    let m = mask(bytes);
    let bits = bytes * 8;
    if divisor & m == 0 {
        return None;
    }
    let raw = (u128::from(hi & m) << bits) | u128::from(lo & m);
    if signed {
        let sh = 128 - 2 * bits;
        let num = if sh == 0 { raw as i128 } else { ((raw << sh) as i128) >> sh };
        let d = i128::from(sext(divisor, bytes) as i64);
        let q = num / d;
        let r = num % d;
        let qmax = (1i128 << (bits - 1)) - 1;
        let qmin = -(1i128 << (bits - 1));
        if q < qmin || q > qmax {
            return None;
        }
        Some(((q as u64) & m, (r as u64) & m))
    } else {
        let d = u128::from(divisor & m);
        let q = raw / d;
        if q > u128::from(m) {
            return None;
        }
        Some((q as u64, (raw % d) as u64))
    }
}

/// `shld`/`shrd` double-precision shift, exact flags. Requires `0 < cnt < bits`
/// (the caller rejects an out-of-range count, which is architecturally
/// undefined). CF is the last bit shifted out; OF defined only for a 1-bit
/// shift; AF undefined.
#[must_use]
pub fn dshift(left: bool, dest: u64, src: u64, cnt: u32, bytes: u32) -> (u64, Flags) {
    let m = mask(bytes);
    let bits = bytes * 8;
    let (dest, src) = (dest & m, src & m);
    let (res, cf) = if left {
        (((dest << cnt) | (src >> (bits - cnt))) & m, bit(dest, bits - cnt))
    } else {
        (((dest >> cnt) | (src << (bits - cnt))) & m, bit(dest, cnt - 1))
    };
    // OF defined only for a 1-bit shift; its deterministic multi-bit value (the
    // same formula) is always carried in `val` for the detonation mode.
    let of = bit(dest, bits - 1) ^ bit(res, bits - 1);
    let mut def = CF | SF | ZF | PF;
    let val = szp(res, bits) | pick(cf != 0, CF) | pick(of != 0, OF);
    let mut undef = AF; // AF deterministic value is 0.
    if cnt == 1 {
        def |= OF;
    } else {
        undef |= OF;
    }
    (res, Flags { def, val, undef })
}

/// `rol`/`ror`/`rcl`/`rcr`. `None` when the masked count is a no-op (flags
/// unchanged). CF always defined; OF defined only for a 1-bit rotate (else
/// undefined); SF/ZF/AF/PF are never affected.
#[must_use]
pub fn rotate(kind: Rotate, a: u64, count: u64, cf_in: bool, bytes: u32) -> Option<(u64, Flags)> {
    let m = mask(bytes);
    let bits = bytes * 8;
    let a = a & m;
    let masked = (count & if bytes == 8 { 63 } else { 31 }) as u32;
    let (res, cf) = match kind {
        Rotate::Rol | Rotate::Ror => {
            if masked == 0 {
                return None;
            }
            let cnt = masked % bits;
            let res = if cnt == 0 {
                a
            } else if kind == Rotate::Rol {
                ((a << cnt) | (a >> (bits - cnt))) & m
            } else {
                ((a >> cnt) | (a << (bits - cnt))) & m
            };
            let cf = if kind == Rotate::Rol { res & 1 } else { bit(res, bits - 1) };
            (res, cf)
        }
        Rotate::Rcl | Rotate::Rcr => {
            let eff = masked % (bits + 1);
            if eff == 0 {
                return None;
            }
            let mut v = a;
            let mut carry = u64::from(cf_in);
            for _ in 0..eff {
                if kind == Rotate::Rcl {
                    let nc = bit(v, bits - 1);
                    v = ((v << 1) | carry) & m;
                    carry = nc;
                } else {
                    let nc = v & 1;
                    v = (v >> 1) | (carry << (bits - 1));
                    carry = nc;
                }
            }
            (v, carry)
        }
    };
    // OF defined only for a 1-bit rotate. Its deterministic multi-bit value (the
    // same formula) is always carried in `val` for the detonation mode; it stays
    // in `undef` for multi-bit so the default fail-closed path is unchanged.
    let of = match kind {
        Rotate::Rol | Rotate::Rcl => bit(res, bits - 1) ^ cf,
        Rotate::Ror | Rotate::Rcr => bit(res, bits - 1) ^ bit(res, bits - 2),
    };
    let mut def = CF;
    let val = pick(cf != 0, CF) | pick(of != 0, OF);
    // OF is defined only for a 1-bit rotate. For a multi-bit rotate REAL SILICON
    // LEAVES OF UNCHANGED (verified by native probe) — the Intel SDM calls it
    // "undefined", but hardware retains it, and VMProtect folds it as an
    // anti-emulation check. So for count>1 we touch neither def nor undef: OF keeps
    // its prior value. (SF/ZF/AF/PF are never affected by a rotate.)
    let mut undef = 0;
    if masked == 1 {
        def |= OF;
    } else if std::env::var_os("VMPX_OLDROL").is_some() {
        undef |= OF; // old (silicon-wrong) multi-bit OF marking, for A/B testing
    }
    Some((res, Flags { def, val, undef }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_carry_overflow() {
        let (r, f) = arith(Alu::Add, 0xff, 1, 1);
        assert_eq!(r, 0);
        assert_eq!(f.val, CF | ZF | PF | AF);
        let (r, f) = arith(Alu::Add, 0x7f, 1, 1);
        assert_eq!(r, 0x80);
        assert_eq!(f.val & (OF | SF | CF), OF | SF);
    }

    #[test]
    fn sub_borrow() {
        let (r, f) = arith(Alu::Sub, 0, 1, 8);
        assert_eq!(r, u64::MAX);
        assert_eq!(f.val & (CF | SF | ZF | OF), CF | SF);
        let (_, f) = arith(Alu::Sub, 0x8000_0000, 1, 4);
        assert_eq!(f.val & OF, OF);
    }

    #[test]
    fn shifts() {
        let (r, f) = shift(Shift::Shl, 0x8000_0001, 1, 4).unwrap();
        assert_eq!(r, 2);
        assert_eq!(f.val & (CF | OF), CF | OF);
        assert!(shift(Shift::Shl, 1, 32, 4).is_none());
        let (r, f) = shift(Shift::Sar, 0x80, 1, 1).unwrap();
        assert_eq!(r, 0xc0);
        assert_eq!(f.undef, AF);
        let (_, f) = shift(Shift::Shr, 5, 3, 4).unwrap();
        assert_eq!(f.undef, AF | OF);
        // Count past the operand width: result shifted fully out, CF a defined 0
        // (exact silicon behaviour), only OF/AF left undefined.
        let (r, f) = shift(Shift::Shl, 0xFF, 9, 1).unwrap();
        assert_eq!(r, 0);
        assert_eq!(f.val & CF, 0);
        assert_eq!(f.undef, AF | OF);
        let (r, f) = shift(Shift::Shr, 0xFF, 12, 1).unwrap();
        assert_eq!(r, 0);
        assert_eq!(f.undef & CF, 0, "CF defined past width");
    }

    // Audit of the exact shift/rotate forms VMProtect's mutator emits in the
    // win.xpl decryption chain. These pin the SDM-defined behaviour (count
    // masking to 5/6 bits; CF/ZF/SF/PF defined; rotates never touch SF/ZF/PF;
    // OF defined only for a 1-bit count) that the detonation relies on.
    #[test]
    fn shift_count_masking_5bit() {
        // `sar r11w,0x4Ch`: a word shift's count is masked to 5 bits (0x4C -> 12),
        // NOT to the operand width. Masked and pre-masked forms must agree.
        for a in [0x8001u64, 0x1234, 0xFFFF, 0x4000] {
            assert_eq!(shift(Shift::Sar, a, 0x4C, 2), shift(Shift::Sar, a, 12, 2));
        }
        // SAR word by 12: CF is the last bit shifted out (bit 11 of the operand);
        // SF/ZF/PF are defined from the result. 0x8801 has bit 11 set -> CF=1.
        let (r, f) = shift(Shift::Sar, 0x8801, 12, 2).unwrap();
        assert_eq!(r, 0xFFF8, "sign bits shifted in");
        assert_eq!(f.def & (CF | SF | ZF | PF), CF | SF | ZF | PF);
        assert_eq!(f.val & CF, CF, "bit 11 of 0x8801 is 1");
        assert_eq!(f.val & SF, SF, "result is negative");
        // bit 11 clear -> CF=0 (0x8001).
        let (_, f) = shift(Shift::Sar, 0x8001, 12, 2).unwrap();
        assert_eq!(f.val & CF, 0, "bit 11 of 0x8001 is 0");
    }

    #[test]
    fn shift_count_zero_is_noop() {
        // A masked count of 0 (0x20 on a dword -> 0) touches neither register
        // nor flags.
        assert!(shift(Shift::Shl, 0x1234_5678, 0x20, 4).is_none());
        assert!(shift(Shift::Shr, 0x1234_5678, 0x40, 4).is_none());
    }

    #[test]
    fn rotate_count_masking() {
        // `ror r11b,0A6h` (0xA6 & 0x1F = 6) and `ror r10w,0CCh` (0xCC & 0x1F = 12).
        for a in [0x81u64, 0x12, 0xFF, 0x3C] {
            assert_eq!(rotate(Rotate::Ror, a, 0xA6, false, 1), rotate(Rotate::Ror, a, 6, false, 1));
        }
        for a in [0x8001u64, 0x1234, 0xABCD] {
            assert_eq!(rotate(Rotate::Ror, a, 0xCC, false, 2), rotate(Rotate::Ror, a, 12, false, 2));
        }
        // Qword rotate masks to 6 bits: `rol rcx,5` and a 0x45 (& 0x3F = 5) agree.
        for a in [0x1234_5678_9abc_def0u64, 1, u64::MAX] {
            assert_eq!(rotate(Rotate::Rol, a, 5, false, 8), rotate(Rotate::Rol, a, 0x45, false, 8));
        }
    }

    #[test]
    fn rotate_never_touches_szp() {
        // SDM: ROL/ROR/RCL/RCR affect only CF (and OF for a 1-bit count); SF, ZF,
        // PF, AF are preserved. A mis-modelled rotate that cleared ZF/PF would
        // corrupt a following `seta`/`jp`/`jcc` -- the suspected divergence class.
        let cases = [
            (Rotate::Rol, 0x1234_5678u64, 5u64, 8u32),
            (Rotate::Ror, 0x81, 6, 1),
            (Rotate::Ror, 0xABCD, 12, 2),
            (Rotate::Rcl, 0xDEAD_BEEF, 7, 4),
            (Rotate::Rcr, 0xFF, 3, 1),
        ];
        for (k, a, c, bytes) in cases {
            let (_, f) = rotate(k, a, c, true, bytes).unwrap();
            assert_eq!(f.def & (SF | ZF | PF | AF), 0, "rotate must not define SF/ZF/PF/AF");
            assert_eq!(f.undef & (SF | ZF | PF | AF), 0, "rotate must not disturb SF/ZF/PF/AF");
            assert_eq!(f.def & CF, CF, "rotate always defines CF");
        }
        // 1-bit rotate defines OF; a multi-bit rotate leaves OF UNCHANGED on real
        // silicon (in neither `def` nor `undef` — see the note in `rotate`).
        let (_, f) = rotate(Rotate::Rol, 0x8000_0000, 1, false, 4).unwrap();
        assert_eq!(f.def & OF, OF);
        let (_, f) = rotate(Rotate::Rol, 0x8000_0000, 5, false, 4).unwrap();
        assert_eq!(f.def & OF, 0, "multi-bit rotate must not define OF");
        assert_eq!(f.undef & OF, 0, "multi-bit rotate retains OF, not undefined");
    }

    #[test]
    fn rotate_cf_matches_result_bit() {
        // ROL CF = LSB of result; ROR CF = MSB of result (SDM).
        for a in [0x81u64, 0x12, 0xC3, 0x7E] {
            let (r, f) = rotate(Rotate::Rol, a, 3, false, 1).unwrap();
            assert_eq!((f.val & CF != 0) as u64, r & 1, "ROL CF = result bit 0");
            let (r, f) = rotate(Rotate::Ror, a, 3, false, 1).unwrap();
            assert_eq!((f.val & CF != 0) as u64, bit(r, 7), "ROR CF = result MSB");
        }
    }

    #[test]
    fn adc_sbb_with_carry() {
        // 0xff + 0 + 1 = 0x100 -> byte 0, carry out.
        let (r, f) = adc(0xff, 0, true, 1);
        assert_eq!(r, 0);
        assert_eq!(f.val & (CF | ZF | AF), CF | ZF | AF);
        // 0 - 0 - borrow = 0xff with CF (borrow out), SF set.
        let (r, f) = sbb(0, 0, true, 1);
        assert_eq!(r, 0xff);
        assert_eq!(f.val & (CF | SF), CF | SF);
        // signed overflow: 0x7f + 0 + 1 = 0x80.
        let (_, f) = adc(0x7f, 0, true, 1);
        assert_eq!(f.val & (OF | SF), OF | SF);
    }

    #[test]
    fn mul_imul_halves_and_flags() {
        // unsigned 8-bit: 0x10 * 0x10 = 0x100 -> AL=0x00, AH=0x01, CF/OF set.
        let (lo, hi, f) = mul(0x10, 0x10, 1);
        assert_eq!((lo, hi), (0, 1));
        assert_eq!(f.val & (CF | OF), CF | OF);
        assert_eq!(f.undef, SF | ZF | AF | PF);
        // unsigned fits: 3 * 4 = 12, no carry.
        let (lo, hi, f) = mul(3, 4, 4);
        assert_eq!((lo, hi), (12, 0));
        assert_eq!(f.val & (CF | OF), 0);
        // signed 1-op: (-1) * (-1) = 1, fits -> no CF/OF.
        let (lo, hi, f) = imul1(0xff, 0xff, 1);
        assert_eq!((lo, hi), (1, 0));
        assert_eq!(f.val & (CF | OF), 0);
        // signed 2-op overflow: 0x40 * 4 = 0x100 doesn't fit signed byte.
        let (r, f) = imul_n(0x40, 4, 1);
        assert_eq!(r, 0);
        assert_eq!(f.val & (CF | OF), CF | OF);
    }

    #[test]
    fn divmod_quotient_remainder_and_de() {
        // 0x0101 / 2 = 0x80 r1 (byte: AX=0x0101).
        assert_eq!(divmod(0x01, 0x01, 2, 1, false), Some((0x80, 1)));
        // 100 / 7 = 14 r2, 32-bit.
        assert_eq!(divmod(0, 100, 7, 4, false), Some((14, 2)));
        // divide by zero -> None (#DE), never a trap.
        assert_eq!(divmod(0, 5, 0, 4, false), None);
        // quotient overflow: 0x1_0000 / 1 doesn't fit a 16-bit quotient -> None.
        assert_eq!(divmod(1, 0, 1, 2, false), None);
        // signed: -14 / 4 = -3 r -2 (trunc toward zero).
        let (q, r) = divmod(0xffff_ffff, 0xffff_fff2, 4, 4, true).unwrap();
        assert_eq!((q as i32, r as i32), (-3, -2));
        // signed overflow: i32::MIN / -1 -> None.
        assert_eq!(divmod(0xffff_ffff, 0x8000_0000, 0xffff_ffff, 4, true), None);
    }

    #[test]
    fn rotate_rol_ror_rcl_rcr() {
        // rol byte 0x80 by 1 -> 0x01, CF=1, OF = msb^cf = 0^1 = 1.
        let (r, f) = rotate(Rotate::Rol, 0x80, 1, false, 1).unwrap();
        assert_eq!(r, 1);
        assert_eq!(f.val & (CF | OF), CF | OF);
        // ror byte 0x01 by 1 -> 0x80, CF=1.
        let (r, f) = rotate(Rotate::Ror, 0x01, 1, false, 1).unwrap();
        assert_eq!(r, 0x80);
        assert_eq!(f.val & CF, CF);
        // rcl byte 0x80 by 1 with CF=0 -> 0x00, carry out = 1.
        let (r, f) = rotate(Rotate::Rcl, 0x80, 1, false, 1).unwrap();
        assert_eq!(r, 0);
        assert_eq!(f.val & CF, CF);
        // rcr byte 0x01 by 1 with CF=1 -> 0x80 (carry rotates into msb), CF=1.
        let (r, f) = rotate(Rotate::Rcr, 0x01, 1, true, 1).unwrap();
        assert_eq!(r, 0x80);
        assert_eq!(f.val & CF, CF);
        // zero masked count is a no-op; multi-bit rotate leaves OF unchanged.
        assert!(rotate(Rotate::Rol, 0x12, 0, false, 1).is_none());
        let (_, f) = rotate(Rotate::Rol, 0x12, 3, false, 1).unwrap();
        assert_eq!(f.undef, 0, "multi-bit rotate retains OF, not undefined");
    }

    // The detonation mode reads a producer's deterministic value for an
    // undefined bit out of `Flags.val`; the default path masks it out via `def`.
    // These assert the value is present in `val` AND the bit stays in `undef`
    // (so the default fail-closed behaviour is preserved — the apply() in emu.rs
    // is what gates on the mode).
    #[test]
    fn deterministic_undef_carried_in_val() {
        // Multi-bit SHL: OF still undefined, but val carries the 1-bit-formula
        // value. 0x4000_0000 << 2 -> msb(res)=0, cf(bit 30 of a)=1 => OF=1.
        let (_, f) = shift(Shift::Shl, 0x4000_0000, 2, 4).unwrap();
        assert_eq!(f.undef & OF, OF, "OF still undefined by default");
        assert_eq!(f.val & OF, OF, "deterministic OF carried in val");
        // Multi-bit SHR: OF deterministic = msb of original operand.
        let (_, f) = shift(Shift::Shr, 0x8000_0000, 3, 4).unwrap();
        assert_eq!(f.undef & OF, OF);
        assert_eq!(f.val & OF, OF, "SHR OF = original msb");
        // mul: SF/ZF/PF/AF undefined, but val carries szp of the low half.
        // 0x10*0x10 = 0x100 -> lo byte 0 => ZF set, PF set (parity of 0).
        let (lo, _, f) = mul(0x10, 0x10, 1);
        assert_eq!(lo, 0);
        assert_eq!(f.undef, SF | ZF | AF | PF);
        assert_eq!(f.val & (ZF | PF), ZF | PF, "mul szp(lo) carried in val");
        assert_eq!(f.val & AF, 0, "mul AF deterministic = 0");
        // A multi-bit rotate retains OF on real silicon, so it is NOT marked
        // undefined (the deterministic-undef mechanism above applies to shifts/mul).
        let (_, f) = rotate(Rotate::Rol, 0x80, 3, false, 1).unwrap();
        assert_eq!(f.undef, 0);
    }

    /// The straightforward (pre-optimization) `arith`, as the oracle.
    fn arith_ref(op: Alu, a: u64, b: u64, bytes: u32) -> (u64, Flags) {
        let m = mask(bytes);
        let bits = bytes * 8;
        let (a, b) = (a & m, b & m);
        let szp_ref = |res: u64| {
            let mut f = 0;
            if res == 0 {
                f |= ZF;
            }
            if (res >> (bits - 1)) & 1 != 0 {
                f |= SF;
            }
            if (res & 0xff).count_ones().is_multiple_of(2) {
                f |= PF;
            }
            f
        };
        let pk = |c: bool, f: u64| if c { f } else { 0 };
        let (res, extra) = match op {
            Alu::Add => {
                let r = a.wrapping_add(b) & m;
                (r, pk(r < a, CF) | pk(((a ^ r) & (b ^ r)) >> (bits - 1) & 1 != 0, OF) | pk((a ^ b ^ r) & 0x10 != 0, AF))
            }
            Alu::Sub => {
                let r = a.wrapping_sub(b) & m;
                (r, pk(a < b, CF) | pk(((a ^ b) & (a ^ r)) >> (bits - 1) & 1 != 0, OF) | pk((a ^ b ^ r) & 0x10 != 0, AF))
            }
            _ => {
                let r = match op {
                    Alu::And => a & b,
                    Alu::Or => a | b,
                    _ => a ^ b,
                };
                return (r, Flags { def: CF | OF | SF | ZF | PF, val: szp_ref(r), undef: AF });
            }
        };
        (res, Flags { def: ALL, val: szp_ref(res) | extra, undef: 0 })
    }

    #[test]
    fn arith_matches_reference() {
        let mut x = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let edge = [0u64, 1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, u64::MAX, 1 << 63];
        for op in [Alu::Add, Alu::Sub, Alu::And, Alu::Or, Alu::Xor] {
            for bytes in [1u32, 2, 4, 8] {
                for i in 0..20_000 {
                    let (a, b) = if i < 144 { (edge[i % 12], edge[i / 12]) } else { (next(), next()) };
                    assert_eq!(arith(op, a, b, bytes), arith_ref(op, a, b, bytes), "{op:?} {a:#x} {b:#x} {bytes}");
                }
            }
        }
    }

    #[test]
    fn adc_sbb_match_reference() {
        let mut x = 0x0fed_cba9_8765_4321u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let edge = [0u64, 1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000, u64::MAX, 1 << 63];
        for bytes in [1u32, 2, 4, 8] {
            let bits = bytes * 8;
            let m = mask(bytes);
            for i in 0..20_000 {
                let (a, b) = if i < 144 { (edge[i % 12], edge[i / 12]) } else { (next(), next()) };
                for c in [false, true] {
                    let (am, bm) = (a & m, b & m);
                    let full = u128::from(am) + u128::from(bm) + u128::from(c);
                    let r = (full as u64) & m;
                    let exp_cf = (full >> bits) & 1 != 0;
                    let (rr, f) = adc(a, b, c, bytes);
                    assert_eq!(rr, r, "adc r {a:#x} {b:#x} {c} {bytes}");
                    assert_eq!(f.val & CF != 0, exp_cf, "adc cf {a:#x} {b:#x} {c} {bytes}");
                    assert_eq!(f.val & OF != 0, (((am ^ r) & (bm ^ r)) >> (bits - 1)) & 1 != 0);
                    assert_eq!(f.val & AF != 0, (am ^ bm ^ r) & 0x10 != 0);
                    assert_eq!((f.def, f.undef), (ALL, 0));
                    let rhs = u128::from(bm) + u128::from(c);
                    let r = (u128::from(am).wrapping_sub(rhs) as u64) & m;
                    let (rr, f) = sbb(a, b, c, bytes);
                    assert_eq!(rr, r, "sbb r {a:#x} {b:#x} {c} {bytes}");
                    assert_eq!(f.val & CF != 0, u128::from(am) < rhs, "sbb cf {a:#x} {b:#x} {c} {bytes}");
                    assert_eq!(f.val & OF != 0, (((am ^ bm) & (am ^ r)) >> (bits - 1)) & 1 != 0);
                    assert_eq!(f.val & AF != 0, (am ^ bm ^ r) & 0x10 != 0);
                    let szp_exp = (if r == 0 { ZF } else { 0 })
                        | (if (r >> (bits - 1)) & 1 != 0 { SF } else { 0 })
                        | (if (r & 0xff).count_ones().is_multiple_of(2) { PF } else { 0 });
                    assert_eq!(f.val & (ZF | SF | PF), szp_exp);
                }
            }
        }
    }
}
