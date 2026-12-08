//! Evaluates the rendered C text with real C semantics (integer promotion,
//! usual arithmetic conversions, shift/overflow UB detection) so the renderer is
//! checked against the IR it printed from, independent of the printer's own
//! precedence and cast decisions.

use std::collections::HashMap;

use crate::exec::mem_read;

#[derive(Clone, Copy, Debug)]
struct V {
    val: i128,
    bits: u32,
    signed: bool,
}

fn wrap(val: i128, bits: u32, signed: bool) -> V {
    let m = 1_i128 << bits;
    let mut r = val.rem_euclid(m);
    if signed && r >= m / 2 {
        r -= m;
    }
    V {
        val: r,
        bits,
        signed,
    }
}

fn promote(x: V) -> V {
    if x.bits < 32 {
        V {
            val: x.val,
            bits: 32,
            signed: true,
        }
    } else {
        x
    }
}

fn common(a: V, b: V) -> (u32, bool) {
    let (a, b) = (promote(a), promote(b));
    let bits = a.bits.max(b.bits);
    let signed = match (a.bits == bits, b.bits == bits) {
        (true, true) => a.signed && b.signed,
        (true, false) => a.signed,
        (false, _) => b.signed,
    };
    (bits, signed)
}

struct P<'a> {
    toks: Vec<String>,
    pos: usize,
    vars: &'a HashMap<String, (u64, u32)>,
}

fn tokenize(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_alphanumeric() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(c[st..i].iter().collect());
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            if ["<<", ">>", "<=", ">=", "==", "!="].contains(&two.as_str()) {
                out.push(two);
                i += 2;
            } else {
                out.push(ch.to_string());
                i += 1;
            }
        }
    }
    out
}

/// Evaluate an x86 status-flag intrinsic call in rendered C to its 0/1 result,
/// so the text-checker can verify functions whose output merges a flag bit
/// (`(acc & ~0xff) | (u64)zf(x)`). Mirrors `vmpx_vm`'s `evaluate_x86_status_flag`
/// and `native_expr::eval_intrinsic`. The operand width is the first argument's
/// declared width. `None` for any non-flag callee.
fn flag_eval(name: &str, args: &[V]) -> Option<i128> {
    let base = match name.rsplit_once('_') {
        Some((h, t)) if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => name,
    };
    let wb = args.first()?.bits.min(64);
    let mask: u64 = if wb >= 64 { u64::MAX } else { (1u64 << wb) - 1 };
    let u = |v: &V| (v.val as u64) & mask;
    let sgn = |v: u64| i128::from(((v & mask) >> (wb - 1)) & 1);
    let b2 = |b: bool| i128::from(b);
    match (base, args) {
        ("zf", [a]) => Some(b2(u(a) == 0)),
        ("sf", [a]) => Some(sgn(u(a))),
        ("pf", [a]) => Some(b2((u(a) & 0xFF).count_ones() % 2 == 0)),
        ("cf_sub", [a, b]) => Some(b2(u(a) < u(b))),
        ("of_sub", [a, b]) => {
            let (x, y) = (u(a), u(b));
            let r = x.wrapping_sub(y) & mask;
            Some(sgn((x ^ y) & (x ^ r)))
        }
        ("af_sub", [a, b]) => {
            let r = u(a).wrapping_sub(u(b)) & mask;
            Some(i128::from(((u(a) ^ u(b) ^ r) >> 4) & 1))
        }
        ("cf_add", [a, b]) => {
            let s = u128::from(u(a)) + u128::from(u(b));
            Some(b2((s >> wb) & 1 == 1))
        }
        ("of_add", [a, b]) => {
            let (x, y) = (u(a), u(b));
            let r = x.wrapping_add(y) & mask;
            Some(sgn((x ^ r) & (y ^ r)))
        }
        ("af_add", [a, b]) => {
            let r = u(a).wrapping_add(u(b)) & mask;
            Some(i128::from(((u(a) ^ u(b) ^ r) >> 4) & 1))
        }
        ("cf_sbb", [a, b, c]) => {
            let s = u128::from(u(b)) + u128::from(u(c) & 1);
            Some(b2(u128::from(u(a)) < s))
        }
        ("of_sbb", [a, b, c]) => {
            let (x, y) = (u(a), u(b));
            let r = x.wrapping_sub(y).wrapping_sub(u(c) & 1) & mask;
            Some(sgn((x ^ y) & (x ^ r)))
        }
        ("af_sbb", [a, b, c]) => {
            let r = u(a).wrapping_sub(u(b)).wrapping_sub(u(c) & 1) & mask;
            Some(i128::from(((u(a) ^ u(b) ^ r) >> 4) & 1))
        }
        ("cf_adc", [a, b, c]) => {
            let s = u128::from(u(a)) + u128::from(u(b)) + u128::from(u(c) & 1);
            Some(b2((s >> wb) & 1 == 1))
        }
        ("of_adc", [a, b, c]) => {
            let (x, y) = (u(a), u(b));
            let r = x.wrapping_add(y).wrapping_add(u(c) & 1) & mask;
            Some(sgn((x ^ r) & (y ^ r)))
        }
        ("af_adc", [a, b, c]) => {
            let r = u(a).wrapping_add(u(b)).wrapping_add(u(c) & 1) & mask;
            Some(i128::from(((u(a) ^ u(b) ^ r) >> 4) & 1))
        }
        _ => None,
    }
}

fn ty_of(t: &str) -> Option<(u32, bool)> {
    Some(match t {
        "u8" => (8, false),
        "u16" => (16, false),
        "u32" => (32, false),
        "u64" => (64, false),
        "i8" => (8, true),
        "i16" => (16, true),
        "i32" => (32, true),
        "i64" => (64, true),
        _ => return None,
    })
}

impl P<'_> {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Option<String> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }
    fn eat(&mut self, s: &str) -> Result<(), String> {
        match self.next() {
            Some(t) if t == s => Ok(()),
            other => Err(format!("expected `{s}`, found {other:?}")),
        }
    }

    /// Full expression: a binary expression optionally followed by `? a : b`.
    /// The conditional operator binds looser than every binary operator and is
    /// right-associative, matching C; the condition is truthy iff nonzero.
    fn ternary(&mut self) -> Result<V, String> {
        let c = self.binary(1)?;
        if self.peek() == Some("?") {
            self.pos += 1;
            let a = self.ternary()?;
            self.eat(":")?;
            let b = self.ternary()?;
            return Ok(if c.val != 0 { a } else { b });
        }
        Ok(c)
    }

    fn binary(&mut self, min: u8) -> Result<V, String> {
        let mut l = self.unary()?;
        loop {
            let Some(op) = self.peek().map(str::to_owned) else {
                break;
            };
            let prec = match op.as_str() {
                "|" => 1,
                "^" => 2,
                "&" => 3,
                "==" | "!=" => 4,
                "<" | "<=" | ">" | ">=" => 5,
                "<<" | ">>" => 6,
                "+" | "-" => 7,
                "*" => 8,
                _ => break,
            };
            if prec < min {
                break;
            }
            self.pos += 1;
            let r = self.binary(prec + 1)?;
            l = apply(&op, l, r)?;
        }
        Ok(l)
    }

    fn unary(&mut self) -> Result<V, String> {
        let t = self.next().ok_or("unexpected end")?;
        match t.as_str() {
            "~" => {
                let x = promote(self.unary()?);
                Ok(wrap(!x.val, x.bits, x.signed))
            }
            "-" => {
                let x = promote(self.unary()?);
                let r = wrap(-x.val, x.bits, x.signed);
                if x.signed && -x.val != r.val {
                    return Err("signed overflow in negation".into());
                }
                Ok(r)
            }
            "*" => {
                self.eat("(")?;
                let ty = self.next().ok_or("type")?;
                self.eat("*")?;
                self.eat(")")?;
                let (bits, _) = ty_of(&ty).ok_or("deref type")?;
                let a = self.unary()?;
                Ok(wrap(
                    i128::from(mem_read(a.val.rem_euclid(1 << 64) as u64, bw(bits))),
                    bits,
                    false,
                ))
            }
            "(" => {
                // cast or parenthesized expression
                if let Some(ty) = self.peek().and_then(ty_of) {
                    if self.toks.get(self.pos + 1).map(String::as_str) == Some(")") {
                        self.pos += 2;
                        let x = self.unary()?;
                        return Ok(wrap(x.val, ty.0, ty.1));
                    }
                }
                let v = self.ternary()?;
                self.eat(")")?;
                Ok(v)
            }
            _ => {
                if t.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                    return number(&t);
                }
                if self.peek() == Some("(") {
                    // Generic call: parse comma-separated argument expressions,
                    // then dispatch on the callee name.
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.peek() == Some(",") {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    self.eat(")")?;
                    // rolN / rorN
                    if (t.starts_with("rol") || t.starts_with("ror"))
                        && t.len() > 3
                        && t[3..].bytes().all(|b| b.is_ascii_digit())
                        && args.len() == 2
                    {
                        let bits: u32 = t[3..].parse().unwrap();
                        let kind = &t[..3];
                        let x = wrap(args[0].val, bits, false).val as u128;
                        let c = (args[1].val.rem_euclid(i128::from(bits))) as u32;
                        let m = (1_u128 << bits) - 1;
                        let r = if c == 0 {
                            x
                        } else if kind == "rol" {
                            ((x << c) | (x >> (bits - c))) & m
                        } else {
                            ((x >> c) | (x << (bits - c))) & m
                        };
                        return Ok(wrap(r as i128, bits, false));
                    }
                    // x86 status-flag intrinsic -> 0/1 (byte-valued).
                    if let Some(r) = flag_eval(&t, &args) {
                        return Ok(wrap(r, 8, false));
                    }
                    return Err(format!("unsupported call `{t}`"));
                }
                let (v, bits) = self
                    .vars
                    .get(&t)
                    .copied()
                    .ok_or_else(|| format!("unknown identifier `{t}`"))?;
                Ok(wrap(i128::from(v), bits, false))
            }
        }
    }
}

fn bw(bits: u32) -> vmpx_vm::BitWidth {
    vmpx_vm::BitWidth::from_bits(bits).expect("width")
}

fn number(t: &str) -> Result<V, String> {
    let (body, suffix) = {
        let lower = t.to_ascii_lowercase();
        let s = lower.trim_end_matches(['u', 'l']).len();
        (t[..s].to_owned(), t[s..].to_ascii_lowercase())
    };
    let (val, hex) = if let Some(h) = body.strip_prefix("0x") {
        (
            i128::from_str_radix(h, 16).map_err(|e| e.to_string())?,
            true,
        )
    } else {
        (body.parse::<i128>().map_err(|e| e.to_string())?, false)
    };
    let unsigned = suffix.contains('u');
    let long = suffix.contains('l');
    // C literal typing: int, unsigned int (hex or u), long long, unsigned long long
    let candidates: &[(u32, bool)] = &[(32, true), (32, false), (64, true), (64, false)];
    for &(bits, signed) in candidates {
        if long && bits < 64 {
            continue;
        }
        if unsigned && signed {
            continue;
        }
        if !hex && !unsigned && !signed {
            continue; // decimal without u never becomes unsigned
        }
        let max = if signed {
            (1_i128 << (bits - 1)) - 1
        } else {
            (1_i128 << bits) - 1
        };
        if val <= max {
            return Ok(V { val, bits, signed });
        }
    }
    Err(format!("literal `{t}` does not fit"))
}

fn apply(op: &str, a: V, b: V) -> Result<V, String> {
    match op {
        "<<" | ">>" => {
            let l = promote(a);
            let c = promote(b).val;
            if c < 0 || c >= i128::from(l.bits) {
                return Err(format!(
                    "shift count {c} out of range for {}-bit type (UB)",
                    l.bits
                ));
            }
            let r = if op == "<<" {
                if l.signed && (l.val < 0 || (l.val << c) >= (1_i128 << (l.bits - 1))) {
                    return Err("signed left shift overflow (UB)".into());
                }
                l.val << c
            } else {
                l.val >> c
            };
            Ok(wrap(r, l.bits, l.signed))
        }
        "==" | "!=" | "<" | "<=" | ">" | ">=" => {
            let (bits, signed) = common(a, b);
            let (x, y) = (wrap(a.val, bits, signed).val, wrap(b.val, bits, signed).val);
            let r = match op {
                "==" => x == y,
                "!=" => x != y,
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                _ => x >= y,
            };
            Ok(V {
                val: i128::from(r),
                bits: 32,
                signed: true,
            })
        }
        _ => {
            let (bits, signed) = common(a, b);
            let (x, y) = (wrap(a.val, bits, signed).val, wrap(b.val, bits, signed).val);
            let raw = match op {
                "+" => x + y,
                "-" => x - y,
                "*" => x * y,
                "&" => x & y,
                "|" => x | y,
                "^" => x ^ y,
                _ => return Err(format!("unsupported operator {op}")),
            };
            let r = wrap(raw, bits, signed);
            if signed && matches!(op, "+" | "-" | "*") && raw != r.val {
                return Err("signed overflow (UB)".into());
            }
            Ok(r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(t: &str, vars: &[(&str, u64, u32)]) -> Result<u64, String> {
        let m = vars
            .iter()
            .map(|(n, v, b)| ((*n).to_owned(), (*v, *b)))
            .collect();
        eval(t, &m)
    }

    #[test]
    fn c_precedence_and_promotion() {
        // `a >> n & 63` parses as `(a >> n) & 63`, not `a >> (n & 63)`
        assert_eq!(ev("a >> 1 & 63", &[("a", 0x1ff, 64)]).unwrap(), 0xff & 63);
        // u16 + u16 promotes to int; the cast truncates
        assert_eq!(
            ev("(u16)(a + b)", &[("a", 0xffff, 16), ("b", 2, 16)]).unwrap(),
            1
        );
        // shifting by >= width is flagged as UB
        assert!(ev("a << 32", &[("a", 1, 32)]).is_err());
        // signed overflow via promoted multiply is flagged
        assert!(ev("a * b", &[("a", 0xffff, 16), ("b", 0xffff, 16)]).is_err());
        assert_eq!(
            ev("rol32(a, 8)", &[("a", 0x1234_5678, 32)]).unwrap(),
            0x3456_7812
        );
    }

    #[test]
    fn ternary_conditional_operator() {
        // basic select, both arms
        assert_eq!(ev("a ? b : c", &[("a", 1, 32), ("b", 7, 32), ("c", 9, 32)]).unwrap(), 7);
        assert_eq!(ev("a ? b : c", &[("a", 0, 32), ("b", 7, 32), ("c", 9, 32)]).unwrap(), 9);
        // condition is a full comparison; binds looser than the comparison
        assert_eq!(
            ev("(i32)a >= (i32)b ? a : b", &[("a", 5, 32), ("b", 3, 32)]).unwrap(),
            5
        );
        assert_eq!(
            ev("(i32)a >= (i32)b ? a : b", &[("a", 0xffff_fffb, 32), ("b", 3, 32)]).unwrap(),
            3
        );
        // right-associative / nested, and parenthesized as an operand
        assert_eq!(
            ev("1 + (a ? b : c)", &[("a", 0, 32), ("b", 7, 32), ("c", 9, 32)]).unwrap(),
            10
        );
        assert_eq!(ev("a ? b : d ? e : f",
            &[("a",0,8),("b",1,8),("d",1,8),("e",2,8),("f",3,8)]).unwrap(), 2);
    }

    #[test]
    fn flag_intrinsic_calls_evaluate() {
        // zf(x) == (x == 0); the partial-register merge idiom must now parse+eval.
        assert_eq!(ev("zf(a)", &[("a", 0, 32)]).unwrap(), 1);
        assert_eq!(ev("zf(a)", &[("a", 5, 32)]).unwrap(), 0);
        // (acc & ~0xff) | (u64)zf(x)  -- the exact shape that failed on vmpx.
        assert_eq!(
            ev("(acc & 0xffffffffffffff00ULL) | (u64)zf(a)",
               &[("acc", 0x1234_5600, 64), ("a", 0, 32)]).unwrap(),
            0x1234_5601
        );
        // signed-compare flags: of_sub/sf over 32-bit operands
        assert_eq!(ev("cf_sub(a, b)", &[("a", 3, 32), ("b", 7, 32)]).unwrap(), 1);
        assert_eq!(ev("of_sub(a, b)", &[("a", 0x8000_0000, 32), ("b", 1, 32)]).unwrap(), 1);
    }

    #[test]
    fn mba_nested_xor_folds() {
        use vmpx_vm::{BinaryOp as B, BitWidth, Expr, UnaryOp};
        let r = |n: &str| Expr::register(BitWidth::W32, n);
        let bin = |op, a: Expr, b: Expr| Expr::binary(op, a, b).unwrap();
        let not = |a: Expr| Expr::unary(UnaryOp::Not, a);
        let p = bin(
            B::Xor,
            bin(B::Xor, r("a"), r("b")),
            bin(B::And, r("c"), r("d")),
        );
        let k = r("k");
        let e = bin(
            B::Or,
            not(bin(B::Or, p.clone(), not(k.clone()))),
            not(bin(B::Or, not(p.clone()), k.clone())),
        );
        let f = crate::xu::mba_fold(&e);
        // `p ^ k`, in either operand order: XOR is commutative and `mba_fold`
        // promises no order, because it rebuilds from the cheapest circuit a
        // table search found and that search has an atom order of its own.
        let want = bin(B::Xor, p.clone(), k.clone());
        let commuted = bin(B::Xor, k, p);
        assert!(f == want || f == commuted, "{f:?}");
    }

    #[test]
    fn mba_xor_folds() {
        use vmpx_vm::{BinaryOp, BitWidth, Expr, UnaryOp};
        let a = Expr::register(BitWidth::W32, "a");
        let b = Expr::register(BitWidth::W32, "b");
        let nand = Expr::unary(
            UnaryOp::Not,
            Expr::binary(BinaryOp::And, a.clone(), b.clone()).unwrap(),
        );
        let or = Expr::unary(
            UnaryOp::Not,
            Expr::binary(
                BinaryOp::And,
                Expr::unary(UnaryOp::Not, a.clone()),
                Expr::unary(UnaryOp::Not, b.clone()),
            )
            .unwrap(),
        );
        let xor = Expr::binary(BinaryOp::And, or, nand).unwrap();
        let folded = crate::xu::mba_fold(&xor);
        assert_eq!(folded, Expr::binary(BinaryOp::Xor, a, b).unwrap());
    }
}

/// Evaluates `text` as a C expression; variables are `(value, declared bits)`
/// (all declared unsigned). Returns the value truncated to its own type.
pub fn eval(text: &str, vars: &HashMap<String, (u64, u32)>) -> Result<u64, String> {
    let mut p = P {
        toks: tokenize(text),
        pos: 0,
        vars,
    };
    let v = p.ternary()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing tokens after position {}", p.pos));
    }
    Ok(wrap(v.val, v.bits, false).val as u64)
}
