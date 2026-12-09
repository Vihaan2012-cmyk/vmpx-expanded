//! Live resolution environment: the symbol table, an [`AddrEnv`] backed by a
//! real target, runtime-token resolution (`time.utc_year`, ...), and value
//! lowering that needs the target (expressions, `ptr`, `copy`).

use std::collections::HashMap;

use vmpx_instrument_config::addr::AddrEnv;
use vmpx_instrument_config::value::{Scalar, StaticValue, ValueSpec, ValueType};
use vmpx_instrument_config::{AddrExpr, Config};
use vmpx_instrument_rt::MemoryAccess;

use crate::EngineError;

/// Named constants and resolved references used in address expressions.
#[derive(Debug, Clone, Default)]
pub struct Symbols {
    map: HashMap<String, u64>,
}

impl Symbols {
    /// Seed from a config's `symbols:` map.
    #[must_use]
    pub fn from_config(cfg: &Config) -> Self {
        let mut map = HashMap::new();
        for (k, v) in &cfg.symbols {
            if let Some(i) = v.as_int() {
                map.insert(k.clone(), i as u64);
            }
        }
        Symbols { map }
    }

    pub fn set(&mut self, name: impl Into<String>, value: u64) {
        self.map.insert(name.into(), value);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<u64> {
        self.map.get(name).copied()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Dynamic runtime values (e.g. a native-callback result) available to value
/// resolution as `token` references.
#[derive(Debug, Clone, Default)]
pub struct TokenBag {
    map: HashMap<String, Vec<u8>>,
}

impl TokenBag {
    pub fn set(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.map.insert(name.into(), bytes);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.map.get(name).map(Vec::as_slice)
    }
}

/// An [`AddrEnv`] over a live (or test) target.
pub struct LiveEnv<'a> {
    pub mem: &'a dyn MemoryAccess,
    pub module_base: Option<u64>,
    pub symbols: &'a Symbols,
}

impl AddrEnv for LiveEnv<'_> {
    fn module_base(&self) -> Option<u64> {
        self.module_base
    }
    fn symbol(&self, name: &str) -> Option<u64> {
        self.symbols.get(name)
    }
    fn read_u64(&self, addr: u64) -> Option<u64> {
        self.mem.read_u64(addr)
    }
}

/// Resolve an address expression against a live target.
///
/// # Errors
/// [`EngineError::Addr`] on parse/resolution failure.
pub fn resolve_addr(
    expr: &str,
    mem: &dyn MemoryAccess,
    module_base: Option<u64>,
    symbols: &Symbols,
) -> Result<u64, EngineError> {
    let env = LiveEnv {
        mem,
        module_base,
        symbols,
    };
    Ok(AddrExpr::eval(expr, &env)?)
}

/// Current UTC broken-down time, computed from the system clock without a
/// calendar dependency. Returns `(year, day_of_year)` (day-of-year is 0-based,
/// matching `tm_yday`).
#[must_use]
pub fn utc_year_yday() -> (u32, u32) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = secs / 86_400;
    // Civil-from-days (Howard Hinnant's algorithm), epoch 1970-01-01.
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let full_year = if m <= 2 { year + 1 } else { year };

    // Day-of-year: days since Jan 1 of full_year.
    let jan1 = days_from_civil(full_year, 1, 1);
    let yday = (days as i64 - jan1).max(0) as u32;
    (full_year as u32, yday)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Lower a [`ValueSpec`] to concrete bytes against a live target.
///
/// Handles static literals, address/pointer expressions, runtime tokens
/// (`time.*`, and anything in `tokens`), and `copy` from a source address.
///
/// # Errors
/// [`EngineError`] on an unresolvable expression/token.
pub fn resolve_value(
    spec: &ValueSpec,
    mem: &dyn MemoryAccess,
    module_base: Option<u64>,
    symbols: &Symbols,
    tokens: &TokenBag,
) -> Result<Vec<u8>, EngineError> {
    match spec.lower_static() {
        StaticValue::Bytes(b) => Ok(b),
        StaticValue::Copy { source, length } => {
            let addr = resolve_addr(&source, mem, module_base, symbols)?;
            mem.read(addr, length).map_err(EngineError::Rt)
        }
        StaticValue::Deferred(s) => resolve_deferred(&s, spec.ty, mem, module_base, symbols, tokens),
    }
}

fn width_bytes(ty: ValueType) -> usize {
    ty.fixed_width().unwrap_or(8)
}

fn resolve_deferred(
    s: &str,
    ty: ValueType,
    mem: &dyn MemoryAccess,
    module_base: Option<u64>,
    symbols: &Symbols,
    tokens: &TokenBag,
) -> Result<Vec<u8>, EngineError> {
    // Runtime time tokens.
    if s == "time.utc_year" {
        let (y, _) = utc_year_yday();
        return Ok(y.to_le_bytes().to_vec());
    }
    if s == "time.utc_yday" {
        let (_, d) = utc_year_yday();
        return Ok(d.to_le_bytes().to_vec());
    }
    // Any pre-populated token (e.g. callback.result).
    if let Some(bytes) = tokens.get(s) {
        return Ok(bytes.to_vec());
    }
    // Otherwise an address/pointer expression: the resolved address is the value.
    let addr = resolve_addr(s, mem, module_base, symbols)?;
    let width = width_bytes(ty);
    Ok(addr.to_le_bytes()[..width.min(8)].to_vec())
}

/// Interpret a [`Scalar`] as `u64` (for config-provided constants).
#[must_use]
pub fn scalar_u64(s: &Scalar) -> Option<u64> {
    s.as_int().map(|v| v as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeMem {
        cells: HashMap<u64, Vec<u8>>,
    }
    impl MemoryAccess for FakeMem {
        fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, vmpx_instrument_rt::RtError> {
            let mut out = vec![0u8; len];
            if let Some(src) = self.cells.get(&addr) {
                let n = src.len().min(len);
                out[..n].copy_from_slice(&src[..n]);
            }
            Ok(out)
        }
        fn write(&self, _a: u64, _d: &[u8]) -> Result<(), vmpx_instrument_rt::RtError> {
            Ok(())
        }
        fn protect(
            &self,
            _a: u64,
            _l: usize,
            _p: vmpx_instrument_rt::Prot,
        ) -> Result<u32, vmpx_instrument_rt::RtError> {
            Ok(0)
        }
        fn alloc(
            &self,
            _l: usize,
            _p: vmpx_instrument_rt::Prot,
        ) -> Result<u64, vmpx_instrument_rt::RtError> {
            Ok(0)
        }
    }

    fn spec(json: &str) -> ValueSpec {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn static_u8_value() {
        let mem = FakeMem { cells: HashMap::new() };
        let syms = Symbols::default();
        let tokens = TokenBag::default();
        let v = resolve_value(
            &spec(r#"{"type":"u8","data":1}"#),
            &mem,
            Some(0x40_0000),
            &syms,
            &tokens,
        )
        .unwrap();
        assert_eq!(v, vec![1]);
    }

    #[test]
    fn ptr_expression_resolves_to_address_bytes() {
        let mem = FakeMem { cells: HashMap::new() };
        let mut syms = Symbols::default();
        syms.set("VTABLE_RVA", 0x5000);
        let tokens = TokenBag::default();
        let v = resolve_value(
            &spec(r#"{"type":"ptr","value":"module + VTABLE_RVA"}"#),
            &mem,
            Some(0x40_0000),
            &syms,
            &tokens,
        )
        .unwrap();
        assert_eq!(v, 0x40_5000u64.to_le_bytes().to_vec());
    }

    #[test]
    fn copy_reads_from_source() {
        let mut cells = HashMap::new();
        cells.insert(0x9000, vec![0xAA; 64]);
        let mem = FakeMem { cells };
        let mut syms = Symbols::default();
        syms.set("CACHE", 0x9000);
        let tokens = TokenBag::default();
        let v = resolve_value(
            &spec(r#"{"type":"copy","source":"CACHE","length":64}"#),
            &mem,
            None,
            &syms,
            &tokens,
        )
        .unwrap();
        assert_eq!(v, vec![0xAA; 64]);
    }

    #[test]
    fn token_lookup() {
        let mem = FakeMem { cells: HashMap::new() };
        let syms = Symbols::default();
        let mut tokens = TokenBag::default();
        tokens.set("callback.result", vec![1, 2, 3, 4]);
        let v = resolve_value(
            &spec(r#"{"type":"bytes","value":"callback.result"}"#),
            &mem,
            None,
            &syms,
            &tokens,
        )
        .unwrap();
        assert_eq!(v, vec![1, 2, 3, 4]);
    }

    #[test]
    fn utc_year_is_plausible() {
        let (y, d) = utc_year_yday();
        assert!((2020..2100).contains(&y), "year {y}");
        assert!(d < 366, "yday {d}");
    }
}
