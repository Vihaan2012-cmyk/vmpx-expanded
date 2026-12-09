//! Address expressions: the `"module + MANAGER_RVA -> deref + VERDICT_OFS"`
//! strings used throughout the schema. Parsed into a small AST and resolved
//! against an [`AddrEnv`] that supplies the module base, named symbols, and
//! pointer reads. The parser and resolver are platform-agnostic and are unit
//! tested with a fake environment; the live environment lives in the engine.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AddrError {
    #[error("empty address expression")]
    Empty,
    #[error("unexpected token {0:?} in address expression")]
    UnexpectedToken(String),
    #[error("expected a term after '+'")]
    MissingTerm,
    #[error("unknown symbol {0:?}")]
    UnknownSymbol(String),
    #[error("unknown module{0}")]
    UnknownModule(String),
    #[error("could not read pointer at {0:#x} (deref)")]
    DerefFailed(u64),
    #[error("invalid number {0:?}")]
    BadNumber(String),
}

/// One operand in the expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// The target's primary module base.
    Module,
    /// A bare integer constant (hex `0x..` or decimal).
    Const(u64),
    /// A named offset/constant symbol (e.g. `MANAGER_RVA`), or a dotted
    /// reference (e.g. `structs.LicenseManager.verdict`, `spoof.fake_lease`).
    Symbol(String),
}

/// A resolution step after the base term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// Add a term's value to the accumulator.
    Add(Term),
    /// Replace the accumulator with the 8-byte pointer it points at.
    Deref,
}

/// A parsed address expression: a base term followed by add/deref steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddrExpr {
    pub base: Term,
    pub steps: Vec<Step>,
}

/// What the resolver needs from a live (or fake) target.
pub trait AddrEnv {
    /// Base address of the primary module (`module` term).
    fn module_base(&self) -> Option<u64>;
    /// Value of a named symbol: a constant/offset, or an absolute address for a
    /// dotted reference like `spoof.fake_lease.address`.
    fn symbol(&self, name: &str) -> Option<u64>;
    /// Read an 8-byte little-endian pointer (for `deref`).
    fn read_u64(&self, addr: u64) -> Option<u64>;
}

fn parse_number(tok: &str) -> Result<u64, AddrError> {
    let t = tok.trim();
    let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        t.parse::<u64>()
    };
    parsed.map_err(|_| AddrError::BadNumber(tok.to_owned()))
}

fn parse_term(tok: &str) -> Result<Term, AddrError> {
    if tok == "module" {
        return Ok(Term::Module);
    }
    let first = tok.chars().next().ok_or(AddrError::MissingTerm)?;
    if first.is_ascii_digit() {
        Ok(Term::Const(parse_number(tok)?))
    } else {
        Ok(Term::Symbol(tok.to_owned()))
    }
}

impl AddrExpr {
    /// Parse an address expression. Tokens are whitespace-separated; `+` joins
    /// terms and `-> deref` (or a bare `deref`) follows a pointer.
    ///
    /// # Errors
    /// Returns [`AddrError`] when the expression is empty or malformed.
    pub fn parse(expr: &str) -> Result<Self, AddrError> {
        // Normalize the arrow so it tokenizes cleanly.
        let normalized = expr.replace("->", " -> ");
        let mut tokens = normalized.split_whitespace().peekable();

        let first = tokens.next().ok_or(AddrError::Empty)?;
        let base = parse_term(first)?;
        let mut steps = Vec::new();

        while let Some(tok) = tokens.next() {
            match tok {
                "+" => {
                    let t = tokens.next().ok_or(AddrError::MissingTerm)?;
                    steps.push(Step::Add(parse_term(t)?));
                }
                "->" => {
                    // Expect `deref`.
                    let kw = tokens.next().ok_or(AddrError::MissingTerm)?;
                    if kw != "deref" {
                        return Err(AddrError::UnexpectedToken(kw.to_owned()));
                    }
                    steps.push(Step::Deref);
                }
                "deref" => steps.push(Step::Deref),
                other => return Err(AddrError::UnexpectedToken(other.to_owned())),
            }
        }
        Ok(AddrExpr { base, steps })
    }

    fn eval_term(term: &Term, env: &dyn AddrEnv) -> Result<u64, AddrError> {
        match term {
            Term::Module => env.module_base().ok_or(AddrError::UnknownModule(String::new())),
            Term::Const(c) => Ok(*c),
            Term::Symbol(s) => env.symbol(s).ok_or_else(|| AddrError::UnknownSymbol(s.clone())),
        }
    }

    /// Resolve to an absolute address against `env`.
    ///
    /// # Errors
    /// Returns [`AddrError`] for an unknown symbol/module or a failed deref.
    pub fn resolve(&self, env: &dyn AddrEnv) -> Result<u64, AddrError> {
        let mut acc = Self::eval_term(&self.base, env)?;
        for step in &self.steps {
            match step {
                Step::Add(t) => acc = acc.wrapping_add(Self::eval_term(t, env)?),
                Step::Deref => acc = env.read_u64(acc).ok_or(AddrError::DerefFailed(acc))?,
            }
        }
        Ok(acc)
    }

    /// Convenience: parse and resolve in one call.
    ///
    /// # Errors
    /// Returns [`AddrError`] on parse or resolution failure.
    pub fn eval(expr: &str, env: &dyn AddrEnv) -> Result<u64, AddrError> {
        Self::parse(expr)?.resolve(env)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct Fake {
        base: u64,
        syms: HashMap<String, u64>,
        mem: HashMap<u64, u64>,
    }

    impl AddrEnv for Fake {
        fn module_base(&self) -> Option<u64> {
            Some(self.base)
        }
        fn symbol(&self, name: &str) -> Option<u64> {
            self.syms.get(name).copied()
        }
        fn read_u64(&self, addr: u64) -> Option<u64> {
            self.mem.get(&addr).copied()
        }
    }

    fn env() -> Fake {
        let mut syms = HashMap::new();
        syms.insert("MANAGER_RVA".to_owned(), 0x1000);
        syms.insert("VERDICT_OFS".to_owned(), 0x100);
        syms.insert("LEASE_OFS".to_owned(), 0x20);
        let mut mem = HashMap::new();
        // manager global at base+0x1000 points at the manager object 0x5000_0000.
        mem.insert(0x40_0000 + 0x1000, 0x5000_0000);
        Fake {
            base: 0x40_0000,
            syms,
            mem,
        }
    }

    #[test]
    fn module_plus_const() {
        let e = env();
        assert_eq!(AddrExpr::eval("module + 0x1000", &e).unwrap(), 0x40_1000);
    }

    #[test]
    fn module_plus_symbol() {
        let e = env();
        assert_eq!(AddrExpr::eval("module + MANAGER_RVA", &e).unwrap(), 0x40_1000);
    }

    #[test]
    fn deref_then_offset() {
        let e = env();
        // module + MANAGER_RVA -> deref + VERDICT_OFS
        // = *(0x401000) + 0x100 = 0x50000000 + 0x100
        let got = AddrExpr::eval("module + MANAGER_RVA -> deref + VERDICT_OFS", &e).unwrap();
        assert_eq!(got, 0x5000_0100);
    }

    #[test]
    fn bare_deref_keyword_without_arrow() {
        let e = env();
        let got = AddrExpr::eval("module + MANAGER_RVA deref + LEASE_OFS", &e).unwrap();
        assert_eq!(got, 0x5000_0020);
    }

    #[test]
    fn dotted_reference_is_a_symbol() {
        let mut e = env();
        e.syms.insert("spoof.fake_lease".to_owned(), 0x9000_0000);
        assert_eq!(AddrExpr::eval("spoof.fake_lease", &e).unwrap(), 0x9000_0000);
    }

    #[test]
    fn unknown_symbol_errors() {
        let e = env();
        assert_eq!(
            AddrExpr::eval("module + NOPE", &e),
            Err(AddrError::UnknownSymbol("NOPE".to_owned()))
        );
    }

    #[test]
    fn deref_of_unmapped_errors() {
        let e = env();
        assert!(matches!(
            AddrExpr::eval("module + VERDICT_OFS -> deref", &e),
            Err(AddrError::DerefFailed(_))
        ));
    }

    #[test]
    fn empty_errors() {
        let e = env();
        assert_eq!(AddrExpr::eval("", &e), Err(AddrError::Empty));
    }
}
