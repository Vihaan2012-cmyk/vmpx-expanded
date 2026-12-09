//! Event & automation layer: parse `when:` triggers and `condition:`
//! expressions into evaluable forms. Conditions are compared against a live
//! read of the referenced address by the engine.

use vmpx_instrument_config::schema::CmpOp;

/// A parsed `when:` trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WhenTrigger {
    /// Fires when the given address reference is written.
    MemoryWrite(String),
    /// Fires when the named API is called.
    ApiCall(String),
    /// Fires when another named event fires.
    Event(String),
    /// Unrecognized form, kept verbatim.
    Other(String),
}

/// Parse `funcname("arg")` into `(funcname, arg)`.
fn call_arg(s: &str) -> Option<(&str, &str)> {
    let open = s.find('(')?;
    let close = s.rfind(')')?;
    if close <= open {
        return None;
    }
    let name = s[..open].trim();
    let arg = s[open + 1..close].trim().trim_matches(|c| c == '"' || c == '\'');
    Some((name, arg))
}

/// Parse a `when:` expression.
#[must_use]
pub fn parse_when(s: &str) -> WhenTrigger {
    match call_arg(s) {
        Some(("memory_write", a)) => WhenTrigger::MemoryWrite(a.to_owned()),
        Some(("api_call", a)) => WhenTrigger::ApiCall(a.to_owned()),
        Some(("event", a)) => WhenTrigger::Event(a.to_owned()),
        _ => WhenTrigger::Other(s.trim().to_owned()),
    }
}

/// A parsed comparison `lhs OP rhs` where `lhs` is an address reference and
/// `rhs` is an integer literal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    pub lhs: String,
    pub op: CmpOp,
    pub rhs: i128,
}

fn parse_int(s: &str) -> Option<i128> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i128::from_str_radix(h, 16).ok()
    } else {
        t.parse::<i128>().ok()
    }
}

/// Parse `"<ref> == 0"` / `!=` / `>` / `<`.
#[must_use]
pub fn parse_condition(s: &str) -> Option<Condition> {
    // Order matters: check two-char operators first.
    for (sym, op) in [("==", CmpOp::Eq), ("!=", CmpOp::Neq), (">", CmpOp::Gt), ("<", CmpOp::Lt)] {
        if let Some(idx) = s.find(sym) {
            let lhs = s[..idx].trim().to_owned();
            let rhs = parse_int(&s[idx + sym.len()..])?;
            return Some(Condition { lhs, op, rhs });
        }
    }
    None
}

impl Condition {
    /// Evaluate against an observed integer value.
    #[must_use]
    pub fn eval(&self, value: i128) -> bool {
        match self.op {
            CmpOp::Eq => value == self.rhs,
            CmpOp::Neq => value != self.rhs,
            CmpOp::Gt => value > self.rhs,
            CmpOp::Lt => value < self.rhs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn when_memory_write() {
        assert_eq!(
            parse_when("memory_write(\"structs.LicenseManager.verdict\")"),
            WhenTrigger::MemoryWrite("structs.LicenseManager.verdict".to_owned())
        );
    }

    #[test]
    fn when_api_call_and_event() {
        assert_eq!(parse_when("api_call(\"PluginStart\")"), WhenTrigger::ApiCall("PluginStart".to_owned()));
        assert_eq!(parse_when("event(\"license_checked\")"), WhenTrigger::Event("license_checked".to_owned()));
    }

    #[test]
    fn condition_eq_zero() {
        let c = parse_condition("structs.LicenseManager.verdict == 0").unwrap();
        assert_eq!(c.lhs, "structs.LicenseManager.verdict");
        assert_eq!(c.op, CmpOp::Eq);
        assert_eq!(c.rhs, 0);
        assert!(c.eval(0));
        assert!(!c.eval(1));
    }

    #[test]
    fn condition_hex_and_neq() {
        let c = parse_condition("x != 0x10").unwrap();
        assert_eq!(c.rhs, 16);
        assert!(c.eval(0));
        assert!(!c.eval(16));
    }
}
