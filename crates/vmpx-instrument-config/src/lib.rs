//! Declarative `.vmpx` runtime-instrumentation configuration.
//!
//! This crate is the platform-agnostic front half of the instrumentation
//! engine: the [`schema`] model of the `.vmpx` file, its YAML [`parse`]r, the
//! [`addr`]ess-expression parser/resolver, [`aob`] signature patterns, and
//! [`value`] lowering. It contains no unsafe and no target interaction, so the
//! whole surface is unit-testable off a live process.

pub mod addr;
pub mod aob;
pub mod schema;
pub mod value;
pub mod yaml;

pub use addr::{AddrEnv, AddrError, AddrExpr};
pub use aob::{Aob, AobError};
pub use schema::Config;
pub use value::{Scalar, StaticValue, ValueSpec, ValueType};
pub use yaml::YamlError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("YAML parse error: {0}")]
    Yaml(#[from] YamlError),
    #[error("schema error: {0}")]
    Schema(#[from] serde_json::Error),
}

/// Parse a `.vmpx` document from YAML text.
///
/// # Errors
/// Returns [`ConfigError`] when the document is not valid YAML-subset or does
/// not match the schema.
pub fn parse(text: &str) -> Result<Config, ConfigError> {
    let json = yaml::parse_to_json(text)?;
    Ok(serde_json::from_value(json)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_verdict_only() {
        let cfg = parse(
            r#"
target:
  module: "protected.dll"
memory:
  writes:
    - address: "module + 0x1A2B3C -> deref + 0x100"
      value: { type: u8, data: 1 }
      trigger: immediate
"#,
        )
        .unwrap();
        assert_eq!(cfg.target.module.as_deref(), Some("protected.dll"));
        let mem = cfg.memory.unwrap();
        assert_eq!(mem.writes.len(), 1);
        assert_eq!(mem.writes[0].trigger, schema::Trigger::Immediate);
    }

    #[test]
    fn full_multi_method_parses() {
        let cfg = parse(
            r#"
target:
  module: "protected.dll"
  stealth: 2

symbols:
  MANAGER_RVA: 0x1A2B3C
  VERDICT_OFS: 0x100
  LEASE_OFS: 0x20
  VTABLE_RVA: 0x5000

spoof:
  - name: "fake_lease"
    struct:
      size: 0x100
      fields:
        - { offset: 0x00, type: ptr, value: "module + VTABLE_RVA" }
        - { offset: 0x08, type: u8, value: 1 }
        - { offset: 0x10, type: u64, value: 0x7FFFFFFFFFFFFFFF }
    install:
      write_ptr_to: "module + MANAGER_RVA -> deref + LEASE_OFS"

key_swap:
  - location: "module + 0x9000"
    size: 512
    replacement: "keys/my_modulus.bin"
    resign:
      - file: "data/sig.dat"
        private_key: "keys/priv.pem"
        scheme: raw_rsa4096_sha256

branch:
  - target: "auto"
    force: taken
    method: flip_eflags

callback:
  - function: "module + 0x7000"
    abi: win64
    guard_check: { offset: 0, expected: "guard/reply.bin", length: 88 }
    args:
      - { type: ptr, value: "spoof.fake_lease" }
      - { type: u32, value: "time.utc_year" }

redirect:
  - function: "module + 0x8000"
    shadow: "patches/eval.bin"
    mode: full_replace

data:
  redirects:
    - { original: "data/encrypted.dat", replacement: "mods/plaintext.dat" }
  plaintext_systems:
    - { original: "data/x.enc", plaintext: "plaintext/x.conf" }

comms:
  ipc:
    - intercept: CHALLENGE_MSG
      respond_with: REPLY_MSG
      reply_data:
        - { type: u32, value: "time.utc_year" }
  network:
    mock_server:
      bind: "127.0.0.1:8443"
      routes:
        - method: POST
          path: "/api/activate"
          response: { status: 200, body: { status: "active" } }

memory:
  writes:
    - address: "module + MANAGER_RVA -> deref + VERDICT_OFS"
      value: { type: u8, data: 1 }
      trigger: immediate
  watches:
    - address: "module + MANAGER_RVA -> deref + LEASE_OFS"
      condition: { op: eq, value: 0 }
      action: { write: "spoof.fake_lease" }
  scans:
    - type: aob
      pattern: "48 8B ?? ?? ?? ?? ?? 48 83 C0 8C"
      region: "module"
      save_as: "verdict_getter"

structs:
  LicenseManager:
    base: "module + MANAGER_RVA -> deref"
    fields:
      verdict: { offset: VERDICT_OFS, type: u8 }
      lease_ptr: { offset: LEASE_OFS, type: ptr, deref_as: Lease }

events:
  - name: "verdict_forced"
    when: memory_write("structs.LicenseManager.verdict")
    condition: "structs.LicenseManager.verdict == 0"
    action:
      - write: { address: "structs.LicenseManager.verdict", value: 1 }
      - log: "Verdict intercepted and forced"
"#,
        )
        .unwrap();

        assert_eq!(cfg.target.stealth, 2);
        assert_eq!(cfg.symbols.len(), 4);
        assert_eq!(cfg.spoof.len(), 1);
        assert_eq!(cfg.key_swap[0].size, 512);
        assert_eq!(cfg.branch.len(), 1);
        assert_eq!(cfg.callback[0].args.len(), 2);
        assert_eq!(cfg.redirect[0].mode, schema::RedirectMode::FullReplace);
        assert_eq!(cfg.data.as_ref().unwrap().redirects.len(), 1);
        assert_eq!(cfg.comms.as_ref().unwrap().ipc.len(), 1);
        let mem = cfg.memory.as_ref().unwrap();
        assert_eq!(mem.scans.len(), 1);
        assert_eq!(mem.watches.len(), 1);
        assert!(cfg.structs.contains_key("LicenseManager"));
        assert_eq!(cfg.events.len(), 1);
    }
}
