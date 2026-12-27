//! Static symbol labelling for decompiler output.
//!
//! A stripped PE carries no names, but several are recoverable without any
//! guessing: the entry point by its role (`DriverEntry` on a kernel driver,
//! `WinMainCRTStartup`/`DllEntryPoint`/…), TLS callbacks, exports, and import
//! thunks (a one-instruction `jmp [IAT slot]` is exactly the API it forwards
//! to). [`SymbolTable::relabel`] rewrites the address-based `native_<rva>` /
//! `sub_<rva>` tokens the decompiler emits into those names, so function
//! headers and every call site read as the API/symbol rather than an address.

use std::collections::BTreeMap;

use iced_x86::Mnemonic;
use vmpx_disasm::decode_one;
use vmpx_pe::{PeImage, Va};

const IMAGE_FILE_DLL: u16 = 0x2000;

/// rva -> recovered symbol name.
pub struct SymbolTable {
    names: BTreeMap<u32, String>,
}

impl SymbolTable {
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Rewrite `native_<hex>` / `sub_<hex>` / `fn_<hex>` / `vm_<hex>` tokens into
    /// resolved names. A token whose rva is unknown is left untouched.
    #[must_use]
    pub fn relabel(&self, text: &str) -> String {
        if self.names.is_empty() {
            return text.to_owned();
        }
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < bytes.len() {
            if let Some((token_len, rva)) = match_token(&bytes[i..]) {
                if let Some(name) = self.names.get(&rva) {
                    out.push_str(name);
                } else {
                    out.push_str(&text[i..i + token_len]);
                }
                i += token_len;
            } else {
                // Push one UTF-8 char worth of bytes.
                let ch = text[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }
}

/// At the start of `b`, match `native_`/`sub_`/`fn_`/`vm_` + hex, but only when
/// it is a whole identifier (not preceded mid-scan / not followed by more
/// identifier chars). Returns `(token_len, rva)`.
fn match_token(b: &[u8]) -> Option<(usize, u32)> {
    const PREFIXES: [&[u8]; 4] = [b"native_", b"sub_", b"fn_", b"vm_"];
    let prefix = PREFIXES.into_iter().find(|p| b.starts_with(p))?;
    let mut j = prefix.len();
    let start = j;
    while j < b.len() && b[j].is_ascii_hexdigit() {
        j += 1;
    }
    if j == start {
        return None; // no hex digits
    }
    // The next char must not continue an identifier (so `native_1000` matches but
    // `native_1000x` / `native_1000_2` does not).
    if j < b.len() && (b[j] == b'_' || b[j].is_ascii_alphanumeric()) {
        return None;
    }
    let hex = std::str::from_utf8(&b[start..j]).ok()?;
    let rva = u32::from_str_radix(hex, 16).ok()?;
    Some((j, rva))
}

/// Build the symbol table from a parsed image. Never guesses; every name is
/// backed by the entry role, a TLS/export directory, or an IAT-forwarding thunk.
#[must_use]
pub fn build(pe: &PeImage<'_>) -> SymbolTable {
    let mut names: BTreeMap<u32, String> = BTreeMap::new();
    let report = pe.report();

    // IAT slot rva -> API name.
    let mut iat: BTreeMap<u32, String> = BTreeMap::new();
    for module in &report.imports {
        for entry in &module.entries {
            let name = entry.name.clone().unwrap_or_else(|| {
                let dll = module.name.trim_end_matches(".dll").trim_end_matches(".DLL");
                format!("{dll}_Ordinal{}", entry.ordinal.unwrap_or(0))
            });
            iat.insert(entry.iat_rva.0, name);
        }
    }

    // Import thunks: a function whose first instruction is `jmp [rip+disp]` to an
    // IAT slot IS that import.
    for function in &report.exception_functions {
        let Ok(decoded) = decode_one(pe, function.begin) else { continue };
        let inst = &decoded.instruction;
        if inst.mnemonic() == Mnemonic::Jmp && inst.is_ip_rel_memory_operand() {
            let target = Va(inst.ip_rel_memory_address());
            if let Some(slot) = pe.optional.image_base.checked_rva_of(target)
                && let Some(api) = iat.get(&slot.0)
            {
                names.entry(function.begin.0).or_insert_with(|| api.clone());
            }
        }
    }

    // Entry point by role.
    let entry = pe.optional.address_of_entry_point.0;
    if entry != 0 {
        let role = if pe.coff.characteristics & IMAGE_FILE_DLL != 0 {
            "DllEntryPoint"
        } else {
            match pe.optional.subsystem {
                1 => "DriverEntry",         // native / kernel driver
                2 => "WinMainCRTStartup",   // GUI
                3 => "mainCRTStartup",      // console
                _ => "entry_point",
            }
        };
        names.entry(entry).or_insert_with(|| role.to_owned());
    }

    // Exports.
    if let Some(exports) = &report.exports {
        for sym in &exports.symbols {
            if let Some(name) = &sym.name {
                names.entry(sym.rva.0).or_insert_with(|| name.clone());
            }
        }
    }

    // TLS callbacks (stored as VAs).
    if let Some(tls) = &report.tls {
        for (i, cb) in tls.callbacks.iter().enumerate() {
            if let Some(rva) = pe.optional.image_base.checked_rva_of(*cb) {
                names.entry(rva.0).or_insert_with(|| format!("TlsCallback{i}"));
            }
        }
    }

    SymbolTable { names }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(pairs: &[(u32, &str)]) -> SymbolTable {
        SymbolTable {
            names: pairs.iter().map(|(r, n)| (*r, (*n).to_owned())).collect(),
        }
    }

    #[test]
    fn relabels_headers_and_call_sites_only_for_known_rvas() {
        let t = table(&[(0x1000, "DriverEntry"), (0x2000, "FltRegisterFilter")]);
        let src = "u64 native_1000(u64 a0) {\n  sub_2000(a0);\n  return sub_3000();\n}";
        let got = t.relabel(src);
        assert_eq!(got, "u64 DriverEntry(u64 a0) {\n  FltRegisterFilter(a0);\n  return sub_3000();\n}");
    }

    #[test]
    fn does_not_match_partial_identifiers() {
        let t = table(&[(0x1000, "X")]);
        // native_1000x and native_10001 must not be rewritten (different tokens).
        assert_eq!(t.relabel("native_1000x native_10001 native_1000"), "native_1000x native_10001 X");
    }

    #[test]
    fn empty_table_is_identity() {
        let t = table(&[]);
        assert_eq!(t.relabel("sub_1234()"), "sub_1234()");
    }
}
