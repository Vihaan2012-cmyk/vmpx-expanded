//! Method 3 — key substitution and offline re-signing.
//!
//! Swapping the embedded modulus is a memory write (handled by the engine). The
//! interesting offline half is here: parse an RSA private key (PKCS#1 PEM) and
//! raw-RSA sign a data file so the target's own verification — now using your
//! modulus — accepts it. Raw RSA (no PKCS#1 padding) matches the scheme the
//! plan documents. Pure and air-gapped (num-bigint only); fully tested.

use num_bigint::BigUint;

use crate::EngineError;

/// Decode standard base64 (ignoring whitespace), no padding tolerance issues.
fn base64_decode(input: &str) -> Result<Vec<u8>, EngineError> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut bits = 0u32;
    let mut nbits = 0u32;
    let mut out = Vec::new();
    for &c in input.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        let v = val(c).ok_or_else(|| EngineError::Crypto("invalid base64".into()))?;
        bits = (bits << 6) | u32::from(v);
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((bits >> nbits) as u8);
        }
    }
    Ok(out)
}

/// Parse a DER length (short or long form) at `der[*pos]`, advancing `pos`.
fn der_len(der: &[u8], pos: &mut usize) -> Result<usize, EngineError> {
    let b = *der.get(*pos).ok_or_else(|| EngineError::Crypto("DER truncated".into()))?;
    *pos += 1;
    if b & 0x80 == 0 {
        return Ok(b as usize);
    }
    let n = (b & 0x7F) as usize;
    let mut len = 0usize;
    for _ in 0..n {
        let x = *der.get(*pos).ok_or_else(|| EngineError::Crypto("DER truncated".into()))?;
        *pos += 1;
        len = (len << 8) | x as usize;
    }
    Ok(len)
}

/// Parse a PKCS#1 `RSAPrivateKey` DER into its integer fields.
fn parse_rsa_private_der(der: &[u8]) -> Result<Vec<BigUint>, EngineError> {
    let mut pos = 0;
    if der.first() != Some(&0x30) {
        return Err(EngineError::Crypto("not a DER SEQUENCE".into()));
    }
    pos += 1;
    let _seq_len = der_len(der, &mut pos)?;
    let mut ints = Vec::new();
    while pos < der.len() {
        if der[pos] != 0x02 {
            break;
        }
        pos += 1;
        let len = der_len(der, &mut pos)?;
        let end = pos + len;
        if end > der.len() {
            return Err(EngineError::Crypto("DER integer overruns".into()));
        }
        ints.push(BigUint::from_bytes_be(&der[pos..end]));
        pos = end;
    }
    Ok(ints)
}

/// Extract `(n, e, d)` from a PKCS#1 `-----BEGIN RSA PRIVATE KEY-----` PEM.
///
/// # Errors
/// [`EngineError::Crypto`] on malformed input.
pub fn parse_rsa_private_pem(pem: &str) -> Result<(BigUint, BigUint, BigUint), EngineError> {
    let body: String = pem
        .lines()
        .filter(|l| !l.starts_with("-----"))
        .collect::<Vec<_>>()
        .join("");
    let der = base64_decode(&body)?;
    let ints = parse_rsa_private_der(&der)?;
    // version, n, e, d, p, q, dP, dQ, qInv
    if ints.len() < 4 {
        return Err(EngineError::Crypto("RSA key missing n/e/d".into()));
    }
    Ok((ints[1].clone(), ints[2].clone(), ints[3].clone()))
}

/// Raw-RSA sign a precomputed digest: `sig = digest^d mod n`, left-padded to the
/// modulus byte length. No PKCS#1 padding — matches the raw scheme.
#[must_use]
pub fn raw_rsa_sign(digest: &[u8], n: &BigUint, d: &BigUint) -> Vec<u8> {
    let m = BigUint::from_bytes_be(digest);
    let sig = m.modpow(d, n);
    let mod_len = n.to_bytes_be().len();
    let mut bytes = sig.to_bytes_be();
    if bytes.len() < mod_len {
        let mut padded = vec![0u8; mod_len - bytes.len()];
        padded.extend_from_slice(&bytes);
        bytes = padded;
    }
    bytes
}

/// Sign `data` under scheme `raw_rsaXXXX_sha256`: SHA-256 then raw RSA.
///
/// # Errors
/// [`EngineError::Crypto`] on a malformed key.
pub fn sign_data_sha256(data: &[u8], pem: &str) -> Result<Vec<u8>, EngineError> {
    use sha2::{Digest, Sha256};
    let (n, _e, d) = parse_rsa_private_pem(pem)?;
    let digest = Sha256::digest(data);
    Ok(raw_rsa_sign(&digest, &n, &d))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Textbook RSA (p=61, q=53, n=3233, e=17, d=2753) as a PKCS#1 DER/PEM.
    // SEQUENCE { version 0, n 3233, e 17, d 2753, p 61, q 53, dP 0, dQ 0, qInv 0 }
    fn tiny_der() -> Vec<u8> {
        let mut body = Vec::new();
        let int = |v: &[u8], out: &mut Vec<u8>| {
            out.push(0x02);
            out.push(v.len() as u8);
            out.extend_from_slice(v);
        };
        int(&[0x00], &mut body); // version
        int(&[0x0C, 0xA1], &mut body); // n = 3233
        int(&[0x11], &mut body); // e = 17
        int(&[0x0A, 0xC1], &mut body); // d = 2753
        int(&[0x3D], &mut body); // p = 61
        int(&[0x35], &mut body); // q = 53
        int(&[0x00], &mut body); // dP
        int(&[0x00], &mut body); // dQ
        int(&[0x00], &mut body); // qInv
        let mut der = vec![0x30, body.len() as u8];
        der.extend_from_slice(&body);
        der
    }

    #[test]
    fn parses_pkcs1_integers() {
        let ints = parse_rsa_private_der(&tiny_der()).unwrap();
        assert_eq!(ints[1], BigUint::from(3233u32));
        assert_eq!(ints[2], BigUint::from(17u32));
        assert_eq!(ints[3], BigUint::from(2753u32));
    }

    #[test]
    fn raw_rsa_roundtrips_against_public_exponent() {
        // m^d mod n, then verify ^e mod n == m (textbook RSA identity).
        let n = BigUint::from(3233u32);
        let d = BigUint::from(2753u32);
        let e = BigUint::from(17u32);
        let m = 42u32;
        let sig = raw_rsa_sign(&[m as u8], &n, &d);
        let sig_int = BigUint::from_bytes_be(&sig);
        let recovered = sig_int.modpow(&e, &n);
        assert_eq!(recovered, BigUint::from(m));
    }

    #[test]
    fn signature_is_modulus_width() {
        let n = BigUint::from(3233u32); // 2 bytes
        let d = BigUint::from(2753u32);
        let sig = raw_rsa_sign(&[7], &n, &d);
        assert_eq!(sig.len(), 2);
    }

    #[test]
    fn base64_roundtrip_known() {
        // "Man" -> "TWFu"
        assert_eq!(base64_decode("TWFu").unwrap(), b"Man");
    }
}
