//! Array-of-bytes signature patterns: `"48 8B ?? ?? ?? ?? ?? 48 83 C0"`.
//! Each token is a hex byte or `??`/`?`/`*` wildcard. Used by `scan` entries to
//! locate an address by code pattern.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AobError {
    #[error("empty AOB pattern")]
    Empty,
    #[error("invalid AOB token {0:?}")]
    BadToken(String),
}

/// A compiled signature: `None` entries are wildcards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aob(pub Vec<Option<u8>>);

impl Aob {
    /// Parse a space-separated signature string.
    ///
    /// # Errors
    /// Returns [`AobError`] when the pattern is empty or has an invalid token.
    pub fn parse(pattern: &str) -> Result<Self, AobError> {
        let mut out = Vec::new();
        for tok in pattern.split_whitespace() {
            if tok == "??" || tok == "?" || tok == "*" {
                out.push(None);
            } else {
                let b = u8::from_str_radix(tok, 16).map_err(|_| AobError::BadToken(tok.to_owned()))?;
                out.push(Some(b));
            }
        }
        if out.is_empty() {
            return Err(AobError::Empty);
        }
        Ok(Aob(out))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// True when `window` (same length as the pattern) matches it.
    #[must_use]
    pub fn matches_at(&self, window: &[u8]) -> bool {
        window.len() >= self.0.len()
            && self
                .0
                .iter()
                .zip(window)
                .all(|(pat, &b)| pat.map_or(true, |p| p == b))
    }

    /// First offset within `haystack` where the pattern matches, if any.
    #[must_use]
    pub fn find(&self, haystack: &[u8]) -> Option<usize> {
        if self.0.len() > haystack.len() {
            return None;
        }
        (0..=haystack.len() - self.0.len()).find(|&i| self.matches_at(&haystack[i..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_with_wildcards() {
        let a = Aob::parse("48 8B ?? ?? 48 83 C0").unwrap();
        assert_eq!(a.len(), 7);
        assert_eq!(a.0[0], Some(0x48));
        assert_eq!(a.0[2], None);
    }

    #[test]
    fn finds_pattern() {
        let a = Aob::parse("48 8B ?? C0").unwrap();
        let hay = [0x00, 0x48, 0x8B, 0x15, 0xC0, 0xFF];
        assert_eq!(a.find(&hay), Some(1));
    }

    #[test]
    fn no_match() {
        let a = Aob::parse("DE AD BE EF").unwrap();
        assert_eq!(a.find(&[0x00, 0x11, 0x22]), None);
    }

    #[test]
    fn bad_token_errors() {
        assert_eq!(
            Aob::parse("48 ZZ"),
            Err(AobError::BadToken("ZZ".to_owned()))
        );
    }
}
