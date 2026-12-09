//! Value specifications: the `{ type, data/value, ... }` blocks used throughout
//! the `.vmpx` schema. Static literals are lowered to bytes here; expression /
//! runtime-token forms are left for the engine to resolve against a live target.

use serde::Deserialize;

/// Scalar captured from YAML without committing to a type up front: an integer,
/// a float, a string (address expression / runtime token / text), or a byte list.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    // Order matters for untagged deserialization: signed first (covers small and
    // negative values), then unsigned for values past `i64::MAX`, then float,
    // then string, then list. `i128`/`u128` do not round-trip through serde's
    // untagged Content buffer, so these stay 64-bit.
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    List(Vec<i64>),
}

impl Scalar {
    /// Any integer scalar as `i128` (covers both signed and unsigned variants).
    #[must_use]
    pub fn as_int(&self) -> Option<i128> {
        match self {
            Scalar::Int(v) => Some(i128::from(*v)),
            Scalar::Uint(v) => Some(i128::from(*v)),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Scalar::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// The concrete type a value is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValueType {
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr,
    Bytes,
    Str,
    Wstr,
    /// Copy `length` bytes from another address at apply time.
    Copy,
}

impl ValueType {
    /// Fixed width in bytes, where the type has one (`None` for variable-length
    /// `bytes`/`str`/`wstr`/`copy`).
    #[must_use]
    pub fn fixed_width(self) -> Option<usize> {
        match self {
            ValueType::U8 => Some(1),
            ValueType::U16 => Some(2),
            ValueType::U32 => Some(4),
            ValueType::U64 | ValueType::F64 | ValueType::Ptr => Some(8),
            ValueType::F32 => Some(4),
            ValueType::Bytes | ValueType::Str | ValueType::Wstr | ValueType::Copy => None,
        }
    }
}

/// A `value:` / `data:` block.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ValueSpec {
    #[serde(rename = "type")]
    pub ty: ValueType,
    /// Literal payload (memory writes use `data`).
    #[serde(default)]
    pub data: Option<Scalar>,
    /// Expression / token / literal payload (most other sites use `value`).
    #[serde(default)]
    pub value: Option<Scalar>,
    /// For `copy`: the source address expression.
    #[serde(default)]
    pub source: Option<String>,
    /// For `copy`/`bytes`: byte count.
    #[serde(default)]
    pub length: Option<usize>,
}

/// Outcome of lowering a value to bytes without a live target.
#[derive(Debug, Clone, PartialEq)]
pub enum StaticValue {
    /// Fully resolved to concrete bytes.
    Bytes(Vec<u8>),
    /// Needs the engine: an address expression or runtime token string.
    Deferred(String),
    /// Needs the engine: copy `length` bytes from `source` at apply time.
    Copy { source: String, length: usize },
}

impl ValueSpec {
    /// The payload scalar, taking `data` first then `value`.
    #[must_use]
    pub fn payload(&self) -> Option<&Scalar> {
        self.data.as_ref().or(self.value.as_ref())
    }

    /// Lower to bytes where possible without a live target. A numeric literal
    /// with a fixed-width type becomes little-endian bytes; a string payload is
    /// either text (`str`/`wstr`) or a deferred expression (`ptr`/numeric);
    /// `copy` is always deferred.
    #[must_use]
    pub fn lower_static(&self) -> StaticValue {
        if self.ty == ValueType::Copy {
            return StaticValue::Copy {
                source: self.source.clone().unwrap_or_default(),
                length: self.length.unwrap_or(0),
            };
        }
        match (self.ty, self.payload()) {
            (ValueType::Str, Some(Scalar::Str(s))) => {
                let mut b = s.clone().into_bytes();
                b.push(0);
                StaticValue::Bytes(b)
            }
            (ValueType::Wstr, Some(Scalar::Str(s))) => {
                let mut b = Vec::with_capacity(s.len() * 2 + 2);
                for u in s.encode_utf16() {
                    b.extend_from_slice(&u.to_le_bytes());
                }
                b.extend_from_slice(&[0, 0]);
                StaticValue::Bytes(b)
            }
            (ValueType::Bytes, Some(Scalar::List(items))) => {
                StaticValue::Bytes(items.iter().map(|&v| v as u8).collect())
            }
            (ValueType::F32, Some(Scalar::Float(f))) => {
                StaticValue::Bytes((*f as f32).to_le_bytes().to_vec())
            }
            (ValueType::F64, Some(Scalar::Float(f))) => StaticValue::Bytes(f.to_le_bytes().to_vec()),
            // ptr / numeric given as an expression string, or anything else that
            // needs live resolution.
            (_, Some(Scalar::Str(s))) => StaticValue::Deferred(s.clone()),
            (ty, Some(other)) => match other.as_int() {
                Some(v) => {
                    let width = ty.fixed_width().unwrap_or(8);
                    let bytes = (v as u128).to_le_bytes();
                    StaticValue::Bytes(bytes[..width].to_vec())
                }
                None => StaticValue::Bytes(Vec::new()),
            },
            _ => StaticValue::Bytes(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> ValueSpec {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn u8_literal_lowers_to_one_byte() {
        let s = spec(r#"{"type":"u8","data":1}"#);
        assert_eq!(s.lower_static(), StaticValue::Bytes(vec![1]));
    }

    #[test]
    fn u32_zero_is_four_le_bytes() {
        let s = spec(r#"{"type":"u32","data":0}"#);
        assert_eq!(s.lower_static(), StaticValue::Bytes(vec![0, 0, 0, 0]));
    }

    #[test]
    fn u64_max_expiry() {
        let s = spec(r#"{"type":"u64","value":9223372036854775807}"#);
        assert_eq!(
            s.lower_static(),
            StaticValue::Bytes(0x7FFF_FFFF_FFFF_FFFFu64.to_le_bytes().to_vec())
        );
    }

    #[test]
    fn ptr_expression_is_deferred() {
        let s = spec(r#"{"type":"ptr","value":"module + VTABLE_RVA"}"#);
        assert_eq!(
            s.lower_static(),
            StaticValue::Deferred("module + VTABLE_RVA".to_owned())
        );
    }

    #[test]
    fn str_gets_nul_terminated() {
        let s = spec(r#"{"type":"str","value":"AUTHORIZED"}"#);
        let StaticValue::Bytes(b) = s.lower_static() else {
            panic!("expected bytes")
        };
        assert_eq!(b.last(), Some(&0));
        assert_eq!(&b[..b.len() - 1], b"AUTHORIZED");
    }

    #[test]
    fn copy_is_deferred_with_length() {
        let s = spec(r#"{"type":"copy","source":"module + CACHE_OFS","length":64}"#);
        assert_eq!(
            s.lower_static(),
            StaticValue::Copy {
                source: "module + CACHE_OFS".to_owned(),
                length: 64
            }
        );
    }

    #[test]
    fn bytes_list() {
        let s = spec(r#"{"type":"bytes","value":[170,187,204,221]}"#);
        assert_eq!(
            s.lower_static(),
            StaticValue::Bytes(vec![0xAA, 0xBB, 0xCC, 0xDD])
        );
    }
}
