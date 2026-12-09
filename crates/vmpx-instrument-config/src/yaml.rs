//! A small, dependency-free YAML-subset parser that lowers a `.vmpx` document to
//! a [`serde_json::Value`], which the typed schema then deserializes from. The
//! project is air-gapped (no `serde_yaml` in the offline cache), and the schema
//! only uses a bounded slice of YAML:
//!
//! * block mappings and block sequences (indentation-structured),
//! * flow mappings `{ a: 1, b: "x" }` and flow sequences `[1, 2, 3]`,
//! * scalars: decimal / `0x` hex / float / bool / null / quoted / plain,
//! * `#` line and trailing comments.
//!
//! It is intentionally not a full YAML 1.x implementation (no anchors, tags,
//! multi-line scalars, or document streams).

use serde_json::{Map, Value};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum YamlError {
    #[error("line {0}: {1}")]
    At(usize, String),
    #[error("unexpected end of input")]
    Eof,
}

struct Line {
    indent: usize,
    text: String,
    /// 1-based source line for diagnostics.
    src: usize,
}

/// Strip a trailing/`#` comment, honoring quotes and `{}`/`[]` nesting. A `#`
/// only starts a comment when it is at the start or preceded by whitespace.
fn strip_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_ws = true;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single && !in_double && prev_ws => return &s[..i],
            _ => {}
        }
        prev_ws = b == b' ' || b == b'\t';
    }
    s
}

fn tokenize(text: &str) -> Vec<Line> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let no_comment = strip_comment(raw);
        let trimmed_end = no_comment.trim_end();
        let indent = trimmed_end.len() - trimmed_end.trim_start().len();
        let content = trimmed_end.trim_start();
        if content.is_empty() || content == "---" {
            continue;
        }
        out.push(Line {
            indent,
            text: content.to_owned(),
            src: idx + 1,
        });
    }
    out
}

/// Find the index of the key/value `:` separator at the top level of `s`
/// (not inside quotes or `{}`/`[]`), where the `:` is followed by a space or
/// ends the string.
fn block_colon(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'{' | b'[' if !in_single && !in_double => depth += 1,
            b'}' | b']' if !in_single && !in_double => depth -= 1,
            b':' if !in_single && !in_double && depth == 0 => {
                if i + 1 == bytes.len() || bytes[i + 1] == b' ' {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse a document into a JSON value.
///
/// # Errors
/// Returns [`YamlError`] for malformed structure.
pub fn parse_to_json(text: &str) -> Result<Value, YamlError> {
    let lines = tokenize(text);
    if lines.is_empty() {
        return Ok(Value::Null);
    }
    let mut i = 0;
    let v = parse_node(&lines, &mut i, lines[0].indent)?;
    Ok(v)
}

fn parse_node(lines: &[Line], i: &mut usize, indent: usize) -> Result<Value, YamlError> {
    let first = &lines[*i];
    if first.text == "-" || first.text.starts_with("- ") {
        parse_seq(lines, i, indent)
    } else {
        parse_map(lines, i, indent)
    }
}

fn parse_seq(lines: &[Line], i: &mut usize, indent: usize) -> Result<Value, YamlError> {
    let mut items = Vec::new();
    while *i < lines.len() && lines[*i].indent == indent {
        let line = &lines[*i];
        if !(line.text == "-" || line.text.starts_with("- ")) {
            break;
        }
        let after = line.text[1..].trim_start().to_owned();
        let src = line.src;
        *i += 1;

        if after.is_empty() {
            // Nested block on the following deeper-indented lines.
            if *i < lines.len() && lines[*i].indent > indent {
                let child_indent = lines[*i].indent;
                items.push(parse_node(lines, i, child_indent)?);
            } else {
                items.push(Value::Null);
            }
        } else if after.starts_with('{') || after.starts_with('[') {
            items.push(parse_flow(&after).map_err(|m| YamlError::At(src, m))?);
        } else if block_colon(&after).is_some() {
            // Inline-start block mapping: the first key is at column indent+2,
            // continuation lines are the following lines indented past the dash.
            let item_indent = indent + 2;
            let mut sub = vec![Line {
                indent: item_indent,
                text: after,
                src,
            }];
            while *i < lines.len() && lines[*i].indent > indent {
                sub.push(Line {
                    indent: lines[*i].indent,
                    text: lines[*i].text.clone(),
                    src: lines[*i].src,
                });
                *i += 1;
            }
            let mut j = 0;
            items.push(parse_map(&sub, &mut j, item_indent)?);
        } else {
            items.push(scalar(&after));
        }
    }
    Ok(Value::Array(items))
}

fn parse_map(lines: &[Line], i: &mut usize, indent: usize) -> Result<Value, YamlError> {
    let mut map = Map::new();
    while *i < lines.len() && lines[*i].indent == indent {
        let line = &lines[*i];
        // A dash at this indent means the block is actually a sequence; stop.
        if line.text == "-" || line.text.starts_with("- ") {
            break;
        }
        let src = line.src;
        let colon = block_colon(&line.text)
            .ok_or_else(|| YamlError::At(src, format!("expected `key:` in {:?}", line.text)))?;
        let key = unquote(line.text[..colon].trim());
        let rest = line.text[colon + 1..].trim().to_owned();
        *i += 1;

        if rest.is_empty() {
            // Nested block (map or seq) on deeper lines, or null.
            if *i < lines.len() && lines[*i].indent > indent {
                let child_indent = lines[*i].indent;
                map.insert(key, parse_node(lines, i, child_indent)?);
            } else {
                map.insert(key, Value::Null);
            }
        } else if rest.starts_with('{') || rest.starts_with('[') {
            map.insert(key, parse_flow(&rest).map_err(|m| YamlError::At(src, m))?);
        } else {
            map.insert(key, scalar(&rest));
        }
    }
    Ok(Value::Object(map))
}

// ── Flow (inline) parsing ─────────────────────────────────────────────────

struct Flow<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Flow<'a> {
    fn new(s: &'a str) -> Self {
        Flow { b: s.as_bytes(), p: 0 }
    }
    fn skip_ws(&mut self) {
        while self.p < self.b.len() && (self.b[self.p] == b' ' || self.b[self.p] == b'\t') {
            self.p += 1;
        }
    }
    fn value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        if self.p >= self.b.len() {
            return Err("unexpected end of flow".to_owned());
        }
        match self.b[self.p] {
            b'{' => self.map(),
            b'[' => self.seq(),
            b'"' | b'\'' => Ok(Value::String(self.quoted()?)),
            _ => Ok(scalar(&self.plain())),
        }
    }
    fn map(&mut self) -> Result<Value, String> {
        self.p += 1; // {
        let mut m = Map::new();
        loop {
            self.skip_ws();
            if self.p < self.b.len() && self.b[self.p] == b'}' {
                self.p += 1;
                break;
            }
            let key = if self.b[self.p] == b'"' || self.b[self.p] == b'\'' {
                self.quoted()?
            } else {
                self.plain_key()
            };
            self.skip_ws();
            if self.p >= self.b.len() || self.b[self.p] != b':' {
                return Err(format!("expected ':' after flow key {key:?}"));
            }
            self.p += 1; // :
            let v = self.value()?;
            m.insert(unquote(key.trim()), v);
            self.skip_ws();
            if self.p < self.b.len() && self.b[self.p] == b',' {
                self.p += 1;
            }
        }
        Ok(Value::Object(m))
    }
    fn seq(&mut self) -> Result<Value, String> {
        self.p += 1; // [
        let mut a = Vec::new();
        loop {
            self.skip_ws();
            if self.p < self.b.len() && self.b[self.p] == b']' {
                self.p += 1;
                break;
            }
            a.push(self.value()?);
            self.skip_ws();
            if self.p < self.b.len() && self.b[self.p] == b',' {
                self.p += 1;
            }
        }
        Ok(Value::Array(a))
    }
    fn quoted(&mut self) -> Result<String, String> {
        let q = self.b[self.p];
        self.p += 1;
        let start = self.p;
        while self.p < self.b.len() && self.b[self.p] != q {
            // minimal escape: skip char after backslash in double quotes
            if q == b'"' && self.b[self.p] == b'\\' && self.p + 1 < self.b.len() {
                self.p += 2;
                continue;
            }
            self.p += 1;
        }
        if self.p >= self.b.len() {
            return Err("unterminated quoted string".to_owned());
        }
        let s = std::str::from_utf8(&self.b[start..self.p]).unwrap_or("").to_owned();
        self.p += 1; // closing quote
        Ok(unescape(&s, q == b'"'))
    }
    /// A plain scalar inside flow context: up to `,`, `}`, `]`, or `:`.
    fn plain(&mut self) -> String {
        let start = self.p;
        while self.p < self.b.len() {
            match self.b[self.p] {
                b',' | b'}' | b']' => break,
                _ => self.p += 1,
            }
        }
        std::str::from_utf8(&self.b[start..self.p])
            .unwrap_or("")
            .trim()
            .to_owned()
    }
    fn plain_key(&mut self) -> String {
        let start = self.p;
        while self.p < self.b.len() {
            match self.b[self.p] {
                b':' | b',' | b'}' | b']' => break,
                _ => self.p += 1,
            }
        }
        std::str::from_utf8(&self.b[start..self.p])
            .unwrap_or("")
            .trim()
            .to_owned()
    }
}

fn parse_flow(s: &str) -> Result<Value, String> {
    let mut f = Flow::new(s);
    let v = f.value()?;
    Ok(v)
}

// ── Scalars ────────────────────────────────────────────────────────────────

fn unescape(s: &str, double: bool) -> String {
    if !double || !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 {
        let bytes = t.as_bytes();
        let first = bytes[0];
        let last = bytes[t.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return unescape(&t[1..t.len() - 1], first == b'"');
        }
    }
    t.to_owned()
}

/// Interpret a plain/quoted scalar string as a JSON value.
fn scalar(s: &str) -> Value {
    let t = s.trim();
    // Quoted → always a string.
    if t.len() >= 2 {
        let b = t.as_bytes();
        if (b[0] == b'"' && b[t.len() - 1] == b'"') || (b[0] == b'\'' && b[t.len() - 1] == b'\'') {
            return Value::String(unquote(t));
        }
    }
    match t {
        "" | "~" | "null" | "Null" | "NULL" => return Value::Null,
        "true" | "True" | "TRUE" => return Value::Bool(true),
        "false" | "False" | "FALSE" => return Value::Bool(false),
        _ => {}
    }
    // Hex.
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if let Ok(v) = u64::from_str_radix(hex, 16) {
            return Value::Number(v.into());
        }
    }
    // Decimal integer.
    if let Ok(v) = t.parse::<i64>() {
        return Value::Number(v.into());
    }
    if let Ok(v) = t.parse::<u64>() {
        return Value::Number(v.into());
    }
    // Float.
    if (t.contains('.') || t.contains('e') || t.contains('E'))
        && let Ok(v) = t.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(v)
    {
        return Value::Number(n);
    }
    // Plain text.
    Value::String(t.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_types() {
        assert_eq!(scalar("0x100"), Value::Number(256u64.into()));
        assert_eq!(scalar("42"), Value::Number(42i64.into()));
        assert_eq!(scalar("true"), Value::Bool(true));
        assert_eq!(scalar("~"), Value::Null);
        assert_eq!(scalar("\"quoted\""), Value::String("quoted".to_owned()));
        assert_eq!(
            scalar("module + MANAGER_RVA -> deref"),
            Value::String("module + MANAGER_RVA -> deref".to_owned())
        );
    }

    #[test]
    fn simple_map() {
        let v = parse_to_json("a: 1\nb: hello\nc: \"x y\"").unwrap();
        assert_eq!(v["a"], Value::Number(1i64.into()));
        assert_eq!(v["b"], Value::String("hello".to_owned()));
        assert_eq!(v["c"], Value::String("x y".to_owned()));
    }

    #[test]
    fn nested_map() {
        let v = parse_to_json("target:\n  module: \"p.dll\"\n  stealth: 2").unwrap();
        assert_eq!(v["target"]["module"], Value::String("p.dll".to_owned()));
        assert_eq!(v["target"]["stealth"], Value::Number(2i64.into()));
    }

    #[test]
    fn block_seq_of_maps() {
        let v = parse_to_json(
            "writes:\n  - address: \"a\"\n    trigger: once\n  - address: \"b\"\n    trigger: immediate",
        )
        .unwrap();
        let arr = v["writes"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["address"], Value::String("a".to_owned()));
        assert_eq!(arr[1]["trigger"], Value::String("immediate".to_owned()));
    }

    #[test]
    fn flow_map_and_seq() {
        let v = parse_to_json("x: { a: 1, b: \"two\" }\ny: [1, 2, 3]").unwrap();
        assert_eq!(v["x"]["a"], Value::Number(1i64.into()));
        assert_eq!(v["x"]["b"], Value::String("two".to_owned()));
        assert_eq!(v["y"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn nested_flow() {
        let v = parse_to_json("response: { status: 200, body: { status: \"active\" } }").unwrap();
        assert_eq!(v["response"]["status"], Value::Number(200i64.into()));
        assert_eq!(
            v["response"]["body"]["status"],
            Value::String("active".to_owned())
        );
    }

    #[test]
    fn comments_stripped() {
        let v = parse_to_json("# header\na: 1   # inline\nb: \"a # b\"").unwrap();
        assert_eq!(v["a"], Value::Number(1i64.into()));
        assert_eq!(v["b"], Value::String("a # b".to_owned()));
    }

    #[test]
    fn seq_item_with_nested_block() {
        let v = parse_to_json(
            "spoof:\n  - name: \"fake\"\n    struct:\n      size: 0x100\n      fields:\n        - { offset: 0x00, type: ptr }",
        )
        .unwrap();
        let s = &v["spoof"][0];
        assert_eq!(s["name"], Value::String("fake".to_owned()));
        assert_eq!(s["struct"]["size"], Value::Number(256u64.into()));
        assert_eq!(s["struct"]["fields"][0]["type"], Value::String("ptr".to_owned()));
    }

    #[test]
    fn plain_scalar_with_parens_and_quotes() {
        let v = parse_to_json("when: memory_write(\"structs.X.y\")").unwrap();
        assert_eq!(
            v["when"],
            Value::String("memory_write(\"structs.X.y\")".to_owned())
        );
    }
}
