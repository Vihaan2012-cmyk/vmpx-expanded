//! Interned (hash-consed) expression DAG.
//!
//! Every distinct subexpression is stored once and referred to by a small
//! `Ref` handle. Structural equality is therefore `Ref == Ref` (O(1)), and any
//! analysis can memoise on `Ref`, which is what keeps the simplifier and the
//! whole-program fixpoint polynomial instead of exploding on the shared
//! subexpressions that virtualisation and mutation produce.

use std::collections::HashMap;

/// A handle into a [`Dag`]. Equal handles denote the identical subexpression.
pub type Ref = u32;

/// Operand width in bytes (1, 2, 4, 8). Kept tiny so `Node` stays cheap to hash.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Width(pub u8);

impl Width {
    pub const W8: Width = Width(1);
    pub const W16: Width = Width(2);
    pub const W32: Width = Width(4);
    pub const W64: Width = Width(8);

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0 as u32 * 8
    }

    /// The low-`bits` mask (all ones for 64).
    #[must_use]
    pub const fn mask(self) -> u64 {
        if self.0 >= 8 {
            u64::MAX
        } else {
            (1u64 << (self.0 as u32 * 8)) - 1
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnOp {
    Not,
    Neg,
    Bswap,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ResizeOp {
    ZeroExtend,
    SignExtend,
    Truncate,
}

/// A node of the DAG. `Const` carries an already width-masked value so equal
/// constants intern to one handle.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Node {
    Const { w: Width, val: u64 },
    /// A named symbolic input (a register's block-entry value, a primitive).
    Input { w: Width, name: u32 },
    Unary { op: UnOp, w: Width, a: Ref },
    Bin { op: BinOp, w: Width, a: Ref, b: Ref },
    Resize { op: ResizeOp, w: Width, a: Ref },
    /// `cond ? t : f`, `cond` an 8-bit 0/1.
    Select { w: Width, cond: Ref, t: Ref, f: Ref },
    /// A memory read of `w` bytes at `addr`.
    Load { w: Width, addr: Ref },
    /// An opaque but deterministic value (unmodelled op / true primitive).
    Intrinsic { w: Width, name: u32, args: Vec<Ref> },
}

impl Node {
    #[must_use]
    pub fn width(&self) -> Width {
        match *self {
            Node::Const { w, .. }
            | Node::Input { w, .. }
            | Node::Unary { w, .. }
            | Node::Bin { w, .. }
            | Node::Resize { w, .. }
            | Node::Select { w, .. }
            | Node::Load { w, .. }
            | Node::Intrinsic { w, .. } => w,
        }
    }
}

/// The interning arena: the single owner of every expression node.
#[derive(Default)]
pub struct Dag {
    nodes: Vec<Node>,
    index: HashMap<Node, Ref>,
    strs: Vec<String>,
    str_index: HashMap<String, u32>,
}

impl Dag {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern a node, returning the handle of the (unique) stored copy.
    pub fn intern(&mut self, node: Node) -> Ref {
        if let Some(&r) = self.index.get(&node) {
            return r;
        }
        let r = u32::try_from(self.nodes.len()).expect("DAG node count overflow");
        self.nodes.push(node.clone());
        self.index.insert(node, r);
        r
    }

    #[must_use]
    pub fn node(&self, r: Ref) -> &Node {
        &self.nodes[r as usize]
    }

    #[must_use]
    pub fn width(&self, r: Ref) -> Width {
        self.node(r).width()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Intern a string name, returning its id.
    pub fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_index.get(s) {
            return id;
        }
        let id = u32::try_from(self.strs.len()).expect("string table overflow");
        self.strs.push(s.to_owned());
        self.str_index.insert(s.to_owned(), id);
        id
    }

    #[must_use]
    pub fn str_name(&self, id: u32) -> &str {
        &self.strs[id as usize]
    }

    // --- builders -----------------------------------------------------------

    pub fn konst(&mut self, w: Width, val: u64) -> Ref {
        self.intern(Node::Const { w, val: val & w.mask() })
    }

    pub fn input(&mut self, w: Width, name: &str) -> Ref {
        let name = self.intern_str(name);
        self.intern(Node::Input { w, name })
    }

    pub fn unary(&mut self, op: UnOp, a: Ref) -> Ref {
        let w = self.width(a);
        self.intern(Node::Unary { op, w, a })
    }

    pub fn bin(&mut self, op: BinOp, a: Ref, b: Ref) -> Ref {
        let w = self.width(a);
        self.intern(Node::Bin { op, w, a, b })
    }

    pub fn resize(&mut self, op: ResizeOp, w: Width, a: Ref) -> Ref {
        self.intern(Node::Resize { op, w, a })
    }

    pub fn select(&mut self, cond: Ref, t: Ref, f: Ref) -> Ref {
        let w = self.width(t);
        self.intern(Node::Select { w, cond, t, f })
    }

    pub fn load(&mut self, w: Width, addr: Ref) -> Ref {
        self.intern(Node::Load { w, addr })
    }

    pub fn intrinsic(&mut self, w: Width, name: &str, args: Vec<Ref>) -> Ref {
        let name = self.intern_str(name);
        self.intern(Node::Intrinsic { w, name, args })
    }

    /// The constant value of `r`, if it is a `Const`.
    #[must_use]
    pub fn as_const(&self, r: Ref) -> Option<u64> {
        match *self.node(r) {
            Node::Const { val, .. } => Some(val),
            _ => None,
        }
    }

    /// A compact, depth-bounded pretty-print of an expression (for diagnostics).
    #[must_use]
    pub fn dump(&self, r: Ref, depth: usize) -> String {
        if depth == 0 {
            return "…".to_owned();
        }
        match self.node(r) {
            Node::Const { val, w } => format!("{val:#x}:{}", w.bits()),
            Node::Input { name, .. } => self.str_name(*name).to_owned(),
            Node::Load { addr, w } => format!("load{}[{}]", w.bits(), self.dump(*addr, depth - 1)),
            Node::Bin { op, a, b, .. } => {
                format!("({} {op:?} {})", self.dump(*a, depth - 1), self.dump(*b, depth - 1))
            }
            Node::Unary { op, a, .. } => format!("{op:?}({})", self.dump(*a, depth - 1)),
            Node::Resize { op, a, w } => {
                format!("{op:?}{}({})", w.bits(), self.dump(*a, depth - 1))
            }
            Node::Select { cond, t, f, .. } => format!(
                "sel({}, {}, {})",
                self.dump(*cond, depth - 1),
                self.dump(*t, depth - 1),
                self.dump(*f, depth - 1)
            ),
            Node::Intrinsic { name, args, .. } => {
                format!("{}#{}", self.str_name(*name), args.len())
            }
        }
    }

    /// Count of distinct nodes reachable from `r` (DAG size, not tree size).
    #[must_use]
    pub fn reachable(&self, r: Ref) -> usize {
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![r];
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.node(x) {
                Node::Unary { a, .. } | Node::Resize { a, .. } => stack.push(*a),
                Node::Load { addr, .. } => stack.push(*addr),
                Node::Bin { a, b, .. } => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Node::Select { cond, t, f, .. } => {
                    stack.push(*cond);
                    stack.push(*t);
                    stack.push(*f);
                }
                Node::Intrinsic { args, .. } => stack.extend(args.iter().copied()),
                Node::Const { .. } | Node::Input { .. } => {}
            }
        }
        seen.len()
    }
}
