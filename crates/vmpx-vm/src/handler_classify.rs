//! Handler classification: map a VM handler's composed net effect (symbolic
//! register deltas + the surviving memory writes) to a structured
//! [`VmHandlerSemantic`] + operation width + immediate operand + VSP delta.
//!
//! This is the front half of the translation layer that lifts handler-table VMs
//! (Oreans/Themida, VMProtect) into a `VmCfg`: `handlerbody`-style symbolic
//! composition produces a [`NetEffect`]; `classify` turns it into the structured
//! per-handler semantic the decoded-CFG lifter consumes. Pure over `Expr` --
//! no disassembly or PE access -- so it is cheap and unit-testable.

use crate::{BinaryOp, BitWidth, EffectKnowledge, Expr, ExprKind, UnaryOp, VmHandlerSemantic};

/// Where a handler's data write lands in the VM machine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteTarget {
    /// VM data stack (VSP-relative) -- push/pop/arith results.
    VStack,
    /// A virtual register slot (context-relative).
    VRegister,
    /// Program memory (a guest address, not VM-internal state).
    Memory,
}

/// One surviving (last-write-wins) store the handler performs.
#[derive(Clone, Debug)]
pub struct NetWrite {
    pub target: WriteTarget,
    pub width: BitWidth,
    pub value: Expr,
}

/// A handler's composed net effect: the surviving data writes, the VSP advance,
/// and whether native flags were touched. Produced by symbolic composition of
/// the handler body (see the `handlerbody` example).
#[derive(Clone, Debug, Default)]
pub struct NetEffect {
    pub writes: Vec<NetWrite>,
    pub vsp_delta: Option<i64>,
    pub writes_flags: bool,
}

/// Structured classification of one handler -- the data the decoded-CFG lifter
/// needs (`DecodedVmInstruction`: semantic / operation_width / operand /
/// vsp_delta / flags_effect).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HandlerClass {
    pub semantic: VmHandlerSemantic,
    pub operation_width: Option<BitWidth>,
    /// Immediate baked into the handler (shift count / pushed constant), if any.
    pub operand: Option<u64>,
    pub vsp_delta: Option<i32>,
    pub flags_effect: EffectKnowledge,
    /// Heuristic confidence, 0..=100.
    pub confidence: u8,
}

/// Strip width-only wrappers (resize / low-extract / concat-low) to the inner
/// data expression, the way the opcode's "real" computation is read.
fn core(e: &Expr) -> &Expr {
    match &e.kind {
        ExprKind::Resize { value, .. }
        | ExprKind::Extract { value, .. } => core(value),
        ExprKind::Concat { low, .. } => core(low),
        _ => e,
    }
}

/// Any `Load` node anywhere in the tree (the handler reads VM state/memory).
fn has_load(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Load { .. } => true,
        ExprKind::Unary { value, .. }
        | ExprKind::Resize { value, .. }
        | ExprKind::Extract { value, .. } => has_load(value),
        ExprKind::Binary { left, right, .. } => has_load(left) || has_load(right),
        ExprKind::Concat { high, low } => has_load(high) || has_load(low),
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(has_load),
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
    }
}

fn const_of(e: &Expr) -> Option<u64> {
    match &core(e).kind {
        ExprKind::Const { value } => Some(*value),
        _ => None,
    }
}

fn is_not(e: &Expr) -> bool {
    matches!(&core(e).kind, ExprKind::Unary { op: UnaryOp::Not, .. })
}

fn binop_semantic(op: BinaryOp) -> VmHandlerSemantic {
    use VmHandlerSemantic as S;
    match op {
        BinaryOp::Add => S::Add,
        BinaryOp::Sub => S::Sub,
        BinaryOp::Mul => S::Mul,
        BinaryOp::Xor => S::Xor,
        BinaryOp::And => S::And,
        BinaryOp::Or => S::Or,
        BinaryOp::Shl => S::ShiftLeft,
        BinaryOp::Shr => S::ShiftRightLogical,
        BinaryOp::Sar => S::ShiftRightArithmetic,
        BinaryOp::Rol => S::RotateLeft,
        BinaryOp::Ror => S::RotateRight,
    }
}

/// Classify the value written by the "operation" store (one that reads VM
/// state). Returns the semantic, any immediate operand, and a confidence.
fn classify_value(v: &Expr, target: WriteTarget) -> (VmHandlerSemantic, Option<u64>, u8) {
    use VmHandlerSemantic as S;
    let c = core(v);
    match &c.kind {
        ExprKind::Binary { op, left, right } => {
            let (l, r) = (core(left), core(right));
            // NOR = ~a & ~b ; NAND = ~a | ~b
            if matches!(op, BinaryOp::And) && is_not(l) && is_not(r) {
                return (S::Nor, None, 90);
            }
            if matches!(op, BinaryOp::Or) && is_not(l) && is_not(r) {
                return (S::Nand, None, 90);
            }
            let sem = binop_semantic(*op);
            // shift/rotate by a constant count
            if matches!(op, BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sar | BinaryOp::Rol | BinaryOp::Ror)
            {
                if let Some(k) = const_of(r) {
                    return (sem, Some(k), 90);
                }
            }
            match (has_load(l), has_load(r)) {
                (true, true) => (sem, None, 90),             // reg op reg
                (true, false) => (sem, const_of(r), 85),     // reg op imm
                (false, true) => (sem, const_of(l), 85),     // imm op reg
                (false, false) => (S::ConstantPush, const_of(c), 60),
            }
        }
        ExprKind::Unary { op, value } => {
            if has_load(value) {
                match op {
                    UnaryOp::Not => (S::Not, None, 90),
                    UnaryOp::Neg => (S::Neg, None, 90),
                }
            } else {
                (S::ConstantPush, None, 40)
            }
        }
        ExprKind::Load { .. } => {
            // a pure copy of a loaded value -- the target decides the opcode
            let sem = match target {
                WriteTarget::VStack => S::Push,
                WriteTarget::VRegister => S::VirtualRegisterWrite,
                WriteTarget::Memory => S::MemoryStore,
            };
            (sem, None, 80)
        }
        ExprKind::Const { value } => (S::ConstantPush, Some(*value), 85),
        _ => (S::Unknown, None, 10),
    }
}

/// Prefer a VStack operation write, then VRegister, then Memory.
fn target_rank(t: WriteTarget) -> u8 {
    match t {
        WriteTarget::VStack => 0,
        WriteTarget::VRegister => 1,
        WriteTarget::Memory => 2,
    }
}

/// Classify a handler from its composed net effect.
#[must_use]
pub fn classify(effect: &NetEffect) -> HandlerClass {
    let flags_effect = if effect.writes_flags {
        EffectKnowledge::Modified
    } else {
        EffectKnowledge::Preserved
    };
    let vsp_delta = effect.vsp_delta.and_then(|d| i32::try_from(d).ok());

    // 1. The operation write: a store whose value reads VM state. Prefer the
    //    stack result (the dominant VM op shape).
    if let Some(w) = effect
        .writes
        .iter()
        .filter(|w| has_load(&w.value))
        .min_by_key(|w| target_rank(w.target))
    {
        let (semantic, operand, confidence) = classify_value(&w.value, w.target);
        return HandlerClass {
            semantic,
            operation_width: Some(w.width),
            operand,
            vsp_delta,
            flags_effect,
            confidence,
        };
    }

    // 2. A constant pushed to the stack (no load, pure immediate).
    if let Some(w) = effect
        .writes
        .iter()
        .find(|w| w.target == WriteTarget::VStack && const_of(&w.value).is_some())
    {
        return HandlerClass {
            semantic: VmHandlerSemantic::ConstantPush,
            operation_width: Some(w.width),
            operand: const_of(&w.value),
            vsp_delta,
            flags_effect,
            confidence: 80,
        };
    }

    // 3. No data write: a pure stack adjust, else VM-internal dispatch.
    if effect.writes.is_empty() && effect.vsp_delta.unwrap_or(0) != 0 {
        return HandlerClass {
            semantic: VmHandlerSemantic::StackAdjust,
            operation_width: None,
            operand: effect.vsp_delta.map(|d| d as u64),
            vsp_delta,
            flags_effect,
            confidence: 85,
        };
    }

    HandlerClass {
        semantic: VmHandlerSemantic::Dispatch,
        operation_width: None,
        operand: None,
        vsp_delta,
        flags_effect,
        confidence: 20,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(w: BitWidth, addr_name: &str) -> Expr {
        Expr::load(w, Expr::register(BitWidth::W64, addr_name))
    }
    fn vstack(width: BitWidth, value: Expr) -> NetWrite {
        NetWrite { target: WriteTarget::VStack, width, value }
    }

    #[test]
    fn add_of_two_loads_is_add() {
        let v = Expr::binary(
            BinaryOp::Add,
            load(BitWidth::W32, "a"),
            load(BitWidth::W32, "b"),
        )
        .unwrap();
        let eff = NetEffect {
            writes: vec![vstack(BitWidth::W32, v)],
            vsp_delta: Some(-8),
            writes_flags: true,
        };
        let c = classify(&eff);
        assert_eq!(c.semantic, VmHandlerSemantic::Add);
        assert_eq!(c.operation_width, Some(BitWidth::W32));
        assert_eq!(c.flags_effect, EffectKnowledge::Modified);
        assert_eq!(c.vsp_delta, Some(-8));
    }

    #[test]
    fn xor_with_immediate_carries_operand() {
        let v = Expr::binary(
            BinaryOp::Xor,
            load(BitWidth::W64, "a"),
            Expr::constant(BitWidth::W64, 0x7a3f_d538),
        )
        .unwrap();
        let c = classify(&NetEffect {
            writes: vec![vstack(BitWidth::W64, v)],
            vsp_delta: Some(0),
            writes_flags: false,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::Xor);
        assert_eq!(c.operand, Some(0x7a3f_d538));
    }

    #[test]
    fn shift_by_constant() {
        let v = Expr::binary(
            BinaryOp::Shl,
            load(BitWidth::W32, "a"),
            Expr::constant(BitWidth::W32, 3),
        )
        .unwrap();
        let c = classify(&NetEffect {
            writes: vec![vstack(BitWidth::W32, v)],
            vsp_delta: None,
            writes_flags: true,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::ShiftLeft);
        assert_eq!(c.operand, Some(3));
    }

    #[test]
    fn nor_pattern() {
        let v = Expr::binary(
            BinaryOp::And,
            Expr::unary(UnaryOp::Not, load(BitWidth::W32, "a")),
            Expr::unary(UnaryOp::Not, load(BitWidth::W32, "b")),
        )
        .unwrap();
        let c = classify(&NetEffect {
            writes: vec![vstack(BitWidth::W32, v)],
            vsp_delta: Some(8),
            writes_flags: true,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::Nor);
    }

    #[test]
    fn pure_load_to_stack_is_push() {
        let c = classify(&NetEffect {
            writes: vec![vstack(BitWidth::W64, load(BitWidth::W64, "src"))],
            vsp_delta: Some(-8),
            writes_flags: false,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::Push);
    }

    #[test]
    fn constant_push() {
        let c = classify(&NetEffect {
            writes: vec![vstack(BitWidth::W64, Expr::constant(BitWidth::W64, 0x1234))],
            vsp_delta: Some(-8),
            writes_flags: false,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::ConstantPush);
        assert_eq!(c.operand, Some(0x1234));
    }

    #[test]
    fn pure_stack_adjust() {
        let c = classify(&NetEffect {
            writes: vec![],
            vsp_delta: Some(0x38),
            writes_flags: false,
        });
        assert_eq!(c.semantic, VmHandlerSemantic::StackAdjust);
        assert_eq!(c.vsp_delta, Some(0x38));
    }
}
