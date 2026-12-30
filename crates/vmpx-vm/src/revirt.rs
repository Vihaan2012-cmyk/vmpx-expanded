//! Re-virtualization lowering: turn a graft program (a sequence of VM operations)
//! into bytecode the *original* dispatcher executes.
//!
//! This is the handler-emit layer on top of the proven codec/stream encoder
//! ([`crate::decoder`]). It is generalisable: it is driven entirely by the
//! handler specs recovery produced for the target binary -- a graft names
//! *semantics* (Push, Add, MemoryStore, ...) and this module resolves each to a
//! concrete recovered handler and emits the key-threaded, dispatch-routed bytes.
//! Nothing is hardcoded to one sample.

use std::collections::{BTreeMap, HashMap};

use vmpx_pe::Va;

use crate::{
    RelativeDispatchState, RelativeThreadedCodec, VmHandlerDecodeSpec, VmHandlerSemantic,
};

/// An index from VM semantic to the recovered handlers that implement it, built
/// by inverting the per-binary handler-spec map. Lets a graft select a handler
/// by *what it does* rather than by address.
#[derive(Clone, Debug, Default)]
pub struct HandlerEmitTable {
    by_semantic: HashMap<VmHandlerSemantic, Vec<(Va, VmHandlerDecodeSpec)>>,
}

impl HandlerEmitTable {
    /// Build the emit table from the recovered `va -> spec` map (as produced by
    /// handler/codec recovery for this binary).
    #[must_use]
    pub fn from_specs(specs: &BTreeMap<Va, VmHandlerDecodeSpec>) -> Self {
        let mut by_semantic: HashMap<VmHandlerSemantic, Vec<(Va, VmHandlerDecodeSpec)>> =
            HashMap::new();
        for (va, spec) in specs {
            by_semantic.entry(spec.semantic).or_default().push((*va, spec.clone()));
        }
        // Prefer the highest-confidence handler for each semantic first.
        for handlers in by_semantic.values_mut() {
            handlers.sort_by(|a, b| b.1.confidence.cmp(&a.1.confidence).then(a.0.0.cmp(&b.0.0)));
        }
        Self { by_semantic }
    }

    /// The preferred recovered handler implementing `semantic`, if any.
    #[must_use]
    pub fn handler_for(&self, semantic: VmHandlerSemantic) -> Option<&(Va, VmHandlerDecodeSpec)> {
        self.by_semantic.get(&semantic).and_then(|handlers| handlers.first())
    }

    /// Every semantic the recovered handler set can emit.
    pub fn semantics(&self) -> impl Iterator<Item = VmHandlerSemantic> + '_ {
        self.by_semantic.keys().copied()
    }

    /// True if an inline-emittable handler exists for `semantic` (operand/dispatch
    /// recovered, dispatch not table-indexed).
    #[must_use]
    pub fn can_emit(&self, semantic: VmHandlerSemantic) -> bool {
        self.handler_for(semantic).is_some_and(|(_, spec)| spec.dispatch.table.is_none())
    }
}

/// One operation in a graft program: a VM semantic and its immediate operand (if
/// the handler consumes one).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GraftOp {
    pub semantic: VmHandlerSemantic,
    pub operand: Option<u64>,
}

impl GraftOp {
    #[must_use]
    pub fn new(semantic: VmHandlerSemantic, operand: Option<u64>) -> Self {
        Self { semantic, operand }
    }
}

/// Lower a graft program into bytecode the original dispatcher runs.
///
/// `start` fixes where the bytecode is placed (`vip`), the seed `rolling_key`,
/// and the first handler (`handler`); the first op's handler must match
/// `start.handler`. Each op routes to the next op's handler; the final op routes
/// to `exit_handler` (e.g. the recovered `VmExit` handler). Returns the emitted
/// bytes and the final dispatch state.
///
/// # Errors
///
/// If a semantic has no inline-emittable recovered handler, or a handler delta /
/// codec constraint rejects an instruction.
pub fn lower_graft(
    table: &HandlerEmitTable,
    start: RelativeDispatchState,
    ops: &[GraftOp],
    exit_handler: Va,
) -> Result<(Vec<u8>, RelativeDispatchState), String> {
    // Resolve every op up front so a missing handler fails before emitting.
    let resolved: Vec<(&GraftOp, Va, VmHandlerDecodeSpec)> = ops
        .iter()
        .map(|op| {
            let (va, spec) = table
                .handler_for(op.semantic)
                .ok_or_else(|| format!("no recovered handler for {:?}", op.semantic))?;
            if spec.dispatch.table.is_some() {
                return Err(format!(
                    "handler for {:?} uses table-indexed dispatch (not inline-emittable yet)",
                    op.semantic
                ));
            }
            Ok((op, *va, spec.clone()))
        })
        .collect::<Result<_, String>>()?;

    let mut bytes = Vec::new();
    let mut state = RelativeDispatchState { handler: start.handler, ..start };
    for i in 0..resolved.len() {
        let (op, va, spec) = &resolved[i];
        // The current handler is this op's handler; the dispatch routes to the next.
        state.handler = *va;
        let next = resolved.get(i + 1).map_or(exit_handler, |r| r.1);
        let emit = match &spec.operand {
            Some(operand_codec) => {
                let codec = RelativeThreadedCodec {
                    operand: operand_codec.clone(),
                    dispatch: spec.dispatch.clone(),
                };
                codec
                    .encode_operand_dispatch_inline(state, op.operand.unwrap_or(0), next)
                    .map_err(|e| e.to_string())?
            }
            None => spec
                .dispatch
                .encode_dispatch_inline(state, next)
                .map_err(|e| e.to_string())?,
        };
        bytes.extend_from_slice(&emit.bytes);
        state = emit.state_after;
    }
    Ok((bytes, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BitWidth, EffectKnowledge, KeyOperation, KeyedTransformCodec, RelativeDispatchCodec,
        Transform, TransformChain, TransformOp,
    };

    fn codec(width: BitWidth, xop: TransformOp) -> KeyedTransformCodec {
        KeyedTransformCodec {
            width,
            input_key_operation: Some(KeyOperation::Add),
            input_key_on_left: false,
            transforms: TransformChain { transforms: vec![Transform { op: xop, width, operand: 9 }] },
            update_key_operation: Some(KeyOperation::Xor),
        }
    }

    fn spec(semantic: VmHandlerSemantic, has_operand: bool) -> VmHandlerDecodeSpec {
        VmHandlerDecodeSpec {
            semantic,
            semantic_metadata: None,
            input_width: None,
            operation_width: None,
            resize: None,
            operand: has_operand.then(|| codec(BitWidth::W32, TransformOp::Xor)),
            dispatch: RelativeDispatchCodec { displacement: codec(BitWidth::W16, TransformOp::Add), table: None, absolute_base: None },
            handler_base: None,
            vsp_delta: None,
            flags_effect: EffectKnowledge::Unknown,
            confidence: 100,
        }
    }

    #[test]
    fn table_inverts_specs_and_resolves_by_semantic() {
        let mut specs = BTreeMap::new();
        specs.insert(Va(0x1000), spec(VmHandlerSemantic::ConstantPush, true));
        specs.insert(Va(0x1100), spec(VmHandlerSemantic::Add, false));
        let table = HandlerEmitTable::from_specs(&specs);
        assert_eq!(table.handler_for(VmHandlerSemantic::ConstantPush).unwrap().0, Va(0x1000));
        assert_eq!(table.handler_for(VmHandlerSemantic::Add).unwrap().0, Va(0x1100));
        assert!(table.handler_for(VmHandlerSemantic::MemoryStore).is_none());
        assert!(table.can_emit(VmHandlerSemantic::Add));
    }

    #[test]
    fn lowered_graft_routes_through_the_right_handlers() {
        // Two handlers: ConstantPush (with operand) -> Add (no operand) -> exit.
        let push = Va(0x1_4000_2000);
        let add = Va(0x1_4000_2200);
        let exit = Va(0x1_4000_2400);
        let mut specs = BTreeMap::new();
        specs.insert(push, spec(VmHandlerSemantic::ConstantPush, true));
        specs.insert(add, spec(VmHandlerSemantic::Add, false));
        let table = HandlerEmitTable::from_specs(&specs);

        let start = RelativeDispatchState { vip: Va(0x1_7000_0000), rolling_key: 0xCAFE_F00D_1234_5678, handler: push };
        let ops = [
            GraftOp::new(VmHandlerSemantic::ConstantPush, Some(0xDEAD_BEEF)),
            GraftOp::new(VmHandlerSemantic::Add, None),
        ];
        let (bytes, final_state) = lower_graft(&table, start, &ops, exit).expect("lower");
        assert!(!bytes.is_empty());
        // The stream ends routed at the exit handler, with VIP advanced past all bytes.
        assert_eq!(final_state.handler, exit);
        assert_eq!(final_state.vip, Va(0x1_7000_0000 + bytes.len() as u64));
    }

    #[test]
    fn missing_handler_is_an_error_not_a_panic() {
        let specs = BTreeMap::new();
        let table = HandlerEmitTable::from_specs(&specs);
        let start = RelativeDispatchState { vip: Va(0x1000), rolling_key: 0, handler: Va(0x1000) };
        let err = lower_graft(&table, start, &[GraftOp::new(VmHandlerSemantic::Add, None)], Va(0x2000)).unwrap_err();
        assert!(err.contains("no recovered handler"));
    }
}
