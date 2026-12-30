use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use thiserror::Error;
use vmpx_pe::{PeImage, Va};

use crate::{
    BitWidth, BytecodeDirection, EffectKnowledge, ResizeOp, TransformChain, TransformError,
    VmHandlerSemantic, VmSemanticMetadata,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyOperation {
    Add,
    Sub,
    Xor,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct KeyedTransformCodec {
    pub width: BitWidth,
    pub input_key_operation: Option<KeyOperation>,
    pub input_key_on_left: bool,
    pub transforms: TransformChain,
    pub update_key_operation: Option<KeyOperation>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct KeyedDecodeResult {
    pub encoded: u64,
    pub decoded: u64,
    pub key_before: u64,
    pub key_after: u64,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub struct RelativeDispatchState {
    pub vip: Va,
    pub rolling_key: u64,
    pub handler: Va,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DecodedOperandDispatch {
    pub state_before: RelativeDispatchState,
    pub encoded_operand: Vec<u8>,
    pub operand: u64,
    pub key_after_operand: u64,
    pub encoded_displacement: Vec<u8>,
    pub displacement: u64,
    pub signed_displacement: i64,
    pub state_after: RelativeDispatchState,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DecodedDispatch {
    pub state_before: RelativeDispatchState,
    pub encoded_displacement: Vec<u8>,
    pub displacement: u64,
    pub signed_displacement: i64,
    pub state_after: RelativeDispatchState,
}

/// Table-indexed keyless dispatch (VMProtect 3.x "Compact").
///
/// The opcode is read raw from `[vip]` (no rolling-key transform) and used to
/// index a static table of signed relative entries:
/// `handler = table_base + sext_entry(read_entry([table_base + opcode*stride]))`.
/// `table_base` is the dispatch anchor; when a native `lea` established it
/// statically it is recorded here, otherwise the decode uses the dispatch
/// state's handler as the table base (supplied as a handler anchor).
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct TableIndexedDispatch {
    pub opcode_width: BitWidth,
    pub entry_width: BitWidth,
    pub stride: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table_base: Option<Va>,
    /// Keyed-table-indexed dispatch (VMProtect protecting itself): the table
    /// entry is transformed with the rolling key before it updates the handler,
    /// unlike the keyless table dispatch (`None`). See `decode_table_indexed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyed: Option<KeyedTransformCodec>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct RelativeDispatchCodec {
    pub displacement: KeyedTransformCodec,
    /// Present for table-indexed keyless dispatch; `None` is inline threaded
    /// dispatch whose token is read and keyed directly at `[vip]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<TableIndexedDispatch>,
    /// Absolute-base dispatch: the next handler is `absolute_base + signed(disp)`
    /// recomputed from a FIXED base each step, not `handler += disp` accumulated.
    /// Set when the native tail resets the handler register to a constant before
    /// adding the decoded token (voices38: `lea rbx,[K]; adc rbx,rbp; add rax,rbx;
    /// jmp rax` with a constant rax). `None` keeps the accumulating relative model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absolute_base: Option<Va>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct RelativeThreadedCodec {
    pub operand: KeyedTransformCodec,
    pub dispatch: RelativeDispatchCodec,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VmHandlerDecodeSpec {
    pub semantic: VmHandlerSemantic,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_metadata: Option<VmSemanticMetadata>,
    pub input_width: Option<BitWidth>,
    pub operation_width: Option<BitWidth>,
    pub resize: Option<ResizeOp>,
    pub operand: Option<KeyedTransformCodec>,
    pub dispatch: RelativeDispatchCodec,
    /// Optional static handler anchor established by this native handler
    /// before decoding its relative dispatch token.
    pub handler_base: Option<Va>,
    pub vsp_delta: Option<i32>,
    pub flags_effect: EffectKnowledge,
    pub confidence: u8,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DecodedVmInstruction {
    pub state_before: RelativeDispatchState,
    pub encoded_bytes: Vec<u8>,
    pub semantic: VmHandlerSemantic,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_metadata: Option<VmSemanticMetadata>,
    pub input_width: Option<BitWidth>,
    pub operation_width: Option<BitWidth>,
    pub resize: Option<ResizeOp>,
    pub operand: Option<u64>,
    pub vsp_delta: Option<i32>,
    pub flags_effect: EffectKnowledge,
    pub confidence: u8,
    pub state_after: RelativeDispatchState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearDecodeStop {
    MissingHandlerSpec,
    ControlFlowBoundary,
    InvalidHandlerAddress,
    NativeHandlerError,
    BytecodeError,
    RepeatedState,
    InstructionLimit,
    /// The caller's wall-clock budget ran out mid-stream. The decoded prefix is
    /// sound; the suffix is simply unknown, so the block is incomplete. Only the
    /// cached, walker-driven decode can report this -- the plain entry points
    /// pass no deadline and can never produce it.
    Deadline,
    /// The virtual instruction pointer left the section that held the initial
    /// bytecode. Protector bytecode is confined to one section per profile, so
    /// escaping it proves the decoder state has drifted and the decoded suffix
    /// must not be trusted.
    BytecodeSectionEscape,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct LinearVmDecodeReport {
    pub schema_version: u32,
    pub instructions: Vec<DecodedVmInstruction>,
    pub final_state: RelativeDispatchState,
    pub cumulative_vsp_delta: Option<i64>,
    pub stop_reason: LinearDecodeStop,
    pub unresolved_handler: Option<Va>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum BytecodeDecodeError {
    #[error("bytecode address {va} is invalid: {message}")]
    Address { va: Va, message: String },

    #[error("bytecode address {va} is not file-backed: {message}")]
    Unmapped { va: Va, message: String },

    #[error("transform chain contains {actual:?}, expected {expected:?}")]
    TransformWidth {
        expected: BitWidth,
        actual: BitWidth,
    },

    #[error("bytecode direction {direction:?} is not concretely decodable")]
    Direction { direction: BytecodeDirection },

    #[error(transparent)]
    Transform(#[from] TransformError),
}

impl KeyedTransformCodec {
    /// Decodes one value and applies its partial-width rolling-key update.
    ///
    /// # Errors
    ///
    /// Rejects transform chains with inconsistent widths or unsupported
    /// operations.
    pub fn decode(
        &self,
        encoded: u64,
        rolling_key: u64,
    ) -> Result<KeyedDecodeResult, BytecodeDecodeError> {
        for transform in &self.transforms.transforms {
            if transform.width != self.width {
                return Err(BytecodeDecodeError::TransformWidth {
                    expected: self.width,
                    actual: transform.width,
                });
            }
        }
        let key_low = self.width.truncate(rolling_key);
        let encoded = self.width.truncate(encoded);
        let mixed = self.input_key_operation.map_or(encoded, |operation| {
            if self.input_key_on_left {
                apply_key_operation(operation, key_low, encoded, self.width)
            } else {
                apply_key_operation(operation, encoded, key_low, self.width)
            }
        });
        let decoded = self.transforms.apply(mixed)?;
        let key_after = self.update_key_operation.map_or(rolling_key, |operation| {
            let updated_low = apply_key_operation(operation, key_low, decoded, self.width);
            (rolling_key & !self.width.mask()) | updated_low
        });
        Ok(KeyedDecodeResult {
            encoded,
            decoded,
            key_before: rolling_key,
            key_after,
        })
    }

    /// Re-encodes one value: the exact inverse of [`Self::decode`]. Given the
    /// `decoded` operand and the `rolling_key` in effect, returns the `encoded`
    /// bytes-value the decoder would read and the identical `key_after` roll.
    ///
    /// This is the core of re-virtualization: emit bytecode the *original*
    /// dispatcher consumes. It is generalisable -- it inverts whatever codec the
    /// recovery produced for this binary, with nothing hardcoded.
    ///
    /// # Errors
    ///
    /// Rejects transform chains with inconsistent widths or unsupported
    /// operations (same as [`Self::decode`]).
    pub fn encode(
        &self,
        decoded: u64,
        rolling_key: u64,
    ) -> Result<KeyedDecodeResult, BytecodeDecodeError> {
        for transform in &self.transforms.transforms {
            if transform.width != self.width {
                return Err(BytecodeDecodeError::TransformWidth {
                    expected: self.width,
                    actual: transform.width,
                });
            }
        }
        let key_low = self.width.truncate(rolling_key);
        let decoded = self.width.truncate(decoded);
        // Invert the transform chain: decode does `decoded = transforms.apply(mixed)`.
        let mixed = self.transforms.inverse().apply(decoded)?;
        // Invert the input key-mix to recover the encoded value.
        let encoded = match self.input_key_operation {
            None => mixed,
            Some(operation) => invert_input_mix(operation, self.input_key_on_left, mixed, key_low, self.width),
        };
        let encoded = self.width.truncate(encoded);
        // The key update is defined in terms of `decoded`, identical to decode.
        let key_after = self.update_key_operation.map_or(rolling_key, |operation| {
            let updated_low = apply_key_operation(operation, key_low, decoded, self.width);
            (rolling_key & !self.width.mask()) | updated_low
        });
        Ok(KeyedDecodeResult {
            encoded,
            decoded,
            key_before: rolling_key,
            key_after,
        })
    }
}

/// Recover the `encoded` operand from `mixed = op(.., ..)` where one side was the
/// key and the other the encoded value -- the inverse of the decode input-mix.
fn invert_input_mix(
    operation: KeyOperation,
    key_on_left: bool,
    mixed: u64,
    key_low: u64,
    width: BitWidth,
) -> u64 {
    let value = match operation {
        // Commutative: mixed = encoded + key_low  ->  encoded = mixed - key_low.
        KeyOperation::Add => mixed.wrapping_sub(key_low),
        // Self-inverse.
        KeyOperation::Xor => mixed ^ key_low,
        KeyOperation::Sub => {
            if key_on_left {
                // mixed = key_low - encoded  ->  encoded = key_low - mixed.
                key_low.wrapping_sub(mixed)
            } else {
                // mixed = encoded - key_low  ->  encoded = mixed + key_low.
                mixed.wrapping_add(key_low)
            }
        }
    };
    width.truncate(value)
}

/// One emitted VM instruction: the bytecode bytes written at the VIP, and the
/// dispatch state after executing it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmittedInstruction {
    pub bytes: Vec<u8>,
    pub state_after: RelativeDispatchState,
}

/// Little-endian bytes of `value` at `width`.
fn le_width_bytes(value: u64, width: BitWidth) -> Vec<u8> {
    value.to_le_bytes()[..width.bytes() as usize].to_vec()
}

/// Emit a sequence of inline-threaded instructions, threading VIP + rolling key
/// through each. Every step is `(operand_value, target_handler)`. Returns the
/// concatenated bytecode and the final dispatch state. This is the inverse of
/// [`decode_linear_vm_stream`] for the inline-threaded form -- the stream level
/// of re-virtualization.
///
/// # Errors
///
/// Propagates any per-instruction emit error (table dispatch, out-of-range
/// handler delta, codec width mismatch).
pub fn encode_inline_vm_stream(
    codec: &RelativeThreadedCodec,
    start: RelativeDispatchState,
    steps: &[(u64, Va)],
) -> Result<(Vec<u8>, RelativeDispatchState), BytecodeDecodeError> {
    let mut bytes = Vec::new();
    let mut state = start;
    for &(operand_value, target) in steps {
        let emit = codec.encode_operand_dispatch_inline(state, operand_value, target)?;
        bytes.extend_from_slice(&emit.bytes);
        state = emit.state_after;
    }
    Ok((bytes, state))
}

impl RelativeThreadedCodec {
    /// Emit one inline-threaded VM instruction (operand + signed relative dispatch)
    /// that decodes back to `operand_value` and routes the handler to
    /// `target_handler`. Ascending stream. This is the exact inverse of
    /// [`Self::decode_operand_dispatch`]; it is generalisable -- it uses whatever
    /// codecs recovery produced for this binary, nothing hardcoded.
    ///
    /// # Errors
    ///
    /// Rejects table-indexed dispatch (not an inline-emittable form) and a
    /// handler delta that does not fit the displacement width.
    pub fn encode_operand_dispatch_inline(
        &self,
        state: RelativeDispatchState,
        operand_value: u64,
        target_handler: Va,
    ) -> Result<EmittedInstruction, BytecodeDecodeError> {
        if self.dispatch.table.is_some() {
            return Err(BytecodeDecodeError::Address {
                va: state.handler,
                message: "table-indexed dispatch is not inline-emittable".to_owned(),
            });
        }
        // Operand: emit the bytes the decoder will read back to `operand_value`.
        let op = self.operand.encode(operand_value, state.rolling_key)?;
        let mut bytes = le_width_bytes(op.encoded, self.operand.width);

        // Dispatch: choose a displacement that routes handler -> target_handler.
        let disp_width = self.dispatch.displacement.width;
        let signed = i64::try_from(i128::from(target_handler.0) - i128::from(state.handler.0))
            .map_err(|_| BytecodeDecodeError::Address {
                va: target_handler,
                message: "handler delta exceeds i64".to_owned(),
            })?;
        let disp_value = disp_width.truncate(signed as u64);
        if sign_extend_to_i64(disp_value, disp_width) != signed {
            return Err(BytecodeDecodeError::Address {
                va: target_handler,
                message: format!("handler delta {signed} does not fit {disp_width:?} displacement"),
            });
        }
        let disp = self.dispatch.displacement.encode(disp_value, op.key_after)?;
        bytes.extend(le_width_bytes(disp.encoded, disp_width));

        let advance = u64::from(self.operand.width.bytes() + disp_width.bytes());
        let state_after = RelativeDispatchState {
            vip: Va(state.vip.0.wrapping_add(advance)),
            rolling_key: disp.key_after,
            handler: target_handler,
        };
        Ok(EmittedInstruction { bytes, state_after })
    }

    /// Decodes one operand followed by a signed relative dispatch token.
    ///
    /// # Errors
    ///
    /// Returns a structured error for unmapped bytecode, address overflow,
    /// inconsistent transform widths, or unsupported transforms.
    pub fn decode_operand_dispatch(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
    ) -> Result<DecodedOperandDispatch, BytecodeDecodeError> {
        self.decode_operand_dispatch_direction(pe, state, BytecodeDirection::Ascending)
    }

    /// Decodes an operand and dispatch token using a proven VM bytecode
    /// direction. Descending streams pre-decrement VIP before each read.
    ///
    /// # Errors
    ///
    /// Returns a structured error for unknown/state-dependent directions or
    /// the same address/transform failures as [`Self::decode_operand_dispatch`].
    pub fn decode_operand_dispatch_direction(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
        direction: BytecodeDirection,
    ) -> Result<DecodedOperandDispatch, BytecodeDecodeError> {
        let (operand_address, displacement_vip) =
            consume_vip(state.vip, self.operand.width, direction)?;
        let encoded_operand = read_bytes(pe, operand_address, self.operand.width.bytes())?;
        let operand_value = little_endian_value(&encoded_operand);
        let operand = self.operand.decode(operand_value, state.rolling_key)?;
        let dispatch = self.dispatch.decode_direction(
            pe,
            RelativeDispatchState {
                vip: displacement_vip,
                rolling_key: operand.key_after,
                handler: state.handler,
            },
            direction,
        )?;
        Ok(DecodedOperandDispatch {
            state_before: state,
            encoded_operand,
            operand: operand.decoded,
            key_after_operand: operand.key_after,
            encoded_displacement: dispatch.encoded_displacement,
            displacement: dispatch.displacement,
            signed_displacement: dispatch.signed_displacement,
            state_after: dispatch.state_after,
        })
    }
}

impl TableIndexedDispatch {
    /// Emit the opcode that routes a *keyless* table-indexed dispatch to
    /// `target_handler`. The table is static data (`table_bytes` starting at
    /// `table_base`); we scan it for the opcode whose entry's sign-extended
    /// displacement lands on the target, and emit that opcode. Inverse of the
    /// keyless path of [`RelativeDispatchCodec::decode_table_indexed`].
    ///
    /// This covers VMProtect 3.x "Compact" dispatch. (Keyed tables -- the
    /// self-protection case -- are key-state dependent and handled separately.)
    ///
    /// # Errors
    /// If this is a keyed table, or no opcode in the table routes to the target.
    pub fn encode_keyless(
        &self,
        table_bytes: &[u8],
        table_base: Va,
        state: RelativeDispatchState,
        target_handler: Va,
    ) -> Result<EmittedInstruction, BytecodeDecodeError> {
        if self.keyed.is_some() {
            return Err(BytecodeDecodeError::Address {
                va: table_base,
                message: "keyed table dispatch is not keyless-emittable".to_owned(),
            });
        }
        let stride = self.stride as usize;
        let ew = self.entry_width.bytes() as usize;
        if stride == 0 || ew == 0 {
            return Err(BytecodeDecodeError::Address { va: table_base, message: "zero stride/entry width".to_owned() });
        }
        let want = i64::try_from(i128::from(target_handler.0) - i128::from(table_base.0))
            .map_err(|_| BytecodeDecodeError::Address { va: target_handler, message: "target delta exceeds i64".to_owned() })?;
        let max_opcode = table_bytes.len() / stride;
        for opcode in 0..max_opcode {
            let off = opcode * stride;
            let Some(entry) = table_bytes.get(off..off + ew) else { break };
            let disp = sign_extend_to_i64(little_endian_value(entry), self.entry_width);
            if disp == want {
                let opcode_u = opcode as u64;
                // The opcode must be representable in the opcode width.
                if self.opcode_width.truncate(opcode_u) != opcode_u {
                    continue;
                }
                let state_after = RelativeDispatchState {
                    vip: Va(state.vip.0.wrapping_add(u64::from(self.opcode_width.bytes()))),
                    rolling_key: state.rolling_key, // keyless: unchanged
                    handler: target_handler,
                };
                return Ok(EmittedInstruction {
                    bytes: le_width_bytes(opcode_u, self.opcode_width),
                    state_after,
                });
            }
        }
        Err(BytecodeDecodeError::Address {
            va: target_handler,
            message: format!("no table opcode routes to target (delta {want})"),
        })
    }
}

impl RelativeDispatchCodec {
    /// Emit a signed relative dispatch token (no operand) routing the handler to
    /// `target_handler`. Inline form only. Inverse of the `table == None` path of
    /// [`Self::decode_direction`].
    ///
    /// # Errors
    ///
    /// Rejects table-indexed dispatch and a handler delta that does not fit the
    /// displacement width.
    pub fn encode_dispatch_inline(
        &self,
        state: RelativeDispatchState,
        target_handler: Va,
    ) -> Result<EmittedInstruction, BytecodeDecodeError> {
        if self.table.is_some() {
            return Err(BytecodeDecodeError::Address {
                va: state.handler,
                message: "table-indexed dispatch is not inline-emittable".to_owned(),
            });
        }
        let disp_width = self.displacement.width;
        let dispatch_base = self.absolute_base.unwrap_or(state.handler);
        let signed = i64::try_from(i128::from(target_handler.0) - i128::from(dispatch_base.0))
            .map_err(|_| BytecodeDecodeError::Address { va: target_handler, message: "handler delta exceeds i64".to_owned() })?;
        let disp_value = disp_width.truncate(signed as u64);
        if sign_extend_to_i64(disp_value, disp_width) != signed {
            return Err(BytecodeDecodeError::Address {
                va: target_handler,
                message: format!("handler delta {signed} does not fit {disp_width:?} displacement"),
            });
        }
        let disp = self.displacement.encode(disp_value, state.rolling_key)?;
        let state_after = RelativeDispatchState {
            vip: Va(state.vip.0.wrapping_add(u64::from(disp_width.bytes()))),
            rolling_key: disp.key_after,
            handler: target_handler,
        };
        Ok(EmittedInstruction { bytes: le_width_bytes(disp.encoded, disp_width), state_after })
    }

    /// Decodes a signed relative dispatch token without a semantic operand.
    ///
    /// # Errors
    ///
    /// Returns a structured error for unmapped bytecode, address overflow,
    /// inconsistent transform widths, or unsupported transforms.
    pub fn decode(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
    ) -> Result<DecodedDispatch, BytecodeDecodeError> {
        self.decode_direction(pe, state, BytecodeDirection::Ascending)
    }

    /// Decodes a dispatch token using a proven VM bytecode direction.
    ///
    /// # Errors
    ///
    /// Returns a structured error for unknown/state-dependent directions or
    /// the same address/transform failures as [`Self::decode`].
    pub fn decode_direction(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
        direction: BytecodeDirection,
    ) -> Result<DecodedDispatch, BytecodeDecodeError> {
        if let Some(table) = &self.table {
            return self.decode_table_indexed(pe, state, direction, table);
        }
        let (displacement_address, vip) =
            consume_vip(state.vip, self.displacement.width, direction)?;
        let encoded_displacement =
            read_bytes(pe, displacement_address, self.displacement.width.bytes())?;
        let displacement_value = little_endian_value(&encoded_displacement);
        let displacement = self
            .displacement
            .decode(displacement_value, state.rolling_key)?;
        let signed_displacement = sign_extend_to_i64(displacement.decoded, self.displacement.width);
        // Absolute-base dispatch recomputes the handler from a fixed base each step
        // (the native tail reset the handler register to a constant); the default
        // relative model accumulates from the current handler.
        let dispatch_base = self.absolute_base.unwrap_or(state.handler);
        let handler = dispatch_base
            .checked_add_signed(signed_displacement)
            .ok_or_else(|| BytecodeDecodeError::Address {
                va: dispatch_base,
                message: "relative handler target overflows".to_owned(),
            })?;
        Ok(DecodedDispatch {
            state_before: state,
            encoded_displacement,
            displacement: displacement.decoded,
            signed_displacement,
            state_after: RelativeDispatchState {
                vip,
                rolling_key: displacement.key_after,
                handler,
            },
        })
    }

    fn decode_table_indexed(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
        direction: BytecodeDirection,
        table: &TableIndexedDispatch,
    ) -> Result<DecodedDispatch, BytecodeDecodeError> {
        // The opcode byte is the only stream-consuming read; the table entry is
        // static data addressed by the table base, not the VIP.
        let (opcode_address, vip) = consume_vip(state.vip, table.opcode_width, direction)?;
        let encoded_opcode = read_bytes(pe, opcode_address, table.opcode_width.bytes())?;
        let opcode = little_endian_value(&encoded_opcode);
        let table_base = table.table_base.unwrap_or(state.handler);
        let entry_offset = opcode.checked_mul(u64::from(table.stride)).ok_or_else(|| {
            BytecodeDecodeError::Address {
                va: table_base,
                message: "dispatch table index overflows".to_owned(),
            }
        })?;
        let entry_address =
            table_base
                .checked_add(entry_offset)
                .ok_or_else(|| BytecodeDecodeError::Address {
                    va: table_base,
                    message: "dispatch table entry address overflows".to_owned(),
                })?;
        let encoded_entry = read_bytes(pe, entry_address, table.entry_width.bytes())?;
        let entry_value = little_endian_value(&encoded_entry);
        // Keyless table dispatch uses the raw entry; a keyed table (VMProtect's
        // self-protection) transforms the entry with the rolling key first, and
        // threads the updated key forward.
        let (displacement_value, rolling_key_after) = match &table.keyed {
            None => (entry_value, state.rolling_key),
            Some(codec) => {
                let decoded = codec.decode(entry_value, state.rolling_key)?;
                (decoded.decoded, decoded.key_after)
            }
        };
        let displacement_width = table.keyed.as_ref().map_or(table.entry_width, |c| c.width);
        let signed_displacement = sign_extend_to_i64(displacement_value, displacement_width);
        let handler = table_base
            .checked_add_signed(signed_displacement)
            .ok_or_else(|| BytecodeDecodeError::Address {
                va: table_base,
                message: "table-indexed handler target overflows".to_owned(),
            })?;
        Ok(DecodedDispatch {
            state_before: state,
            encoded_displacement: encoded_opcode,
            displacement: displacement_value,
            signed_displacement,
            state_after: RelativeDispatchState {
                vip,
                rolling_key: rolling_key_after,
                handler,
            },
        })
    }
}

impl VmHandlerDecodeSpec {
    /// Decodes one semantic VM instruction using a recovered handler codec.
    ///
    /// # Errors
    ///
    /// Propagates structured bytecode and transform errors.
    pub fn decode(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
    ) -> Result<DecodedVmInstruction, BytecodeDecodeError> {
        self.decode_direction(pe, state, BytecodeDirection::Ascending)
    }

    /// Decodes one semantic VM instruction using a proven bytecode direction.
    ///
    /// # Errors
    ///
    /// Propagates structured direction, bytecode, and transform errors.
    pub fn decode_direction(
        &self,
        pe: &PeImage<'_>,
        state: RelativeDispatchState,
        direction: BytecodeDirection,
    ) -> Result<DecodedVmInstruction, BytecodeDecodeError> {
        let dispatch_state = RelativeDispatchState {
            handler: self.handler_base.unwrap_or(state.handler),
            ..state
        };
        let (encoded_bytes, operand, state_after) = if let Some(operand_codec) = &self.operand {
            let decoded = RelativeThreadedCodec {
                operand: operand_codec.clone(),
                dispatch: self.dispatch.clone(),
            }
            .decode_operand_dispatch_direction(pe, dispatch_state, direction)?;
            let mut bytes = decoded.encoded_operand;
            bytes.extend_from_slice(&decoded.encoded_displacement);
            (bytes, Some(decoded.operand), decoded.state_after)
        } else {
            let decoded = self
                .dispatch
                .decode_direction(pe, dispatch_state, direction)?;
            (decoded.encoded_displacement, None, decoded.state_after)
        };
        Ok(DecodedVmInstruction {
            state_before: state,
            encoded_bytes,
            semantic: self.semantic,
            semantic_metadata: self.semantic_metadata.clone(),
            input_width: self.input_width,
            operation_width: self.operation_width,
            resize: self.resize,
            operand,
            vsp_delta: self.vsp_delta,
            flags_effect: self.flags_effect,
            confidence: self.confidence,
            state_after,
        })
    }
}

/// Decodes a straight-line VM stream until an unresolved handler, repeated
/// complete decoder state, or caller-provided instruction limit.
///
/// The handler map is deliberately external: native handler analysis must
/// recover these specifications for each mutated VM instance.
///
/// # Errors
///
/// Stops with a structured error if a known handler cannot decode its bytes or
/// compute its next state safely.
pub fn decode_linear_vm_stream(
    pe: &PeImage<'_>,
    initial_state: RelativeDispatchState,
    handlers: &BTreeMap<Va, VmHandlerDecodeSpec>,
    max_instructions: usize,
) -> Result<LinearVmDecodeReport, BytecodeDecodeError> {
    decode_linear_vm_stream_direction(
        pe,
        initial_state,
        handlers,
        BytecodeDirection::Ascending,
        max_instructions,
    )
}

/// Decodes a straight-line VM stream using a proven global bytecode direction.
///
/// # Errors
///
/// Stops with a structured error for unsupported direction or bytecode state.
pub fn decode_linear_vm_stream_direction(
    pe: &PeImage<'_>,
    initial_state: RelativeDispatchState,
    handlers: &BTreeMap<Va, VmHandlerDecodeSpec>,
    direction: BytecodeDirection,
    max_instructions: usize,
) -> Result<LinearVmDecodeReport, BytecodeDecodeError> {
    let mut instructions = Vec::new();
    let mut seen = BTreeSet::new();
    let mut state = initial_state;
    let mut cumulative_vsp_delta = Some(0_i64);

    for _ in 0..max_instructions {
        if !seen.insert(state) {
            return Ok(LinearVmDecodeReport {
                schema_version: 2,
                instructions,
                final_state: state,
                cumulative_vsp_delta,
                stop_reason: LinearDecodeStop::RepeatedState,
                unresolved_handler: None,
            });
        }
        let Some(spec) = handlers.get(&state.handler) else {
            return Ok(LinearVmDecodeReport {
                schema_version: 2,
                instructions,
                final_state: state,
                cumulative_vsp_delta,
                stop_reason: LinearDecodeStop::MissingHandlerSpec,
                unresolved_handler: Some(state.handler),
            });
        };
        if spec.semantic.ends_linear_block() {
            return Ok(LinearVmDecodeReport {
                schema_version: 2,
                instructions,
                final_state: state,
                cumulative_vsp_delta,
                stop_reason: LinearDecodeStop::ControlFlowBoundary,
                unresolved_handler: None,
            });
        }
        let instruction = spec.decode_direction(pe, state, direction)?;
        cumulative_vsp_delta = match (cumulative_vsp_delta, instruction.vsp_delta) {
            (Some(current), Some(delta)) => {
                Some(current.checked_add(i64::from(delta)).ok_or_else(|| {
                    BytecodeDecodeError::Address {
                        va: state.vip,
                        message: "cumulative VSP delta overflows".to_owned(),
                    }
                })?)
            }
            _ => None,
        };
        state = instruction.state_after;
        instructions.push(instruction);
    }

    Ok(LinearVmDecodeReport {
        schema_version: 2,
        instructions,
        final_state: state,
        cumulative_vsp_delta,
        stop_reason: LinearDecodeStop::InstructionLimit,
        unresolved_handler: None,
    })
}

fn consume_vip(
    vip: Va,
    width: BitWidth,
    direction: BytecodeDirection,
) -> Result<(Va, Va), BytecodeDecodeError> {
    match direction {
        BytecodeDirection::Ascending => {
            let next = vip.checked_add(u64::from(width.bytes())).ok_or_else(|| {
                BytecodeDecodeError::Address {
                    va: vip,
                    message: "VIP overflows after bytecode read".to_owned(),
                }
            })?;
            Ok((vip, next))
        }
        BytecodeDirection::Descending => {
            let address = vip
                .checked_add_signed(-i64::from(width.bytes()))
                .ok_or_else(|| BytecodeDecodeError::Address {
                    va: vip,
                    message: "VIP underflows before descending bytecode read".to_owned(),
                })?;
            Ok((address, address))
        }
        BytecodeDirection::StateDependent | BytecodeDirection::Unknown => {
            Err(BytecodeDecodeError::Direction { direction })
        }
    }
}

fn apply_key_operation(operation: KeyOperation, left: u64, right: u64, width: BitWidth) -> u64 {
    let value = match operation {
        KeyOperation::Add => left.wrapping_add(right),
        KeyOperation::Sub => left.wrapping_sub(right),
        KeyOperation::Xor => left ^ right,
    };
    width.truncate(value)
}

fn little_endian_value(bytes: &[u8]) -> u64 {
    let mut value = [0_u8; 8];
    value[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(value)
}

fn sign_extend_to_i64(value: u64, width: BitWidth) -> i64 {
    let value = width.truncate(value);
    if width == BitWidth::W64 {
        return i64::from_ne_bytes(value.to_ne_bytes());
    }
    let sign_bit = 1_u64 << (width.bits() - 1);
    let extended = if value & sign_bit == 0 {
        value
    } else {
        value | !width.mask()
    };
    i64::from_ne_bytes(extended.to_ne_bytes())
}

fn read_bytes(pe: &PeImage<'_>, va: Va, length: u32) -> Result<Vec<u8>, BytecodeDecodeError> {
    let rva =
        pe.optional
            .image_base
            .checked_rva_of(va)
            .ok_or_else(|| BytecodeDecodeError::Address {
                va,
                message: "VA is below the image base or exceeds RVA width".to_owned(),
            })?;
    let file_offset =
        pe.rva_to_file_offset(rva)
            .map_err(|error| BytecodeDecodeError::Unmapped {
                va,
                message: error.to_string(),
            })?;
    let start = usize::try_from(file_offset.0).map_err(|_| BytecodeDecodeError::Address {
        va,
        message: "file offset cannot be represented".to_owned(),
    })?;
    let size = usize::try_from(length).map_err(|_| BytecodeDecodeError::Address {
        va,
        message: "read length cannot be represented".to_owned(),
    })?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| BytecodeDecodeError::Address {
            va,
            message: "bytecode read range overflows".to_owned(),
        })?;
    pe.data()
        .get(start..end)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| BytecodeDecodeError::Unmapped {
            va,
            message: "bytecode read exceeds file-backed data".to_owned(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Transform, TransformOp};

    #[test]
    fn partial_width_key_updates_preserve_high_bits() {
        let codec = KeyedTransformCodec {
            width: BitWidth::W8,
            input_key_operation: Some(KeyOperation::Xor),
            input_key_on_left: false,
            transforms: TransformChain {
                transforms: vec![Transform {
                    op: TransformOp::Add,
                    width: BitWidth::W8,
                    operand: 1,
                }],
            },
            update_key_operation: Some(KeyOperation::Xor),
        };
        let result = codec
            .decode(0x20, 0x1122_3344_5566_7788)
            .expect("valid codec");
        assert_eq!(result.decoded, 0xA9);
        assert_eq!(result.key_after, 0x1122_3344_5566_7721);
    }

    /// The re-encoder must be the exact inverse of the decoder across widths,
    /// key operations, and transform chains -- `encode ∘ decode = id` on both the
    /// value and the rolling-key roll. This is the `devirt ∘ revirt = identity`
    /// guarantee at the codec level.
    #[test]
    fn encode_is_the_exact_inverse_of_decode() {
        let widths = [BitWidth::W8, BitWidth::W16, BitWidth::W32, BitWidth::W64];
        let key_ops = [None, Some(KeyOperation::Add), Some(KeyOperation::Sub), Some(KeyOperation::Xor)];
        let xforms = [TransformOp::Add, TransformOp::Sub, TransformOp::Xor];
        let mut cases = 0u32;
        for &width in &widths {
            for &ik in &key_ops {
                for &on_left in &[false, true] {
                    for &uk in &key_ops {
                        for &xop in &xforms {
                            let codec = KeyedTransformCodec {
                                width,
                                input_key_operation: ik,
                                input_key_on_left: on_left,
                                transforms: TransformChain {
                                    transforms: vec![Transform { op: xop, width, operand: 0x3B }],
                                },
                                update_key_operation: uk,
                            };
                            for &key in &[0u64, 0x1122_3344_5566_7788, u64::MAX, 0xDEAD_BEEF] {
                                for &enc in &[0u64, 1, 0x7F, 0x80, 0xFF, 0x1234, u64::MAX] {
                                    // decode -> re-encode must reproduce the encoded value + roll.
                                    let d = codec.decode(enc, key).expect("decode");
                                    let e = codec.encode(d.decoded, key).expect("encode");
                                    assert_eq!(e.encoded, width.truncate(enc), "encoded mismatch {codec:?}");
                                    assert_eq!(e.key_after, d.key_after, "key roll mismatch {codec:?}");
                                    assert_eq!(e.decoded, d.decoded);
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 10_000, "expected a broad sweep, ran {cases}");
    }

    /// An emitted inline instruction must decode (via the real codec decode +
    /// dispatch arithmetic) back to the exact operand it was built from and route
    /// to the exact target handler, with matching key/VIP threading.
    #[test]
    fn emitted_instruction_decodes_to_its_operand_and_target() {
        let mk = |width, ik, on_left, uk, xop| KeyedTransformCodec {
            width,
            input_key_operation: ik,
            input_key_on_left: on_left,
            transforms: TransformChain { transforms: vec![Transform { op: xop, width, operand: 0x15 }] },
            update_key_operation: uk,
        };
        let operand = mk(BitWidth::W32, Some(KeyOperation::Add), false, Some(KeyOperation::Xor), TransformOp::Sub);
        let displacement = mk(BitWidth::W16, Some(KeyOperation::Xor), true, Some(KeyOperation::Add), TransformOp::Add);
        let codec = RelativeThreadedCodec {
            operand: operand.clone(),
            dispatch: RelativeDispatchCodec { displacement: displacement.clone(), table: None, absolute_base: None },
        };
        for &(handler, target) in &[
            (0x1_4000_5000u64, 0x1_4000_5040u64), // forward
            (0x1_4000_5000, 0x1_4000_4FC0),       // backward
            (0x1_4000_5000, 0x1_4000_5000),       // self
        ] {
            for &op_val in &[0u64, 1, 0xABCD, 0xDEAD_BEEF, u64::MAX] {
                let state = RelativeDispatchState { vip: Va(0x1_5000_0000), rolling_key: 0x9988_7766_5544_3322, handler: Va(handler) };
                let emit = codec.encode_operand_dispatch_inline(state, op_val, Va(target)).expect("emit");

                // Decode the emitted bytes exactly as the real decoder would.
                let ow = operand.width.bytes() as usize;
                let dw = displacement.width.bytes() as usize;
                let op_enc = little_endian_value(&emit.bytes[..ow]);
                let op_dec = operand.decode(op_enc, state.rolling_key).unwrap();
                assert_eq!(op_dec.decoded, operand.width.truncate(op_val));

                let disp_enc = little_endian_value(&emit.bytes[ow..ow + dw]);
                let disp_dec = displacement.decode(disp_enc, op_dec.key_after).unwrap();
                let signed = sign_extend_to_i64(disp_dec.decoded, displacement.width);
                let routed = Va(handler).checked_add_signed(signed).unwrap();
                assert_eq!(routed, Va(target), "routed to wrong handler");

                assert_eq!(emit.state_after.handler, Va(target));
                assert_eq!(emit.state_after.rolling_key, disp_dec.key_after);
                assert_eq!(emit.state_after.vip, Va(0x1_5000_0000 + (ow + dw) as u64));
            }
        }
    }

    /// A multi-instruction emitted stream must re-decode step-by-step to the
    /// exact operands and handler route, with the final state threaded correctly.
    #[test]
    fn emitted_stream_round_trips_step_by_step() {
        let mk = |width, xop| KeyedTransformCodec {
            width,
            input_key_operation: Some(KeyOperation::Add),
            input_key_on_left: false,
            transforms: TransformChain { transforms: vec![Transform { op: xop, width, operand: 7 }] },
            update_key_operation: Some(KeyOperation::Add),
        };
        let operand = mk(BitWidth::W32, TransformOp::Xor);
        let displacement = mk(BitWidth::W16, TransformOp::Add);
        let codec = RelativeThreadedCodec {
            operand: operand.clone(),
            dispatch: RelativeDispatchCodec { displacement: displacement.clone(), table: None, absolute_base: None },
        };
        let start = RelativeDispatchState { vip: Va(0x1_6000_0000), rolling_key: 0x0102_0304_0506_0708, handler: Va(0x1_4000_8000) };
        let steps = [(0x11u64, Va(0x1_4000_8010)), (0xDEAD, Va(0x1_4000_7FF0)), (0, Va(0x1_4000_8000))];
        let (bytes, final_state) = encode_inline_vm_stream(&codec, start, &steps).expect("stream");

        let (ow, dw) = (operand.width.bytes() as usize, displacement.width.bytes() as usize);
        let mut state = start;
        let mut off = 0usize;
        for &(op_val, target) in &steps {
            let op_dec = operand.decode(little_endian_value(&bytes[off..off + ow]), state.rolling_key).unwrap();
            assert_eq!(op_dec.decoded, operand.width.truncate(op_val));
            off += ow;
            let disp_dec = displacement.decode(little_endian_value(&bytes[off..off + dw]), op_dec.key_after).unwrap();
            off += dw;
            let routed = state.handler.checked_add_signed(sign_extend_to_i64(disp_dec.decoded, displacement.width)).unwrap();
            assert_eq!(routed, target);
            state = RelativeDispatchState { vip: Va(state.vip.0 + (ow + dw) as u64), rolling_key: disp_dec.key_after, handler: target };
        }
        assert_eq!(state, final_state);
        assert_eq!(off, bytes.len());
    }

    /// Keyless table-indexed emit must pick the opcode whose static table entry
    /// routes to the target handler -- the inverse of the keyless table decode.
    #[test]
    fn keyless_table_emit_picks_the_routing_opcode() {
        // stride=4, entry_width=W32 signed displacements from table_base.
        let table = TableIndexedDispatch {
            opcode_width: BitWidth::W8,
            entry_width: BitWidth::W32,
            stride: 4,
            table_base: None,
            keyed: None,
        };
        let base = Va(0x1_4000_0000);
        // entries: opcode 0 -> +0x100, 1 -> -0x40, 2 -> +0x2000.
        let mut bytes = Vec::new();
        for d in [0x100i32, -0x40, 0x2000] {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        let state = RelativeDispatchState { vip: Va(0x9000), rolling_key: 0x1234, handler: base };
        // Route to base-0x40 -> opcode 1.
        let emit = table.encode_keyless(&bytes, base, state, Va(0x1_4000_0000 - 0x40)).unwrap();
        assert_eq!(emit.bytes, vec![1u8]);
        assert_eq!(emit.state_after.handler, Va(0x1_4000_0000 - 0x40));
        assert_eq!(emit.state_after.rolling_key, 0x1234); // keyless: unchanged
        assert_eq!(emit.state_after.vip, Va(0x9001));
        // A target no entry routes to is an error, not a panic.
        assert!(table.encode_keyless(&bytes, base, state, Va(0x1_5000_0000)).is_err());
    }

    #[test]
    fn sign_extension_respects_encoded_width() {
        assert_eq!(sign_extend_to_i64(0x80, BitWidth::W8), -128);
        assert_eq!(sign_extend_to_i64(0x7F, BitWidth::W8), 127);
        assert_eq!(sign_extend_to_i64(0xFFFF_FFFF, BitWidth::W32), -1);
    }

    #[test]
    fn bytecode_direction_controls_cursor_timing() {
        assert_eq!(
            consume_vip(
                Va(0x1_4000_1000),
                BitWidth::W32,
                BytecodeDirection::Ascending
            )
            .expect("ascending cursor"),
            (Va(0x1_4000_1000), Va(0x1_4000_1004))
        );
        assert_eq!(
            consume_vip(
                Va(0x1_4000_1000),
                BitWidth::W32,
                BytecodeDirection::Descending
            )
            .expect("descending cursor"),
            (Va(0x1_4000_0FFC), Va(0x1_4000_0FFC))
        );
        assert!(matches!(
            consume_vip(Va(0x1_4000_1000), BitWidth::W32, BytecodeDirection::Unknown),
            Err(BytecodeDecodeError::Direction { .. })
        ));
    }
}
