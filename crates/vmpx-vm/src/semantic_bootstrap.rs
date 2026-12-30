//! Semantic bootstrap trace: concretely execute a VM-entry bootstrap (registers +
//! accurate flags + image-backed bytecode reads) through its decode/decrypt LOOP to
//! the register-indirect dispatch, which the linear [`DirectJumpTrace`] cannot do
//! (it stalls at the data-dependent loop predicate). The decode loop's counter is
//! runtime state, so rather than require it, this breaks any loop after ONE
//! iteration: at a branch whose flag-decided arm re-enters an already-executed
//! instruction, it takes the exit arm. The recorded instruction sequence reaches the
//! `jmp reg` / `push reg; ret` dispatch, which the existing role recovery consumes.
//!
//! Gated: only consulted as a fallback when the linear trace does not terminate in a
//! register-indirect branch (see `recover_bootstrap_dispatch`).
use std::collections::{HashMap, HashSet};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use vmpx_disasm::{
    DecodedInstruction, DirectJumpFragment, DirectJumpTrace, DirectJumpTraceStop,
    DirectJumpTraceStopKind,
};
use vmpx_pe::{PeImage, Rva, Va};

/// The semantic bootstrap trace follows computed arms and breaks loops, so it is a
/// labelled fallback, not a proof. It is consulted ONLY when the linear direct-jump
/// trace fails to reach a register-indirect dispatch (a call-flattened / mutation-
/// saturated bootstrap the linear walker stalls on), so enabling it by default can
/// only turn a hard failure into a labelled recovery -- it never overrides a clean
/// linear result. Default-on; set `VMPX_SEMANTIC_BOOTSTRAP=0` to force it off.
pub(crate) fn semantic_bootstrap_enabled() -> bool {
    !std::env::var("VMPX_SEMANTIC_BOOTSTRAP").is_ok_and(|v| v == "0")
}

/// A `cmovcc` (conditional move) of any condition.
fn is_cmov(m: Mnemonic) -> bool {
    format!("{m:?}").starts_with("Cmov")
}
/// A `setcc` (set byte on condition) of any condition.
fn is_setcc(m: Mnemonic) -> bool {
    let n = format!("{m:?}");
    n.starts_with("Set") && n != "Setssbsy"
}

/// Recover a readable description of the dispatch codec by data-flow over the
/// semantic trace: the single update to the handler register, the delta register
/// it adds, and the chain of ops decoding that delta back to the VIP-indexed
/// bytecode load. This is concrete and sound (it reports the executed decode),
/// surfaced as an operator diagnostic when the pattern-matcher models no codec.
pub(crate) fn semantic_codec_summary(trace: &DirectJumpTrace, handler: Register) -> Option<String> {
    use iced_x86::{InstructionInfoFactory, OpAccess};
    let ins: Vec<&DecodedInstruction> = trace.instructions().collect();
    let mut factory = InstructionInfoFactory::new();
    let writes = |fac: &mut InstructionInfoFactory, di: &DecodedInstruction, r: Register| {
        fac.info(&di.instruction).used_registers().iter().any(|u| {
            u.register().full_register() == r.full_register()
                && matches!(u.access(), OpAccess::Write | OpAccess::ReadWrite)
        })
    };
    // last write to the handler register = the dispatch update.
    let upd_idx = (0..ins.len()).rev().find(|&i| writes(&mut factory, ins[i], handler))?;
    let upd = &ins[upd_idx].instruction;
    // the delta register is the handler update's source register operand.
    let delta = (0..upd.op_count())
        .find(|&o| upd.op_kind(o) == OpKind::Register && upd.op_register(o).full_register() != handler.full_register())
        .map(|o| upd.op_register(o).full_register())?;
    // walk back collecting ops that write the delta, stopping after the one that
    // reads memory (the VIP-indexed encoded load).
    let mut chain: Vec<String> = Vec::new();
    let mut load_site = None;
    for i in (0..upd_idx).rev() {
        if writes(&mut factory, ins[i], delta) {
            let di = ins[i];
            chain.push(format!("{:#x}: {}", di.va.0, di.instruction));
            let reads_mem = (0..di.instruction.op_count())
                .any(|o| di.instruction.op_kind(o) == OpKind::Memory);
            if reads_mem {
                load_site = Some(di.va.0);
                break;
            }
        }
    }
    chain.reverse();
    let load = load_site?;
    Some(format!(
        "dispatch: {handler:?} += {delta:?} via `{}`; delta decoded from VIP-indexed load @{:#x}:\n    {}",
        upd.to_string(),
        load,
        chain.join("\n    ")
    ))
}

/// Build a STRUCTURED, VERIFIED bootstrap dispatch recovery from the follower's
/// faithful executed decode, when the architectural role-enumeration could not
/// model the codec. Reads the delta decode chain off the trace (handler-update
/// back to the VIP-indexed load), maps each native op to a `Transform`, folds
/// constant register operands and identifies the rolling key from the follower's
/// per-dispatch snapshots, then VERIFIES the reconstructed codec reproduces the
/// observed handler deltas before returning it (unverified => `None`, never a
/// guess). Unproven (the follower decides opaque arms by execution); gated.
pub(crate) fn semantic_codec_recovery(
    pe: &PeImage<'_>,
    fb: &vmpx_disasm::FollowerBootstrap,
    handler: Register,
    entry: &crate::VmEntryCandidate,
) -> Option<crate::BootstrapDispatchRecovery> {
    use iced_x86::{InstructionInfoFactory, OpAccess};

    use crate::{
        BitWidth, BytecodeDirection, KeyOperation, Transform, TransformChain, TransformOp,
    };

    let base = pe.optional.image_base.0;
    let ins: Vec<&DecodedInstruction> = fb.trace.instructions().collect();
    if fb.dispatch_log.len() < 2 {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    let writes = |fac: &mut InstructionInfoFactory, di: &DecodedInstruction, r: Register| {
        fac.info(&di.instruction).used_registers().iter().any(|u| {
            u.register().full_register() == r.full_register()
                && matches!(u.access(), OpAccess::Write | OpAccess::ReadWrite)
        })
    };
    // Handler update (`adc handler, delta`) and the delta register.
    let Some(upd_idx) = (0..ins.len()).rev().find(|&i| writes(&mut factory, ins[i], handler))
    else {
        if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
            eprintln!(
                "[codec] no handler-update (writes {handler:?}) in bootstrap trace; ins={} dispatch_log={}",
                ins.len(),
                fb.dispatch_log.len()
            );
        }
        return None;
    };
    let upd_va = ins[upd_idx].va.0;
    let upd = &ins[upd_idx].instruction;
    let delta = (0..upd.op_count())
        .find(|&o| {
            upd.op_kind(o) == OpKind::Register
                && upd.op_register(o).full_register() != handler.full_register()
        })
        .map(|o| upd.op_register(o).full_register())?;
    // Decode chain: the writers of the handler delta, back to the VIP-indexed
    // load. VMProtect usually loads+decodes the delta straight from the VIP.
    // voices38 splits it: `delta = const_base + vip_reg`, built by a const
    // `lea delta,[const]` plus an `add/adc delta, vip_reg`. Detect that, trace the
    // VIP register for the decode chain, and fold the const in as a final Add.
    let const_mem = |m: &iced_x86::Instruction| -> bool {
        matches!(m.mnemonic(), Mnemonic::Lea)
            && (0..m.op_count()).any(|o| m.op_kind(o) == OpKind::Memory)
            && matches!(m.memory_base(), Register::None | Register::RIP)
            && m.memory_index() == Register::None
    };
    let vip_mem = |m: &iced_x86::Instruction| -> bool {
        (0..m.op_count()).any(|o| m.op_kind(o) == OpKind::Memory) && !const_mem(m)
    };
    // Resolve which register's chain holds the VIP load, and any const base added
    // on top of its decoded value.
    let (chain_reg, const_base) = {
        let (mut cb, mut additive, mut direct) = (0_u64, None, false);
        for i in (0..upd_idx).rev() {
            if !writes(&mut factory, ins[i], delta) {
                continue;
            }
            let m = &ins[i].instruction;
            if vip_mem(m) {
                direct = true;
                break;
            }
            if const_mem(m) {
                cb = m.memory_displacement64();
            } else if matches!(m.mnemonic(), Mnemonic::Add | Mnemonic::Adc)
                && m.op_count() >= 2
                && m.op0_kind() == OpKind::Register
                && m.op_register(0).full_register() == delta
                && m.op1_kind() == OpKind::Register
            {
                let s = m.op_register(1).full_register();
                if s != delta {
                    additive = Some(s);
                }
            }
        }
        match additive {
            Some(s) if !direct && cb != 0 => (s, cb),
            _ => (delta, 0),
        }
    };
    let mut chain: Vec<&DecodedInstruction> = Vec::new();
    let mut load = None;
    for i in (0..upd_idx).rev() {
        if writes(&mut factory, ins[i], chain_reg) {
            chain.push(ins[i]);
            if (0..ins[i].instruction.op_count())
                .any(|o| ins[i].instruction.op_kind(o) == OpKind::Memory)
            {
                load = Some(ins[i]);
                break;
            }
        }
    }
    chain.reverse();
    if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
        eprintln!(
            "[codec] upd@{upd_va:#x} handler={handler:?} delta={delta:?} chain_reg={chain_reg:?} const_base={const_base:#x} chain_len={} load={}",
            chain.len(),
            load.is_some(),
        );
        for di in &chain {
            eprintln!("    [chain] {:#x}: {}", di.va.0, di.instruction);
        }
    }
    let load = load?;
    let load_va = load.va.0;
    let li = &load.instruction;
    let vip_base = li.memory_base();
    let vip_index = li.memory_index();
    let vip_scale = u64::from(li.memory_index_scale());
    let disp = li.memory_displacement64() as i64;
    let width = BitWidth::W32;

    let sval = |snap: &[(String, Option<u64>)], r: Register| -> Option<u64> {
        let name = format!("{:?}", r.full_register()).to_lowercase();
        snap.iter().find(|(n, _)| *n == name).and_then(|(_, v)| *v)
    };
    let varies = |r: Register| -> bool {
        let vals: Vec<u64> = fb.dispatch_log.iter().filter_map(|(_, _, s)| sval(s, r)).collect();
        vals.len() >= 2 && vals.iter().any(|v| *v != vals[0])
    };

    // Map the chain to an input-key op + a TransformChain. A register xor whose
    // snapshot value VARIES is the rolling key; a constant register folds in.
    let mut transforms: Vec<Transform> = Vec::new();
    let mut key_reg: Option<Register> = None;
    // (transform index, register) for a non-key register operand, resolved from
    // the EXACT decode pre-state once a load event is found.
    let mut const_regs: Vec<(usize, Register, u64)> = Vec::new();
    // (transform index, base immediate) for an sbb/adc whose carry-in is set by
    // unmodeled junk flag ops; resolved empirically against the samples below.
    let mut carry_ops: Vec<(usize, u64)> = Vec::new();
    for di in &chain {
        if std::ptr::eq(*di, load) {
            continue;
        }
        let m = &di.instruction;
        let imm = (0..m.op_count()).find_map(|o| match m.op_kind(o) {
            OpKind::Immediate8
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate32to64
            | OpKind::Immediate64 => Some(m.immediate(o)),
            _ => None,
        });
        let reg_src = (1..m.op_count()).find_map(|o| {
            (m.op_kind(o) == OpKind::Register).then(|| m.op_register(o).full_register())
        });
        match m.mnemonic() {
            Mnemonic::Xor => {
                if let Some(v) = imm {
                    transforms.push(Transform { op: TransformOp::Xor, width, operand: v });
                } else if let Some(r) = reg_src {
                    if varies(r) && key_reg.is_none() {
                        key_reg = Some(r);
                    } else {
                        const_regs.push((transforms.len(), r, di.va.0));
                        transforms.push(Transform { op: TransformOp::Xor, width, operand: 0 });
                    }
                } else {
                    return None;
                }
            }
            Mnemonic::Sub => transforms.push(Transform { op: TransformOp::Sub, width, operand: imm? }),
            Mnemonic::Add => transforms.push(Transform { op: TransformOp::Add, width, operand: imm? }),
            Mnemonic::Inc => transforms.push(Transform { op: TransformOp::Add, width, operand: 1 }),
            Mnemonic::Dec => transforms.push(Transform { op: TransformOp::Sub, width, operand: 1 }),
            // sbb reg,imm = reg - imm - CF; adc reg,imm = reg + imm + CF. The
            // carry-in is set by flag ops we don't model, so push the CF=0 form
            // and let the carry search below try CF=1 (operand +/- 1) per op.
            Mnemonic::Sbb => {
                carry_ops.push((transforms.len(), imm?));
                transforms.push(Transform { op: TransformOp::Sub, width, operand: imm? });
            }
            Mnemonic::Adc => {
                carry_ops.push((transforms.len(), imm?));
                transforms.push(Transform { op: TransformOp::Add, width, operand: imm? });
            }
            Mnemonic::Rol => transforms.push(Transform { op: TransformOp::Rol, width, operand: imm? }),
            Mnemonic::Ror => transforms.push(Transform { op: TransformOp::Ror, width, operand: imm? }),
            Mnemonic::Bswap => transforms.push(Transform { op: TransformOp::Bswap, width, operand: 0 }),
            Mnemonic::Neg => transforms.push(Transform { op: TransformOp::Neg, width, operand: 0 }),
            Mnemonic::Not => transforms.push(Transform { op: TransformOp::Not, width, operand: 0 }),
            // width moves / sign extend are modeled by the codec's width itself.
            Mnemonic::Movsxd | Mnemonic::Movzx | Mnemonic::Mov | Mnemonic::Nop => {}
            other => {
                if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                    eprintln!("[codec] unhandled decode mnemonic {other:?} @ {:#x}", di.va.0);
                }
                return None;
            }
        }
    }
    // Two-source dispatch: the handler advance is `const_base + decode(vip)`; the
    // chain above decoded the VIP part, so fold the const base in as a final Add.
    // (If the model is off -- e.g. an adc carry -- the decode_ok check below
    // rejects it, so this can only add coverage, never wrong output.)
    if const_base != 0 {
        transforms.push(Transform { op: TransformOp::Add, width, operand: const_base });
    }
    if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
        eprintln!(
            "[codec] pre-key: dispatches={} chain={} key_reg={:?} transforms={} base={:?} idx={:?}",
            fb.dispatch_log.len(),
            chain.len(),
            key_reg,
            transforms.len(),
            vip_base,
            vip_index,
        );
    }
    let key_reg = key_reg?;

    let read_u32 = |va: u64| -> Option<u32> {
        let rva = u32::try_from(va.checked_sub(base)?).ok()?;
        let s = pe
            .sections
            .iter()
            .find(|s| s.contains_mapped_rva(Rva(rva)) && s.pointer_to_raw_data.0 != 0)?;
        let off = (u64::from(s.pointer_to_raw_data.0)
            + (u64::from(rva) - u64::from(s.virtual_address.0))) as usize;
        let b = pe.data().get(off..off + 4)?;
        Some(u32::from_le_bytes(b.try_into().ok()?))
    };
    // Extract EXACT per-decode samples from the FULL trace. At each execution of
    // the bytecode-load instruction, read the concrete pre-state (VIP base+index
    // -> load address, rolling key, handler), the encoded bytecode at that
    // address, and the decoded delta the follower computed (the delta register
    // captured at the next handler update). This has the right timing -- the
    // dispatch snapshot is taken later, after the handler consumes operands and
    // the VIP has moved. (encoded, key, decoded, handler_before, vip)
    let mut samples: Vec<(u64, u64, u64, u64, u64)> = Vec::new();
    let (mut n_hit, mut n_pre, mut n_enc, mut n_dec) = (0u32, 0u32, 0u32, 0u32);
    // Sample at the recovered decode load site. (voices38's VM is polymorphic in
    // its decode -- the fetch/decode/dispatch tail is inlined per handler with a
    // DIFFERENT base/index register form each time, so this exact site appears only
    // a couple of times across the trace. That is enough to pin this codec; a full
    // static walk would need per-handler codec recovery, which the dynamic follower
    // already does.)
    for i in 0..fb.full_trace.len() {
        if fb.full_trace[i].va.0 != load_va {
            continue;
        }
        n_hit += 1;
        let pre = &fb.trace_regs[i];
        let (Some(b), Some(k), Some(h)) =
            (sval(pre, vip_base), sval(pre, key_reg), sval(pre, handler))
        else {
            continue;
        };
        n_pre += 1;
        let idx = if vip_index == Register::None { 0 } else { sval(pre, vip_index).unwrap_or(0) };
        let vip = b.wrapping_add(idx.wrapping_mul(vip_scale)).wrapping_add(disp as u64);
        let Some(enc) = read_u32(vip) else { continue };
        n_enc += 1;
        let decoded = (i + 1..fb.full_trace.len())
            .find(|&j| fb.full_trace[j].va.0 == upd_va)
            .and_then(|j| sval(&fb.trace_regs[j], delta));
        if let Some(d) = decoded {
            n_dec += 1;
            samples.push((u64::from(enc), k, d, h, vip));
        }
    }
    if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
        eprintln!(
            "[codec] key={key_reg:?} base={vip_base:?} idx={vip_index:?} transforms={} samples={} (hit={n_hit} pre={n_pre} enc={n_enc} dec={n_dec})",
            transforms.len(),
            samples.len(),
        );
        for s in samples.iter().take(3) {
            eprintln!(
                "[codec]   sample enc={:#x} key={:#x} decoded={:#x} handler_before={:#x} vip={:#x}",
                s.0, s.1, s.2, s.3, s.4
            );
        }
    }
    if samples.len() < 2 {
        return None;
    }
    // Resolve each non-key register operand from the EXACT decode pre-state; it
    // must be constant across every decode for the keyed-transform model to hold.
    for &(tidx, r, iva) in &const_regs {
        let vals: Vec<u64> = (0..fb.full_trace.len())
            .filter(|&i| fb.full_trace[i].va.0 == iva)
            .filter_map(|i| sval(&fb.trace_regs[i], r))
            .collect();
        let v = match vals.first() {
            Some(v) => *v,
            None => {
                if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                    eprintln!("[codec] bail: const_reg {r:?}@{iva:#x} never observed");
                }
                return None;
            }
        };
        if vals.iter().any(|x| *x != v) {
            if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                eprintln!("[codec] bail: const_reg {r:?}@{iva:#x} varies ({} distinct)", {
                    let mut u = vals.clone();
                    u.sort_unstable();
                    u.dedup();
                    u.len()
                });
            }
            return None; // operand varies per decode: outside the modeled codec
        }
        transforms[tidx].operand = v;
    }
    // The rolling-key update is the executed instruction that writes the key
    // register from the decoded value (`xor/add/sub key, delta`), not a guess.
    let update = ins.iter().find_map(|di| {
        let m = &di.instruction;
        let op = match m.mnemonic() {
            Mnemonic::Xor => KeyOperation::Xor,
            Mnemonic::Add => KeyOperation::Add,
            Mnemonic::Sub => KeyOperation::Sub,
            _ => return None,
        };
        (m.op_count() >= 2
            && m.op0_kind() == OpKind::Register
            && m.op_register(0).full_register() == key_reg
            && m.op1_kind() == OpKind::Register
            && m.op_register(1).full_register() == delta)
            .then_some(op)
    });
    // Resolve each sbb/adc carry-in empirically: it is set by flag ops outside the
    // modeled chain. Try CF=0 (base operand) and CF=1 (operand + 1 -- for sub the
    // extra borrow is -(imm+1), for add the extra carry is +(imm+1)) across every
    // carry op, keeping the assignment that reproduces ALL observed deltas. If none
    // does, the carry is genuinely data-dependent -- reject (never emit wrong C).
    if !carry_ops.is_empty() {
        if carry_ops.len() > 4 {
            return None;
        }
        let try_mask = |transforms: &mut Vec<Transform>, mask: u32| -> bool {
            for (bit, &(tidx, base)) in carry_ops.iter().enumerate() {
                let cf = (mask >> bit) & 1;
                transforms[tidx].operand = if cf == 1 { base.wrapping_add(1) } else { base };
            }
            let c = crate::KeyedTransformCodec {
                width,
                input_key_operation: Some(KeyOperation::Xor),
                input_key_on_left: false,
                transforms: TransformChain { transforms: transforms.clone() },
                update_key_operation: update,
            };
            samples.iter().all(|&(enc, key, dec, _, _)| {
                c.decode(enc, key).map(|r| (r.decoded as u32) == (dec as u32)).unwrap_or(false)
            })
        };
        let combos = 1u32 << carry_ops.len();
        match (0..combos).find(|&m| try_mask(&mut transforms, m)) {
            Some(m) => {
                try_mask(&mut transforms, m);
            }
            None => {
                if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                    eprintln!("[codec] bail: no carry mask fits (carry_ops={})", carry_ops.len());
                }
                return None;
            }
        }
    }
    let mk = |update: Option<KeyOperation>| crate::KeyedTransformCodec {
        width,
        input_key_operation: Some(KeyOperation::Xor),
        input_key_on_left: false,
        transforms: TransformChain { transforms: transforms.clone() },
        update_key_operation: update,
    };
    if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
        eprintln!(
            "[codec] resolved transforms={:?}",
            transforms.iter().map(|t| (t.op, t.operand)).collect::<Vec<_>>()
        );
        for u in [None, Some(KeyOperation::Xor), Some(KeyOperation::Add), Some(KeyOperation::Sub)] {
            let c = mk(u);
            let got: Vec<String> = samples
                .iter()
                .map(|&(enc, key, dec, _, _)| {
                    c.decode(enc, key)
                        .map(|r| format!("{:#x}(want {:#x})", r.decoded as u32, dec as u32))
                        .unwrap_or_else(|e| format!("err:{e:?}"))
                })
                .collect();
            eprintln!("[codec]   update={u:?}: {got:?}");
        }
    }
    // Verify the reconstructed DECODE reproduces every observed delta (the key
    // update is taken from the trace, above).
    let decode_ok = samples.iter().all(|&(enc, key, dec, _, _)| {
        mk(update)
            .decode(enc, key)
            .map(|r| (r.decoded as u32) == (dec as u32))
            .unwrap_or(false)
    });
    if !decode_ok {
        return None;
    }

    let (_, k0, _, h0, v0) = samples[0];
    let v1 = samples[1].4;
    let direction = if v1 >= v0 {
        BytecodeDirection::Ascending
    } else {
        BytecodeDirection::Descending
    };
    let _ = entry;
    // Absolute-base dispatch: when the handler register holds the SAME value before
    // every decoded-token add, the native tail reset it to a constant (it does not
    // accumulate). The next handler is then `base + signed(displacement)` from that
    // fixed base, not `handler += displacement`. A varying handler_before is the
    // ordinary relative/accumulating model (None).
    let absolute_base = {
        let h0 = samples[0].3;
        samples.iter().all(|s| s.3 == h0).then(|| Va(h0))
    };
    // The sampled `vip` is the address the token was READ from. The codec's
    // descending `consume_vip` reads at `vip - width`, so the initial VIP must be
    // offset by the displacement width for the first decode to land on that same
    // token (ascending reads at `vip` directly). Without this the entry decodes a
    // 4-byte-shifted token and routes to a garbage handler.
    let dispw = u64::from(width.bytes());
    let entry_vip = match direction {
        BytecodeDirection::Descending => v0.wrapping_add(dispw),
        _ => v0,
    };
    if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
        eprintln!("[codec] absolute_base={absolute_base:?} dir={direction:?} v0={v0:#x} entry_vip={entry_vip:#x}");
    }
    Some(crate::BootstrapDispatchRecovery {
        roles: crate::HandlerRegisterRoles { vip: vip_base, rolling_key: key_reg, handler },
        bytecode_direction: direction,
        codec: crate::RelativeDispatchCodec { displacement: mk(update), table: None, absolute_base },
        slice: crate::NativeBackwardSlice {
            instructions: Vec::new(),
            live_in_registers: Vec::new(),
            live_in_rflags: 0,
            retained_instructions: 0,
            dead_instructions: 0,
            structural_instructions: 0,
            conservative_memory: false,
            unknown_control_barriers: Vec::new(),
        },
        encoded_load: Rva(u32::try_from(load.va.0.checked_sub(base)?).ok()?),
        initial_state: crate::RelativeDispatchState {
            vip: Va(entry_vip),
            rolling_key: k0,
            handler: Va(h0),
        },
        table_register: None,
        confidence: 60,
    })
}

/// Parse a GPR name (diagnostic seed knob) to its 64-bit register.
pub(crate) fn parse_reg(name: &str) -> Option<Register> {
    Some(match name.to_ascii_lowercase().as_str() {
        "rax" => Register::RAX,
        "rbx" => Register::RBX,
        "rcx" => Register::RCX,
        "rdx" => Register::RDX,
        "rsi" => Register::RSI,
        "rdi" => Register::RDI,
        "rbp" => Register::RBP,
        "r8" => Register::R8,
        "r9" => Register::R9,
        "r10" => Register::R10,
        "r11" => Register::R11,
        "r12" => Register::R12,
        "r13" => Register::R13,
        "r14" => Register::R14,
        "r15" => Register::R15,
        _ => return None,
    })
}

fn mask(bytes: u32) -> u64 {
    if bytes >= 8 { u64::MAX } else { (1u64 << (bytes * 8)) - 1 }
}
fn msb(bytes: u32) -> u64 {
    1u64 << (bytes * 8 - 1)
}

struct Exec<'a> {
    pe: &'a PeImage<'a>,
    regs: HashMap<Register, u64>,
    scratch: HashMap<u64, u8>,
    /// Concolic input overrides, consulted BEFORE the backing image. Empty for a
    /// plain concrete run; the concolic driver populates it to concretize the
    /// opcode byte at the VIP across its domain while everything else executes
    /// against the real image.
    overrides: HashMap<u64, u8>,
    rsp: u64,
    rip: u64,
    cf: bool,
    zf: bool,
    sf: bool,
    of: bool,
    pf: bool,
}

impl<'a> Exec<'a> {
    fn new(pe: &'a PeImage<'a>, entry_va: u64) -> Self {
        Exec {
            pe,
            regs: HashMap::new(),
            scratch: HashMap::new(),
            overrides: HashMap::new(),
            rsp: 0x7000_0000,
            rip: entry_va,
            cf: false,
            zf: false,
            sf: false,
            of: false,
            pf: false,
        }
    }

    fn image_read(&self, va: u64, size: u32) -> Option<u64> {
        let rva = self.pe.optional.image_base.checked_rva_of(Va(va))?;
        let off = usize::try_from(self.pe.rva_to_file_offset(rva).ok()?.0).ok()?;
        let data = self.pe.data();
        let mut v = 0u64;
        for i in 0..size as usize {
            v |= u64::from(*data.get(off + i)?) << (i * 8);
        }
        Some(v)
    }
    fn read_mem(&self, va: u64, size: u32) -> u64 {
        // Concolic overrides win over every backing store, byte by byte, so a
        // patched opcode is seen even when it sits in the image.
        if !self.overrides.is_empty()
            && (0..u64::from(size)).any(|i| self.overrides.contains_key(&va.wrapping_add(i)))
        {
            let mut v = 0u64;
            for i in 0..u64::from(size) {
                let byte = self.overrides.get(&va.wrapping_add(i)).copied().unwrap_or_else(|| {
                    let whole = self.image_read(va.wrapping_add(i), 1).unwrap_or_else(|| {
                        u64::from(*self.scratch.get(&va.wrapping_add(i)).unwrap_or(&0))
                    });
                    u8::try_from(whole & 0xff).unwrap_or(0)
                });
                v |= u64::from(byte) << (i * 8);
            }
            return v;
        }
        if let Some(v) = self.image_read(va, size) {
            return v;
        }
        let mut v = 0u64;
        for i in 0..u64::from(size) {
            v |= u64::from(*self.scratch.get(&va.wrapping_add(i)).unwrap_or(&0)) << (i * 8);
        }
        v
    }
    fn write_mem(&mut self, va: u64, size: u32, val: u64) {
        for i in 0..u64::from(size) {
            self.scratch
                .insert(va.wrapping_add(i), u8::try_from((val >> (i * 8)) & 0xff).unwrap_or(0));
        }
    }

    fn reg(&self, r: Register) -> u64 {
        if r == Register::None {
            return 0;
        }
        let full = r.full_register();
        if full == Register::RSP {
            return self.rsp;
        }
        let v = *self.regs.get(&full).unwrap_or(&0);
        let shift = u64::from(matches!(
            r,
            Register::AH | Register::BH | Register::CH | Register::DH
        )) * 8;
        (v >> shift) & mask(u32::try_from(r.size()).unwrap_or(8))
    }
    fn set_reg(&mut self, r: Register, val: u64) {
        let full = r.full_register();
        if full == Register::RSP {
            self.rsp = val;
            return;
        }
        let sz = u32::try_from(r.size()).unwrap_or(8);
        if sz >= 4 {
            self.regs.insert(full, val & mask(sz));
        } else {
            let shift = if matches!(r, Register::AH | Register::BH | Register::CH | Register::DH) {
                8
            } else {
                0
            };
            let lane = mask(sz) << shift;
            let prev = *self.regs.get(&full).unwrap_or(&0);
            self.regs.insert(full, (prev & !lane) | ((val << shift) & lane));
        }
    }

    fn ea(&self, ins: &Instruction) -> u64 {
        if ins.is_ip_rel_memory_operand() {
            return ins.ip_rel_memory_address();
        }
        let base = self.reg(ins.memory_base());
        let idx = self
            .reg(ins.memory_index())
            .wrapping_mul(u64::from(ins.memory_index_scale()));
        base.wrapping_add(idx).wrapping_add(ins.memory_displacement64())
    }
    fn src(&self, ins: &Instruction, op: u32) -> u64 {
        match ins.op_kind(op) {
            OpKind::Register => self.reg(ins.op_register(op)),
            OpKind::Memory => {
                self.read_mem(self.ea(ins), u32::try_from(ins.memory_size().size()).unwrap_or(8))
            }
            OpKind::Immediate8 => u64::from(ins.immediate8()),
            OpKind::Immediate8to16 => u64::from(ins.immediate8to16().cast_unsigned()),
            OpKind::Immediate8to32 => u64::from(ins.immediate8to32().cast_unsigned()),
            OpKind::Immediate8to64 => ins.immediate8to64().cast_unsigned(),
            OpKind::Immediate16 => u64::from(ins.immediate16()),
            OpKind::Immediate32 => u64::from(ins.immediate32()),
            OpKind::Immediate32to64 => ins.immediate32to64().cast_unsigned(),
            OpKind::Immediate64 => ins.immediate64(),
            _ => 0,
        }
    }
    fn op_size(&self, ins: &Instruction, op: u32) -> u32 {
        match ins.op_kind(op) {
            OpKind::Register => u32::try_from(ins.op_register(op).size()).unwrap_or(8),
            OpKind::Memory => u32::try_from(ins.memory_size().size()).unwrap_or(8),
            _ => 8,
        }
    }
    fn store0(&mut self, ins: &Instruction, val: u64) {
        match ins.op_kind(0) {
            OpKind::Register => self.set_reg(ins.op_register(0), val),
            OpKind::Memory => {
                let a = self.ea(ins);
                let s = u32::try_from(ins.memory_size().size()).unwrap_or(8);
                self.write_mem(a, s, val);
            }
            _ => {}
        }
    }
    fn set_pzs(&mut self, r: u64, sz: u32) {
        self.zf = (r & mask(sz)) == 0;
        self.sf = (r & msb(sz)) != 0;
        self.pf = ((r & 0xff).count_ones() % 2) == 0;
    }

    /// Execute `ins` for its data effect (control flow handled by the driver).
    #[allow(clippy::too_many_lines)]
    fn exec_data(&mut self, ins: &Instruction, next: u64) {
        let m = ins.mnemonic();
        let sz = self.op_size(ins, 0);
        match m {
            Mnemonic::Mov => {
                let v = self.src(ins, 1);
                self.store0(ins, v);
            }
            Mnemonic::Movzx => {
                let v = self.src(ins, 1) & mask(self.op_size(ins, 1));
                self.store0(ins, v);
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let ssz = self.op_size(ins, 1);
                let v = self.src(ins, 1);
                let s = if v & msb(ssz) != 0 { v | !mask(ssz) } else { v & mask(ssz) };
                self.store0(ins, s);
            }
            Mnemonic::Lea => {
                let a = self.ea(ins);
                self.set_reg(ins.op_register(0), a);
            }
            Mnemonic::Push => {
                let v = self.src(ins, 0);
                self.rsp = self.rsp.wrapping_sub(8);
                let r = self.rsp;
                self.write_mem(r, 8, v);
            }
            Mnemonic::Pop => {
                let r = self.rsp;
                let v = self.read_mem(r, 8);
                self.rsp = self.rsp.wrapping_add(8);
                self.store0(ins, v);
            }
            Mnemonic::Pushfq => {
                self.rsp = self.rsp.wrapping_sub(8);
                let f = self.pack_flags();
                let r = self.rsp;
                self.write_mem(r, 8, f);
            }
            Mnemonic::Popfq => {
                let r = self.rsp;
                let f = self.read_mem(r, 8);
                self.rsp = self.rsp.wrapping_add(8);
                self.unpack_flags(f);
            }
            Mnemonic::Add | Mnemonic::Adc => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let c = u64::from(m == Mnemonic::Adc && self.cf);
                let r = a.wrapping_add(b).wrapping_add(c);
                self.cf = (r & mask(sz)) < (a & mask(sz)) || (c == 1 && (b & mask(sz)) == mask(sz));
                self.of = ((!(a ^ b)) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Cmp => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let c = u64::from(m == Mnemonic::Sbb && self.cf);
                let r = a.wrapping_sub(b).wrapping_sub(c);
                self.cf = (a & mask(sz)) < (b & mask(sz)).wrapping_add(c);
                self.of = ((a ^ b) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                if m != Mnemonic::Cmp {
                    self.store0(ins, r & mask(sz));
                }
            }
            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor | Mnemonic::Test => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let r = match m {
                    Mnemonic::And | Mnemonic::Test => a & b,
                    Mnemonic::Or => a | b,
                    _ => a ^ b,
                };
                self.cf = false;
                self.of = false;
                self.set_pzs(r, sz);
                if m != Mnemonic::Test {
                    self.store0(ins, r & mask(sz));
                }
            }
            Mnemonic::Not => {
                let a = self.src(ins, 0);
                self.store0(ins, !a & mask(sz));
            }
            Mnemonic::Neg => {
                let a = self.src(ins, 0);
                let r = 0u64.wrapping_sub(a);
                self.cf = (a & mask(sz)) != 0;
                self.of = (a & r & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Inc => {
                let a = self.src(ins, 0);
                let r = a.wrapping_add(1);
                self.of = ((!(a ^ 1)) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Dec => {
                let a = self.src(ins, 0);
                let r = a.wrapping_sub(1);
                self.of = ((a ^ 1) & (a ^ r) & msb(sz)) != 0;
                self.set_pzs(r, sz);
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Bswap => {
                let a = self.reg(ins.op_register(0));
                let v = if sz == 4 {
                    u64::from(u32::try_from(a & u64::from(u32::MAX)).unwrap_or(0).swap_bytes())
                } else {
                    a.swap_bytes()
                };
                self.set_reg(ins.op_register(0), v);
            }
            Mnemonic::Rol | Mnemonic::Ror => {
                let a = self.src(ins, 0) & mask(sz);
                let bits = sz * 8;
                let n = u32::try_from(self.src(ins, 1) & if bits == 64 { 63u64 } else { 31u64 })
                    .unwrap_or(0);
                // x86 masks the count to 5/6 bits, but the operand may be 8/16/32-bit,
                // so the masked count can exceed the width -- reduce modulo `bits` to
                // get the effective rotation and keep `bits - eff` in range (0 would
                // make `a << bits` a full-width shift / UB, so guard it as identity).
                let eff = n % bits;
                let v = if eff == 0 {
                    a
                } else if m == Mnemonic::Rol {
                    ((a << eff) | (a >> (bits - eff))) & mask(sz)
                } else {
                    ((a >> eff) | (a << (bits - eff))) & mask(sz)
                };
                if n > 0 {
                    self.cf = if m == Mnemonic::Rol { v & 1 != 0 } else { v & msb(sz) != 0 };
                }
                self.store0(ins, v);
            }
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar => {
                let a = self.src(ins, 0) & mask(sz);
                let bits = sz * 8;
                let n = u32::try_from(self.src(ins, 1) & if bits == 64 { 63u64 } else { 31u64 })
                    .unwrap_or(0);
                let v = match m {
                    Mnemonic::Shl | Mnemonic::Sal => (a << n) & mask(sz),
                    Mnemonic::Shr => a >> n,
                    _ => {
                        let s = if a & msb(sz) != 0 { a | !mask(sz) } else { a };
                        (((s as i64) >> n) as u64) & mask(sz)
                    }
                };
                if n > 0 && n <= bits {
                    self.cf = match m {
                        Mnemonic::Shl | Mnemonic::Sal => (a >> (bits - n)) & 1 != 0,
                        _ => (a >> (n - 1)) & 1 != 0,
                    };
                }
                self.set_pzs(v, sz);
                self.store0(ins, v);
            }
            Mnemonic::Bt => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1) & 63;
                self.cf = (a >> b) & 1 != 0;
            }
            Mnemonic::Xadd => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                let r = a.wrapping_add(b);
                self.cf = (r & mask(sz)) < (a & mask(sz));
                self.set_pzs(r, sz);
                let s = ins.op_register(1);
                self.set_reg(s, a & mask(sz));
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1) & u64::from(sz * 8 - 1);
                self.cf = (a >> b) & 1 != 0;
                let bit = 1u64 << b;
                let r = match m {
                    Mnemonic::Bts => a | bit,
                    Mnemonic::Btr => a & !bit,
                    _ => a ^ bit,
                };
                self.store0(ins, r & mask(sz));
            }
            Mnemonic::Xchg => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                self.store0(ins, b);
                // op1 is a register (xchg r/m, r): write a back to it.
                if ins.op_kind(1) == OpKind::Register {
                    self.set_reg(ins.op_register(1), a & mask(self.op_size(ins, 1)));
                }
            }
            Mnemonic::Mul | Mnemonic::Imul if ins.op_count() == 3 => {
                // imul r, r/m, imm
                let b = self.src(ins, 1);
                let c = self.src(ins, 2);
                self.store0(ins, b.wrapping_mul(c) & mask(sz));
            }
            Mnemonic::Imul if ins.op_count() == 2 => {
                let a = self.src(ins, 0);
                let b = self.src(ins, 1);
                self.store0(ins, a.wrapping_mul(b) & mask(sz));
            }
            Mnemonic::Stc => self.cf = true,
            Mnemonic::Clc => self.cf = false,
            Mnemonic::Cmc => self.cf = !self.cf,
            // conditional move / set-byte: decode via the instruction's own CC.
            _ if is_cmov(m) => {
                if self.cond(ins.condition_code()) {
                    let v = self.src(ins, 1);
                    self.store0(ins, v & mask(sz));
                }
            }
            _ if is_setcc(m) => {
                let v = u64::from(self.cond(ins.condition_code()));
                self.store0(ins, v);
            }
            Mnemonic::Call => {
                // position-independence `call $+5`: push the return address.
                self.rsp = self.rsp.wrapping_sub(8);
                let r = self.rsp;
                self.write_mem(r, 8, next);
            }
            _ => { /* unmodeled: best-effort no-op on data */ }
        }
    }

    fn cond(&self, c: iced_x86::ConditionCode) -> bool {
        use iced_x86::ConditionCode as C;
        match c {
            C::b => self.cf,
            C::ae => !self.cf,
            C::e => self.zf,
            C::ne => !self.zf,
            C::be => self.cf || self.zf,
            C::a => !self.cf && !self.zf,
            C::s => self.sf,
            C::ns => !self.sf,
            C::p => self.pf,
            C::np => !self.pf,
            C::l => self.sf != self.of,
            C::ge => self.sf == self.of,
            C::le => self.zf || (self.sf != self.of),
            C::g => !self.zf && (self.sf == self.of),
            C::o => self.of,
            C::no => !self.of,
            _ => false,
        }
    }
    fn pack_flags(&self) -> u64 {
        u64::from(self.cf)
            | (u64::from(self.pf) << 2)
            | (u64::from(self.zf) << 6)
            | (u64::from(self.sf) << 7)
            | (u64::from(self.of) << 11)
    }
    fn unpack_flags(&mut self, f: u64) {
        self.cf = f & 1 != 0;
        self.pf = (f >> 2) & 1 != 0;
        self.zf = (f >> 6) & 1 != 0;
        self.sf = (f >> 7) & 1 != 0;
        self.of = (f >> 11) & 1 != 0;
    }
}

fn decode_at(pe: &PeImage<'_>, va: u64) -> Option<(Instruction, Vec<u8>)> {
    let base = pe.optional.image_base.0;
    let rva = Rva(u32::try_from(va.checked_sub(base)?).ok()?);
    let off = usize::try_from(pe.rva_to_file_offset(rva).ok()?.0).ok()?;
    let data = pe.data();
    let bytes = data.get(off..(off + 16).min(data.len()))?.to_vec();
    let mut dec = Decoder::with_ip(64, &bytes, va, DecoderOptions::NONE);
    let ins = dec.decode();
    let len = ins.len();
    Some((ins, bytes[..len].to_vec()))
}

/// Runtime VM register seed for stream decoding. The VIP/key/handler-base of a
/// virtualized function are CONSTANTS for that function (the bytecode is fixed;
/// only the data it processes varies), so observing them once is sound for an
/// all-inputs decode.
#[derive(Clone, Debug)]
pub struct VmSeed {
    pub regs: Vec<(Register, u64)>,
    /// Observed VM-stack/frame memory `(address, qword)` at the seed dispatch, so
    /// the handlers read real operands instead of zero scratch.
    pub mem: Vec<(u64, u64)>,
    pub dispatch_reg: Register,
    pub vip_reg: Register,
    pub key_reg: Register,
    pub vsp_reg: Register,
}

/// One decoded VM instruction: the handler the shared dispatch jumped to, with the
/// VM state (VIP/key/VSP) observed at that dispatch.
#[derive(Clone, Debug)]
pub struct VmStreamStep {
    pub handler: Va,
    pub vip: u64,
    pub key: u64,
    pub vsp: u64,
}

/// Semantically stream-decode the VM program from the shared dispatch at
/// `dispatch_va`, seeded with the runtime VM register state. Walks
/// handler -> shared dispatch -> handler by EXECUTING each handler's own native
/// decode code, so the self-indexed read `[vip+reg*8]` and data-dependent VIP
/// advance are handled by execution -- no parametric codec needed (the sound
/// realization of codec recovery for VMs the static model cannot parametrize).
///
/// Increment 1: concrete decode. Control flow that depends on symbolic VM-stack
/// DATA (a VM conditional branch) follows the one arm the concrete state selects;
/// branch forking to recover the full VmCfg is the next step.
#[must_use]
pub fn semantic_stream_decode(
    pe: &PeImage<'_>,
    dispatch_va: u64,
    seed: &VmSeed,
    max_handlers: usize,
    max_steps: usize,
) -> Vec<VmStreamStep> {
    let mut e = Exec::new(pe, dispatch_va);
    for &(r, v) in &seed.regs {
        e.set_reg(r, v);
    }
    for &(addr, v) in &seed.mem {
        e.write_mem(addr, 8, v);
    }
    e.rip = dispatch_va;
    let debug = std::env::var("VMPX_STREAM_DEBUG").is_ok();
    let mut steps: Vec<VmStreamStep> = Vec::new();
    let mut total = 0usize;
    while steps.len() < max_handlers {
        let Some((ins, _)) = decode_at(pe, e.rip) else {
            if debug { eprintln!("[stream] decode failed at rip={:#x} after {} steps, {} handlers", e.rip, total, steps.len()); }
            break;
        };
        total += 1;
        if total > max_steps {
            break;
        }
        let flow = ins.flow_control();
        if debug && (total < 60 || total % 500 == 0) {
            eprintln!("[stream] {:#x}: {:?} {:?}", e.rip, flow, ins.mnemonic());
        }
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch => {
                // target of `jmp reg` / `jmp [mem]` = the operand's value.
                let target = e.src(&ins, 0);
                if e.rip == dispatch_va {
                    // the shared VM dispatch: record the handler about to run.
                    let handler = e.reg(seed.dispatch_reg);
                    steps.push(VmStreamStep {
                        handler: Va(handler),
                        vip: e.reg(seed.vip_reg),
                        key: e.reg(seed.key_reg),
                        vsp: e.reg(seed.vsp_reg),
                    });
                    if handler == 0 || pe.optional.image_base.checked_rva_of(Va(handler)).is_none() {
                        if debug { eprintln!("[stream] stop: handler out of image {handler:#x}"); }
                        break;
                    }
                    e.rip = handler;
                } else {
                    // intra-handler computed jump (routes toward the dispatch): follow.
                    if target == 0 || pe.optional.image_base.checked_rva_of(Va(target)).is_none() {
                        if debug { eprintln!("[stream] stop: computed jmp target out of image {target:#x} @{:#x}", e.rip); }
                        break;
                    }
                    e.rip = target;
                }
            }
            FlowControl::IndirectCall => {
                // an indirect call inside a handler (API / helper): push the return
                // address and step over the callee.
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                e.rip = next;
            }
            FlowControl::Return => {
                // VMProtect uses `push target; ret` as a computed jump. Pop it: if
                // the target is in the VM image it is a dispatch, so continue; if it
                // leaves the image it is a real return to native (vmexit).
                let r = e.rsp;
                let target = e.read_mem(r, 8);
                e.rsp = e.rsp.wrapping_add(8);
                if target != 0 && pe.optional.image_base.checked_rva_of(Va(target)).is_some() {
                    e.rip = target;
                } else {
                    if debug { eprintln!("[stream] stop: RET to native {target:#x} after {} handlers", steps.len()); }
                    break;
                }
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let t = ins.near_branch64();
                e.rip = if t != 0 { t } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                e.rip = if taken { ins.near_branch64() } else { next };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let t = ins.near_branch64();
                e.rip = if t != 0 { t } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
    }
    steps
}

/// One recovered VM dispatch from a semantic handler-stream walk: the handler the
/// VM transferred to and the native site that dispatched to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SemanticHandlerStep {
    pub index: usize,
    /// The handler entry the dispatch transferred to.
    pub handler: Va,
    /// The native `jmp reg` / `push;ret` site that performed the dispatch.
    pub dispatch_site: Va,
    /// RSP at the dispatch (a VSP proxy; folds VM-stack depth changes).
    pub vsp: u64,
}

/// Concretely execute a mutation-saturated VM entry from its bootstrap through the
/// handler stream, recovering the sequence of handlers it dispatches to. This is
/// the semantic-decode mode: where the parametric codec cannot be parametrized
/// (perturb/compensate VIP mutation, interleaved junk, call-based decode
/// subroutines), execution of the real bytes resolves every dispatch directly.
///
/// Soundness and scope. The walk is concrete: it executes exactly the native
/// decode the protector emitted, so each recovered handler is the one the VM truly
/// runs for this (input-independent) bytecode -- the same basis as [`VmSeed`] and
/// [`semantic_stream_decode`]. It distinguishes a VM dispatch from an ordinary
/// subroutine return by call-depth balance: a `ret` that unwinds a `call` we
/// entered is intra-handler flow; a `jmp reg` or an unmatched `push target; ret`
/// is a dispatch. A VM data-conditional branch is followed on the one arm the
/// concrete state selects (loops are broken after one iteration via the per-handler
/// visited set), so the result is one concrete path through the handler graph, not
/// a forked full CFG -- labelled accordingly by the caller. It stops at the first
/// out-of-image transfer (vmexit to native) or the handler/step budget.
#[must_use]
pub fn semantic_handler_stream(
    pe: &PeImage<'_>,
    start_rva: Rva,
    max_handlers: usize,
    max_steps: usize,
) -> Vec<SemanticHandlerStep> {
    semantic_handler_stream_seeded(pe, start_rva, max_handlers, max_steps, &[])
}

/// As [`semantic_handler_stream`], but with explicit live-in register seeds
/// (applied after any `VMPX_SEMCFG_SEED_REG` env seeds). Used by the VIP-search
/// sweep to score candidate (VIP/handler-base/key) contexts in-process without
/// per-candidate env mutation.
#[must_use]
pub fn semantic_handler_stream_seeded(
    pe: &PeImage<'_>,
    start_rva: Rva,
    max_handlers: usize,
    max_steps: usize,
    extra_seeds: &[(Register, u64)],
) -> Vec<SemanticHandlerStep> {
    let base = pe.optional.image_base.0;
    let Some(start_va) = base.checked_add(u64::from(start_rva.0)) else {
        return Vec::new();
    };
    let in_image = |va: u64| va != 0 && pe.optional.image_base.checked_rva_of(Va(va)).is_some();
    let debug = std::env::var_os("VMPX_SEMCFG_DEBUG").is_some();
    let mut e = Exec::new(pe, start_va);
    // Hypothesis-testing seed for live-in VM-context registers (e.g. a VIP/base a
    // packer runtime establishes before the entry). `VMPX_SEMCFG_SEED_REG=r8:0x..,
    // rbp:0x..`. Diagnostic only -- a cold static walk never needs it.
    if let Ok(spec) = std::env::var("VMPX_SEMCFG_SEED_REG") {
        for part in spec.split(',') {
            if let Some((name, value)) = part.split_once(':') {
                let v = u64::from_str_radix(value.trim().trim_start_matches("0x"), 16).unwrap_or(0);
                if let Some(reg) = parse_reg(name.trim()) {
                    e.set_reg(reg, v);
                }
            }
        }
    }
    for &(reg, value) in extra_seeds {
        e.set_reg(reg, value);
    }
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps: Vec<SemanticHandlerStep> = Vec::new();
    let mut total = 0usize;
    // Native call-return balance: a `ret` is a VM `push;ret` dispatch only at
    // depth 0 (unmatched); a matched `ret` unwinds a decode subroutine we entered.
    let mut depth: i64 = 0;
    loop {
        if total > max_steps || steps.len() >= max_handlers {
            break;
        }
        let Some((ins, _)) = decode_at(pe, e.rip) else {
            if debug {
                eprintln!("[semcfg] decode failed @ {:#x} after {} handlers", e.rip, steps.len());
            }
            break;
        };
        total += 1;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        let site = e.rip;
        if debug {
            let dbg_n: usize = std::env::var("VMPX_SEMCFG_DEBUG_N")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(60);
            if total <= dbg_n {
                let mem = (0..ins.op_count())
                    .find(|&o| ins.op_kind(o) == OpKind::Memory)
                    .map(|_| {
                        let ea = e.ea(&ins);
                        let img = pe.optional.image_base.checked_rva_of(Va(ea)).is_some();
                        format!(" mem EA={ea:#x} in_image={img}")
                    })
                    .unwrap_or_default();
                eprintln!(
                    "[semtrace {total:>4}] {site:#x} {:<8?} rsp={:#x} r8={:#x} r10={:#x} rbx={:#x} rdx={:#x} rbp={:#x} r9={:#x} d={depth}{mem}",
                    ins.mnemonic(),
                    e.reg(Register::RSP),
                    e.reg(Register::R8),
                    e.reg(Register::R10),
                    e.reg(Register::RBX),
                    e.reg(Register::RDX),
                    e.reg(Register::RBP),
                    e.reg(Register::R9),
                );
            }
        }
        match flow {
            FlowControl::IndirectBranch => {
                // `jmp reg` -- a VM dispatch to the next handler.
                let target = e.src(&ins, 0);
                if !in_image(target) {
                    if debug {
                        eprintln!("[semcfg] jmp out-of-image {target:#x} @ {site:#x}: vmexit");
                    }
                    break;
                }
                steps.push(SemanticHandlerStep {
                    index: steps.len(),
                    handler: Va(target),
                    dispatch_site: Va(site),
                    vsp: e.rsp,
                });
                visited.clear();
                e.rip = target;
            }
            FlowControl::Return => {
                let popped = e.read_mem(e.rsp, 8);
                e.rsp = e.rsp.wrapping_add(8);
                if depth > 0 {
                    // Matched return from a decode subroutine: intra-handler flow.
                    depth -= 1;
                    if !in_image(popped) {
                        break;
                    }
                    e.rip = popped;
                } else {
                    // Unmatched `push target; ret`: a VM dispatch.
                    if !in_image(popped) {
                        if debug {
                            eprintln!("[semcfg] ret out-of-image {popped:#x} @ {site:#x}: vmexit");
                        }
                        break;
                    }
                    steps.push(SemanticHandlerStep {
                        index: steps.len(),
                        handler: Va(popped),
                        dispatch_site: Va(site),
                        vsp: e.rsp,
                    });
                    visited.clear();
                    e.rip = popped;
                }
            }
            FlowControl::IndirectCall => {
                // API / helper call: step over (do not descend into foreign code).
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                e.rip = next;
            }
            FlowControl::Call => {
                // Direct call: a decode subroutine (step in, balanced by its ret) or
                // the `call $+5` PC-relative push idiom. Push the return and descend.
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                if target != 0 && in_image(target) {
                    depth += 1;
                    e.rip = target;
                } else {
                    e.rip = next;
                }
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        if debug && total <= 40 {
            eprintln!("[semcfg] {site:#x} {flow:?} {:?} -> rip={:#x} depth={depth} handlers={}", ins.mnemonic(), e.rip, steps.len());
        }
        visited.insert(e.rip);
    }
    steps
}

/// Execute the bootstrap concretely to its register-indirect dispatch and return
/// the handler address it transfers to. This is the executed ground truth for a
/// handler anchor the static codec model cannot derive -- a bytecode-indexed
/// handler base `lea handler,[opcode*k + const]`, where execution resolves the
/// runtime index that static const-folding cannot. Sound as a per-function
/// constant for the same reason [`VmSeed`] is: the decoded handler stream is fixed
/// (only the data it processes varies), so the first dispatch target is invariant.
///
/// Terminal handling mirrors [`semantic_bootstrap_trace`] exactly so the anchor is
/// resolved at the identical dispatch the trace stops at: `jmp reg` yields the
/// operand value; `push target; ret` yields the pushed target; an indirect call
/// terminal is not a handler dispatch and yields `None`.
pub fn semantic_dispatch_anchor(pe: &PeImage<'_>, start_rva: Rva, max_steps: usize) -> Option<Va> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let in_image = |va: u64| va != 0 && pe.optional.image_base.checked_rva_of(Va(va)).is_some();
    let mut e = Exec::new(pe, start_va);
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let (ins, _) = decode_at(pe, e.rip)?;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch => {
                let target = e.src(&ins, 0);
                return in_image(target).then_some(Va(target));
            }
            FlowControl::Return => {
                let target = e.read_mem(e.rsp, 8);
                return in_image(target).then_some(Va(target));
            }
            FlowControl::IndirectCall => return None,
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Ground-truth handler table recovered by concolic execution of a bootstrap whose
/// handler dispatch is RUNTIME-pointer-relative (VMProtect 3.12:
/// `add index,rsp; mov h,[index + stack_base + disp]`), where the handler table is
/// materialized on the stack during bootstrap and so cannot be read statically.
#[derive(Clone, Debug)]
pub struct ConcolicDispatchTable {
    /// The runtime VIP address the opcode byte was read from (the memory operand of
    /// the source load, resolved by concrete execution).
    pub vip_address: u64,
    /// Width in bytes of the opcode load.
    pub opcode_width: u32,
    /// `opcode_byte -> handler VA` at the first dispatch, for every opcode value
    /// whose dispatch lands in the image. Observed, not inferred.
    pub entries: Vec<(u8, Va)>,
}

impl ConcolicDispatchTable {
    /// Distinct handler VAs across the table, sorted, deduplicated -- the recovered
    /// handler set for the first dispatch.
    #[must_use]
    pub fn distinct_handlers(&self) -> Vec<Va> {
        let mut vas: Vec<Va> = self.entries.iter().map(|(_, va)| *va).collect();
        vas.sort_unstable_by_key(|va| va.0);
        vas.dedup();
        vas
    }
}

/// Why a concolic drive stopped.
enum DriveOutcome {
    /// Reached `stop_va`; carries the instruction decoded there.
    Reached(Instruction),
    /// Ran out of budget or hit an undecodable/dead end before `stop_va`.
    Exhausted,
}

/// Concretely execute the bootstrap from the current `e.rip`, FOLLOWING every
/// control transfer (direct and indirect calls/jumps/returns) with a real call
/// stack, until `e.rip == stop_va` (returns [`DriveOutcome::Reached`]) or the step
/// budget is spent. Unlike [`semantic_dispatch_anchor`], it does not stop at the
/// first indirect branch -- a runtime-relative bootstrap threads several indirect
/// calls before the handler dispatch, so all of them must be executed. A decode
/// loop is not hard-broken; the `visited` set only tie-breaks a conditional whose
/// decided arm was already taken, matching the existing drivers.
fn drive_following_all(
    pe: &PeImage<'_>,
    e: &mut Exec<'_>,
    stop_va: u64,
    max_steps: usize,
) -> DriveOutcome {
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        if e.rip == stop_va {
            return match decode_at(pe, e.rip) {
                Some((ins, _)) => DriveOutcome::Reached(ins),
                None => DriveOutcome::Exhausted,
            };
        }
        steps += 1;
        if steps > max_steps {
            return DriveOutcome::Exhausted;
        }
        let Some((ins, _)) = decode_at(pe, e.rip) else {
            return DriveOutcome::Exhausted;
        };
        let next = e.rip.wrapping_add(ins.len() as u64);
        match ins.flow_control() {
            FlowControl::IndirectBranch => {
                e.rip = e.src(&ins, 0);
            }
            FlowControl::Return => {
                let target = e.read_mem(e.rsp, 8);
                e.rsp = e.rsp.wrapping_add(8);
                e.rip = target;
            }
            FlowControl::Call => {
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::IndirectCall => {
                let target = e.src(&ins, 0);
                e.rsp = e.rsp.wrapping_sub(8);
                let r = e.rsp;
                e.write_mem(r, 8, next);
                e.rip = target;
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Resolve the in-image handler VA that the dispatch instruction (an indirect
/// branch, or a `ret` consuming a pushed target) transfers to, given machine state
/// `e` positioned at `dispatch`.
fn dispatch_target(pe: &PeImage<'_>, e: &Exec<'_>, dispatch: &Instruction) -> Option<Va> {
    let in_image = |va: u64| va != 0 && pe.optional.image_base.checked_rva_of(Va(va)).is_some();
    let target = match dispatch.flow_control() {
        FlowControl::IndirectBranch => e.src(dispatch, 0),
        FlowControl::Return => e.read_mem(e.rsp, 8),
        _ => return None,
    };
    in_image(target).then_some(Va(target))
}

/// Concolically recover the handler table of a runtime-relative dispatch
/// bootstrap. The opcode byte at the VIP is the only symbolic input; the rest of
/// the bootstrap -- including the stack-materialized handler table -- runs
/// concretely against the real image. For each opcode value the byte is
/// concretized at the runtime VIP address and the bootstrap is driven to
/// `dispatch_rva` (the recovered `jmp reg` / `push;ret` site), where the handler VA
/// is observed.
///
/// `source_load_rva` is the opcode load (`movzx r,[vip]`) and `dispatch_rva` the
/// dispatch tail, both recovered statically. The VIP's runtime address is resolved
/// by a concrete pass, so no static knowledge of the stack table layout is needed.
/// Sound as a per-dispatch observation: the decoded handler stream is fixed for the
/// function (only processed data varies), so the first-dispatch target per opcode
/// is invariant.
///
/// Fidelity note: the drive runs on the lightweight [`Exec`] interpreter, which is
/// broad but not a complete CPU (no `cqo`/`cdqe`/`div`, approximate flags, no page
/// semantics). The existing bootstrap drivers only ever run to the FIRST indirect
/// transfer, so deep following is untested there; over a long multi-layer bootstrap
/// with integrity math (VMProtect 3.12) the small gaps compound and register state
/// drifts, yielding an out-of-image dispatch. For such targets the enumeration must
/// run on the production emulator (vmpx-emulate, Unicorn-lockstep validated). This
/// function is faithful only when the dispatch is reachable in a short, fully
/// modelled path.
#[must_use]
pub fn concolic_dispatch_table(
    pe: &PeImage<'_>,
    start_rva: Rva,
    source_load_rva: Rva,
    dispatch_rva: Rva,
    max_steps: usize,
) -> Option<ConcolicDispatchTable> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let source_load_va = base.checked_add(u64::from(source_load_rva.0))?;
    let dispatch_va = base.checked_add(u64::from(dispatch_rva.0))?;

    // Pass 1: resolve the runtime VIP address and opcode width at the source load.
    let (vip_address, opcode_width) = {
        let mut probe = Exec::new(pe, start_va);
        match drive_following_all(pe, &mut probe, source_load_va, max_steps) {
            DriveOutcome::Reached(ins) => (
                probe.ea(&ins),
                u32::try_from(ins.memory_size().size()).unwrap_or(1).max(1),
            ),
            DriveOutcome::Exhausted => return None,
        }
    };

    // Pass 2: concretize the opcode byte across its domain, observe each dispatch.
    // The override is installed from the start -- the VIP address is in the bytecode
    // region, read only at the source load, so a pre-source read cannot collide.
    let mut entries = Vec::new();
    for opcode in 0u16..256 {
        let opcode = u8::try_from(opcode).unwrap_or(0);
        let mut e = Exec::new(pe, start_va);
        e.overrides.insert(vip_address, opcode);
        if let DriveOutcome::Reached(dispatch) =
            drive_following_all(pe, &mut e, dispatch_va, max_steps)
            && let Some(va) = dispatch_target(pe, &e, &dispatch)
        {
            entries.push((opcode, va));
        }
    }
    (!entries.is_empty()).then_some(ConcolicDispatchTable {
        vip_address,
        opcode_width,
        entries,
    })
}

/// Concretely execute the bootstrap from `start_rva` (the entry stub, so its
/// `push seed` seeds the stack) up to `stop_rva` (the encoded VIP load), then read
/// `regs`. The parametric `ConcreteBootstrapMachine` folds only simple arithmetic
/// off the seed; a VM whose VIP is decoded through indexed stack loads / richer
/// memory is resolved here instead. Returns `None` if a dispatch is hit before
/// `stop_rva` or the budget is exhausted.
pub(crate) fn semantic_register_values(
    pe: &PeImage<'_>,
    start_rva: Rva,
    stop_rva: Rva,
    regs: &[Register],
    max_steps: usize,
) -> Option<Vec<(Register, u64)>> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let stop_va = base.checked_add(u64::from(stop_rva.0))?;
    let mut e = Exec::new(pe, start_va);
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        if e.rip == stop_va {
            return Some(regs.iter().map(|&r| (r, e.reg(r))).collect());
        }
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let (ins, _) = decode_at(pe, e.rip)?;
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        match flow {
            FlowControl::IndirectBranch | FlowControl::Return | FlowControl::IndirectCall => {
                return None;
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}

/// Execute the bootstrap at `start_va` to its register-indirect dispatch, breaking
/// any decode loop after one iteration, and return the executed instruction
/// sequence as a [`DirectJumpTrace`] terminating at the `jmp reg` / `ret`.
pub fn semantic_bootstrap_trace(pe: &PeImage<'_>, start_rva: Rva, max_steps: usize) -> Option<DirectJumpTrace> {
    let base = pe.optional.image_base.0;
    let start_va = base.checked_add(u64::from(start_rva.0))?;
    let mut e = Exec::new(pe, start_va);
    let mut instructions: Vec<DecodedInstruction> = Vec::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > max_steps {
            return None;
        }
        let Some((ins, bytes)) = decode_at(pe, e.rip) else {
            if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                eprintln!(
                    "[diag] semantic trace diverged: undecodeable rip={:#x} after {} instrs (last={:?})",
                    e.rip,
                    instructions.len(),
                    instructions.last().map(|i| (i.va.0, i.instruction.mnemonic())),
                );
            }
            return None;
        };
        let rva = Rva(u32::try_from(e.rip.checked_sub(base)?).ok()?);
        instructions.push(DecodedInstruction {
            rva,
            va: Va(e.rip),
            bytes,
            instruction: ins,
        });
        let flow = ins.flow_control();
        let next = e.rip.wrapping_add(ins.len() as u64);
        // Close the fragment at `rva` with the given terminal kind.
        let close = |instructions, kind| {
            Some(DirectJumpTrace {
                entry: start_rva,
                fragments: vec![DirectJumpFragment {
                    start: start_rva,
                    end: rva,
                    instructions,
                    next_fragment: None,
                }],
                stop: DirectJumpTraceStop {
                    kind,
                    at: rva,
                    direct_target: None,
                    fallthrough: None,
                    detail: Some("semantic-bootstrap".to_owned()),
                },
                decoded_instructions: steps,
                conditional_continuations: Vec::new(),
            })
        };
        match flow {
            FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                // Real register-indirect dispatch terminal (`jmp reg`).
                return close(instructions, DirectJumpTraceStopKind::IndirectBranch);
            }
            FlowControl::Return => {
                // `push reg ; ret` IS the dispatch -- an indirect jump through the
                // handler register -- so it is a terminal. But VMProtect threads
                // the bootstrap with `push <imm/mem> ; ret` COMPUTED JUMPS; traced
                // naively each looks like a return and stops the trace early (133
                // instrs, never reaching the real `jmp reg` at 3000+ steps). The
                // concrete target is on the modeled stack, so FOLLOW it and carry on
                // to the real dispatch, only stopping on a register-dispatch ret, an
                // unresolved/zero target, or a back-edge (loop).
                let dispatch_ret = instructions.len() >= 2 && {
                    let prev = &instructions[instructions.len() - 2].instruction;
                    prev.mnemonic() == Mnemonic::Push && prev.op0_kind() == OpKind::Register
                };
                let target = e.read_mem(e.rsp, 8);
                e.rsp = e.rsp.wrapping_add(8);
                if dispatch_ret || target == 0 || visited.contains(&target) {
                    return close(instructions, DirectJumpTraceStopKind::Return);
                }
                e.rip = target;
            }
            FlowControl::UnconditionalBranch => {
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            FlowControl::ConditionalBranch => {
                e.exec_data(&ins, next);
                let taken = e.cond(ins.condition_code());
                let target = ins.near_branch64();
                // Break loops: if the flag-decided arm re-enters an executed
                // instruction, take the other (exit) arm instead.
                let decided = if taken { target } else { next };
                let other = if taken { next } else { target };
                e.rip = if visited.contains(&decided) && !visited.contains(&other) {
                    other
                } else {
                    decided
                };
            }
            FlowControl::Call => {
                // direct call: push return, continue into the target (the bootstrap
                // uses `call $+5` as a PC-relative push; a real call also steps in).
                e.exec_data(&ins, next);
                let target = ins.near_branch64();
                e.rip = if target != 0 { target } else { next };
            }
            _ => {
                e.exec_data(&ins, next);
                e.rip = next;
            }
        }
        visited.insert(e.rip);
    }
}
