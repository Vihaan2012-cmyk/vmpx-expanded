//! Static-fact extraction (M1): mine role signals from a function's own code
//! with no run, producing a [`StaticFacts`] that fuses into the same relation
//! graph the dynamic detectors feed. This is the "static facts + concrete
//! traces" half of the thesis that [`crate::evidence::Evidence`] promised.
//!
//! It is deliberately shallow and fail-open: it decodes the linear body, notes
//! small-immediate advances (VIP step / add-delta dispatch), the terminal
//! indirect-branch register (handler), and memory base registers (pointer
//! candidates). Nothing here needs to be exhaustive -- a static fact is a *prior*
//! the weighted role solve weighs against the dynamic evidence, not a verdict.

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

use crate::evidence::{StaticFacts, gpr_index};

/// Largest immediate still counted as a monotonic "step" (mirrors the dynamic
/// [`crate::detectors`] `STEP_BOUND`): a VIP/handler pointer advances by a few
/// bytes, a data computation by arbitrary amounts.
const STEP_BOUND: u64 = 0x40;

/// Decode up to `max_insns` instructions of `code` (loaded at `entry_va`) and
/// mine the static role signals. Stops at the first terminal transfer so the
/// terminal-dispatch register reflects the function's own exit.
#[must_use]
pub fn extract(code: &[u8], entry_va: u64, max_insns: usize) -> StaticFacts {
    let mut facts = StaticFacts::default();
    let mut dec = Decoder::with_ip(64, code, entry_va, DecoderOptions::NONE);
    let mut inst = Instruction::default();
    let mut seen_deref: Vec<Register> = Vec::new();
    let mut n = 0usize;

    while dec.can_decode() && n < max_insns {
        dec.decode_out(&mut inst);
        n += 1;

        // Small-immediate advance: `add/sub reg, imm` with a reg destination.
        if matches!(inst.mnemonic(), Mnemonic::Add | Mnemonic::Sub)
            && inst.op0_kind() == OpKind::Register
            && matches!(inst.op1_kind(), OpKind::Immediate8 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32 | OpKind::Immediate32to64)
        {
            let reg = canon(inst.op0_register());
            if gpr_index(reg).is_some() {
                let imm = inst.immediate(1);
                let mag = imm.min(imm.wrapping_neg());
                if mag != 0 && mag <= STEP_BOUND && !facts.advance_sites.iter().any(|&(r, _)| r == reg) {
                    facts.advance_sites.push((reg, mag));
                }
            }
        }

        // Memory base registers: any `[base + ...]` operand.
        for i in 0..inst.op_count() {
            if inst.op_kind(i) == OpKind::Memory {
                let base = canon(inst.memory_base());
                if gpr_index(base).is_some() && !seen_deref.contains(&base) {
                    seen_deref.push(base);
                }
            }
        }

        // VM-stack-pointer init: `mov reg, rsp` or `lea reg, [rsp/rbp ± disp]`.
        // The destination register is being seeded from the stack pointer -- the
        // static signature of a VSP.
        if inst.op0_kind() == OpKind::Register {
            let dst = canon(inst.op0_register());
            let seeded_from_rsp = match inst.mnemonic() {
                Mnemonic::Mov => {
                    inst.op1_kind() == OpKind::Register && canon(inst.op1_register()) == Register::RSP
                }
                Mnemonic::Lea => {
                    inst.op1_kind() == OpKind::Memory
                        && matches!(canon(inst.memory_base()), Register::RSP | Register::RBP)
                }
                _ => false,
            };
            if seeded_from_rsp
                && dst != Register::RSP
                && gpr_index(dst).is_some()
                && !facts.stack_trackers.contains(&dst)
            {
                facts.stack_trackers.push(dst);
            }
        }

        // Terminal indirect transfer: the handler/VM-RIP register at the exit.
        let flow = inst.flow_control();
        if matches!(flow, FlowControl::IndirectBranch | FlowControl::IndirectCall)
            && inst.op0_kind() == OpKind::Register
        {
            let reg = canon(inst.op0_register());
            if gpr_index(reg).is_some() {
                facts.dispatch_reg = Some(reg);
            }
            break;
        }
        // A direct return / branch also ends the linear body we trust.
        if matches!(flow, FlowControl::Return | FlowControl::UnconditionalBranch) {
            break;
        }
    }

    facts.deref_bases = seen_deref;
    facts
}

/// Fold a sub-width GPR (eax, ax, al, r8d, ...) to its 64-bit parent, so a
/// 32-bit advance on the VIP's low half still names the VIP.
fn canon(reg: Register) -> Register {
    if reg.is_gpr() { reg.full_register() } else { reg }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mines_advance_dispatch_and_deref() {
        // mov rax,[rbx+4] ; add rbx,4 ; jmp rsi
        //   48 8B 43 04      mov rax, [rbx+4]
        //   48 83 C3 04      add rbx, 4
        //   FF E6            jmp rsi
        let code = [
            0x48, 0x8B, 0x43, 0x04, //
            0x48, 0x83, 0xC3, 0x04, //
            0xFF, 0xE6,
        ];
        let f = extract(&code, 0x1000, 64);
        assert_eq!(f.advance_sites, vec![(Register::RBX, 4)]);
        assert_eq!(f.dispatch_reg, Some(Register::RSI));
        assert!(f.deref_bases.contains(&Register::RBX));
    }

    #[test]
    fn large_immediate_is_not_a_step() {
        // add rbx, 0x4000 (not a VIP-sized step) ; ret
        let code = [0x48, 0x81, 0xC3, 0x00, 0x40, 0x00, 0x00, 0xC3];
        let f = extract(&code, 0x1000, 64);
        assert!(f.advance_sites.is_empty(), "0x4000 is too large to be a VIP step");
    }

    #[test]
    fn detects_vsp_init_from_rsp() {
        // lea r9, [rsp-0x100] ; mov rbp, rsp ; ret
        //   4C 8D 8C 24 00 FF FF FF   lea r9, [rsp-0x100]
        //   48 8B EC                  mov rbp, rsp
        //   C3                        ret
        let code = [
            0x4C, 0x8D, 0x8C, 0x24, 0x00, 0xFF, 0xFF, 0xFF, //
            0x48, 0x8B, 0xEC, //
            0xC3,
        ];
        let f = extract(&code, 0x1000, 64);
        assert!(f.stack_trackers.contains(&Register::R9), "lea from rsp is a VSP init");
        assert!(f.stack_trackers.contains(&Register::RBP), "mov rbp,rsp is a VSP init");
    }

    #[test]
    fn sub_width_advance_folds_to_parent() {
        // add ebx, 2 (0x83 0xC3 0x02) -- 32-bit advance on the VIP low half.
        let code = [0x83, 0xC3, 0x02, 0xC3];
        let f = extract(&code, 0x1000, 64);
        assert_eq!(f.advance_sites, vec![(Register::RBX, 2)]);
    }
}
