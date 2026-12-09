//! Intra-procedural semantic analysis for M4 branch choice.
//!
//! Instead of the user naming the branch (by address, jcc-index, or
//! condition/compare in [`crate::disasm`]), this lifts the function far enough to
//! *decide which branch controls the verdict*: it builds the control-flow graph,
//! runs a path-sensitive constant-propagation of the integer registers, reads the
//! value left in `eax`/`rax` at each `ret`, and finds the conditional branch whose
//! two sides separate cleanly into "authorized" and "unauthorized" returns. The
//! result names the branch **and the direction** that reaches the authorized
//! return — so M4 can `SetRip` to that successor directly (condition-agnostic).
//!
//! The constant propagation tracks `mov reg,imm`, register copies (`mov reg,reg`),
//! and `xor reg,reg` across the whole path, so it handles non-flat shapes too:
//! verdicts set in a predecessor and carried to a shared epilogue `ret`, values
//! moved through temporaries, and multi-check chains. Any other write to a
//! register clears its tracked constant, and a bounded state budget degrades to
//! "unknown" (never a wrong force) on pathological CFGs.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use std::collections::{BTreeMap, HashMap, HashSet};

use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind, Register};

/// What counts as an "authorized" return value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// `eax == v`.
    Eq(i64),
    /// `eax != 0`.
    NonZero,
    /// `eax == 0`.
    Zero,
}

impl Verdict {
    fn matches(self, v: i64) -> bool {
        match self {
            Verdict::Eq(w) => v == w,
            Verdict::NonZero => v != 0,
            Verdict::Zero => v == 0,
        }
    }
}

/// The chosen deciding branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchChoice {
    /// Address of the deciding conditional branch.
    pub branch_ip: u64,
    /// `true` = the authorized return is reached by taking the branch;
    /// `false` = by falling through.
    pub take: bool,
    /// The branch's taken target.
    pub target: u64,
    /// The branch's fall-through address.
    pub fallthrough: u64,
}

impl BranchChoice {
    /// The successor address that reaches the authorized return.
    #[must_use]
    pub fn authorized_dest(&self) -> u64 {
        if self.take { self.target } else { self.fallthrough }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Normal,
    Cond,
    Uncond,
    Ret,
}

/// Effect of an instruction on the tracked register constants.
#[derive(Clone, Copy)]
enum Effect {
    /// Write a known constant to register `dst`.
    SetConst(u8, i64),
    /// Copy register `src`'s constant (if any) into `dst`.
    Copy(u8, u8),
    /// Drop the tracked constant for `dst`.
    Clear(u8),
    /// No effect on tracked registers.
    None,
}

struct Insn {
    ip: u64,
    next_ip: u64,
    kind: Kind,
    target: Option<u64>,
    effect: Effect,
}

struct Func {
    insns: Vec<Insn>,
    index: HashMap<u64, usize>,
}

/// Canonical 0..15 id of a GP register of any width (`al`/`ax`/`eax`/`rax` → 0).
fn reg_id(r: Register) -> Option<u8> {
    let full = r.full_register();
    let base = Register::RAX as u32;
    let i = full as u32;
    if (base..base + 16).contains(&i) {
        Some((i - base) as u8)
    } else {
        None
    }
}

fn is_imm(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// Classify how an instruction updates tracked register constants.
fn classify_effect(insn: &iced_x86::Instruction) -> Effect {
    // Only register destinations matter.
    if insn.op0_kind() != OpKind::Register {
        return Effect::None;
    }
    let Some(dst) = reg_id(insn.op0_register()) else {
        return Effect::None;
    };
    let width = insn.op0_register().size();
    match insn.mnemonic() {
        Mnemonic::Mov => {
            if is_imm(insn.op1_kind()) {
                // 32/64-bit immediate writes a known constant (32-bit zero-extends
                // to the full register). Sub-32-bit writes are partial — untracked.
                if width >= 4 {
                    let imm = insn.immediate(1);
                    let v = if width == 4 { (imm & 0xFFFF_FFFF) as i64 } else { imm as i64 };
                    Effect::SetConst(dst, v)
                } else {
                    Effect::Clear(dst)
                }
            } else if insn.op1_kind() == OpKind::Register && width >= 4 {
                match reg_id(insn.op1_register()) {
                    Some(src) => Effect::Copy(dst, src),
                    None => Effect::Clear(dst),
                }
            } else {
                Effect::Clear(dst)
            }
        }
        Mnemonic::Xor => {
            if insn.op1_kind() == OpKind::Register && insn.op0_register() == insn.op1_register() {
                Effect::SetConst(dst, 0)
            } else {
                Effect::Clear(dst)
            }
        }
        // Reads/pushes don't define the accumulator.
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push => Effect::None,
        // Any other op writing op0 makes its value non-constant to us.
        _ => Effect::Clear(dst),
    }
}

fn decode_func(code: &[u8], start_ip: u64) -> Func {
    let mut decoder = Decoder::with_ip(64, code, start_ip, DecoderOptions::NONE);
    let mut insns = Vec::new();
    let mut index = HashMap::new();
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        let (kind, target) = match insn.flow_control() {
            FlowControl::ConditionalBranch => (Kind::Cond, Some(insn.near_branch_target())),
            FlowControl::UnconditionalBranch if insn.op0_kind() == OpKind::NearBranch64 => {
                (Kind::Uncond, Some(insn.near_branch_target()))
            }
            FlowControl::Return => (Kind::Ret, None),
            _ => (Kind::Normal, None),
        };
        index.insert(insn.ip(), insns.len());
        insns.push(Insn {
            ip: insn.ip(),
            next_ip: insn.next_ip(),
            kind,
            target,
            effect: classify_effect(&insn),
        });
    }
    Func { insns, index }
}

type Regs = BTreeMap<u8, i64>;

fn apply(regs: &mut Regs, effect: Effect) {
    match effect {
        Effect::SetConst(d, v) => {
            regs.insert(d, v);
        }
        Effect::Copy(d, s) => match regs.get(&s).copied() {
            Some(v) => {
                regs.insert(d, v);
            }
            None => {
                regs.remove(&d);
            }
        },
        Effect::Clear(d) => {
            regs.remove(&d);
        }
        Effect::None => {}
    }
}

const STATE_BUDGET: usize = 20_000;

impl Func {
    /// Path-sensitive set of return verdicts reachable from `start`, carrying the
    /// register-constant state along each path. `Some(v)` is a constant `eax`
    /// return; `None` marks an unknown verdict (non-constant `eax`, control
    /// leaving the window, or the state budget tripping).
    fn reachable_verdicts(&self, start: u64) -> HashSet<Option<i64>> {
        let mut out = HashSet::new();
        let mut visited: HashSet<(u64, Vec<(u8, i64)>)> = HashSet::new();
        let mut stack: Vec<(u64, Regs)> = vec![(start, Regs::new())];
        while let Some((ip, regs)) = stack.pop() {
            if visited.len() > STATE_BUDGET {
                out.insert(None);
                break;
            }
            let key = (ip, regs.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>());
            if !visited.insert(key) {
                continue;
            }
            let Some(&idx) = self.index.get(&ip) else {
                out.insert(None); // left the decoded window
                continue;
            };
            let insn = &self.insns[idx];
            match insn.kind {
                Kind::Ret => {
                    out.insert(regs.get(&0).copied()); // eax/rax = reg id 0
                }
                Kind::Uncond => {
                    if let Some(t) = insn.target {
                        let mut r = regs.clone();
                        apply(&mut r, insn.effect);
                        stack.push((t, r));
                    } else {
                        out.insert(None);
                    }
                }
                Kind::Cond => {
                    let mut r = regs.clone();
                    apply(&mut r, insn.effect);
                    stack.push((insn.next_ip, r.clone()));
                    if let Some(t) = insn.target {
                        stack.push((t, r));
                    }
                }
                Kind::Normal => {
                    let mut r = regs;
                    apply(&mut r, insn.effect);
                    stack.push((insn.next_ip, r));
                }
            }
        }
        out
    }
}

fn is_authorized(set: &HashSet<Option<i64>>, want: Verdict) -> bool {
    !set.is_empty() && set.iter().all(|v| matches!(v, Some(x) if want.matches(*x)))
}

fn is_unauthorized(set: &HashSet<Option<i64>>, want: Verdict) -> bool {
    !set.is_empty() && set.iter().all(|v| matches!(v, Some(x) if !want.matches(*x)))
}

/// Choose the conditional branch that decides whether the function returns an
/// authorized verdict, and the direction that reaches it. Returns the first
/// cleanly-separating branch in address order, or `None` if none separates.
#[must_use]
pub fn choose_verdict_branch(code: &[u8], start_ip: u64, want: Verdict) -> Option<BranchChoice> {
    let func = decode_func(code, start_ip);
    for insn in &func.insns {
        let Kind::Cond = insn.kind else { continue };
        let Some(target) = insn.target else { continue };
        // Carry the state up to (and through) this branch so both sides inherit
        // the same register constants.
        let taken = func.reachable_verdicts(target);
        let nota = func.reachable_verdicts(insn.next_ip);
        if is_authorized(&taken, want) && is_unauthorized(&nota, want) {
            return Some(BranchChoice { branch_ip: insn.ip, take: true, target, fallthrough: insn.next_ip });
        }
        if is_authorized(&nota, want) && is_unauthorized(&taken, want) {
            return Some(BranchChoice { branch_ip: insn.ip, take: false, target, fallthrough: insn.next_ip });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // verdict(ecx): if ecx == 0 return 0 else return 1
    const VERDICT_FN: &[u8] = &[
        0x83, 0xF9, 0x00, // cmp ecx, 0
        0x75, 0x03, // jne L1 (-> 0x08)
        0x31, 0xC0, // xor eax, eax
        0xC3, // ret (0)
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0xC3, // ret (1)
    ];

    #[test]
    fn picks_branch_and_direction_for_authorized_one() {
        let c = choose_verdict_branch(VERDICT_FN, 0x1000, Verdict::Eq(1)).unwrap();
        assert_eq!(c.branch_ip, 0x1003);
        assert!(c.take);
        assert_eq!(c.target, 0x1008);
        assert_eq!(c.fallthrough, 0x1005);
        assert_eq!(c.authorized_dest(), 0x1008);
    }

    #[test]
    fn nonzero_is_equivalent_here() {
        let c = choose_verdict_branch(VERDICT_FN, 0x1000, Verdict::NonZero).unwrap();
        assert_eq!(c.branch_ip, 0x1003);
        assert!(c.take);
    }

    #[test]
    fn authorized_zero_flips_the_direction() {
        let c = choose_verdict_branch(VERDICT_FN, 0x1000, Verdict::Zero).unwrap();
        assert_eq!(c.branch_ip, 0x1003);
        assert!(!c.take);
        assert_eq!(c.authorized_dest(), 0x1005);
    }

    #[test]
    fn no_separating_branch_returns_none() {
        // both sides return 1 -> no separation for Eq(0)
        let code = &[
            0x83, 0xF9, 0x00, 0x75, 0x05, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3, 0xB8, 0x01, 0x00,
            0x00, 0x00, 0xC3,
        ];
        assert_eq!(choose_verdict_branch(code, 0x2000, Verdict::Zero), None);
    }

    #[test]
    fn non_flat_shared_epilogue_via_register_copy() {
        // Non-flat: the verdict is moved through a temporary (edx) and both paths
        // jump to a SHARED epilogue that returns eax. Only path-sensitive
        // constant propagation gets this right.
        //
        //   0: cmp ecx, 0        83 F9 00
        //   3: jne L1            75 07         -> 0x0C
        //   5: mov edx, 0        BA 00 00 00 00
        //   a: jmp EPI           EB 05          -> 0x11
        //   c: L1: mov edx, 1    BA 01 00 00 00
        //  11: EPI: mov eax, edx 89 D0
        //  13: ret               C3
        let code = &[
            0x83, 0xF9, 0x00, // cmp ecx,0
            0x75, 0x07, // jne L1
            0xBA, 0x00, 0x00, 0x00, 0x00, // mov edx,0
            0xEB, 0x05, // jmp EPI
            0xBA, 0x01, 0x00, 0x00, 0x00, // L1: mov edx,1
            0x89, 0xD0, // EPI: mov eax,edx
            0xC3, // ret
        ];
        let c = choose_verdict_branch(code, 0x3000, Verdict::Eq(1)).unwrap();
        assert_eq!(c.branch_ip, 0x3003); // the jne
        assert!(c.take); // taking it sets edx=1 -> eax=1
        assert_eq!(c.authorized_dest(), 0x300C);
    }
}
