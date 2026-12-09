//! Conditional-branch location for M4's `auto` / structured targets.
//!
//! `auto` means "find the branch the verdict turns on without the user hand-
//! computing its address". Given the function's code bytes, iced-x86 decodes the
//! instruction stream and returns the address of the `index`-th conditional
//! branch (jcc) — which is exactly the site the VEH ZF-flip arms.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind, Register};

/// A conditional-branch site with the compare that feeds it (the semantic
/// context a selector matches on).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JccSite {
    /// Address of the jcc instruction.
    pub ip: u64,
    /// Normalized condition mnemonic (`je`, `jne`, `jb`, `jae`, `jg`, ...).
    pub cond: String,
    /// Register of the most recent `cmp`/`test` op0, if any (`rax`, `eax`, ...).
    pub cmp_reg: Option<String>,
    /// Immediate of the most recent `cmp`/`test`, if its 2nd operand was one.
    pub cmp_imm: Option<i64>,
}

/// Fold jcc synonyms to a canonical form (`jz`→`je`, `jnz`→`jne`, `jc`→`jb`,
/// `jnc`→`jae`) so config and decoded mnemonics compare equal.
#[must_use]
pub fn canon_cond(s: &str) -> String {
    match s.to_ascii_lowercase().as_str() {
        "jz" => "je",
        "jnz" => "jne",
        "jc" => "jb",
        "jnc" => "jae",
        "jnb" => "jae",
        "jna" => "jbe",
        "jng" => "jle",
        "jnl" => "jge",
        other => other,
    }
    .to_owned()
}

fn cond_of(m: Mnemonic) -> Option<&'static str> {
    Some(match m {
        Mnemonic::Je => "je",
        Mnemonic::Jne => "jne",
        Mnemonic::Jb => "jb",
        Mnemonic::Jae => "jae",
        Mnemonic::Jbe => "jbe",
        Mnemonic::Ja => "ja",
        Mnemonic::Jl => "jl",
        Mnemonic::Jge => "jge",
        Mnemonic::Jle => "jle",
        Mnemonic::Jg => "jg",
        Mnemonic::Js => "js",
        Mnemonic::Jns => "jns",
        Mnemonic::Jo => "jo",
        Mnemonic::Jno => "jno",
        Mnemonic::Jp => "jp",
        Mnemonic::Jnp => "jnp",
        _ => return None,
    })
}

fn reg_name(r: Register) -> Option<String> {
    if r == Register::None {
        None
    } else {
        Some(format!("{r:?}").to_ascii_lowercase())
    }
}

fn operand_imm(insn: &iced_x86::Instruction, op: u32) -> Option<i64> {
    match insn.op_kind(op) {
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => Some(insn.immediate(op) as i64),
        _ => None,
    }
}

/// Collect every conditional-branch site in `code` (up to the first terminal
/// `ret`), each annotated with the `cmp`/`test` that most recently set its flags.
#[must_use]
pub fn collect_jcc(code: &[u8], start_ip: u64) -> Vec<JccSite> {
    let mut decoder = Decoder::with_ip(64, code, start_ip, DecoderOptions::NONE);
    let mut out = Vec::new();
    let mut last_cmp: Option<(Option<String>, Option<i64>)> = None;
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        match insn.mnemonic() {
            Mnemonic::Cmp | Mnemonic::Test => {
                let reg = if insn.op0_kind() == OpKind::Register {
                    reg_name(insn.op0_register())
                } else {
                    None
                };
                last_cmp = Some((reg, operand_imm(&insn, 1)));
            }
            _ => {}
        }
        if insn.flow_control() == FlowControl::ConditionalBranch {
            if let Some(cond) = cond_of(insn.mnemonic()) {
                let (cmp_reg, cmp_imm) = last_cmp.clone().unwrap_or((None, None));
                out.push(JccSite { ip: insn.ip(), cond: cond.to_owned(), cmp_reg, cmp_imm });
            }
        }
        if insn.flow_control() == FlowControl::Return {
            break;
        }
    }
    out
}

/// Select a branch site by semantic criteria: the condition mnemonic, the
/// register or immediate of its feeding compare. `before_ret` picks the last
/// match (closest to the return) instead of the `nth`-th.
#[must_use]
pub fn select_jcc(
    sites: &[JccSite],
    cond: Option<&str>,
    compares_reg: Option<&str>,
    compares_imm: Option<i64>,
    nth: usize,
    before_ret: bool,
) -> Option<u64> {
    let cond = cond.map(canon_cond);
    let reg = compares_reg.map(|r| r.to_ascii_lowercase());
    let matches: Vec<u64> = sites
        .iter()
        .filter(|s| cond.as_ref().is_none_or(|c| &s.cond == c))
        .filter(|s| reg.as_ref().is_none_or(|r| s.cmp_reg.as_deref() == Some(r.as_str())))
        .filter(|s| compares_imm.is_none_or(|i| s.cmp_imm == Some(i)))
        .map(|s| s.ip)
        .collect();
    if before_ret {
        matches.last().copied()
    } else {
        matches.get(nth).copied()
    }
}

/// Find the `index`-th conditional branch (jcc) at or after `start_ip` in `code`
/// (decoded as x64 with `start_ip` as the first instruction's address). Decoding
/// stops at the first terminal `ret`, so it stays within the function body.
#[must_use]
pub fn find_nth_jcc(code: &[u8], start_ip: u64, index: usize) -> Option<u64> {
    let mut decoder = Decoder::with_ip(64, code, start_ip, DecoderOptions::NONE);
    let mut seen = 0usize;
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        match insn.flow_control() {
            FlowControl::ConditionalBranch => {
                if seen == index {
                    return Some(insn.ip());
                }
                seen += 1;
            }
            FlowControl::Return => break,
            _ => {}
        }
    }
    None
}

/// Decode the (single) conditional branch at `start_ip` and return its
/// `(taken_target, fallthrough)` addresses. `None` if the first instruction is
/// not a near/short conditional branch.
#[must_use]
pub fn jcc_edges(code: &[u8], start_ip: u64) -> Option<(u64, u64)> {
    let mut decoder = Decoder::with_ip(64, code, start_ip, DecoderOptions::NONE);
    if !decoder.can_decode() {
        return None;
    }
    let insn = decoder.decode();
    if insn.is_invalid() || insn.flow_control() != FlowControl::ConditionalBranch {
        return None;
    }
    Some((insn.near_branch_target(), insn.next_ip()))
}

/// Count conditional branches in `code` up to the first terminal `ret` (for
/// plan/inspection output).
#[must_use]
pub fn count_jcc(code: &[u8], start_ip: u64) -> usize {
    let mut decoder = Decoder::with_ip(64, code, start_ip, DecoderOptions::NONE);
    let mut n = 0usize;
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        match insn.flow_control() {
            FlowControl::ConditionalBranch => n += 1,
            FlowControl::Return => break,
            _ => {}
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    // cmp rax,1 ; jz +5 ; xor eax,eax ; ret ; mov eax,1 ; ret
    const CODE: &[u8] = &[
        0x48, 0x83, 0xF8, 0x01, // cmp rax, 1          (offset 0, len 4)
        0x74, 0x05, // jz  +5              (offset 4, len 2)  <- jcc #0
        0x31, 0xC0, // xor eax, eax        (offset 6)
        0xC3, // ret                 (offset 8) -> stops here
    ];

    #[test]
    fn finds_first_conditional_branch() {
        assert_eq!(find_nth_jcc(CODE, 0x1000, 0), Some(0x1004));
    }

    #[test]
    fn none_past_the_ret() {
        // There is only one jcc before the ret.
        assert_eq!(find_nth_jcc(CODE, 0x1000, 1), None);
        assert_eq!(count_jcc(CODE, 0x1000), 1);
    }

    #[test]
    fn two_branches() {
        // test al,al ; jz +2 ; cmp rcx,rdx ; jne +2 ; ret
        let code = &[
            0x84, 0xC0, // test al, al
            0x74, 0x02, // jz +2        <- #0
            0x48, 0x39, 0xD1, // cmp rcx, rdx
            0x75, 0x02, // jne +2       <- #1
            0xC3, // ret
        ];
        assert_eq!(count_jcc(code, 0x2000), 2);
        assert_eq!(find_nth_jcc(code, 0x2000, 1), Some(0x2007));
    }

    // cmp eax, 5 ; je +2 ; cmp rcx, 0 ; jne +2 ; ret
    const SEM: &[u8] = &[
        0x83, 0xF8, 0x05, // cmp eax, 5        (0)
        0x74, 0x02, // je  +2            (3)  <- cond je, reg eax, imm 5
        0x48, 0x83, 0xF9, 0x00, // cmp rcx, 0        (5)
        0x75, 0x02, // jne +2            (9)  <- cond jne, reg rcx, imm 0
        0xC3, // ret
    ];

    #[test]
    fn collect_annotates_compare() {
        let sites = collect_jcc(SEM, 0x3000);
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].cond, "je");
        assert_eq!(sites[0].cmp_reg.as_deref(), Some("eax"));
        assert_eq!(sites[0].cmp_imm, Some(5));
        assert_eq!(sites[1].cond, "jne");
        assert_eq!(sites[1].cmp_reg.as_deref(), Some("rcx"));
        assert_eq!(sites[1].cmp_imm, Some(0));
    }

    #[test]
    fn select_by_condition_and_immediate() {
        let sites = collect_jcc(SEM, 0x3000);
        // the jne (jnz synonym) feeding on rcx==0
        assert_eq!(select_jcc(&sites, Some("jnz"), None, None, 0, false), Some(0x3009));
        // the branch comparing against immediate 5
        assert_eq!(select_jcc(&sites, None, None, Some(5), 0, false), Some(0x3003));
        // by register
        assert_eq!(select_jcc(&sites, None, Some("rcx"), None, 0, false), Some(0x3009));
        // last branch before the ret
        assert_eq!(select_jcc(&sites, None, None, None, 0, true), Some(0x3009));
        // no match
        assert_eq!(select_jcc(&sites, Some("jg"), None, None, 0, false), None);
    }
}
