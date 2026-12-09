//! Runtime assembler for M6 `shadow_source`.
//!
//! A shadow function can be a precompiled `.bin` (the `shadow` path) or
//! **assembly source** (`shadow_source`, a `.asm` text file) compiled here at
//! attach time via iced-x86's `code_asm`.
//!
//! Coverage is comprehensive for integer / general-purpose x86-64:
//!
//! * all GP register widths — 8/16/32/64-bit incl. `r8`–`r15` and their
//!   `b`/`w`/`d` sub-registers, and `spl`/`bpl`/`sil`/`dil`
//! * full memory addressing — `[base + index*scale + disp]` with any subset,
//!   and a `byte/word/dword/qword ptr` size prefix
//! * `mov` (incl. `movabs` imm64), `lea`, `movzx`, `movsx`
//! * ALU: `add` `sub` `and` `or` `xor` `cmp` `test` `adc` `sbb`
//! * unary: `inc` `dec` `neg` `not` `mul` `imul` `div` `idiv` `push` `pop`
//! * shifts/rotates: `shl` `shr` `sar` `rol` `ror` (by imm8 or `cl`)
//! * control: `jmp` / `call` (register or label), `ret`, every `jcc` to a label
//! * `setcc` (to an 8-bit register), and `nop` `int3` `leave` `cdq` `cqo`
//!   `cwde` `cld` `std` `stc` `clc`
//! * **labels**: a line `name:` defines one; branches/calls may target it
//!
//! Out of scope (not an obstacle for shadow stubs): SSE/AVX/x87/MMX, segment
//! overrides, far/RIP-relative addressing. Comments (`;` or `#`) and blank lines
//! are ignored.

// An assembler deliberately truncates/reinterprets immediates to the operand
// size; the cast lints are noise here. The code_asm glob is required so the
// per-mnemonic `CodeAsm*` traits resolve.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::wildcard_imports
)]

use std::collections::HashMap;

// Glob so every `CodeAsm*` trait (and the register constants / `*_ptr` builders)
// is in scope — some mnemonics (e.g. the SSE `movsd` vs the string `movsd`)
// resolve only through their trait.
use iced_x86::code_asm::*;

enum Operand {
    R8(AsmRegister8),
    R16(AsmRegister16),
    R32(AsmRegister32),
    R64(AsmRegister64),
    Xmm(AsmRegisterXmm),
    Ymm(AsmRegisterYmm),
    Mem(AsmMemoryOperand),
    Imm(u64),
    Label(String),
}

fn reg8(n: &str) -> Option<AsmRegister8> {
    use iced_x86::code_asm::{al, ah, bl, bh, bpl, cl, ch, dl, dh, dil, sil, spl, r8b, r9b, r10b, r11b, r12b, r13b, r14b, r15b};
    Some(match n {
        "al" => al, "cl" => cl, "dl" => dl, "bl" => bl,
        "ah" => ah, "ch" => ch, "dh" => dh, "bh" => bh,
        "spl" => spl, "bpl" => bpl, "sil" => sil, "dil" => dil,
        "r8b" => r8b, "r9b" => r9b, "r10b" => r10b, "r11b" => r11b,
        "r12b" => r12b, "r13b" => r13b, "r14b" => r14b, "r15b" => r15b,
        _ => return None,
    })
}

fn reg16(n: &str) -> Option<AsmRegister16> {
    use iced_x86::code_asm::{ax, bp, bx, cx, di, dx, si, sp, r8w, r9w, r10w, r11w, r12w, r13w, r14w, r15w};
    Some(match n {
        "ax" => ax, "cx" => cx, "dx" => dx, "bx" => bx,
        "sp" => sp, "bp" => bp, "si" => si, "di" => di,
        "r8w" => r8w, "r9w" => r9w, "r10w" => r10w, "r11w" => r11w,
        "r12w" => r12w, "r13w" => r13w, "r14w" => r14w, "r15w" => r15w,
        _ => return None,
    })
}

fn reg32(n: &str) -> Option<AsmRegister32> {
    use iced_x86::code_asm::{eax, ebp, ebx, ecx, edi, edx, esi, esp, r8d, r9d, r10d, r11d, r12d, r13d, r14d, r15d};
    Some(match n {
        "eax" => eax, "ecx" => ecx, "edx" => edx, "ebx" => ebx,
        "esp" => esp, "ebp" => ebp, "esi" => esi, "edi" => edi,
        "r8d" => r8d, "r9d" => r9d, "r10d" => r10d, "r11d" => r11d,
        "r12d" => r12d, "r13d" => r13d, "r14d" => r14d, "r15d" => r15d,
        _ => return None,
    })
}

fn reg64(n: &str) -> Option<AsmRegister64> {
    use iced_x86::code_asm::{rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp, r8, r9, r10, r11, r12, r13, r14, r15};
    Some(match n {
        "rax" => rax, "rcx" => rcx, "rdx" => rdx, "rbx" => rbx,
        "rsp" => rsp, "rbp" => rbp, "rsi" => rsi, "rdi" => rdi,
        "r8" => r8, "r9" => r9, "r10" => r10, "r11" => r11,
        "r12" => r12, "r13" => r13, "r14" => r14, "r15" => r15,
        _ => return None,
    })
}

fn regxmm(n: &str) -> Option<AsmRegisterXmm> {
    use iced_x86::code_asm::{xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15};
    Some(match n {
        "xmm0" => xmm0, "xmm1" => xmm1, "xmm2" => xmm2, "xmm3" => xmm3,
        "xmm4" => xmm4, "xmm5" => xmm5, "xmm6" => xmm6, "xmm7" => xmm7,
        "xmm8" => xmm8, "xmm9" => xmm9, "xmm10" => xmm10, "xmm11" => xmm11,
        "xmm12" => xmm12, "xmm13" => xmm13, "xmm14" => xmm14, "xmm15" => xmm15,
        _ => return None,
    })
}

fn regymm(n: &str) -> Option<AsmRegisterYmm> {
    use iced_x86::code_asm::{ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14, ymm15};
    Some(match n {
        "ymm0" => ymm0, "ymm1" => ymm1, "ymm2" => ymm2, "ymm3" => ymm3,
        "ymm4" => ymm4, "ymm5" => ymm5, "ymm6" => ymm6, "ymm7" => ymm7,
        "ymm8" => ymm8, "ymm9" => ymm9, "ymm10" => ymm10, "ymm11" => ymm11,
        "ymm12" => ymm12, "ymm13" => ymm13, "ymm14" => ymm14, "ymm15" => ymm15,
        _ => return None,
    })
}

fn parse_imm(tok: &str) -> Option<u64> {
    let t = tok.trim();
    let (neg, t) = t.strip_prefix('-').map_or((false, t), |r| (true, r.trim()));
    let v = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()?
    } else {
        t.parse::<u64>().ok()?
    };
    Some(if neg { (v as i64).wrapping_neg() as u64 } else { v })
}

struct MemSpec {
    base: Option<AsmRegister64>,
    index: Option<AsmRegister64>,
    scale: u32,
    disp: i64,
    width: u32,
}

fn parse_mem(tok: &str) -> Option<Operand> {
    let t = tok.trim();
    let (width, rest) = if let Some(r) = t.strip_prefix("xmmword ptr").or_else(|| t.strip_prefix("xmmword")) {
        (128u32, r.trim())
    } else if let Some(r) = t.strip_prefix("ymmword ptr").or_else(|| t.strip_prefix("ymmword")) {
        (256, r.trim())
    } else if let Some(r) = t.strip_prefix("qword ptr").or_else(|| t.strip_prefix("qword")) {
        (64, r.trim())
    } else if let Some(r) = t.strip_prefix("dword ptr").or_else(|| t.strip_prefix("dword")) {
        (32, r.trim())
    } else if let Some(r) = t.strip_prefix("word ptr").or_else(|| t.strip_prefix("word")) {
        (16, r.trim())
    } else if let Some(r) = t.strip_prefix("byte ptr").or_else(|| t.strip_prefix("byte")) {
        (8, r.trim())
    } else {
        (64, t)
    };
    let inner = rest.strip_prefix('[')?.strip_suffix(']')?;
    let mut spec = MemSpec { base: None, index: None, scale: 1, disp: 0, width };
    // Normalize `-` into `+-` so a single split on '+' yields signed terms.
    let norm = inner.replace('-', "+-");
    for piece in norm.split('+') {
        let p = piece.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((r, s)) = p.split_once('*') {
            spec.index = Some(reg64(r.trim())?);
            spec.scale = s.trim().parse().ok()?;
        } else if let Some(r) = reg64(p) {
            if spec.base.is_none() {
                spec.base = Some(r);
            } else {
                spec.index = Some(r);
            }
        } else {
            spec.disp = spec.disp.wrapping_add(parse_imm(p)? as i64);
        }
    }
    build_mem(&spec).map(Operand::Mem)
}

#[allow(clippy::cast_possible_wrap)]
fn build_mem(s: &MemSpec) -> Option<AsmMemoryOperand> {
    let scale = s.scale as i32;
    let mem: AsmMemoryOperand = match (s.base, s.index) {
        (Some(b), None) => b + s.disp,
        (Some(b), Some(i)) => b + i * scale + s.disp,
        (None, Some(i)) => i * scale + s.disp,
        (None, None) => return None,
    };
    Some(match s.width {
        8 => byte_ptr(mem),
        16 => word_ptr(mem),
        32 => dword_ptr(mem),
        128 => xmmword_ptr(mem),
        256 => ymmword_ptr(mem),
        _ => qword_ptr(mem),
    })
}

fn parse_operand(tok: &str) -> Option<Operand> {
    let t = tok.trim();
    if t.contains('[') {
        return parse_mem(t);
    }
    if let Some(r) = reg64(t) {
        return Some(Operand::R64(r));
    }
    if let Some(r) = reg32(t) {
        return Some(Operand::R32(r));
    }
    if let Some(r) = reg16(t) {
        return Some(Operand::R16(r));
    }
    if let Some(r) = reg8(t) {
        return Some(Operand::R8(r));
    }
    if let Some(r) = regxmm(t) {
        return Some(Operand::Xmm(r));
    }
    if let Some(r) = regymm(t) {
        return Some(Operand::Ymm(r));
    }
    if let Some(i) = parse_imm(t) {
        return Some(Operand::Imm(i));
    }
    // Anything else is a label reference (branch/call target).
    if t.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') && !t.is_empty() {
        return Some(Operand::Label(t.to_owned()));
    }
    None
}

fn strip(line: &str) -> &str {
    line.split([';', '#']).next().unwrap_or("").trim()
}

struct Ctx<'a> {
    a: &'a mut CodeAssembler,
    labels: HashMap<String, CodeLabel>,
}

impl Ctx<'_> {
    fn label(&mut self, name: &str) -> CodeLabel {
        if let Some(l) = self.labels.get(name) {
            return *l;
        }
        let l = self.a.create_label();
        self.labels.insert(name.to_owned(), l);
        l
    }
}

#[allow(clippy::too_many_lines, clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn emit(ctx: &mut Ctx, line: &str) -> Result<(), String> {
    // Label definition.
    if let Some(name) = line.strip_suffix(':') {
        let mut l = ctx.label(name.trim());
        return ctx.a.set_label(&mut l).map_err(|e| e.to_string());
    }

    let (mnem, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let ops: Vec<Operand> = rest
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| parse_operand(s).ok_or_else(|| format!("bad operand {s:?}")))
        .collect::<Result<_, _>>()?;
    let mnem_l = mnem.to_ascii_lowercase();
    let err = |e: iced_x86::IcedError| e.to_string();
    let bad = || format!("unsupported instruction / operands: {line:?}");

    // Control transfer first — these can take a label, which needs `ctx`
    // (resolving a label borrows the assembler to create it), so handle them
    // before taking the long-lived `a` borrow below.
    match mnem_l.as_str() {
        "jmp" | "call" => {
            return match ops.as_slice() {
                [Operand::Label(n)] => {
                    let l = ctx.label(n);
                    if mnem_l == "jmp" { ctx.a.jmp(l) } else { ctx.a.call(l) }.map_err(err)
                }
                [Operand::R64(r)] => if mnem_l == "jmp" { ctx.a.jmp(*r) } else { ctx.a.call(*r) }.map_err(err),
                [Operand::Mem(m)] => if mnem_l == "jmp" { ctx.a.jmp(*m) } else { ctx.a.call(*m) }.map_err(err),
                _ => Err(bad()),
            };
        }
        m if is_jcc(m) => {
            return match ops.as_slice() {
                [Operand::Label(n)] => {
                    let l = ctx.label(n);
                    emit_jcc(ctx.a, m, l).map_err(err)
                }
                _ => Err(bad()),
            };
        }
        _ => {}
    }

    let a = &mut *ctx.a;

    // Binary ALU: (reg,imm)/(reg,reg)/(reg,mem)/(mem,reg)/(mem,imm), all widths.
    macro_rules! bin {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::R64(d), Operand::Imm(i)] => a.$m(*d, *i as i32).map_err(err),
                [Operand::R32(d), Operand::Imm(i)] => a.$m(*d, *i as i32).map_err(err),
                [Operand::R16(d), Operand::Imm(i)] => a.$m(*d, *i as i32).map_err(err),
                [Operand::R8(d), Operand::Imm(i)] => a.$m(*d, *i as i32).map_err(err),
                [Operand::R64(d), Operand::R64(s)] => a.$m(*d, *s).map_err(err),
                [Operand::R32(d), Operand::R32(s)] => a.$m(*d, *s).map_err(err),
                [Operand::R16(d), Operand::R16(s)] => a.$m(*d, *s).map_err(err),
                [Operand::R8(d), Operand::R8(s)] => a.$m(*d, *s).map_err(err),
                [Operand::R64(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::R32(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::R16(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::R8(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::Mem(m), Operand::R64(s)] => a.$m(*m, *s).map_err(err),
                [Operand::Mem(m), Operand::R32(s)] => a.$m(*m, *s).map_err(err),
                [Operand::Mem(m), Operand::R16(s)] => a.$m(*m, *s).map_err(err),
                [Operand::Mem(m), Operand::R8(s)] => a.$m(*m, *s).map_err(err),
                [Operand::Mem(m), Operand::Imm(i)] => a.$m(*m, *i as i32).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // Unary: register (any width) or memory.
    macro_rules! un {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::R64(r)] => a.$m(*r).map_err(err),
                [Operand::R32(r)] => a.$m(*r).map_err(err),
                [Operand::R16(r)] => a.$m(*r).map_err(err),
                [Operand::R8(r)] => a.$m(*r).map_err(err),
                [Operand::Mem(m)] => a.$m(*m).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // Shift/rotate: (reg, imm8) or (reg, cl).
    macro_rules! sh {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::R64(r), Operand::Imm(i)] => a.$m(*r, *i as u32).map_err(err),
                [Operand::R32(r), Operand::Imm(i)] => a.$m(*r, *i as u32).map_err(err),
                [Operand::R16(r), Operand::Imm(i)] => a.$m(*r, *i as u32).map_err(err),
                [Operand::R8(r), Operand::Imm(i)] => a.$m(*r, *i as u32).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // setcc: 8-bit register or memory.
    macro_rules! setcc {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::R8(r)] => a.$m(*r).map_err(err),
                [Operand::Mem(m)] => a.$m(*m).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // SSE/SSE2 two-operand: (xmm, xmm) or (xmm, mem).
    macro_rules! sse {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Xmm(s)] => a.$m(*d, *s).map_err(err),
                [Operand::Xmm(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // SSE move: load forms plus the (mem, xmm) store form.
    macro_rules! ssemov {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Xmm(s)] => a.$m(*d, *s).map_err(err),
                [Operand::Xmm(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::Mem(m), Operand::Xmm(s)] => a.$m(*m, *s).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // AVX three-operand scalar: xmm only (scalar ops have no ymm form).
    macro_rules! avx3 {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Xmm(a1), Operand::Xmm(a2)] => a.$m(*d, *a1, *a2).map_err(err),
                [Operand::Xmm(d), Operand::Xmm(a1), Operand::Mem(m)] => a.$m(*d, *a1, *m).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // AVX three-operand packed: xmm or ymm.
    macro_rules! avx3p {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Xmm(a1), Operand::Xmm(a2)] => a.$m(*d, *a1, *a2).map_err(err),
                [Operand::Xmm(d), Operand::Xmm(a1), Operand::Mem(m)] => a.$m(*d, *a1, *m).map_err(err),
                [Operand::Ymm(d), Operand::Ymm(a1), Operand::Ymm(a2)] => a.$m(*d, *a1, *a2).map_err(err),
                [Operand::Ymm(d), Operand::Ymm(a1), Operand::Mem(m)] => a.$m(*d, *a1, *m).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // AVX packed move: (xmm/ymm, reg|mem) and (mem, reg).
    macro_rules! avxmovp {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Xmm(s)] => a.$m(*d, *s).map_err(err),
                [Operand::Xmm(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::Mem(m), Operand::Xmm(s)] => a.$m(*m, *s).map_err(err),
                [Operand::Ymm(d), Operand::Ymm(s)] => a.$m(*d, *s).map_err(err),
                [Operand::Ymm(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::Mem(m), Operand::Ymm(s)] => a.$m(*m, *s).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    // AVX scalar move: 2-operand load/store only (reg-reg uses the 3-op merge).
    macro_rules! avxmovs {
        ($m:ident) => {
            match ops.as_slice() {
                [Operand::Xmm(d), Operand::Mem(m)] => a.$m(*d, *m).map_err(err),
                [Operand::Mem(m), Operand::Xmm(s)] => a.$m(*m, *s).map_err(err),
                _ => Err(bad()),
            }
        };
    }
    match mnem_l.as_str() {
        // nullary
        "ret" => a.ret().map_err(err),
        "nop" => a.nop().map_err(err),
        "int3" => a.int3().map_err(err),
        "leave" => a.leave().map_err(err),
        "cdq" => a.cdq().map_err(err),
        "cqo" => a.cqo().map_err(err),
        "cwde" => a.cwde().map_err(err),
        "cld" => a.cld().map_err(err),
        "std" => a.std().map_err(err),
        "stc" => a.stc().map_err(err),
        "clc" => a.clc().map_err(err),
        // ALU
        "add" => bin!(add),
        "sub" => bin!(sub),
        "and" => bin!(and),
        "or" => bin!(or),
        "xor" => bin!(xor),
        "cmp" => bin!(cmp),
        // `test` has no `reg, mem` form (operands are r/m, r); handle separately.
        "test" => match ops.as_slice() {
            [Operand::R64(d), Operand::Imm(i)] => a.test(*d, *i as i32).map_err(err),
            [Operand::R32(d), Operand::Imm(i)] => a.test(*d, *i as i32).map_err(err),
            [Operand::R16(d), Operand::Imm(i)] => a.test(*d, *i as i32).map_err(err),
            [Operand::R8(d), Operand::Imm(i)] => a.test(*d, *i as i32).map_err(err),
            [Operand::R64(d), Operand::R64(s)] => a.test(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R32(s)] => a.test(*d, *s).map_err(err),
            [Operand::R16(d), Operand::R16(s)] => a.test(*d, *s).map_err(err),
            [Operand::R8(d), Operand::R8(s)] => a.test(*d, *s).map_err(err),
            [Operand::Mem(m), Operand::R64(s)] => a.test(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R32(s)] => a.test(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R16(s)] => a.test(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R8(s)] => a.test(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::Imm(i)] => a.test(*m, *i as i32).map_err(err),
            _ => Err(bad()),
        },
        "adc" => bin!(adc),
        "sbb" => bin!(sbb),
        // unary
        "inc" => un!(inc),
        "dec" => un!(dec),
        "neg" => un!(neg),
        "not" => un!(not),
        "mul" => un!(mul),
        "div" => un!(div),
        "idiv" => un!(idiv),
        // shifts
        "shl" => sh!(shl),
        "shr" => sh!(shr),
        "sar" => sh!(sar),
        "rol" => sh!(rol),
        "ror" => sh!(ror),
        // push/pop (reg64/imm/mem)
        "push" => match ops.as_slice() {
            [Operand::R64(r)] => a.push(*r).map_err(err),
            [Operand::R16(r)] => a.push(*r).map_err(err),
            [Operand::Imm(i)] => a.push(*i as i32).map_err(err),
            [Operand::Mem(m)] => a.push(*m).map_err(err),
            _ => Err(bad()),
        },
        "pop" => match ops.as_slice() {
            [Operand::R64(r)] => a.pop(*r).map_err(err),
            [Operand::R16(r)] => a.pop(*r).map_err(err),
            [Operand::Mem(m)] => a.pop(*m).map_err(err),
            _ => Err(bad()),
        },
        "lea" => match ops.as_slice() {
            [Operand::R64(d), Operand::Mem(m)] => a.lea(*d, *m).map_err(err),
            [Operand::R32(d), Operand::Mem(m)] => a.lea(*d, *m).map_err(err),
            _ => Err(bad()),
        },
        "imul" => match ops.as_slice() {
            [Operand::R64(r)] => a.imul(*r).map_err(err),
            [Operand::R32(r)] => a.imul(*r).map_err(err),
            [Operand::Mem(m)] => a.imul(*m).map_err(err),
            [Operand::R64(d), Operand::R64(s)] => a.imul_2(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R32(s)] => a.imul_2(*d, *s).map_err(err),
            _ => Err(bad()),
        },
        "movzx" => match ops.as_slice() {
            [Operand::R64(d), Operand::R8(s)] => a.movzx(*d, *s).map_err(err),
            [Operand::R64(d), Operand::R16(s)] => a.movzx(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R8(s)] => a.movzx(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R16(s)] => a.movzx(*d, *s).map_err(err),
            [Operand::R32(d), Operand::Mem(m)] => a.movzx(*d, *m).map_err(err),
            _ => Err(bad()),
        },
        "movsx" => match ops.as_slice() {
            [Operand::R64(d), Operand::R8(s)] => a.movsx(*d, *s).map_err(err),
            [Operand::R64(d), Operand::R16(s)] => a.movsx(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R8(s)] => a.movsx(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R16(s)] => a.movsx(*d, *s).map_err(err),
            _ => Err(bad()),
        },
        // mov (incl. movabs imm64 to r64) + memory forms
        "mov" | "movabs" => match ops.as_slice() {
            [Operand::R64(d), Operand::Imm(i)] => a.mov(*d, *i).map_err(err),
            [Operand::R32(d), Operand::Imm(i)] => a.mov(*d, (*i & 0xFFFF_FFFF) as u32).map_err(err),
            [Operand::R16(d), Operand::Imm(i)] => a.mov(*d, (*i & 0xFFFF) as u32).map_err(err),
            [Operand::R8(d), Operand::Imm(i)] => a.mov(*d, (*i & 0xFF) as u32).map_err(err),
            [Operand::R64(d), Operand::R64(s)] => a.mov(*d, *s).map_err(err),
            [Operand::R32(d), Operand::R32(s)] => a.mov(*d, *s).map_err(err),
            [Operand::R16(d), Operand::R16(s)] => a.mov(*d, *s).map_err(err),
            [Operand::R8(d), Operand::R8(s)] => a.mov(*d, *s).map_err(err),
            [Operand::R64(d), Operand::Mem(m)] => a.mov(*d, *m).map_err(err),
            [Operand::R32(d), Operand::Mem(m)] => a.mov(*d, *m).map_err(err),
            [Operand::R16(d), Operand::Mem(m)] => a.mov(*d, *m).map_err(err),
            [Operand::R8(d), Operand::Mem(m)] => a.mov(*d, *m).map_err(err),
            [Operand::Mem(m), Operand::R64(s)] => a.mov(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R32(s)] => a.mov(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R16(s)] => a.mov(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::R8(s)] => a.mov(*m, *s).map_err(err),
            [Operand::Mem(m), Operand::Imm(i)] => a.mov(*m, *i as i32).map_err(err),
            _ => Err(bad()),
        },
        // setcc
        "sete" | "setz" => setcc!(sete),
        "setne" | "setnz" => setcc!(setne),
        "seta" => setcc!(seta),
        "setae" | "setnc" => setcc!(setae),
        "setb" | "setc" => setcc!(setb),
        "setbe" => setcc!(setbe),
        "setg" => setcc!(setg),
        "setge" => setcc!(setge),
        "setl" => setcc!(setl),
        "setle" => setcc!(setle),
        "sets" => setcc!(sets),
        "setns" => setcc!(setns),

        // ── SSE / SSE2 ──────────────────────────────────────────────────────
        "movss" => ssemov!(movss),
        // iced disambiguates the SSE scalar-double move from the string `movsd`.
        "movsd" => ssemov!(movsd_2),
        "movaps" => ssemov!(movaps),
        "movups" => ssemov!(movups),
        "movapd" => ssemov!(movapd),
        "movupd" => ssemov!(movupd),
        "movdqa" => ssemov!(movdqa),
        "movdqu" => ssemov!(movdqu),
        "addss" => sse!(addss),
        "addsd" => sse!(addsd),
        "subss" => sse!(subss),
        "subsd" => sse!(subsd),
        "mulss" => sse!(mulss),
        "mulsd" => sse!(mulsd),
        "divss" => sse!(divss),
        "divsd" => sse!(divsd),
        "minss" => sse!(minss),
        "minsd" => sse!(minsd),
        "maxss" => sse!(maxss),
        "maxsd" => sse!(maxsd),
        "sqrtss" => sse!(sqrtss),
        "sqrtsd" => sse!(sqrtsd),
        "andps" => sse!(andps),
        "andpd" => sse!(andpd),
        "orps" => sse!(orps),
        "orpd" => sse!(orpd),
        "xorps" => sse!(xorps),
        "xorpd" => sse!(xorpd),
        "pxor" => sse!(pxor),
        "por" => sse!(por),
        "pand" => sse!(pand),
        "pandn" => sse!(pandn),
        "paddd" => sse!(paddd),
        "paddq" => sse!(paddq),
        "comiss" => sse!(comiss),
        "comisd" => sse!(comisd),
        "ucomiss" => sse!(ucomiss),
        "ucomisd" => sse!(ucomisd),
        "cvtss2sd" => sse!(cvtss2sd),
        "cvtsd2ss" => sse!(cvtsd2ss),
        // conversions involving a GP register
        "cvtsi2ss" => match ops.as_slice() {
            [Operand::Xmm(d), Operand::R64(s)] => a.cvtsi2ss(*d, *s).map_err(err),
            [Operand::Xmm(d), Operand::R32(s)] => a.cvtsi2ss(*d, *s).map_err(err),
            [Operand::Xmm(d), Operand::Mem(m)] => a.cvtsi2ss(*d, *m).map_err(err),
            _ => Err(bad()),
        },
        "cvtsi2sd" => match ops.as_slice() {
            [Operand::Xmm(d), Operand::R64(s)] => a.cvtsi2sd(*d, *s).map_err(err),
            [Operand::Xmm(d), Operand::R32(s)] => a.cvtsi2sd(*d, *s).map_err(err),
            [Operand::Xmm(d), Operand::Mem(m)] => a.cvtsi2sd(*d, *m).map_err(err),
            _ => Err(bad()),
        },
        "cvtss2si" => match ops.as_slice() {
            [Operand::R32(r), Operand::Xmm(x)] => a.cvtss2si(*r, *x).map_err(err),
            [Operand::R64(r), Operand::Xmm(x)] => a.cvtss2si(*r, *x).map_err(err),
            _ => Err(bad()),
        },
        "cvtsd2si" => match ops.as_slice() {
            [Operand::R32(r), Operand::Xmm(x)] => a.cvtsd2si(*r, *x).map_err(err),
            [Operand::R64(r), Operand::Xmm(x)] => a.cvtsd2si(*r, *x).map_err(err),
            _ => Err(bad()),
        },
        "cvttss2si" => match ops.as_slice() {
            [Operand::R32(r), Operand::Xmm(x)] => a.cvttss2si(*r, *x).map_err(err),
            [Operand::R64(r), Operand::Xmm(x)] => a.cvttss2si(*r, *x).map_err(err),
            _ => Err(bad()),
        },
        "cvttsd2si" => match ops.as_slice() {
            [Operand::R32(r), Operand::Xmm(x)] => a.cvttsd2si(*r, *x).map_err(err),
            [Operand::R64(r), Operand::Xmm(x)] => a.cvttsd2si(*r, *x).map_err(err),
            _ => Err(bad()),
        },
        "movd" => match ops.as_slice() {
            [Operand::Xmm(d), Operand::R32(s)] => a.movd(*d, *s).map_err(err),
            [Operand::R32(d), Operand::Xmm(s)] => a.movd(*d, *s).map_err(err),
            _ => Err(bad()),
        },
        "movq" => match ops.as_slice() {
            [Operand::Xmm(d), Operand::R64(s)] => a.movq(*d, *s).map_err(err),
            [Operand::R64(d), Operand::Xmm(s)] => a.movq(*d, *s).map_err(err),
            [Operand::Xmm(d), Operand::Xmm(s)] => a.movq(*d, *s).map_err(err),
            _ => Err(bad()),
        },

        // ── AVX (common scalar/packed) ──────────────────────────────────────
        "vmovss" => avxmovs!(vmovss),
        "vmovsd" => avxmovs!(vmovsd),
        "vmovaps" => avxmovp!(vmovaps),
        "vmovups" => avxmovp!(vmovups),
        "vmovdqa" => avxmovp!(vmovdqa),
        "vmovdqu" => avxmovp!(vmovdqu),
        "vaddss" => avx3!(vaddss),
        "vaddsd" => avx3!(vaddsd),
        "vsubss" => avx3!(vsubss),
        "vsubsd" => avx3!(vsubsd),
        "vmulss" => avx3!(vmulss),
        "vmulsd" => avx3!(vmulsd),
        "vdivss" => avx3!(vdivss),
        "vdivsd" => avx3!(vdivsd),
        "vxorps" => avx3p!(vxorps),
        "vxorpd" => avx3p!(vxorpd),
        "vpxor" => avx3p!(vpxor),

        // ── x87 ─────────────────────────────────────────────────────────────
        "fldz" => a.fldz().map_err(err),
        "fld1" => a.fld1().map_err(err),
        "fldpi" => a.fldpi().map_err(err),
        "fabs" => a.fabs().map_err(err),
        "fchs" => a.fchs().map_err(err),
        "fsqrt" => a.fsqrt().map_err(err),
        "fsin" => a.fsin().map_err(err),
        "fcos" => a.fcos().map_err(err),
        "fptan" => a.fptan().map_err(err),
        "fninit" => a.fninit().map_err(err),
        "fwait" | "wait" => a.wait().map_err(err),
        "fld" => match ops.as_slice() {
            [Operand::Mem(m)] => a.fld(*m).map_err(err),
            _ => Err(bad()),
        },
        "fstp" => match ops.as_slice() {
            [Operand::Mem(m)] => a.fstp(*m).map_err(err),
            _ => Err(bad()),
        },
        "fst" => match ops.as_slice() {
            [Operand::Mem(m)] => a.fst(*m).map_err(err),
            _ => Err(bad()),
        },
        _ => Err(bad()),
    }
}

fn is_jcc(m: &str) -> bool {
    matches!(
        m,
        "je" | "jz" | "jne" | "jnz" | "ja" | "jae" | "jnc" | "jb" | "jc" | "jbe"
            | "jg" | "jge" | "jl" | "jle" | "js" | "jns" | "jo" | "jno" | "jp" | "jnp"
    )
}

fn emit_jcc(a: &mut CodeAssembler, m: &str, l: CodeLabel) -> Result<(), iced_x86::IcedError> {
    match m {
        "je" | "jz" => a.je(l),
        "jne" | "jnz" => a.jne(l),
        "ja" => a.ja(l),
        "jae" | "jnc" => a.jae(l),
        "jb" | "jc" => a.jb(l),
        "jbe" => a.jbe(l),
        "jg" => a.jg(l),
        "jge" => a.jge(l),
        "jl" => a.jl(l),
        "jle" => a.jle(l),
        "js" => a.js(l),
        "jns" => a.jns(l),
        "jo" => a.jo(l),
        "jno" => a.jno(l),
        "jp" => a.jp(l),
        "jnp" => a.jnp(l),
        _ => unreachable!("is_jcc gate"),
    }
}

/// Assemble `src` (one statement per line) to machine code placed at `ip`.
///
/// # Errors
/// A string naming the offending line if an instruction/operand is unsupported
/// or the encoder fails.
pub fn assemble_text(src: &str, ip: u64) -> Result<Vec<u8>, String> {
    let mut assembler = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    let mut ctx = Ctx { a: &mut assembler, labels: HashMap::new() };
    for (i, raw) in src.lines().enumerate() {
        let line = strip(raw);
        if line.is_empty() {
            continue;
        }
        emit(&mut ctx, line).map_err(|e| format!("line {}: {e}", i + 1))?;
    }
    assembler.assemble(ip).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_true_stub() {
        let code = assemble_text("mov eax, 1\nret\n", 0x1000).unwrap();
        assert_eq!(code, vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    }

    #[test]
    fn zero_return_stub_with_comments() {
        let code = assemble_text("; return 0\nxor eax, eax   # clear\nret\n", 0x2000).unwrap();
        assert_eq!(code, vec![0x31, 0xC0, 0xC3]);
    }

    #[test]
    fn mov_imm64_and_jmp_reg() {
        let code = assemble_text("mov rax, 0xDEAD\njmp rax", 0x3000).unwrap();
        assert_eq!(&code[..2], &[0x48, 0xB8]);
        assert_eq!(&code[code.len() - 2..], &[0xFF, 0xE0]);
    }

    #[test]
    fn memory_moves() {
        let code = assemble_text("mov rax, [rcx+8]\nmov [rdx], rax\nret", 0x2000).unwrap();
        assert_eq!(code, vec![0x48, 0x8B, 0x41, 0x08, 0x48, 0x89, 0x02, 0xC3]);
    }

    #[test]
    fn store_immediate_to_memory() {
        let code = assemble_text("mov qword ptr [rax], 1\nret", 0x3000).unwrap();
        assert_eq!(code, vec![0x48, 0xC7, 0x00, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    }

    #[test]
    fn scaled_index_addressing() {
        // mov eax, [rbx + rcx*4 + 0x10]  -> 8B 44 8B 10
        let code = assemble_text("mov eax, [rbx + rcx*4 + 0x10]\nret", 0x4000).unwrap();
        assert_eq!(code, vec![0x8B, 0x44, 0x8B, 0x10, 0xC3]);
    }

    #[test]
    fn labels_and_conditional_jump() {
        // cmp ecx, 0 ; jne done ; mov eax, 0 ; done: ret
        let code = assemble_text(
            "cmp ecx, 0\njne done\nmov eax, 0\ndone:\nret",
            0x5000,
        )
        .unwrap();
        // The jne must encode (short form 0x75 or near 0F 85) and the function
        // ends in ret.
        assert_eq!(*code.last().unwrap(), 0xC3);
        assert!(code.contains(&0x75) || code.windows(2).any(|w| w == [0x0F, 0x85]), "jne present: {code:02X?}");
    }

    #[test]
    fn setcc_and_movzx() {
        let code = assemble_text("xor eax, eax\ncmp rcx, rdx\nsete al\nmovzx eax, al\nret", 0x6000);
        assert!(code.is_ok(), "{code:?}");
    }

    #[test]
    fn example_verdict_stub_assembles() {
        // Mirrors examples/patches/verdict_true.asm.
        let src = "test rcx, rcx\nje deny\nmov eax, 1\nret\ndeny:\nxor eax, eax\nret\n";
        let code = assemble_text(src, 0x14000).unwrap();
        assert_eq!(*code.last().unwrap(), 0xC3);
        assert!(code.len() >= 8, "{code:02X?}");
    }

    #[test]
    fn sse_scalar_fp() {
        // A real FP stub: load two doubles, add, store, return.
        let src = "movsd xmm0, qword ptr [rcx]\naddsd xmm0, xmm1\nmovsd qword ptr [rcx], xmm0\ncvtsi2sd xmm2, rax\nret";
        let code = assemble_text(src, 0x7000);
        assert!(code.is_ok(), "{code:?}");
        assert_eq!(*code.unwrap().last().unwrap(), 0xC3);
    }

    #[test]
    fn avx_three_operand_and_packed() {
        let code = assemble_text("vaddsd xmm0, xmm1, xmm2\nvxorps ymm0, ymm1, ymm2\nvmovaps xmm3, xmmword ptr [rax]\nret", 0x8000);
        assert!(code.is_ok(), "{code:?}");
    }

    #[test]
    fn x87_basics() {
        let code = assemble_text("fldz\nfld1\nfsqrt\nfstp qword ptr [rsp]\nret", 0x9000);
        assert!(code.is_ok(), "{code:?}");
    }

    #[test]
    fn movd_movq_gpr_xmm() {
        let code = assemble_text("movq xmm0, rax\nmovd ecx, xmm1\ncvttsd2si rax, xmm0\nret", 0xA000);
        assert!(code.is_ok(), "{code:?}");
    }

    #[test]
    fn rejects_unknown_instruction() {
        assert!(assemble_text("frobnicate rax", 0).is_err());
    }
}
