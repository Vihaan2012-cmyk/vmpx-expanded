#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use iced_x86::code_asm::{
    CodeAssembler, ah, al, ax, bl, bx, byte_ptr, cl, cx, dl, dword_ptr, eax, ebx, ecx, edi, edx,
    esi, ptr, qword_ptr, r8b, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp,
};

use crate::{
    Algebra, BinOp, BlockSemantics, Flag, FlagState, Gpr, LiftError, LiftOptions, NativeAlgebra,
    NativeExpr, Resize, Width, lift_bytes, lift_bytes_with,
};

type Sem = BlockSemantics<NativeExpr>;

fn lift(build: impl FnOnce(&mut CodeAssembler)) -> Result<Sem, LiftError> {
    let mut asm = CodeAssembler::new(64).expect("assembler");
    build(&mut asm);
    let bytes = asm.assemble(0x1000).expect("assemble");
    lift_bytes(&NativeAlgebra, &bytes, 0x1000)
}

fn ok(build: impl FnOnce(&mut CodeAssembler)) -> Sem {
    lift(build).expect("lift")
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn input_value(seed: u64, name: &str) -> u64 {
    let tag = name.bytes().fold(0u64, |acc, b| {
        acc.wrapping_mul(131).wrapping_add(u64::from(b))
    });
    let value = mix(seed.wrapping_mul(0x1_0000_0001).wrapping_add(tag));
    if matches!(
        name,
        "cf_in" | "pf_in" | "af_in" | "zf_in" | "sf_in" | "of_in"
    ) {
        value & 1
    } else {
        value
    }
}

fn eval_expr(expr: &NativeExpr, seed: u64) -> u64 {
    expr.eval(&|name| input_value(seed, name), &|addr, _| {
        mix(addr ^ 0xABCD)
    })
    .expect("evaluable")
}

fn reg(sem: &Sem, seed: u64, gpr: Gpr) -> u64 {
    eval_expr(&sem.regs[&gpr], seed)
}

fn inp(seed: u64, gpr: Gpr) -> u64 {
    input_value(seed, &gpr.input_name())
}

const SEEDS: std::ops::Range<u64> = 0..32;

fn input(name: &str) -> NativeExpr {
    NativeAlgebra.input(Width::W64, name)
}

fn trunc(w: Width, e: NativeExpr) -> NativeExpr {
    NativeAlgebra.resize(Resize::Truncate, w, e).unwrap()
}

fn zext64(e: NativeExpr) -> NativeExpr {
    NativeAlgebra
        .resize(Resize::ZeroExtend, Width::W64, e)
        .unwrap()
}

fn bin(op: BinOp, l: NativeExpr, r: NativeExpr) -> NativeExpr {
    NativeAlgebra.binary(op, l, r).unwrap()
}

#[test]
fn lea_eax_sums_in_64_then_truncates_and_zero_extends() {
    let sem = ok(|a| a.lea(eax, ptr(rcx + rdx)).unwrap());
    let expected = zext64(trunc(
        Width::W32,
        bin(BinOp::Add, input("rcx_in"), input("rdx_in")),
    ));
    assert_eq!(sem.regs[&Gpr::Rax], expected);
    assert!(sem.written.contains(&Gpr::Rax));
    assert_eq!(sem.written.len(), 1);
    assert_eq!(sem.regs[&Gpr::Rcx], input("rcx_in"));
}

#[test]
fn lea_scale_disp_and_16_bit_destination() {
    let sem = ok(|a| {
        a.lea(rax, ptr(rcx + rdx * 4 + 8)).unwrap();
        a.lea(bx, ptr(rcx - 1)).unwrap();
    });
    for seed in SEEDS {
        let (c, d) = (inp(seed, Gpr::Rcx), inp(seed, Gpr::Rdx));
        assert_eq!(
            reg(&sem, seed, Gpr::Rax),
            c.wrapping_add(d.wrapping_mul(4)).wrapping_add(8)
        );
        let b = inp(seed, Gpr::Rbx);
        let low = u64::from((c.wrapping_sub(1)) as u16);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), (b & !0xFFFF) | low);
    }
}

#[test]
fn mov_then_xor_32_bit_zero_extends() {
    let sem = ok(|a| {
        a.mov(eax, ecx).unwrap();
        a.xor(eax, edx).unwrap();
    });
    let expected = zext64(bin(
        BinOp::Xor,
        trunc(Width::W32, input("rcx_in")),
        trunc(Width::W32, input("rdx_in")),
    ));
    assert_eq!(sem.regs[&Gpr::Rax], expected);
    for seed in SEEDS {
        let want = (inp(seed, Gpr::Rcx) ^ inp(seed, Gpr::Rdx)) & 0xFFFF_FFFF;
        assert_eq!(reg(&sem, seed, Gpr::Rax), want);
    }
}

#[test]
fn substitution_identities_round_trip() {
    // neg(x) == not(x) + 1
    let neg = ok(|a| {
        a.mov(eax, ecx).unwrap();
        a.not(eax).unwrap();
        a.add(eax, 1).unwrap();
    });
    // x ^ y == (x | y) - (x & y)
    let xor = ok(|a| {
        a.mov(eax, ecx).unwrap();
        a.or(eax, edx).unwrap();
        a.mov(ebx, ecx).unwrap();
        a.and(ebx, edx).unwrap();
        a.sub(eax, ebx).unwrap();
    });
    // x + y == x - (~y) - 1
    let add = ok(|a| {
        a.mov(rax, rcx).unwrap();
        a.mov(rbx, rdx).unwrap();
        a.not(rbx).unwrap();
        a.sub(rax, rbx).unwrap();
        a.sub(rax, 1).unwrap();
    });
    for seed in SEEDS {
        let (c, d) = (inp(seed, Gpr::Rcx), inp(seed, Gpr::Rdx));
        assert_eq!(reg(&neg, seed, Gpr::Rax), (c as u32).wrapping_neg() as u64);
        assert_eq!(reg(&xor, seed, Gpr::Rax), (c ^ d) & 0xFFFF_FFFF);
        assert_eq!(reg(&add, seed, Gpr::Rax), c.wrapping_add(d));
    }
    let direct = ok(|a| {
        a.mov(eax, ecx).unwrap();
        a.not(eax).unwrap();
    });
    let expected = zext64(
        NativeAlgebra
            .unary(crate::UnOp::Not, trunc(Width::W32, input("rcx_in")))
            .unwrap(),
    );
    assert_eq!(direct.regs[&Gpr::Rax], expected);
}

#[test]
fn sub_register_writes_preserve_untouched_bits() {
    let sem = ok(|a| {
        a.mov(al, cl).unwrap();
        a.mov(ah, dl).unwrap();
        a.mov(bx, cx).unwrap();
        a.mov(dl, ah).unwrap();
    });
    for seed in SEEDS {
        let (a0, b0, c, d0) = (
            inp(seed, Gpr::Rax),
            inp(seed, Gpr::Rbx),
            inp(seed, Gpr::Rcx),
            inp(seed, Gpr::Rdx),
        );
        let mut rax_v = (a0 & !0xFF) | (c & 0xFF);
        rax_v = (rax_v & !0xFF00) | ((d0 & 0xFF) << 8);
        assert_eq!(reg(&sem, seed, Gpr::Rax), rax_v);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), (b0 & !0xFFFF) | (c & 0xFFFF));
        assert_eq!(
            reg(&sem, seed, Gpr::Rdx),
            (d0 & !0xFF) | ((rax_v >> 8) & 0xFF)
        );
    }
}

#[test]
fn extensions() {
    let sem = ok(|a| {
        a.movsx(rax, cl).unwrap();
        a.movsxd(rbx, ecx).unwrap();
        a.movzx(edx, cx).unwrap();
        a.movsx(ecx, bl).unwrap();
    });
    for seed in SEEDS {
        let c = inp(seed, Gpr::Rcx);
        assert_eq!(reg(&sem, seed, Gpr::Rax), i64::from(c as i8) as u64);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), i64::from(c as i32) as u64);
        assert_eq!(reg(&sem, seed, Gpr::Rdx), c & 0xFFFF);
        // bl was overwritten by movsxd, so its low byte is c's low byte
        assert_eq!(
            reg(&sem, seed, Gpr::Rcx),
            u64::from(i32::from(c as i8) as u32)
        );
    }
}

#[test]
fn shifts_and_rotates_use_hardware_count_semantics() {
    let sem = ok(|a| {
        a.shl(eax, 3).unwrap();
        a.sar(rbx, 70).unwrap();
        a.rol(cl, 9).unwrap();
        a.shr(dl, 9).unwrap();
        a.ror(ax, 1).unwrap();
    });
    for seed in SEEDS {
        let (a0, b0, c, d) = (
            inp(seed, Gpr::Rax),
            inp(seed, Gpr::Rbx),
            inp(seed, Gpr::Rcx),
            inp(seed, Gpr::Rdx),
        );
        let eax_v = u64::from((a0 as u32) << 3);
        let ax_v = ((eax_v as u16).rotate_right(1)) as u64;
        assert_eq!(reg(&sem, seed, Gpr::Rax), (eax_v & !0xFFFF) | ax_v);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), ((b0 as i64) >> 6) as u64);
        assert_eq!(
            reg(&sem, seed, Gpr::Rcx),
            (c & !0xFF) | u64::from((c as u8).rotate_left(1))
        );
        assert_eq!(reg(&sem, seed, Gpr::Rdx), d & !0xFF);
    }
}

#[test]
fn shift_by_masked_zero_count_zero_extends_or_is_a_noop() {
    // `shl eax, 32`: the count masks to 0, so no shift happens and no flag is
    // touched, but the 32-bit destination is STILL written -- which zero-extends
    // and clears the upper 32 bits of rax on x86-64.
    let sem = ok(|a| a.shl(eax, 32).unwrap());
    assert!(!sem.flags.contains_key(&Flag::Cf));
    assert!(!sem.flags.contains_key(&Flag::Of));
    for seed in SEEDS {
        let a0 = inp(seed, Gpr::Rax);
        assert_eq!(reg(&sem, seed, Gpr::Rax), a0 & 0xFFFF_FFFF, "shl eax,32 zero-extends");
    }
    // `shl rax, 64`: a 64-bit count masks to 0 -> a genuine no-op (no write).
    assert!(lift(|a| a.shl(rax, 64).unwrap()).is_ok());
}

#[test]
fn imul_inc_dec_neg() {
    let sem = ok(|a| {
        a.imul_2(eax, ecx).unwrap();
        a.imul_3(rbx, rdx, 7).unwrap();
        a.inc(cl).unwrap();
        a.dec(edx).unwrap();
        a.neg(rcx).unwrap();
    });
    for seed in SEEDS {
        let (a0, c, d) = (
            inp(seed, Gpr::Rax),
            inp(seed, Gpr::Rcx),
            inp(seed, Gpr::Rdx),
        );
        assert_eq!(
            reg(&sem, seed, Gpr::Rax),
            u64::from((a0 as u32).wrapping_mul(c as u32))
        );
        assert_eq!(reg(&sem, seed, Gpr::Rbx), d.wrapping_mul(7));
        let c1 = (c & !0xFF) | u64::from((c as u8).wrapping_add(1));
        assert_eq!(reg(&sem, seed, Gpr::Rcx), c1.wrapping_neg());
        assert_eq!(
            reg(&sem, seed, Gpr::Rdx),
            u64::from((d as u32).wrapping_sub(1))
        );
    }
}

#[test]
fn xchg_swaps_and_zero_extends_32_bit() {
    let sem = ok(|a| a.xchg(eax, ecx).unwrap());
    for seed in SEEDS {
        let (a0, c) = (inp(seed, Gpr::Rax), inp(seed, Gpr::Rcx));
        assert_eq!(reg(&sem, seed, Gpr::Rax), c & 0xFFFF_FFFF);
        assert_eq!(reg(&sem, seed, Gpr::Rcx), a0 & 0xFFFF_FFFF);
    }
    let mem = ok(|a| a.xchg(qword_ptr(rax), rax).unwrap());
    assert_eq!(mem.writes.len(), 1);
    assert_eq!(mem.writes[0].address, input("rax_in"));
    assert_eq!(mem.writes[0].value, input("rax_in"));
    assert_eq!(
        mem.regs[&Gpr::Rax],
        NativeAlgebra.load(Width::W64, input("rax_in"))
    );
}

#[test]
fn nops_and_junk_are_identity() {
    let sem = ok(|a| {
        a.nop().unwrap();
        a.nop_1(eax).unwrap();
        a.add(rax, 0).unwrap();
        a.xor(rcx, 0).unwrap();
        a.mov(rdx, rdx).unwrap();
    });
    for g in [Gpr::Rax, Gpr::Rcx, Gpr::Rdx] {
        assert_eq!(sem.regs[&g], input(&g.input_name()));
    }
}

#[test]
fn memory_store_forwarding_disjointness_and_aliasing() {
    let sem = ok(|a| {
        a.mov(ptr(rsp + 8), ecx).unwrap();
        a.mov(eax, ptr(rsp + 8)).unwrap();
        a.mov(rbx, qword_ptr(rsp + 16)).unwrap();
        a.add(ptr(rsp + 8), edx).unwrap();
    });
    for seed in SEEDS {
        assert_eq!(reg(&sem, seed, Gpr::Rax), inp(seed, Gpr::Rcx) & 0xFFFF_FFFF);
    }
    assert_eq!(sem.writes.len(), 2);
    assert_eq!(sem.reads.len(), 1);
    assert_eq!(
        sem.regs[&Gpr::Rbx],
        NativeAlgebra.load(
            Width::W64,
            bin(
                BinOp::Add,
                input("rsp_in"),
                NativeAlgebra.constant(Width::W64, 16)
            )
        )
    );
    let sum = &sem.writes[1].value;
    for seed in SEEDS {
        let want = (inp(seed, Gpr::Rcx).wrapping_add(inp(seed, Gpr::Rdx))) & 0xFFFF_FFFF;
        assert_eq!(eval_expr(sum, seed), want);
    }

    assert!(matches!(
        lift(|a| {
            a.mov(qword_ptr(rsp), rcx).unwrap();
            a.mov(rax, qword_ptr(rdx)).unwrap();
        }),
        Err(LiftError::MemoryAliasing { .. })
    ));
    assert!(
        lift(|a| {
            a.mov(qword_ptr(rsp), rcx).unwrap();
            a.mov(eax, ptr(rsp + 8)).unwrap();
        })
        .is_ok()
    );
    let low = ok(|a| {
        a.mov(qword_ptr(rsp), rcx).unwrap();
        a.mov(eax, ptr(rsp)).unwrap();
    });
    for seed in SEEDS {
        assert_eq!(reg(&low, seed, Gpr::Rax), inp(seed, Gpr::Rcx) & 0xFFFF_FFFF);
    }
}

#[test]
fn flags_are_modeled_or_marked_clobbered() {
    let cmp = ok(|a| a.cmp(eax, ecx).unwrap());
    assert!(cmp.written.is_empty());
    let Some(FlagState::Value(zf)) = cmp.flags.get(&Flag::Zf) else {
        panic!("zf");
    };
    let Some(FlagState::Value(cf)) = cmp.flags.get(&Flag::Cf) else {
        panic!("cf");
    };
    for seed in SEEDS {
        let (a0, c) = (inp(seed, Gpr::Rax) as u32, inp(seed, Gpr::Rcx) as u32);
        assert_eq!(eval_expr(zf, seed), u64::from(a0 == c));
        assert_eq!(eval_expr(cf, seed), u64::from(a0 < c));
    }
    let xor = ok(|a| a.xor(eax, eax).unwrap());
    assert!(matches!(xor.flags[&Flag::Af], FlagState::Clobbered));
    let FlagState::Value(zf) = &xor.flags[&Flag::Zf] else {
        panic!()
    };
    assert_eq!(eval_expr(zf, 1), 1);
    let inc = ok(|a| a.inc(eax).unwrap());
    assert!(!inc.flags.contains_key(&Flag::Cf));
    let shl = ok(|a| a.shl(eax, 1).unwrap());
    // CF is now modeled exactly: the bit shifted out (bit 31 for shl eax,1).
    let FlagState::Value(cf) = &shl.flags[&Flag::Cf] else {
        panic!("shl cf modeled")
    };
    for seed in SEEDS {
        let a0 = inp(seed, Gpr::Rax) as u32;
        assert_eq!(eval_expr(cf, seed), u64::from(a0 >> 31));
    }
    // OF is now modeled for a count of exactly 1: for shl, msb(result) XOR cf =
    // bit30(a0) XOR bit31(a0).
    let FlagState::Value(of) = &shl.flags[&Flag::Of] else {
        panic!("shl of modeled at count 1")
    };
    for seed in SEEDS {
        let a0 = inp(seed, Gpr::Rax) as u32;
        assert_eq!(eval_expr(of, seed), u64::from(((a0 >> 30) ^ (a0 >> 31)) & 1));
    }
    let mov = ok(|a| a.mov(eax, ecx).unwrap());
    assert!(mov.flags.is_empty());
}

#[test]
fn pushfq_packs_the_flags_and_popfq_restores_them() {
    // `pushf` packs the live modeled flags into an rflags word at their bit
    // positions: rsp moves by 8 and the slot holds a concrete function of the
    // flag inputs (no longer an opaque term).
    let sem = ok(|a| a.pushfq().unwrap());
    assert_eq!(sem.writes.len(), 1);
    assert_eq!(sem.writes[0].address, rsp_off(-8));
    assert!(eval_with(&sem.writes[0].value, &|name| input_value(0, name)).is_some());

    // `pushf`/`popf` round-trips the flags: each modeled flag is restored to a
    // concrete value equal to its entry value (bit b in {0,1} reads back as b),
    // which is how VMProtect's junk-guard bracket preserves them.
    let round = ok(|a| {
        a.pushfq().unwrap();
        a.popfq().unwrap();
    });
    assert_eq!(round.regs[&Gpr::Rsp], input("rsp_in"));
    for (flag, name) in [
        (Flag::Cf, "cf_in"),
        (Flag::Pf, "pf_in"),
        (Flag::Af, "af_in"),
        (Flag::Zf, "zf_in"),
        (Flag::Sf, "sf_in"),
        (Flag::Of, "of_in"),
    ] {
        let FlagState::Value(e) = &round.flags[&flag] else {
            panic!("{flag:?} should be a restored value");
        };
        for b in [0u64, 1] {
            let got = eval_with(e, &|n| if n == name { b } else { 0 });
            assert_eq!(got, Some(b), "{flag:?} restore of {b}");
        }
    }

    // A flag consumer after the bracket now lifts (the carry is available),
    // where before the restore made it refuse.
    ok(|a| {
        a.pushfq().unwrap();
        a.popfq().unwrap();
        a.adc(rax, rcx).unwrap();
    });
}

#[test]
fn unmodeled_instructions_fail_closed_naming_the_instruction() {
    type Case = (&'static str, Box<dyn FnOnce(&mut CodeAssembler)>);
    let cases: Vec<Case> = vec![
        ("cpuid", Box::new(|a| a.cpuid().unwrap())),
        ("rdtsc", Box::new(|a| a.rdtsc().unwrap())),
    ];
    for (name, build) in cases {
        match lift(build) {
            Err(LiftError::Unsupported { instruction, .. }) => {
                assert!(instruction.contains(name), "{instruction}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    assert!(matches!(
        lift_bytes(&NativeAlgebra, &[0xEB, 0x00], 0),
        Err(LiftError::Unsupported { .. })
    ));
    assert!(matches!(
        lift_bytes(&NativeAlgebra, &[0x90, 0x06], 0),
        Err(LiftError::Decode { offset: 1 })
    ));
}

#[test]
fn rip_relative_is_an_absolute_address() {
    let sem = lift_bytes(&NativeAlgebra, &[0x8B, 0x05, 0x20, 0, 0, 0], 0x1000).unwrap();
    assert_eq!(sem.reads.len(), 1);
    assert_eq!(
        sem.reads[0].address,
        NativeAlgebra.constant(Width::W64, 0x1006 + 0x20)
    );
}

#[test]
fn fs_gs_segment_access_is_modeled_with_a_base_intrinsic() {
    // gs:[0x28] now lifts to a read whose address adds a segment_base_gs intrinsic
    // (previously refused as Unsupported). The evaluator binds the base per thread.
    let sem = lift(|a| a.mov(rax, qword_ptr(0x28).gs()).unwrap()).unwrap();
    assert_eq!(sem.reads.len(), 1);
    let addr = &sem.reads[0].address;
    // the base is opaque to a plain input/mem eval, but naming it is enough: the
    // address must reference the gs segment-base intrinsic.
    assert!(
        format!("{addr:?}").contains("segment_base_gs"),
        "gs address missing base intrinsic: {addr:?}"
    );
    // fs is modeled too.
    assert!(lift(|a| a.mov(rax, qword_ptr(0x28).fs()).unwrap()).is_ok());
}

fn w_of(bits: u32) -> Width {
    Width::from_bytes((bits / 8) as usize).unwrap()
}

fn eval_with(expr: &NativeExpr, input: &dyn Fn(&str) -> u64) -> Option<u64> {
    expr.eval(input, &|addr, _| mix(addr ^ 0xABCD))
}

fn rsp_off(off: i64) -> NativeExpr {
    bin(
        BinOp::Add,
        input("rsp_in"),
        NativeAlgebra.constant(Width::W64, off as u64),
    )
}

#[test]
fn push_pop_round_trip_restores_values_and_rsp() {
    let sem = ok(|a| {
        a.push(rcx).unwrap();
        a.push(rdx).unwrap();
        a.pop(rax).unwrap();
        a.pop(rbx).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
    assert!(sem.written.contains(&Gpr::Rsp));
    assert!(sem.reads.is_empty());
    assert_eq!(sem.writes.len(), 2);
    assert_eq!(sem.writes[0].address, rsp_off(-8));
    assert_eq!(sem.writes[1].address, rsp_off(-16));
    assert_eq!(sem.writes[0].value, input("rcx_in"));
    assert_eq!(sem.writes[1].value, input("rdx_in"));
    for seed in SEEDS {
        assert_eq!(reg(&sem, seed, Gpr::Rax), inp(seed, Gpr::Rdx));
        assert_eq!(reg(&sem, seed, Gpr::Rbx), inp(seed, Gpr::Rcx));
    }
}

#[test]
fn push_forms_pop_to_memory_and_pop_rsp() {
    let sem = ok(|a| {
        a.push(qword_ptr(rbx)).unwrap();
        a.push(-2i32).unwrap();
        a.push(rsp).unwrap();
        a.pop(rsi).unwrap();
        a.pop(rdi).unwrap();
        a.pop(rax).unwrap();
    });
    assert_eq!(sem.reads.len(), 1);
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
    assert_eq!(
        sem.regs[&Gpr::Rax],
        NativeAlgebra.load(Width::W64, input("rbx_in"))
    );
    for seed in SEEDS {
        assert_eq!(
            reg(&sem, seed, Gpr::Rsi),
            inp(seed, Gpr::Rsp).wrapping_sub(16)
        );
        assert_eq!(reg(&sem, seed, Gpr::Rdi), (-2i64) as u64);
    }

    // Intel: pop [rsp] computes its address after rsp has been incremented.
    let sem = ok(|a| {
        a.push(rcx).unwrap();
        a.pop(qword_ptr(rsp)).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
    assert_eq!(sem.writes.len(), 2);
    assert_eq!(sem.writes[1].address, input("rsp_in"));
    assert_eq!(sem.writes[1].value, input("rcx_in"));

    let sem = ok(|a| {
        a.push(rcx).unwrap();
        a.pop(rsp).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rsp], input("rcx_in"));
    assert!(
        lift(|a| {
            a.push(rcx).unwrap();
            a.pop(rsp).unwrap();
            a.push(rax).unwrap();
        })
        .is_err()
    );
}

#[test]
fn push_pop_16_bit_operands() {
    let sem = ok(|a| {
        a.push(cx).unwrap();
        a.pop(bx).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
    assert_eq!(sem.writes[0].width, Width::W16);
    assert_eq!(sem.writes[0].address, rsp_off(-2));
    for seed in SEEDS {
        let (b0, c) = (inp(seed, Gpr::Rbx), inp(seed, Gpr::Rcx));
        assert_eq!(reg(&sem, seed, Gpr::Rbx), (b0 & !0xFFFF) | (c & 0xFFFF));
    }
}

#[test]
fn rsp_tracks_constant_adjustments_and_fails_closed_otherwise() {
    let sem = ok(|a| {
        a.sub(rsp, 0x28).unwrap();
        a.push(rcx).unwrap();
        a.mov(rax, qword_ptr(rsp)).unwrap();
        a.mov(rbx, qword_ptr(rsp + 8)).unwrap();
        a.add(rsp, 0x28).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rax], input("rcx_in"));
    assert_eq!(
        sem.regs[&Gpr::Rbx],
        NativeAlgebra.load(Width::W64, rsp_off(-0x28))
    );
    assert_eq!(sem.regs[&Gpr::Rsp], rsp_off(-8));
    assert_eq!(sem.writes[0].address, rsp_off(-0x30));
    // `mov rsp, rbp` from an untracked rbp rebases the stack onto rbp: rsp now
    // IS rbp, so the push is tracked relative to rbp (sound, not a refusal).
    let rebased = ok(|a| {
        a.mov(rsp, rbp).unwrap();
        a.push(rax).unwrap();
        a.mov(rbx, qword_ptr(rsp)).unwrap(); // reads the just-pushed rax
    });
    assert_eq!(rebased.regs[&Gpr::Rbx], input("rax_in"));
    // `and rsp, imm` is non-linear: rsp genuinely stops being a constant offset
    // from any base, so a later pop fails closed.
    let masked = lift(|a| {
        a.and(rsp, -16).unwrap();
        a.pop(rax).unwrap();
    });
    assert!(matches!(masked, Err(LiftError::Unsupported { .. })));
}

#[test]
fn rbp_frame_pointer_restores_rsp_and_forwards_locals() {
    // Standard MSVC frame: push rbp; mov rbp,rsp; sub rsp,N; ...; mov rsp,rbp; pop rbp.
    // The epilogue restores rsp THROUGH rbp, which only tracks if rbp is followed
    // as a frame pointer. A local spilled to [rbp-8] must forward on reload.
    let sem = ok(|a| {
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.sub(rsp, 0x20).unwrap();
        a.mov(qword_ptr(rbp - 8), rcx).unwrap();
        a.mov(rax, qword_ptr(rbp - 8)).unwrap();
        a.mov(rsp, rbp).unwrap();
        a.pop(rbp).unwrap();
    });
    // Local forwarded from the frame slot.
    assert_eq!(sem.regs[&Gpr::Rax], input("rcx_in"));
    // rbp and rsp both restored to their entry values.
    assert_eq!(sem.regs[&Gpr::Rbp], input("rbp_in"));
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
}

#[test]
fn lea_frame_pointer_and_lea_teardown_track_rsp() {
    // Frame pointer established with `lea rbp,[rsp]` and torn down with
    // `lea rsp,[rbp]` (the large-frame idiom that avoids `mov`/`add rsp`).
    let sem = ok(|a| {
        a.push(rbp).unwrap();
        a.lea(rbp, qword_ptr(rsp)).unwrap(); // rbp = saved-rbp slot
        a.sub(rsp, 0x100).unwrap();
        a.mov(qword_ptr(rbp - 0x80), rdx).unwrap();
        a.mov(rax, qword_ptr(rbp - 0x80)).unwrap();
        a.lea(rsp, qword_ptr(rbp)).unwrap(); // restore rsp through the frame ptr
        a.pop(rbp).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rax], input("rdx_in"));
    assert_eq!(sem.regs[&Gpr::Rbp], input("rbp_in"));
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
}

#[test]
fn leave_tears_down_a_tracked_frame() {
    // `leave` == `mov rsp,rbp; pop rbp`, restoring both through the frame ptr.
    let sem = ok(|a| {
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.sub(rsp, 0x100).unwrap();
        a.mov(qword_ptr(rbp - 0x80), rdx).unwrap();
        a.mov(rax, qword_ptr(rbp - 0x80)).unwrap();
        a.leave().unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rax], input("rdx_in"));
    assert_eq!(sem.regs[&Gpr::Rbp], input("rbp_in"));
    assert_eq!(sem.regs[&Gpr::Rsp], input("rsp_in"));
    // `leave` with no established frame pointer must fail closed.
    assert!(matches!(
        lift(|a| {
            a.leave().unwrap();
            a.pop(rax).unwrap();
        }),
        Err(LiftError::Unsupported { .. })
    ));
}

#[test]
fn control_and_debug_registers_lift_as_opaque_state_and_sinks() {
    use iced_x86::code_asm::{cr3, dr7};
    // Reading a control register yields an opaque 64-bit term (not a bail), and
    // the same register reads back to the same term.
    let sem = ok(|a| {
        a.mov(rax, cr3).unwrap();
        a.mov(rbx, cr3).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rax], sem.regs[&Gpr::Rbx]);
    assert_ne!(sem.regs[&Gpr::Rax], input("rax_in"));
    // Writing a control/debug register is a sink: it changes no modeled GPR.
    let sem = ok(|a| {
        a.mov(cr3, rax).unwrap();
        a.mov(dr7, rbx).unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rax], input("rax_in"));
    assert_eq!(sem.regs[&Gpr::Rbx], input("rbx_in"));
}

#[test]
fn string_ops_model_loads_scans_and_ports() {
    // lods: al <- [rsi], rsi advances; no flags.
    let sem = ok(|a| a.lodsb().unwrap());
    assert_ne!(sem.regs[&Gpr::Rsi], input("rsi_in"));
    // scas (non-rep): compare sets flags (ZF present).
    let sem = ok(|a| a.scasb().unwrap());
    assert!(sem.flags.contains_key(&Flag::Zf));
    assert_ne!(sem.regs[&Gpr::Rdi], input("rdi_in"));
    // repne scas: data-dependent stop -> rcx/rdi opaque, flags clobbered.
    let sem = ok(|a| a.repne().scasb().unwrap());
    assert!(matches!(sem.flags[&Flag::Zf], FlagState::Clobbered));
    // ins: writes [rdi] from a port (one store), rdi advances.
    let sem = ok(|a| a.insb().unwrap());
    assert_eq!(sem.writes.len(), 1);
    assert_ne!(sem.regs[&Gpr::Rdi], input("rdi_in"));
    // outs: reads [rsi] and writes a port (a sink -> no modeled store).
    let sem = ok(|a| a.outsb().unwrap());
    assert_eq!(sem.writes.len(), 0);
    assert_ne!(sem.regs[&Gpr::Rsi], input("rsi_in"));
}

#[test]
fn cmpxchg_selects_on_the_accumulator_compare() {
    // Not equal: accumulator (rax) != dest (rbx) -> rax loaded with dest, dest kept.
    let ne = ok(|a| {
        a.mov(rax, 0x11u64).unwrap();
        a.mov(rbx, 0x22u64).unwrap();
        a.mov(rcx, 0x33u64).unwrap();
        a.cmpxchg(rbx, rcx).unwrap();
    });
    assert_eq!(reg(&ne, 0, Gpr::Rax), 0x22);
    assert_eq!(reg(&ne, 0, Gpr::Rbx), 0x22);
    // Equal: accumulator == dest -> dest written with src, accumulator kept.
    let eq = ok(|a| {
        a.mov(rax, 0x22u64).unwrap();
        a.mov(rbx, 0x22u64).unwrap();
        a.mov(rcx, 0x33u64).unwrap();
        a.cmpxchg(rbx, rcx).unwrap();
    });
    assert_eq!(reg(&eq, 0, Gpr::Rax), 0x22);
    assert_eq!(reg(&eq, 0, Gpr::Rbx), 0x33);
}

#[test]
fn lock_prefix_is_stripped_and_lifts_as_the_base_rmw() {
    // `lock xadd [rsp-8], rdx` has the same data effect as the unlocked form.
    let locked = lift(|a| {
        a.sub(rsp, 0x10).unwrap();
        a.mov(qword_ptr(rsp), rcx).unwrap();
        a.lock().xadd(qword_ptr(rsp), rdx).unwrap();
        a.mov(rax, qword_ptr(rsp)).unwrap(); // sum forwarded
    });
    let sem = locked.expect("lock xadd lifts");
    // rax = old [rsp] (rcx) + rdx ; rdx (old dest = rcx) returned in rdx.
    for seed in SEEDS {
        let (c, d) = (inp(seed, Gpr::Rcx), inp(seed, Gpr::Rdx));
        assert_eq!(reg(&sem, seed, Gpr::Rax), c.wrapping_add(d));
        assert_eq!(reg(&sem, seed, Gpr::Rdx), c);
    }
}

#[test]
fn rep_stos_clears_rcx_and_clobbers_the_region() {
    // `rep stosb` zeroes rcx and advances rdi; a later aliasing load fails closed
    // under default options (the region barrier forbids forwarding a stale store).
    let sem = ok(|a| {
        a.mov(rcx, 0x40u64).unwrap();
        a.rep().stosb().unwrap();
    });
    assert_eq!(sem.regs[&Gpr::Rcx], NativeAlgebra.constant(Width::W64, 0));
    assert_ne!(sem.regs[&Gpr::Rdi], input("rdi_in"));
    // A store then a rep-clobber then a reload of the same slot cannot forward.
    let aliased = lift(|a| {
        a.mov(qword_ptr(rdi), rcx).unwrap();
        a.rep().stosb().unwrap();
        a.mov(rax, qword_ptr(rdi)).unwrap();
    });
    assert!(matches!(
        aliased,
        Err(LiftError::MemoryAliasing { .. } | LiftError::Unsupported { .. })
    ));
}

#[test]
fn rsp_set_from_a_clobbered_register_rebases_soundly() {
    // rbp is reloaded with rcx, then rsp is set from it: rsp now IS rcx, so the
    // pop reads from rcx-based memory. This is sound (exactly what the code does)
    // rather than a refusal -- the rebase follows rsp onto whatever it is set to.
    let sem = ok(|a| {
        a.push(rbp).unwrap();
        a.mov(rbp, rsp).unwrap();
        a.mov(rbp, rcx).unwrap(); // rbp now holds rcx
        a.mov(rsp, rbp).unwrap(); // rsp = rcx
        a.mov(qword_ptr(rsp), rdx).unwrap(); // store at [rcx]
        a.pop(rax).unwrap(); // reads [rcx] back -> rdx
    });
    assert_eq!(sem.regs[&Gpr::Rax], input("rdx_in"));
    // rsp advanced by 8 past the rebased base (rcx).
    for seed in SEEDS {
        assert_eq!(reg(&sem, seed, Gpr::Rsp), inp(seed, Gpr::Rcx).wrapping_add(8));
    }
}

struct Ref {
    result: u64,
    cf: u64,
    of: u64,
    zf: u64,
    sf: u64,
    pf: u64,
    af: u64,
}

fn carry_ref(bits: u32, sub: bool, a: u64, b: u64, c: u64) -> Ref {
    let w = w_of(bits);
    let (a, b) = (w.truncate(a), w.truncate(b));
    let (result, cf) = if sub {
        (
            w.truncate(a.wrapping_sub(b).wrapping_sub(c)),
            u128::from(a) < u128::from(b) + u128::from(c),
        )
    } else {
        let full = u128::from(a) + u128::from(b) + u128::from(c);
        (w.truncate(full as u64), (full >> bits) & 1 == 1)
    };
    let top = |x: u64| (x >> (bits - 1)) & 1;
    let of = if sub {
        top((a ^ b) & (a ^ result))
    } else {
        top((a ^ result) & (b ^ result))
    };
    Ref {
        result,
        cf: u64::from(cf),
        of,
        zf: u64::from(result == 0),
        sf: top(result),
        pf: u64::from((result & 0xFF).count_ones().is_multiple_of(2)),
        af: ((a ^ b ^ result) >> 4) & 1,
    }
}

fn check_flags(sem: &Sem, seed: u64, want: &Ref) {
    for (flag, v) in [
        (Flag::Cf, want.cf),
        (Flag::Of, want.of),
        (Flag::Zf, want.zf),
        (Flag::Sf, want.sf),
        (Flag::Pf, want.pf),
        (Flag::Af, want.af),
    ] {
        let FlagState::Value(e) = &sem.flags[&flag] else {
            panic!("{flag:?}")
        };
        assert_eq!(eval_expr(e, seed), v, "{flag:?}");
    }
}

#[test]
fn adc_sbb_use_carry_in_and_set_flags() {
    let adc32 = ok(|a| a.adc(eax, ecx).unwrap());
    let sbb64 = ok(|a| a.sbb(rbx, rdx).unwrap());
    let adc8 = ok(|a| a.adc(cl, dl).unwrap());
    let sbb8 = ok(|a| a.sbb(al, bl).unwrap());
    for seed in SEEDS {
        let cin = input_value(seed, "cf_in");
        let (a0, b0, c, d) = (
            inp(seed, Gpr::Rax),
            inp(seed, Gpr::Rbx),
            inp(seed, Gpr::Rcx),
            inp(seed, Gpr::Rdx),
        );
        let w = carry_ref(32, false, a0, c, cin);
        assert_eq!(reg(&adc32, seed, Gpr::Rax), w.result);
        check_flags(&adc32, seed, &w);
        let w = carry_ref(64, true, b0, d, cin);
        assert_eq!(reg(&sbb64, seed, Gpr::Rbx), w.result);
        check_flags(&sbb64, seed, &w);
        let w = carry_ref(8, false, c, d, cin);
        assert_eq!(reg(&adc8, seed, Gpr::Rcx), (c & !0xFF) | w.result);
        check_flags(&adc8, seed, &w);
        let w = carry_ref(8, true, a0, b0, cin);
        assert_eq!(reg(&sbb8, seed, Gpr::Rax), (a0 & !0xFF) | w.result);
        check_flags(&sbb8, seed, &w);
    }
}

#[test]
fn adc_consumes_an_in_block_carry_and_memory_destination() {
    let sem = ok(|a| {
        a.cmp(rax, rcx).unwrap();
        a.adc(rdx, 0).unwrap();
    });
    let mem = ok(|a| a.adc(qword_ptr(rbx), rcx).unwrap());
    for seed in SEEDS {
        let (a0, c, d) = (
            inp(seed, Gpr::Rax),
            inp(seed, Gpr::Rcx),
            inp(seed, Gpr::Rdx),
        );
        assert_eq!(reg(&sem, seed, Gpr::Rdx), d.wrapping_add(u64::from(a0 < c)));
        let old = mix(inp(seed, Gpr::Rbx) ^ 0xABCD);
        let want = old.wrapping_add(c).wrapping_add(input_value(seed, "cf_in"));
        assert_eq!(eval_expr(&mem.writes[0].value, seed), want);
    }
    // A constant-count shift now models CF exactly (the bit shifted out), so a
    // following adc in a carry-chain consumes it instead of failing closed.
    let shifted = ok(|a| {
        a.shl(eax, 1).unwrap();
        a.adc(ebx, ecx).unwrap();
    });
    for seed in SEEDS {
        let eax0 = inp(seed, Gpr::Rax) as u32;
        let (ebx0, ecx0) = (inp(seed, Gpr::Rbx) as u32, inp(seed, Gpr::Rcx) as u32);
        let cf = eax0 >> 31;
        let want = ebx0.wrapping_add(ecx0).wrapping_add(cf);
        assert_eq!(reg(&shifted, seed, Gpr::Rbx), u64::from(want));
    }
    // imul CF stays genuinely unmodeled, so a following sbb still fails closed.
    let multiplied = lift(|a| {
        a.imul_2(eax, ecx).unwrap();
        a.sbb(ebx, ecx).unwrap();
    });
    assert!(matches!(multiplied, Err(LiftError::Unsupported { .. })));
}

#[allow(clippy::struct_excessive_bools)]
struct CmpFlags {
    cf: bool,
    zf: bool,
    sf: bool,
    of: bool,
    pf: bool,
}

type FlagPred = fn(&CmpFlags) -> bool;

fn cmp_flags(a: u32, c: u32) -> CmpFlags {
    let r = a.wrapping_sub(c);
    CmpFlags {
        cf: a < c,
        zf: r == 0,
        sf: r >> 31 == 1,
        of: (((a ^ c) & (a ^ r)) >> 31) & 1 == 1,
        pf: (r & 0xFF).count_ones().is_multiple_of(2),
    }
}

macro_rules! cc_cases {
    ($(($cmov:ident, $set:ident, $pred:expr)),* $(,)?) => {
        vec![$((
            stringify!($cmov),
            Box::new(|a: &mut CodeAssembler| {
                a.cmp(eax, ecx).unwrap();
                a.$cmov(edx, ebx).unwrap();
                a.$set(r8b).unwrap();
            }) as Box<dyn Fn(&mut CodeAssembler)>,
            $pred as FlagPred,
        )),*]
    };
}

#[test]
fn cmovcc_and_setcc_follow_every_condition() {
    let cases = cc_cases![
        (cmovo, seto, |f| f.of),
        (cmovno, setno, |f| !f.of),
        (cmovb, setb, |f| f.cf),
        (cmovae, setae, |f| !f.cf),
        (cmove, sete, |f| f.zf),
        (cmovne, setne, |f| !f.zf),
        (cmovbe, setbe, |f| f.cf || f.zf),
        (cmova, seta, |f| !(f.cf || f.zf)),
        (cmovs, sets, |f| f.sf),
        (cmovns, setns, |f| !f.sf),
        (cmovp, setp, |f| f.pf),
        (cmovnp, setnp, |f| !f.pf),
        (cmovl, setl, |f| f.sf != f.of),
        (cmovge, setge, |f| f.sf == f.of),
        (cmovle, setle, |f| f.zf || f.sf != f.of),
        (cmovg, setg, |f| !f.zf && f.sf == f.of),
    ];
    for (name, build, pred) in cases {
        let sem = ok(|a| build(a));
        for seed in SEEDS {
            // random 32-bit values are never equal, so also force rcx == rax
            for equal in [false, true] {
                let f = |n: &str| {
                    if equal && n == "rcx_in" {
                        input_value(seed, "rax_in")
                    } else {
                        input_value(seed, n)
                    }
                };
                let (a0, c) = (f("rax_in"), f("rcx_in"));
                let (b, d, r) = (f("rbx_in"), f("rdx_in"), f("r8_in"));
                let taken = pred(&cmp_flags(a0 as u32, c as u32));
                let want_d = if taken { b } else { d } & 0xFFFF_FFFF;
                let got_d = eval_with(&sem.regs[&Gpr::Rdx], &f).unwrap();
                let got_r = eval_with(&sem.regs[&Gpr::R8], &f).unwrap();
                assert_eq!(got_d, want_d, "{name} cmov seed {seed} eq {equal}");
                assert_eq!(
                    got_r,
                    (r & !0xFF) | u64::from(taken),
                    "{name} set seed {seed} eq {equal}"
                );
            }
        }
    }
}

#[test]
fn cmov_setcc_read_entry_flags_fold_constants_and_fail_closed() {
    let sem = ok(|a| {
        a.cmove(rax, rcx).unwrap();
        a.sete(byte_ptr(rdx)).unwrap();
    });
    assert_eq!(sem.writes[0].width, Width::W8);
    for seed in SEEDS {
        let zf = input_value(seed, "zf_in");
        let want = if zf == 1 {
            inp(seed, Gpr::Rcx)
        } else {
            inp(seed, Gpr::Rax)
        };
        assert_eq!(reg(&sem, seed, Gpr::Rax), want);
        assert_eq!(eval_expr(&sem.writes[0].value, seed), zf);
    }
    let sem = ok(|a| {
        a.xor(eax, eax).unwrap();
        a.cmovb(ebx, ecx).unwrap();
        a.cmovae(edx, ecx).unwrap();
    });
    assert_eq!(
        sem.regs[&Gpr::Rbx],
        zext64(trunc(Width::W32, input("rbx_in")))
    );
    assert_eq!(
        sem.regs[&Gpr::Rdx],
        zext64(trunc(Width::W32, input("rcx_in")))
    );
    // `imul` clobbers CF (unmodeled), so `cmovb` SELECTS on a flag whose
    // computation was not modeled. That is a selection, not a branch: the
    // condition becomes a free term and the block lifts, with a destination no
    // evaluation can pin down. Control flow is untouched -- a conditional jump on
    // a clobbered flag still fails closed.
    let get = |name: &str| input_value(0, name);
    let cmov = ok(|a| {
        a.imul_2(eax, ecx).unwrap();
        a.cmovb(ebx, ecx).unwrap();
    });
    assert_eq!(eval_with(&cmov.regs[&Gpr::Rbx], &get), None);
    let set = ok(|a| {
        a.imul_2(eax, ecx).unwrap();
        a.sete(dl).unwrap();
    });
    assert_eq!(eval_with(&set.regs[&Gpr::Rdx], &get), None);
}

fn wide_mul_ref(bits: u32, signed: bool, a: u64, b: u64) -> (u64, u64) {
    let w = w_of(bits);
    let p: u128 = if signed {
        (i128::from(w.sign_extend(a) as i64) * i128::from(w.sign_extend(b) as i64)) as u128
    } else {
        u128::from(w.truncate(a)) * u128::from(w.truncate(b))
    };
    (w.truncate(p as u64), w.truncate((p >> bits) as u64))
}

type Build = Box<dyn Fn(&mut CodeAssembler)>;

#[test]
fn one_operand_mul_and_imul_write_the_wide_product() {
    let cases: Vec<(u32, bool, Build)> = vec![
        (8, false, Box::new(|a| a.mul(cl).unwrap())),
        (16, false, Box::new(|a| a.mul(cx).unwrap())),
        (32, false, Box::new(|a| a.mul(ecx).unwrap())),
        (64, false, Box::new(|a| a.mul(rcx).unwrap())),
        (8, true, Box::new(|a| a.imul(cl).unwrap())),
        (16, true, Box::new(|a| a.imul(cx).unwrap())),
        (32, true, Box::new(|a| a.imul(ecx).unwrap())),
        (64, true, Box::new(|a| a.imul(rcx).unwrap())),
    ];
    let corners = [
        (u64::MAX, u64::MAX, 7),
        (1 << 63, u64::MAX, 7),
        (0x8000_0000, 0x8000_0000, 7),
        (0x80, 0x80, 7),
        (0x8000, 0xFFFF, 7),
    ];
    for (bits, signed, build) in &cases {
        let sem = ok(|a| build(a));
        assert!(matches!(sem.flags[&Flag::Cf], FlagState::Clobbered));
        let mut inputs: Vec<(u64, u64, u64)> = corners.to_vec();
        inputs.extend(SEEDS.map(|s| (mix(s), mix(s + 100), mix(s + 200))));
        for (a0, c, d) in inputs {
            let f = |n: &str| match n {
                "rax_in" => a0,
                "rcx_in" => c,
                "rdx_in" => d,
                _ => 0,
            };
            let (lo, hi) = wide_mul_ref(*bits, *signed, a0, c);
            let got = |g: Gpr| eval_with(&sem.regs[&g], &f).unwrap();
            let ctx = format!("{bits} {signed} {a0:x} {c:x}");
            match bits {
                8 => {
                    assert_eq!(got(Gpr::Rax), (a0 & !0xFFFF) | (hi << 8) | lo, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), d, "{ctx}");
                }
                16 => {
                    assert_eq!(got(Gpr::Rax), (a0 & !0xFFFF) | lo, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), (d & !0xFFFF) | hi, "{ctx}");
                }
                _ => {
                    assert_eq!(got(Gpr::Rax), lo, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), hi, "{ctx}");
                }
            }
        }
    }
}

#[test]
fn div_and_idiv_consume_the_wide_dividend() {
    let cases: Vec<(u32, bool, Build)> = vec![
        (8, false, Box::new(|a| a.div(cl).unwrap())),
        (16, false, Box::new(|a| a.div(cx).unwrap())),
        (32, false, Box::new(|a| a.div(ecx).unwrap())),
        (64, false, Box::new(|a| a.div(rcx).unwrap())),
        (8, true, Box::new(|a| a.idiv(cl).unwrap())),
        (16, true, Box::new(|a| a.idiv(cx).unwrap())),
        (32, true, Box::new(|a| a.idiv(ecx).unwrap())),
        (64, true, Box::new(|a| a.idiv(rcx).unwrap())),
    ];
    for (bits, signed, build) in &cases {
        let w = w_of(*bits);
        let sem = ok(|a| build(a));
        let mut checked = 0;
        for s in 0..64u64 {
            let (r1, r2, r3) = (mix(s), mix(s + 1000), mix(s + 2000));
            let (j1, j2, j3) = (mix(s + 3000), mix(s + 4000), mix(s + 5000));
            let d = w.truncate(r1).max(1);
            // dividend = q*d + r (feasible quotient by construction); expected values come from Rust division
            let (dividend, q, r) = if *signed {
                let dsx = i128::from(w.sign_extend(d) as i64);
                let qsx = i128::from(w.sign_extend(r2) as i64);
                let prod = qsx * dsx;
                let mag = i128::from(r3) % dsx.abs();
                let n = prod + if prod < 0 { -mag } else { mag };
                let half = 1i128 << (bits - 1);
                if n / dsx < -half || n / dsx >= half {
                    continue;
                }
                (
                    n as u128,
                    w.truncate((n / dsx) as u64),
                    w.truncate((n % dsx) as u64),
                )
            } else {
                let n = u128::from(w.truncate(r2)) * u128::from(d) + u128::from(r3) % u128::from(d);
                (
                    n,
                    w.truncate((n / u128::from(d)) as u64),
                    w.truncate((n % u128::from(d)) as u64),
                )
            };
            let (hi, lo) = (
                w.truncate((dividend >> bits) as u64),
                w.truncate(dividend as u64),
            );
            let (rax_in, rdx_in) = match bits {
                8 => ((j1 & !0xFFFF) | (hi << 8) | lo, j2),
                16 => ((j1 & !0xFFFF) | lo, (j2 & !0xFFFF) | hi),
                32 => ((j1 << 32) | lo, (j2 << 32) | hi),
                _ => (lo, hi),
            };
            let rcx_in = (j3 & !w.mask()) | d;
            let f = |n: &str| match n {
                "rax_in" => rax_in,
                "rdx_in" => rdx_in,
                "rcx_in" => rcx_in,
                _ => 0,
            };
            let got = |g: Gpr| eval_with(&sem.regs[&g], &f).unwrap();
            let ctx = format!("{bits} {signed} seed {s}");
            match bits {
                8 => {
                    assert_eq!(got(Gpr::Rax), (rax_in & !0xFFFF) | (r << 8) | q, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), rdx_in, "{ctx}");
                }
                16 => {
                    assert_eq!(got(Gpr::Rax), (rax_in & !0xFFFF) | q, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), (rdx_in & !0xFFFF) | r, "{ctx}");
                }
                _ => {
                    assert_eq!(got(Gpr::Rax), q, "{ctx}");
                    assert_eq!(got(Gpr::Rdx), r, "{ctx}");
                }
            }
            checked += 1;
        }
        assert!(checked > 20, "{bits} {signed}: only {checked} cases");
    }
}

#[test]
fn div_is_undefined_where_hardware_faults() {
    let udiv = ok(|a| a.div(ecx).unwrap());
    let idiv = ok(|a| a.idiv(ecx).unwrap());
    let eval = |sem: &Sem, rax_in: u64, rdx_in: u64, rcx_in: u64| {
        let f = |n: &str| match n {
            "rax_in" => rax_in,
            "rdx_in" => rdx_in,
            "rcx_in" => rcx_in,
            _ => 0,
        };
        eval_with(&sem.regs[&Gpr::Rax], &f)
    };
    assert_eq!(eval(&udiv, 100, 0, 7), Some(14));
    assert_eq!(eval(&udiv, 100, 0, 0), None);
    assert_eq!(eval(&udiv, 0, 5, 3), None);
    assert_eq!(eval(&idiv, 0x8000_0000, 0, 1), None);
    assert_eq!(eval(&idiv, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF), None);
    assert_eq!(
        eval(&idiv, u64::from((-100i32) as u32), 0xFFFF_FFFF, 7),
        Some(u64::from((-14i32) as u32))
    );
}

type Case = (&'static str, Box<dyn Fn(&mut CodeAssembler)>);

fn lift_assuming(build: impl FnOnce(&mut CodeAssembler)) -> Result<Sem, LiftError> {
    let mut asm = CodeAssembler::new(64).expect("assembler");
    build(&mut asm);
    let bytes = asm.assemble(0x1000).expect("assemble");
    let options = LiftOptions {
        assume_stack_disjoint: true,
        ..LiftOptions::default()
    };
    lift_bytes_with(&NativeAlgebra, &bytes, 0x1000, options)
}

fn shift_ref(m: &str, bits: u32, v: u64, c: u64) -> u64 {
    let w = w_of(bits);
    let cnt = c & if bits == 64 { 63 } else { 31 };
    let v = w.truncate(v);
    let r = match m {
        "shl" => v.checked_shl(cnt as u32).unwrap_or(0),
        "shr" => v.checked_shr(cnt as u32).unwrap_or(0),
        "sar" => (w.sign_extend(v) as i64 >> cnt.min(63)) as u64,
        "rol" => {
            let k = (cnt % u64::from(bits)) as u32;
            if k == 0 {
                v
            } else {
                (v << k) | (v >> (bits - k))
            }
        }
        _ => {
            let k = (cnt % u64::from(bits)) as u32;
            if k == 0 {
                v
            } else {
                (v >> k) | (v << (bits - k))
            }
        }
    };
    w.truncate(r)
}

#[test]
fn variable_count_shifts_and_rotates_match_hardware() {
    type Build = fn(&mut CodeAssembler);
    macro_rules! case {
        ($name:literal, $bits:literal, $m:ident, $dst:expr) => {
            (
                $name,
                $bits,
                (|a: &mut CodeAssembler| a.$m($dst, cl).unwrap()) as Build,
            )
        };
    }
    let cases: Vec<(&str, u32, Build)> = vec![
        case!("shl", 8, shl, bl),
        case!("shr", 8, shr, bl),
        case!("sar", 8, sar, bl),
        case!("rol", 8, rol, bl),
        case!("ror", 8, ror, bl),
        case!("shl", 16, shl, bx),
        case!("shr", 16, shr, bx),
        case!("sar", 16, sar, bx),
        case!("rol", 16, rol, bx),
        case!("ror", 16, ror, bx),
        case!("shl", 32, shl, ebx),
        case!("shr", 32, shr, ebx),
        case!("sar", 32, sar, ebx),
        case!("rol", 32, rol, ebx),
        case!("ror", 32, ror, ebx),
        case!("shl", 64, shl, rbx),
        case!("shr", 64, shr, rbx),
        case!("sar", 64, sar, rbx),
        case!("rol", 64, rol, rbx),
        case!("ror", 64, ror, rbx),
    ];
    for (m, bits, build) in cases {
        let sem = ok(build);
        assert!(sem.written.contains(&Gpr::Rbx));
        let rotate = m == "rol" || m == "ror";
        // OF and CF are both MODELED for every variable shift/rotate now (as a
        // select on the count): SHL/SHR zero-extend the work value, SAR sign-extends
        // it so a count > width reads the replicated sign bit = the hardware CF; OF
        // is the silicon value (shifts) or the 1-bit-count value (rotates), else the
        // entry OF unchanged. VMProtect feeds these into a following adc/sbb/jo.
        let FlagState::Value(of) = &sem.flags[&Flag::Of] else {
            panic!("{m}{bits} of should be modeled")
        };
        let cf_modeled = true;
        if cf_modeled {
            assert!(matches!(sem.flags[&Flag::Cf], FlagState::Value(_)), "{m}{bits} cf modeled");
        } else {
            assert!(matches!(sem.flags[&Flag::Cf], FlagState::Clobbered), "{m}{bits} cf clobbered");
        }
        assert_eq!(sem.flags.contains_key(&Flag::Zf), !rotate);
        for seed in 0..8 {
            for count in 0..=70u64 {
                let get = |name: &str| {
                    if name == "rcx_in" {
                        (mix(seed) & !0xFF) | count
                    } else {
                        input_value(seed, name)
                    }
                };
                let b0 = get("rbx_in");
                let want = shift_ref(m, bits, b0, count);
                let want = match bits {
                    64 | 32 => want,
                    _ => (b0 & !w_of(bits).mask()) | want,
                };
                assert_eq!(
                    eval_with(&sem.regs[&Gpr::Rbx], &get),
                    Some(want),
                    "{m}{bits} count {count}"
                );
                // Verify the modeled rotate CF against hardware for counts below
                // the width (where the architectural 5/6-bit mask and the width
                // mask agree). ROL: CF = LSB of result; ROR: CF = MSB; count 0
                // leaves CF = cf_in.
                if cf_modeled && count < u64::from(bits) {
                    let FlagState::Value(cf) = &sem.flags[&Flag::Cf] else { unreachable!() };
                    let want_cf = if count == 0 {
                        get("cf_in") & 1
                    } else if m == "rol" {
                        want & 1
                    } else if m == "ror" {
                        (want >> (bits - 1)) & 1
                    } else if m == "shl" {
                        // last bit out = bit (bits-count) of the source
                        (b0 >> (u64::from(bits) - count)) & 1
                    } else {
                        // shr/sar: bit (count-1) of the source
                        (b0 >> (count - 1)) & 1
                    };
                    assert_eq!(eval_with(cf, &get), Some(want_cf), "{m}{bits} cf count {count}");
                }
                // Verify the modeled OF for counts below the width. Shifts: SHL =
                // msb(result)^CF, SHR = msb(source), SAR = 0. Rotates: defined only
                // at count 1 (ROL msb^LSB, ROR msb^bit(msb-1)); otherwise unchanged.
                // A zero count leaves OF = of_in for both.
                if count < u64::from(bits) {
                    let want_of = if count == 0 {
                        get("of_in") & 1
                    } else if rotate {
                        if count == 1 && m == "rol" {
                            ((want >> (bits - 1)) & 1) ^ (want & 1)
                        } else if count == 1 {
                            ((want >> (bits - 1)) & 1) ^ ((want >> (bits - 2)) & 1)
                        } else {
                            get("of_in") & 1
                        }
                    } else if m == "shl" {
                        let cf = (b0 >> (u64::from(bits) - count)) & 1;
                        ((want >> (bits - 1)) & 1) ^ cf
                    } else if m == "shr" {
                        (b0 >> (bits - 1)) & 1
                    } else {
                        0 // sar
                    };
                    assert_eq!(eval_with(of, &get), Some(want_of), "{m}{bits} of count {count}");
                }
            }
        }
    }
}

#[test]
fn loads_forward_from_a_wider_store_and_skip_disjoint_ranges() {
    let sem = ok(|a| {
        a.mov(qword_ptr(rcx), rdx).unwrap();
        a.mov(eax, dword_ptr(rcx + 4)).unwrap();
        a.mov(bl, byte_ptr(rcx + 1)).unwrap();
        a.mov(rsi, qword_ptr(rcx + 8)).unwrap();
        a.mov(edi, dword_ptr(rcx + 2)).unwrap();
    });
    for seed in SEEDS {
        let d = inp(seed, Gpr::Rdx);
        assert_eq!(reg(&sem, seed, Gpr::Rax), d >> 32);
        assert_eq!(reg(&sem, seed, Gpr::Rbx) & 0xFF, (d >> 8) & 0xFF);
        assert_eq!(reg(&sem, seed, Gpr::Rdi), (d >> 16) & 0xFFFF_FFFF);
    }
    assert_eq!(sem.reads.len(), 1);
    assert!(!sem.assumes_stack_disjoint);
    // A load that CONTAINS a store is composed from several writes rather than
    // refused. With the high half also stored, every byte is known, so the
    // result is checkable -- this is VMProtect's `push r; xor [rsp],e32; pop r`
    // idiom, where an 8-byte load sits over a 4-byte store.
    let sem = ok(|a| {
        a.mov(qword_ptr(rcx), rsi).unwrap();
        a.mov(dword_ptr(rcx), edx).unwrap();
        a.mov(rax, qword_ptr(rcx)).unwrap();
    });
    assert!(sem.reads.is_empty());
    for seed in SEEDS {
        let (d, si) = (inp(seed, Gpr::Rdx), inp(seed, Gpr::Rsi));
        assert_eq!(reg(&sem, seed, Gpr::Rax), (si & !0xFFFF_FFFF) | (d & 0xFFFF_FFFF));
    }
    // With the high half never written, the composition reads exactly the four
    // bytes it is missing and nothing more.
    let sem = ok(|a| {
        a.mov(dword_ptr(rcx), edx).unwrap();
        a.mov(rax, qword_ptr(rcx)).unwrap();
    });
    assert_eq!(sem.reads.len(), 1);
    assert_eq!(sem.reads[0].width, Width::W32);
}

#[test]
fn stack_frame_versus_foreign_pointer_needs_the_labeled_assumption() {
    let frame = |a: &mut CodeAssembler| {
        a.sub(rsp, 0x28).unwrap();
        a.mov(qword_ptr(rsp + 0x20), rcx).unwrap();
        a.mov(rax, qword_ptr(rdx)).unwrap();
        a.mov(rbx, qword_ptr(rsp + 0x20)).unwrap();
        a.mov(esi, dword_ptr(0x4000)).unwrap();
    };
    assert!(matches!(lift(frame), Err(LiftError::MemoryAliasing { .. })));
    let sem = lift_assuming(frame).expect("lift");
    assert!(sem.assumes_stack_disjoint);
    for seed in SEEDS {
        assert_eq!(reg(&sem, seed, Gpr::Rbx), inp(seed, Gpr::Rcx));
    }
    assert_eq!(sem.reads.len(), 2);

    let refused: Vec<Case> = vec![
        (
            "two foreign pointers",
            Box::new(|a| {
                a.mov(qword_ptr(rcx), rbx).unwrap();
                a.mov(rax, qword_ptr(rdx)).unwrap();
            }),
        ),
        (
            "frame at or above entry rsp",
            Box::new(|a| {
                a.mov(qword_ptr(rsp + 8), rcx).unwrap();
                a.mov(rax, qword_ptr(rdx)).unwrap();
            }),
        ),
        (
            "rsp-derived pointer",
            Box::new(|a| {
                a.mov(qword_ptr(rsp - 0x30), rbx).unwrap();
                a.lea(rcx, ptr(rsp + rdx)).unwrap();
                a.mov(rax, qword_ptr(rcx)).unwrap();
            }),
        ),
        (
            "rsp-derived pointer laundered through memory",
            Box::new(|a| {
                a.lea(rax, ptr(rsp - 0x10)).unwrap();
                a.mov(qword_ptr(rdx), rax).unwrap();
                a.mov(rcx, qword_ptr(rdx)).unwrap();
                a.mov(qword_ptr(rsp - 0x10), rbx).unwrap();
                a.mov(rsi, qword_ptr(rcx + rdi)).unwrap();
            }),
        ),
        (
            "rsp-derived pointer through a sub-register write",
            Box::new(|a| {
                a.mov(rax, rsp).unwrap();
                a.mov(qword_ptr(rsp - 0x20), rbx).unwrap();
                a.mov(al, cl).unwrap();
                a.mov(rsi, qword_ptr(rax + rdi)).unwrap();
            }),
        ),
    ];
    for (name, build) in refused {
        assert!(
            matches!(lift_assuming(&build), Err(LiftError::MemoryAliasing { .. })),
            "{name}"
        );
    }
    // restoring a pushed register does not make it rsp-derived
    let sem = lift_assuming(|a| {
        a.push(rbx).unwrap();
        a.mov(rax, qword_ptr(rcx)).unwrap();
        a.pop(rbx).unwrap();
        a.mov(rax, qword_ptr(rbx)).unwrap();
    })
    .expect("lift");
    assert!(sem.assumes_stack_disjoint);
}

#[test]
fn sign_extension_to_the_upper_half() {
    let cdq = ok(|a| a.cdq().unwrap());
    let cqo = ok(|a| a.cqo().unwrap());
    let cwd = ok(|a| a.cwd().unwrap());
    let chain = ok(|a| {
        a.cbw().unwrap();
        a.cwde().unwrap();
    });
    let cdqe = ok(|a| a.cdqe().unwrap());
    for seed in SEEDS {
        let (a0, d0) = (inp(seed, Gpr::Rax), inp(seed, Gpr::Rdx));
        assert_eq!(
            reg(&cdq, seed, Gpr::Rdx),
            u64::from(((a0 as i32) >> 31) as u32)
        );
        assert_eq!(reg(&cdq, seed, Gpr::Rax), a0);
        assert_eq!(reg(&cqo, seed, Gpr::Rdx), ((a0 as i64) >> 63) as u64);
        let dx = u64::from(((a0 as i16) >> 15) as u16);
        assert_eq!(reg(&cwd, seed, Gpr::Rdx), (d0 & !0xFFFF) | dx);
        let ax1 = u64::from(i16::from(a0 as i8) as u16);
        let eax1 = u64::from(i32::from(ax1 as u16 as i16) as u32);
        assert_eq!(reg(&chain, seed, Gpr::Rax), eax1);
        assert_eq!(reg(&cdqe, seed, Gpr::Rax), i64::from(a0 as i32) as u64);
    }
    assert!(cdq.flags.is_empty());
    assert_eq!(cdq.written.len(), 1);
}

fn bit_ref(m: &str, bits: u32, v: u64, off: u64) -> (u64, u64) {
    let k = off % u64::from(bits);
    let bit = (v >> k) & 1;
    let new = match m {
        "bts" => v | (1 << k),
        "btr" => v & !(1 << k),
        "btc" => v ^ (1 << k),
        _ => v,
    };
    (bit, w_of(bits).truncate(new))
}

#[test]
fn bit_test_family_sets_cf_and_updates_the_operand() {
    type Build = fn(&mut CodeAssembler);
    macro_rules! reg_case {
        ($m:literal, $f:ident, $bits:literal, $dst:expr, $src:expr) => {
            (
                $m,
                $bits,
                (|a: &mut CodeAssembler| a.$f($dst, $src).unwrap()) as Build,
            )
        };
    }
    let cases: Vec<(&str, u32, Build)> = vec![
        reg_case!("bt", bt, 64, rbx, rcx),
        reg_case!("bts", bts, 64, rbx, rcx),
        reg_case!("btr", btr, 32, ebx, ecx),
        reg_case!("btc", btc, 32, ebx, ecx),
        reg_case!("bts", bts, 16, bx, cx),
        reg_case!("btc", btc, 16, bx, cx),
    ];
    for (m, bits, build) in cases {
        let sem = ok(build);
        let FlagState::Value(cf) = &sem.flags[&Flag::Cf] else {
            panic!("cf {m}{bits}")
        };
        // bt/bts/btr/btc define only CF; PF/AF/SF/OF/ZF are LEFT UNCHANGED on real
        // silicon (not clobbered), so they never appear in the effect set.
        assert!(!sem.flags.contains_key(&Flag::Of), "{m}{bits} of unchanged");
        assert!(!sem.flags.contains_key(&Flag::Pf), "{m}{bits} pf unchanged");
        assert!(!sem.flags.contains_key(&Flag::Af), "{m}{bits} af unchanged");
        assert!(!sem.flags.contains_key(&Flag::Sf), "{m}{bits} sf unchanged");
        assert!(!sem.flags.contains_key(&Flag::Zf));
        for seed in SEEDS {
            let (b0, c) = (inp(seed, Gpr::Rbx), inp(seed, Gpr::Rcx));
            let w = w_of(bits);
            let (bit, new) = bit_ref(m, bits, w.truncate(b0), w.truncate(c));
            assert_eq!(eval_expr(cf, seed), bit, "{m}{bits}");
            let want = match (m, bits) {
                ("bt", _) => b0,
                (_, 16) => (b0 & !0xFFFF) | new,
                _ => new,
            };
            assert_eq!(reg(&sem, seed, Gpr::Rbx), want, "{m}{bits}");
        }
    }
    let sem = ok(|a| {
        a.bts(rbx, 70).unwrap();
        a.btr(dword_ptr(rcx), 33).unwrap();
        a.bt(rdx, 3).unwrap();
    });
    for seed in SEEDS {
        assert_eq!(reg(&sem, seed, Gpr::Rbx), inp(seed, Gpr::Rbx) | (1 << 6));
    }
    let FlagState::Value(cf) = &sem.flags[&Flag::Cf] else {
        panic!("cf")
    };
    for seed in SEEDS {
        assert_eq!(eval_expr(cf, seed), (inp(seed, Gpr::Rdx) >> 3) & 1);
    }
    assert_eq!(sem.writes.len(), 1);
    assert_eq!(sem.writes[0].width, Width::W32);
    for seed in SEEDS {
        let old = mix(inp(seed, Gpr::Rcx) ^ 0xABCD) & 0xFFFF_FFFF;
        assert_eq!(eval_expr(&sem.writes[0].value, seed), old & !(1 << 1));
    }
    // `bts [mem], reg`: the register bit offset selects a byte at base+(off sar 3)
    // and bit off&7 within it. Now modeled (was refused): one byte read + write,
    // CF from the tested bit.
    let sem = ok(|a| a.bts(dword_ptr(rdx), ecx).unwrap());
    assert_eq!(sem.writes.len(), 1);
    assert_eq!(sem.writes[0].width, Width::W8);
    assert!(matches!(sem.flags[&Flag::Cf], FlagState::Value(_)));
    // OF (and the other status flags) are LEFT UNCHANGED, not clobbered.
    assert!(!sem.flags.contains_key(&Flag::Of));
}

#[test]
fn bsf_bsr_index_and_leave_dest_unchanged_for_zero_source() {
    let sem = ok(|a| {
        a.bsf(ebx, ecx).unwrap();
        a.bsr(rdx, rsi).unwrap();
    });
    let FlagState::Value(zf) = &sem.flags[&Flag::Zf] else {
        panic!("zf")
    };
    // CF is now DEFINED (cleared), matching silicon / the emulator, not clobbered.
    assert!(matches!(sem.flags[&Flag::Cf], FlagState::Value(_)));
    for seed in SEEDS {
        // SEEDS never make the source exactly 0, so the dest is the bit index.
        let (c, s) = (inp(seed, Gpr::Rcx) as u32, inp(seed, Gpr::Rsi));
        assert_ne!(c, 0);
        assert_ne!(s, 0);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), u64::from(c.trailing_zeros()));
        assert_eq!(reg(&sem, seed, Gpr::Rdx), u64::from(s.ilog2()));
        assert_eq!(eval_expr(zf, seed), 0);
    }
    // Zero source: the destination is left UNCHANGED (`src==0 ? old : index`).
    // The concrete evaluator can't evaluate `bsf(0)`/`bsr(0)` (it returns None),
    // but the symbolic simplifier cancels the opaque arm (`idx ^ idx = 0`) so the
    // real engine recovers the old value; here we only check the ZF the lift
    // defines for a zero source.
    let zero_rsi = |name: &str| u64::from(name != "rsi_in");
    assert_eq!(eval_with(zf, &zero_rsi), Some(1));
}

#[test]
fn bswap_reverses_bytes() {
    let sem = ok(|a| {
        a.bswap(ebx).unwrap();
        a.bswap(rsi).unwrap();
    });
    for seed in SEEDS {
        let b0 = inp(seed, Gpr::Rbx);
        let s0 = inp(seed, Gpr::Rsi);
        // 32-bit bswap reverses the low 4 bytes and zero-extends.
        assert_eq!(reg(&sem, seed, Gpr::Rbx), u64::from((b0 as u32).swap_bytes()));
        assert_eq!(reg(&sem, seed, Gpr::Rsi), s0.swap_bytes());
    }
    // bswap leaves flags untouched.
    assert!(sem.flags.is_empty());
}

#[test]
fn xadd_exchanges_then_adds_and_sets_add_flags() {
    let sem = ok(|a| a.xadd(ebx, ecx).unwrap());
    let FlagState::Value(zf) = &sem.flags[&Flag::Zf] else {
        panic!("zf")
    };
    let FlagState::Value(cf) = &sem.flags[&Flag::Cf] else {
        panic!("cf")
    };
    for seed in SEEDS {
        let (b0, c0) = (inp(seed, Gpr::Rbx) as u32, inp(seed, Gpr::Rcx) as u32);
        assert_eq!(reg(&sem, seed, Gpr::Rbx), u64::from(b0.wrapping_add(c0)));
        assert_eq!(reg(&sem, seed, Gpr::Rcx), u64::from(b0)); // old dst -> src
        assert_eq!(eval_expr(zf, seed), u64::from(b0.wrapping_add(c0) == 0));
        let carry = u64::from((u64::from(b0) + u64::from(c0)) > 0xFFFF_FFFF);
        assert_eq!(eval_expr(cf, seed), carry);
    }
    // Memory destination: one store of the sum, the register takes the old memory value.
    let mem = ok(|a| a.xadd(qword_ptr(rax), rcx).unwrap());
    assert_eq!(mem.writes.len(), 1);
    for seed in SEEDS {
        let old = mix(inp(seed, Gpr::Rax) ^ 0xABCD);
        assert_eq!(reg(&mem, seed, Gpr::Rcx), old);
        assert_eq!(
            eval_expr(&mem.writes[0].value, seed),
            old.wrapping_add(inp(seed, Gpr::Rcx))
        );
    }
}

#[test]
fn flag_ops_set_clear_and_complement_carry() {
    let stc = ok(|a| a.stc().unwrap());
    let FlagState::Value(cf) = &stc.flags[&Flag::Cf] else {
        panic!("stc cf")
    };
    assert_eq!(cf.as_const(), Some(1));
    let clc = ok(|a| a.clc().unwrap());
    let FlagState::Value(cf) = &clc.flags[&Flag::Cf] else {
        panic!("clc cf")
    };
    assert_eq!(cf.as_const(), Some(0));
    // cmc complements the entry carry; only CF is touched.
    let cmc = ok(|a| a.cmc().unwrap());
    let FlagState::Value(cf) = &cmc.flags[&Flag::Cf] else {
        panic!("cmc cf")
    };
    assert_eq!(cmc.flags.len(), 1);
    for seed in SEEDS {
        assert_eq!(eval_expr(cf, seed), input_value(seed, "cf_in") ^ 1);
    }
    // cmc fails closed when CF is not modeled at that point (imul clobbers it).
    assert!(matches!(
        lift(|a| {
            a.imul_2(eax, ecx).unwrap();
            a.cmc().unwrap();
        }),
        Err(LiftError::Unsupported { .. })
    ));
}

fn dbl_shift_ref(left: bool, bits: u32, dst: u64, src: u64, count: u64) -> u64 {
    let w = w_of(bits);
    let mask = if bits == 64 { 63 } else { 31 };
    let n = count & mask;
    let (dst, src) = (w.truncate(dst), w.truncate(src));
    if n == 0 {
        return dst;
    }
    let b = u64::from(bits);
    let r = if left {
        (dst << n) | (src >> (b - n))
    } else {
        (dst >> n) | (src << (b - n))
    };
    w.truncate(r)
}

#[test]
fn shld_shrd_shift_in_bits_from_the_source() {
    // Constant counts at 32 and 64 bits.
    let sem = ok(|a| {
        a.shld(ebx, ecx, 5u32).unwrap();
        a.shrd(rsi, rdi, 9u32).unwrap();
    });
    for seed in SEEDS {
        let (b0, c0) = (inp(seed, Gpr::Rbx), inp(seed, Gpr::Rcx));
        let (s0, d0) = (inp(seed, Gpr::Rsi), inp(seed, Gpr::Rdi));
        assert_eq!(reg(&sem, seed, Gpr::Rbx), dbl_shift_ref(true, 32, b0, c0, 5));
        assert_eq!(reg(&sem, seed, Gpr::Rsi), dbl_shift_ref(false, 64, s0, d0, 9));
    }
    // A zero count is a true no-op.
    let noop = ok(|a| a.shld(ebx, ecx, 0u32).unwrap());
    assert!(noop.written.is_empty());

    // Variable (CL) counts at 32 and 64 bits, swept across the masked range.
    for (left, bits) in [(true, 32u32), (false, 32), (true, 64), (false, 64)] {
        let sem = if bits == 32 {
            if left {
                ok(|a| a.shld(ebx, ecx, cl).unwrap())
            } else {
                ok(|a| a.shrd(ebx, ecx, cl).unwrap())
            }
        } else if left {
            ok(|a| a.shld(rbx, rcx, cl).unwrap())
        } else {
            ok(|a| a.shrd(rbx, rcx, cl).unwrap())
        };
        for seed in 0..8 {
            for count in 0..=70u64 {
                let get = |name: &str| {
                    if name == "rcx_in" {
                        (mix(seed) & !0xFF) | count
                    } else {
                        input_value(seed, name)
                    }
                };
                let b0 = get("rbx_in");
                let c0 = get("rcx_in");
                let want = dbl_shift_ref(left, bits, b0, c0, count);
                assert_eq!(
                    eval_with(&sem.regs[&Gpr::Rbx], &get),
                    Some(want),
                    "{}{bits} count {count}",
                    if left { "shld" } else { "shrd" }
                );
            }
        }
    }

    // Undefined per the ISA -- a variable count on a 16-bit operand (the mask
    // admits 16..=31), and any constant count at or over the operand size.
    // Both now LIFT, writing an opaque term: the hardware result is some
    // function of the operands, and a free term over-approximates every such
    // function. `eval_with` cannot evaluate it, which is the point -- the
    // destination holds no claimed value.
    for sem in [
        ok(|a| a.shld(bx, cx, cl).unwrap()),
        ok(|a| a.shld(bx, cx, 20u32).unwrap()),
        ok(|a| a.bswap(bx).unwrap()),
    ] {
        let get = |name: &str| input_value(0, name);
        assert_eq!(eval_with(&sem.regs[&Gpr::Rbx], &get), None);
    }
}

fn rotate_carry_ref(left: bool, bits: u32, dst: u64, cin: u64, count: u64) -> (u64, u64) {
    let w = w_of(bits);
    let modulus = u64::from(bits) + 1;
    let mask = if bits == 64 { 63 } else { 31 };
    let k = (count & mask) % modulus;
    let dst = w.truncate(dst);
    if k == 0 {
        return (dst, cin & 1);
    }
    let v = dst | ((cin & 1) << bits);
    let full = (1u64 << modulus) - 1;
    let r = if left {
        ((v << k) | (v >> (modulus - k))) & full
    } else {
        ((v >> k) | (v << (modulus - k))) & full
    };
    (r & w.mask(), (r >> bits) & 1)
}

#[test]
fn rcl_rcr_rotate_the_operand_through_carry() {
    type Build = fn(&mut CodeAssembler);
    let cases: Vec<(&str, bool, u32, u64, Build)> = vec![
        ("rcl", true, 8, 3, |a| a.rcl(bl, 3u32).unwrap()),
        ("rcr", false, 8, 1, |a| a.rcr(bl, 1u32).unwrap()),
        ("rcl", true, 16, 7, |a| a.rcl(bx, 7u32).unwrap()),
        ("rcr", false, 16, 5, |a| a.rcr(bx, 5u32).unwrap()),
        ("rcl", true, 32, 1, |a| a.rcl(ebx, 1u32).unwrap()),
        ("rcr", false, 32, 13, |a| a.rcr(ebx, 13u32).unwrap()),
        ("rcl", true, 32, 20, |a| a.rcl(ebx, 20u32).unwrap()),
    ];
    for (name, left, bits, count, build) in cases {
        let sem = ok(build);
        let FlagState::Value(cf) = &sem.flags[&Flag::Cf] else {
            panic!("{name}{bits} cf")
        };
        // OF is defined only when the masked count is exactly 1 (RCL: msb^CF-out;
        // RCR: msb^bit(msb-1)); any other count leaves OF UNCHANGED on silicon.
        let mask = if bits == 64 { 63 } else { 31 };
        let of_defined = (count & mask) == 1;
        let of = if of_defined {
            match &sem.flags[&Flag::Of] {
                FlagState::Value(e) => Some(e.clone()),
                other => panic!("{name}{bits} of should be defined, got {other:?}"),
            }
        } else {
            assert!(!sem.flags.contains_key(&Flag::Of), "{name}{bits} of unchanged");
            None
        };
        // SF/ZF/AF/PF are architecturally unaffected.
        assert!(!sem.flags.contains_key(&Flag::Zf));
        let w = w_of(bits);
        for seed in SEEDS {
            let b0 = inp(seed, Gpr::Rbx);
            let cin = input_value(seed, "cf_in");
            let (want_dst, want_cf) = rotate_carry_ref(left, bits, b0, cin, count);
            let want_reg = match bits {
                32 => want_dst,
                _ => (b0 & !w.mask()) | want_dst,
            };
            assert_eq!(reg(&sem, seed, Gpr::Rbx), want_reg, "{name}{bits} dst");
            assert_eq!(eval_expr(cf, seed), want_cf, "{name}{bits} cf");
            if let Some(of) = &of {
                let msb = (want_dst >> (bits - 1)) & 1;
                let want_of = if left {
                    msb ^ want_cf
                } else {
                    msb ^ ((want_dst >> (bits - 2)) & 1)
                };
                assert_eq!(eval_expr(of, seed), want_of, "{name}{bits} of");
            }
        }
    }
    // A zero count changes nothing.
    let noop = ok(|a| a.rcl(ebx, 0u32).unwrap());
    assert!(noop.written.is_empty());

    // The two shapes the exact path cannot express -- a 64-bit operand (the
    // rotated value needs 65 bits) and a variable count (the modulus is
    // width+1, so the count cannot be masked) -- are over-approximated as an
    // unknown function of the operands rather than refused. Defined behaviour
    // modelled loosely, so the destination is opaque but the block lifts.
    for sem in [
        ok(|a| a.rcl(rbx, 3u32).unwrap()),
        ok(|a| a.rcr(ebx, cl).unwrap()),
    ] {
        assert_eq!(eval_with(&sem.regs[&Gpr::Rbx], &|name| input_value(0, name)), None);
    }
    // Fail closed when the carry-in is not modeled (imul clobbers CF).
    assert!(matches!(
        lift(|a| {
            a.imul_2(eax, ecx).unwrap();
            a.rcl(ebx, 1u32).unwrap();
        }),
        Err(LiftError::Unsupported { .. })
    ));
}

fn lift_entry_args(build: impl FnOnce(&mut CodeAssembler)) -> Result<Sem, LiftError> {
    let mut asm = CodeAssembler::new(64).expect("assembler");
    build(&mut asm);
    let bytes = asm.assemble(0x1000).expect("assemble");
    let options = LiftOptions {
        entry_args_disjoint_from_frame: true,
        ..LiftOptions::default()
    };
    lift_bytes_with(&NativeAlgebra, &bytes, 0x1000, options)
}

#[test]
fn an_incoming_argument_load_is_disjoint_from_an_own_frame_store_only_on_request() {
    let build = |a: &mut CodeAssembler| {
        a.push(rbx).unwrap();
        a.mov(qword_ptr(rsp - 0x20), rsi).unwrap();
        a.mov(rax, qword_ptr(rdx + 8)).unwrap();
        a.pop(rbx).unwrap();
    };
    assert!(matches!(lift_default(build), Err(LiftError::MemoryAliasing { .. })));
    let sem = lift_entry_args(build).expect("lift");
    assert!(sem.assumes_stack_disjoint);
}

#[test]
fn the_entry_argument_relaxation_stays_closed_for_everything_else() {
    type Build = Box<dyn Fn(&mut CodeAssembler)>;
    let refused: Vec<(&str, Build)> = vec![
        (
            "argument register modified before the load",
            Box::new(|a| {
                a.mov(qword_ptr(rsp - 0x20), rsi).unwrap();
                a.mov(rdx, rdi).unwrap();
                a.mov(rax, qword_ptr(rdx + 8)).unwrap();
            }),
        ),
        (
            "non-argument base",
            Box::new(|a| {
                a.mov(qword_ptr(rsp - 0x20), rsi).unwrap();
                a.mov(rax, qword_ptr(rbx + 8)).unwrap();
            }),
        ),
        (
            "indexed address",
            Box::new(|a| {
                a.mov(qword_ptr(rsp - 0x20), rsi).unwrap();
                a.mov(rax, qword_ptr(rdx + rdi)).unwrap();
            }),
        ),
        (
            "store reaches the entry rsp",
            Box::new(|a| {
                a.mov(qword_ptr(rsp - 4), rsi).unwrap();
                a.mov(rax, qword_ptr(rdx)).unwrap();
            }),
        ),
        (
            "store through a non-argument base",
            Box::new(|a| {
                a.mov(qword_ptr(rbx), rsi).unwrap();
                a.mov(rax, qword_ptr(rdx)).unwrap();
            }),
        ),
    ];
    for (name, build) in refused {
        assert!(
            matches!(lift_entry_args(&build), Err(LiftError::MemoryAliasing { .. })),
            "{name}"
        );
    }
}

fn lift_default(build: impl FnOnce(&mut CodeAssembler)) -> Result<Sem, LiftError> {
    let mut asm = CodeAssembler::new(64).expect("assembler");
    build(&mut asm);
    let bytes = asm.assemble(0x1000).expect("assemble");
    lift_bytes_with(&NativeAlgebra, &bytes, 0x1000, LiftOptions::default())
}

#[test]
fn bmi2_variable_shift_and_rorx() {
    use iced_x86::code_asm::ebp;
    for seed in 0..12u64 {
        let c = input_value(seed, "rcx_in") as u32;
        let d = input_value(seed, "rdx_in") as u32;
        // shlx eax, ecx, edx  => eax = ecx << (edx & 31)
        let sem = ok(|a| a.shlx(eax, ecx, edx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c << (d & 31), "shlx");
        // shrx
        let sem = ok(|a| a.shrx(eax, ecx, edx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c >> (d & 31), "shrx");
        // sarx
        let sem = ok(|a| a.sarx(eax, ecx, edx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, ((c as i32) >> (d & 31)) as u32, "sarx");
        // rorx eax, ecx, 5 => eax = ror(ecx, 5)
        let sem = ok(|a| a.rorx(eax, ecx, 5u32).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c.rotate_right(5), "rorx");
        // 64-bit shlx rax, rcx, rdx
        let c64 = input_value(seed, "rcx_in");
        let d64 = input_value(seed, "rdx_in");
        let sem = ok(|a| a.shlx(rax, rcx, rdx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed), c64 << (d64 & 63), "shlx64");
        let _ = ebp;
    }
}

#[test]
fn bmi1_andn() {
    for seed in 0..12u64 {
        let c = input_value(seed, "rcx_in") as u32;
        let d = input_value(seed, "rdx_in") as u32;
        // andn eax, ecx, edx => eax = (~ecx) & edx
        let sem = ok(|a| a.andn(eax, ecx, edx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, (!c) & d, "andn");
    }
}

#[test]
fn bmi_count_and_bls_and_mulx() {
    for seed in 1..14u64 {
        let c = input_value(seed, "rcx_in") as u32;
        // tzcnt/lzcnt/popcnt are intrinsics -> just assert they lift and the value
        // node is present (semantics checked by the intrinsic evaluator elsewhere).
        assert!(lift(|a| a.tzcnt(eax, ecx).unwrap()).is_ok(), "tzcnt");
        assert!(lift(|a| a.lzcnt(eax, ecx).unwrap()).is_ok(), "lzcnt");
        assert!(lift(|a| a.popcnt(eax, ecx).unwrap()).is_ok(), "popcnt");
        // blsi/blsr/blsmsk have closed-form values -> differential check.
        let sem = ok(|a| a.blsi(eax, ecx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c & c.wrapping_neg(), "blsi");
        let sem = ok(|a| a.blsr(eax, ecx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c & c.wrapping_sub(1), "blsr");
        let sem = ok(|a| a.blsmsk(eax, ecx).unwrap());
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, c ^ c.wrapping_sub(1), "blsmsk");
        // mulx: {edx:eax grouping} -- rdx*src. mulx ebx, eax, ecx => edx*ecx, hi->ebx lo->eax
        let sem = ok(|a| a.mulx(ebx, eax, ecx).unwrap());
        let d = input_value(seed, "rdx_in") as u32;
        let prod = u64::from(d) * u64::from(c);
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rax], seed) as u32, prod as u32, "mulx lo");
        assert_eq!(eval_expr(&sem.regs[&Gpr::Rbx], seed) as u32, (prod >> 32) as u32, "mulx hi");
    }
}

#[test]
fn x87_fpu_lifts_not_refused() {
    use iced_x86::code_asm::qword_ptr;
    // int load (push) / float load / arith on memory / store+pop
    assert!(lift(|a| {
        a.fild(dword_ptr(rcx)).unwrap();      // push (int->f64)
        a.fadd(qword_ptr(rdx)).unwrap();      // st0 += *rdx
        a.fistp(dword_ptr(rax)).unwrap();     // store int, pop
    }).is_ok(), "fild/fadd/fistp");
    // ficomp -- the exact mnemonic that refused in NinjaRipper CFG recovery
    assert!(lift(|a| { a.fld1().unwrap(); a.ficomp(dword_ptr(rcx)).unwrap(); }).is_ok(), "ficomp");
    // fisub -- the other refused one
    assert!(lift(|a| { a.fld(qword_ptr(rcx)).unwrap(); a.fisub(dword_ptr(rdx)).unwrap(); }).is_ok(), "fisub");
    // float load / mul-by-memory / store+pop -> the store flows to real memory
    assert!(lift(|a| {
        a.fld(qword_ptr(rcx)).unwrap();
        a.fmul(qword_ptr(rdx)).unwrap();
        a.fstp(qword_ptr(rax)).unwrap();
    }).is_ok(), "fld/fmul/fstp");
}
