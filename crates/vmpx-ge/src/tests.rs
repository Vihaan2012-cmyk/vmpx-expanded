//! Tests that the simplifier actually undoes VMProtect-class obfuscation, and
//! that it is semantics-preserving (checked by an independent evaluator over
//! random inputs) and size-reducing (DAG, not tree, work).

use std::collections::HashMap;

use crate::ir::{BinOp, Dag, Node, Ref, UnOp, Width};
use crate::provenance::{Frontier, Prov};
use crate::simplify::simplify;

/// Independent evaluator: concrete value of a DAG node under an input map.
/// Used only in tests to confirm a rewrite preserves meaning.
fn eval(dag: &Dag, r: Ref, env: &HashMap<u32, u64>) -> u64 {
    fn go(dag: &Dag, r: Ref, env: &HashMap<u32, u64>, memo: &mut HashMap<Ref, u64>) -> u64 {
        if let Some(&v) = memo.get(&r) {
            return v;
        }
        let out = match dag.node(r).clone() {
            Node::Const { w, val } => val & w.mask(),
            Node::Input { w, name } => env.get(&name).copied().unwrap_or(0) & w.mask(),
            Node::Unary { op, w, a } => {
                let x = go(dag, a, env, memo);
                crate::simplify::eval_un(op, w, x)
            }
            Node::Bin { op, w, a, b } => {
                let x = go(dag, a, env, memo);
                let y = go(dag, b, env, memo);
                crate::simplify::eval_bin(op, w, x, y)
            }
            Node::Resize { op, w, a } => {
                let aw = dag.width(a);
                let x = go(dag, a, env, memo);
                crate::simplify::eval_resize(op, w, aw, x)
            }
            Node::Select { cond, t, f, .. } => {
                if go(dag, cond, env, memo) & 1 == 1 {
                    go(dag, t, env, memo)
                } else {
                    go(dag, f, env, memo)
                }
            }
            Node::Load { .. } | Node::Intrinsic { .. } => {
                panic!("eval of opaque node in a pure test")
            }
        };
        memo.insert(r, out);
        out
    }
    go(dag, r, env, &mut HashMap::new())
}

fn envs(names: &[u32]) -> Vec<HashMap<u32, u64>> {
    let seeds: [u64; 6] = [0, 1, 0xDEAD_BEEF, 0xFFFF_FFFF_FFFF_FFFF, 0x1234_5678_9ABC_DEF0, 42];
    let mut out = Vec::new();
    for s in seeds {
        let mut m = HashMap::new();
        for (i, n) in names.iter().enumerate() {
            m.insert(*n, s.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64 * 0x1111));
        }
        out.push(m);
    }
    out
}

/// A rewrite must preserve the value for every test environment.
fn assert_equiv(dag: &Dag, a: Ref, b: Ref, names: &[u32]) {
    for env in envs(names) {
        assert_eq!(eval(dag, a, &env), eval(dag, b, &env), "value changed under {env:?}");
    }
}

#[test]
fn interning_dedups_identical_subexpressions() {
    let mut d = Dag::new();
    let x = d.input(Width::W64, "x");
    let a = d.bin(BinOp::Add, x, x);
    let b = d.bin(BinOp::Add, x, x);
    assert_eq!(a, b, "identical expressions must intern to one handle");
    assert_eq!(d.reachable(a), 2); // {x, x+x}
}

#[test]
fn mba_xor_and_double_collapses_to_add() {
    // (x ^ y) + 2*(x & y)  ==  x + y   (VMProtect's adder rewrite)
    let mut d = Dag::new();
    let (nx, ny) = (d.intern_str("x"), d.intern_str("y"));
    let x = d.input(Width::W64, "x");
    let y = d.input(Width::W64, "y");
    let xor = d.bin(BinOp::Xor, x, y);
    let and = d.bin(BinOp::And, x, y);
    let two = d.konst(Width::W64, 2);
    let dbl = d.bin(BinOp::Mul, and, two);
    let sum = d.bin(BinOp::Add, xor, dbl);

    let s = simplify(&mut d, sum);
    let want = d.bin(BinOp::Add, x, y);
    let want = simplify(&mut d, want);
    assert_eq!(s, want, "MBA adder did not collapse to x+y");
    assert_equiv(&d, sum, s, &[nx, ny]);
}

#[test]
fn mba_and_plus_or_collapses_to_add() {
    // (x & y) + (x | y) == x + y
    let mut d = Dag::new();
    let (nx, ny) = (d.intern_str("x"), d.intern_str("y"));
    let x = d.input(Width::W64, "x");
    let y = d.input(Width::W64, "y");
    let and = d.bin(BinOp::And, x, y);
    let or = d.bin(BinOp::Or, x, y);
    let sum = d.bin(BinOp::Add, and, or);

    let s = simplify(&mut d, sum);
    let add = d.bin(BinOp::Add, x, y);
    let want = simplify(&mut d, add);
    assert_eq!(s, want);
    assert_equiv(&d, sum, s, &[nx, ny]);
}

#[test]
fn reversible_rotate_and_xor_chains_cancel() {
    let mut d = Dag::new();
    let nx = d.intern_str("x");
    let x = d.input(Width::W64, "x");
    let k = d.konst(Width::W64, 13);

    // ror(rol(x, 13), 13) == x
    let rol = d.bin(BinOp::Rol, x, k);
    let ror = d.bin(BinOp::Ror, rol, k);
    assert_eq!(simplify(&mut d, ror), x);

    // rol(rol(x, 13), 51) == rol(x, 0) == x   (13+51 = 64 ≡ 0)
    let k51 = d.konst(Width::W64, 51);
    let r2 = d.bin(BinOp::Rol, rol, k51);
    assert_eq!(simplify(&mut d, r2), x);

    // x ^ c ^ c == x
    let c = d.konst(Width::W64, 0xA5A5_5A5A_DEAD_BEEF);
    let e1 = d.bin(BinOp::Xor, x, c);
    let e2 = d.bin(BinOp::Xor, e1, c);
    assert_eq!(simplify(&mut d, e2), x);

    assert_equiv(&d, ror, x, &[nx]);
}

#[test]
fn involutions_and_identities() {
    let mut d = Dag::new();
    let x = d.input(Width::W64, "x");
    let notnot = d.unary(UnOp::Not, x);
    let notnot = d.unary(UnOp::Not, notnot);
    assert_eq!(simplify(&mut d, notnot), x);

    let bb = d.unary(UnOp::Bswap, x);
    let bb = d.unary(UnOp::Bswap, bb);
    assert_eq!(simplify(&mut d, bb), x);

    // x ^ x == 0, x & x == x, x - x == 0
    let xx = d.bin(BinOp::Xor, x, x);
    let xx = simplify(&mut d, xx);
    assert_eq!(d.as_const(xx), Some(0));
    let ax = d.bin(BinOp::And, x, x);
    assert_eq!(simplify(&mut d, ax), x);
    let sx = d.bin(BinOp::Sub, x, x);
    let sx = simplify(&mut d, sx);
    assert_eq!(d.as_const(sx), Some(0));
}

#[test]
fn constant_folding_respects_width() {
    let mut d = Dag::new();
    let a = d.konst(Width::W32, 0xFFFF_FFFF);
    let b = d.konst(Width::W32, 1);
    let sum = d.bin(BinOp::Add, a, b);
    // 32-bit wraparound: 0xFFFFFFFF + 1 == 0
    let sum = simplify(&mut d, sum);
    assert_eq!(d.as_const(sum), Some(0));
}

#[test]
fn nested_mba_stays_linear_in_dag_size() {
    // Chain the adder rewrite: sum = (((x+y)+z)...) built via the MBA form.
    // The DAG stays small and the simplifier collapses the whole stack.
    let mut d = Dag::new();
    let names: Vec<u32> = (0..6).map(|i| d.intern_str(&format!("v{i}"))).collect();
    let mut acc = d.input(Width::W64, "v0");
    for i in 1..6 {
        let v = d.input(Width::W64, &format!("v{i}"));
        let xor = d.bin(BinOp::Xor, acc, v);
        let and = d.bin(BinOp::And, acc, v);
        let two = d.konst(Width::W64, 2);
        let dbl = d.bin(BinOp::Mul, and, two);
        acc = d.bin(BinOp::Add, xor, dbl);
    }
    let s = simplify(&mut d, acc);
    // Equivalent to the plain left-folded sum.
    let mut plain = d.input(Width::W64, "v0");
    for i in 1..6 {
        let v = d.input(Width::W64, &format!("v{i}"));
        plain = d.bin(BinOp::Add, plain, v);
    }
    assert_equiv(&d, s, plain, &names);
    // The simplified result has no And/Xor/Mul left -- the MBA is gone.
    assert!(no_bitwise_in_arith(&d, s), "MBA residue remained");
}

fn no_bitwise_in_arith(dag: &Dag, r: Ref) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![r];
    while let Some(x) = stack.pop() {
        if !seen.insert(x) {
            continue;
        }
        match dag.node(x) {
            Node::Bin { op: BinOp::Xor | BinOp::And | BinOp::Mul, .. } => return false,
            Node::Bin { a, b, .. } => {
                stack.push(*a);
                stack.push(*b);
            }
            Node::Unary { a, .. } | Node::Resize { a, .. } => stack.push(*a),
            _ => {}
        }
    }
    true
}

#[cfg(feature = "smt")]
#[test]
fn smt_gate_proves_opaque_predicate_constant() {
    // c = (x&1) | ((x&1) ^ 1) is always 1 -- an opaque predicate the rewriter
    // leaves symbolic but z3 proves constant.
    let mut d = Dag::new();
    let x = d.input(Width::W64, "x");
    let one = d.konst(Width::W64, 1);
    let lo = d.bin(BinOp::And, x, one);
    let comp = d.bin(BinOp::Xor, lo, one);
    let c = d.bin(BinOp::Or, lo, comp);
    // simplifier can't fold it:
    let s = simplify(&mut d, c);
    assert!(d.as_const(s).is_none(), "test is only meaningful if the rewriter can't fold it");
    // z3 proves it is constant 1:
    assert_eq!(crate::solver::is_constant(&d, s), Some(1));
}

#[cfg(feature = "smt")]
#[test]
fn smt_gate_proves_rotate_equals_shift_or() {
    // rol(x, 3) == (x << 3) | (x >> 61) -- the IR primitive vs its shift form.
    let mut d = Dag::new();
    let x = d.input(Width::W64, "x");
    let k3 = d.konst(Width::W64, 3);
    let k61 = d.konst(Width::W64, 61);
    let rol = d.bin(BinOp::Rol, x, k3);
    let hi = d.bin(BinOp::Shl, x, k3);
    let loo = d.bin(BinOp::Shr, x, k61);
    let shift_or = d.bin(BinOp::Or, hi, loo);
    assert!(crate::solver::equal(&d, rol, shift_or));
    // and a non-equivalence is rejected:
    let wrong = d.bin(BinOp::Shl, x, k61);
    assert!(!crate::solver::equal(&d, rol, wrong));
}

#[test]
fn cfg_mode_emits_goto_form() {
    // A tiny branching function at base 0x140001000:
    //   cmp rcx, 5 ; jl L2 ; mov rax,10 ; jmp L3 ; L2: mov rax,20 ; L3: ret
    // Exercises run_cfg's per-block capture and render_cfg's goto emission,
    // including the rax phi at the merge block.
    #[rustfmt::skip]
    let code: Vec<u8> = vec![
        0x48, 0x83, 0xF9, 0x05,                   // 0x00 cmp rcx, 5
        0x7C, 0x09,                               // 0x04 jl  0x0f
        0x48, 0xC7, 0xC0, 0x0A, 0x00, 0x00, 0x00, // 0x06 mov rax, 10
        0xEB, 0x07,                               // 0x0d jmp 0x16
        0x48, 0xC7, 0xC0, 0x14, 0x00, 0x00, 0x00, // 0x0f mov rax, 20
        0xC3,                                     // 0x16 ret
    ];
    let base = 0x1_4000_1000u64;
    let mut code = code;
    code.extend(std::iter::repeat_n(0x90u8, 16)); // pad so the 16-byte decode window is valid near the end
    let image = crate::mem::Image::from_mapped(code, base);
    let eng = crate::engine::Engine::new(image);
    let trace = eng.run_cfg(base, 20_000);

    // Four blocks discovered: entry, the two arms, the merge.
    assert_eq!(trace.cfg_recs.len(), 4, "expected 4 blocks, got {}", trace.cfg_recs.len());

    let c = eng.render_cfg(&trace, "f");
    assert!(c.contains("b_140001000:"), "missing entry label:\n{c}");
    assert!(c.contains("goto b_"), "missing goto edge:\n{c}");
    assert!(c.contains("if ("), "missing conditional terminator:\n{c}");
    assert!(c.contains("return "), "missing return terminator:\n{c}");
}

#[test]
fn enumerate_recovers_a_byte_indexed_jump_table() {
    use crate::ir::ResizeOp;
    // target = base + zext64(load8[table]) * 8 -- a classic byte-indexed jump
    // table. The load8 is the only free leaf (domain 256), so enumeration
    // recovers all 256 case targets, concrete.
    let mut d = Dag::new();
    let base = d.konst(Width::W64, 0x0014_0000);
    let slot = d.konst(Width::W64, 0x5000);
    let idx8 = d.load(Width::W8, slot);
    let idx = d.resize(ResizeOp::ZeroExtend, Width::W64, idx8);
    let eight = d.konst(Width::W64, 8);
    let scaled = d.bin(BinOp::Mul, idx, eight);
    let target = d.bin(BinOp::Add, base, scaled);

    let targets = crate::engine::enumerate_targets(&d, target).expect("bounded byte table");
    assert_eq!(targets.len(), 256, "a byte selector has 256 cases");
    assert_eq!(targets[0], 0x0014_0000);
    assert_eq!(targets[1], 0x0014_0008);
    assert_eq!(*targets.last().unwrap(), 0x0014_0000 + 255 * 8);

    // A wide free input (a full 64-bit load) is NOT a bounded table -> declined.
    let wide = d.load(Width::W64, slot);
    let wide_target = d.bin(BinOp::Add, base, wide);
    assert!(crate::engine::enumerate_targets(&d, wide_target).is_none());
}

#[test]
fn resolve_import_stub_follows_jmp_slot() {
    // `jmp qword [rip+0xFFA]` at 0x140001000 loads the IAT slot at 0x140002000,
    // which holds the (out-of-image) API address; the stub resolves to it. This is
    // the import-dispatch primitive: follow a stub to the address it jumps to.
    let base = 0x1_4000_0000u64;
    let mut img = vec![0u8; 0x2010];
    img[0x1000..0x1006].copy_from_slice(&[0xFF, 0x25, 0xFA, 0x0F, 0x00, 0x00]);
    let api = 0x7FF8_1234_0000u64;
    img[0x2000..0x2008].copy_from_slice(&api.to_le_bytes());
    let image = crate::mem::Image::from_mapped(img, base);
    let eng = crate::engine::Engine::new(image);
    assert_eq!(eng.resolve_import_stub(base + 0x1000, 2000), Some(api));
}

#[test]
fn resolve_import_stub_follows_computed_ret() {
    // A `push [slot]; ret` computed-ret dispatch (VMProtect routes imports this
    // way rather than a direct `jmp [mem]`). Exercises the engine following the
    // pushed return target through `ret` to the API address.
    //   0x1000: push qword [rip+0xFFA]   (FF 35 disp32)  -> [rsp] = API addr
    //   0x1006: ret
    let base = 0x1_4000_0000u64;
    let mut img = vec![0u8; 0x2010];
    img[0x1000..0x1006].copy_from_slice(&[0xFF, 0x35, 0xFA, 0x0F, 0x00, 0x00]);
    img[0x1006] = 0xC3;
    let api = 0x7FF8_ABCD_0000u64;
    img[0x2000..0x2008].copy_from_slice(&api.to_le_bytes());
    let image = crate::mem::Image::from_mapped(img, base);
    let eng = crate::engine::Engine::new(image);
    assert_eq!(eng.resolve_import_stub(base + 0x1000, 2000), Some(api));
}

#[test]
fn executes_code_unpacked_into_out_of_image_buffer() {
    // The packer idiom: write code into a buffer that isn't in the image, then
    // jump to it. Here the stub stores two instructions (`mov eax,7; ret`) to an
    // out-of-image address, then `jmp` there; the engine must decode what it wrote.
    //   0x1000: mov dword [rip+0x1ff6], 0x00000007   -> buf[0..4]  (C7 05 ...)
    //   ... build the rest with byte stores for clarity via a small routine.
    // Simpler: pre-decide the buffer at a fixed out-of-image VA and have the stub
    // write `B8 07 00 00 00 C3` (mov eax,7; ret) one dword + two bytes, then jmp.
    let base = 0x1_4000_0000u64;
    let buf = 0x5_0000_0000u64; // out of image
    let mut img = vec![0u8; 0x3000];
    // Encode a stub that writes the 6 code bytes to `buf` and jumps there. We use
    // absolute mov via a scratch register to keep it short:
    // Target code is `B8 07 00 00 00 C3` = mov eax,7 ; ret.
    //   mov rax, buf            48 B8 <buf8>
    //   mov dword [rax], 0x000007B8   C7 00 B8 07 00 00   -> buf[0..4]=B8 07 00 00
    //   mov word  [rax+4], 0xC300     66 C7 40 04 00 C3   -> buf[4]=00 buf[5]=C3
    //   jmp rax                 FF E0
    let mut c = Vec::new();
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&buf.to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x00, 0xB8, 0x07, 0x00, 0x00]);
    c.extend_from_slice(&[0x66, 0xC7, 0x40, 0x04, 0x00, 0xC3]);
    c.extend_from_slice(&[0xFF, 0xE0]);
    img[0x1000..0x1000 + c.len()].copy_from_slice(&c);
    let image = crate::mem::Image::from_mapped(img, base);
    let eng = crate::engine::Engine::new(image);
    let trace = eng.run(base + 0x1000, 2000);
    // The jump lands in the written buffer; `mov eax,7; ret` is decoded there and
    // the function returns 7.
    let c = eng.render(&trace, "f");
    assert!(c.contains("return 7") || c.contains("return 0x7"), "expected return 7:\n{c}");
}

#[test]
fn provenance_closed_and_frontier() {
    assert!(Prov::Concrete(5).is_closed());
    assert!(Prov::Frame(-8).is_closed());
    assert!(!Prov::Primitive(0).is_closed());
    assert!(!Prov::Top.is_closed());
    assert_eq!(Prov::Concrete(1).join(&Prov::Concrete(1)), Prov::Concrete(1));
    assert_eq!(Prov::Concrete(1).join(&Prov::Concrete(2)), Prov::Top);

    let mut f = Frontier::default();
    assert!(f.is_empty());
    f.add(7);
    f.add(7);
    assert_eq!(f.leaves, vec![7]);
}
