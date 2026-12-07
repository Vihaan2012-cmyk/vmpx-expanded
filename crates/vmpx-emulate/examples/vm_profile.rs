//! VM dispatch-profile extractor.
//!
//! Recovers the dispatch profile of a handler-table virtual machine that keeps
//! its state in a context struct based at a register (commonly `rbp`): the VIP is
//! a context cell `*(ctx+VIP_OFF)` read to fetch the opcode word, the opcode is
//! transformed by one `<op> word, KEY` step (sub / xor / add) and scaled to index
//! the handler table `*(ctx+HTAB_OFF)`, and the handler is reached by `jmp <reg>`.
//! These parameters are randomized per protected function, so we recover them
//! structurally -- by following value provenance through the dispatch sequence --
//! rather than assuming any fixed layout. (This is the memory-VIP VM class that
//! the register/small-step VIP scorer in `vm_discover` does not fit.)
//!
//! usage: vm_profile <mapped.bin> <base_hex> <entry_rva_hex> [count]
use std::collections::BTreeMap;

use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic, OpKind, Register};

fn ri(r: Register) -> Option<usize> {
    r.is_gpr64().then(|| r.number()).or_else(|| r.full_register().is_gpr64().then(|| r.full_register().number()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read mapped image");
    let base = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let rva = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let count: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(160);
    let off = rva as usize;
    let va = base + rva;
    let mut dec = Decoder::with_ip(64, &data[off..], va, DecoderOptions::NONE);

    let ctx_base = Register::RBP;
    // Per-register provenance within the dispatch sequence.
    let mut alias: BTreeMap<usize, i64> = BTreeMap::new(); // reg holds (ctx + off) as an ADDRESS
    let mut field: BTreeMap<usize, i64> = BTreeMap::new(); // reg holds the VALUE *(ctx + off)
    let mut opcode_reg: Option<usize> = None; // reg holds the fetched opcode word

    let mut vip_off: Option<i64> = None;
    let mut htab_off: Option<i64> = None;
    let mut decode: Option<(&'static str, u64)> = None;
    let mut dispatch_reg: Option<Register> = None;
    let mut saw_scale = false;

    let addr_off = |b: Register, disp: u64, alias: &BTreeMap<usize, i64>| -> Option<i64> {
        if b == ctx_base { Some(disp as i64) } else { ri(b).and_then(|i| alias.get(&i).map(|o| o + disp as i64)) }
    };

    for _ in 0..count {
        if !dec.can_decode() {
            break;
        }
        let insn = dec.decode();
        let code = insn.code();
        let m = insn.mnemonic();
        let clear = |maps: (&mut BTreeMap<usize, i64>, &mut BTreeMap<usize, i64>), i: usize| {
            maps.0.remove(&i);
            maps.1.remove(&i);
        };

        // mov reg, ctx_base  -> address alias ctx+0
        if m == Mnemonic::Mov && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register {
            if let Some(di) = ri(insn.op0_register()) {
                clear((&mut alias, &mut field), di);
                if insn.op1_register() == ctx_base {
                    alias.insert(di, 0);
                }
                if opcode_reg == Some(di) {
                    opcode_reg = None;
                }
            }
            continue;
        }
        // add reg, imm  -> bump an address alias (offset arithmetic)
        if matches!(code, Code::Add_rm64_imm32 | Code::Add_rm64_imm8)
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() != OpKind::Register
        {
            if let Some(di) = ri(insn.op0_register()) {
                if let Some(o) = alias.get_mut(&di) {
                    *o += insn.immediate(1) as i64;
                    continue;
                }
            }
        }
        // mov reg, [ctx+off]  -> reg now holds the context field VALUE
        if m == Mnemonic::Mov && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Memory
            && insn.memory_index() == Register::None
        {
            if let Some(di) = ri(insn.op0_register()) {
                if let Some(o) = addr_off(insn.memory_base(), insn.memory_displacement64(), &alias) {
                    alias.remove(&di);
                    field.insert(di, o);
                } else {
                    clear((&mut alias, &mut field), di);
                }
                if opcode_reg == Some(di) {
                    opcode_reg = None;
                }
            }
            continue;
        }
        // movzx reg, word[base(+k)]  where base holds a context field VALUE (the VIP)
        //   -> that field is the VIP cell; reg now holds the opcode word.
        if matches!(code, Code::Movzx_r64_rm16 | Code::Movzx_r32_rm16 | Code::Mov_r16_rm16)
            && insn.op1_kind() == OpKind::Memory
        {
            if let Some(bi) = ri(insn.memory_base()) {
                if let Some(&o) = field.get(&bi) {
                    vip_off.get_or_insert(o);
                    if let Some(di) = ri(insn.op0_register()) {
                        opcode_reg = Some(di);
                        alias.remove(&di);
                        field.remove(&di);
                    }
                    continue;
                }
            }
        }
        // <op> opcode_reg, imm32   (sub / xor / add)  -> the opcode decode step
        if decode.is_none() && insn.op0_kind() == OpKind::Register && insn.op1_kind() != OpKind::Register {
            if let Some(di) = ri(insn.op0_register()) {
                if opcode_reg == Some(di) {
                    let op = match m {
                        Mnemonic::Sub => Some("sub"),
                        Mnemonic::Xor => Some("xor"),
                        Mnemonic::Add => Some("add"),
                        _ => None,
                    };
                    if let Some(op) = op {
                        decode = Some((op, insn.immediate(insn.op_count() - 1)));
                    }
                }
            }
        }
        // shl <opcode-derived>, N  -> opcode scaled to index the handler table
        if matches!(code, Code::Shl_rm64_imm8 | Code::Shl_rm32_imm8) {
            saw_scale = true;
        }
        // add htab_reg, <scaled opcode>  where htab_reg holds a context field VALUE
        //   -> that field is the handler table base.
        if m == Mnemonic::Add && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register
            && saw_scale
            && htab_off.is_none()
        {
            if let Some(di) = ri(insn.op0_register()) {
                if let Some(&o) = field.get(&di) {
                    htab_off = Some(o);
                }
            }
        }
        // jmp reg  -> the threaded dispatch
        if m == Mnemonic::Jmp && insn.op0_kind() == OpKind::Register {
            dispatch_reg = Some(insn.op0_register());
            break;
        }
    }

    println!("=== VM dispatch profile @ {va:#x} (rva {rva:#x}) ===");
    println!("context base      : {ctx_base:?}");
    println!("dispatch          : {}", dispatch_reg.map_or("(none)".into(), |r| format!("jmp {r:?}")));
    println!(
        "opcode decode     : {}",
        decode.map_or("(none)".into(), |(op, k)| format!("{op} word, {k:#x}"))
    );
    println!("opcode scaled     : {saw_scale}");
    println!("handler table off : {}", htab_off.map_or("(none)".into(), |o| format!("ctx+{o:#x}")));
    println!("VIP cell off      : {}", vip_off.map_or("(none)".into(), |o| format!("ctx+{o:#x}")));
    let ok = dispatch_reg.is_some() && decode.is_some() && saw_scale && vip_off.is_some() && htab_off.is_some();
    println!("profile complete  : {ok}");
}
