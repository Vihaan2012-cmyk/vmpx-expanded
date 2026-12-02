//! Recover the self-VM's TRUE opcode set from the dynamically-observed handler
//! copies. VMProtect duplicates/polymorphs handlers across the image, so the 131
//! observed handler ADDRESSES are not 131 opcodes. This decodes each handler body
//! to its dispatch terminator, extracts the core operation (the ALU/mem ops over
//! the VM-stack window, ignoring VIP/key/dispatch boilerplate), and canonicalizes
//! -- collapsing polymorphic copies into the real instruction set.
//! usage: handler_semantics <image> <opcode_db.json>
use std::collections::BTreeMap;
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use vmpx_pe::{PeImage, Rva};

// Registers that carry VM machine state (not data): VIP, rolling key, handler reg,
// VSP. Ops whose only effect is on these are dispatch boilerplate, not opcode work.
fn is_vm_machinery(r: Register) -> bool {
    matches!(r.full_register(), Register::RSI | Register::R10 | Register::RBX | Register::RBP)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let db_txt = std::fs::read_to_string(&a[2]).expect("db");
    let pe = PeImage::parse(&bytes).unwrap();

    // pull hex RVA keys out of the json without a json dep.
    let mut rvas: Vec<u64> = db_txt
        .split('"')
        .filter_map(|s| s.strip_prefix("0x").and_then(|h| u64::from_str_radix(h, 16).ok()))
        .collect();
    rvas.sort();
    rvas.dedup();

    // signature -> list of handler RVAs sharing it (the true opcode classes).
    let mut classes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut per_handler: Vec<(u64, String)> = Vec::new();

    for &rva in &rvas {
        let off = match pe.rva_to_file_offset(Rva(rva as u32)) {
            Ok(o) => o.0 as usize,
            Err(_) => continue,
        };
        let end = (off + 0x400).min(bytes.len());
        let window = &bytes[off..end];
        let mut dec = Decoder::with_ip(64, window, rva, DecoderOptions::NONE);
        let mut ins = Instruction::default();

        // collect the opcode's "work": ALU/logic/shift/mul ops and memory moves,
        // tagged by whether they touch a stack-window memory operand ([r9..], [rsp..]).
        let mut work: Vec<String> = Vec::new();
        let mut steps = 0;
        while dec.can_decode() && steps < 80 {
            dec.decode_out(&mut ins);
            steps += 1;
            let m = ins.mnemonic();
            // terminator: indirect branch / ret / push;ret dispatch.
            if matches!(m, Mnemonic::Jmp | Mnemonic::Ret | Mnemonic::Call)
                && !matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32)
            {
                break;
            }
            let touches_mem = (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Memory);
            let base = ins.memory_base();
            let stack_win = touches_mem
                && matches!(base.full_register(), Register::R9 | Register::RSP | Register::RDI);
            let core = match m {
                Mnemonic::Add | Mnemonic::Sub | Mnemonic::Xor | Mnemonic::And | Mnemonic::Or
                | Mnemonic::Mul | Mnemonic::Imul | Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
                | Mnemonic::Rol | Mnemonic::Ror | Mnemonic::Not | Mnemonic::Neg | Mnemonic::Inc
                | Mnemonic::Dec | Mnemonic::Adc | Mnemonic::Sbb | Mnemonic::Cmp | Mnemonic::Test
                | Mnemonic::Div | Mnemonic::Idiv | Mnemonic::Lea => true,
                Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Push
                | Mnemonic::Pop => stack_win, // moves only matter when they move stack data
                _ => false,
            };
            if core {
                // skip ops that only shuffle VM machinery (VIP/key/handler advance).
                let only_machinery = (0..ins.op_count()).all(|i| match ins.op_kind(i) {
                    OpKind::Register => is_vm_machinery(ins.op_register(i)),
                    _ => true,
                }) && !stack_win;
                if !only_machinery {
                    let w = if stack_win { "S" } else { "r" };
                    work.push(format!("{:?}{}", m, w));
                }
            }
        }
        // The opcode's DATA operation is only the stack-window ops; scratch-reg
        // arithmetic is VIP/key-decode mixing (mutation noise). Canonicalize on the
        // stack ops as an order-robust sorted multiset to merge polymorphic copies.
        let mut stack_ops: Vec<String> = work
            .iter()
            .filter(|w| w.ends_with('S'))
            .map(|w| w.trim_end_matches('S').to_string())
            .collect();
        stack_ops.sort();
        let sig = if stack_ops.is_empty() { "<pure-decode/nop>".to_string() } else { stack_ops.join("+") };
        classes.entry(sig.clone()).or_default().push(rva);
        per_handler.push((rva, sig));
    }

    println!("handler addresses decoded: {}", per_handler.len());
    println!("distinct semantic classes (TRUE opcodes): {}\n", classes.len());
    let mut by_size: Vec<_> = classes.iter().collect();
    by_size.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (sig, members) in &by_size {
        println!("[{:2} copies] {}", members.len(), sig);
    }
}
