//! Throwaway diagnostic: linear raw disassembly from an RVA of a mapped/RVA-layout
//! image, printing enough per instruction (code, op kinds, branch target, imm,
//! memory base+disp) to read a VMProtect import-stub's real control/data flow
//! without the decompiler's `ret`-collapsing. usage: stubdisasm <image> <rva> [count]

use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind};
use vmpx_pe::{PeImage, Rva};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: stubdisasm <image> <rva_hex> [count]");
        std::process::exit(2);
    }
    let start = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).expect("rva");
    let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(48);
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let base = pe.optional.image_base.0;

    let fetch = |rva: u32| -> Option<(Vec<u8>, u64)> {
        let s = pe.sections.iter().find(|s| s.contains_mapped_rva(Rva(rva)))?;
        let off = u64::from(s.pointer_to_raw_data.0) + (u64::from(rva) - u64::from(s.virtual_address.0));
        let off = usize::try_from(off).ok()?;
        let end = (off + 16).min(data.len());
        Some((data.get(off..end)?.to_vec(), base + u64::from(rva)))
    };

    let mut rva = start;
    for _ in 0..count {
        let Some((bytes, ip)) = fetch(rva) else {
            println!("{rva:#010x}: <no file-backed bytes>");
            break;
        };
        let mut dec = Decoder::with_ip(64, &bytes, ip, DecoderOptions::NONE);
        let ins = dec.decode();
        if ins.is_invalid() {
            println!("{rva:#010x}: <invalid>");
            break;
        }
        let raw: String = bytes[..ins.len()].iter().map(|b| format!("{b:02x}")).collect();
        let mut ops = String::new();
        for i in 0..ins.op_count() {
            match ins.op_kind(i) {
                OpKind::Register => ops.push_str(&format!(" {:?}", ins.op_register(i))),
                OpKind::NearBranch64 => {
                    let t = ins.near_branch_target();
                    ops.push_str(&format!(" ->{:#x}(rva {:#x})", t, t.wrapping_sub(base)));
                }
                OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32
                | OpKind::Immediate64 | OpKind::Immediate8to32 | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => ops.push_str(&format!(" imm={:#x}", ins.immediate(i))),
                OpKind::Memory => {
                    ops.push_str(&format!(
                        " [{:?}+{:?}*{}+{:#x} seg={:?}]",
                        ins.memory_base(),
                        ins.memory_index(),
                        ins.memory_index_scale(),
                        ins.memory_displacement64(),
                        ins.segment_prefix(),
                    ));
                }
                other => ops.push_str(&format!(" {other:?}")),
            }
        }
        println!("{rva:#010x}: {raw:<24} {:?}{ops}", ins.code());
        match ins.flow_control() {
            FlowControl::Return => {
                println!("  [RET]");
                break;
            }
            FlowControl::UnconditionalBranch if ins.op0_kind() == OpKind::NearBranch64 => {
                rva = u32::try_from(ins.near_branch_target().wrapping_sub(base)).expect("rva");
                continue;
            }
            FlowControl::IndirectBranch => {
                println!("  [INDIRECT JMP -- stop]");
                break;
            }
            _ => {}
        }
        rva += u32::try_from(ins.len()).expect("len");
    }
}
