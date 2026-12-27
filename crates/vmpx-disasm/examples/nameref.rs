//! Finds code that IP-relatively references the import name/DLL-name pool --
//! i.e. VMProtect's native loader import-resolver, the descriptor consumer.
//! usage: nameref <image> <name_rva_hex>...

use std::collections::BTreeSet;

use vmpx_disasm::find_ip_relative_references_resync;
use vmpx_pe::{PeImage, Rva};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let mut targets = BTreeSet::new();
    for a in args.iter().skip(2) {
        targets.insert(Rva(u32::from_str_radix(a.trim_start_matches("0x"), 16).expect("rva")));
    }
    let rep = find_ip_relative_references_resync(&pe, &targets, &[], 200_000_000).expect("scan");
    println!(
        "candidate_decodes={} resource_limited={} references={}",
        rep.candidate_decodes, rep.resource_limited, rep.references.len()
    );
    for r in rep.references.iter().take(60) {
        println!(
            "  insn rva {:#x} ({} {}) -> name rva {:#x}",
            r.instruction_rva.0, r.mnemonic, r.flow_control, r.target_rva.0
        );
    }
}
