//! Concolic handler-table probe: <img> <entry-rva-hex> <source-load-rva-hex>.
//! Enumerates the first-dispatch handler for every opcode byte by concrete
//! re-execution, for a runtime-relative dispatch the static codec cannot read.
use vmpx_pe::{PeImage, Rva};
use vmpx_vm::concolic_dispatch_table;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: concolic_probe <img> <entry-rva-hex> <source-load-rva-hex> <dispatch-rva-hex>");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    let entry = u32::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap();
    let src = u32::from_str_radix(args[3].trim_start_matches("0x"), 16).unwrap();
    let disp = u32::from_str_radix(args[4].trim_start_matches("0x"), 16).unwrap();
    match concolic_dispatch_table(&pe, Rva(entry), Rva(src), Rva(disp), 2_000_000) {
        Some(table) => {
            println!(
                "vip_address={:#x} opcode_width={} entries={} distinct_handlers={}",
                table.vip_address,
                table.opcode_width,
                table.entries.len(),
                table.distinct_handlers().len()
            );
            for va in table.distinct_handlers() {
                let count = table.entries.iter().filter(|(_, h)| *h == va).count();
                println!("  handler {:#x}  ({} opcodes)", va.0, count);
            }
            println!("first 16 opcode->handler:");
            for (op, va) in table.entries.iter().take(16) {
                println!("  {op:#04x} -> {:#x}", va.0);
            }
        }
        None => println!("no concolic table recovered"),
    }
}
