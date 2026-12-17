//! Dump the recovered VMProtect packed-stream table for an image: the per-section
//! LZMA1 streams (source offset -> destination RVA, decompressed size) plus the
//! packer table the static unpacker reconstructs. usage: stream_recovery <image>
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};

fn main() {
    let path = std::env::args().nth(1).expect("usage: stream_recovery <image>");
    let bytes = std::fs::read(&path).expect("read image");
    let result = match unpack_to_mapped_image(&bytes, UnpackLimits::default()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("unpack failed: {e}");
            std::process::exit(1);
        }
    };
    let r = &result.report;
    println!("input_size={} output_size={} packed_sections={}", r.input_size, r.output_size, r.packed_sections);
    let pt = &r.packer_table;
    println!(
        "packer_table: kind={:?} file_offset={:#x} lzma_props={:02x?} entries={}",
        pt.kind, pt.file_offset.0, pt.lzma_properties, pt.entries.len()
    );
    println!("\n== packer entries (source_rva -> dest_rva, decompressed) ==");
    for (i, e) in pt.entries.iter().enumerate() {
        println!("  [{i:>3}] src={:#010x} dst={:#010x} dsize={:#x} ({})", e.source_rva.0, e.destination_rva.0, e.decompressed_size, e.decompressed_size);
    }
    println!("\n== placed blocks (section <- stream) ==");
    for b in &r.blocks {
        println!(
            "  #{:<2} {:<10} src={:#010x} dst={:#010x} vsize={:#x} cap={:#x} decompressed={:#x}",
            b.section_index, b.section_name, b.source_rva.0, b.destination_rva.0,
            b.section_virtual_size, b.destination_capacity, b.decompressed_size
        );
    }
    if !r.warnings.is_empty() {
        println!("\n== warnings ({}) ==", r.warnings.len());
        for w in &r.warnings { println!("  {w}"); }
    }
    println!("\nin_memory_reparsed={} disk_reparsed={}", r.in_memory_reparsed, r.disk_reparsed);
}
