// Map LIVE compressed ranges (what the decoder actually consumes) vs dead space,
// and report dead, CRC-read bytes per checkpoint slice.
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, unpack_to_mapped_image};
fn main(){
    let orig=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let u=unpack_to_mapped_image(&orig,UnpackLimits::default()).unwrap();
    let (lc,lp,pb)=lzma_lclppb(u.report.packer_table.lzma_properties);
    let pe=PeImage::parse(&orig).unwrap();
    let mut live=vec![false;orig.len()];
    for b in &u.report.blocks{
        let fo=pe.rva_to_file_offset(b.source_rva).unwrap().0 as usize;
        let (_,consumed)=decode_lzma1(&orig[fo..],b.decompressed_size as usize,lc,lp,pb).unwrap();
        for i in fo..(fo+consumed).min(orig.len()){ live[i]=true; }
        println!("stream {:8} file {:#x}..{:#x} (consumed {:#x})", b.section_name, fo, fo+consumed, consumed);
    }
    // trace + slices
    let o=std::fs::read("E:/VMPX/graftcheck/csum_order.bin").unwrap();
    let n=o.len()/5;
    let mut firstidx=std::collections::HashMap::new();
    for i in 0..n{ let t=o[i*5]; let off=u32::from_le_bytes([o[i*5+1],o[i*5+2],o[i*5+3],o[i*5+4]]) as usize;
        if t==1 { firstidx.entry(off).or_insert(i); } }
    let cons=[96usize,311,189190,1012103];
    let slice=|idx:usize| cons.iter().position(|&c| idx<c).unwrap_or(4);
    let mut dead_per_slice=[0usize;5];
    for off in 0..orig.len(){
        if !live[off] {
            if let Some(&idx)=firstidx.get(&off){ dead_per_slice[slice(idx)]+=1; }
        }
    }
    println!("DEAD CRC-read bytes per slice (0..3, 4=after): {:?}", dead_per_slice);
}
