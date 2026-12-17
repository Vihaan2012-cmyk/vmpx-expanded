use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, unpack_to_mapped_image};
fn main(){
    let orig=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let test=std::fs::read(std::env::args().nth(2).unwrap()).unwrap();
    let site: usize = usize::from_str_radix(std::env::args().nth(3).unwrap().trim_start_matches("0x"),16).unwrap();
    let o=unpack_to_mapped_image(&orig,UnpackLimits::default()).unwrap();
    let (lc,lp,pb)=lzma_lclppb(o.report.packer_table.lzma_properties);
    let tpe=PeImage::parse(&test).unwrap();
    let mut img=vec![0u8;o.image.len()];
    for b in &o.report.blocks{
        let fo=tpe.rva_to_file_offset(b.source_rva).unwrap().0 as usize;
        let (by,_)=decode_lzma1(&test[fo..],b.decompressed_size as usize,lc,lp,pb).unwrap();
        let d=b.destination_rva.0 as usize; img[d..d+by.len()].copy_from_slice(&by);
    }
    println!("byte at {site:#x} = {:#04x} (detour jmp = 0xe9)", img[site]);
    println!("bytes: {:02x?}", &img[site..site+8]);
}
