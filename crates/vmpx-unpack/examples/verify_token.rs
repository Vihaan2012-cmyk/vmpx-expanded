use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, unpack_to_mapped_image};
fn main(){
    let orig_p=std::env::args().nth(1).unwrap();
    let test_p=std::env::args().nth(2).unwrap();
    let orig=std::fs::read(&orig_p).unwrap();
    let test=std::fs::read(&test_p).unwrap();
    let o=unpack_to_mapped_image(&orig,UnpackLimits::default()).unwrap();
    let (lc,lp,pb)=lzma_lclppb(o.report.packer_table.lzma_properties);
    let tpe=PeImage::parse(&test).unwrap();
    let mut img=vec![0u8;o.image.len()];
    for b in &o.report.blocks{
        let fo=tpe.rva_to_file_offset(b.source_rva).unwrap().0 as usize;
        let (bytes,_)=decode_lzma1(&test[fo..],b.decompressed_size as usize,lc,lp,pb).unwrap();
        let d=b.destination_rva.0 as usize;
        img[d..d+bytes.len()].copy_from_slice(&bytes);
    }
    for pat in [&b"TOKEN=A"[..],&b"TOKEN=B"[..]]{
        let hit=img.windows(7).position(|w|w==pat);
        println!("{}: {:?}", String::from_utf8_lossy(pat), hit.map(|x|format!("{:#x}",x)));
    }
}
