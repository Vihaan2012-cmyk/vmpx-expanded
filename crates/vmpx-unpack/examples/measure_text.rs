use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, repack_streams, unpack_to_mapped_image};
fn main(){
    let orig=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let u=unpack_to_mapped_image(&orig,UnpackLimits::default()).unwrap();
    let (lc,lp,pb)=lzma_lclppb(u.report.packer_table.lzma_properties);
    let pe=vmpx_pe::PeImage::parse(&orig).unwrap();
    let mut tslot=0;
    for b in &u.report.blocks { if b.section_name==".text" {
        let fo=pe.rva_to_file_offset(b.source_rva).unwrap().0 as usize;
        let (_,s)=decode_lzma1(&orig[fo..],b.decompressed_size as usize,lc,lp,pb).unwrap(); tslot=s;
    }}
    println!(".text slot = {:#x} ({tslot})", tslot);
    for (lbl,patch) in [("unchanged",&[][..]),("5B jmp",&[0xE9,0,0,0,0][..]),("9B jmp+4nop",&[0xE9,0,0,0,0,0x90,0x90,0x90,0x90][..])]{
        let mut im=u.image.clone();
        if !patch.is_empty(){ im[0x1760..0x1760+patch.len()].copy_from_slice(patch); }
        let (_,r)=repack_streams(&orig,&im,Some(&[".text".to_string()])).unwrap();
        let (len,ov)= r.rewritten.iter().find(|x|x.0==".text").map(|x|(x.2,false)).or_else(||r.overflowed.iter().find(|x|x.0==".text").map(|x|(x.2,true))).unwrap_or((0,false));
        println!("{lbl:14} recompressed={:#x} overflow={ov}", len);
    }
    let ipe=vmpx_pe::PeImage::parse(&u.image).unwrap();
    for sec in &ipe.sections { if sec.characteristics & 0x2000_0000 !=0 {
        let s=sec.virtual_address.0 as usize; let e=(s+sec.mapped_span() as usize).min(u.image.len());
        let bytes=&u.image[s..e]; let mut best=0; let mut i=0;
        while i<bytes.len(){ if bytes[i]==0||bytes[i]==0xcc { let st=i; let p=bytes[i]; while i<bytes.len()&&bytes[i]==p {i+=1;} best=best.max(i-st);} else {i+=1;} }
        println!("exec {:8} span={:#x} largest_cave={:#x}", sec.name, sec.mapped_span(), best);
    }}
}
