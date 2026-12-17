//! Native DETOUR graft into the packed demo target: prepend a stub at `main`
//! (rva 0x1760) that flips the `.rdata` byte of "TOKEN=A" to 'B', seat the stub
//! in a `.hgh` code-cave, mark `.rdata` writable, repack, and re-unpack to verify
//! the detour + stub survived. The grafted exe is written next to the input.
//!
//! usage: graft_token <packed.exe> <site_rva_hex> <stub_rva_hex> <str_va_hex>
use vmpx_pe::PeImage;
use vmpx_studio::graft::GraftMode;
use vmpx_studio::native_pipeline::{NativeGraft, graft_natives_into_packed_pe};
use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, unpack_to_mapped_image};
use vmpx_vm::classify_guard_entries;

fn set_rdata_writable(pe_bytes: &mut [u8]) -> Result<(), String> {
    let pe_off = u32::from_le_bytes(pe_bytes[0x3c..0x40].try_into().unwrap()) as usize;
    let nsec = u16::from_le_bytes(pe_bytes[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
    let opt = u16::from_le_bytes(pe_bytes[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    let sct = pe_off + 24 + opt;
    for i in 0..nsec {
        let o = sct + i * 40;
        let name = &pe_bytes[o..o + 8];
        if name.starts_with(b".rdata") {
            let co = o + 36;
            let mut ch = u32::from_le_bytes(pe_bytes[co..co + 4].try_into().unwrap());
            ch |= 0x8000_0000; // IMAGE_SCN_MEM_WRITE
            pe_bytes[co..co + 4].copy_from_slice(&ch.to_le_bytes());
            return Ok(());
        }
    }
    Err(".rdata section header not found".to_owned())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let hx = |s: &String| u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
    let site_rva = hx(&a[1]);
    let stub_rva = hx(&a[2]);
    let str_va = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let original = std::fs::read(path).expect("read");

    // Stub payload (runs before the relocated head): write 'B' over the string byte.
    //   48 B8 <imm64>      mov rax, str_va
    //   C6 00 42           mov byte [rax], 0x42 ('B')
    let mut payload = vec![0x48u8, 0xB8];
    payload.extend_from_slice(&str_va.to_le_bytes());
    payload.extend_from_slice(&[0xC6, 0x00, 0x42]);

    let guard_rvas: Vec<u32> = {
        let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
        let pe = PeImage::parse(&mapped.image).expect("mapped parse");
        classify_guard_entries(&pe).iter().map(|g| g.rva).collect()
    };
    println!("guards classified: {}", guard_rvas.len());

    // stub_rva = vmp2_rva + base_offset; pass the cave rva directly.
    let grafts = [NativeGraft { site_rva, payload: payload.clone(), mode: GraftMode::Prepend }];
    let (mut new_pe, report) =
        graft_natives_into_packed_pe(&original, &grafts, &guard_rvas, stub_rva, 0).expect("graft");
    println!(
        "neutralized {}; placed {:?}; skipped {:?}; overflow {:?}",
        report.neutralized_sites, report.placed, report.skipped, report.overflowed
    );
    assert!(report.skipped.is_empty(), "graft skipped: {:?}", report.skipped);

    set_rdata_writable(&mut new_pe).expect("mark .rdata writable");

    let out = format!("{}", path.replace(".exe", ".grafted.exe"));
    std::fs::write(&out, &new_pe).expect("write out");
    println!("wrote {out}");

    // Verify the loader's way: decode the GRAFTED file through the ORIGINAL file's
    // recovered table (fixed source RVAs + sizes) -- not by re-scanning, which the
    // runtime loader never does -- and confirm the detour + stub bytes are present.
    let orig = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack original");
    let (lc, lp, pb) = lzma_lclppb(orig.report.packer_table.lzma_properties);
    let gpe = PeImage::parse(&new_pe).expect("parse grafted");
    let mut img = vec![0u8; orig.image.len()];
    for b in &orig.report.blocks {
        let fo = gpe.rva_to_file_offset(b.source_rva).expect("src fo").0 as usize;
        let (bytes, _) =
            decode_lzma1(&new_pe[fo..], b.decompressed_size as usize, lc, lp, pb).expect("decode block");
        let d = b.destination_rva.0 as usize;
        img[d..d + bytes.len()].copy_from_slice(&bytes);
    }
    let (site, placed_stub) = *report.placed.first().unwrap();
    assert_eq!(img[site as usize], 0xE9, "detour jmp not at site");
    assert_eq!(
        &img[placed_stub as usize..placed_stub as usize + payload.len()],
        &payload[..],
        "stub payload missing"
    );
    println!("verified (loader-table decode): detour E9 at {site:#x}, stub at {placed_stub:#x}. OK");
    let s = str_va as usize - 0x140000000;
    println!("static .rdata at str (runtime flips to 'B'): {:?}", &img[s..s + 8]);
}
