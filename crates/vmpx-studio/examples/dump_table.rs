//! Dump the VMProtect integrity-region table (12-byte entries) from the unpacked
//! image, decoding start/len with both candidate keys.
//! usage: dump_table <image> <table_rva_hex> [count]
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, unpack_to_mapped_image};

const KEY1: u32 = 0xdc08_1695;
const KEY2: u32 = 0x23f7_e96a;
const BASE: u64 = 0x1_4000_0000;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: dump_table <image> <table_rva_hex> [count]");
    let trva = u32::from_str_radix(args.next().expect("table rva").trim_start_matches("0x"), 16).unwrap();
    let count: usize = args.next().map_or(40, |s| s.parse().unwrap());
    let original = std::fs::read(&path).expect("read");
    let mapped = unpack_to_mapped_image(&original, UnpackLimits::default()).expect("unpack");
    let pe = PeImage::parse(&mapped.image).expect("parse");
    let img = &mapped.image;
    let secname = |rva: u64| -> String {
        if rva < BASE {
            return "<low>".into();
        }
        let r = (rva - BASE) as u32;
        pe.sections
            .iter()
            .find(|s| r >= s.virtual_address.0 && r < s.virtual_address.0 + s.virtual_size)
            .map_or_else(|| "<none>".into(), |s| s.name.clone())
    };
    let rd = |off: usize| -> u32 {
        u32::from_le_bytes(img[off..off + 4].try_into().unwrap())
    };
    let _ = count;
    // Enumerate entries while the K1-decoded start is a .hgh rva with a sane length.
    let mut regions: Vec<(u64, u32)> = Vec::new();
    for i in 0..4096usize {
        let o = trva as usize + i * 12;
        if o + 12 > img.len() {
            break;
        }
        let (a, b) = (rd(o), rd(o + 4));
        let s1 = (a ^ KEY1) as u64 + BASE;
        let l1 = b ^ KEY1;
        let sec = secname(s1);
        let in_code = sec == ".hgh" || sec == ".text";
        if !in_code || l1 == 0 || l1 > 0x1000 {
            println!("table ends at entry {i} (start={s1:#x} sec={sec} len={l1:#x})");
            break;
        }
        regions.push((s1, l1));
    }
    println!("valid entries: {}", regions.len());
    let in_text = regions.iter().filter(|(s, _)| secname(*s) == ".text").count();
    println!(".text regions: {in_text}");
    {
        let q = u64::from(0x1764u32) + BASE;
        println!("detour@0x1764 covered by a region? {}", regions.iter().any(|&(s, l)| q < s + u64::from(l) && s < q + 9));
    }
    let covered = |rva: u64, n: u64| -> bool {
        regions.iter().any(|&(s, l)| rva < s + u64::from(l) && s < rva + n)
    };
    // Is our stub site covered?
    let q = u64::from(0x3f300u32) + BASE;
    println!("stub@0x3f300 covered by a region? {}", covered(q, 32));

    // Report the overall .hgh region covered-extent, then find free caves (>=64B
    // zero runs) that NO region covers.
    let hgh = pe.sections.iter().find(|s| s.name == ".hgh").unwrap();
    let (hs, he) = (hgh.virtual_address.0 as usize, (hgh.virtual_address.0 + hgh.virtual_size) as usize);
    let mut run = 0usize;
    let mut found = 0;
    for i in hs..he.min(img.len()) {
        if img[i] == 0 {
            run += 1;
        } else {
            if run >= 64 {
                let cs = (i - run) as u64 + BASE;
                if !covered(cs, run as u64) {
                    println!("FREE cave rva={:#x} len={:#x} (uncovered)", (i - run) as u32, run);
                    found += 1;
                    if found >= 6 {
                        break;
                    }
                }
            }
            run = 0;
        }
    }
}
