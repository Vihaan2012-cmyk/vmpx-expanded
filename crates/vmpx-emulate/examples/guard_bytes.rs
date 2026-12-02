//! Dump the LIVE bytes the 0x1435d068a integrity guard hashes (388 bytes @0x1437d53da)
//! from post-run memory (the run stops at the guard), plus the salted CRC table head,
//! and compute CRC-32 over them to compare against EMU(0x0a20819e)/EXPECT(0x0a3db48e).
//! usage: guard_bytes <exe> [max_steps]
use vmpx_emulate::{
    detonate, export_reference_from_imports, DetonateOptions, SysDllDb, DEFAULT_SYSTEM_MODULES,
};
use vmpx_pe::PeImage;

const REGION: u64 = 0x1_437d_53da;
const LEN: usize = 388;
const TABLE: u64 = 0x1_461e_be48;
const EMU: u32 = 0x0a20_819e;
const EXPECT: u32 = 0x0a3d_b48e;

fn crc32(data: &[u8], init: u32) -> u32 {
    let mut t = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        t[i as usize] = c;
    }
    let mut crc = init;
    for &b in data {
        crc = (crc >> 8) ^ t[((crc ^ b as u32) & 0xff) as usize];
    }
    crc
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let max_steps: u64 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    let pe = PeImage::parse(&bytes).unwrap();

    let mut export_reference = export_reference_from_imports(&pe);
    let db = SysDllDb::new();
    let mut mods: std::collections::BTreeSet<String> =
        DEFAULT_SYSTEM_MODULES.iter().map(|m| (*m).to_owned()).collect();
    mods.extend(export_reference.keys().cloned());
    for m in mods {
        if let Some(n) = db.exports(&m) {
            export_reference.insert(m, n);
        }
    }
    let opts = DetonateOptions { max_steps, export_reference, dump: true, ..Default::default() };
    let r = detonate(&pe, &opts).expect("detonate");
    println!("stop={:?} steps={} rip={:#x}", r.stop, r.steps, r.rip);
    let Some(dump) = r.dump.as_ref() else { println!("no dump"); return; };

    // disasm the compare block (sbb eax, 0xa3db48e; adc rbx, rax) to find hook point
    {
        use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
        let va = 0x1_4375_8400u64;
        println!("=== compare region @{va:#x} ===");
        if let Some(code) = dump.read(va, 0x120) {
            let mut dec = Decoder::with_ip(64, &code, va, DecoderOptions::NONE);
            let mut fmt = NasmFormatter::new();
            let mut s = String::new();
            while dec.can_decode() {
                let ins = dec.decode();
                s.clear(); fmt.format(&ins, &mut s);
                println!("  {:#012x}  {s}", ins.ip());
            }
        } else { println!("  (not in dump)"); }
    }

    // table head (confirm salt = table[0])
    if let Some(tb) = dump.read(TABLE, 16) {
        let t0 = u32::from_le_bytes([tb[0], tb[1], tb[2], tb[3]]);
        let t1 = u32::from_le_bytes([tb[4], tb[5], tb[6], tb[7]]);
        println!("table[0]=0x{t0:08x} (salt)  table[1]=0x{t1:08x}  stock^salt=0x{:08x}",
                 0x7707_3096u32 ^ t0);
    }

    // the pre-code hashed buffer (bail read-log: 3209 reads [0x100003e235..0x100003fd78])
    let envr = 0x1_0000_3e235u64;
    if let Some(buf) = dump.read(envr, 0x40) {
        println!("env buffer @0x{envr:x} (first 0x40):");
        for (i, ch) in buf.chunks(32).enumerate() {
            let hex: String = ch.iter().map(|b| format!("{b:02x}")).collect();
            println!("  +0x{:02x}: {hex}", i * 32);
        }
        if let Some(big) = dump.read(0x1_0000_3e000, 0x2000) {
            std::fs::write("E:/VMPX/native_dump/guard_env_region.bin", &big).ok();
            println!("wrote E:/VMPX/native_dump/guard_env_region.bin (0x2000 @0x100003e000)");
        }
    } else {
        println!("env buffer @0x{envr:x} not in dump");
    }

    match dump.read(REGION, LEN) {
        Some(code) => {
            println!("live hashed region @0x{REGION:x} ({LEN} bytes):");
            for (i, ch) in code.chunks(32).enumerate() {
                let hex: String = ch.iter().map(|b| format!("{b:02x}")).collect();
                println!("  +0x{:03x}: {hex}", i * 32);
            }
            for init in [0u32, 0xffff_ffff] {
                let c = crc32(&code, init);
                let tag = if c == EMU { " == EMU" } else if c == EXPECT { " == EXPECT" } else { "" };
                println!("CRC32(init=0x{init:08x}) = 0x{c:08x}{tag}");
            }
            std::fs::write("E:/VMPX/native_dump/guard_live_region.bin", &code).ok();
            println!("wrote E:/VMPX/native_dump/guard_live_region.bin");
        }
        None => println!("region not in dump"),
    }
    println!("EMU=0x{EMU:08x}  EXPECT=0x{EXPECT:08x}");
}
