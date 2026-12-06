//! Inspect a post-DllMain snapshot: read the LIVE PE export directory from guest
//! memory to find where an export currently points (Themida may redirect it to a
//! VM stub), and report the bytes + page permission there vs the static RVA.
//! usage: cc_inspect <module.snap> <image_base_hex> [static_export_rva_hex]
use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
use vmpx_emulate::{snapshot, Memory, Perm};

fn u32_at(m: &Memory, va: u64) -> u64 {
    m.read_uint(va, 4).unwrap_or(0)
}

fn perm_str(m: &Memory, va: u64) -> String {
    match m.perm_at(va) {
        None => "UNMAPPED".into(),
        Some(p) => {
            let mut s = String::new();
            for (bit, c) in [(Perm::R, 'R'), (Perm::W, 'W'), (Perm::X, 'X')] {
                s.push(if p.contains(bit) { c } else { '-' });
            }
            s
        }
    }
}

fn disasm(m: &Memory, va: u64, n: usize) {
    let mut buf = vec![0u8; n];
    if m.read(va, &mut buf).is_err() {
        // read as much as is mapped, byte by byte
        for (i, b) in buf.iter_mut().enumerate() {
            *b = m.read_uint(va + i as u64, 1).unwrap_or(0) as u8;
        }
    }
    print!("  bytes:");
    for b in &buf[..16.min(buf.len())] {
        print!(" {b:02X}");
    }
    println!();
    let mut dec = Decoder::with_ip(64, &buf, va, DecoderOptions::NONE);
    let mut fmt = NasmFormatter::new();
    let mut s = String::new();
    for _ in 0..12 {
        if !dec.can_decode() {
            break;
        }
        let i = dec.decode();
        s.clear();
        fmt.format(&i, &mut s);
        println!("    {:#012x}  {s}", i.ip());
        if i.is_invalid() {
            break;
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let snap = &a[1];
    let base = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let static_rva =
        a.get(3).map(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap());

    let (_cpu, mem) = snapshot::load(std::path::Path::new(snap)).expect("load snapshot");

    // PE headers from guest memory.
    let e_lfanew = u32_at(&mem, base + 0x3C);
    let nt = base + e_lfanew;
    let pe_sig = u32_at(&mem, nt);
    println!("image_base={base:#x} e_lfanew={e_lfanew:#x} PE_sig={pe_sig:#x} (expect 0x4550)");
    // OptionalHeader64 at nt+0x18; DataDirectory at +112; [0] = export table.
    let opt = nt + 0x18;
    let exp_dir_rva = u32_at(&mem, opt + 112);
    let exp_dir_size = u32_at(&mem, opt + 116);
    println!("export dir: rva={exp_dir_rva:#x} size={exp_dir_size:#x} perm[{}]", perm_str(&mem, base + exp_dir_rva));
    if exp_dir_rva == 0 {
        println!("(no export directory in live image)");
        return;
    }
    let ed = base + exp_dir_rva;
    let ord_base = u32_at(&mem, ed + 0x10);
    let n_funcs = u32_at(&mem, ed + 0x14);
    let n_names = u32_at(&mem, ed + 0x18);
    let aof = u32_at(&mem, ed + 0x1C); // AddressOfFunctions
    let aon = u32_at(&mem, ed + 0x20); // AddressOfNames
    let aono = u32_at(&mem, ed + 0x24); // AddressOfNameOrdinals
    println!("  ordinal_base={ord_base} n_funcs={n_funcs} n_names={n_names} AoF={aof:#x} AoN={aon:#x} AoNO={aono:#x}");

    // Enumerate named exports and their current function RVA.
    for i in 0..n_names.min(16) {
        let name_rva = u32_at(&mem, base + aon + i * 4);
        let mut name = String::new();
        for k in 0..64 {
            let c = mem.read_uint(base + name_rva + k, 1).unwrap_or(0) as u8;
            if c == 0 {
                break;
            }
            name.push(c as char);
        }
        let ord_idx = mem.read_uint(base + aono + u64::from(i) * 2, 2).unwrap_or(0);
        let fn_rva = u32_at(&mem, base + aof + ord_idx * 4);
        let fn_va = base + fn_rva;
        println!("\nexport[{i}] name={name:?} ordinal={} fn_rva={fn_rva:#x} va={fn_va:#x} perm[{}]", ord_idx + u64::from(ord_base), perm_str(&mem, fn_va));
        disasm(&mem, fn_va, 48);
    }

    if let Some(rva) = static_rva {
        let va = base + rva;
        let count: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(12);
        println!("\n=== disasm at rva {rva:#x} (va {va:#x}) perm[{}] ===", perm_str(&mem, va));
        let mut buf = vec![0u8; count * 16 + 16];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = mem.read_uint(va + i as u64, 1).unwrap_or(0) as u8;
        }
        let mut dec = Decoder::with_ip(64, &buf, va, DecoderOptions::NONE);
        let mut fmt = NasmFormatter::new();
        let mut s = String::new();
        for _ in 0..count {
            if !dec.can_decode() {
                break;
            }
            let i = dec.decode();
            s.clear();
            fmt.format(&i, &mut s);
            println!("    {:#012x}  {s}", i.ip());
        }
    }
}
