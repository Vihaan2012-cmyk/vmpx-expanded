//! Call `test` on the ORIGINAL encrypted cc.dll in the sandbox, with the decrypted
//! .text recovered from the authorized native run overlaid. Proves the original
//! binary's `test` export decodes + executes (ret 0) instead of DecodeError.
//! usage: cc_calltest_orig <original-cc.dll> <native-dump> <export_rva_hex>
use iced_x86::{Decoder, DecoderOptions, Formatter, NasmFormatter};
use vmpx_emulate::{load, LoadOptions, Stop};
use vmpx_pe::PeImage;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let orig = std::fs::read(&a[1]).expect("orig cc.dll");
    let nat = std::fs::read(&a[2]).expect("native dump");
    let exp_rva = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).unwrap();
    let pe = PeImage::parse(&orig).unwrap();
    let base = pe.optional.image_base.0;
    let test_va = base + exp_rva;

    // Load the ORIGINAL (encrypted) image.
    let mut img = load(&pe, &LoadOptions::default()).expect("load");

    // Show that test is ENCRYPTED as loaded from the original file.
    let mut enc = [0u8; 16];
    let _ = img.memory.read(test_va, &mut enc);
    println!("BEFORE overlay: test@{test_va:#x} (original encrypted) bytes: {}",
             enc.iter().map(|b| format!("{b:02x}")).collect::<String>());

    // Overlay the native-decrypted .text [0x1000, 0x394db8] recovered from the
    // authorized native run.
    let (lo, hi) = (0x1000usize, 0x394db8usize);
    img.memory.poke(base + lo as u64, &nat[lo..hi]).expect("overlay .text");
    println!("overlaid {} bytes of native-decrypted .text into original image", hi - lo);

    let mut dec_bytes = [0u8; 16];
    let _ = img.memory.read(test_va, &mut dec_bytes);
    println!("AFTER overlay:  test@{test_va:#x} (decrypted) bytes: {}",
             dec_bytes.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let mut d = Decoder::with_ip(64, &dec_bytes, test_va, DecoderOptions::NONE);
    let mut fmt = NasmFormatter::new(); let mut s = String::new();
    let insn = d.decode(); fmt.format(&insn, &mut s);
    println!("disasm: {s}");

    let sentinel = img.return_sentinel();
    let mut emu = img.prepare(test_va, &[0, 0, 0, 0]).expect("prepare");
    let stop = emu.run(10_000);
    println!("--- execution of original cc.dll's test ---");
    println!("stop={stop:?} final_rip={:#x} sentinel={sentinel:#x}", emu.cpu.rip);
    let clean = matches!(stop, Stop::Reached) || emu.cpu.rip == sentinel;
    let decode_err = matches!(stop, Stop::DecodeError { .. });
    println!("executed cleanly: {clean}   DecodeError: {decode_err}");
}
