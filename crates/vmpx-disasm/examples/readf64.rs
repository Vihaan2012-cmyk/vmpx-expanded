use std::fs;
use vmpx_pe::{PeImage, Rva};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = fs::read(&args[1]).unwrap();
    let pe = PeImage::parse(&bytes).unwrap();
    for a in &args[2..] {
        let rva = Rva(u32::from_str_radix(a.trim_start_matches("0x"), 16).unwrap());
        match pe.rva_to_file_offset(rva) {
            Ok(fo) => {
                let o = fo.0 as usize;
                if o + 8 <= bytes.len() {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&bytes[o..o + 8]);
                    let d = f64::from_le_bytes(b);
                    println!("[{:#x}] = {:<24} (hex {:016x})", rva.0, d, u64::from_le_bytes(b));
                } else { println!("[{:#x}] = <oob>", rva.0); }
            }
            Err(e) => println!("[{:#x}] = <no file offset: {e:?}>", rva.0),
        }
    }
}
