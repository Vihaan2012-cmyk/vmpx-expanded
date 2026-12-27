//! Fully-static import-name recovery (no VM, no runtime).
//! usage: staticimports <image>

use vmpx_disasm::recover_static_imports;
use vmpx_pe::PeImage;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let rep = recover_static_imports(&pe, &data);
    println!(
        "candidate name-strings={} decodes={} code-referenced names={}",
        rep.candidate_strings,
        rep.decodes,
        rep.imports.len()
    );
    println!("DLLs: {}", rep.dlls.join(", "));
    let apis = rep.api_names();
    println!("\ndistinct API names ({}):", apis.len());
    for n in &apis {
        println!("  {n}");
    }
}
