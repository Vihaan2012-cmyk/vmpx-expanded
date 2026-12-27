//! Statically recovers import names and BINDS each to its DLL via on-disk export
//! tables (static reference data; no execution). Extra DLL paths may be given to
//! cover runtimes not in System32 (e.g. msvbvm60.dll).
//! usage: bindimports <image> [extra_dll_path ...]

use std::collections::BTreeSet;

use vmpx_disasm::{bind_names, rebuild_import_table, recover_static_imports};
use vmpx_pe::PeImage;

fn exports_of(path: &str) -> Option<(String, BTreeSet<String>)> {
    let data = std::fs::read(path).ok()?;
    let pe = PeImage::parse(&data).ok()?;
    let exp = pe.report().exports?;
    let set: BTreeSet<String> = exp.symbols.iter().filter_map(|s| s.name.clone()).collect();
    let dll = std::path::Path::new(path).file_name()?.to_string_lossy().to_string();
    Some((dll, set))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let names = recover_static_imports(&pe, &data).api_names();

    let sys = "C:/Windows/System32/";
    let common = [
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll",
        "shell32.dll", "ole32.dll", "oleaut32.dll", "msvcrt.dll", "ucrtbase.dll", "ws2_32.dll",
    ];
    let mut exports_by_dll = Vec::new();
    for d in common {
        if let Some(pair) = exports_of(&format!("{sys}{d}")) {
            exports_by_dll.push(pair);
        }
    }
    for extra in args.iter().skip(2) {
        if let Some(pair) = exports_of(extra) {
            exports_by_dll.push(pair);
        }
    }
    eprintln!("reference DLLs loaded: {}", exports_by_dll.iter().map(|(d, _)| d.as_str()).collect::<Vec<_>>().join(", "));

    let bound = bind_names(&names, &exports_by_dll);
    let (mut hit, mut miss) = (0usize, Vec::new());
    for (name, dll) in &bound {
        match dll {
            Some(d) => {
                hit += 1;
                println!("{d}!{name}");
            }
            None => miss.push(name.clone()),
        }
    }
    println!("\nbound {hit}/{} ({} unbound)", names.len(), miss.len());
    if !miss.is_empty() {
        println!("unbound (statically-linked RT or DLL not provided): {}", miss.join(", "));
    }

    // Rebuilt import directory: DLL-grouped, with a fresh coherent IAT layout.
    let modules = rebuild_import_table(&bound, 0x6_0000);
    println!("\n=== rebuilt import directory ({} module(s)) ===", modules.len());
    for m in &modules {
        println!("{} ({} imports):", m.dll, m.entries.len());
        for (name, slot) in &m.entries {
            println!("    [IAT rva {slot:#x}] {name}");
        }
    }
}
