//! End-to-end STATIC import emission: recover import names with no VM and no
//! runtime, bind each to its DLL via on-disk export tables, then EMIT a fresh,
//! loadable import directory into the image and write it out.
//!
//! For a fully-virtualized host (no conventional IAT the native code reads),
//! this is the honest unpacker artifact: the emitted directory makes the
//! binary's import requirement explicit and parser-/loader-valid. It does not
//! redirect call sites (the VM dispatch is unchanged); it is descriptive.
//!
//! usage: `emit_imports <image> <output> [extra_dll_path ...]`

use std::collections::BTreeSet;

use vmpx_disasm::{bind_names, rebuild_import_table, recover_static_imports};
use vmpx_pe::PeImage;
use vmpx_rebuild::{clear_security_directory, emit_bound_import_section, validate_for_loader};

fn exports_of(path: &str) -> Option<(String, BTreeSet<String>)> {
    let data = std::fs::read(path).ok()?;
    let pe = PeImage::parse(&data).ok()?;
    let exports = pe.report().exports?;
    let set: BTreeSet<String> = exports.symbols.iter().filter_map(|s| s.name.clone()).collect();
    let dll = std::path::Path::new(path).file_name()?.to_string_lossy().to_string();
    Some((dll, set))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: emit_imports <image> <output> [extra_dll_path ...]");
        std::process::exit(2);
    }
    let data = std::fs::read(&args[1]).expect("read image");
    let pe = PeImage::parse(&data).expect("parse PE");
    let names = recover_static_imports(&pe, &data).api_names();
    println!("recovered {} import name(s) statically", names.len());

    let sys = "C:/Windows/System32/";
    let common = [
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll",
        "shell32.dll", "ole32.dll", "oleaut32.dll", "msvcrt.dll", "ucrtbase.dll", "ws2_32.dll",
    ];
    let mut exports_by_dll = Vec::new();
    for dll in common {
        if let Some(pair) = exports_of(&format!("{sys}{dll}")) {
            exports_by_dll.push(pair);
        }
    }
    for extra in args.iter().skip(3) {
        if let Some(pair) = exports_of(extra) {
            exports_by_dll.push(pair);
        }
    }
    eprintln!(
        "reference DLLs loaded: {}",
        exports_by_dll.iter().map(|(d, _)| d.as_str()).collect::<Vec<_>>().join(", ")
    );

    let bound = bind_names(&names, &exports_by_dll);
    let unbound: Vec<&String> = bound.iter().filter_map(|(n, d)| d.is_none().then_some(n)).collect();
    let modules = rebuild_import_table(&bound, 0x1000);
    println!(
        "bound {}/{} name(s) across {} module(s) ({} unbound: statically-linked RT or DLL not provided)",
        names.len() - unbound.len(),
        names.len(),
        modules.len(),
        unbound.len()
    );

    // An unpacked image's Authenticode signature is already void; a stale
    // certificate-table entry only blocks appending a section. Clear it first.
    let image = match clear_security_directory(&data) {
        Ok((bytes, true)) => {
            println!("cleared stale certificate-table directory (image is now unsigned)");
            bytes
        }
        Ok((bytes, false)) => bytes,
        Err(error) => {
            eprintln!("clear security directory failed: {error}");
            std::process::exit(1);
        }
    };

    let emitted = match emit_bound_import_section(&image, &modules, *b".vmpsimp") {
        Ok(emitted) => emitted,
        Err(error) => {
            eprintln!("emit failed: {error}");
            std::process::exit(1);
        }
    };
    println!(
        "emitted .vmpsimp at {:?}: {} symbol(s) in {} module(s); import dir {:?} size {:#x}, IAT {:?} size {:#x}",
        emitted.section_rva,
        emitted.symbol_count,
        emitted.module_count,
        emitted.import_directory.rva,
        emitted.import_directory.size,
        emitted.iat_directory.rva,
        emitted.iat_directory.size,
    );

    match validate_for_loader(&emitted.bytes) {
        Ok(report) => println!(
            "loader validation passed: {} sections, {} import symbol(s), {} module(s)",
            report.sections, report.import_symbols, report.import_modules
        ),
        Err(error) => println!("LOADER VALIDATION FAILED: {error}"),
    }

    // Independent reparse: list what the emitted directory actually carries.
    let out = PeImage::parse(&emitted.bytes).expect("reparse emitted image");
    for module in &out.report().imports {
        println!("  {} ({} imports)", module.name, module.entries.len());
    }

    std::fs::write(&args[2], &emitted.bytes).expect("write output");
    println!("wrote {} ({} bytes)", args[2], emitted.bytes.len());
}
