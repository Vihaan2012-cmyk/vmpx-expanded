//! Detect the source language / compiler / toolchain of a PE, to steer source
//! recovery (naming conventions, mangling scheme, runtime idioms, what a "clean
//! recompile" target looks like). Reads structural fingerprints (Rich header,
//! sections, imports, CLR directory) and marker strings in the raw bytes.
//!
//! usage: lang_detect <file.exe|dll>
use vmpx_pe::PeImage;

fn find(hay: &[u8], needle: &[u8]) -> bool {
    needle.len() <= hay.len() && hay.windows(needle.len()).any(|w| w == needle)
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: lang_detect <file>");
    let bytes = std::fs::read(&path).expect("read file");
    let pe = PeImage::parse(&bytes).expect("parse PE");

    let sections: Vec<String> = pe.sections.iter().map(|s| s.name.clone()).collect();
    let imports: Vec<String> =
        pe.report().imports.iter().map(|m| m.name.to_lowercase()).collect();
    let imp = |n: &str| imports.iter().any(|m| m.contains(n));
    let sec = |n: &str| sections.iter().any(|s| s.eq_ignore_ascii_case(n));

    // Structural fingerprints.
    // Rich header: "Rich" tag between the DOS stub and the PE header => MSVC linker.
    let rich = find(&bytes[..bytes.len().min(0x400)], b"Rich");
    // Managed / .NET markers: CLR entry import, or the metadata "BSJB" signature.
    let clr = imp("mscoree") || find(&bytes, b"_CorExeMain") || find(&bytes, b"_CorDllMain")
        || find(&bytes, b"BSJB");

    let mut lang = "unknown";
    let mut compiler = "unknown";
    let mut conf = "low";
    let mut evidence: Vec<String> = Vec::new();
    let mut hints: Vec<&str> = Vec::new();

    // --- language/runtime, most specific first ---
    if clr {
        lang = ".NET (C#/F#/VB)";
        compiler = "Roslyn / .NET";
        conf = "high";
        evidence.push("CLR data directory / mscoree import".into());
        hints.push("decompile IL, not native; use a CLR decompiler path");
    } else if find(&bytes, b".gopclntab") || find(&bytes, b"Go build ID:") || find(&bytes, b"go:buildid") || find(&bytes, b"runtime.main") {
        lang = "Go";
        compiler = "gc (Go toolchain)";
        conf = "high";
        evidence.push("Go pclntab / build-id / runtime symbols".into());
        hints.push("recover via .gopclntab (function table + names); goroutine/defer idioms");
    } else if find(&bytes, b"/rustc/") || find(&bytes, b"rust_begin_unwind") || find(&bytes, b"RUST_BACKTRACE") || find(&bytes, b"called `Option::unwrap()`") {
        lang = "Rust";
        conf = "high";
        evidence.push("rustc paths / panic machinery".into());
        compiler = if find(&bytes, b"clang LLVM") || rich { "rustc (LLVM)" } else { "rustc" };
        hints.push("Rust name mangling (_ZN..17h<hash>E / _R...); monomorphized generics; no classic RTTI");
    } else {
        // Native C/C++: distinguish toolchain.
        let gcc = find(&bytes, b"GCC: (");
        let clang = find(&bytes, b"clang version");
        let mingw = imp("msvcrt.dll") && (gcc || clang || sec(".CRT") == false && imp("msvcrt.dll") && (find(&bytes, b"mingw") || find(&bytes, b"libgcc")));
        let msvc = rich || imp("vcruntime") || imp("ucrtbase") || imp("msvcp") || imp("vcomp");
        if gcc {
            compiler = if mingw { "GCC (MinGW-w64)" } else { "GCC" };
            conf = "high";
            evidence.push("`.comment` GCC version string".into());
        } else if clang {
            compiler = "Clang/LLVM";
            conf = "high";
            evidence.push("clang version string".into());
        } else if msvc {
            compiler = "MSVC (Visual C++)";
            conf = "high";
            if rich { evidence.push("Rich header".into()); }
            if imp("vcruntime") || imp("ucrtbase") { evidence.push("vcruntime/ucrtbase import".into()); }
        }
        // C vs C++: mangled names, C++ runtime, exception tables.
        let cpp_mangle = find(&bytes, b"??_") || find(&bytes, b"@@QEAA") || find(&bytes, b"_ZN") || find(&bytes, b"_ZSt");
        let cpp_rt = imp("msvcp") || find(&bytes, b"libstdc++") || find(&bytes, b"std::") || find(&bytes, b"typeinfo");
        if cpp_mangle || cpp_rt {
            lang = "C++";
            conf = "high";
            if cpp_mangle { evidence.push("C++ name mangling".into()); }
            if cpp_rt { evidence.push("C++ runtime (STL/RTTI)".into()); }
            hints.push("demangle symbols; recover classes/vtables/RTTI; name-mangling tells arg types");
        } else if compiler != "unknown" {
            lang = "C";
            hints.push("flat functions, no mangling; signatures from calling convention + usage");
        }
    }

    println!("file        : {path}");
    println!("language    : {lang}");
    println!("compiler    : {compiler}");
    println!("confidence  : {conf}");
    println!("evidence    : {}", if evidence.is_empty() { "(weak)".into() } else { evidence.join("; ") });
    println!("imports     : {}", imports.join(", "));
    println!("sections    : {}", sections.join(" "));
    println!("src-recovery hints:");
    if hints.is_empty() {
        println!("  (no language-specific hints)");
    }
    for h in &hints {
        println!("  - {h}");
    }
}
