//! Native loader + dumper. Runs a PE natively so the protector self-unpacks /
//! decrypts in memory, then writes the mapped image (offset == RVA) to `<out>`
//! and prints `base=<hex> size_of_image=<hex>` for the caller to splice.
//!
//! Two paths, picked from the PE's `IMAGE_FILE_DLL` characteristic:
//!   * DLL / `.xpl`  -> in-process `LoadLibraryA` (the cc.dll route): DllMain runs,
//!                      then we dump our own mapped image directly.
//!   * EXE           -> `CreateProcessA` suspended, resume, wait for self-unpack,
//!                      then `ReadProcessMemory` the child's main module and dump.
//!                      EXE dump timing is best-effort (no OEP detection): it waits
//!                      `<wait_ms>` (3rd arg, default 3000) before dumping.
//!
//! DANGEROUS: this EXECUTES THE TARGET NATIVELY. It is a separate helper process
//! so untrusted code never runs inside `vmpx`, and it is invoked only behind
//! `vmpx --nativeexec` (an explicit, warned opt-in). Windows-only.
use std::ffi::CString;
use std::os::raw::c_void;

type Handle = *mut c_void;
type Hmodule = *mut c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const u8) -> Hmodule;
    fn GetLastError() -> u32;
    fn SetErrorMode(mode: u32) -> u32;
    fn CreateProcessA(
        application_name: *const u8,
        command_line: *mut u8,
        process_attributes: *mut c_void,
        thread_attributes: *mut c_void,
        inherit_handles: i32,
        creation_flags: u32,
        environment: *mut c_void,
        current_directory: *const u8,
        startup_info: *mut StartupInfoA,
        process_information: *mut ProcessInformation,
    ) -> i32;
    fn ResumeThread(thread: Handle) -> u32;
    fn Sleep(ms: u32);
    fn TerminateProcess(process: Handle, exit_code: u32) -> i32;
    fn CloseHandle(object: Handle) -> i32;
    fn ReadProcessMemory(
        process: Handle,
        base: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
    // K32* variants live in kernel32 on Vista+, so no separate psapi link.
    fn K32EnumProcessModulesEx(
        process: Handle,
        modules: *mut Hmodule,
        cb: u32,
        needed: *mut u32,
        filter: u32,
    ) -> i32;
    fn K32GetModuleInformation(
        process: Handle,
        module: Hmodule,
        info: *mut ModuleInfo,
        cb: u32,
    ) -> i32;
}

const SEM_FAILCRITICALERRORS: u32 = 0x0001;
const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;
const CREATE_SUSPENDED: u32 = 0x0000_0004;
const LIST_MODULES_ALL: u32 = 0x03;

#[repr(C)]
struct StartupInfoA {
    cb: u32,
    reserved: *mut u8,
    desktop: *mut u8,
    title: *mut u8,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: Handle,
    std_output: Handle,
    std_error: Handle,
}

#[repr(C)]
struct ProcessInformation {
    process: Handle,
    thread: Handle,
    process_id: u32,
    thread_id: u32,
}

#[repr(C)]
struct ModuleInfo {
    base_of_dll: *mut c_void,
    size_of_image: u32,
    entry_point: *mut c_void,
}

fn read_u32(base: *const u8, off: usize) -> u32 {
    // SAFETY: caller guarantees the first page of a valid mapped image at `base`.
    unsafe { core::ptr::read_unaligned(base.add(off).cast::<u32>()) }
}

/// SizeOfImage from a mapped-image pointer (PE headers in page 0). None if the
/// MZ/PE signatures are wrong.
fn size_of_image(base: *const u8) -> Option<usize> {
    if read_u32(base, 0) & 0xFFFF != 0x5A4D {
        return None; // not 'MZ'
    }
    let e_lfanew = read_u32(base, 0x3C) as usize;
    if read_u32(base, e_lfanew) != 0x0000_4550 {
        return None; // not 'PE\0\0'
    }
    let opt = e_lfanew + 4 + 20; // skip PE sig + IMAGE_FILE_HEADER
    let soi = read_u32(base, opt + 0x38) as usize; // OptionalHeader.SizeOfImage
    (soi != 0 && soi <= 0x8000_0000).then_some(soi)
}

/// Is the on-disk PE a DLL (vs an EXE)? Reads IMAGE_FILE_HEADER.Characteristics.
fn file_is_dll(path: &str) -> bool {
    let Ok(raw) = std::fs::read(path) else {
        return false;
    };
    let g32 = |o: usize| -> u32 {
        let mut b = [0u8; 4];
        if o + 4 <= raw.len() {
            b.copy_from_slice(&raw[o..o + 4]);
        }
        u32::from_le_bytes(b)
    };
    if raw.len() < 0x40 || g32(0) & 0xFFFF != 0x5A4D {
        return false;
    }
    let e_lfanew = g32(0x3C) as usize;
    let chars_off = e_lfanew + 4 + 18; // FileHeader.Characteristics (u16)
    if chars_off + 2 > raw.len() {
        return false;
    }
    let characteristics = u16::from_le_bytes([raw[chars_off], raw[chars_off + 1]]);
    characteristics & 0x2000 != 0 // IMAGE_FILE_DLL
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

/// DLL / .xpl: LoadLibraryA in-process, dump our own mapped image.
fn dump_dll(target: &str, out: &str) {
    let Ok(cstr) = CString::new(target) else {
        die("target path contains an interior NUL");
    };
    // SAFETY: `cstr` is a valid NUL-terminated path for the call's duration. This
    // maps the image, resolves imports, and runs DllMain(PROCESS_ATTACH) NATIVELY.
    let handle = unsafe { LoadLibraryA(cstr.as_ptr().cast::<u8>()) };
    if handle.is_null() {
        let err = unsafe { GetLastError() };
        die(&format!("LoadLibrary(\"{target}\") failed (GetLastError={err})"));
    }
    let base = handle.cast::<u8>();
    let soi = size_of_image(base).unwrap_or_else(|| die("bad PE headers in loaded module"));
    // SAFETY: [base, base+soi) is the committed image the loader mapped (our own AS).
    let image = unsafe { std::slice::from_raw_parts(base, soi) };
    if let Err(e) = std::fs::write(out, image) {
        die(&format!("writing dump to {out} failed: {e}"));
    }
    println!("base={:#x} size_of_image={soi:#x} out={out}", base as usize);
}

/// EXE: CreateProcess suspended, resume, wait, then dump the child's main module.
fn dump_exe(target: &str, out: &str, wait_ms: u32) {
    let Ok(app) = CString::new(target) else {
        die("target path contains an interior NUL");
    };
    let mut si: StartupInfoA = unsafe { core::mem::zeroed() };
    si.cb = core::mem::size_of::<StartupInfoA>() as u32;
    let mut pi: ProcessInformation = unsafe { core::mem::zeroed() };
    // SAFETY: valid app path, zeroed-then-sized STARTUPINFO, out-params for PI.
    let ok = unsafe {
        CreateProcessA(
            app.as_ptr().cast::<u8>(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
            CREATE_SUSPENDED,
            core::ptr::null_mut(),
            core::ptr::null(),
            &mut si,
            &mut pi,
        )
    };
    if ok == 0 {
        let err = unsafe { GetLastError() };
        die(&format!("CreateProcess(\"{target}\") failed (GetLastError={err})"));
    }
    // Resume the main thread so the process (and its unpacker) runs NATIVELY.
    unsafe { ResumeThread(pi.thread) };
    unsafe { Sleep(wait_ms) }; // best-effort: let it self-unpack (no OEP detection)

    // Main module = first handle returned. Get its base + SizeOfImage.
    let mut modules: [Hmodule; 4] = [core::ptr::null_mut(); 4];
    let mut needed: u32 = 0;
    let got = unsafe {
        K32EnumProcessModulesEx(
            pi.process,
            modules.as_mut_ptr(),
            core::mem::size_of::<[Hmodule; 4]>() as u32,
            &mut needed,
            LIST_MODULES_ALL,
        )
    };
    if got == 0 || modules[0].is_null() {
        unsafe {
            TerminateProcess(pi.process, 1);
            CloseHandle(pi.thread);
            CloseHandle(pi.process);
        }
        die("EnumProcessModules failed (child may have exited)");
    }
    let mut mi: ModuleInfo = unsafe { core::mem::zeroed() };
    let gi = unsafe {
        K32GetModuleInformation(
            pi.process,
            modules[0],
            &mut mi,
            core::mem::size_of::<ModuleInfo>() as u32,
        )
    };
    if gi == 0 || mi.size_of_image == 0 {
        unsafe {
            TerminateProcess(pi.process, 1);
            CloseHandle(pi.thread);
            CloseHandle(pi.process);
        }
        die("GetModuleInformation failed");
    }
    let soi = mi.size_of_image as usize;
    let mut buf = vec![0u8; soi];
    let mut read: usize = 0;
    let rpm = unsafe {
        ReadProcessMemory(
            pi.process,
            mi.base_of_dll,
            buf.as_mut_ptr().cast::<c_void>(),
            soi,
            &mut read,
        )
    };
    // Tear the child down before touching disk, whatever happened.
    unsafe {
        TerminateProcess(pi.process, 0);
        CloseHandle(pi.thread);
        CloseHandle(pi.process);
    }
    if rpm == 0 && read == 0 {
        let err = unsafe { GetLastError() };
        die(&format!("ReadProcessMemory failed (GetLastError={err})"));
    }
    buf.truncate(read.max(0));
    if let Err(e) = std::fs::write(out, &buf) {
        die(&format!("writing dump to {out} failed: {e}"));
    }
    println!(
        "base={:#x} size_of_image={soi:#x} read={read:#x} out={out}",
        mi.base_of_dll as usize
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: vmpx-nativedump <target> <out.bin> [wait_ms_for_exe]");
        std::process::exit(2);
    }
    let target = &args[1];
    let out = &args[2];
    let wait_ms: u32 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(3000);

    // Suppress error dialogs so a faulting target fails fast instead of blocking.
    // SAFETY: plain Win32 call, no pointers.
    unsafe {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    }

    if file_is_dll(target) {
        dump_dll(target, out);
    } else {
        dump_exe(target, out, wait_ms);
    }
}
