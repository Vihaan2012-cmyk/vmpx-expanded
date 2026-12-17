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
    fn SuspendThread(thread: Handle) -> u32;
    fn GetThreadContext(thread: Handle, context: *mut u8) -> i32;
    fn VirtualQueryEx(
        process: Handle,
        address: *const c_void,
        buffer: *mut MemBasicInfo,
        length: usize,
    ) -> usize;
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

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: Handle,
        info_class: u32,
        info: *mut u8,
        len: u32,
        ret_len: *mut u32,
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

#[repr(C)]
struct MemBasicInfo {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;
// x64 CONTEXT offsets (ContextFlags .. Rip) for a correctly 16-aligned buffer.
const CONTEXT_SIZE: usize = 1232;
const CTX_FLAGS: usize = 0x30;
const CTX_RAX: usize = 0x78; // Rax..R15 then Rip, 8 bytes each from 0x78
const CTX_RIP: usize = 0xF8;
const CONTEXT_FULL: u32 = 0x0010_000B; // AMD64 | CONTROL | INTEGER | FLOATING_POINT

/// Write a resumable snapshot of the native process: thread CONTEXT (16 GP regs +
/// rip) and every committed, readable region, in a simple framed format the
/// `resume_native` vmpx example parses. Perm bits: 1=R 2=W 4=X.
fn snapshot_exe(target: &str, out: &str, wait_ms: u32) {
    let Ok(app) = CString::new(target) else { die("target path has NUL") };
    let mut si: StartupInfoA = unsafe { core::mem::zeroed() };
    si.cb = core::mem::size_of::<StartupInfoA>() as u32;
    let mut pi: ProcessInformation = unsafe { core::mem::zeroed() };
    let ok = unsafe {
        CreateProcessA(
            app.as_ptr().cast::<u8>(), core::ptr::null_mut(), core::ptr::null_mut(),
            core::ptr::null_mut(), 0, CREATE_SUSPENDED, core::ptr::null_mut(),
            core::ptr::null(), &mut si, &mut pi,
        )
    };
    if ok == 0 {
        die(&format!("CreateProcess failed (err={})", unsafe { GetLastError() }));
    }
    unsafe { ResumeThread(pi.thread) };
    unsafe { Sleep(wait_ms) };
    unsafe { SuspendThread(pi.thread) };

    // Thread context (16-aligned buffer).
    let mut ctx_box = vec![0u8; CONTEXT_SIZE + 16];
    let ctx = {
        let p = ctx_box.as_mut_ptr();
        let off = p.align_offset(16);
        unsafe { p.add(off) }
    };
    unsafe { core::ptr::write_unaligned(ctx.add(CTX_FLAGS).cast::<u32>(), CONTEXT_FULL) };
    if unsafe { GetThreadContext(pi.thread, ctx) } == 0 {
        unsafe { TerminateProcess(pi.process, 1) };
        die(&format!("GetThreadContext failed (err={})", unsafe { GetLastError() }));
    }
    let rd = |off: usize| -> u64 { unsafe { core::ptr::read_unaligned(ctx.add(off).cast::<u64>()) } };
    let rip = rd(CTX_RIP);
    let regs: Vec<u64> = (0..16).map(|i| rd(CTX_RAX + i * 8)).collect();

    // TEB base (= gs base) via NtQueryInformationThread(ThreadBasicInformation).
    // THREAD_BASIC_INFORMATION: ExitStatus(i32)+pad, TebBaseAddress at offset 8.
    let mut tbi = [0u8; 48];
    let mut rl = 0u32;
    let gs_base = if unsafe { NtQueryInformationThread(pi.thread, 0, tbi.as_mut_ptr(), 48, &mut rl) } == 0 {
        u64::from_le_bytes(tbi[8..16].try_into().unwrap())
    } else {
        0
    };

    // Enumerate committed regions and read them.
    let mut out_buf: Vec<u8> = Vec::new();
    out_buf.extend_from_slice(b"NSNAP002");
    out_buf.extend_from_slice(&rip.to_le_bytes());
    out_buf.extend_from_slice(&gs_base.to_le_bytes());
    for r in &regs {
        out_buf.extend_from_slice(&r.to_le_bytes());
    }
    let region_count_pos = out_buf.len();
    out_buf.extend_from_slice(&0u32.to_le_bytes()); // region count placeholder
    let mut count = 0u32;
    let mut addr: usize = 0;
    loop {
        let mut mbi: MemBasicInfo = unsafe { core::mem::zeroed() };
        let got = unsafe {
            VirtualQueryEx(pi.process, addr as *const c_void, &mut mbi, core::mem::size_of::<MemBasicInfo>())
        };
        if got == 0 {
            break;
        }
        let base = mbi.base_address as usize;
        let size = mbi.region_size;
        let next = base.wrapping_add(size);
        if next <= addr {
            break;
        }
        addr = next;
        let readable = mbi.state == MEM_COMMIT
            && mbi.protect & PAGE_NOACCESS == 0
            && mbi.protect & PAGE_GUARD == 0;
        if !readable || size == 0 || size > 0x4000_0000 {
            continue;
        }
        let mut buf = vec![0u8; size];
        let mut read: usize = 0;
        let rpm = unsafe {
            ReadProcessMemory(pi.process, base as *const c_void, buf.as_mut_ptr().cast(), size, &mut read)
        };
        if rpm == 0 || read == 0 {
            continue;
        }
        buf.truncate(read);
        let perm = {
            let p = mbi.protect & 0xff;
            // PAGE_EXECUTE*=0x10..0x80 -> X; READWRITE/WRITECOPY -> W; else R.
            let x = (p & 0xf0) != 0;
            let w = matches!(p, 0x04 | 0x08 | 0x40 | 0x80);
            1u8 | if w { 2 } else { 0 } | if x { 4 } else { 0 }
        };
        out_buf.extend_from_slice(&(base as u64).to_le_bytes());
        out_buf.extend_from_slice(&(buf.len() as u64).to_le_bytes());
        out_buf.push(perm);
        out_buf.extend_from_slice(&buf);
        count += 1;
    }
    out_buf[region_count_pos..region_count_pos + 4].copy_from_slice(&count.to_le_bytes());
    unsafe {
        TerminateProcess(pi.process, 0);
        CloseHandle(pi.thread);
        CloseHandle(pi.process);
    }
    if let Err(e) = std::fs::write(out, &out_buf) {
        die(&format!("write snapshot failed: {e}"));
    }
    println!("snapshot: rip={rip:#x} regions={count} bytes={} out={out}", out_buf.len());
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
    // 4th arg "snap" => capture a resumable CPU+memory snapshot (EXE only).
    if args.get(4).map(String::as_str) == Some("snap") {
        unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) };
        snapshot_exe(target, out, wait_ms);
        return;
    }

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
