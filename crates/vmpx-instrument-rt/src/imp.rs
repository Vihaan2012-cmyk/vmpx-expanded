//! Windows implementation of the runtime primitives.
#![cfg(windows)]

use std::ffi::CString;
use std::os::raw::c_void;
use std::ptr;

use crate::ffi::*;
use crate::{MemoryAccess, Module, Prot, RtError, prot_to_win};

fn last_error(op: &'static str) -> RtError {
    RtError::Os {
        op,
        code: unsafe { GetLastError() },
    }
}

fn page_base(addr: u64) -> u64 {
    addr & !0xFFF
}

fn page_span(addr: u64, len: usize) -> usize {
    let start = page_base(addr);
    let end = addr + len as u64;
    (end - start).max(1) as usize
}

// ── In-process access ──────────────────────────────────────────────────────

/// Access this process's own address space (the engine injected into / running
/// inside the target). Reads and writes are direct pointer operations.
#[derive(Debug, Clone, Copy, Default)]
pub struct SelfProcess;

impl MemoryAccess for SelfProcess {
    fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, RtError> {
        let mut out = vec![0u8; len];
        unsafe {
            ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    fn write(&self, addr: u64, data: &[u8]) -> Result<(), RtError> {
        let span = page_span(addr, data.len());
        let base = page_base(addr) as *mut c_void;
        let mut old = 0u32;
        unsafe {
            if VirtualProtect(base, span, PAGE_READWRITE, &mut old) == 0 {
                return Err(last_error("VirtualProtect"));
            }
            ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len());
            let mut restored = 0u32;
            VirtualProtect(base, span, old, &mut restored);
        }
        Ok(())
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<u32, RtError> {
        let mut old = 0u32;
        let ok = unsafe {
            VirtualProtect(
                page_base(addr) as *mut c_void,
                page_span(addr, len),
                prot_to_win(prot),
                &mut old,
            )
        };
        if ok == 0 {
            return Err(last_error("VirtualProtect"));
        }
        Ok(old)
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<u64, RtError> {
        let p = unsafe {
            VirtualAlloc(
                ptr::null_mut(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                prot_to_win(prot),
            )
        };
        if p.is_null() {
            return Err(last_error("VirtualAlloc"));
        }
        Ok(p as u64)
    }
}

// ── Cross-process access ─────────────────────────────────────────────────────

/// Access a remote process's address space by handle.
#[derive(Debug)]
pub struct RemoteProcess {
    handle: Handle,
    pub pid: u32,
}

impl RemoteProcess {
    /// Open a process by PID with full access.
    ///
    /// # Errors
    /// [`RtError::Os`] if `OpenProcess` fails.
    pub fn open(pid: u32) -> Result<Self, RtError> {
        let handle = unsafe { OpenProcess(PROCESS_ALL_ACCESS, 0, pid) };
        if handle.is_null() {
            return Err(last_error("OpenProcess"));
        }
        Ok(RemoteProcess { handle, pid })
    }

    #[must_use]
    pub fn handle(&self) -> Handle {
        self.handle
    }

    /// Enumerate loaded modules in the remote process.
    ///
    /// # Errors
    /// [`RtError::Os`] if module enumeration fails.
    pub fn modules(&self) -> Result<Vec<Module>, RtError> {
        enum_modules(self.handle)
    }
}

impl Drop for RemoteProcess {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

impl MemoryAccess for RemoteProcess {
    fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, RtError> {
        let mut out = vec![0u8; len];
        let mut got = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                self.handle,
                addr as *const c_void,
                out.as_mut_ptr().cast(),
                len,
                &mut got,
            )
        };
        if ok == 0 {
            return Err(last_error("ReadProcessMemory"));
        }
        out.truncate(got);
        Ok(out)
    }

    fn write(&self, addr: u64, data: &[u8]) -> Result<(), RtError> {
        let span = page_span(addr, data.len());
        let mut old = 0u32;
        unsafe {
            VirtualProtectEx(
                self.handle,
                page_base(addr) as *mut c_void,
                span,
                PAGE_READWRITE,
                &mut old,
            );
            let mut put = 0usize;
            let ok = WriteProcessMemory(
                self.handle,
                addr as *mut c_void,
                data.as_ptr().cast(),
                data.len(),
                &mut put,
            );
            let mut restored = 0u32;
            VirtualProtectEx(
                self.handle,
                page_base(addr) as *mut c_void,
                span,
                old,
                &mut restored,
            );
            if ok == 0 {
                return Err(last_error("WriteProcessMemory"));
            }
        }
        Ok(())
    }

    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<u32, RtError> {
        let mut old = 0u32;
        let ok = unsafe {
            VirtualProtectEx(
                self.handle,
                page_base(addr) as *mut c_void,
                page_span(addr, len),
                prot_to_win(prot),
                &mut old,
            )
        };
        if ok == 0 {
            return Err(last_error("VirtualProtectEx"));
        }
        Ok(old)
    }

    fn alloc(&self, len: usize, prot: Prot) -> Result<u64, RtError> {
        let p = unsafe {
            VirtualAllocEx(
                self.handle,
                ptr::null_mut(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                prot_to_win(prot),
            )
        };
        if p.is_null() {
            return Err(last_error("VirtualAllocEx"));
        }
        Ok(p as u64)
    }
}

// ── Module & process discovery ───────────────────────────────────────────────

fn enum_modules(process: Handle) -> Result<Vec<Module>, RtError> {
    let mut needed = 0u32;
    unsafe {
        K32EnumProcessModulesEx(process, ptr::null_mut(), 0, &mut needed, LIST_MODULES_ALL);
    }
    let count = (needed as usize / std::mem::size_of::<Hmodule>()).max(1);
    let mut handles = vec![ptr::null_mut::<c_void>(); count];
    let ok = unsafe {
        K32EnumProcessModulesEx(
            process,
            handles.as_mut_ptr(),
            needed,
            &mut needed,
            LIST_MODULES_ALL,
        )
    };
    if ok == 0 {
        return Err(last_error("K32EnumProcessModulesEx"));
    }
    let mut out = Vec::new();
    for &h in &handles {
        if h.is_null() {
            continue;
        }
        let mut info = MODULEINFO {
            lpBaseOfDll: ptr::null_mut(),
            SizeOfImage: 0,
            EntryPoint: ptr::null_mut(),
        };
        let got = unsafe {
            K32GetModuleInformation(
                process,
                h,
                &mut info,
                std::mem::size_of::<MODULEINFO>() as u32,
            )
        };
        if got == 0 {
            continue;
        }
        let mut name_buf = [0u8; 260];
        let n = unsafe { K32GetModuleBaseNameA(process, h, name_buf.as_mut_ptr(), 260) };
        let name = String::from_utf8_lossy(&name_buf[..n as usize]).into_owned();
        out.push(Module {
            name,
            base: info.lpBaseOfDll as u64,
            size: u64::from(info.SizeOfImage),
        });
    }
    Ok(out)
}

/// Enumerate this process's own modules.
///
/// # Errors
/// [`RtError::Os`] if enumeration fails.
pub fn self_modules() -> Result<Vec<Module>, RtError> {
    enum_modules(unsafe { GetCurrentProcess() })
}

/// Find a loaded module by (case-insensitive) name in this process.
#[must_use]
pub fn find_module(name: &str) -> Option<Module> {
    let want = name.to_ascii_lowercase();
    self_modules()
        .ok()?
        .into_iter()
        .find(|m| m.name.to_ascii_lowercase() == want)
}

/// The main (executable) module of this process — the first entry module
/// enumeration returns. Used by the injected agent when the config names no
/// explicit module.
#[must_use]
pub fn main_module() -> Option<Module> {
    self_modules().ok()?.into_iter().next()
}

/// This process's own PID.
#[must_use]
pub fn current_pid() -> u32 {
    unsafe { GetCurrentProcessId() }
}

/// Find a running process by (case-insensitive) image name via a module
/// toolhelp-free scan: try each PID's main module name. Returns the first match.
///
/// # Errors
/// [`RtError::NotFound`] if no process with that name is found.
pub fn find_process(name: &str) -> Result<u32, RtError> {
    // Toolhelp snapshot keeps the dependency surface small and avoids psapi
    // process enumeration quirks.
    find_process_toolhelp(name)
}

fn find_process_toolhelp(name: &str) -> Result<u32, RtError> {
    #[repr(C)]
    struct PROCESSENTRY32 {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u8; 260],
    }
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Process32First(snap: Handle, entry: *mut PROCESSENTRY32) -> i32;
        fn Process32Next(snap: Handle, entry: *mut PROCESSENTRY32) -> i32;
    }
    let want = name.to_ascii_lowercase();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap.is_null() || snap as isize == -1 {
            return Err(last_error("CreateToolhelp32Snapshot"));
        }
        let mut entry: PROCESSENTRY32 = std::mem::zeroed();
        entry.dw_size = std::mem::size_of::<PROCESSENTRY32>() as u32;
        let mut ok = Process32First(snap, &mut entry);
        let mut found = None;
        while ok != 0 {
            let end = entry
                .sz_exe_file
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(entry.sz_exe_file.len());
            let exe = String::from_utf8_lossy(&entry.sz_exe_file[..end]).to_ascii_lowercase();
            if exe == want {
                found = Some(entry.th32_process_id);
                break;
            }
            ok = Process32Next(snap, &mut entry);
        }
        CloseHandle(snap);
        found.ok_or_else(|| RtError::NotFound(format!("no process named {name:?}")))
    }
}

/// Find the owning PID of a top-level window by its title.
///
/// # Errors
/// [`RtError::NotFound`] if no window with that title exists.
pub fn find_window_pid(title: &str) -> Result<u32, RtError> {
    let c = CString::new(title).map_err(|_| RtError::Invalid("window title has NUL".into()))?;
    let hwnd = unsafe { FindWindowA(ptr::null(), c.as_ptr().cast()) };
    if hwnd.is_null() {
        return Err(RtError::NotFound(format!("no window titled {title:?}")));
    }
    let mut pid = 0u32;
    unsafe {
        GetWindowThreadProcessId(hwnd, &mut pid);
    }
    if pid == 0 {
        return Err(RtError::NotFound(format!("window {title:?} has no PID")));
    }
    Ok(pid)
}

// ── Injection & remote call ──────────────────────────────────────────────────

/// Inject a DLL into a remote process by writing its path and spawning a thread
/// at `LoadLibraryA`. Returns once the remote load completes.
///
/// # Errors
/// [`RtError`] if any step fails.
pub fn inject_dll(proc: &RemoteProcess, dll_path: &str) -> Result<(), RtError> {
    let path = CString::new(dll_path).map_err(|_| RtError::Invalid("dll path has NUL".into()))?;
    let bytes = path.as_bytes_with_nul();
    let remote = proc.alloc(bytes.len(), Prot::RW)?;
    proc.write(remote, bytes)?;

    let kernel32 = unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr().cast()) };
    if kernel32.is_null() {
        return Err(last_error("GetModuleHandleA"));
    }
    // LoadLibraryA has the same address across processes (kernel32 is mapped at
    // the same base), so resolve it locally.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcAddress(module: Hmodule, name: *const u8) -> *mut c_void;
    }
    let load = unsafe { GetProcAddress(kernel32, c"LoadLibraryA".as_ptr().cast()) };
    if load.is_null() {
        return Err(last_error("GetProcAddress"));
    }
    remote_call(proc, load as u64, remote)
}

/// Spawn a remote thread at `start`(`param`) and wait for it to finish.
///
/// # Errors
/// [`RtError::Os`] if the thread cannot be created.
pub fn remote_call(proc: &RemoteProcess, start: u64, param: u64) -> Result<(), RtError> {
    let thread = unsafe {
        CreateRemoteThread(
            proc.handle(),
            ptr::null_mut(),
            0,
            start as *mut c_void,
            param as *mut c_void,
            0,
            ptr::null_mut(),
        )
    };
    if thread.is_null() {
        return Err(last_error("CreateRemoteThread"));
    }
    unsafe {
        WaitForSingleObject(thread, 0xFFFF_FFFF);
        CloseHandle(thread);
    }
    Ok(())
}
