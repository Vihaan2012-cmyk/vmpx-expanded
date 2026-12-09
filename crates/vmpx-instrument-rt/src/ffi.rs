//! Raw Win32 declarations shared by the runtime modules. Same linkage style as
//! `vmpx-nativedump`: `#[link] unsafe extern "system"`, no external FFI crate
//! (the project is air-gapped). Windows-only; nothing here is compiled on other
//! platforms.
#![cfg(windows)]
#![allow(
    non_snake_case,
    non_camel_case_types,
    dead_code,
    clippy::upper_case_acronyms
)]

use std::os::raw::c_void;

pub type Handle = *mut c_void;
pub type Hmodule = *mut c_void;

// Access rights.
pub const PROCESS_ALL_ACCESS: u32 = 0x001F_0FFF;

// Memory protections.
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_GUARD: u32 = 0x100;

// Allocation.
pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;

// Exceptions.
pub const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
pub const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

// Module enumeration filter.
pub const LIST_MODULES_ALL: u32 = 0x03;

// Thread context flags.
pub const CONTEXT_AMD64: u32 = 0x0010_0000;
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0001;
pub const CONTEXT_DEBUG_REGISTERS: u32 = CONTEXT_AMD64 | 0x0010;
pub const CONTEXT_FULL: u32 = CONTEXT_AMD64 | 0x0001 | 0x0002 | 0x0004;

// Trap flag in RFLAGS.
pub const TRAP_FLAG: u32 = 0x100;
pub const ZERO_FLAG: u32 = 0x40;

#[repr(C)]
pub struct EXCEPTION_RECORD {
    pub ExceptionCode: u32,
    pub ExceptionFlags: u32,
    pub ExceptionRecord: *mut EXCEPTION_RECORD,
    pub ExceptionAddress: *mut c_void,
    pub NumberParameters: u32,
    pub ExceptionInformation: [usize; 15],
}

#[repr(C)]
pub struct EXCEPTION_POINTERS {
    pub ExceptionRecord: *mut EXCEPTION_RECORD,
    pub ContextRecord: *mut CONTEXT,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct M128A {
    pub Low: u64,
    pub High: i64,
}

/// x64 CONTEXT. Layout per `winnt.h`; only the integer/control registers and the
/// debug registers are used by this crate, but the whole structure must be
/// declared so field offsets are correct.
#[repr(C, align(16))]
pub struct CONTEXT {
    pub P1Home: u64,
    pub P2Home: u64,
    pub P3Home: u64,
    pub P4Home: u64,
    pub P5Home: u64,
    pub P6Home: u64,
    pub ContextFlags: u32,
    pub MxCsr: u32,
    pub SegCs: u16,
    pub SegDs: u16,
    pub SegEs: u16,
    pub SegFs: u16,
    pub SegGs: u16,
    pub SegSs: u16,
    pub EFlags: u32,
    pub Dr0: u64,
    pub Dr1: u64,
    pub Dr2: u64,
    pub Dr3: u64,
    pub Dr6: u64,
    pub Dr7: u64,
    pub Rax: u64,
    pub Rcx: u64,
    pub Rdx: u64,
    pub Rbx: u64,
    pub Rsp: u64,
    pub Rbp: u64,
    pub Rsi: u64,
    pub Rdi: u64,
    pub R8: u64,
    pub R9: u64,
    pub R10: u64,
    pub R11: u64,
    pub R12: u64,
    pub R13: u64,
    pub R14: u64,
    pub R15: u64,
    pub Rip: u64,
    pub FltSave: [u8; 512],
    pub VectorRegister: [M128A; 26],
    pub VectorControl: u64,
    pub DebugControl: u64,
    pub LastBranchToRip: u64,
    pub LastBranchFromRip: u64,
    pub LastExceptionToRip: u64,
    pub LastExceptionFromRip: u64,
}

#[repr(C)]
pub struct MODULEINFO {
    pub lpBaseOfDll: *mut c_void,
    pub SizeOfImage: u32,
    pub EntryPoint: *mut c_void,
}

pub type VectoredHandler = unsafe extern "system" fn(*mut EXCEPTION_POINTERS) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn GetLastError() -> u32;
    pub fn GetCurrentProcess() -> Handle;
    pub fn GetCurrentProcessId() -> u32;
    pub fn GetCurrentThread() -> Handle;
    pub fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
    pub fn CloseHandle(h: Handle) -> i32;
    pub fn GetModuleHandleA(name: *const u8) -> Hmodule;

    pub fn ReadProcessMemory(
        process: Handle,
        base: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
    pub fn WriteProcessMemory(
        process: Handle,
        base: *mut c_void,
        buffer: *const c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
    pub fn VirtualProtect(addr: *mut c_void, size: usize, new: u32, old: *mut u32) -> i32;
    pub fn VirtualProtectEx(
        process: Handle,
        addr: *mut c_void,
        size: usize,
        new: u32,
        old: *mut u32,
    ) -> i32;
    pub fn VirtualAlloc(addr: *mut c_void, size: usize, typ: u32, protect: u32) -> *mut c_void;
    pub fn VirtualAllocEx(
        process: Handle,
        addr: *mut c_void,
        size: usize,
        typ: u32,
        protect: u32,
    ) -> *mut c_void;

    pub fn AddVectoredExceptionHandler(first: u32, handler: VectoredHandler) -> *mut c_void;
    pub fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;

    pub fn GetThreadContext(thread: Handle, ctx: *mut CONTEXT) -> i32;
    pub fn SetThreadContext(thread: Handle, ctx: *const CONTEXT) -> i32;

    pub fn CreateRemoteThread(
        process: Handle,
        attrs: *mut c_void,
        stack: usize,
        start: *mut c_void,
        param: *mut c_void,
        flags: u32,
        thread_id: *mut u32,
    ) -> Handle;
    pub fn WaitForSingleObject(h: Handle, ms: u32) -> u32;

    pub fn K32EnumProcessModulesEx(
        process: Handle,
        modules: *mut Hmodule,
        cb: u32,
        needed: *mut u32,
        filter: u32,
    ) -> i32;
    pub fn K32GetModuleInformation(
        process: Handle,
        module: Hmodule,
        info: *mut MODULEINFO,
        cb: u32,
    ) -> i32;
    pub fn K32GetModuleBaseNameA(
        process: Handle,
        module: Hmodule,
        name: *mut u8,
        size: u32,
    ) -> u32;
}

#[link(name = "user32")]
unsafe extern "system" {
    pub fn FindWindowA(class: *const u8, window: *const u8) -> Handle;
    pub fn GetWindowThreadProcessId(hwnd: Handle, pid: *mut u32) -> u32;
}
