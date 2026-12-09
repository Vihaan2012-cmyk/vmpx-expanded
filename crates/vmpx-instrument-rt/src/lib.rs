//! Windows runtime primitives for the instrumentation engine.
//!
//! This crate is the low-level half of the engine: process/self memory
//! read/write, page protection, allocation, a vectored-exception-handler
//! dispatcher for PAGE_GUARD / single-step / RIP-redirect traps, hardware
//! breakpoints, IAT hooking, and remote DLL injection. It uses raw Win32 FFI
//! (same style as `vmpx-nativedump`), so it opts out of the workspace-wide
//! `unsafe_code = "forbid"`.
//!
//! On non-Windows targets every entry point compiles but returns
//! [`RtError::Unsupported`]; the engine is a Windows tool.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RtError {
    #[error("runtime instrumentation is only supported on Windows")]
    Unsupported,
    #[error("{op} failed (GetLastError = {code})")]
    Os { op: &'static str, code: u32 },
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Invalid(String),
}

/// Page protection, in the engine's own terms (mapped to Win32 flags internally).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prot {
    NoAccess,
    R,
    RW,
    RX,
    RWX,
    /// Read-write plus a one-shot PAGE_GUARD.
    RwGuard,
    /// Execute-read plus a one-shot PAGE_GUARD (for code pages).
    RxGuard,
}

/// A loaded module in the target (or this) process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    pub name: String,
    pub base: u64,
    pub size: u64,
}

impl Module {
    #[must_use]
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.base + self.size
    }
}

/// Read/write/allocate against a process address space (this process or a remote
/// one). Addresses are absolute virtual addresses in that space.
pub trait MemoryAccess {
    /// Read `len` bytes at `addr`.
    ///
    /// # Errors
    /// [`RtError`] if the read fails or the platform is unsupported.
    fn read(&self, addr: u64, len: usize) -> Result<Vec<u8>, RtError>;
    /// Write `data` at `addr`, transparently dropping read-only protection for
    /// the duration of the write and restoring it after.
    ///
    /// # Errors
    /// [`RtError`] if the write fails or the platform is unsupported.
    fn write(&self, addr: u64, data: &[u8]) -> Result<(), RtError>;
    /// Change protection on `[addr, addr+len)`; returns the previous protection
    /// as a raw Win32 flag.
    ///
    /// # Errors
    /// [`RtError`] if the call fails or the platform is unsupported.
    fn protect(&self, addr: u64, len: usize, prot: Prot) -> Result<u32, RtError>;
    /// Commit `len` bytes of fresh memory with `prot`; returns its base address.
    ///
    /// # Errors
    /// [`RtError`] if the allocation fails or the platform is unsupported.
    fn alloc(&self, len: usize, prot: Prot) -> Result<u64, RtError>;

    /// Read an 8-byte little-endian pointer at `addr`, or `None` on failure.
    fn read_u64(&self, addr: u64) -> Option<u64> {
        let bytes = self.read(addr, 8).ok()?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    }
}

#[cfg(windows)]
mod ffi;

#[cfg(windows)]
pub mod iat;
#[cfg(windows)]
mod imp;
#[cfg(windows)]
pub mod veh;
#[cfg(windows)]
pub use imp::{
    RemoteProcess, SelfProcess, current_pid, find_module, find_process, find_window_pid,
    inject_dll, main_module, remote_call, self_modules,
};

#[cfg(not(windows))]
mod stub;
#[cfg(not(windows))]
pub use stub::{
    RemoteProcess, SelfProcess, current_pid, find_module, find_process, find_window_pid,
    inject_dll, main_module, remote_call, self_modules,
};

/// Map a [`Prot`] to its raw Win32 protection constant.
#[cfg(windows)]
#[must_use]
pub fn prot_to_win(p: Prot) -> u32 {
    use ffi::*;
    match p {
        Prot::NoAccess => PAGE_NOACCESS,
        Prot::R => PAGE_READONLY,
        Prot::RW => PAGE_READWRITE,
        Prot::RX => PAGE_EXECUTE_READ,
        Prot::RWX => PAGE_EXECUTE_READWRITE,
        Prot::RwGuard => PAGE_READWRITE | PAGE_GUARD,
        Prot::RxGuard => PAGE_EXECUTE_READ | PAGE_GUARD,
    }
}
