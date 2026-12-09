//! Non-Windows fallback: every entry point compiles but reports
//! [`RtError::Unsupported`]. The engine is a Windows tool.
#![cfg(not(windows))]

use crate::{MemoryAccess, Module, Prot, RtError};

#[derive(Debug, Clone, Copy, Default)]
pub struct SelfProcess;

#[derive(Debug)]
pub struct RemoteProcess;

impl RemoteProcess {
    /// # Errors
    /// Always [`RtError::Unsupported`] off Windows.
    pub fn open(_pid: u32) -> Result<Self, RtError> {
        Err(RtError::Unsupported)
    }
    /// # Errors
    /// Always [`RtError::Unsupported`] off Windows.
    pub fn modules(&self) -> Result<Vec<Module>, RtError> {
        Err(RtError::Unsupported)
    }
}

macro_rules! unsupported_mem {
    ($t:ty) => {
        impl MemoryAccess for $t {
            fn read(&self, _a: u64, _l: usize) -> Result<Vec<u8>, RtError> {
                Err(RtError::Unsupported)
            }
            fn write(&self, _a: u64, _d: &[u8]) -> Result<(), RtError> {
                Err(RtError::Unsupported)
            }
            fn protect(&self, _a: u64, _l: usize, _p: Prot) -> Result<u32, RtError> {
                Err(RtError::Unsupported)
            }
            fn alloc(&self, _l: usize, _p: Prot) -> Result<u64, RtError> {
                Err(RtError::Unsupported)
            }
        }
    };
}
unsupported_mem!(SelfProcess);
unsupported_mem!(RemoteProcess);

/// # Errors
/// Always [`RtError::Unsupported`] off Windows.
pub fn self_modules() -> Result<Vec<Module>, RtError> {
    Err(RtError::Unsupported)
}

#[must_use]
pub fn find_module(_name: &str) -> Option<Module> {
    None
}

#[must_use]
pub fn main_module() -> Option<Module> {
    None
}

#[must_use]
pub fn current_pid() -> u32 {
    0
}

/// # Errors
/// Always [`RtError::Unsupported`] off Windows.
pub fn find_process(_name: &str) -> Result<u32, RtError> {
    Err(RtError::Unsupported)
}

/// # Errors
/// Always [`RtError::Unsupported`] off Windows.
pub fn find_window_pid(_title: &str) -> Result<u32, RtError> {
    Err(RtError::Unsupported)
}

/// # Errors
/// Always [`RtError::Unsupported`] off Windows.
pub fn inject_dll(_proc: &RemoteProcess, _dll: &str) -> Result<(), RtError> {
    Err(RtError::Unsupported)
}

/// # Errors
/// Always [`RtError::Unsupported`] off Windows.
pub fn remote_call(_proc: &RemoteProcess, _start: u64, _param: u64) -> Result<(), RtError> {
    Err(RtError::Unsupported)
}
