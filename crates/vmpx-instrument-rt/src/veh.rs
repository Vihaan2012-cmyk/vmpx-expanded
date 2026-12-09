//! Vectored-exception-handler dispatcher for the in-process traps.
//!
//! One installed VEH drives every PAGE_GUARD-based mechanism uniformly:
//!
//! * **memory guards** — a guarded data page; after any access the handler
//!   single-steps past the faulting instruction, re-applies the configured
//!   writes (pinning the value), and re-arms the guard.
//! * **code traps** — a guarded code page; when execution reaches a registered
//!   trap address the handler flips the zero flag, redirects RIP to shadow code,
//!   or applies writes, per the trap's action.
//!
//! The mechanism is transient (no code bytes are modified; only the saved
//! thread context and page protection change), so the target's own CRC
//! integrity checks still pass. It is in-process only — a VEH runs in the
//! faulting thread's own address space — so cross-process use goes through
//! [`crate::inject_dll`] first.
//!
//! Re-arming the guard after every single step means a guarded *code* page is
//! stepped instruction-by-instruction while execution is on it; this is correct
//! but slow on hot pages. Precise hardware breakpoints are the perf lever for a
//! future revision.
#![cfg(windows)]

use std::sync::{Mutex, OnceLock};

use crate::ffi::*;
use crate::{MemoryAccess, Prot, RtError, imp::SelfProcess};

/// What a code trap does when execution reaches its address.
#[derive(Debug, Clone)]
pub enum CodeAction {
    /// Flip the zero flag (ZF) in RFLAGS — forces a `jz`/`jnz` the other way.
    FlipZf,
    /// Set RIP to `shadow` — full-replace / trampoline redirect.
    SetRip(u64),
    /// Apply these `(address, bytes)` writes, then continue — post-exec fixups.
    ApplyWrites(Vec<(u64, Vec<u8>)>),
}

struct GuardedPage {
    page: u64,
    prot: Prot,
    /// Writes to re-apply after any access (value-pinning).
    writes: Vec<(u64, Vec<u8>)>,
}

struct CodeTrap {
    addr: u64,
    action: CodeAction,
}

#[derive(Default)]
struct Registry {
    pages: Vec<GuardedPage>,
    code: Vec<CodeTrap>,
    /// Page to re-arm on the next single-step (set when a guard fired).
    rearm: Option<u64>,
}

static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
static INSTALLED: OnceLock<usize> = OnceLock::new();

fn registry() -> &'static Mutex<Registry> {
    REGISTRY.get_or_init(|| Mutex::new(Registry::default()))
}

fn page_of(addr: u64) -> u64 {
    addr & !0xFFF
}

unsafe extern "system" fn handler(ep: *mut EXCEPTION_POINTERS) -> i32 {
    // Safety: the OS hands us valid pointers for the duration of the call.
    let (rec, ctx) = unsafe {
        let ep = &mut *ep;
        (&*ep.ExceptionRecord, &mut *ep.ContextRecord)
    };
    let code = rec.ExceptionCode;
    let Ok(mut reg) = registry().lock() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };

    if code == STATUS_GUARD_PAGE_VIOLATION {
        let fault_addr = rec.ExceptionInformation[1] as u64;
        let fault_page = page_of(fault_addr);

        // If execution reached a registered code trap, act on it now.
        let rip = ctx.Rip;
        if let Some(action) = reg.code.iter().find(|t| t.addr == rip).map(|t| t.action.clone()) {
            match action {
                CodeAction::FlipZf => ctx.EFlags ^= ZERO_FLAG,
                CodeAction::SetRip(shadow) => ctx.Rip = shadow,
                CodeAction::ApplyWrites(ref writes) => {
                    for (addr, bytes) in writes {
                        let _ = SelfProcess.write(*addr, bytes);
                    }
                }
            }
        }

        // Single-step past the faulting instruction so we can re-arm the guard
        // (PAGE_GUARD is one-shot and is cleared by this access).
        ctx.EFlags |= TRAP_FLAG;
        reg.rearm = Some(fault_page);
        return EXCEPTION_CONTINUE_EXECUTION;
    }

    if code == EXCEPTION_SINGLE_STEP {
        if let Some(page) = reg.rearm.take() {
            // Re-apply value-pinning writes for this page, then re-arm its guard.
            let mut prot = None;
            for g in reg.pages.iter().filter(|g| g.page == page) {
                prot = Some(g.prot);
                for (addr, bytes) in &g.writes {
                    let _ = SelfProcess.write(*addr, bytes);
                }
            }
            if let Some(p) = prot {
                let _ = SelfProcess.protect(page, 0x1000, p);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    EXCEPTION_CONTINUE_SEARCH
}

/// Install the dispatcher (idempotent).
///
/// # Errors
/// [`RtError::Os`] if `AddVectoredExceptionHandler` fails.
pub fn ensure_installed() -> Result<(), RtError> {
    if INSTALLED.get().is_some() {
        return Ok(());
    }
    let h = unsafe { AddVectoredExceptionHandler(1, handler) };
    if h.is_null() {
        return Err(RtError::Os {
            op: "AddVectoredExceptionHandler",
            code: unsafe { GetLastError() },
        });
    }
    let _ = INSTALLED.set(h as usize);
    Ok(())
}

/// Arm a guarded data page: after any access the handler re-applies `writes`
/// (pinning those values) and re-arms the guard. `writes` may be empty to just
/// observe/re-arm.
///
/// # Errors
/// [`RtError`] if the VEH cannot be installed or the page cannot be protected.
pub fn arm_mem_guard(page: u64, writes: Vec<(u64, Vec<u8>)>) -> Result<(), RtError> {
    ensure_installed()?;
    let page = page_of(page);
    {
        let mut reg = registry().lock().map_err(|_| RtError::Invalid("poisoned registry".into()))?;
        if let Some(existing) = reg.pages.iter_mut().find(|g| g.page == page) {
            existing.writes.extend(writes);
        } else {
            reg.pages.push(GuardedPage {
                page,
                prot: Prot::RwGuard,
                writes,
            });
        }
    }
    SelfProcess.protect(page, 0x1000, Prot::RwGuard)?;
    Ok(())
}

/// Arm a code trap at `addr` with `action`. The page containing `addr` is
/// guarded so execution reaching it is intercepted.
///
/// # Errors
/// [`RtError`] if the VEH cannot be installed or the page cannot be protected.
pub fn arm_code_trap(addr: u64, action: CodeAction) -> Result<(), RtError> {
    ensure_installed()?;
    let page = page_of(addr);
    {
        let mut reg = registry().lock().map_err(|_| RtError::Invalid("poisoned registry".into()))?;
        reg.code.push(CodeTrap { addr, action });
        if !reg.pages.iter().any(|g| g.page == page) {
            reg.pages.push(GuardedPage {
                page,
                prot: Prot::RxGuard,
                writes: Vec::new(),
            });
        }
    }
    SelfProcess.protect(page, 0x1000, Prot::RxGuard)?;
    Ok(())
}

/// Number of currently registered guarded pages and code traps.
#[must_use]
pub fn registered_counts() -> (usize, usize) {
    registry()
        .lock()
        .map(|r| (r.pages.len(), r.code.len()))
        .unwrap_or((0, 0))
}
