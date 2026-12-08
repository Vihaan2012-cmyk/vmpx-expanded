//! A global allocator that bounds the whole process's large-allocation footprint
//! so a bulk decompile can't exhaust the machine's RAM.
//!
//! A handful of pathological functions each try to allocate many GiB during
//! structuring / MBA work; with many worker threads several can run at once and
//! together they OOM the box (then any allocation aborts the process and takes the
//! whole batch with it). This allocator tracks the live total of allocations at or
//! above [`TRACK_MIN`] (the GiB-scale ones that actually drive OOM -- tiny
//! allocations are far too numerous to charge an atomic to and their aggregate is
//! small). When a new big allocation would push the tracked total past the cap it
//! PANICS with a `&'static str` payload (no heap needed) instead of allocating;
//! the per-function `catch_unwind` in the bulk decompile catches it, that one
//! function is skipped, its memory is freed, and the run continues.
//!
//! Set the cap once at startup with [`set_cap_gb`]; the default is unbounded.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Only allocations this size or larger are tracked and capped.
const TRACK_MIN: usize = 1 << 20; // 1 MiB

static LIVE_BIG: AtomicUsize = AtomicUsize::new(0);
static CAP_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX); // MAX = unbounded

/// Set the large-allocation cap, in GiB. 0 disables the cap. Call once at startup.
pub fn set_cap_gb(gb: usize) {
    CAP_BYTES.store(if gb == 0 { usize::MAX } else { gb << 30 }, Ordering::Relaxed);
}

/// Current tracked live bytes (allocations >= `TRACK_MIN`), for diagnostics.
#[must_use]
pub fn live_big_bytes() -> usize {
    LIVE_BIG.load(Ordering::Relaxed)
}

#[cold]
#[inline(never)]
fn cap_exceeded() -> ! {
    std::panic::panic_any("memory cap exceeded (pathological function skipped)")
}

/// The capping global allocator. Install with `#[global_allocator]`.
pub struct CapAlloc;

impl CapAlloc {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for CapAlloc {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for CapAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let sz = layout.size();
        if sz >= TRACK_MIN {
            let prev = LIVE_BIG.fetch_add(sz, Ordering::Relaxed);
            if prev + sz > CAP_BYTES.load(Ordering::Relaxed) {
                LIVE_BIG.fetch_sub(sz, Ordering::Relaxed);
                cap_exceeded();
            }
            let p = unsafe { System.alloc(layout) };
            if p.is_null() {
                LIVE_BIG.fetch_sub(sz, Ordering::Relaxed);
            }
            p
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let sz = layout.size();
        if sz >= TRACK_MIN {
            let prev = LIVE_BIG.fetch_add(sz, Ordering::Relaxed);
            if prev + sz > CAP_BYTES.load(Ordering::Relaxed) {
                LIVE_BIG.fetch_sub(sz, Ordering::Relaxed);
                cap_exceeded();
            }
            let p = unsafe { System.alloc_zeroed(layout) };
            if p.is_null() {
                LIVE_BIG.fetch_sub(sz, Ordering::Relaxed);
            }
            p
        } else {
            unsafe { System.alloc_zeroed(layout) }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old_t = if layout.size() >= TRACK_MIN { layout.size() } else { 0 };
        let new_t = if new_size >= TRACK_MIN { new_size } else { 0 };
        if new_t > old_t {
            let add = new_t - old_t;
            let prev = LIVE_BIG.fetch_add(add, Ordering::Relaxed);
            if prev + add > CAP_BYTES.load(Ordering::Relaxed) {
                LIVE_BIG.fetch_sub(add, Ordering::Relaxed);
                cap_exceeded();
            }
            let p = unsafe { System.realloc(ptr, layout, new_size) };
            if p.is_null() {
                LIVE_BIG.fetch_sub(add, Ordering::Relaxed);
            }
            p
        } else {
            if old_t > new_t {
                LIVE_BIG.fetch_sub(old_t - new_t, Ordering::Relaxed);
            }
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() >= TRACK_MIN {
            LIVE_BIG.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) };
    }
}
