//! Real-host passthrough for benign informational queries, gated by `VMPX_REAL_HOST`.
//!
//! When enabled, the TRUSTED harness reads the real machine read-only (environment
//! variables and `driverquery`/`tasklist`) and hands those values to the sandboxed
//! sample, so anti-emulation checks (e.g. a scan of loaded drivers for a monitor
//! tool) see a genuine, clean environment instead of fabricated stubs. The crate
//! forbids `unsafe`, so this uses safe std only (no FFI): the untrusted sample still
//! makes no real syscalls and the network stays hard-blocked, so nothing it learns
//! can leave the machine.

use std::process::Command;

/// Whether real-host passthrough is enabled (`VMPX_REAL_HOST`).
#[must_use]
pub(crate) fn enabled() -> bool {
    std::env::var_os("VMPX_REAL_HOST").is_some()
}

/// The real host computer name (`%COMPUTERNAME%`), if available.
#[must_use]
pub(crate) fn computer_name() -> Option<String> {
    std::env::var("COMPUTERNAME").ok().filter(|s| !s.is_empty())
}

/// The real host user name (`%USERNAME%`), if available.
#[must_use]
pub(crate) fn user_name() -> Option<String> {
    std::env::var("USERNAME").ok().filter(|s| !s.is_empty())
}

/// First CSV field of each line (`driverquery`/`tasklist` with `/fo csv /nh`),
/// unquoted and trimmed.
fn csv_first_column(stdout: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(stdout)
        .lines()
        .filter_map(|line| {
            let first = line.split(',').next()?.trim().trim_matches('"').trim();
            (!first.is_empty()).then(|| first.to_string())
        })
        .collect()
}

/// Real loaded kernel-driver module names (via `driverquery`), e.g. `"ntoskrnl"`.
/// Queried once and cached (the list is stable for a run). `None` off-Windows,
/// when disabled, or if the command is unavailable/empty.
#[must_use]
pub(crate) fn driver_names() -> Option<Vec<String>> {
    static CACHE: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| {
            let out = Command::new("driverquery").args(["/fo", "csv", "/nh"]).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let names = csv_first_column(&out.stdout);
            (!names.is_empty()).then_some(names)
        })
        .clone()
}
