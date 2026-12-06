//! `--nativeexec` wiring: run the untrusted target NATIVELY by invoking the
//! out-of-process `vmpx-nativedump` helper, so the target's code executes in a
//! SEPARATE process and never inside `vmpx` itself. Returns the dump on disk.
//!
//! Gated behind `--nativeexec` (which arms `vmpx_vm::native_exec_enabled()` and
//! prints the risk warning in `main`). This is the only path in `vmpx` that
//! leaves the sandbox-only model, which is why it is opt-in.
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

/// Locate the sibling `vmpx-nativedump` helper next to the running `vmpx` binary
/// (they are built into the same target directory).
fn helper_path() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("resolving current_exe")?;
    let dir = exe.parent().context("vmpx binary has no parent directory")?;
    let name = if cfg!(windows) {
        "vmpx-nativedump.exe"
    } else {
        "vmpx-nativedump"
    };
    let path = dir.join(name);
    if !path.exists() {
        bail!(
            "native loader helper not found at {} -- build it with `cargo build -p vmpx-nativedump`",
            path.display()
        );
    }
    Ok(path)
}

/// Run the target natively (out of process) and write its mapped image to `out`.
/// Requires `--nativeexec` to be armed.
pub fn run_native_dump(target: &Path, out: &Path) -> Result<()> {
    if !vmpx_vm::native_exec_enabled() {
        bail!(
            "native-dump runs the target NATIVELY on the real CPU; pass --nativeexec to opt in \
             (it prints the risk warning before running anything)"
        );
    }
    if !target.exists() {
        bail!("target not found: {}", target.display());
    }
    let helper = helper_path()?;
    eprintln!(
        "[nativeexec] detonating {} natively via {} -> {}",
        target.display(),
        helper.display(),
        out.display()
    );
    let status = Command::new(&helper)
        .arg(target)
        .arg(out)
        .status()
        .with_context(|| format!("spawning native loader {}", helper.display()))?;
    if !status.success() {
        bail!(
            "native loader failed (exit {:?}); the target may have faulted, hung, or refused to load",
            status.code()
        );
    }
    let bytes = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    println!("native mapped-image dump written: {} ({bytes} bytes)", out.display());
    Ok(())
}

/// Produce the mapped analysis image by running the target NATIVELY: dumps to
/// `dump_out` and returns its bytes (offset == RVA, like the static unpacker's
/// mapped image). Requires `--nativeexec`.
pub fn native_mapped_image(target: &Path, dump_out: &Path) -> Result<Vec<u8>> {
    run_native_dump(target, dump_out)?;
    std::fs::read(dump_out)
        .with_context(|| format!("reading native dump {}", dump_out.display()))
}
