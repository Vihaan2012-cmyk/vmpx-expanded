//! Injected-agent bootstrap.
//!
//! When the engine is attached to a target cross-process and the config needs a
//! method that can only run in the target's own address space (the VEH traps of
//! M4/5/6/7, the `CreateFileW`/`connect` hooks, the file/net sinks), the host
//! injects this crate's cdylib into the target. On load, [`DllMain`] spawns a
//! thread that re-reads the config from the handshake file the host dropped,
//! forces it in-process, and runs the whole config here — where those mechanisms
//! work. Sink output is written to the config's `log` paths, which the host
//! reads back.
//!
//! The handshake is by convention: the host writes the config text to
//! `%TEMP%/vmpx_instrument_<remote-pid>.vmpx`; the agent reads the same path
//! keyed by its own PID.

use std::path::PathBuf;

/// The config handoff path for a given target PID. Shared by the host (writer)
/// and the injected agent (reader).
#[must_use]
pub fn handshake_path(pid: u32) -> PathBuf {
    std::env::temp_dir().join(format!("vmpx_instrument_{pid}.vmpx"))
}

/// Re-attach in-process from the handshake config and run it. Loops servicing
/// polling triggers until a pump error (target teardown). Intended to run on the
/// agent's own thread, not the loader thread.
///
/// # Errors
/// [`crate::EngineError`] if the handshake config is missing or cannot attach.
pub fn run_agent() -> Result<(), crate::EngineError> {
    let pid = vmpx_instrument_rt::current_pid();
    let path = handshake_path(pid);
    let text = std::fs::read_to_string(&path)?;
    let mut cfg =
        vmpx_instrument_config::parse(&text).map_err(|e| crate::EngineError::Config(e.to_string()))?;
    // Force in-process: ignore the remote selectors the host used to find us.
    cfg.target.pid = None;
    cfg.target.process = None;
    cfg.target.window = None;

    let mut engine = crate::Engine::attach(cfg)?;
    engine.apply()?;
    loop {
        if engine.pump().is_err() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}

/// DLL entry point. On `DLL_PROCESS_ATTACH` spawn the agent thread (never do real
/// work under the loader lock) and return success immediately.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "system" fn DllMain(
    _module: *mut std::os::raw::c_void,
    reason: u32,
    _reserved: *mut std::os::raw::c_void,
) -> i32 {
    const DLL_PROCESS_ATTACH: u32 = 1;
    if reason == DLL_PROCESS_ATTACH {
        std::thread::spawn(|| {
            let _ = run_agent();
        });
    }
    1
}
