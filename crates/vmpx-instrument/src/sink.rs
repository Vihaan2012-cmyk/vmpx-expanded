//! File & network observability sinks.
//!
//! A *sink* records what the target does without changing it: every file it
//! opens (file sink) and every endpoint it dials (net sink). The in-process
//! hooks ([`crate::data`], [`crate::net`]) feed events here; this module owns the
//! pure record formatting (tested) and a process-global drain that appends to an
//! optional log file and keeps a capped in-memory ring the engine reports.
//!
//! The log file is the cross-process channel: when the engine injects its agent
//! into a remote target, the agent's hooks run in the target's address space and
//! write to the shared `log` path, which the host reads back.

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// One observed file open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEvent {
    pub path: String,
    /// Win32 `dwDesiredAccess` (0 if unknown / ANSI path).
    pub access: u32,
    /// Replacement path if a redirect rule fired, else `None`.
    pub redirected: Option<String>,
}

/// One observed outbound connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetEvent {
    pub endpoint: String,
    /// `connect`, `blocked`, or `redirected`.
    pub action: &'static str,
    /// Rewritten endpoint if a redirect fired, else `None`.
    pub redirected: Option<String>,
}

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;

fn access_str(access: u32) -> &'static str {
    match (access & GENERIC_READ != 0, access & GENERIC_WRITE != 0) {
        (true, true) => "rw",
        (true, false) => "r",
        (false, true) => "w",
        (false, false) => "-",
    }
}

/// Format a file event as a single log line.
#[must_use]
pub fn format_file_line(ev: &FileEvent) -> String {
    match &ev.redirected {
        Some(to) => format!("file open [{}] {} -> {}", access_str(ev.access), ev.path, to),
        None => format!("file open [{}] {}", access_str(ev.access), ev.path),
    }
}

/// Format a net event as a single log line.
#[must_use]
pub fn format_net_line(ev: &NetEvent) -> String {
    match &ev.redirected {
        Some(to) => format!("net {} {} -> {}", ev.action, ev.endpoint, to),
        None => format!("net {} {}", ev.action, ev.endpoint),
    }
}

/// Does `subject` pass the configured substring `filter` (case-insensitive)? A
/// `None` filter passes everything.
#[must_use]
pub fn passes_filter(filter: Option<&str>, subject: &str) -> bool {
    match filter {
        None => true,
        Some(f) => subject.to_ascii_lowercase().contains(&f.to_ascii_lowercase()),
    }
}

const RING_CAP: usize = 4096;

struct Drain {
    log: Option<String>,
    filter: Option<String>,
    ring: Vec<String>,
}

impl Drain {
    fn record(&mut self, subject: &str, line: String) {
        if !passes_filter(self.filter.as_deref(), subject) {
            return;
        }
        if let Some(path) = &self.log
            && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path)
        {
            let _ = writeln!(f, "{line}");
        }
        if self.ring.len() >= RING_CAP {
            self.ring.remove(0);
        }
        self.ring.push(line);
    }
}

static FILE_DRAIN: OnceLock<Mutex<Drain>> = OnceLock::new();
static NET_DRAIN: OnceLock<Mutex<Drain>> = OnceLock::new();

/// Enable the file sink with an optional `log` path and substring `filter`.
pub fn init_file_sink(log: Option<String>, filter: Option<String>) {
    let _ = FILE_DRAIN.set(Mutex::new(Drain { log, filter, ring: Vec::new() }));
}

/// Enable the net sink with an optional `log` path and substring `filter`.
pub fn init_net_sink(log: Option<String>, filter: Option<String>) {
    let _ = NET_DRAIN.set(Mutex::new(Drain { log, filter, ring: Vec::new() }));
}

/// True if the file sink is enabled.
#[must_use]
pub fn file_sink_enabled() -> bool {
    FILE_DRAIN.get().is_some()
}

/// True if the net sink is enabled.
#[must_use]
pub fn net_sink_enabled() -> bool {
    NET_DRAIN.get().is_some()
}

/// Record a file event (no-op if the file sink is disabled).
pub fn record_file(ev: &FileEvent) {
    if let Some(d) = FILE_DRAIN.get()
        && let Ok(mut d) = d.lock()
    {
        let subj = ev.path.clone();
        d.record(&subj, format_file_line(ev));
    }
}

/// Record a net event (no-op if the net sink is disabled).
pub fn record_net(ev: &NetEvent) {
    if let Some(d) = NET_DRAIN.get()
        && let Ok(mut d) = d.lock()
    {
        let subj = ev.endpoint.clone();
        d.record(&subj, format_net_line(ev));
    }
}

/// Snapshot the in-memory file-sink ring.
#[must_use]
pub fn file_lines() -> Vec<String> {
    FILE_DRAIN
        .get()
        .and_then(|d| d.lock().ok())
        .map(|d| d.ring.clone())
        .unwrap_or_default()
}

/// Snapshot the in-memory net-sink ring.
#[must_use]
pub fn net_lines() -> Vec<String> {
    NET_DRAIN
        .get()
        .and_then(|d| d.lock().ok())
        .map(|d| d.ring.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_line_formats_access_and_redirect() {
        let ev = FileEvent { path: "C:/game/license.dat".into(), access: GENERIC_READ, redirected: None };
        assert_eq!(format_file_line(&ev), "file open [r] C:/game/license.dat");
        let ev2 = FileEvent {
            path: "C:/game/a.enc".into(),
            access: GENERIC_READ | GENERIC_WRITE,
            redirected: Some("mods/a.dec".into()),
        };
        assert_eq!(format_file_line(&ev2), "file open [rw] C:/game/a.enc -> mods/a.dec");
    }

    #[test]
    fn net_line_formats_action() {
        let ev = NetEvent { endpoint: "13.37.0.1:443".into(), action: "connect", redirected: None };
        assert_eq!(format_net_line(&ev), "net connect 13.37.0.1:443");
        let ev2 = NetEvent {
            endpoint: "license.vendor.com:443".into(),
            action: "redirected",
            redirected: Some("127.0.0.1:8443".into()),
        };
        assert_eq!(format_net_line(&ev2), "net redirected license.vendor.com:443 -> 127.0.0.1:8443");
    }

    #[test]
    fn filter_is_case_insensitive_substring() {
        assert!(passes_filter(None, "anything"));
        assert!(passes_filter(Some("LICENSE"), "c:/game/license.dat"));
        assert!(!passes_filter(Some("license"), "c:/game/texture.dds"));
    }
}
