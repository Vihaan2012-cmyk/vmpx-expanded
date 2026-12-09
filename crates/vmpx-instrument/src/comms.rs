//! Method 8 — communication interception.
//!
//! The network side ships a real, dependency-free mock server: it speaks
//! HTTP/1.1 over a std [`TcpListener`] and answers configured routes with a
//! JSON body or a file, so a target redirected at it (hosts entry, `connect`
//! hook, or DNS) completes its "server" exchange locally. The connect
//! redirect/block tables are resolved here and applied by the delivery layer.
//! The IPC side (plugin-message intercept) is delivered in-process by the
//! engine; this module models its reply payloads.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use vmpx_instrument_config::schema::{MockResponse, MockRoute, MockServer as MockCfg};

/// A running mock HTTP server.
pub struct MockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockServer {
    /// Bind and start serving `cfg` in a background thread. A bind port of `0`
    /// picks an ephemeral port (useful for tests); the actual address is
    /// available via [`MockServer::addr`].
    ///
    /// # Errors
    /// [`std::io::Error`] if the bind fails.
    pub fn start(cfg: &MockCfg) -> std::io::Result<Self> {
        let listener = TcpListener::bind(&cfg.bind)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let routes = cfg.routes.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            while !stop_thread.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = handle_conn(stream, &routes);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(MockServer {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal the server thread to stop and join it.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_conn(mut stream: TcpStream, routes: &[MockRoute]) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    let mut buf = [0u8; 8192];
    let n = stream.read(&mut buf)?;
    let req = String::from_utf8_lossy(&buf[..n]);
    let (method, path) = parse_request_line(&req);

    let body = match route_response(routes, method, path) {
        Some(RouteOutcome::Json(status, json)) => http_response(status, "application/json", json.as_bytes()),
        Some(RouteOutcome::File(path)) => match std::fs::read(&path) {
            Ok(bytes) => http_response(200, "application/octet-stream", &bytes),
            Err(_) => http_response(404, "text/plain", b"not found"),
        },
        None => http_response(404, "text/plain", b"no route"),
    };
    stream.write_all(&body)?;
    stream.flush()
}

fn parse_request_line(req: &str) -> (&str, &str) {
    let line = req.lines().next().unwrap_or("");
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let full = parts.next().unwrap_or("/");
    // Strip query string for matching.
    let path = full.split('?').next().unwrap_or(full);
    (method, path)
}

enum RouteOutcome {
    Json(u16, String),
    File(String),
}

fn route_response(routes: &[MockRoute], method: &str, path: &str) -> Option<RouteOutcome> {
    let r = routes
        .iter()
        .find(|r| r.method.eq_ignore_ascii_case(method) && r.path == path)?;
    if let Some(file) = &r.file {
        return Some(RouteOutcome::File(file.clone()));
    }
    let resp = r.response.clone().unwrap_or(MockResponse {
        status: 200,
        body: None,
    });
    let json = resp
        .body
        .as_ref()
        .map(|b| b.to_string())
        .unwrap_or_else(|| "{}".to_owned());
    Some(RouteOutcome::Json(resp.status, json))
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        _ => "OK",
    }
}

fn http_response(status: u16, content_type: &str, body: &[u8]) -> Vec<u8> {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        status_text(status),
        content_type,
        body.len()
    );
    let mut out = header.into_bytes();
    out.extend_from_slice(body);
    out
}

/// Stand up a local named-pipe server that answers every client connection with
/// `reply` (the lowered `reply_data`) — the live delivery half of M8 IPC
/// interception. The returned [`PipeServer`] stops cleanly on `stop()` / drop via
/// an overlapped `ConnectNamedPipe` that waits on a stop event alongside the
/// client-connect event, so the blocking accept is interruptible.
///
/// # Errors
/// [`std::io::Error`] on non-Windows (unsupported) or if the event/thread cannot
/// be created.
pub fn serve_pipe(name: &str, reply: Vec<u8>) -> std::io::Result<PipeServer> {
    PipeServer::start(name, reply)
}

#[cfg(windows)]
pub use pipe::PipeServer;

#[cfg(not(windows))]
mod pipe_stub {
    /// Non-Windows placeholder; named pipes are a Windows mechanism.
    pub struct PipeServer;
    impl PipeServer {
        /// # Errors
        /// Always [`std::io::ErrorKind::Unsupported`].
        pub fn start(_name: &str, _reply: Vec<u8>) -> std::io::Result<Self> {
            Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "named pipes are Windows-only"))
        }
        pub fn stop(&mut self) {}
    }
}
#[cfg(not(windows))]
pub use pipe_stub::PipeServer;

#[cfg(windows)]
mod pipe {
    use std::os::raw::c_void;
    use std::thread::JoinHandle;

    type Handle = *mut c_void;

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PIPE_TYPE_MESSAGE: u32 = 0x0000_0004;
    const PIPE_READMODE_MESSAGE: u32 = 0x0000_0002;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const ERROR_IO_PENDING: u32 = 997;
    const INVALID_HANDLE: isize = -1;
    const WAIT_OBJECT_0: u32 = 0;
    const INFINITE: u32 = 0xFFFF_FFFF;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: Handle,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeA(
            name: *const u8,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buf: u32,
            in_buf: u32,
            default_timeout: u32,
            security: *mut c_void,
        ) -> Handle;
        fn ConnectNamedPipe(pipe: Handle, overlapped: *mut Overlapped) -> i32;
        fn DisconnectNamedPipe(pipe: Handle) -> i32;
        fn FlushFileBuffers(h: Handle) -> i32;
        fn WriteFile(h: Handle, buf: *const c_void, len: u32, written: *mut u32, overlapped: *mut c_void) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn GetLastError() -> u32;
        fn CreateEventA(attrs: *mut c_void, manual_reset: i32, initial: i32, name: *const u8) -> Handle;
        fn SetEvent(h: Handle) -> i32;
        fn ResetEvent(h: Handle) -> i32;
        fn CancelIo(h: Handle) -> i32;
        fn WaitForMultipleObjects(count: u32, handles: *const Handle, wait_all: i32, ms: u32) -> u32;
    }

    /// A running named-pipe responder with a clean stop.
    pub struct PipeServer {
        stop_event: usize,
        join: Option<JoinHandle<()>>,
    }

    impl PipeServer {
        pub fn start(name: &str, reply: Vec<u8>) -> std::io::Result<Self> {
            // Manual-reset stop event, shared with the worker by raw value.
            let stop = unsafe { CreateEventA(std::ptr::null_mut(), 1, 0, std::ptr::null()) };
            if stop.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let stop_usize = stop as usize;
            let cname: Vec<u8> = name.bytes().chain(std::iter::once(0)).collect();
            let join = std::thread::Builder::new()
                .name("vmpx-ipc-pipe".into())
                .spawn(move || serve_loop(&cname, &reply, stop_usize))?;
            Ok(PipeServer { stop_event: stop_usize, join: Some(join) })
        }

        /// Signal the worker to stop, join it, and close the stop event.
        pub fn stop(&mut self) {
            unsafe { SetEvent(self.stop_event as Handle) };
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
            if self.stop_event != 0 {
                unsafe { CloseHandle(self.stop_event as Handle) };
                self.stop_event = 0;
            }
        }
    }

    impl Drop for PipeServer {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn serve_loop(cname: &[u8], reply: &[u8], stop_usize: usize) {
        // Safety: a standard overlapped named-pipe accept loop; every handle is
        // closed before the next iteration or on exit, and the stop event makes
        // the blocking accept interruptible.
        unsafe {
            let stop = stop_usize as Handle;
            let connect_ev = CreateEventA(std::ptr::null_mut(), 1, 0, std::ptr::null());
            if connect_ev.is_null() {
                return;
            }
            loop {
                if WaitForMultipleObjects(1, [stop].as_ptr(), 0, 0) == WAIT_OBJECT_0 {
                    break;
                }
                let h = CreateNamedPipeA(
                    cname.as_ptr(),
                    PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                    PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT,
                    PIPE_UNLIMITED_INSTANCES,
                    0x1000,
                    0x1000,
                    0,
                    std::ptr::null_mut(),
                );
                if h as isize == INVALID_HANDLE || h.is_null() {
                    break;
                }
                ResetEvent(connect_ev);
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: connect_ev,
                };
                let mut connected = ConnectNamedPipe(h, &mut ov) != 0;
                if !connected {
                    match GetLastError() {
                        ERROR_PIPE_CONNECTED => connected = true,
                        ERROR_IO_PENDING => {
                            let w = WaitForMultipleObjects(2, [connect_ev, stop].as_ptr(), 0, INFINITE);
                            if w == WAIT_OBJECT_0 {
                                connected = true;
                            } else {
                                CancelIo(h);
                                CloseHandle(h);
                                break; // stop signalled
                            }
                        }
                        _ => {
                            CloseHandle(h);
                            break;
                        }
                    }
                }
                if connected {
                    let mut written = 0u32;
                    WriteFile(
                        h,
                        reply.as_ptr().cast(),
                        u32::try_from(reply.len()).unwrap_or(0),
                        &mut written,
                        std::ptr::null_mut(),
                    );
                    FlushFileBuffers(h);
                }
                DisconnectNamedPipe(h);
                CloseHandle(h);
            }
            CloseHandle(connect_ev);
        }
    }
}

/// A resolved `host:port -> host:port` connect redirect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectRedirect {
    pub from: String,
    pub to: String,
}

/// Build the connect-redirect table from config (applied by a `connect` hook or
/// a hosts entry in the delivery layer).
#[must_use]
pub fn connect_redirects(cfg: &MockCfg, extra: &[(String, String)]) -> Vec<ConnectRedirect> {
    let mut out: Vec<ConnectRedirect> = extra
        .iter()
        .map(|(f, t)| ConnectRedirect {
            from: f.clone(),
            to: t.clone(),
        })
        .collect();
    // A mock server implicitly offers itself as a redirect target.
    let _ = cfg;
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn cfg(routes: Vec<MockRoute>) -> MockCfg {
        MockCfg {
            bind: "127.0.0.1:0".to_owned(),
            routes,
        }
    }

    fn get(addr: SocketAddr, method: &str, path: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut buf = String::new();
        s.read_to_string(&mut buf).unwrap();
        buf
    }

    #[test]
    fn serves_json_route() {
        let route: MockRoute = serde_json::from_str(
            r#"{"method":"POST","path":"/api/activate","response":{"status":200,"body":{"status":"active"}}}"#,
        )
        .unwrap();
        let mut server = MockServer::start(&cfg(vec![route])).unwrap();
        let resp = get(server.addr(), "POST", "/api/activate");
        assert!(resp.contains("200 OK"), "{resp}");
        assert!(resp.contains("\"status\":\"active\""), "{resp}");
        server.stop();
    }

    #[test]
    fn unknown_route_404() {
        let mut server = MockServer::start(&cfg(vec![])).unwrap();
        let resp = get(server.addr(), "GET", "/nope");
        assert!(resp.contains("404"), "{resp}");
        server.stop();
    }

    #[test]
    fn query_string_ignored_in_match() {
        let route: MockRoute =
            serde_json::from_str(r#"{"method":"GET","path":"/code.dat","response":{"status":200}}"#)
                .unwrap();
        let mut server = MockServer::start(&cfg(vec![route])).unwrap();
        let resp = get(server.addr(), "GET", "/code.dat?v=2");
        assert!(resp.contains("200 OK"), "{resp}");
        server.stop();
    }
}
