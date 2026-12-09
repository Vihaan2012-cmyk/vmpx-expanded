//! Method 8 (network) + net sink — outbound-connection interception.
//!
//! The decision core here is pure and tested: decoding/encoding a Winsock
//! `sockaddr_in`, parsing `host:port` targets, and deciding per connection
//! whether to pass, block, or redirect it. Delivery is an in-process IAT hook on
//! `ws2_32!connect` that consults this core, records the endpoint to the net
//! sink, and rewrites or fails the connection. The hook half is Windows-only and
//! runs after injection.

/// A decoded IPv4 socket address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SockAddrIn {
    pub ip: [u8; 4],
    pub port: u16,
}

const AF_INET: u16 = 2;

impl SockAddrIn {
    #[must_use]
    pub fn endpoint(&self) -> String {
        let [a, b, c, d] = self.ip;
        format!("{a}.{b}.{c}.{d}:{}", self.port)
    }
}

/// Decode a Winsock `sockaddr_in` (`AF_INET`) from its raw bytes. `sin_port` and
/// `sin_addr` are network byte order (big-endian). Returns `None` for a non-IPv4
/// family or a short buffer.
#[must_use]
pub fn decode_sockaddr_in(bytes: &[u8]) -> Option<SockAddrIn> {
    if bytes.len() < 8 {
        return None;
    }
    let family = u16::from_le_bytes([bytes[0], bytes[1]]);
    if family != AF_INET {
        return None;
    }
    let port = u16::from_be_bytes([bytes[2], bytes[3]]);
    let ip = [bytes[4], bytes[5], bytes[6], bytes[7]];
    Some(SockAddrIn { ip, port })
}

/// Encode a `sockaddr_in` into a 16-byte buffer (family + BE port + BE addr +
/// 8 zero bytes), matching the Win32 layout.
#[must_use]
pub fn encode_sockaddr_in(a: &SockAddrIn) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..2].copy_from_slice(&AF_INET.to_le_bytes());
    out[2..4].copy_from_slice(&a.port.to_be_bytes());
    out[4..8].copy_from_slice(&a.ip);
    out
}

/// Parse `"a.b.c.d"` into four octets.
#[must_use]
pub fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.split('.');
    let mut out = [0u8; 4];
    for o in &mut out {
        *o = parts.next()?.parse().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

/// Parse `"host:port"` into its host and port parts.
#[must_use]
pub fn parse_hostport(s: &str) -> Option<(String, u16)> {
    let (host, port) = s.rsplit_once(':')?;
    Some((host.to_owned(), port.parse().ok()?))
}

/// Resolve a bare hostname to its first IPv4 via the OS resolver (a local
/// `getaddrinfo` call — no network crate). `None` if it has no IPv4.
#[must_use]
pub fn resolve_host(host: &str) -> Option<[u8; 4]> {
    resolve_host_all(host).into_iter().next()
}

/// Resolve a bare hostname to all its IPv4 addresses via the OS resolver.
#[must_use]
pub fn resolve_host_all(host: &str) -> Vec<[u8; 4]> {
    use std::net::{IpAddr, ToSocketAddrs};
    // ToSocketAddrs needs a port; 0 is fine, we only want the addresses.
    match (host, 0u16).to_socket_addrs() {
        Ok(addrs) => addrs
            .filter_map(|a| match a.ip() {
                IpAddr::V4(v4) => Some(v4.octets()),
                IpAddr::V6(_) => None,
            })
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// A decided outcome for one outbound connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NetDecision {
    /// Let the connection proceed unchanged.
    Pass,
    /// Fail the connection (return a socket error).
    Block,
    /// Rewrite the destination to this numeric IPv4 endpoint.
    Redirect(SockAddrIn),
}

/// The connect policy: redirect and block tables resolved from config.
#[derive(Debug, Clone, Default)]
pub struct NetPolicy {
    /// `(from-match, to-endpoint)`. `to` must be a numeric `ipv4:port`.
    redirects: Vec<(String, SockAddrIn)>,
    blocks: Vec<String>,
}

impl NetPolicy {
    /// Build from a `comms.network` config, resolving hostnames in both `from`
    /// and `to` through the OS resolver ([`resolve_host`]). A `from` host is
    /// matched by every IPv4 it resolves to (plus its literal form and a
    /// `:port`); a `to` host resolves to the numeric endpoint the connect is
    /// rewritten to. A redirect whose `to` cannot be resolved to IPv4 is dropped
    /// and reported via `dropped`.
    #[must_use]
    pub fn from_network(net: &vmpx_instrument_config::schema::Network) -> (Self, Vec<String>) {
        let mut policy = NetPolicy::default();
        let mut dropped = Vec::new();
        for r in &net.redirects {
            let Some((to_host, to_port)) = parse_hostport(&r.to) else {
                dropped.push(format!("redirect {} -> {} (no :port in target)", r.from, r.to));
                continue;
            };
            let Some(to_ip) = parse_ipv4(&to_host).or_else(|| resolve_host(&to_host)) else {
                dropped.push(format!("redirect {} -> {} (could not resolve target host)", r.from, r.to));
                continue;
            };
            let dst = SockAddrIn { ip: to_ip, port: to_port };
            // Expand the `from` match set: its literal text plus every IPv4 a
            // hostname `from` resolves to (as "a.b.c.d" and "a.b.c.d:port").
            policy.redirects.push((r.from.clone(), dst));
            if let Some((from_host, from_port)) = parse_hostport(&r.from) {
                if parse_ipv4(&from_host).is_none() {
                    for ip in resolve_host_all(&from_host) {
                        let [a, b, c, d] = ip;
                        policy.redirects.push((format!("{a}.{b}.{c}.{d}:{from_port}"), dst));
                        policy.redirects.push((format!("{a}.{b}.{c}.{d}"), dst));
                    }
                }
            }
        }
        for b in &net.blocks {
            policy.blocks.push(b.host.clone());
            // A hostname block also blocks each resolved IPv4.
            if parse_ipv4(&b.host).is_none() {
                for ip in resolve_host_all(&b.host) {
                    let [a, bb, c, d] = ip;
                    policy.blocks.push(format!("{a}.{bb}.{c}.{d}"));
                }
            }
        }
        (policy, dropped)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.redirects.is_empty() && self.blocks.is_empty()
    }

    /// Decide what to do with a connection to `addr`. Blocks win over redirects;
    /// a `from` matches when it equals the full endpoint, the bare IP, or a
    /// `:port` suffix.
    #[must_use]
    pub fn decide(&self, addr: &SockAddrIn) -> NetDecision {
        let endpoint = addr.endpoint();
        let [a, b, c, d] = addr.ip;
        let ip = format!("{a}.{b}.{c}.{d}");
        for blk in &self.blocks {
            if endpoint.contains(blk.as_str()) || ip == *blk {
                return NetDecision::Block;
            }
        }
        for (from, to) in &self.redirects {
            let port_suffix = format!(":{}", addr.port);
            if *from == endpoint || *from == ip || *from == port_suffix {
                return NetDecision::Redirect(*to);
            }
        }
        NetDecision::Pass
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_sockaddr() {
        let a = SockAddrIn { ip: [93, 184, 216, 34], port: 443 };
        let bytes = encode_sockaddr_in(&a);
        assert_eq!(decode_sockaddr_in(&bytes), Some(a));
        assert_eq!(a.endpoint(), "93.184.216.34:443");
    }

    #[test]
    fn rejects_non_ipv4_family() {
        let mut bytes = encode_sockaddr_in(&SockAddrIn { ip: [1, 2, 3, 4], port: 80 });
        bytes[0] = 23; // AF_INET6
        assert_eq!(decode_sockaddr_in(&bytes), None);
    }

    #[test]
    fn policy_blocks_and_redirects() {
        let net: vmpx_instrument_config::schema::Network = serde_json::from_str(
            r#"{"redirects":[{"from":":443","to":"127.0.0.1:8443"}],"blocks":[{"host":"10.0.0.5"}]}"#,
        )
        .unwrap();
        let (policy, dropped) = NetPolicy::from_network(&net);
        assert!(dropped.is_empty());
        assert_eq!(
            policy.decide(&SockAddrIn { ip: [93, 184, 216, 34], port: 443 }),
            NetDecision::Redirect(SockAddrIn { ip: [127, 0, 0, 1], port: 8443 })
        );
        assert_eq!(policy.decide(&SockAddrIn { ip: [10, 0, 0, 5], port: 1234 }), NetDecision::Block);
        assert_eq!(policy.decide(&SockAddrIn { ip: [8, 8, 8, 8], port: 53 }), NetDecision::Pass);
    }

    #[test]
    fn dns_name_redirect_resolves_via_os() {
        // `localhost` resolves to 127.0.0.1 through the OS resolver, so a
        // hostname redirect becomes a numeric one the connect hook can apply.
        let net: vmpx_instrument_config::schema::Network =
            serde_json::from_str(r#"{"redirects":[{"from":"localhost:443","to":"localhost:8443"}]}"#)
                .unwrap();
        let (policy, dropped) = NetPolicy::from_network(&net);
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(
            policy.decide(&SockAddrIn { ip: [127, 0, 0, 1], port: 443 }),
            NetDecision::Redirect(SockAddrIn { ip: [127, 0, 0, 1], port: 8443 })
        );
    }

    #[test]
    fn redirect_without_port_in_target_is_dropped() {
        let net: vmpx_instrument_config::schema::Network =
            serde_json::from_str(r#"{"redirects":[{"from":"vendor.com:443","to":"127.0.0.1"}]}"#)
                .unwrap();
        let (_policy, dropped) = NetPolicy::from_network(&net);
        assert_eq!(dropped.len(), 1);
    }

    #[test]
    fn resolve_localhost_to_ipv4() {
        assert_eq!(resolve_host("127.0.0.1").or(resolve_host("localhost")), Some([127, 0, 0, 1]));
    }
}

// ── In-process delivery: ws2_32!connect hook (Windows only) ──────────────────

#[cfg(windows)]
pub use win_hook::install_connect_hook;

#[cfg(windows)]
mod win_hook {
    use std::os::raw::c_void;
    use std::sync::OnceLock;

    use super::{NetDecision, NetPolicy, decode_sockaddr_in, encode_sockaddr_in};
    use crate::sink::{self, NetEvent};

    type Connect = unsafe extern "system" fn(s: usize, name: *const c_void, namelen: i32) -> i32;

    const SOCKET_ERROR: i32 = -1;

    struct State {
        original: Connect,
        policy: NetPolicy,
    }

    static STATE: OnceLock<State> = OnceLock::new();

    unsafe extern "system" fn hooked(s: usize, name: *const c_void, namelen: i32) -> i32 {
        let state = STATE.get().expect("connect hook installed before state saved");
        let decision = if name.is_null() || namelen <= 0 {
            NetDecision::Pass
        } else {
            // Safety: Winsock passes a readable sockaddr of `namelen` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(name.cast::<u8>(), namelen as usize) };
            match decode_sockaddr_in(bytes) {
                Some(addr) => {
                    let d = state.policy.decide(&addr);
                    let (action, redirected) = match &d {
                        NetDecision::Pass => ("connect", None),
                        NetDecision::Block => ("blocked", None),
                        NetDecision::Redirect(to) => ("redirected", Some(to.endpoint())),
                    };
                    sink::record_net(&NetEvent { endpoint: addr.endpoint(), action, redirected });
                    d
                }
                None => NetDecision::Pass,
            }
        };

        match decision {
            NetDecision::Block => SOCKET_ERROR,
            NetDecision::Redirect(to) => {
                let buf = encode_sockaddr_in(&to);
                // Safety: buf is a valid 16-byte sockaddr_in for the call.
                unsafe { (state.original)(s, buf.as_ptr().cast(), 16) }
            }
            NetDecision::Pass => {
                // Safety: forwarding the original arguments unchanged.
                unsafe { (state.original)(s, name, namelen) }
            }
        }
    }

    /// Hook `ws2_32!connect` in `module_base`'s import table so outbound
    /// connections are recorded (net sink) and steered by `policy`. In-process
    /// only.
    ///
    /// # Errors
    /// Returns an error string if the import slot cannot be found or patched.
    pub fn install_connect_hook(module_base: u64, policy: NetPolicy) -> Result<(), String> {
        let slot = vmpx_instrument_rt::iat::find_iat_slot(module_base, "ws2_32", "connect")
            .ok_or("ws2_32!connect not found in import table (statically linked or delay-loaded)")?;
        let hook_ptr = hooked as *const () as usize as u64;
        let original = vmpx_instrument_rt::iat::patch_slot(slot, hook_ptr).map_err(|e| e.to_string())?;
        // Safety: the slot held a valid connect pointer before we patched it.
        let original: Connect = unsafe { std::mem::transmute::<u64, Connect>(original) };
        let _ = STATE.set(State { original, policy });
        Ok(())
    }
}
