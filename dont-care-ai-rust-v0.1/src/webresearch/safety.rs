//! URL and address validation: blocks SSRF targets before any request is made.
//!
//! Rules: http/https only; ports 80/443 only; no embedded credentials; no
//! localhost-style or single-label hosts; every resolved address must be public.
//! The same check runs on the first URL and on every redirect hop.

use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs};

use url::{Host, Url};

/// True for any address that is not a public unicast address.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => blocked_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return blocked_v4(v4);
            }
            let s = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local fc00::/7
                || (s[0] & 0xffc0) == 0xfe80 // link local fe80::/10
                || s[0] == 0x2002 // 6to4 can embed private addresses
                || (s[0] == 0x0064 && s[1] == 0xff9b) // NAT64 can embed private addresses
                || (s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0)
        }
    }
}

fn blocked_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local() // includes 169.254.169.254 cloud metadata
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || o[0] == 0 // 0.0.0.0/8
        || (o[0] == 100 && (o[1] & 0xc0) == 64) // 100.64.0.0/10 carrier NAT
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24
        || (o[0] == 192 && o[1] == 0 && o[2] == 2) // TEST-NET-1
        || (o[0] == 198 && (o[1] & 0xfe) == 18) // 198.18.0.0/15 benchmarking
        || (o[0] == 198 && o[1] == 51 && o[2] == 100) // TEST-NET-2
        || (o[0] == 203 && o[1] == 0 && o[2] == 113) // TEST-NET-3
        || o[0] >= 240 // reserved, includes broadcast
}

fn blocked_host_name(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    h == "localhost"
        || h.ends_with(".localhost")
        || h.ends_with(".local")
        || h.ends_with(".internal")
        || h.ends_with(".localdomain")
        || h.ends_with(".home.arpa")
        || !h.contains('.') // single-label names resolve on private networks
}

/// Parse and validate a URL for outbound fetching. Performs DNS resolution for
/// host names and rejects the URL if any resolved address is not public.
pub fn validate_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw).map_err(|e| format!("bad url {raw:?}: {e}"))?;
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("scheme {other:?} not allowed")),
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("credentials in url not allowed".into());
    }
    let port = url.port_or_known_default().ok_or("no port")?;
    if port != 80 && port != 443 {
        return Err(format!("port {port} not allowed"));
    }
    match url.host() {
        None => Err("no host".into()),
        Some(Host::Ipv4(ip)) => {
            if blocked_v4(ip) {
                Err(format!("address {ip} is not public"))
            } else {
                Ok(url)
            }
        }
        Some(Host::Ipv6(ip)) => {
            if is_blocked_ip(IpAddr::V6(ip)) {
                Err(format!("address {ip} is not public"))
            } else {
                Ok(url)
            }
        }
        Some(Host::Domain(d)) => {
            if blocked_host_name(d) {
                return Err(format!("host {d:?} is not allowed"));
            }
            let addrs = format!("{d}:{port}")
                .to_socket_addrs()
                .map_err(|e| format!("dns failed for {d}: {e}"))?;
            let mut any = false;
            for a in addrs {
                any = true;
                if is_blocked_ip(a.ip()) {
                    return Err(format!("{d} resolves to non-public address {}", a.ip()));
                }
            }
            if !any {
                return Err(format!("{d} did not resolve"));
            }
            Ok(url)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_private_loopback_and_metadata_ips() {
        for raw in [
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://192.168.0.1/",
            "http://172.16.5.5/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0/",
            "http://[::1]/",
            "http://[fd00::1]/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://100.64.0.1/",
        ] {
            assert!(validate_url(raw).is_err(), "should block {raw}");
        }
    }

    #[test]
    fn blocks_local_names_and_bad_schemes_and_ports() {
        for raw in [
            "http://localhost/",
            "http://api.localhost/",
            "http://printer.local/",
            "http://intranet/",
            "file:///etc/passwd",
            "ftp://example.com/",
            "gopher://example.com/",
            "http://user:pw@example.com/",
            "http://example.com:8080/",
            "http://example.com:22/",
        ] {
            assert!(validate_url(raw).is_err(), "should block {raw}");
        }
    }

    #[test]
    fn allows_public_literal_ips() {
        assert!(validate_url("https://8.8.8.8/").is_ok());
        assert!(validate_url("http://[2606:4700:4700::1111]/").is_ok());
    }

    #[test]
    fn rejects_garbage() {
        assert!(validate_url("not a url").is_err());
        assert!(validate_url("").is_err());
    }
}
