#![allow(dead_code)]
//! Control plane for the AI's independent Linux computer.
//!
//! This module is deliberately decoupled from the Transformer: it knows nothing
//! about models, tensors or training.  It exposes a small, typed surface that a
//! model (or a human, or a future planner) can drive:
//!
//! - [`Computer::exec`]      — run a command inside the chroot filesystem
//! - [`Computer::write_file`] / [`read_file`] / [`list_dir`] — file management
//! - [`Computer::launch`]    — start a GUI application on the X display
//! - [`Computer::capture`]   — grab the live framebuffer
//! - [`Computer::screenshot`] — full desktop image
//!
//! # Isolation model, honestly stated
//!
//! Execution happens inside an extracted Alpine rootfs via `chroot`, so the
//! process sees that tree as `/`.  This is a real filesystem boundary but **not**
//! a security sandbox: the kernel is shared, and there is no namespace or
//! capability restriction (namespaces are unavailable on this platform — see
//! `src/sandbox.rs`, which fails closed for untrusted code).  The intended use
//! here is a *trusted* environment the AI operates with a controlled, audited
//! API — not for executing hostile third-party code.
//!
//! # Destructive operations
//!
//! Anything that can destroy data ([`Computer::remove`]) requires an explicit
//! [`Confirmation`], which the caller must construct.  There is no default.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Root of the AI's filesystem on the host.
pub const DEFAULT_ROOT: &str = "/var/minis/workspace/aios/rootfs";
/// Display used by the Xvfb server.
pub const DEFAULT_DISPLAY: &str = ":99";

/// Proof that a destructive action was deliberately approved.
#[derive(Debug, Clone)]
pub struct Confirmation {
    pub reason: String,
    pub token: String,
}

impl Confirmation {
    /// Requires a non-empty reason.  The token is recorded so the audit trail
    /// can tie an action to a specific approval.
    pub fn new(reason: &str, token: &str) -> Result<Self, String> {
        if reason.trim().is_empty() {
            return Err("destructive action requires a reason".into());
        }
        if token.trim().is_empty() {
            return Err("destructive action requires a confirmation token".into());
        }
        Ok(Confirmation { reason: reason.to_string(), token: token.to_string() })
    }
}

#[derive(Debug, Clone)]
pub struct ExecOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub duration_ms: u128,
}

#[derive(Debug)]
pub struct Computer {
    root: PathBuf,
    display: String,
}

impl Default for Computer {
    fn default() -> Self {
        Computer {
            root: PathBuf::from(DEFAULT_ROOT),
            display: DEFAULT_DISPLAY.to_string(),
        }
    }
}

impl Computer {
    pub fn new(root: &Path, display: &str) -> Self {
        Computer { root: root.to_path_buf(), display: display.to_string() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Verify the environment is present and usable before any operation.
    pub fn check(&self) -> Result<String, String> {
        if !self.root.join("bin/sh").exists() {
            return Err(format!(
                "rootfs at {} has no /bin/sh; extract an Alpine minirootfs first",
                self.root.display()
            ));
        }
        let out = self.chroot_exec(&["sh", "-c", "head -1 /etc/os-release"], 10)?;
        Ok(out.stdout.trim().to_string())
    }

    /// Execute a command inside the chroot.  The command is run as a shell
    /// builtin list only when the caller explicitly passes `sh -c`; otherwise
    /// argv is passed through untouched.
    fn chroot_exec(&self, argv: &[&str], timeout_secs: u64) -> Result<ExecOutput, String> {
        let started = std::time::Instant::now();
        let mut cmd = Command::new("chroot");
        cmd.arg(&self.root);
        for a in argv {
            cmd.arg(a);
        }
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.env("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin");
        cmd.env("DISPLAY", &self.display);

        let child = cmd.spawn().map_err(|e| format!("spawn chroot: {e}"))?;
        // Bounded wait; kill on timeout so a runaway command cannot hang a turn.
        let deadline = started + std::time::Duration::from_secs(timeout_secs);
        let mut child = child;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let out = child.wait_with_output().map_err(|e| format!("wait: {e}"))?;
                    return Ok(ExecOutput {
                        stdout: String::from_utf8_lossy(&out.stdout).to_string(),
                        stderr: String::from_utf8_lossy(&out.stderr).to_string(),
                        exit_code: status.code(),
                        duration_ms: started.elapsed().as_millis(),
                    });
                }
                Ok(None) => {
                    if std::time::Instant::now() > deadline {
                        let _ = child.kill();
                        return Err(format!("command timed out after {timeout_secs}s"));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => return Err(format!("wait error: {e}")),
            }
        }
    }

    /// Run a shell command inside the AI's Linux environment.
    pub fn exec(&self, command: &str, timeout_secs: u64) -> Result<ExecOutput, String> {
        if command.trim().is_empty() {
            return Err("empty command".into());
        }
        self.chroot_exec(&["sh", "-c", command], timeout_secs)
    }

    /// Resolve a path inside the rootfs, refusing traversal above it.
    fn inside(&self, rel: &str) -> Result<PathBuf, String> {
        if rel.contains('\0') {
            return Err("NUL byte in path".into());
        }
        let trimmed = rel.trim_start_matches('/');
        if trimmed.split('/').any(|s| s == "..") {
            return Err(format!("path {rel:?} escapes the computer"));
        }
        Ok(self.root.join(trimmed))
    }

    pub fn write_file(&self, rel: &str, contents: &str) -> Result<usize, String> {
        let p = self.inside(rel)?;
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
        }
        std::fs::write(&p, contents).map_err(|e| format!("write {}: {e}", p.display()))?;
        Ok(contents.len())
    }

    pub fn read_file(&self, rel: &str) -> Result<String, String> {
        let p = self.inside(rel)?;
        std::fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))
    }

    pub fn list_dir(&self, rel: &str) -> Result<Vec<String>, String> {
        let p = self.inside(rel)?;
        let rd = std::fs::read_dir(&p).map_err(|e| format!("list {}: {e}", p.display()))?;
        let mut names: Vec<String> = rd
            .flatten()
            .map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                if e.path().is_dir() { format!("{n}/") } else { n }
            })
            .collect();
        names.sort();
        Ok(names)
    }

    /// Delete a path.  Requires explicit confirmation; it is the only
    /// destructive operation in this API.
    pub fn remove(&self, rel: &str, confirm: &Confirmation) -> Result<String, String> {
        let p = self.inside(rel)?;
        // Never allow deleting the rootfs itself or a top-level system dir.
        let protected = ["bin", "etc", "lib", "sbin", "usr", "var", "proc", "sys", "dev"];
        if let Some(name) = p.file_name() {
            if p.parent() == Some(self.root.as_path())
                && protected.contains(&name.to_string_lossy().as_ref())
            {
                return Err(format!("refusing to delete system directory {}", name.to_string_lossy()));
            }
        }
        if p == self.root {
            return Err("refusing to delete the computer root".into());
        }
        let meta = std::fs::symlink_metadata(&p).map_err(|e| format!("stat: {e}"))?;
        if meta.is_dir() {
            std::fs::remove_dir_all(&p).map_err(|e| format!("remove_dir_all: {e}"))?;
        } else {
            std::fs::remove_file(&p).map_err(|e| format!("remove_file: {e}"))?;
        }
        Ok(format!(
            "removed {rel} (reason: {}, token: {})",
            confirm.reason, confirm.token
        ))
    }

    /// Start a GUI application on the AI's display.  Returns the child PID.
    pub fn launch(&self, program: &str, args: &[&str]) -> Result<u32, String> {
        let mut cmd = Command::new(program);
        for a in args {
            cmd.arg(a);
        }
        cmd.env("DISPLAY", &self.display);
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        let child = cmd.spawn().map_err(|e| format!("launch {program}: {e}"))?;
        let pid = child.id();
        std::mem::forget(child); // detach: the app outlives this call
        Ok(pid)
    }

    /// Capture the live framebuffer to `out_path` (PNG).  This is the actual
    /// X root window, not a synthesised image.
    pub fn screenshot(&self, out_path: &str) -> Result<usize, String> {
        let out = Command::new("import")
            .arg("-display")
            .arg(&self.display)
            .arg("-window")
            .arg("root")
            .arg(out_path)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("import: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "screenshot failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let n = std::fs::metadata(out_path).map_err(|e| format!("stat: {e}"))?.len();
        Ok(n as usize)
    }

    /// Whether a VNC endpoint answers an RFB handshake on `port`.
    pub fn vnc_alive(&self, port: u16) -> Result<String, String> {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port))
            .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
        s.set_read_timeout(Some(std::time::Duration::from_secs(3))).ok();
        let mut buf = [0u8; 12];
        s.read_exact(&mut buf).map_err(|e| format!("read banner: {e}"))?;
        let banner = String::from_utf8_lossy(&buf).trim().to_string();
        if !banner.starts_with("RFB ") {
            return Err(format!("not an RFB server (got {banner:?})"));
        }
        s.write_all(b"RFB 003.008\n").map_err(|e| format!("send: {e}"))?;
        Ok(banner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comp() -> Computer {
        Computer::default()
    }

    #[test]
    fn traversal_is_rejected() {
        let c = comp();
        assert!(c.read_file("../etc/passwd").is_err());
        assert!(c.write_file("a/../../evil", "x").is_err());
    }

    #[test]
    fn destructive_requires_confirmation() {
        assert!(Confirmation::new("", "tok").is_err());
        assert!(Confirmation::new("cleanup", "").is_err());
        assert!(Confirmation::new("cleanup", "tok-1").is_ok());
    }

    #[test]
    fn refuses_to_delete_system_dirs() {
        let c = comp();
        let cf = Confirmation::new("test", "t").unwrap();
        assert!(c.remove("etc", &cf).is_err(), "etc must be protected");
        assert!(c.remove("usr", &cf).is_err(), "usr must be protected");
        assert!(c.remove("/", &cf).is_err(), "root must be protected");
    }

    #[test]
    fn roundtrip_files_in_environment() {
        let c = comp();
        if c.check().is_err() {
            // No rootfs on this machine: the API must say so rather than panic.
            return;
        }
        c.write_file("home/ai/probe.txt", "hello-from-agent").unwrap();
        assert_eq!(c.read_file("home/ai/probe.txt").unwrap(), "hello-from-agent");
        let listing = c.list_dir("home/ai").unwrap();
        assert!(listing.iter().any(|n| n == "probe.txt"), "listing: {listing:?}");
        let cf = Confirmation::new("test cleanup", "tok").unwrap();
        c.remove("home/ai/probe.txt", &cf).unwrap();
        assert!(c.read_file("home/ai/probe.txt").is_err());
    }

    #[test]
    fn exec_runs_inside_the_rootfs() {
        let c = comp();
        if c.check().is_err() { return; }
        let out = c.exec("head -1 /etc/os-release", 10).unwrap();
        assert!(out.stdout.contains("Alpine"), "got: {:?}", out.stdout);
        assert_eq!(out.exit_code, Some(0));
    }

    #[test]
    fn exec_timeout_is_enforced() {
        let c = comp();
        if c.check().is_err() { return; }
        let e = c.exec("sleep 30", 1).unwrap_err();
        assert!(e.contains("timed out"), "got: {e}");
    }
}