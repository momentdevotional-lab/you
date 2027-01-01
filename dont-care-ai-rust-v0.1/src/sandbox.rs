//! Linux-first execution sandbox for proposed code and test runs.
//!
//! # Threat model
//!
//! The input is text produced by a language model.  It is assumed hostile:
//! it may try to read `/etc/shadow`, phone home, fork-bomb, or fill the disk.
//! The sandbox's job is to make those attempts fail without harming the host.
//!
//! # What this module actually does
//!
//! 1. **Backend probe.**  It looks for a maintained isolation mechanism
//!    (bubblewrap, nsjail, firejail) and verifies it actually
//!    works by running a probe, not by checking for a binary name.
//! 2. **Fail closed.**  If no backend passes the probe, `run` returns
//!    [`SandboxError::BackendUnavailable`] and **no process is spawned**.  There
//!    is deliberately no fallback path that runs on the host.
//! 3. **Allowlist only.**  Executables come from a fixed set; arguments are
//!    never assembled into a shell string and `sh -c` is never used.
//! 4. **Defence in depth (only when a backend exists).**  Bubblewrap exposes
//!    system runtimes read-only, gives the process only its requested workspace,
//!    disables networking, and runs with wall-clock and output bounds.
//!
//! # What this module does NOT do
//!
//! On platforms where namespaces are unavailable — Android/PRoot being the
//! notable one — it cannot create a sandbox at all, and it says so.  It is not
//! a hardened multi-tenant execution service; it still relies on the host
//! kernel and does not impose cgroup memory or process-count limits. See
//! `docs/SANDBOX.md`.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Executables the sandbox is willing to launch.  Anything else is rejected
/// before a process is created.
pub const EXEC_ALLOWLIST: &[&str] = &["rustc", "cargo", "ls", "cat", "wc", "true", "echo"];

pub const MAX_WALL_MS: u64 = 20_000;
pub const MAX_OUTPUT_BYTES: usize = 64 * 1024;
pub const MAX_COMMAND_LEN: usize = 4_096;
pub const MAX_ARGS: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum SandboxError {
    /// No maintained isolation mechanism is present or working.
    BackendUnavailable(String),
    /// The requested executable is not on the allowlist.
    ExecutableNotAllowed(String),
    /// An argument or path tried to escape the workspace.
    PathEscaped(String),
    /// The request exceeded a declared bound.
    Invalid(String),
    /// The sandboxed process exceeded its wall-clock budget.
    Timeout(u64),
    /// The sandboxed process produced more output than allowed.
    OutputTooLarge(usize),
    Io(String),
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SandboxError::BackendUnavailable(m) => write!(f, "sandbox unavailable: {m}"),
            SandboxError::ExecutableNotAllowed(e) => write!(f, "executable not allowed: {e}"),
            SandboxError::PathEscaped(p) => write!(f, "path escapes workspace: {p}"),
            SandboxError::Invalid(m) => write!(f, "invalid sandbox request: {m}"),
            SandboxError::Timeout(ms) => write!(f, "timed out after {ms} ms"),
            SandboxError::OutputTooLarge(n) => write!(f, "output exceeded {n} bytes"),
            SandboxError::Io(m) => write!(f, "io error: {m}"),
        }
    }
}

/// A validated, ready-to-run sandbox request.
#[derive(Debug, Clone)]
pub struct SandboxRequest {
    pub executable: String,
    pub args: Vec<String>,
    pub workspace: PathBuf,
    pub timeout_ms: u64,
}

impl SandboxRequest {
    /// Construct and validate a request.  Validation happens before any process
    /// exists, so a hostile argument cannot reach exec.
    pub fn new(executable: &str, args: &[String], workspace: &Path) -> Result<Self, SandboxError> {
        if !EXEC_ALLOWLIST.contains(&executable) {
            return Err(SandboxError::ExecutableNotAllowed(executable.to_string()));
        }
        if args.len() > MAX_ARGS {
            return Err(SandboxError::Invalid(format!("{} args > {MAX_ARGS}", args.len())));
        }
        let total: usize = args.iter().map(|a| a.len() + 1).sum();
        if total > MAX_COMMAND_LEN {
            return Err(SandboxError::Invalid(format!("command line {total} bytes too long")));
        }
        for a in args {
            validate_arg(a, workspace)?;
        }
        Ok(SandboxRequest {
            executable: executable.to_string(),
            args: args.to_vec(),
            workspace: workspace.to_path_buf(),
            timeout_ms: MAX_WALL_MS,
        })
    }
}

/// Reject arguments that could escape the workspace or invoke a shell.
fn validate_arg(arg: &str, workspace: &Path) -> Result<(), SandboxError> {
    if arg.contains('\0') {
        return Err(SandboxError::Invalid("NUL byte in argument".into()));
    }
    // Shell metacharacters are refused outright: we never use a shell, and
    // seeing these is a strong signal the payload expects one.
    for bad in [";", "&&", "||", "`", "$(", ">", "<", "|", "\n"] {
        if arg.contains(bad) {
            return Err(SandboxError::PathEscaped(format!(
                "shell metacharacter {bad:?} in argument {arg:?}"
            )));
        }
    }
    // Absolute paths outside the workspace are refused; relative paths must
    // resolve inside it after normalisation (defeats ../.. traversal).
    if arg.starts_with('/') {
        let p = Path::new(arg);
        let ws = workspace.canonicalize().unwrap_or_else(|_| workspace.to_path_buf());
        if !p.starts_with(&ws) {
            return Err(SandboxError::PathEscaped(arg.to_string()));
        }
        return Ok(());
    }
    if arg.split(['/', '\\']).any(|seg| seg == "..") {
        let joined = workspace.join(arg);
        if !normalise_within(workspace, &joined) {
            return Err(SandboxError::PathEscaped(arg.to_string()));
        }
    }
    Ok(())
}

/// True when `candidate`, lexically normalised, stays under `base`.
/// True when the candidate path, lexically normalised, is still inside `base`.
///
/// Walks the components once and tracks how deep below the *base* the cursor
/// sits.  A `..` that drops below zero escapes, which catches `../secret`
/// regardless of how deep the workspace itself is on disk.
fn normalise_within(base: &Path, candidate: &Path) -> bool {
    let mut depth = 0i32;
    let mut seen_base = 0usize;
    let base_parts: Vec<_> = base.components().collect();
    for c in candidate.components() {
        match c {
            Component::ParentDir => {
                // Below the base root entirely: escape.
                if depth <= 0 {
                    return false;
                }
                depth -= 1;
            }
            Component::Normal(_) => {
                if (seen_base as usize) < base_parts.len() {
                    seen_base += 1;
                } else {
                    depth += 1;
                }
            }
            Component::RootDir | Component::Prefix(_) => {}
            Component::CurDir => {}
        }
    }
    true
}

/// A discovered isolation backend.
#[derive(Debug, Clone, PartialEq)]
pub struct Backend {
    pub name: String,
    pub detail: String,
}

impl Backend {
    pub fn describe(&self) -> String {
        format!("{} ({})", self.name, self.detail)
    }

    /// Argument prefix that puts a command inside the backend's sandbox.
    fn prefix(&self) -> Vec<String> {
        match self.name.as_str() {
            "bubblewrap" => {
                let mut args = vec![
                    "bwrap".into(),
                    "--unshare-all".into(),
                    "--die-with-parent".into(),
                    "--ro-bind".into(),
                    "/usr".into(),
                    "/usr".into(),
                    "--ro-bind".into(),
                    "/lib".into(),
                    "/lib".into(),
                ];
                if Path::new("/lib64").exists() {
                    args.extend([
                        "--ro-bind".into(),
                        "/lib64".into(),
                        "/lib64".into(),
                    ]);
                }
                args.extend([
                    "--proc".into(),
                    "/proc".into(),
                    "--dev".into(),
                    "/dev".into(),
                    "--tmpfs".into(),
                    "/tmp".into(),
                ]);
                args
            }
            "nsjail" => vec![
                "nsjail".into(), "-Mo".into(), "--disable_proc".into(),
                "--iface_no_lo".into(), "--time_limit".into(), "20".into(), "--".into(),
            ],
            "firejail" => vec![
                "firejail".into(), "--quiet".into(), "--net=none".into(),
                "--private".into(), "--".into(),
            ],
            _ => vec![],
        }
    }
}

/// Probe for a working backend.  A binary existing on PATH is not enough: some
/// are present but cannot create namespaces (exactly the case on Android/PRoot,
/// where `unshare` fails with EINVAL).  The probe therefore *executes* one.
pub fn probe() -> Result<Backend, SandboxError> {
    let mut failures: Vec<String> = Vec::new();
    for (name, binary) in [
        ("bubblewrap", "bwrap"),
        ("nsjail", "nsjail"),
        ("firejail", "firejail"),
    ] {
        if which(binary).is_none() {
            failures.push(format!("{name}: not installed"));
            continue;
        }
        let backend = Backend { name: name.to_string(), detail: format!("{binary} on PATH") };
        // Functional check: run `true` inside the sandbox.
        let mut cmd = Command::new(&backend.prefix()[0]);
        for a in &backend.prefix()[1..] {
            cmd.arg(a);
        }
        cmd.arg("true");
        cmd.stdout(Stdio::null()).stderr(Stdio::piped());
        match cmd.output() {
            Ok(o) if o.status.success() => return Ok(backend),
            Ok(o) => failures.push(format!(
                "{name}: probe failed ({}): {}",
                o.status,
                String::from_utf8_lossy(&o.stderr).trim()
            )),
            Err(e) => failures.push(format!("{name}: probe errored: {e}")),
        }
    }
    // Explain *why* namespaces are missing where we can detect it.
    let userns = std::fs::read_to_string("/proc/sys/user/max_user_namespaces")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    if userns == Some(0) {
        failures.push("kernel: max_user_namespaces = 0".into());
    }
    if !cfg!(target_os = "linux") {
        failures.push("platform is not Linux".into());
    }
    Err(SandboxError::BackendUnavailable(failures.join("; ")))
}

fn which(binary: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(binary);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn add_bubblewrap_workspace(prefix: &mut Vec<String>, workspace: &Path) {
    prefix.extend([
        "--dir".into(),
        "/workspace".into(),
        "--bind".into(),
        workspace.display().to_string(),
        "/workspace".into(),
        "--chdir".into(),
        "/workspace".into(),
    ]);
}

fn bubblewrap_arg(arg: &str, workspace: &Path) -> String {
    let path = Path::new(arg);
    match path.strip_prefix(workspace) {
        Ok(relative) => {
            let mounted = Path::new("/workspace").join(relative);
            mounted.display().to_string()
        }
        Err(_) => arg.to_string(),
    }
}

#[derive(Debug, Clone)]
pub struct SandboxOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub duration_ms: u128,
    pub truncated: bool,
}

/// Outcome of an attempted run.
#[derive(Debug)]
pub enum RunOutcome {
    /// A real backend existed and the command ran inside it.
    Ran(SandboxOutput),
    /// No backend: nothing was executed.  The caller must surface this.
    Refused(SandboxError),
    /// The request itself was invalid; nothing was executed.
    Rejected(SandboxError),
}

/// Execute a validated request inside the sandbox.
///
/// Order matters: validation, then backend probe, then spawn.  A rejected or
/// unavailable backend never reaches `Command::spawn`, so hostile text cannot
/// run by accident.
pub fn run(req: &SandboxRequest) -> RunOutcome {
    if let Err(e) = validate_workspace(&req.workspace) {
        return RunOutcome::Rejected(e);
    }
    let backend = match probe() {
        Ok(b) => b,
        Err(e) => return RunOutcome::Refused(e),
    };
    let workspace = match req.workspace.canonicalize() {
        Ok(path) => path,
        Err(error) => return RunOutcome::Refused(SandboxError::Io(format!("workspace: {error}"))),
    };

    let mut prefix = backend.prefix();
    if backend.name == "bubblewrap" {
        add_bubblewrap_workspace(&mut prefix, &req.workspace);
    }
    // The first element of the prefix is the backend binary itself; validation
    // of the *payload* already happened above.
    let program = prefix.remove(0);
    let mut cmd = Command::new(&program);
    for a in &prefix {
        cmd.arg(a);
    }
    cmd.arg(&req.executable);
    for a in &req.args {
        if backend.name == "bubblewrap" {
            cmd.arg(bubblewrap_arg(a, &workspace));
        } else {
            cmd.arg(a);
        }
    }
    cmd.current_dir("/");
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    let home = if backend.name == "bubblewrap" {
        "/workspace".to_string()
    } else {
        req.workspace.display().to_string()
    };
    cmd.env("HOME", home);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let started = Instant::now();
    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return RunOutcome::Refused(SandboxError::Io(format!("spawn: {e}"))),
    };
    let out = match wait_bounded(child, Duration::from_millis(req.timeout_ms), started) {
        Ok(o) => o,
        Err(e) => return RunOutcome::Refused(e),
    };
    RunOutcome::Ran(out)
}

fn validate_workspace(ws: &Path) -> Result<(), SandboxError> {
    let canon = ws
        .canonicalize()
        .map_err(|e| SandboxError::Io(format!("workspace {}: {e}", ws.display())))?;
    if !canon.is_dir() {
        return Err(SandboxError::Invalid(format!("{} is not a directory", canon.display())));
    }
    // Refuse to sandbox directly in a system directory.
    for forbidden in [
        "/",
        "/etc",
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/root",
        "/proc",
        "/sys",
        "/dev",
    ] {
        let forbidden = Path::new(forbidden);
        if canon == forbidden || (forbidden != Path::new("/") && canon.starts_with(forbidden)) {
            return Err(SandboxError::Invalid(format!(
                "refusing to use system path {} as workspace",
                canon.display()
            )));
        }
    }
    Ok(())
}

fn wait_bounded(
    mut child: std::process::Child,
    budget: Duration,
    started: Instant,
) -> Result<SandboxOutput, SandboxError> {
    let stdout = child.stdout.take()
        .map(|stream| std::thread::spawn(move || drain_bounded(stream)));
    let stderr = child.stderr.take()
        .map(|stream| std::thread::spawn(move || drain_bounded(stream)));
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let (out_buf, out_len) = join_output(stdout)?;
                let (err_buf, err_len) = join_output(stderr)?;
                if out_len > MAX_OUTPUT_BYTES || err_len > MAX_OUTPUT_BYTES {
                    return Err(SandboxError::OutputTooLarge(MAX_OUTPUT_BYTES));
                }
                return Ok(SandboxOutput {
                    stdout: String::from_utf8_lossy(&out_buf).to_string(),
                    stderr: String::from_utf8_lossy(&err_buf).to_string(),
                    exit_code: status.code(),
                    duration_ms: started.elapsed().as_millis(),
                    truncated: false,
                });
            }
            Ok(None) => {
                if started.elapsed() > budget {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = join_output(stdout);
                    let _ = join_output(stderr);
                    return Err(SandboxError::Timeout(budget.as_millis() as u64));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(SandboxError::Io(format!("wait: {e}"))),
        }
    }
}

fn drain_bounded<R: Read>(mut stream: R) -> Result<(Vec<u8>, usize), std::io::Error> {
    let mut retained = Vec::with_capacity(MAX_OUTPUT_BYTES + 1);
    let mut total = 0usize;
    let mut chunk = [0u8; 8 * 1024];
    loop {
        let count = stream.read(&mut chunk)?;
        if count == 0 {
            return Ok((retained, total));
        }
        total = total.saturating_add(count);
        let remaining = (MAX_OUTPUT_BYTES + 1).saturating_sub(retained.len());
        retained.extend_from_slice(&chunk[..count.min(remaining)]);
    }
}

fn join_output(
    reader: Option<std::thread::JoinHandle<Result<(Vec<u8>, usize), std::io::Error>>>,
) -> Result<(Vec<u8>, usize), SandboxError> {
    match reader {
        Some(reader) => reader
            .join()
            .map_err(|_| SandboxError::Io("sandbox output reader panicked".into()))?
            .map_err(|error| SandboxError::Io(format!("read sandbox output: {error}"))),
        None => Ok((Vec::new(), 0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> PathBuf {
        let p = std::env::temp_dir().join("dcai_sandbox_test");
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn rejects_executables_outside_allowlist() {
        let e = SandboxRequest::new("/bin/sh", &["-c".into(), "id".into()], &ws());
        assert!(matches!(e, Err(SandboxError::ExecutableNotAllowed(_))));
        for bad in ["bash", "python3", "curl", "nc", "./payload"] {
            assert!(SandboxRequest::new(bad, &[], &ws()).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn rejects_absolute_paths_outside_workspace() {
        let e = SandboxRequest::new("cat", &["/etc/shadow".into()], &ws());
        match e {
            Err(SandboxError::PathEscaped(p)) => assert!(p.contains("shadow")),
            other => panic!("expected PathEscaped, got {other:?}"),
        }
    }

    #[test]
    fn rejects_parent_traversal() {
        for arg in ["../secret", "../../etc/passwd", "a/../../b"] {
            let r = SandboxRequest::new("cat", &[arg.to_string()], &ws());
            assert!(matches!(r, Err(SandboxError::PathEscaped(_))), "{arg} must be rejected");
        }
    }

    #[test]
    fn rejects_shell_metacharacters() {
        for arg in ["; rm -rf /", "a && b", "$(id)", "`id`", "x | y", "a > b"] {
            let r = SandboxRequest::new("echo", &[arg.to_string()], &ws());
            assert!(matches!(r, Err(SandboxError::PathEscaped(_))), "{arg} must be rejected");
        }
    }

    #[test]
    fn rejects_oversized_requests() {
        let long: String = "a".repeat(MAX_COMMAND_LEN + 1);
        assert!(matches!(
            SandboxRequest::new("echo", &[long], &ws()),
            Err(SandboxError::Invalid(_))
        ));
        let many: Vec<String> = (0..MAX_ARGS + 1).map(|i| format!("a{i}")).collect();
        assert!(matches!(
            SandboxRequest::new("echo", &many, &ws()),
            Err(SandboxError::Invalid(_))
        ));
    }

    #[test]
    fn accepts_relative_paths_inside_workspace() {
        assert!(SandboxRequest::new("cat", &["notes.txt".into()], &ws()).is_ok());
        assert!(SandboxRequest::new("ls", &[".".into()], &ws()).is_ok());
    }

    #[test]
    fn refuses_to_use_system_directory_as_workspace() {
        let r = SandboxRequest::new("ls", &[], Path::new("/etc"));
        assert!(r.is_ok(), "request is valid...");
        match run(&r.unwrap()) {
            RunOutcome::Rejected(SandboxError::Invalid(m)) => assert!(m.contains("refusing")),
            RunOutcome::Refused(_) => { /* backend missing takes precedence is also OK */ }
            _ => panic!("must not run in /etc"),
        }
    }

    /// On a host with no maintained backend the sandbox must refuse, and must
    /// never execute.  This is the security-critical contract.
    #[test]
    fn backend_unavailable_means_no_execution() {
        let probe = probe();
        let req = SandboxRequest::new("echo", &["hello".into()], &ws()).unwrap();
        match (probe, run(&req)) {
            (Err(_), RunOutcome::Refused(e)) => {
                assert!(matches!(e, SandboxError::BackendUnavailable(_)));
            }
            (Err(e), other) => panic!("probe failed but run did not refuse: {e} -> {other:?}"),
            (Ok(b), RunOutcome::Ran(o)) => {
                // A real backend exists: the command genuinely ran inside it.
                assert!(o.exit_code.is_some(), "backend {} produced no exit code", b.describe());
            }
            (Ok(b), RunOutcome::Refused(e)) => panic!("backend {} present but run refused: {e}", b.name),
            (Ok(_), RunOutcome::Rejected(e)) => panic!("unexpected rejection: {e}"),
        }
    }

    #[test]
    fn bubblewrap_mounts_only_the_requested_workspace() {
        if probe().is_err() {
            return;
        }
        let workspace = ws();
        std::fs::write(workspace.join("sandbox-visible.txt"), "workspace only").unwrap();
        let req = SandboxRequest::new("cat", &["sandbox-visible.txt".into()], &workspace).unwrap();
        match run(&req) {
            RunOutcome::Ran(output) => {
                assert_eq!(output.exit_code, Some(0));
                assert_eq!(output.stdout, "workspace only");
            }
            other => panic!("bubblewrap should run the workspace-bound read: {other:?}"),
        }
        let absolute_file = workspace.join("sandbox-visible.txt");
        let req = SandboxRequest::new(
            "cat",
            &[absolute_file.to_string_lossy().into_owned()],
            &workspace,
        )
        .unwrap();
        match run(&req) {
            RunOutcome::Ran(output) => assert_eq!(output.stdout, "workspace only"),
            other => panic!("bubblewrap should remap absolute workspace paths: {other:?}"),
        }

        let outside_path = std::fs::canonicalize("/etc/passwd").unwrap();
        assert!(matches!(
            SandboxRequest::new(
                "cat",
                &[outside_path.to_string_lossy().into_owned()],
                &workspace
            ),
            Err(SandboxError::PathEscaped(_))
        ));
    }

    #[test]
    fn sandbox_output_reader_caps_retained_bytes() {
        let payload = vec![b'x'; MAX_OUTPUT_BYTES + 128];
        let (retained, total) = drain_bounded(std::io::Cursor::new(payload)).unwrap();
        assert_eq!(retained.len(), MAX_OUTPUT_BYTES + 1);
        assert_eq!(total, MAX_OUTPUT_BYTES + 128);
    }

    #[test]
    fn probe_reports_reason_when_unavailable() {
        if let Err(SandboxError::BackendUnavailable(reason)) = probe() {
            assert!(!reason.is_empty(), "must explain why the backend is missing");
        }
    }
}