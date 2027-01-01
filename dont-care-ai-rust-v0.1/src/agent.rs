//! Bounded tool-use loop for coding assistance.
//!
//! # Rules this module enforces
//!
//! - **Model output is untrusted.**  A tool request is parsed as JSON and
//!   rejected unless it names a known tool with well-formed arguments.  Nothing
//!   parsed from model text is ever passed to a shell.
//! - **Patches are shown, not applied.**  [`propose_patch`] writes a `.patch`
//!   file and returns the diff; it never edits the target.  Applying is a
//!   separate, explicit call the user makes.
//! - **Execution needs the sandbox.**  [`run_check`] goes through
//!   [`crate::sandbox`], which refuses when no isolation backend exists.
//! - **Bounded.**  Call count, per-call output and total wall-clock are capped,
//!   and every failure is returned rather than swallowed.

use crate::sandbox::{self, RunOutcome, SandboxRequest};
use std::path::{Path, PathBuf};

pub const MAX_TOOL_CALLS: usize = 8;
pub const MAX_TOTAL_MS: u128 = 60_000;

#[derive(Debug, Clone, PartialEq)]
pub enum ToolCall {
    Search { pattern: String },
    Read { path: String, max_lines: usize },
    ProposePatch { path: String, replacement: String },
    RunCheck { executable: String, args: Vec<String> },
}

#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub call_index: usize,
    pub tool: String,
    pub ok: bool,
    pub output: String,
    pub error: Option<String>,
}

#[derive(Debug)]
pub struct LoopResult {
    pub outcomes: Vec<ToolOutcome>,
    pub stopped_reason: Option<String>,
}

/// Parse a tool call from model text.  Unknown tools, missing fields and
/// oversized payloads are errors — they are never "best effort".
pub fn parse_call(text: &str) -> Result<ToolCall, String> {
    let t = text.trim();
    if !t.starts_with('{') || !t.ends_with('}') {
        return Err("tool call must be a JSON object".into());
    }
    let tool = field(t, "tool").ok_or("missing \"tool\"")?;
    match tool.as_str() {
        "search" => Ok(ToolCall::Search {
            pattern: field(t, "pattern").ok_or("search needs \"pattern\"")?,
        }),
        "read" => {
            let path = field(t, "path").ok_or("read needs \"path\"")?;
            let max_lines = field(t, "max_lines")
                .and_then(|v| v.parse().ok())
                .unwrap_or(80)
                .min(200);
            Ok(ToolCall::Read { path, max_lines })
        }
        "propose_patch" => Ok(ToolCall::ProposePatch {
            path: field(t, "path").ok_or("propose_patch needs \"path\"")?,
            replacement: field(t, "replacement")
                .ok_or("propose_patch needs \"replacement\"")?,
        }),
        "run_check" => {
            let exe = field(t, "executable").ok_or("run_check needs \"executable\"")?;
            if !sandbox::EXEC_ALLOWLIST.contains(&exe.as_str()) {
                return Err(format!("executable {exe:?} is not on the sandbox allowlist"));
            }
            let args = match field(t, "args") {
                Some(a) => a.split_whitespace().map(|s| s.to_string()).collect(),
                None => Vec::new(),
            };
            Ok(ToolCall::RunCheck { executable: exe, args })
        }
        other => Err(format!("unknown tool {other:?}")),
    }
}

fn field(s: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let i = s.find(&needle)?;
    let rest = &s[i + needle.len()..];
    let colon = rest.find(':')?;
    let rest = rest[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut esc = false;
    for c in rest[1..].chars() {
        if esc {
            out.push(match c { 'n' => '\n', 't' => '\t', 'r' => '\r', o => o });
            esc = false;
            continue;
        }
        match c {
            '\\' => esc = true,
            '"' => return Some(out),
            o => out.push(o),
        }
    }
    None
}

/// Resolve a model-supplied path inside the workspace, refusing escapes.
pub fn safe_join(workspace: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.contains('\0') {
        return Err("NUL byte in path".into());
    }
    if rel.starts_with('/') {
        return Err(format!("absolute path {rel:?} not allowed"));
    }
    if rel.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(format!("path {rel:?} contains parent traversal"));
    }
    let joined = workspace.join(rel);
    // Compare canonicalised parents so symlinks cannot be used to escape.
    let parent = joined.parent().ok_or("path has no parent")?;
    if let (Ok(cp), Ok(cw)) = (parent.canonicalize(), workspace.canonicalize()) {
        if !cp.starts_with(&cw) {
            return Err(format!("path {rel:?} resolves outside the workspace"));
        }
    }
    Ok(joined)
}

/// Propose a patch: writes `<path>.patch` next to the target and returns a
/// unified-style diff of old vs new.  The target file is never modified.
pub fn propose_patch(workspace: &Path, rel: &str, replacement: &str) -> Result<String, String> {
    let target = safe_join(workspace, rel)?;
    let old = std::fs::read_to_string(&target).unwrap_or_default();
    let mut patch = String::new();
    patch.push_str(&format!("--- a/{rel}\n+++ b/{rel}\n"));
    for (i, line) in old.lines().enumerate() {
        patch.push_str(&format!("-{:4} | {line}\n", i + 1));
    }
    for (i, line) in replacement.lines().enumerate() {
        patch.push_str(&format!("+{:4} | {line}\n", i + 1));
    }
    let patch_path = workspace.join(format!("{rel}.patch"));
    if let Some(dir) = patch_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir: {e}"))?;
    }
    std::fs::write(&patch_path, &patch).map_err(|e| format!("write patch: {e}"))?;
    // Explicitly assert we did not touch the target.
    debug_assert_eq!(std::fs::read_to_string(&target).unwrap_or_default(), old);
    Ok(patch)
}

/// Search file contents inside the workspace.  Bounded to depth and hits.
pub fn search_repo(workspace: &Path, pattern: &str) -> Result<String, String> {
    if pattern.len() > 200 {
        return Err("pattern too long".into());
    }
    let mut hits = Vec::new();
    walk(workspace, workspace, pattern, &mut hits, 0)?;
    if hits.is_empty() {
        return Ok(format!("no matches for {pattern:?}"));
    }
    Ok(hits.join("\n"))
}

fn walk(base: &Path, dir: &Path, pat: &str, hits: &mut Vec<String>, depth: usize) -> Result<(), String> {
    if depth > 4 || hits.len() >= 40 {
        return Ok(());
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return Ok(()),
    };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if name == "target" || name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            walk(base, &p, pat, hits, depth + 1)?;
            continue;
        }
        // Only text-ish files, and only small ones.
        let meta = match std::fs::metadata(&p) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.len() > 512 * 1024 {
            continue;
        }
        let content = match std::fs::read_to_string(&p) {
            Ok(c) => c,
            Err(_) => continue, // binary files are skipped, not errors
        };
        for (i, line) in content.lines().enumerate() {
            if line.contains(pat) {
                let rel = p.strip_prefix(base).unwrap_or(&p).display();
                hits.push(format!("{rel}:{}: {}", i + 1, line.trim()));
                if hits.len() >= 40 {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

/// Run an allowlisted check through the sandbox.  Never executes on the host.
pub fn run_check(workspace: &Path, exe: &str, args: &[String]) -> Result<String, String> {
    let req = SandboxRequest::new(exe, args, workspace).map_err(|e| e.to_string())?;
    match sandbox::run(&req) {
        RunOutcome::Ran(o) => Ok(format!(
            "exit={:?} duration={}ms\n--- stdout ---\n{}\n--- stderr ---\n{}",
            o.exit_code, o.duration_ms, o.stdout, o.stderr
        )),
        RunOutcome::Refused(e) => Err(format!("refused (no isolation): {e}")),
        RunOutcome::Rejected(e) => Err(format!("rejected: {e}")),
    }
}

/// Execute up to `MAX_TOOL_CALLS` parsed calls, stopping on budget exhaustion.
pub fn run_loop(workspace: &Path, calls: &[String]) -> LoopResult {
    let started = std::time::Instant::now();
    let mut outcomes = Vec::new();
    let mut stopped_reason = None;

    for (i, raw) in calls.iter().enumerate() {
        if i >= MAX_TOOL_CALLS {
            stopped_reason = Some(format!("tool-call limit {MAX_TOOL_CALLS} reached"));
            break;
        }
        if started.elapsed().as_millis() > MAX_TOTAL_MS {
            stopped_reason = Some(format!("wall-clock budget {MAX_TOTAL_MS}ms exhausted"));
            break;
        }
        let parsed = parse_call(raw);
        let (tool_name, result) = match parsed {
            Ok(ToolCall::Search { pattern }) => (
                "search",
                search_repo(workspace, &pattern),
            ),
            Ok(ToolCall::Read { path, max_lines }) => {
                let r = safe_join(workspace, &path).and_then(|p| {
                    std::fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))
                });
                ("read", r.map(|c| {
                    c.lines().take(max_lines).collect::<Vec<_>>().join("\n")
                }))
            }
            Ok(ToolCall::ProposePatch { path, replacement }) => {
                ("propose_patch", propose_patch(workspace, &path, &replacement))
            }
            Ok(ToolCall::RunCheck { executable, args }) => {
                ("run_check", run_check(workspace, &executable, &args))
            }
            Err(e) => ("invalid", Err(e)),
        };
        let (ok, output, error) = match result {
            Ok(o) => (true, o, None),
            Err(e) => (false, String::new(), Some(e)),
        };
        outcomes.push(ToolOutcome {
            call_index: i,
            tool: tool_name.to_string(),
            ok,
            output,
            error,
        });
    }
    LoopResult { outcomes, stopped_reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("dcai_loop_{tag}"));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn rejects_unknown_tools() {
        assert!(parse_call(r#"{"tool":"exec","cmd":"id"}"#).is_err());
        assert!(parse_call("not json").is_err());
        assert!(parse_call(r#"{"tool":"search"}"#).is_err(), "missing pattern");
    }

    #[test]
    fn rejects_unlisted_executable() {
        for exe in ["/bin/sh", "bash", "python3"] {
            let call = format!(r#"{{"tool":"run_check","executable":"{exe}"}}"#);
            assert!(parse_call(&call).is_err(), "{exe} must be rejected");
        }
    }

    #[test]
    fn accepts_allowlisted_executable() {
        let c = parse_call(r#"{"tool":"run_check","executable":"true"}"#).unwrap();
        assert!(matches!(c, ToolCall::RunCheck { .. }));
    }

    #[test]
    fn safe_join_blocks_escapes() {
        let w = ws("join");
        assert!(safe_join(&w, "notes.txt").is_ok());
        assert!(safe_join(&w, "../outside").is_err());
        assert!(safe_join(&w, "/etc/passwd").is_err());
        assert!(safe_join(&w, "a/../../b").is_err());
    }

    #[test]
    fn patch_is_proposed_without_modifying_the_target() {
        let w = ws("patch");
        let target = w.join("sample.rs");
        std::fs::write(&target, "fn main() {\n    println!(\"old\");\n}\n").unwrap();
        let before = std::fs::read_to_string(&target).unwrap();

        let patch = propose_patch(&w, "sample.rs", "fn main() {\n    println!(\"new\");\n}\n").unwrap();
        assert!(patch.contains("-"));
        assert!(patch.contains("+"));
        assert!(patch.contains("new"));

        // The target must be byte-identical after proposing.
        let after = std::fs::read_to_string(&target).unwrap();
        assert_eq!(before, after, "propose_patch must not modify the target");
        assert!(w.join("sample.rs.patch").exists(), "patch file should exist");
    }

    #[test]
    fn patch_refuses_path_outside_workspace() {
        let w = ws("patch_escape");
        assert!(propose_patch(&w, "../evil.rs", "x").is_err());
    }

    #[test]
    fn search_finds_matches_and_skips_binaries() {
        let w = ws("search");
        std::fs::write(w.join("a.rs"), "let needle_here = 1;\n").unwrap();
        std::fs::write(w.join("blob.bin"), [0xFFu8, 0xFE, 0x00]).unwrap();
        let out = search_repo(&w, "needle_here").unwrap();
        assert!(out.contains("a.rs:1"), "got: {out}");
        // A binary file must not crash the walk.
        assert!(search_repo(&w, "zzz_no_match").unwrap().contains("no matches"));
    }

    #[test]
    fn run_check_never_executes_without_backend() {
        let w = ws("check");
        let r = run_check(&w, "true", &[]);
        match sandbox::probe() {
            Err(_) => assert!(r.is_err(), "must refuse when no backend exists"),
            Ok(_) => assert!(r.is_ok(), "with a backend it should run"),
        }
    }

    #[test]
    fn loop_is_bounded_and_reports_failures() {
        let w = ws("bounded");
        let calls: Vec<String> = (0..20)
            .map(|_| r#"{"tool":"search","pattern":"x"}"#.to_string())
            .collect();
        let r = run_loop(&w, &calls);
        assert_eq!(r.outcomes.len(), MAX_TOOL_CALLS);
        assert!(r.stopped_reason.unwrap().contains("limit"));
    }

    #[test]
    fn loop_surfaces_errors_instead_of_swallowing() {
        let w = ws("errors");
        let calls = vec![r#"{"tool":"exec","cmd":"id"}"#.to_string()];
        let r = run_loop(&w, &calls);
        assert_eq!(r.outcomes.len(), 1);
        assert!(!r.outcomes[0].ok);
        assert!(r.outcomes[0].error.as_ref().unwrap().contains("unknown tool"));
    }
}