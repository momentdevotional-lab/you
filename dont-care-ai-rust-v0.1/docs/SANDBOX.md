# Untrusted command sandbox

The trusted live Linux computer is a separate chroot integration. Do not use
that chroot to run hostile generated code: it shares the host kernel and is not
the command sandbox.

`src/sandbox.rs` runs only fixed allowlisted executables. It probes an
isolation backend before every run and refuses to spawn the requested command
if no backend works. Bubblewrap is preferred when available:

- User, mount, PID, IPC, UTS, and network namespaces are unshared.
- `/usr`, `/lib`, and `/lib64` (when present) are mounted read-only; `/proc`
  and `/dev` are private, and `/tmp` is a new temporary filesystem.
- Only the requested workspace is mounted writable at `/workspace`. Relative
  paths resolve there; absolute workspace paths are remapped into it.
- The command runs without inherited environment variables. Execution has a
  wall-clock deadline and output is capped at 64 KiB per stream.
- Shell metacharacters, non-allowlisted programs, and paths outside the
  workspace are rejected before execution.

Bubblewrap requires Linux user/mount namespaces. The probe executes a
representative command, so an installed binary alone does not count as a
working backend. On Android/PRoot and other hosts where namespaces are blocked,
the sandbox continues to fail closed. It never falls back to host execution.

This is not a hardened multi-tenant execution service: it relies on the host
kernel and does not set cgroup memory, CPU, or process-count limits. Keep the
allowlist narrow and do not treat namespace isolation as protection from
kernel vulnerabilities.

Run the focused verification with:

```sh
cargo test --release sandbox::tests
```
