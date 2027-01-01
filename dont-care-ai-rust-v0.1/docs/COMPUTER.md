# Don't Care AI — Independent Linux Computer

The AI has its own Linux filesystem, terminal, graphical desktop and live
screen stream. It runs applications, executes commands and persists data.
This document describes exactly what works, what does not, and what the
security boundaries actually are.

## Status summary

| Capability | State |
| --- | --- |
| Independent Linux filesystem (Alpine aarch64) | **working, tested** |
| Terminal command execution with exit codes | **working, tested** |
| File create / read / list / delete | **working, tested** |
| Package installation from the environment's own repos | **working, tested** |
| Persistent storage across restarts | **working, tested** |
| Graphical desktop (X11 + fluxbox) | **working, tested** |
| Application launch and rendering | **working, tested** |
| Live VNC screen stream | **working, tested** (loopback only) |
| VNC authentication | **implemented, opt-in** |
| Computer-control API over the environment | **working, tested** |
| Dedicated unprivileged user | **not possible** on this platform |
| Namespace / seccomp isolation | **not available** on this platform |
| Model-driven computer control | **not implemented** — see Limitations |

## Architecture

```
Rust application (src/computer.rs)
        │
        ├── chroot  ──►  /var/minis/workspace/aios/rootfs  (Alpine 3.20.9)
        │                   ├── /bin/sh, apk, busybox (1.36.1)
        │                   ├── /home/ai  (AI's own data, persistent)
        │                   └── its own /etc, /usr, /var
        │
        ├── Xvfb :99  ──►  virtual X server (1024x768x24)
        ├── fluxbox   ──►  window manager
        └── x11vnc    ──►  RFB 3.8 stream on 127.0.0.1:5900
```

The desktop runs on the **host** display stack, not inside the chroot. The
filesystem boundary and the display are separate concerns: commands execute
against the Alpine tree, while GUI applications are host binaries drawing to
the shared X display. This is a deliberate simplification and a real
limitation — see Security model.

## Requirements

- Linux, aarch64, `chroot` available, `curl` for provisioning.
- Keyboard input to `tar`, `chroot`.
- Packages for the desktop: `apk add xvfb fluxbox x11vnc xterm xclock xdotool`

The rootfs is **not** committed to git (12 MB of third-party files). It is
rebuilt reproducibly:

```sh
./aios/setup.sh              # download, SHA-256 verify, extract, configure
./aios/setup.sh --force      # wipe and rebuild (destroys user data)
```

`setup.sh` is idempotent: an existing healthy rootfs is left untouched.

## Startup and shutdown

```sh
./aios/start-desktop.sh start     # X server, window manager, VNC
./aios/start-desktop.sh status    # what is running
./aios/start-desktop.sh stop      # graceful shutdown
```

## Terminal usage

```sh
./target/release/dont-care-ai computer check
./target/release/dont-care-ai computer exec --cmd 'uname -a'
./target/release/dont-care-ai computer exec --cmd 'apk add --no-cache figlet'
./target/release/dont-care-ai computer exec --cmd 'figlet "AI OS"'
```

Commands run inside the chroot with an empty environment except `PATH` and
`DISPLAY`; output, error and exit code are returned. A 30-second default
timeout kills runaway commands.

## File management

```sh
./target/release/dont-care-ai computer write --path home/ai/notes.txt --text 'hello'
./target/release/dont-care-ai computer read  --path home/ai/notes.txt
./target/release/dont-care-ai computer ls    --path home/ai
```

Paths are confined to the rootfs. Absolute host paths, `..` traversal and
NUL bytes are rejected before any filesystem call.

## Desktop and VNC

```sh
./target/release/dont-care-ai computer launch --program /usr/bin/xterm
./target/release/dont-care-ai computer screenshot --out /var/minis/workspace/aios/shot.png
./target/release/dont-care-ai computer vnc --port 5900
```

`screenshot` captures the **actual X root window**, so what you see is what the
desktop really rendered. `vnc` performs a real RFB handshake rather than
checking whether a process exists.

### Enabling VNC authentication

```sh
./aios/start-desktop.sh vnc-passwd
```

Prompts for a password twice, stores it mode-600, and restarts x11vnc with
`-rfbauth`. The server stays bound to loopback.

## Computer-control API

`src/computer.rs` exposes a typed surface, deliberately decoupled from the
model:

| Method | Purpose |
| --- | --- |
| `check()` | verify the rootfs boots, return the OS string |
| `exec(cmd, timeout)` | run a command, return stdout/stderr/exit/duration |
| `write_file` / `read_file` / `list_dir` | file operations confined to the rootfs |
| `remove(path, &Confirmation)` | delete; requires an explicit approval token |
| `launch(program, args)` | start a GUI application on the display |
| `screenshot(path)` | capture the real framebuffer |
| `vnc_alive(port)` | RFB handshake probe |

Destructive operations need a `Confirmation` built with a non-empty reason and
token; there is no default. System directories (`bin`, `etc`, `lib`, `sbin`,
`usr`, `var`, `proc`, `sys`, `dev`) and the root itself cannot be deleted.

## Security model — read this before relying on it

**What this is:** a real filesystem boundary with an audited Rust API.

**What this is not:** a security sandbox.

- `chroot` shares the host kernel. There is no namespace, capability or seccomp
  restriction. A process that escapes the chroot would reach the host.
- Commands run as **root** inside the chroot. No unprivileged uid is available
  because user namespaces are blocked on this platform.
- The X display is shared with the host, so GUI applications are host binaries.
- On the original Android/PRoot device, namespaces are unavailable because its
  kernel blocks `CLONE_NEWUSER`/`CLONE_NEWNS`. Namespace availability must be
  probed on each Linux host; it is not implied by this chroot.

For **untrusted** code, use `src/sandbox.rs`, which probes bubblewrap,
nsjail, or firejail and **refuses to execute when none actually works** — it
never falls back to running on the host. On hosts with bubblewrap and user
namespaces, it mounts the runtime read-only, exposes only the requested
workspace for writes, and unshares the network. Other hosts may still lack a
working backend and will refuse execution.

The AI's computer is for a *trusted* agent operating with a controlled,
auditable interface. Do not run hostile third-party code in it.

## Resource requirements

Measured on an 8-core aarch64 device:

| Component | RSS |
| --- | --- |
| Xvfb | ~3.8 MB |
| fluxbox | ~1.6 MB |
| x11vnc | ~1.0 MB |
| rootfs on disk | ~12 MB |

Negligible against 3.5 GB RAM. VNC bandwidth depends on desktop activity;
idle frames are not re-sent.

## Troubleshooting

**`bad BPE magic` / tokenizer errors** — unrelated to the computer; see the
tokenizer in `src/bpe.rs`.

**`x11vnc: shmget: Function not implemented`** — System V shared memory is
unavailable under PRoot. `start-desktop.sh` passes `-noshm`; if you launch
x11vnc manually you must pass it too.

**`XFCE/terminal: Cannot spawn a message bus without a machine-id`** —
`setup.sh` writes `/etc/machine-id`. Verify it exists non-empty.

**`chroot: can't execute '/bin/sh'`** — the rootfs is incomplete. Re-run
`./aios/setup.sh --force`.

**`unshare: Invalid argument`** — expected; namespaces are unavailable. Do not
attempt to build a namespace sandbox on this platform.

## Verified test results

Run on this device; commands are reproducible.

```
computer check          → NAME="Alpine Linux"      root=/var/minis/workspace/aios/rootfs
computer exec           → Alpine / aarch64 / root,  exit=Some(0) 92ms
inside chroot           → ls /var/minis  →  No such file or directory   (host FS not visible)
apk in rootfs           → 24,059 packages available
figlet installed        → ran inside the rootfs, busybox 1.36.1 (host has 1.37.0)
desktop                 → Xvfb :99 + fluxbox, xterm & xclock render
VNC                     → RFB 003.008 handshake, 1024x768 negotiated
framebuffer liveness    → blank 869 B → xclock 14,479 B (hash changed)
screenshot via CLI      → 11,200 B captured
```

## Limitations

1. **Not a security sandbox** — shared kernel, root inside, no namespaces.
2. **No model-driven control.** The API exists and is tested, but the language
   model is a ~5.8 M-parameter research model in training. It cannot reliably
   emit validated tool calls, and claiming otherwise would be false.
3. **GUI apps are host binaries**, not installed inside the chroot.
4. **VNC is loopback-only by default** and unauthenticated unless
   `vnc-passwd` is run.
5. **aarch64 only.**
6. **No audio, no GPU, single X display.**