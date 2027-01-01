#!/bin/sh
# Provision the AI's independent Linux filesystem.
#
# The rootfs is deliberately NOT committed to git: it is ~12 MB of third-party
# Alpine distribution files with their own licences, and committing it would
# duplicate what Alpine already publishes.  This script rebuilds it
# reproducibly from the official source, verifying the published SHA-256.
#
# Usage:
#   ./aios/setup.sh              # provision into the default location
#   AIOS_ROOT=/path ./aios/setup.sh
#   ./aios/setup.sh --force      # wipe and re-extract
#
# Idempotent: if the rootfs already exists and passes the health check, the
# script exits without touching it, so re-running never destroys user data.

set -eu

ALPINE_VERSION="3.20.9"
ALPINE_BRANCH="v3.20"
ARCH="aarch64"
TARBALL="alpine-minirootfs-${ALPINE_VERSION}-${ARCH}.tar.gz"
URL="https://dl-cdn.alpinelinux.org/alpine/${ALPINE_BRANCH}/releases/${ARCH}/${TARBALL}"
# Published alongside the release; see the .sha256 file at the same URL path.
SHA256="7e8b4adbf33b1363b90b50e614bbe7bf3d2c8863f9f1718cbc65a883b27c2f43"

ROOT="${AIOS_ROOT:-/var/minis/workspace/aios/rootfs}"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# ---- preflight ----------------------------------------------------------
[ "$(uname -s)" = "Linux" ] || die "this sandbox targets Linux; found $(uname -s)"
[ "$(uname -m)" = "aarch64" ] || die "this sandbox targets aarch64; found $(uname -m)"
command -v chroot >/dev/null 2>&1 || die "chroot not found; cannot provide a filesystem boundary"
command -v curl   >/dev/null 2>&1 || die "curl not found"

# ---- skip if already provisioned ---------------------------------------
if [ "$FORCE" -eq 0 ] && [ -x "$ROOT/bin/sh" ]; then
    if chroot "$ROOT" /bin/sh -c 'test -f /etc/os-release' 2>/dev/null; then
        say "rootfs already provisioned at $ROOT (use --force to rebuild)"
        chroot "$ROOT" /bin/sh -c 'head -1 /etc/os-release'
        exit 0
    fi
    say "existing rootfs at $ROOT is incomplete; rebuilding"
fi

if [ "$FORCE" -eq 1 ] && [ -d "$ROOT" ]; then
    say "removing $ROOT (--force)"
    rm -rf "$ROOT"
fi

# ---- download & verify --------------------------------------------------
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT INT TERM

say "downloading $TARBALL"
curl -fsSL --max-time 300 "$URL" -o "$TMP/$TARBALL" || die "download failed: $URL"

say "verifying SHA-256"
if command -v sha256sum >/dev/null 2>&1; then
    GOT="$(sha256sum "$TMP/$TARBALL" | cut -d' ' -f1)"
else
    GOT="$(busybox sha256sum "$TMP/$TARBALL" | cut -d' ' -f1)"
fi
if [ "$GOT" != "$SHA256" ]; then
    die "checksum mismatch
  expected $SHA256
  got      $GOT
Refusing to extract an unverified rootfs."
fi
say "checksum ok"

# ---- extract ------------------------------------------------------------
say "extracting into $ROOT"
mkdir -p "$ROOT"
tar xzf "$TMP/$TARBALL" -C "$ROOT" || die "extraction failed"

# ---- minimal working configuration -------------------------------------
# A machine-id is required by dbus and several X applications; without it
# xfce4-terminal and friends fail to start.
if [ ! -s "$ROOT/etc/machine-id" ]; then
    printf '0123456789abcdef0123456789abcdef\n' > "$ROOT/etc/machine-id"
fi
mkdir -p "$ROOT/var/lib/dbus"
[ -s "$ROOT/var/lib/dbus/machine-id" ] || cp "$ROOT/etc/machine-id" "$ROOT/var/lib/dbus/machine-id"

# DNS: the extracted rootfs ships no resolv.conf.
if [ ! -s "$ROOT/etc/resolv.conf" ]; then
    printf 'nameserver 1.1.1.1\nnameserver 8.8.8.8\n' > "$ROOT/etc/resolv.conf"
fi

mkdir -p "$ROOT/home/ai"

# ---- health check -------------------------------------------------------
say "verifying the environment boots"
chroot "$ROOT" /bin/sh -c 'head -1 /etc/os-release' || die "rootfs does not execute"
chroot "$ROOT" /bin/sh -c 'apk --version' >/dev/null 2>&1 \
    || say "warning: apk not runnable; package installation may need network setup"

say ""
say "provisioned: $ROOT"
say "next:"
say "  ./target/release/dont-care-ai computer check"
say "  ./target/release/dont-care-ai computer exec --cmd 'uname -a'"
say "  ./aios/start-desktop.sh   # X server, window manager and VNC"