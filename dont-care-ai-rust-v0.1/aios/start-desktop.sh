#!/bin/sh
# Start, stop and inspect the AI's graphical desktop.
#
# Provides: an X server (Xvfb), a window manager (fluxbox) and a VNC endpoint
# (x11vnc) attached to that same display.
#
# Usage:
#   ./aios/start-desktop.sh start    [--display :99] [--geometry 1024x768x24]
#   ./aios/start-desktop.sh stop
#   ./aios/start-desktop.sh status
#   ./aios/start-desktop.sh vnc-passwd        # enable VNC authentication
#
# VNC security:
#   By default the server binds to 127.0.0.1 ONLY and uses -nopw, which is safe
#   exactly because it is unreachable from off-host.  Running `vnc-passwd` sets a
#   password file and RESTARTS x11vnc bound to the same loopback address with
#   -rfbauth.  Binding to 0.0.0.0 is never done automatically.
#
# Ports: 5900 + N where N is the display number (:99 -> 5999 offset rule is a
# convention only; this script uses 5900 directly for a single desktop).

set -eu

DISPLAY_NUM=":99"
GEOMETRY="1024x768x24"
VNC_PORT=5900
STATE_DIR="${AIOS_STATE:-/var/minis/workspace/aios}"
MODE="${1:-status}"
shift 2>/dev/null || true

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --display)  DISPLAY_NUM="$2"; shift 2 ;;
        --geometry) GEOMETRY="$2"; shift 2 ;;
        --port)     VNC_PORT="$2"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

mkdir -p "$STATE_DIR"

pidfile() { printf '%s/%s.pid' "$STATE_DIR" "$1"; }

alive() {
    f="$(pidfile "$1")"
    [ -f "$f" ] || return 1
    pid="$(cat "$f" 2>/dev/null || echo)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

need() {
    command -v "$1" >/dev/null 2>&1 || die "$1 not installed (apk add $2)"
}

start() {
    need Xvfb "xvfb"
    need fluxbox "fluxbox"
    need x11vnc "x11vnc"

    if alive xvfb; then
        say "X server already running on $DISPLAY_NUM"
    else
        rm -f "/tmp/.X${DISPLAY_NUM#:}-lock" 2>/dev/null || true
        Xvfb "$DISPLAY_NUM" -screen 0 "$GEOMETRY" > "$STATE_DIR/xvfb.log" 2>&1 &
        echo $! > "$(pidfile xvfb)"
        sleep 2
        alive xvfb || die "X server failed to start; see $STATE_DIR/xvfb.log"
        say "X server started on $DISPLAY_NUM ($GEOMETRY)"
    fi

    export DISPLAY="$DISPLAY_NUM"
    if alive fluxbox; then
        say "window manager already running"
    else
        fluxbox > "$STATE_DIR/fluxbox.log" 2>&1 &
        echo $! > "$(pidfile fluxbox)"
        sleep 1
        say "window manager started"
    fi

    if alive x11vnc; then
        say "VNC already running on :$VNC_PORT"
    else
        # -noshm: System V shared memory is unavailable under PRoot/Android,
        #         and x11vnc exits without it.
        # -localhost: bind to loopback only, never exposed off-host.
        # -nodpms:   the DPMS extension is absent on Xvfb.
        AUTH=""
        if [ -f "$STATE_DIR/vnc.passwd" ]; then
            AUTH="-rfbauth $STATE_DIR/vnc.passwd"
            say "VNC authentication: enabled (password file present)"
        else
            AUTH="-nopw"
            say "VNC authentication: DISABLED (loopback-only). Run 'vnc-passwd' to enable."
        fi
        # shellcheck disable=SC2086
        x11vnc -display "$DISPLAY_NUM" -forever -shared -localhost -rfbport "$VNC_PORT" \
               -noxdamage -nodpms -nossl -noshm $AUTH \
               -o "$STATE_DIR/x11vnc.log" > /dev/null 2>&1 &
        echo $! > "$(pidfile x11vnc)"
        sleep 2
        alive x11vnc || die "x11vnc failed to start; see $STATE_DIR/x11vnc.log"
        say "VNC listening on 127.0.0.1:$VNC_PORT"
    fi

    say ""
    say "desktop ready. Verify with:"
    say "  ./target/release/dont-care-ai computer vnc --port $VNC_PORT"
    say "  ./target/release/dont-care-ai computer screenshot --out $STATE_DIR/desktop.png"
}

stop() {
    for p in x11vnc fluxbox xvfb; do
        f="$(pidfile "$p")"
        if [ -f "$f" ]; then
            pid="$(cat "$f" 2>/dev/null || echo)"
            if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null || true
                say "stopped $p (pid $pid)"
            fi
            rm -f "$f"
        fi
    done
    rm -f "/tmp/.X${DISPLAY_NUM#:}-lock" 2>/dev/null || true
}

status() {
    for p in xvfb fluxbox x11vnc; do
        if alive "$p"; then
            say "$p: running (pid $(cat "$(pidfile "$p")"))"
        else
            say "$p: stopped"
        fi
    done
    if [ -f "$STATE_DIR/vnc.passwd" ]; then
        say "VNC auth: enabled"
    else
        say "VNC auth: disabled (loopback only)"
    fi
    say "display: $DISPLAY_NUM   vnc: 127.0.0.1:$VNC_PORT"
}

vnc_passwd() {
    need x11vnc "x11vnc"
    say "Setting a VNC password for 127.0.0.1:$VNC_PORT"
    say "You will be prompted twice. The password is stored in $STATE_DIR/vnc.passwd"
    x11vnc -storepasswd "$STATE_DIR/vnc.passwd" || die "could not store password"
    chmod 600 "$STATE_DIR/vnc.passwd"
    say "restarting VNC with authentication"
    f="$(pidfile x11vnc)"
    if [ -f "$f" ]; then
        kill "$(cat "$f")" 2>/dev/null || true
        rm -f "$f"
        sleep 1
    fi
    start
}

case "$MODE" in
    start)       start ;;
    stop)        stop ;;
    status)      status ;;
    vnc-passwd)  vnc_passwd ;;
    *)           die "usage: $0 {start|stop|status|vnc-passwd}" ;;
esac