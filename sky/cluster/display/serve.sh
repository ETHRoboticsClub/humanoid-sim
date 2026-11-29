#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$HOME"
xdpyinfo >/dev/null
children=()
cleanup() {
  trap - EXIT TERM INT
  ((${#children[@]} == 0)) || kill "${children[@]}" 2>/dev/null || true
  wait || true
}
trap cleanup EXIT TERM INT
fluxbox &
children+=("$!")
# Xorg lives in the host IPC namespace, so its MIT-SHM segments are not shared.
x11vnc -display "$DISPLAY" -auth "$XAUTHORITY" -forever -shared -noxdamage -noshm \
  -rfbport 5900 -localhost -nopw &
children+=("$!")
websockify --web=/usr/share/novnc 6080 127.0.0.1:5900 &
children+=("$!")
wait -n "${children[@]}"
