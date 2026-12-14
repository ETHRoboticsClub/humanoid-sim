#!/usr/bin/env bash
# Separate connections keep bulk viewing out of the API and headset TCP streams.
set -euo pipefail
mode=${1:-view}
cluster=${SKY_CLUSTER:?Set SKY_CLUSTER to the instance SSH alias or user@host}
options=(-N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=10
  -o ServerAliveCountMax=3 -o ControlMaster=no -o ControlPath=none)
headset_port=63901
case "$mode" in
view | check)
  api=()
  viewer=()
  for port in 8082 8083; do
    api+=(-L "127.0.0.1:$port:127.0.0.1:$port")
  done
  for port in 6080 9090 9876; do
    viewer+=(-L "127.0.0.1:$port:127.0.0.1:$port")
  done
  if [[ "$mode" == check && -n "${2:-}" ]]; then
    viewer+=(-L "$2:$headset_port:127.0.0.1:$headset_port")
  fi
  # A lost or refused forward ends the group; never leave partial connectivity.
  # Python provides the same wait-for-any behavior on Linux and macOS, whose
  # system Bash still lacks `wait -n`.
  exec python3 - "$mode" "$cluster" "${options[@]}" --api "${api[@]}" --viewer "${viewer[@]}" <<'PY'
import signal
import socket
import subprocess
import sys
import time

mode, cluster = sys.argv[1:3]
api_marker = sys.argv.index("--api")
viewer_marker = sys.argv.index("--viewer")
options = sys.argv[3:api_marker]
api = sys.argv[api_marker + 1:viewer_marker]
viewer = sys.argv[viewer_marker + 1:]
if mode == 'check':
    for forward in (*api[1::2], *viewer[1::2]):
        host, port, _, _ = forward.split(':')
        with socket.socket() as listener:
            try:
                listener.bind((host, int(port)))
            except OSError as error:
                raise SystemExit(
                    f'Cannot bind {host}:{port}: {error}. '
                    'Stop the previous tunnel (Ctrl-C in that terminal), then run up or connect again.'
                )
    raise SystemExit(0)
processes = [
    subprocess.Popen(["ssh", *options, *forwards, cluster])
    for forwards in (api, viewer)
]


def shutdown(status: int) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    raise SystemExit(status)


signal.signal(signal.SIGTERM, lambda *_: shutdown(143))
signal.signal(signal.SIGINT, lambda *_: shutdown(130))
while True:
    for process in processes:
        if (status := process.poll()) is not None:
            shutdown(status)
    time.sleep(0.1)
PY
  ;;
pico)
  hotspot=${2:?usage: tunnel.sh pico HOTSPOT_IP}
  python3 - "$hotspot" <<'PY'
import ipaddress
import sys

address = ipaddress.IPv4Address(sys.argv[1])
if address.is_unspecified or address.is_loopback or address.is_multicast:
    raise SystemExit("Use the PC's Wi-Fi hotspot IPv4 address, reachable from the PICO.")
PY
  # XRT tracking is plaintext here; compress it before the WAN link.
  options+=(-C -g -L "$hotspot:$headset_port:127.0.0.1:$headset_port")
  ;;
*)
  echo 'usage: tunnel.sh view | pico HOTSPOT_IP | check [HOTSPOT_IP]' >&2
  exit 2
  ;;
esac
exec ssh "${options[@]}" "$cluster"
