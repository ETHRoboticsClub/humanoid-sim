#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sudo apt-get install -y --no-install-recommends vulkan-tools
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" -eq 1 ]] || {
  echo 'This display deployment expects exactly one NVIDIA GPU.' >&2
  exit 1
}
sudo install -d -m 0755 /etc/ethrc-sim /var/lib/ethrc-sim/display
sudo install -m 0644 "$HERE/xorg.conf" /etc/ethrc-sim/xorg.conf
sudo install -m 0644 "$HERE/ethrc-sim-display.service" /etc/systemd/system/
if ! sudo test -s /var/lib/ethrc-sim/display/Xauthority; then
  sudo touch /var/lib/ethrc-sim/display/Xauthority
  sudo chmod 0600 /var/lib/ethrc-sim/display/Xauthority
  # FamilyWild permits the same cookie from the renderer's container hostname.
  temporary=$(mktemp)
  trap 'rm -f "$temporary"' EXIT
  xauth -f "$temporary" add :99 . "$(openssl rand -hex 16)"
  xauth -f "$temporary" nlist :99 | sed 's/^..../ffff/' |
    sudo xauth -f /var/lib/ethrc-sim/display/Xauthority nmerge -
fi
sudo systemctl daemon-reload
sudo systemctl enable --now ethrc-sim-display.service
for _ in {1..30}; do
  if sudo env DISPLAY=:99 XAUTHORITY=/var/lib/ethrc-sim/display/Xauthority \
    xdpyinfo >/dev/null 2>&1; then
    echo 'NVIDIA Xorg is reachable on :99; verify Kit Vulkan presentation separately.'
    exit 0
  fi
  sleep 1
done
sudo journalctl -u ethrc-sim-display.service --no-pager -n 40
exit 1
