#!/usr/bin/env bash
# Prepare the cloud GPU images and display; service startup remains explicit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode=${1:-build}
if [[ $# -gt 1 || "$mode" != build && "$mode" != pull ]]; then
  echo 'usage: setup.sh [build|pull]' >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$HERE/controls.sh"

if [[ "$mode" == build ]]; then
  bash "$HERE/build.sh"
  # Envoy is a pinned upstream image, not produced by the application build.
  bash "$HERE/compose.sh" pull --policy missing
else
  # Pull is explicit: local default tags are not published release references.
  for name in ETHRC_IMAGE ETHRC_TELEOP_IMAGE HSIM_IMAGE HSIM_KIT_IMAGE ETHRC_NOVNC_IMAGE; do
    if [[ -z "${!name:-}" ]]; then
      echo "setup.sh pull requires $name to name a published image." >&2
      exit 2
    fi
  done
  # shellcheck disable=SC1091
  source "$HERE/images.sh"
  bash "$HERE/compose.sh" pull
  docker run --rm --gpus all "$ETHRC_IMAGE" python3 containers/images/check-sim-gpu.py
fi
bash "$HERE/display/setup.sh"
echo "Images and display prepared. Start services with: CONTROLS_DIR=$CONTROLS_DIR bash $HERE/compose.sh up -d --no-build --pull never"
