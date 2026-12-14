#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/controls.sh"
cd "$CONTROLS_DIR"
# shellcheck disable=SC1091
source "$HERE/images.sh"
for ref in "$ETHRC_IMAGE" "$ETHRC_TELEOP_IMAGE" "$HSIM_IMAGE" "$HSIM_KIT_IMAGE" "$ETHRC_NOVNC_IMAGE"; do
  if [[ "$ref" == *@* ]]; then
    echo "build.sh requires image tags, not digests: $ref; use compose.sh pull for published images." >&2
    exit 2
  fi
done
bash containers/images/build.sh simulation-gpu "$ETHRC_IMAGE"
docker run --rm --gpus all "$ETHRC_IMAGE" \
  python3 containers/images/check-sim-gpu.py
bash containers/images/build.sh teleop "$ETHRC_TELEOP_IMAGE"
# The simulator Controls pins, as the local sim stack runs it.
(
  cd third_party/humanoid-sim
  docker build -t "$HSIM_IMAGE" -f docker/Dockerfile .
  docker build -t "$HSIM_KIT_IMAGE" -f docker/Dockerfile.kit \
    --build-arg "BASE_IMAGE=$HSIM_IMAGE" .
)
docker build -t "$ETHRC_NOVNC_IMAGE" "$HERE/display"
