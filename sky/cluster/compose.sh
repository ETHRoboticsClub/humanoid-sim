#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/controls.sh"
cd "$CONTROLS_DIR"
# SkyPilot installs the host's uv here; noninteractive SSH omits this PATH entry.
export PATH="$HOME/.local/bin:$PATH"
export ETHRC_ROBOT_DESCRIPTION="${ETHRC_ROBOT_DESCRIPTION:-g1_29dof_with_hand_rev_1_0_description}"
# shellcheck disable=SC1091
source "$HERE/images.sh"
export HSIM_CLUSTER_DIR="$HERE"
export SIM_ENVIRONMENT=${SIM_ENVIRONMENT:-empty}
export HSIM_EMPTY_GANTRY=examples/hangar_gantry.json
# The host's authenticated Xorg and the novnc service own the remote window.
# Do not also start the generic Xvfb/VNC profile on amd64; both publish 6080.
export SIM_WINDOW=0
export TELEOP_HEADSET_BIND=127.0.0.1
# Each robot description has its own Compose project (robot.sh)
# so one robot's volumes and policy library cannot replace another's.
# shellcheck disable=SC1091
source "$HERE/robot.sh"
project_default="$(compose_project_for "$ETHRC_ROBOT_DESCRIPTION")"
exec python3 -I "$CONTROLS_DIR/containers/compose.py" sim-isaac-rtx -p "${COMPOSE_PROJECT_NAME:-$project_default}" \
  -f "$HERE/compose.sim.cloud.yaml" "$@"
