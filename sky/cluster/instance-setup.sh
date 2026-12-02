#!/usr/bin/env bash
# Prepare and start the cloud simulation from this committed checkout and the committed CONTROLS_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 0 ]] || {
  echo 'usage: instance-setup.sh' >&2
  exit 2
}
# shellcheck disable=SC1091
source "$HERE/controls.sh"
cd "$CONTROLS_DIR"
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source "$HERE/robot.sh"
project="$(compose_project_for "${ETHRC_ROBOT_DESCRIPTION:-}")"
project=${COMPOSE_PROJECT_NAME:-$project}
# Cold asset/kernel compilation can take several minutes; this bounds startup, not control.
startup_timeout_s=${CLOUD_START_TIMEOUT_S:-900}
[[ "$startup_timeout_s" =~ ^[1-9][0-9]*$ ]] || {
  echo 'Invalid CLOUD_START_TIMEOUT_S' >&2
  exit 2
}

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" -eq 1 ]] || {
  echo 'The cloud display setup requires exactly one NVIDIA GPU.' >&2
  exit 1
}
mkdir -p "$HOME/ethrc-deployment" "$CONTROLS_DIR/.work/cloud"
exec 9>"$HOME/ethrc-deployment/setup.lock"
flock -n 9 || {
  echo 'Another instance setup is running.' >&2
  exit 1
}

# shellcheck disable=SC1091
source "$HERE/images.sh"
images=("$ETHRC_IMAGE" "$ETHRC_TELEOP_IMAGE" "$HSIM_IMAGE" "$HSIM_KIT_IMAGE" "$ETHRC_NOVNC_IMAGE")
prepared="$CONTROLS_DIR/.work/cloud/prepared"
signature() {
  git rev-parse HEAD &&
    git -C "$HERE" rev-parse HEAD &&
    nvidia-smi --query-gpu=uuid,driver_version --format=csv,noheader &&
    docker image inspect --format '{{.Id}}' "${images[@]}"
}
check_source() {
  [[ -z "$(git status --porcelain --untracked-files=all)" && -z "$(git -C "$HERE" status --porcelain --untracked-files=all)" ]] || {
    echo 'Use clean committed Controls and humanoid-sim checkouts for deployment.' >&2
    exit 1
  }
  bash containers/images/check-submodule-pins.sh
}
prepared_matches() {
  [[ -f "$prepared" ]] && signature >"$prepared.current" && cmp -s "$prepared" "$prepared.current"
}

# Do not run package installs, image builds or GPU probes beside an active controller.
already_running=false
if docker info >/dev/null 2>&1 && [[ -n "$(docker ps -q --filter "label=com.docker.compose.project=$project")" ]]; then
  already_running=true
  check_source
  prepared_matches || {
    echo 'A simulation is running with a different or unrecorded setup. Stop it from its checkout with sky/cluster/compose.sh down before updating.' >&2
    exit 1
  }
else
  bash "$HERE/bootstrap.sh"
  if ! docker info >/dev/null 2>&1; then
    if id -nG | tr ' ' '\n' | grep -qx docker; then
      echo 'Docker is still inaccessible with the docker group; inspect the daemon/socket.' >&2
      exit 1
    fi
    # Activate the newly installed group without requiring logout or running builds as root.
    flock -u 9
    exec sg docker -c "$(printf '%q ' bash "$HERE/instance-setup.sh")"
  fi
  if ! command -v uv >/dev/null; then
    # Install the same pinned uv binary used by the application image.
    uv_image=$(sed -n 's/^ARG UV_IMAGE=//p' containers/images/Dockerfile)
    [[ "$uv_image" == *@sha256:* ]] || {
      echo 'Missing pinned UV_IMAGE' >&2
      exit 1
    }
    uv_container=$(docker create "$uv_image" /uv)
    trap 'docker rm "$uv_container" >/dev/null' EXIT
    mkdir -p "$HOME/.local/bin"
    docker cp "$uv_container:/uv" "$HOME/.local/bin/uv"
    chmod 755 "$HOME/.local/bin/uv"
    docker rm "$uv_container" >/dev/null
    trap - EXIT
  fi
  check_source
  if ! prepared_matches; then
    bash "$HERE/setup.sh" build
    signature >"$prepared.pending"
    mv "$prepared.pending" "$prepared"
  else
    bash "$HERE/display/setup.sh"
  fi
fi

systemctl is-active --quiet ethrc-sim-display.service
if "$already_running"; then
  echo 'Reusing the running simulation; reconciling mounts and the Robot API with this setup env.'
else
  bash "$HERE/compose.sh" up -d --no-build --pull never --wait --wait-timeout "$startup_timeout_s"
fi
# Always reconcile: a reused stack may still be missing HF_TOKEN_DIR or a newly
# copied policy bundle. Compose recreates only services whose config changed;
# ETHRC_RECREATE_ROBOT_API forces the API so policy_checkpoints is rescanned.
bash "$HERE/compose.sh" up -d --no-build --pull never --wait --wait-timeout "$startup_timeout_s"
if [[ -n "${ETHRC_RECREATE_ROBOT_API:-}" ]]; then
  bash "$HERE/compose.sh" up -d --no-build --pull never --force-recreate --wait --wait-timeout "$startup_timeout_s" robot-api
fi
bash "$HERE/compose.sh" ps -a
if [[ -n "${HF_TOKEN_DIR:-}" && "$HF_TOKEN_DIR" != *no-hf-token* ]]; then
  bash "$HERE/compose.sh" exec -T robot-api \
    /opt/ethrc/repository/containers/images/entrypoint.sh python3 - <<'PY'
import os
token = "/run/secrets/huggingface/token"
if not os.path.isfile(token) or os.path.getsize(token) == 0:
    raise SystemExit(
        "Hugging Face token is not mounted in robot-api at /run/secrets/huggingface/token. "
        "HF_TOKEN_DIR was set for this setup; fix the mount and run up again."
    )
print("Hugging Face token is mounted for dataset publish.")
PY
fi
bash "$HERE/compose.sh" exec -T robot-api \
  /opt/ethrc/repository/containers/images/entrypoint.sh python3 - <<'PY'
import grpc
from ethrc.robot.v1alpha1 import robot_pb2 as R, robot_pb2_grpc as RG

# Allow the API's identity discovery to finish after container startup.
API_START_TIMEOUT_S = 60
with grpc.insecure_channel('127.0.0.1:50051') as channel:
    robot = RG.RobotServiceStub(channel).GetRobot(R.GetRobotRequest(), timeout=API_START_TIMEOUT_S, wait_for_ready=True).robot
    if robot.backend_kind != R.BACKEND_KIND_SIMULATION:
        raise SystemExit('The API did not identify a simulation.')
    print(f'Simulation API responds: {robot.target.robot_id}; schema: {robot.schema_revision}')
PY
echo 'Simulation API is reachable. Inspect policy readiness and tracking in the WebUI before operating.'
