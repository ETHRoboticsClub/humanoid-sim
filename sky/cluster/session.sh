#!/usr/bin/env bash
# Start one robot's Isaac simulation on its own SkyPilot cluster.
# Recording and Hugging Face publish stay in the WebUI. That is the same
# dataset flow teleop already uses, and it is the same flow for every policy.
# This command does not Arm, start a policy, or start teleoperation.
#
#   session.sh sky --robot v1_description
#   session.sh up --robot v1_description
#   session.sh up --robot g1_29dof_with_hand_rev_1_0_description --policy DIR
#   session.sh connect --robot DESCRIPTION
#   session.sh stop --robot DESCRIPTION
#   session.sh plan --robot DESCRIPTION [--policy DIR]
#
# Start the cluster yourself with the command `sky` prints. `up` uses that
# running cluster and deploys the committed revision, so local uncommitted
# files do not change what the instance runs. up and stop deploy or address the
# Controls checkout CONTROLS_DIR names, beside this humanoid-sim checkout. --policy copies that bundle into
# the library before the stack starts. Omit it for teleop, or for a policy you
# register from the WebUI. Any bundle with policy.pt and deploy.yaml is accepted.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM="$(cd "$HERE/../.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/robot.sh"
# shellcheck disable=SC1091
source "$HERE/deploy-root.sh"

usage() {
  echo "usage: session.sh sky|up|connect|stop|plan --robot DESCRIPTION [--policy DIR] [--cluster NAME]" >&2
  exit 2
}

token_file() {
  if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
    printf '%s\n' "$HF_TOKEN_FILE"
    return
  fi
  local candidate
  for candidate in "$HOME/.config/ethrc/huggingface/token" "$HOME/.cache/huggingface/token"; do
    if [[ -s "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return
    fi
  done
  echo "No Hugging Face token at ~/.config/ethrc/huggingface/token or ~/.cache/huggingface/token." >&2
  exit 1
}

require_sky() {
  command -v sky >/dev/null || {
    echo "sky is not on PATH." >&2
    exit 1
  }
  sky status >/dev/null || {
    echo "sky status failed (above); if SkyPilot is not logged in, run: sky api login -e https://sky.ethrobotics.ch" >&2
    exit 1
  }
}

require_policy() {
  [[ -z "$POLICY" ]] && return
  [[ -f "$POLICY/policy.pt" && -f "$POLICY/deploy.yaml" ]] || {
    echo "$POLICY must contain policy.pt and deploy.yaml." >&2
    exit 1
  }
}

cluster_status() {
  # sky status columns are NAME INFRA RESOURCES STATUS ... RESOURCES has spaces and
  # STATUS is colorized, so read the STATUS header column rather than field 2.
  local table
  table="$(sky status --refresh "$CLUSTER")" || {
    echo "sky status --refresh $CLUSTER failed (above)." >&2
    return 1
  }
  SKY_STATUS_TABLE="$table" python3 - "$CLUSTER" <<'PY'
import os, re, sys

cluster = sys.argv[1]
text = re.sub(r"\x1b\[[0-9;]*m", "", os.environ.get("SKY_STATUS_TABLE", ""))
lines = [line.rstrip("\n") for line in text.splitlines()]
header = next(
    (
        line
        for line in lines
        if re.search(r"(^|\s)NAME(\s|$)", line)
        and re.search(r"(^|\s)STATUS(\s|$)", line)
    ),
    None,
)
if header is None:
    raise SystemExit(0)
starts = {match.group(): match.start() for match in re.finditer(r"\S+", header)}
if "NAME" not in starts or "STATUS" not in starts:
    raise SystemExit(0)
ordered = sorted(starts.items(), key=lambda item: item[1])
name_start = starts["NAME"]
name_end = next(start for _, start in ordered if start > name_start)
status_index = next(i for i, (name, _) in enumerate(ordered) if name == "STATUS")
status_start = ordered[status_index][1]
status_end = ordered[status_index + 1][1] if status_index + 1 < len(ordered) else None
for line in lines:
    if line == header or not line.strip():
        continue
    if line[name_start:name_end].strip() != cluster:
        continue
    cell = line[status_start:status_end] if status_end is not None else line[status_start:]
    status = cell.strip().split()[0] if cell.strip() else ""
    if status:
        print(status)
    break
PY
}

print_sky() {
  cat <<EOF
Start this cluster first, from the humanoid-sim checkout:

  sky api login -e https://sky.ethrobotics.ch
  sky launch --yes --detach-run -c $CLUSTER sky/cluster/rtx-pro-6000.sky.yaml
  sky logs $CLUSTER 1
  sky autostop $CLUSTER --yes -i 360 --wait-for none

When sky status shows $CLUSTER UP, run:

  CONTROLS_DIR=/path/to/ETHRC-Humanoid-Controls bash sky/cluster/session.sh up --robot $ROBOT
  # with a walk bundle:
  CONTROLS_DIR=/path/to/ETHRC-Humanoid-Controls bash sky/cluster/session.sh up --robot $ROBOT --policy /absolute/path/to/bundle

The default GPU preset is RTX PRO 6000 so an already-prepared disk can be
reused. For a cheaper new launch under 10 CHF/h, use
sky/cluster/l40s.sky.yaml instead.
EOF
}

require_local_ports() {
  python3 - <<'PY'
import os
import socket
import sys

raw = os.environ.get("ETHRC_SESSION_TUNNEL_PORTS", "8082,8083,6080,9090,9876")
ports = [int(part) for part in raw.split(",") if part.strip()]
for port in ports:
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as error:
            print(
                f"Cannot bind 127.0.0.1:{port}: {error}. "
                "Stop the previous tunnel (Ctrl-C in that terminal), then run up or connect again.",
                file=sys.stderr,
            )
            raise SystemExit(1)
PY
}

require_cluster_up() {
  require_sky
  local status
  status="$(cluster_status)" || exit 1
  [[ "$status" == UP ]] || {
    echo "Cluster $CLUSTER is ${status:-not running}." >&2
    print_sky >&2
    exit 1
  }
}

install_token() {
  local token
  token="$(token_file)"
  ssh -o BatchMode=yes "$CLUSTER" 'sudo install -d -m 700 -o root -g root "$HOME/.config/ethrc/huggingface"'
  ssh -o BatchMode=yes "$CLUSTER" 'sudo install -m 600 -o root -g root /dev/stdin "$HOME/.config/ethrc/huggingface/token"' <"$token"
}

operator_steps() {
  local library
  if [[ -n "$POLICY" ]]; then
    library="The library will contain $(basename "$POLICY"); the Robot API is restarted so that name is registered."
  else
    library="No bundle was copied. Use teleop, or register a policy from the WebUI."
  fi
  cat <<EOF
Starting $ROBOT on cluster $CLUSTER (Compose project $PROJECT).
This command does not Arm, start a policy, or start teleoperation.
$library

When the tunnels are ready:
  1. Open https://127.0.0.1:8082 once and accept the self-signed certificate.
     That URL is gRPC-Web only. A browser "upstream connect error" / remote
     reset page after the cert warning is expected; there is no HTML app there.
  2. From ../humanoid-webui beside the Controls checkout, in another terminal:
       CONTROLS_DIR=$CONTROLS_DIR bun run build
       bun run preview --host 127.0.0.1 --port 5173 --strictPort
     Open http://127.0.0.1:5173 and connect that WebUI to https://127.0.0.1:8082.
  3. Confirm Connected, Simulation, and $ROBOT.
  4. Geometry: http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy
     (Rerun; open that full URL). Isaac noVNC:
     http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale
  5. A missing Hugging Face token on the robot means this up did not mount
     ~/.config/ethrc/huggingface; stop and up again so the token is installed.
  6. Run a policy from Run, or start teleoperation. Acquire the lease and Arm
     only when that step requires it. A bundle passed as --policy is registered
     only after this up finishes; refresh the WebUI if the page was already open.
  7. Record from Datasets, including the camera streams, and save the episode.
     Publish a private ETHRC/<name> repository from that same page. The token
     installed here is the one that publisher uses.

Ctrl-C closes the tunnels and leaves the instance running.
bash sky/cluster/session.sh connect --robot $ROBOT reopens them.
CONTROLS_DIR=$CONTROLS_DIR bash sky/cluster/session.sh stop --robot $ROBOT stops this robot's stack
and its instance. It does not delete the disk.
EOF
}

remote_compose() {
  local release
  release="ethrc-deployment/releases/$(git -C "$CONTROLS_DIR" rev-parse HEAD)-$(git -C "$SIM" rev-parse HEAD)"
  ssh -o BatchMode=yes "$CLUSTER" \
    "test -d \"\$HOME/$release/humanoid-sim\"" || return 1
  ssh -o BatchMode=yes "$CLUSTER" \
    "cd \"\$HOME/$release/humanoid-sim\" && CONTROLS_DIR=\"\$HOME/$release/controls\" ETHRC_ROBOT_DESCRIPTION=$(printf '%q' "$ROBOT") COMPOSE_PROJECT_NAME=$(printf '%q' "$PROJECT") SIM_ENVIRONMENT=empty HF_TOKEN_DIR=\"\$HOME/.config/ethrc/huggingface\" bash sky/cluster/compose.sh $1"
}

print_plan() {
  python3 - "$ROBOT" "$PROJECT" "$CLUSTER" "$POLICY" <<'PY'
import json, sys
robot, project, cluster, policy = sys.argv[1:5]
print(json.dumps({"robot": robot, "project": project, "cluster": cluster, "policy": policy or None}))
PY
}

ACTION=""
ROBOT=""
POLICY=""
CLUSTER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    sky | up | connect | stop | plan)
      [[ -z "$ACTION" ]] || usage
      ACTION="$1"
      shift
      ;;
    --robot)
      [[ $# -ge 2 ]] || usage
      ROBOT="$2"
      shift 2
      ;;
    --policy)
      [[ $# -ge 2 ]] || usage
      POLICY="$2"
      shift 2
      ;;
    --cluster)
      [[ $# -ge 2 ]] || usage
      CLUSTER="$2"
      shift 2
      ;;
    *) usage ;;
  esac
done
[[ -n "$ACTION" && -n "$ROBOT" ]] || usage
PROJECT="$(compose_project_for "$ROBOT")"
[[ -n "$CLUSTER" ]] || CLUSTER="$(cluster_name_for "$ROBOT")"
require_policy

case "$ACTION" in
  sky)
    print_sky
    ;;
  plan)
    print_plan
    ;;
  up)
    # shellcheck disable=SC1091
    source "$HERE/controls.sh"
    require_cluster_up
    require_local_ports
    operator_steps
    install_token
    export ETHRC_ROBOT_DESCRIPTION="$ROBOT"
    export COMPOSE_PROJECT_NAME="$PROJECT"
    export SIM_ENVIRONMENT=empty
    export ETHRC_REMOTE_HF_TOKEN_DIR=.config/ethrc/huggingface
    if [[ -n "$POLICY" ]]; then
      export ETHRC_POLICY_BUNDLE="$POLICY"
    else
      unset ETHRC_POLICY_BUNDLE
    fi
    CONTROLS_DIR="$(prepare_deploy_root "$CONTROLS_DIR")"
    sim_root="$(prepare_deploy_root "$SIM")"
    exec bash "$sim_root/sky/cluster/local-webui-setup.sh" "$CLUSTER"
    ;;
  connect)
    require_cluster_up
    require_local_ports
    exec bash "$HERE/local-webui-setup.sh" "$CLUSTER" --connect-only
    ;;
  stop)
    # shellcheck disable=SC1091
    source "$HERE/controls.sh"
    require_sky
    if ! remote_compose down; then
      echo "WARN: no $ROBOT stack for the current Controls and humanoid-sim commits on $CLUSTER; stopping the instance without compose down." >&2
    fi
    sky stop --yes "$CLUSTER"
    echo "Stopped $CLUSTER. The disk is still billed. sky down deletes it; this command does not."
    ;;
esac
