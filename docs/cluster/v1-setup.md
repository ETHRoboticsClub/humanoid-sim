# V1 Isaac Lab simulation, policy validation and dataset export

Run the `sky/cluster` commands from a humanoid-sim checkout with `CONTROLS_DIR` set to the
Controls checkout ([cluster setup](README.md)).

This guide starts the ETHRC V1 in the cloud Isaac Lab stack, connects
`humanoid-webui`, validates a V1 policy bundle before execution, and records a
LeRobot dataset for Hugging Face. It operates a simulated robot only.

The verified parts of this workflow are:

- V1 physics and Isaac rendering on an AWS `g7e.4xlarge` RTX PRO 6000 instance;
- Robot API, Rerun, noVNC and the local WebUI through SSH tunnels;
- an eight-second `Basic walk` Studio trajectory exported as a private Hugging
  Face LeRobot dataset;
- a live 50 Hz capture with V1 state, IMU and drive topics.

The archived `v1-walk-4750` bundle is **not compatible** with the current V1
model. After its obsolete joint names are resolved, the runtime rejects its
ankle dynamics with `Unsupported ankle model contract`. Do not bypass that
check or hand-edit the bundle metadata. Section 9 explains the required policy
export and the acceptance gate for a runnable policy.

## Operator command

Start the cluster, then run the session command. V1 and G1 each have their own
cluster name. The printed `sky` commands are the whole provisioning step. The
default GPU preset is RTX PRO 6000 (`rtx-pro-6000.sky.yaml`) so a prepared disk
can be reused; `l40s.sky.yaml` is the cheaper alternative for a new launch:

```bash
bash sky/cluster/session.sh sky --robot v1_description
# run the printed sky launch, wait until that cluster is UP, then:
bash sky/cluster/session.sh up --robot v1_description \
  --policy /absolute/path/to/bundle
```

G1 is the same with `--robot g1_29dof_with_hand_rev_1_0_description` (cluster
`ethrc-g1`). `up` does not launch or stop the instance. It deploys the
committed revision, mounts the Hugging Face token, and restarts the Robot API
when a policy bundle is copied so the library matches this run. Uncommitted
files and a submodule checked out at another commit stay on this machine.

`--policy /path/to/bundle` copies that bundle into the library before the stack
starts. Any directory with `policy.pt` and `deploy.yaml` is accepted. Omit
`--policy` for teleop, or for a policy you register in the WebUI. The command
does not Arm, start a policy, or start teleoperation.

Recording and the Hugging Face publish stay on **Datasets**, the same flow
teleop already uses. Include the camera streams, save the episode, and publish
a private `ETHRC/<name>` repository from that page. The command installs the
token for that publisher and does not create a dataset repository itself.
`session.sh connect --robot <description>` reopens the tunnels.
`session.sh stop --robot <description>` stops that robot's stack and instance
without deleting the disk.

## What runs where

| Location | Responsibility |
| --- | --- |
| Operator PC | SkyPilot client, source checkout, SSH tunnels, WebUI and browser. |
| Cloud instance | V1 physics, Controls, Robot API, policy runtime, Isaac renderer, Rerun and noVNC. |
| Hugging Face | One private dataset repository per completed dataset export. |

The renderer and Rerun observe the same simulated plant. They do not run a
second physics simulation.

## 1. Pin the source set

Use a clean, reviewed Controls commit containing the V1-selectable cloud
wrapper. `sky/cluster/compose.sh` must preserve an explicitly supplied
`ETHRC_ROBOT_DESCRIPTION` and use a separate `v1-l40s` Compose project for
`v1_description`. A wrapper that unconditionally sets the G1 description will
start the wrong robot even if the caller exports the V1 value.

Place `humanoid-webui` beside Controls. From the Controls repository root on
the operator PC:

```bash
export V1_CONTROLS_DIR="$PWD"
export V1_WEBUI_DIR="$(dirname "$PWD")/humanoid-webui"

git status --short
git submodule update --init --recursive
git lfs pull
git submodule foreach --recursive 'git lfs pull'

git rev-parse HEAD
git submodule status --recursive
git -C "$V1_WEBUI_DIR" rev-parse HEAD
```

Record these revisions with the run. The successful WebUI trial used revision
`af5994f4047a6520dd2d44170b790e8336e17b7d`; this is evidence, not a promise
that it is compatible with every later Controls revision. Build the WebUI from
the same Controls checkout so its generated API bindings match the backend.

Confirm the cloud wrapper is V1-selectable before spending money on an instance:

```bash
rg -n 'ETHRC_ROBOT_DESCRIPTION.*:-|project_default=v1-l40s|v1_description' \
  sky/cluster/compose.sh
bash -n sky/cluster/compose.sh
```

Stop if the wrapper still hardcodes the G1 description. Merge the V1 wrapper
change through the normal review path first; do not patch a running instance.

## 2. Provision the GPU instance

Authenticate the local SkyPilot client, choose a unique cluster name and use
the committed Frankfurt RTX PRO 6000 preset:

```bash
sky api login -e https://sky.ethrobotics.ch

export V1_CLUSTER=johannes-v1-recording
sky launch --yes --detach-run -c "$V1_CLUSTER" \
  sky/cluster/rtx-pro-6000.sky.yaml
sky logs "$V1_CLUSTER" 1
sky autostop "$V1_CLUSTER" --yes -i 360 --wait-for none
sky status --refresh
sky status --ip "$V1_CLUSTER"
ssh "$V1_CLUSTER"
```

The explicit autostop command limits the session to six hours even while jobs
or SSH sessions are active. Run it once after provisioning; running it again
resets the timer. Only SSH needs public ingress.

The verified instance type was AWS `g7e.4xlarge` in `eu-central-1`, with one
RTX PRO 6000 Blackwell GPU. If the preset changes, record the resolved cloud,
region, instance type, GPU and driver as a new deployment identity.

## 3. Transfer a reproducible source snapshot

The snapshot tool requires clean committed Controls, WebUI and submodule
checkouts. It does not copy ignored files, credentials or local hotfixes.

On the operator PC, from Controls:

```bash
mkdir -p .work/v1-cloud
python3 sky/cluster/snapshot.py --controls "$CONTROLS_DIR" \
  --webui "$V1_WEBUI_DIR" \
  --output .work/v1-cloud/source.tar.gz
(
  cd .work/v1-cloud
  shasum -a 256 source.tar.gz > source.tar.gz.sha256
)
scp .work/v1-cloud/source.tar.gz .work/v1-cloud/source.tar.gz.sha256 \
  "$V1_CLUSTER":~/ethrc-deployment/
```

On a fresh instance:

```bash
cd ~/ethrc-deployment
sha256sum -c source.tar.gz.sha256
mkdir source
tar -xzf source.tar.gz -C source
cat source/snapshot.json
cd source/controls
git submodule status --recursive
bash containers/images/check-submodule-pins.sh
```

`mkdir source` intentionally fails if that deployment directory already exists.
Do not extract over a running checkout. Use a new directory or stop and archive
the previous deployment first.

## 4. Build the images and configure the display

On the instance:

```bash
cd ~/ethrc-deployment/source/controls
export PATH="$HOME/.local/bin:$PATH"

nvidia-smi
uv --version
docker compose version
docker buildx version

bash sky/cluster/setup.sh build
systemctl is-active ethrc-sim-display.service
```

The build must finish its CUDA and TensorRT probes. A Docker image existing is
not proof that inference runs on the selected GPU. The display service must be
active before starting the renderer.

## 5. Install the Hugging Face credential

Use a fine-grained write token limited to the intended organization or user.
Never put the token in Git, a Compose file, shell history, screenshots or this
document.

The Robot API container drops all Linux capabilities. Its root user therefore
cannot traverse a host token directory owned by another UID with mode `0700`.
Install the mounted credential as host root with exact permissions:

```bash
export HF_TOKEN_DIR="$HOME/.config/ethrc/huggingface"
sudo install -d -m 700 -o root -g root "$HF_TOKEN_DIR"
read -r -s -p 'Hugging Face token: ' HF_TOKEN
printf '\n'
printf '%s' "$HF_TOKEN" | sudo install -m 600 -o root -g root \
  /dev/stdin "$HF_TOKEN_DIR/token"
unset HF_TOKEN
```

On every later start, export `HF_TOKEN_DIR` before running the Compose wrapper.
The token value itself must never be exported as a command-line argument.

## 6. Start the V1 stack

Run all Compose commands from the deployed Controls root with the same
environment:

```bash
cd ~/ethrc-deployment/source/controls
export PATH="$HOME/.local/bin:$PATH"
export ETHRC_ROBOT_DESCRIPTION=v1_description
export SIM_ENVIRONMENT=empty
export TELEOP_HOST=10.42.0.1
export HF_TOKEN_DIR="$HOME/.config/ethrc/huggingface"

bash sky/cluster/compose.sh up -d --no-build --pull missing
bash sky/cluster/compose.sh ps -a
bash sky/cluster/compose.sh logs --tail 120 \
  policy-install humanoid-sim core-body robot-api loop-host
```

The V1 wrapper uses Compose project `v1-l40s`. Expected results:

- `humanoid-sim`, `core-body` and `loop-host` become healthy;
- `robot-api`, `rtx-cameras`, `hands`, `ingress`, `teleop`, `sonic-teleop`
  and the viewer services run;
- the one-shot `policy-install` exits successfully;
- simulator logs name `ethrc_v1` or the generated V1 `robot.usda`, never a G1;
- the API reports model revision and 56 model joints for the V1 description.

Verify the selected model and token mount explicitly:

```bash
docker logs v1-l40s-humanoid-sim-1 2>&1 | \
  rg 'ethrc_v1|v1_description|robot\.usda'
docker exec v1-l40s-robot-api-1 \
  test -s /run/secrets/huggingface/token
echo 'V1 model and HF token mount verified'
```

Do not continue merely because containers say `Up`. Wait for healthy physics,
fresh Robot API telemetry and a rendered V1 model.

## 7. Start the SSH tunnels and local WebUI

On the operator PC, from Controls, keep this terminal open:

```bash
export SKY_CLUSTER="$V1_CLUSTER"
bash sky/cluster/tunnel.sh view
```

The viewer tunnel forwards the API on `8082`, noVNC on `6080`, and Rerun on
`9090` plus its proxy connection. In a second terminal:

```bash
cd "$V1_WEBUI_DIR"
bun install --frozen-lockfile
CONTROLS_DIR="$V1_CONTROLS_DIR" bun run build
bun run preview --host 127.0.0.1 --port 5173 --strictPort
```

Open these local addresses:

| Address | Purpose |
| --- | --- |
| `https://127.0.0.1:8082/` | Accept the self-signed ingress certificate once. This port is gRPC-Web only; a browser "upstream connect error" / remote reset page after the cert warning is expected. |
| `http://127.0.0.1:5173/` | WebUI; connect it to `https://127.0.0.1:8082`. |
| `http://127.0.0.1:9090/` | Rerun geometry view of the same plant. Use this when noVNC is dark. |
| `http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale` | Isaac/noVNC. Best-effort until `humanoid-sim-sensors` Kit is healthy; a dark window alone is not an API failure. |

In the WebUI verify **Connected**, **Simulation**, fresh telemetry, and the V1
in **Sim Tools** or **Rerun**. The runtime name may be the instance hostname;
that does not change the selected robot description.

## 8. Validate the simulation before loading a policy

Before policy work, establish that the plant and application contracts agree:

1. Open **System** and wait for body and base IMU readiness.
2. Open **Sim Tools** and confirm the world reports `empty` and simulated
   support reports the gantry.
3. Confirm Rerun shows the V1, drive positions and IMU streams.
4. Acquire the simulation control lease and Arm only when an execution step
   requires it. A passive view or dataset inspection does not require arming.
5. If the plant needs a clean pose, use **Sim Tools → Reset**, wait for the
   runtime to be replaced, then reacquire the lease. Reset invalidates the old
   lease by design.

## 9. Prepare and validate a runnable V1 policy

A policy bundle consists of `policy.pt` and `deploy.yaml`. `policy.pt` also
contains an embedded `policy/extra/deploy_contract.yaml`. The external and
embedded contracts must describe the same model, action ordering, ankle
transmission, gains and limits.

Inspect a candidate without modifying it:

```bash
export V1_POLICY_DIR=/path/to/v1-policy
unzip -p "$V1_POLICY_DIR/policy.pt" \
  policy/extra/deploy_contract.yaml > /tmp/v1-embedded-deploy.yaml
diff -u /tmp/v1-embedded-deploy.yaml "$V1_POLICY_DIR/deploy.yaml"
sha256sum "$V1_POLICY_DIR/policy.pt" "$V1_POLICY_DIR/deploy.yaml"
```

The candidate must be exported against the current authoritative
`v1_description` and current humanoid-sim V1 ankle model. Its action joints
must match the runtime's semantic joint names, including:

```text
torso_lateral_bending, torso_axial_rotation
hip_flexion_{l,r}, hip_abduction_{l,r}, hip_internal_rotation_{l,r}
knee_flexion_{l,r}
ankle_dorsiflexion_{l,r}, ankle_inversion_{l,r}
shoulder_flexion_{l,r}, shoulder_abduction_{l,r}
shoulder_internal_rotation_{l,r}, elbow_flexion_{l,r}
```

The runtime is authoritative. Import the files under **Develop → Policies**,
set a display name and choose **Upload and register**. Registration must finish
without fatal findings. Review the displayed model revision, driven joints,
entry pose, command ranges, required components, provenance and signature.
Only then choose **Select for Run**.

### Known incompatible checkpoint

`v1-walk-4750` was exported for an older V1 contract. The first registration
failure names obsolete joints such as `leg_flexion_l`, `foot_pitch_l` and
`shoulder_rotation_l`. Renaming those fields is insufficient: the runtime then
rejects the checkpoint with `Unsupported ankle model contract`.

Do **not** edit the external YAML or the TorchScript ZIP to silence these
checks. The ankle contract affects the mapping between network action, joint
motion, coupled crank actuation, effort limits and PD gains. A metadata-only
change can make a numerically valid network command the wrong physical action.
Re-export or retrain the checkpoint from the current training environment and
description, keeping the generated external and embedded contracts together.

## 10. Run a compatible policy in simulation

After registration succeeds with no fatal compatibility findings:

1. Open **Run**, select the registered policy and its rollout entry point.
2. Acquire the lease and Arm the simulation.
3. Review the policy's entry pose, command limits and all runtime notices.
4. Start the policy and wait for authoritative state **Running**. A click or a
   running container is not execution evidence.
5. Keep **Rerun** or **Sim Tools** visible. Confirm the entry-pose approach and
   drive feedback match the policy state.
6. Lower the gantry until both feet contact the ground and the rope is slack.
   Release the rope only after stable contact.
7. Apply a small forward command inside the displayed command range. Confirm
   the accepted command, applied reference and corresponding V1 motion.
8. Stop the policy and wait for the authoritative stopped state before
   releasing the lease or resetting the plant.

If registration, preparation or execution reports a model, ankle, joint,
component, limit or safety-contract mismatch, stop there. Preserve the bundle
hashes and exact finding; do not use a client-side or metadata override.

## 11. Record an episode while the policy runs

In the WebUI, dataset **episodes** are recorded executions. They are not
training epochs.

For a policy rollout:

1. Open **Datasets** and create or select a dataset whose declared V1 streams
   are currently available.
2. Enter a non-empty task label, for example `V1 walk forward in simulation`.
3. Start recording before starting the rollout. Confirm the frame count grows
   at 50 Hz.
4. Start the compatible policy and execute the bounded command from section 10.
5. Stop the policy, then choose **Save episode**. Policy stop alone does not
   save or end the take.
6. Verify a nonzero duration and frame count, model revision, expected topics,
   and no unexplained missing/NaN action interval.

To validate the data path before a compatible learned policy exists, use the
built-in Studio motion:

1. Open **Studio** and add **Basic walk** to the body track.
2. Give the sequence a unique name such as `v1-basic-walk-YYYY-MM-DD`.
3. Choose **Record & Export to Hugging Face**.
4. Select **Studio Trajectory**, not **Record Live**. Studio Trajectory exports
   the complete authored eight-second motion; Record Live records only the
   telemetry interval for which the recorder is left running.
5. Enter a unique Hub repository ID and task description. If the dialog asks
   for a write token, enter the fine-grained token directly in that password
   field and decline the browser's password-save prompt. The browser sends it
   to the connected Robot API for this export; it is separate from checking the
   server-side token mount above.
6. Select **Private repository** and start the export.
7. Wait for **Dataset published successfully to Hugging Face** and open the
   returned Hub URL.

The verified trial published a full authored trajectory and separately showed
a 1.4 s, 1.09 MiB live capture at 50 Hz with 107 captured ROS topics. Treat the
short live capture as a recorder smoke test, not a policy rollout.

Use one private Hub repository per dataset. On **Datasets**, verify the capture
duration, schema (`argos-lerobot/v1`), model revision and topic counts before
publishing. Never commit or paste the token into a repository or issue.

## 12. Stop and resume the session

Stop any running policy and confirm its stopped state. Save or cancel every
open recording, release the lease, and then stop the stack.

On the instance:

```bash
cd ~/ethrc-deployment/source/controls
export ETHRC_ROBOT_DESCRIPTION=v1_description
export SIM_ENVIRONMENT=empty
export HF_TOKEN_DIR="$HOME/.config/ethrc/huggingface"
bash sky/cluster/compose.sh down
```

On the operator PC, stop the foreground tunnel and WebUI with Ctrl+C, then:

```bash
sky stop --yes "$V1_CLUSTER"
```

`sky stop` retains billed disk storage. `sky down` deletes the instance and its
disk; use it only after exporting every required artifact and log. On a later
session, run `sky start`, refresh status and SSH configuration, set a new
autostop deadline, then repeat sections 5–8.

## Troubleshooting

| Symptom | Check and recovery |
| --- | --- |
| WebUI remains Reconnecting | Check `sky status`, the foreground viewer tunnel, local port `8082`, and the self-signed certificate page. Refresh after the API is healthy. |
| API starts as G1 | Stop the stack. Verify the V1-selectable wrapper and export `ETHRC_ROBOT_DESCRIPTION=v1_description` before every Compose command. |
| Host policy directory looks empty | The checkout is bind-mounted inside the container. Inspect `/opt/ethrc/repository/ros2_ws/policy_checkpoints` in `v1-l40s-robot-api-1`. |
| Hugging Face token is present on the host but unreadable in the container | Verify the host directory is root-owned mode `0700`, the token is root-owned mode `0600`, and `docker exec ... test -s /run/secrets/huggingface/token` succeeds. |
| Policy reports old V1 joint names | The bundle was exported for an obsolete description. Re-export it; do not rename metadata by hand. |
| Policy reports `Unsupported ankle model contract` | The checkpoint does not implement the current V1 ankle dynamics. Retrain or re-export from the current training stack. |
| Studio export is only about one second | Record Live was stopped immediately. Use Studio Trajectory for the complete authored sequence, or keep a live episode recording while the policy actually runs. |
| Rerun initially appears black | Wait for the viewer proxy and stream to connect. Check simulator and viewer logs; a connected WebUI alone does not prove render frames are arriving. |
| Browser shows `upstream connect error` on `https://127.0.0.1:8082/` | Expected for a plain page load. That port is gRPC-Web only. Accept the certificate, then use the WebUI at `http://127.0.0.1:5173/`. |
| Isaac noVNC is a dark desktop | `humanoid-sim-sensors` Kit is crash-looping (USD/Omniverse load errors on the current kit image). Use Rerun at `http://127.0.0.1:9090/`. Rebuild `humanoid-sim:kit` before treating noVNC as required. |

Useful passive instance diagnostics:

```bash
cd ~/ethrc-deployment/source/controls
export ETHRC_ROBOT_DESCRIPTION=v1_description
bash sky/cluster/compose.sh ps -a
bash sky/cluster/compose.sh logs --tail 150 \
  humanoid-sim core-body robot-api loop-host rtx-cameras novnc
nvidia-smi
```

## Acceptance checklist

- [ ] Controls, WebUI and all submodule revisions are recorded.
- [ ] The source snapshot checksum passes on the instance.
- [ ] The resolved GPU, driver and image identities are recorded.
- [ ] Logs prove that the selected robot is V1, not G1.
- [ ] Physics and the V1 renderer are live in Rerun or noVNC.
- [ ] The Robot API reports fresh state and the current model revision.
- [ ] The policy's external and embedded contracts agree.
- [ ] Policy registration has no fatal model, joint or ankle findings.
- [ ] The policy reaches authoritative state **Running**.
- [ ] A bounded command produces matching accepted command, applied reference
      and visible simulated motion.
- [ ] The saved episode has nonzero duration and frames at 50 Hz.
- [ ] The private Hub dataset opens and reports the expected model and schema.
- [ ] The policy is stopped, recordings are settled and the cloud autostop or
      explicit stop is in place.
