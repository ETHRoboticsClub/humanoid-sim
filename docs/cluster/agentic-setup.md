# Agentic setup: Isaac Lab teleop in cloud

Run the `sky/cluster` commands from a humanoid-sim checkout with `CONTROLS_DIR` set to the
Controls checkout ([cluster setup](README.md)).

Read the repository's [AGENTS.md](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/AGENTS.md) and the
[cloud setup reference](README.md). This procedure deploys the simulated G1.
Use an existing local WebUI; Wi-Fi configuration and instance provisioning are
independent of Controls setup. No script sends Arm, starts a policy or changes
a physical robot.

## 1. Resolve the target and sources

Reuse information already provided by the user or recorded with the deployment.
Resolve the running instance's SSH alias or `user@host`, the intended committed
Controls revision, and whether this is a new deployment or a reconnection.
If provisioning is requested, choose a compatible instance in any European
region using [the requirements and catalog command](README.md#supported-hosts-and-provisioning).
Do not infer permission to provision or delete an instance from a documentation
or code-editing task.

The target is Ubuntu amd64 with exactly one supported GPU and a working NVIDIA
driver (`nvidia-smi`). A GPU-ready Ubuntu image is the intended starting point.
The deployment user needs passwordless sudo. The scripts install missing
Docker/Compose/Buildx and NVIDIA Container Toolkit; they do not install a driver
or reboot. Initial NVIDIA runtime registration may restart Docker, so use the
intended simulation host rather than a host running unrelated workloads.

**Operator PC, humanoid-sim checkout, with `CONTROLS_DIR` set to the Controls
checkout:** inspect both working trees before changing sources. Do not include
unrelated edits or change submodule pins.

```bash
export CONTROLS_DIR=/path/to/ETHRC-Humanoid-Controls
git status --short
git rev-parse HEAD
git -C "$CONTROLS_DIR" status --short
git -C "$CONTROLS_DIR" rev-parse HEAD
git -C "$CONTROLS_DIR" submodule status --recursive
```

The local command needs Git, Git LFS, Python 3.10+ and OpenSSH. Use a clean
checkout at the intended revision. If source initialization is needed:

```bash
git -C "$CONTROLS_DIR" submodule update --init --recursive
git -C "$CONTROLS_DIR" lfs pull
git -C "$CONTROLS_DIR" submodule foreach --recursive 'git lfs pull'
```

Keep the local WebUI compatible with this Controls schema. The setup command
does not update it, package it or launch a second local runtime.

## 2. Set up and start from the operator PC

Check SSH authentication once, accepting the verified host key if necessary.
Subsequent deployment uses batch SSH and must not need an interactive password.
Replace `INSTANCE` below with the resolved SSH target. It must already be
running; SkyPilot is not required by these scripts.

```bash
ssh INSTANCE true
bash sky/cluster/local-webui-setup.sh INSTANCE
```

The local command packages committed Controls and humanoid-sim, pinned submodules and verified
LFS files without ignored files or private keys. It verifies the transferred
archive, publishes a complete release under
`~/ethrc-deployment/releases/<controls-sha>-<sim-sha>/{controls,humanoid-sim}`, and invokes
`humanoid-sim/sky/cluster/instance-setup.sh` there with `CONTROLS_DIR` set to its `controls`. Existing releases are reused, never overwritten.
Failed transfers may leave an `incoming.*` staging directory; inspect it before
removing only that failed transfer's files.

The instance script serializes setup, installs host prerequisites, builds the
existing Docker images, prepares the display and starts the Compose stack with
bounded health waits. It then makes a read-only GetRobot call and requires a
simulation identity. It does not treat a running container as proof that a
policy or headset is ready. Image IDs, the source revision, GPU identity and driver are recorded in
`.work/cloud/prepared`; unchanged images are reused. A different/unrecorded
setup cannot rebuild while the simulation is running: stop that simulation
from its original checkout with `bash sky/cluster/compose.sh down`
before updating. Matching running services are left unchanged. If a failed
start left a partial stack, inspect the reported status, stop it with
`compose.sh down`, fix the cause and rerun setup. Stop and diagnose a failed
command rather than skipping it.

For checkouts already installed independently on the **instance**, the same
setup can be run directly from the humanoid-sim checkout:

```bash
CONTROLS_DIR=/path/to/controls bash sky/cluster/instance-setup.sh
```

Then run the local command with `--connect-only`. Use the
[manual image procedure](README.md#obtain-images-and-start) only when selecting
supplied published image references; there is no configured Controls registry
behind the default tags. Never copy TensorRT engine caches between GPUs.

## 3. Connect the existing WebUI and headset

Keep the local command running. It supervises the API and viewer SSH forwards
and closes the whole group when a forward fails. Open
`https://127.0.0.1:8082/` to accept its certificate, then connect the existing
WebUI to that URL. The Isaac viewport is forwarded on port 6080; Rerun uses
9090/9876. Port 8083 probes ingress reachability only. Confirm **Connected**,
**Simulation**, the intended robot identity, fresh telemetry and an updating
G1 viewport. Read policy readiness and blockers through the WebUI.

For a dropped connection, close the old command/tunnels and reconnect without
source transfer or image builds:

```bash
bash sky/cluster/local-webui-setup.sh INSTANCE --connect-only
```

Configure the headset's Wi-Fi independently. Once the PC address reachable
from the PICO is known, add its dedicated forward:

```bash
bash sky/cluster/local-webui-setup.sh INSTANCE --connect-only --headset-ip PC_IP
```

Use the actual PC address, not the headset or cloud IP. On a first deployment,
pass `--headset-ip` without `--connect-only` to also advertise that address in
the remote tracking connection hint. Connect-only changes no remote settings.
The instance does not need public API, VNC or tracking ports; only SSH does.
If needed, permit TCP 63901 from the headset network on the PC's relevant
interface. Preserve its internet uplink.

Follow the [operator guide](webui.md#start-teleoperation)
for XRoboToolkit, fresh tracking, simulated Arm, SONIC start, gantry lowering
and release, input assignment and controller calibration. The operator guide's
`10.42.0.1` is an example; use the resolved address. Do not infer successful
tracking from a started backend. If recording/upload is requested, use the
[upload token procedure](g1-setup.md#5-start-g1-physics-controls-sonic-services-and-novnc)
and keep credentials outside Git, logs and the report.

## 4. Report evidence and end the session

Record the Controls/WebUI revisions, submodule identities, archive checksum,
image IDs/build manifests, host/GPU/driver, scene, Compose project and SSH
target. The transferred release contains `snapshot.json` and `archive.sha256`;
host package versions are in `~/ethrc-deployment/host-packages.tsv`. Save the
rendered Compose configuration and relevant logs without credentials.

Report what was actually verified: GPU probes, component health, simulation
API identity, policy readiness, updating viewport, headset tracking,
accepted/applied input and corresponding simulated motion. Missing headset or
GPU validation must remain explicit. Controller deadlines under adversarial
load, including shared-GPU rendering, and headset disconnect/reconnect behavior
are separate validation; startup does not establish those or hardware readiness.

Ctrl-C ends local forwarding and leaves the remote stack running. Follow
[Stop the session](README.md#stop-the-session) to stop the policy and containers,
then stop the instance through its provisioning tool. Record its autostop when
leaving it running. Do not delete disks, volumes or other releases as cleanup.
