# Isaac Lab teleop in cloud

Every command here runs from a humanoid-sim checkout with `CONTROLS_DIR` set to an
ETHRC-Humanoid-Controls checkout; the scripts exit if it is unset or not a Controls checkout.

Run a simulated Unitree G1 on a cloud GPU and teleoperate it from a PICO
headset. The cloud host runs the Robot API, SONIC, humanoid-sim's Isaac Lab /
MJWarp physics and Isaac Sim rendering in Docker. The operator PC runs
humanoid-webui and forwards the API, live viewport and headset tracking over
SSH. It needs neither Isaac nor SONIC installed locally. This workflow uses
XRoboToolkit for tracking.

| Location | Runs |
|---|---|
| Cloud GPU host | G1 physics, Controls, SONIC, XRoboToolkit PC service, Isaac renderer and noVNC |
| Operator PC | WebUI, separate API/viewer/headset SSH connections, network reachable by the headset |
| PICO | XRoboToolkit app, controllers and optional body/feet trackers for whole-body input |

## Setup workflow

Use the [agentic setup procedure](agentic-setup.md) for the ordered commands,
machine boundaries, verification and handoff. This page is the shared setup
reference for all supported cloud GPU hosts; the
[L40S deployment record](g1-setup.md) preserves the old
session's revisions and measurements.

Start an instance independently in any European region offering a compatible
GPU, then run this from clean, committed humanoid-sim and Controls checkouts on the operator PC:

```sh
bash sky/cluster/local-webui-setup.sh INSTANCE
```

Replace `INSTANCE` with an existing SSH alias (including one configured by SkyPilot), or
`user@host`. This command packages Controls and humanoid-sim with their pinned submodules and LFS
assets, transfers and verifies the snapshot, runs `instance-setup.sh` remotely,
and forwards the API and viewers. It does not provision an instance, install
or launch the local WebUI, or change Wi-Fi configuration. The PC needs Git,
Git LFS, Python 3.10+ and OpenSSH; the WebUI is already installed separately.
The remote Ubuntu account needs passwordless `sudo` for host setup.

Serve the existing WebUI at `http://127.0.0.1:5173` (an allowed ingress origin).
When setup finishes, connect it to **https://127.0.0.1:8082**
(accept the certificate at that address once). The remote script checks that
the API identifies a simulation. Policy readiness, rendering and tracking are
still verified in the WebUI. The scripts never Arm or start a policy.

Keep the command running for the tunnels. Ctrl-C closes them and leaves the
instance and simulation running. To reconnect without source transfer/builds:

```sh
bash sky/cluster/local-webui-setup.sh INSTANCE --connect-only
```

Once the headset's network is configured independently, add its reachable
**PC** address to start the dedicated PICO forward too:

```sh
bash sky/cluster/local-webui-setup.sh INSTANCE --headset-ip 10.42.0.1
```

Use the actual PC address, not this example or the cloud IP. Headset forwarding
can also be added with `--connect-only`. Follow the
[WebUI operator guide](webui.md) to start XRoboToolkit,
check tracking, arm the simulated body, start SONIC and assign teleop.

If both checkouts are already on the instance, run there instead:

```sh
CONTROLS_DIR=/path/to/controls bash sky/cluster/instance-setup.sh
```

Then run the local command with `--connect-only`. These paths use the same
Docker build/setup scripts. A fresh setup builds the images on the instance;
there is no configured published Controls image registry. Prepared images are
reused when their recorded IDs, source revision, GPU identity and driver match. A running simulation
with changed/unrecorded images must be stopped from its original checkout
before rebuilding. A matching running stack is inspected without restarting
services. If a failed start left a partial stack, inspect the reported container
status, stop that stack with `compose.sh down`, fix its cause and rerun setup.
The local command prints its remote checkout path under
`~/ethrc-deployment/releases/<controls-commit>/controls`.

## Supported hosts and provisioning

**The setup is independent of the European region.** Choose any region with
capacity for a compatible single-GPU Ubuntu amd64 instance. Frankfurt is an
example, not a requirement. Provision through SkyPilot, the AWS console or
another tool, then use the same Controls setup command over SSH.

| Resource | Recommended starting point | Basis |
|---|---|---|
| GPU | Exactly one L40S or RTX PRO 6000 Blackwell | The shared Docker image supports Ada/Blackwell; the display script currently requires one GPU |
| CPU / RAM | 8 vCPUs and 64 GiB RAM; 16 vCPUs and 128 GiB for more build/rendering headroom | The recorded L40S deployment used 8/64; the RTX PRO 6000 preset uses 16/128 |
| Disk | 300 GB SSD-backed persistent storage, with room for sources, image layers, build caches and recordings | The recorded L40S deployment's allocation; storage demand grows with recordings and retained releases |
| OS / driver | Ubuntu amd64 with a working, compatible NVIDIA driver | Prefer a GPU-ready image; `nvidia-smi` must work before Controls setup |
| Access | SSH and passwordless `sudo`; outbound access for images, dependencies and model downloads | API, viewers and tracking use SSH forwards; no public application ports are needed |

These are deployment recommendations, not measured minimums or a control-timing
guarantee. `g6e.2xlarge` provides one L40S, 8 vCPUs and 64 GiB; `g7e.4xlarge`
provides one RTX PRO 6000, 16 vCPUs and 128 GiB. See the
[AWS G6e](https://aws.amazon.com/ec2/instance-types/g6e/) and
[AWS G7e](https://aws.amazon.com/ec2/instance-types/g7e/) specifications.
A [GPU-ready Ubuntu DLAMI](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-base-gpu-ami-ubuntu-22-04.html)
provides the host driver. Plain Ubuntu alone does not establish driver support.

Find current European offerings (the flag is `--all-regions`):

```sh
sky gpus list 'RTX|L40S' --infra aws --all-regions | grep 'eu-'
```

The catalog checked on 2026-11-07 listed L40S in `eu-central-1` and
`eu-north-1`, and RTX PRO 6000 in those regions plus `eu-west-2`. Re-query when
choosing an instance: catalog availability does not guarantee account quota or
free capacity. The broad query also returns RTX PRO 4500 and multi-GPU sizes;
those are not validated by the existing L40S/RTX PRO 6000 setup evidence, and
multi-GPU hosts are currently rejected by the display setup.

One amd64 CUDA/TensorRT image is selected for both GPU families. Docker provides
CUDA/TensorRT user space; the host supplies the driver. Setup installs missing
Docker/Compose/Buildx and NVIDIA Container Toolkit, configures the runtime,
and obtains the pinned `uv` binary used by the Docker build if it is missing.
It does not install a host GPU driver or reboot. CUDA execution and a target-built
TensorRT engine are checked during image preparation; verify the actual Isaac
viewport separately.

The committed presets are optional examples. Override their region rather
than changing the application setup:

| Preset | GPU | Default instance |
|---|---|---|
| `l40s.sky.yaml` | L40S | `g6e.2xlarge` |
| `rtx-pro-6000.sky.yaml` | RTX PRO 6000 | `g7e.4xlarge` |

For the manual tunnel commands below, select the SSH target once. They require
`SKY_CLUSTER`; it may also be an ordinary SSH alias or `user@host`:

```sh
export SKY_CLUSTER=g1-cloud-teleop
```

The existing `g1-l40s` Compose project name remains the default so an upgrade
uses the same containers and persistent volumes. It does not select a GPU
architecture. For a separate deployment, export `COMPOSE_PROJECT_NAME` on the
instance and use that same value for every setup and Compose command. Changing
it creates a separate stack and volume namespace; stop the old stack first
because these stacks share host ports and the display.

SONIC uses TensorRT 10.9 on cloud GPUs, installed from the hash-locked
`containers/images/sim-tensorrt.txt` (regeneration command in its header).
The `sonic-engines` service builds each installed network on the target GPU.
Its writable cache is shared read-only with the API and loop host, and the
loop host's GPU lease prevents compilation while a policy runs. Do not copy
an engine cache from another GPU. Wait for the API's policy readiness after
the engine builder finishes; a running container alone is insufficient.

Run from the Controls repository root. To provision a new instance, choose a
preset and a new cluster name below. Skip provisioning for an existing instance.
Only SSH needs public ingress. The bootstrap installs host prerequisites and
records resolved packages under `~/ethrc-deployment`; it does not start a robot.

```sh
export SKY_CLUSTER=g1-cloud-teleop
# Example: Stockholm; select any compatible European region from the catalog.
sky launch --yes --detach-run --infra aws/eu-north-1 --disk-size 300 \
  -c "$SKY_CLUSTER" sky/cluster/rtx-pro-6000.sky.yaml
sky logs "$SKY_CLUSTER" 1
sky autostop "$SKY_CLUSTER" --yes -i 360 --wait-for none
sky status --refresh
ssh "$SKY_CLUSTER"
```

Set autostop explicitly after launch: the configured remote SkyPilot 0.13 server
does not apply the task resource's autostop during a 0.14 client launch.
`--wait-for none` enforces the six-hour limit despite active jobs or SSH.
Inspect `autostop_lib.get_autostop_config()` on the instance when verifying that
limit; `sky status` alone does not show whether activity postpones it. Do not
reset the timer during normal deployment. Stop earlier when the session ends:
`sky stop --yes "$SKY_CLUSTER"`. Stopping retains billed storage; `sky down`
removes the instance and its disk, so export required artifacts first.

## Transfer private, committed sources

`local-webui-setup.sh` performs this automatically for Controls only. The manual
snapshot path below can also include a WebUI checkout when it is needed:

`snapshot.py` creates independent Git checkouts of Controls, this humanoid-sim and optionally WebUI, including
pinned submodules and SHA-256-verified LFS content. It refuses dirty sources and
copies no source Git configuration, hooks, private keys or ignored files. Remote
tracking refs remain available to the normal submodule-pin build guard.

```sh
python3 sky/cluster/snapshot.py --controls "$CONTROLS_DIR" \
  --webui ../humanoid-webui --output .work/cloud/source.tar.gz
scp .work/cloud/source.tar.gz "$SKY_CLUSTER":~/ethrc-deployment/
```

Record the archive SHA-256 printed by the packager and verify it remotely before
extracting into a new directory. Never extract over an existing deployment.
`snapshot.json` identifies the included repository revisions; submodules retain their
gitlinks. Application builds and validation follow the steps below.

For a slow local uplink, clone the private repositories on the instance using
SSH agent forwarding for that command only, and transfer unpublished Controls
commits as a small Git bundle. Forwarding does not copy private keys. Fetch the
bundle against its prerequisite base commit, detach at the desired revision,
initialize submodules recursively and run `git lfs pull` in every checkout.
Do not leave an agent-forwarding session open for builds or services. Run the
same submodule-pin guard after either transfer method.

## Obtain images and start

`images.sh` is the shared image selection for `build.sh` and `compose.sh`.
The defaults are local build tags. No published Controls image registry is
configured in this repository: the normal setup fetches pinned upstream
sources and dependencies and builds the application images on the instance.

| Environment variable | Default local image |
|---|---|
| `ETHRC_IMAGE` | `ethrc-controls:simulation-gpu` |
| `ETHRC_TELEOP_IMAGE` | `ethrc-controls:teleop` |
| `HSIM_IMAGE` | `humanoid-sim:local` |
| `HSIM_KIT_IMAGE` | `humanoid-sim:kit` |
| `ETHRC_NOVNC_IMAGE` | `ethrc-sim-novnc:local` |

The Controls image includes CUDA and TensorRT. The teleop image provides
XRoboToolkit and the SONIC teleop bridge. Physics and Isaac rendering use the
pinned humanoid-sim images. All Controls services, including the engine builder,
use the same `ETHRC_IMAGE`.

`instance-setup.sh` wraps host preparation, the build path below, service startup
and a read-only API check. It records prepared image IDs in `.work/cloud/prepared`
and serializes setup with a host lock. The lower-level commands remain useful
for published images and deployment diagnosis.

On the instance, from the committed humanoid-sim checkout with `CONTROLS_DIR` set, `setup.sh` obtains the
selected images, verifies CUDA execution and target-built TensorRT inference,
and configures the host display. It does not start the simulation. Its default
mode is `build`; choose `pull` only when published image references are supplied.
Build mode also fetches missing upstream service images, including Envoy.
The host bootstrap runs during Sky provisioning. On a separately provisioned
host, `instance-setup.sh` runs `bootstrap.sh` before image preparation. Bootstrap
restarts Docker only when it must register the NVIDIA runtime; perform initial
host setup before running workloads. The setup user must have Docker
access and permission to run the display setup through `sudo`.

```sh
bash sky/cluster/setup.sh build
bash sky/cluster/compose.sh up -d --no-build --pull never
bash sky/cluster/compose.sh ps
```

Compose uses existing images and pulls missing references; it does not implicitly
rebuild them. Run `build.sh` again after changing source. The old cloud tag
`ethrc-controls:l40s-gpu` is replaced by `ethrc-controls:simulation-gpu`; rebuilding
creates the new tag. An existing deployment can explicitly export
`ETHRC_IMAGE=ethrc-controls:l40s-gpu` to select its already validated image.
Changing image references takes effect on the next `up`, which may recreate
services and end the current control session.

If a release supplies published images, export all five variables above with
its actual image references, preferably immutable `repository@sha256:digest`
references. The wrapper preserves them. Use images built from the compatible
Controls and pinned humanoid-sim revisions; the physics source is still mounted
from this checkout. With those exports set, fetch and validate before starting:

```sh
bash sky/cluster/setup.sh pull
bash sky/cluster/compose.sh up -d --no-build --pull never
```

Use tags when building with `build.sh`: a digest reference can be pulled but
cannot be used as a Docker build tag. Authenticate to a private registry with
Docker's normal credential mechanism before pulling. Neither workflow publishes
images or copies TensorRT engines from another GPU.

The cloud wrapper uses `sky/cluster/compose.sim.cloud.yaml` and the generated
`containers/ingress/cloud.json`. Update direct references to the former
`compose.sim.l40s.yaml` and `ingress/l40s.json` paths when upgrading. Existing
tunnel launchers must supply `SKY_CLUSTER`; there is no implicit L40S target.

The host Xorg uses the NVIDIA driver on display `:99`, an authenticated Unix
socket and no TCP listener. noVNC captures that display; the renderer runs with
`--window` against the existing physics segment. The desktop being visible
does not prove Kit presentation works: verify the actual Isaac viewport and
moving G1 before accepting the stream. Headless cloud presentation must be
tested on the selected driver/Kit versions.

The cloud wrapper defaults to `SIM_ENVIRONMENT=empty`: a flat ground plane,
without the mapped hangar. It retains the existing crane definition centred
over the robot, so Sim Tools can lower the G1 after SONIC starts and release
the rope in place. `HSIM_EMPTY_GANTRY` selects that definition; its centre and
limits come from the simulator's pinned JSON. The physics startup command
regenerates `/run/hsim/empty-gantry.json` by translating that definition to the
origin through `GantryRig.placed`. Set `SIM_ENVIRONMENT=hangar`
explicitly to restore the mapped scene.

To change scenes, stop the current session and recreate services whose
configuration changes. On the instance, from `~/ethrc-deployment/source/controls`:

```sh
export SIM_ENVIRONMENT=hangar  # empty returns to the flat ground plane
export TELEOP_HOST=10.42.0.1   # current operator PC hotspot address
bash sky/cluster/compose.sh stop
bash sky/cluster/compose.sh up -d --no-build --pull missing
```

This ends the policy and control lease. Wait for the physics and API to become
ready, then acquire control, Arm and start the policy and XRoboToolkit again.
A plain Compose `restart` does not apply changed environment variables. The
WebUI reports the environment in Sim Tools but does not offer a scene selector.

Controls starts after the physics segment reports ready with a fresh heartbeat.
Creating a container is insufficient: the first asset/CUDA compilation can
exceed the Controls adapter's connection window. The readiness check opens and
closes the segment without publishing commands or changing its heartbeat.

The overlay grants realtime scheduling and memory-lock permissions to the body,
physics and policy containers and gives the policy host CUDA access. SONIC,
physics and rendering share one GPU; measure their deadlines under concurrent
rendering, CPU, memory and I/O load before declaring the setup usable.

## Connect the operator PC

`local-webui-setup.sh INSTANCE --connect-only` manages the API/viewer forwards
in one foreground command; add `--headset-ip PC_IP` for tracking. The manual
commands below are alternatives, not additional tunnels to run alongside it.

On the operator PC, use the already-built compatible webui and a separate
viewer tunnel:

```sh
# In humanoid-webui:
bun run preview --host 127.0.0.1 --port 5173 --strictPort
# In Controls, another terminal:
systemd-run --user --unit=ethrc-cloud-view-tunnel --collect \
  --property=Restart=always --property=RestartSec=3s \
  --setenv="SKY_CLUSTER=${SKY_CLUSTER:?Select the instance SSH target}" \
  /bin/bash "$PWD/sky/cluster/tunnel.sh" view
```

Open `http://127.0.0.1:5173/` and connect to `https://127.0.0.1:8082`.
Trust the instance ingress certificate at that HTTPS address when prompted.
Monitor → Isaac uses forwarded port 6080; Rerun uses 9090 and 9876. Port 8083
is the ingress reachability probe. All remote application ports bind loopback.

### How SSH reaches the robot API

`tunnel.sh view` explicitly configures SSH local port forwarding. Its API
connection includes the equivalent of this rule (shown here for explanation;
use the supervised viewer command above for normal operation):

```sh
ssh -N -L 127.0.0.1:8082:127.0.0.1:8082 "$SKY_CLUSTER"
```

The first `127.0.0.1:8082` is the listener on the operator PC. The second is
the destination as seen from the cloud instance. When the WebUI connects to
the local listener, the local SSH client asks the remote SSH server to open a
TCP connection to the instance's `127.0.0.1:8082`, where the robot API ingress
listens. SSH then carries the connection's bytes in both directions:

```text
WebUI → PC localhost:8082 → encrypted SSH connection → instance localhost:8082 → API ingress
```

SSH uses port 8082 because the forwarding rule names it; it does not discover
the API. The ingress handles an ordinary HTTPS connection and does not need
to know about SSH. Requests, responses and streaming telemetry all travel
through that forwarded connection. SSH transports the HTTPS bytes without
interpreting the API or rendering/re-encoding video; the Isaac and Rerun
viewers use their own forwarded ports listed above.

The local and remote port numbers need not match. For example,
`-L 127.0.0.1:9999:127.0.0.1:8082` would expose the same remote API at
`https://127.0.0.1:9999` on the operator PC. Each `127.0.0.1` refers to its own
machine: run the tunnel on the PC running the browser. The instance's public
IP is used by SSH; enter the local forwarded HTTPS address in the WebUI.

This keeps application ports on the instance's loopback interface, with only
SSH requiring public ingress, and uses the existing SSH authentication. Keep
the tunnel running while using the WebUI or viewers. Closing it disconnects
those clients; it does not stop the cloud containers.

### Operating the connected simulation

**Sim Tools → Reset** returns the plant upright, paused and disarmed. A successful
reset replaces the API runtime and ends its old control lease. After the WebUI
reconnects, acquire control again and Arm/start the policy in Run; another Reset
would repeat the replacement. With the policy Running, lower the gantry until
the feet contact the ground, then release the rope.

The viewer command supervises separate API and VNC/Rerun SSH connections so bulk
viewing cannot queue ahead of API requests on the same TCP stream. If either
forward fails, both close. The local systemd user service restarts the pair
after three seconds, allowing recovery from SSH timeouts without repeatedly
retrying a failed connection in a tight loop. Stop any manually started
`tunnel.sh view` before starting this service so its ports are available.
This transient service must be started again after the PC reboots.

Check its state and logs with `systemctl --user status ethrc-cloud-view-tunnel`
and `journalctl --user -u ethrc-cloud-view-tunnel -n 30`. Stop it with
`systemctl --user stop ethrc-cloud-view-tunnel` when finished. This supervises
only the local API/viewer forwards; it does not renew control leases or restart
the headset connection. Check fresh WebUI telemetry and the actual noVNC
viewport after reconnecting; an active service alone does not prove readiness.

The cloud ingress compresses gRPC-Web responses before TLS. SSH compression
cannot shrink the already encrypted HTTPS stream. Its bootstrap is generated in Controls:

```sh
cd "$CONTROLS_DIR"
PYTHONPATH=api/ingress python3 - <<'PY' > containers/ingress/cloud.json
import json
from config import bootstrap, DEFAULT_ORIGINS
print(json.dumps(bootstrap("core-body:50051", DEFAULT_ORIGINS, compress_grpc_web=True), indent=2))
PY
```

When ready for the headset, start `bash sky/cluster/tunnel.sh pico
HOTSPOT_IP` in its own terminal. Enter that hotspot IP in the PICO app. The TCP
forward reaches the remote PC Service on 63901; it does not forward UDP discovery.
This dedicated SSH connection compresses the plaintext tracking stream before
encryption to reduce WAN backlog. Observe its socket queues with the actual
headset; compression alone does not establish capture-to-execution freshness.
Set `TELEOP_HOST=HOTSPOT_IP` when starting the stack to advertise the local address
in the operator's connection hint. Actual headset freshness, tracking and
disconnect recovery still require a live headset check: confirm fresh tracking,
observe capture-to-execution age, disconnect the headset, verify stale tracking
is rejected and reconnect deliberately before resuming input.

## Validation of the startup scripts

The startup entrypoints are covered by command-boundary tests for packaging,
setup/reuse, failed stages and tunnel cleanup. Full end-to-end execution of the
new entrypoints on a supported GPU with a live headset is still pending; the
historical L40S session is evidence for the underlying stack, not this new
automation. The resource-isolation measurements described above remain required.

## Stop the session

Before removing containers, save image IDs, `/opt/ethrc/build.json`, the
rendered Compose configuration and validation logs with `~/ethrc-deployment`.
Stop the policy through the WebUI and verify it ends, stop XRoboToolkit and
release control. On the instance, from the humanoid-sim checkout with `CONTROLS_DIR` set:

```sh
bash sky/cluster/compose.sh down
```

On the operator PC, stop `local-webui-setup.sh` with Ctrl-C. If using the manual
WebUI preview/headset terminals, stop those too. Stop the optional systemd viewer
tunnel only if you started it, then stop the SkyPilot instance:

```sh
systemctl --user stop ethrc-cloud-view-tunnel
sky stop --yes "$SKY_CLUSTER"
```

For a host managed outside SkyPilot, use its provider's stop procedure instead.
Stopping retains billed disk storage.
