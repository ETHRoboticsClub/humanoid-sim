# G1 Isaac Lab setup on the L40S instance

Run the `sky/cluster` commands from a humanoid-sim checkout with `CONTROLS_DIR` set to the
Controls checkout ([cluster setup](README.md)).

For a new deployment, use the shared [cloud teleop setup](README.md)
and its [agentic setup procedure](agentic-setup.md).
This page records the original L40S session; its instance names, source
revisions and network addresses are historical examples.

This guide reproduces the cloud simulation setup used on 2026-10-28: a Unitree
G1 on flat ground, SONIC inference and Isaac rendering on an AWS instance, and a
local PICO headset connected through SSH. It operates a simulated robot only.
For the short operator workflow, see
[Using humanoid-webui with Isaac Lab](webui.md).
Run each step in its stated location and stop on a failed command before
continuing. Provisioning and build commands are for setup; they are not needed
each time an operator reconnects.

## What runs where

| Location | Responsibilities |
| --- | --- |
| PICO headset | XRoboToolkit app, controllers and body tracking from the feet trackers. |
| Operator PC | 5 GHz Wi-Fi hotspot, SSH tunnels, local humanoid-webui and browser. |
| L40S instance | Controls/Robot API, G1 physics, SONIC, XRoboToolkit PC Service and SDK, teleop bridge, Isaac renderer and noVNC. |

```mermaid
flowchart LR
    PICO["PICO · XRoboToolkit"] -->|"Wi-Fi · TCP 63901"| PC["PC hotspot · 10.42.0.1"]
    PC -->|"Dedicated SSH tunnel"| XRT["Instance · XRoboToolkit PC Service + SDK"]
    XRT --> TRACK["ethrc_teleop · Robot API tracking"]
    TRACK --> BRIDGE["ethrc_sonic_teleop · PICO manager"]
    BRIDGE --> SONIC["SONIC · GPU inference"]
    SONIC --> CONTROLS["Joint Host · simulated Unitree devices"]
    CONTROLS --> PHYSICS["humanoid-sim · Isaac Lab / Newton MJWarp"]
    PHYSICS -->|"Plant truth"| KIT["Isaac Sim / Kit renderer"]
    KIT --> VNC["Xorg :99 · noVNC"]
    VNC -->|"Viewer SSH tunnel"| BROWSER["Local browser · humanoid-webui"]
    BROWSER <-->|"API SSH tunnel"| API["Instance · HTTPS ingress / Robot API"]
```

Physics and rendering are separate processes. The Isaac renderer reads the
same simulated plant; it does not run a second physics simulation. The PC does
not need Isaac, SONIC or the XRoboToolkit PC Service installed locally.
CloudXR and the IsaacCapture/Isaac Teleop client are not used in this pipeline.

## Recorded deployment

| Item | Value used in this session |
| --- | --- |
| SkyPilot API | `https://sky.ethrobotics.ch` |
| Cluster / SSH alias | `g1-l40s-teleop` |
| Instance | AWS `g6e.2xlarge`, on-demand, 8 vCPUs, 64 GiB RAM, one L40S, 300 GB disk |
| Region / zone | `us-east-2` / `us-east-2c` (Ohio) |
| Public IP at deployment | `18.216.145.113`; resolve it again after an instance restart |
| Robot ID in this session | `ip-172-31-34-128`; the API discovers it automatically |
| Remote Controls directory | `~/ethrc-deployment/source/controls` |
| NVIDIA driver | `580.159.04` |
| Robot description | `g1_29dof_with_hand_rev_1_0_description` |
| Default scene / support | `empty` / suspended from the simulated gantry |
| Policy | `gear-sonic-v1.1` |

The compatible source set was:

| Repository | Revision |
| --- | --- |
| Controls deployed source | `9f999978e4ed117a333d748d2ecbd13a9595f876` |
| `third_party/humanoid-sim` | `ba994136a9c88129352dc12dcf95507c73443cf7` |
| humanoid-webui | `ddf4c484af6aaf0ad8ccd856de0e4c76287a489b` |
| humanoid-urdf | `3648bd15169937b621feea79027f8ed17bd5de91` |

The simulator revision includes fixes for rendering while paused and for stale
drive feedback after Reset. Keep these fixes when selecting a newer revision.
The existing Controls GPU image was built at `99405c42a0dfd89f327e0dd7b7cdd58265e8b187`
and the teleop image at `e6ac89128c18f04b7deb35b9e2e77acdcbd8d2c5`; the simulator
runs the pinned source through its editable source mount. Record both image
provenance and source revisions, rather than treating the checkout HEAD as the
revision of every running image. A fresh deployment below builds all images
from its selected source set.

## Connection measurements

### Stockholm over Starlink

Tested Stockholm only: `europe-rtx6000` (`16.170.168.100`). These measurements
describe the operator's Starlink connection to that instance at the time of
testing, not the Ohio L40S deployment above.

| Round-trip latency | Median | p99 | Failed probes |
| --- | ---: | ---: | ---: |
| TCP echo | 49 ms | 149 ms | 0/500 |
| UDP echo | 50 ms | 177 ms | 1/500 |

TCP bandwidth, using four parallel streams:

- Upload to Stockholm: **3.8 Mbit/s**
- Download from Stockholm: **36.0 Mbit/s**

TCP retransmissions occurred in both directions.

Retested Stockholm using the same method:

| Metric | Before | Retest |
| --- | ---: | ---: |
| TCP median RTT | 49 ms | 31 ms |
| TCP p99 RTT | 149 ms | 240 ms |
| UDP median RTT | 50 ms | 32 ms |
| UDP p99 RTT | 177 ms | 179 ms |
| TCP upload to Stockholm | 3.8 Mbit/s | 76.3 Mbit/s |
| TCP download from Stockholm | 36.0 Mbit/s | 24.1 Mbit/s |

The retest used 500 probes per protocol: zero TCP failures and one UDP loss.

### US East L40S over the operator machine's Wi-Fi

Measured from the operator machine's Wi-Fi to `isaac-lab-teleop`
(`54.80.61.36`), the US East L40S instance.

| Protocol | Median RTT | p99 RTT | Timeouts |
| --- | ---: | ---: | ---: |
| TCP | 118 ms | 244 ms | 0/500 |
| UDP | 122 ms | 311 ms | 1/500 |

Latency used 64-byte echoes; UDP percentiles exclude the timed-out packet.

RTT comparison for the US East instance (all latency values in milliseconds):

| Protocol | Run | Minimum | Median | p95 | p99 | Maximum | Timeouts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TCP | Previous | 101.3 | 117.9 | 187.4 | 244.0 | 474.9 | 0/500 |
| TCP | Latest | 99.8 | 103.1 | 249.6 | 307.4 | 418.5 | 0/500 |
| UDP | Previous | 100.5 | 121.9 | 245.8 | 311.0 | 413.0 | 1/500 |
| UDP | Latest | 99.5 | 104.4 | 250.3 | 376.1 | 487.8 | 1/500 |

| Protocol | Upload to server | Download from server |
| --- | ---: | ---: |
| TCP | 4.1 Mbit/s | 5.7 Mbit/s |
| UDP | 24.1 Mbit/s, 3.5% loss at 25 Mbit/s offered | 99.5 Mbit/s, 0.48% loss at 100 Mbit/s offered |

Higher UDP upload rates caused heavy loss: about 40% at 50 Mbit/s offered.

### Frankfurt — RTX Pro 6000 (`g7e.4xlarge`)

Direct connection, 500 probes per protocol.

| Protocol | Median RTT | p95 RTT | p99 RTT | Lost probes |
| --- | ---: | ---: | ---: | ---: |
| TCP | 9.8 ms | 104.9 ms | 164.8 ms | 0/500 |
| UDP | 9.3 ms | 31.5 ms | 121.2 ms | 0/500 |

## 1. Prepare the local sources and tools

Use Linux with Git, Git LFS, `uv`, Bun, OpenSSH and an authenticated SkyPilot
client. This session used SkyPilot `0.14.1` and Bun `1.4.3`. The PC needs a
5 GHz hotspot-capable Wi-Fi adapter and a working internet uplink; we used two
Wi-Fi adapters so creating the hotspot did not disconnect the cloud connection.

Use a reviewed Controls revision containing both the L40S deployment and the
dataset-recording backend, with humanoid-webui beside it. For a fresh local
checkout after that integration is merged, clone Controls and its pinned
submodules:

```bash
git clone --recurse-submodules \
  git@github.com:ETHRoboticsClub/ETHRC-Humanoid-Controls.git
cd ETHRC-Humanoid-Controls
```

If the deployment checkout already exists, use it instead of cloning over it.
Keep existing unrelated work intact. Before deploying a revision under review,
check out its integration branch explicitly and record its commit.

**Operator PC, Controls repository root:**

```bash
export G1_CONTROLS_DIR="$PWD"
export G1_WEBUI_DIR="$(dirname "$PWD")/humanoid-webui"
git status --short
git submodule update --init --recursive
git lfs pull
git submodule foreach --recursive 'git lfs pull'
git submodule status --recursive
```

`humanoid-sim` is already a pinned submodule; do not replace it with a separate
checkout of its latest branch. Preserve unrelated work in existing checkouts.
If humanoid-webui is missing, clone and select the compatible revision:

```bash
git clone git@github.com:ETHRoboticsClub/humanoid-webui.git "$G1_WEBUI_DIR"
git -C "$G1_WEBUI_DIR" checkout --detach ddf4c484af6aaf0ad8ccd856de0e4c76287a489b
```

Check the existing WebUI revision instead if it is already present. For a new
source combination, generate its API bindings from the selected Controls tree
and validate compatibility; independently updating only one repository is not
an established deployment.

## 2. Launch the GPU instance

For an existing running session, check `sky status --refresh` and reuse it.
For a new deployment, the committed
[SkyPilot task](../../sky/cluster/l40s.sky.yaml) selects the instance above.
The final session used Ohio after the earlier Europe-region attempts.

**Operator PC, Controls repository root:**

```bash
sky api login -e https://sky.ethrobotics.ch
sky launch --yes --detach-run -c g1-l40s-teleop sky/cluster/l40s.sky.yaml
sky logs g1-l40s-teleop 1
sky autostop g1-l40s-teleop --yes -i 360 --wait-for none
sky status --refresh
sky status --ip g1-l40s-teleop
ssh g1-l40s-teleop
```

The explicit autostop command sets a six-hour limit even while SSH or jobs are
active. It was necessary with this client/server combination despite the YAML
setting. Run it once at session provisioning; repeating it resets the timer.
The bootstrap prepares Docker, NVIDIA Container Toolkit and display packages;
it does not start the simulator. Only SSH needs public ingress.

## 3. Transfer the committed source and assets

The deployment initially used remote Git clones with command-scoped SSH agent
forwarding, followed by Git bundles for unpublished changes. The repository's
snapshot tool provides one transfer containing the compatible repositories,
submodules, Git metadata and verified LFS assets, without copying private keys
or ignored local files. Use this path for a fresh instance:

**Operator PC, Controls repository root:**

```bash
python3 sky/cluster/snapshot.py --controls "$CONTROLS_DIR" \
  --webui "$G1_WEBUI_DIR" --output .work/g1-setup/source.tar.gz
(
  cd .work/g1-setup
  sha256sum source.tar.gz > source.tar.gz.sha256
)
scp .work/g1-setup/source.tar.gz .work/g1-setup/source.tar.gz.sha256 \
  g1-l40s-teleop:~/ethrc-deployment/
```

The packager requires clean committed repositories and submodules at their
recorded pins. It refuses to overwrite an existing archive; choose a new output
path for a later snapshot. Commit only task-owned changes, not unrelated edits.

**Instance, fresh deployment directory:**

```bash
(
  set -euo pipefail
  cd ~/ethrc-deployment
  sha256sum -c source.tar.gz.sha256
  mkdir source
  tar -xzf source.tar.gz -C source
  cat source/snapshot.json
  cd source/controls
  git submodule status --recursive
  bash containers/images/check-submodule-pins.sh
)
```

`mkdir source` intentionally fails if a deployment already exists. Do not extract
over a running checkout. See the [cluster deployment notes](README.md)
for the remote-clone alternative on a slow uplink. For incremental Git-bundle
updates, transfer each changed submodule as well as its parent commit, verify the
bundle prerequisites and use `git fetch --no-recurse-submodules` to avoid an
unintended private GitHub fetch on the instance.

## 4. Build the images and configure the display

**Instance, `~/ethrc-deployment/source/controls`:**

```bash
cd ~/ethrc-deployment/source/controls
export PATH="$HOME/.local/bin:$PATH"
nvidia-smi
uv --version
docker compose version
docker buildx version
bash sky/cluster/build.sh
bash sky/cluster/display/setup.sh
systemctl is-active ethrc-sim-display.service
```

The instance must have `uv` and usable Docker/Buildx access; these were available
in the SkyPilot host used here. The [build script](../../sky/cluster/build.sh)
builds the Controls `simulation-gpu` image, teleop image, humanoid-sim physics
image, Isaac Sim/Kit image and noVNC image. Its CUDA probe executes an ONNX
operation and checks the recorded provider; merely finding a CUDA library does
not establish GPU inference. SONIC itself must also be checked while running.

The display setup starts authenticated NVIDIA Xorg on `:99` without a physical
monitor or X TCP listener. Kit renders its window there, and noVNC streams that
desktop. Image and model downloads plus the first asset/CUDA compilation take
time; inspect build/startup output rather than repeatedly restarting.

## 5. Start G1 physics, Controls, SONIC services and noVNC

**Instance, `~/ethrc-deployment/source/controls`:**

```bash
cd ~/ethrc-deployment/source/controls
export TELEOP_HOST=10.42.0.1
export SIM_ENVIRONMENT=empty

# One-time token installation for dataset upload. Use a fine-grained token with
# write access only to the intended Hugging Face namespace.
install -d -m 700 "$HOME/.config/ethrc/huggingface"
read -r -s -p 'Hugging Face token: ' HF_TOKEN
printf '\n'
printf '%s' "$HF_TOKEN" > "$HOME/.config/ethrc/huggingface/token"
unset HF_TOKEN
chmod 600 "$HOME/.config/ethrc/huggingface/token"
export HF_TOKEN_DIR="$HOME/.config/ethrc/huggingface"

bash sky/cluster/compose.sh up -d --no-build --pull missing
bash sky/cluster/compose.sh ps -a
bash sky/cluster/compose.sh logs --tail 80 policy-install humanoid-sim core-body robot-api loop-host
```

On later starts, export `HF_TOKEN_DIR` again before running the Compose wrapper;
do not put the token itself in shell history, Git or Compose files. The Robot API
reports `upload.token_missing` when this mount is absent.

Always use the [cloud Compose wrapper](../../sky/cluster/compose.sh). It selects
the G1 description, GPU image tags, deployment overlays, loopback headset binding
and flat-ground gantry configuration. `TELEOP_HOST` is the address the **PICO can
reach on the operator PC**, used in the connection hint; it is not the cloud IP.

Expected readiness:

- `humanoid-sim`, `core-body` and `loop-host` become healthy. Controls waits for
  fresh physics before starting. The first asset/kernel compilation can take
  several minutes.
- `robot-api`, `teleop`, `sonic-teleop`, `humanoid-sim-sensors`,
  `humanoid-sim-viewer`, `rtx-cameras`, `ingress` and `novnc` run. A running
  `teleop` container does not start XRoboToolkit until the operator selects Start.
- The one-shot `policy-install` and `ingress-tls` services exit. Inspect the
  policy installer log: it can exit successfully after reporting a failed
  download. Confirm `gear-sonic-v1.1` appears in the WebUI.

The G1 policy bundles are installed from the pinned
[SONIC bundle lock](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/scripts/policy/sonic_bundles.yaml), approximately 1 GB on first
use. Do not substitute an untracked checkpoint or copy gains into the guide.

Save deployment identity outside Git, for example:

```bash
mkdir -p ~/ethrc-deployment/evidence
git rev-parse HEAD > ~/ethrc-deployment/evidence/controls-revision.txt
git submodule status --recursive > ~/ethrc-deployment/evidence/submodules.txt
docker inspect --format '{{.Config.Image}} {{.Image}}' \
  g1-l40s-core-body-1 g1-l40s-teleop-1 \
  g1-l40s-humanoid-sim-1 g1-l40s-humanoid-sim-sensors-1 \
  > ~/ethrc-deployment/evidence/images.txt
docker cp g1-l40s-core-body-1:/opt/ethrc/build.json \
  ~/ethrc-deployment/evidence/controls-build.json
docker cp g1-l40s-teleop-1:/opt/ethrc/build.json \
  ~/ethrc-deployment/evidence/teleop-build.json
```

## 6. Connect the local WebUI and live viewer

**Operator PC, Controls repository root:**

```bash
systemd-run --user --unit=ethrc-l40s-view-tunnel --collect \
  --property=Restart=always --property=RestartSec=3s \
  --setenv=SKY_CLUSTER=g1-l40s-teleop \
  /bin/bash "$PWD/sky/cluster/tunnel.sh" view
systemctl --user status ethrc-l40s-view-tunnel
```

If this service is already active, reuse it. Stop a manually started `tunnel.sh
view` before creating the service to avoid occupied ports. This is a transient
user service: start it again after rebooting the PC. It supervises separate API
and viewer SSH connections and restarts both if either fails. It does not renew
robot control leases.

**Operator PC, WebUI terminal:**

```bash
cd "$G1_WEBUI_DIR"
bun install --frozen-lockfile
CONTROLS_DIR="$G1_CONTROLS_DIR" bun run build
bun run preview --host 127.0.0.1 --port 5173 --strictPort
```

Set the two checkout paths explicitly if this is a new terminal. The build
generates API bindings from this Controls checkout. For an unchanged, already
built WebUI, only the preview command is needed. Keep its terminal running.
Do not start `bun run stack:up`: that creates another local test runtime rather
than connecting this browser to the L40S.

| Open on the operator PC | Purpose |
| --- | --- |
| `http://127.0.0.1:5173/` | WebUI; enter `https://127.0.0.1:8082` as its runtime endpoint. |
| `https://127.0.0.1:8082/` | Accept the instance's self-signed certificate if prompted, then return to the WebUI. |
| `http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale` | Standalone view of the same noVNC desktop embedded in Monitor → Isaac. |

Keep port `5173`: the ingress allows the expected browser origin. Verify
**Connected**, **Simulation**, fresh state, and the actual G1 in **Monitor →
Isaac** or **Sim Tools → Isaac**. A desktop connection alone does not prove
the renderer is updating. The Run page's browser-rendered model and the Isaac
noVNC view are separate; a model-fetch error does not by itself mean Isaac failed.

## 7. Connect the PICO through the 5 GHz hotspot

1. Keep the PC's internet uplink connected. Create or enable a NetworkManager
   hotspot on the dedicated Wi-Fi adapter, with SSID `teleop-sim`, a password,
   5 GHz band (`a`), IPv4 sharing and PC address `10.42.0.1/24`. On this PC the
   profile is `USB-Hotspot`, adapter `wlxec750c68bb7d`; the independent uplink
   uses `wlxec750c68cab5`. Adapter names will differ on another PC.
2. Connect the PICO to that hotspot. Verify the PC address; do not assume the
   headset's address is `10.42.0.1`. In this session the headset used `10.42.0.57`.
3. Start the dedicated headset tunnel below and leave it running.
4. In WebUI **Run**, acquire the lease, select **XRoboToolkit**, and click
   **Start XRoboToolkit**. Selecting its radio button alone does not start it.
5. In the headset's XRoboToolkit app, enter PC address **`10.42.0.1`**, connect,
   and enable **Send**. Disable **Switch w/ A Button** so A does not turn off
   transmission when used in SONIC button combinations. Wake both controllers
   and complete the headset's body/feet-tracker setup.
6. Wait for actual tracked inputs in the WebUI. “XRoboToolkit running” alone
   means the backend started, not that tracking is arriving.

**Operator PC, Controls repository root, headset tunnel terminal:**

```bash
nmcli -f NAME,TYPE,DEVICE connection show --active
nmcli -g 802-11-wireless.ssid,802-11-wireless.band,ipv4.method connection show USB-Hotspot
ip -br -4 addr
bash sky/cluster/tunnel.sh pico 10.42.0.1
```

The data path is local TCP `10.42.0.1:63901` → dedicated compressed SSH →
instance loopback TCP `63901` → XRoboToolkit PC Service. Its SDK talks to the
service on TCP `60061` inside the instance. The teleop bridge starts the PICO
manager when a running policy is assigned to that input source; the manager
does not listen directly to the PC's SSH tunnel.

SSH local forwarding does not carry UDP. That is compatible with this tested
path because XRoboToolkit tracking uses TCP; UDP `29888` is discovery, which
we bypass by entering the PC address manually. No public cloud port `63901`,
VNC port or API port is needed. The instance's HTTPS **ingress** is the reverse
proxy in front of the Robot API, reached through SSH; it is distinct from an
AWS security-group inbound rule. If the PC firewall blocks the headset, allow
TCP `63901` from the hotspot network on the hotspot interface.

## 8. Start the policy and teleoperate

Follow the [short WebUI guide](webui.md#start-teleoperation):
acquire lease → Arm → SONIC Rollout → wait for Running → lower onto the floor →
release the rope → assign teleop → calibrate with **A+B+X+Y**. Test Walk before
switching to Whole body with **A+X**. Keep the noVNC stream visible.

A policy listing, a running backend, or accepted tracking frames alone does not
prove teleoperation. Check the policy's actual state, accepted/applied input,
and corresponding robot motion in the live viewport.

## 9. Change scenes or recover a session

Use **Sim Tools → Reset** to recover the robot within the current scene. It
returns the plant upright, paused and disarmed, replaces the authority runtime
and ends its old lease. Wait for reconnection, acquire a new lease, then Arm;
do not repeatedly Reset just because the old lease disappeared.

To change the environment, restart the session with the new configuration.
There is no WebUI scene selector yet.

**Instance, `~/ethrc-deployment/source/controls`:**

```bash
cd ~/ethrc-deployment/source/controls
export TELEOP_HOST=10.42.0.1
export SIM_ENVIRONMENT=hangar  # use empty to return to flat ground
bash sky/cluster/compose.sh stop
bash sky/cluster/compose.sh up -d --no-build --pull missing
```

This ends the policy and lease. Wait for readiness, then repeat the operator
workflow and restart XRoboToolkit. Plain Compose `restart` does not apply a
changed environment variable. Changing the noVNC camera view needs no scene
restart; the viewer is not the physics-control interface.

| Symptom | Check / recovery |
| --- | --- |
| WebUI cannot connect | Check Sky status, SSH, `ethrc-l40s-view-tunnel`, the certificate and endpoint. Use `journalctl --user -u ethrc-l40s-view-tunnel -n 30`. Confirm fresh state after reconnection. |
| noVNC connects but no Isaac view appears | Check `ethrc-sim-display.service`, `humanoid-sim-sensors` and `novnc` logs. Confirm Kit has finished starting. |
| Reset shows the old pose, or Arm returns to a twisted pose | Verify the pinned simulator includes the paused-render and reset-feedback fixes above. Reset feedback must describe the new pose before Arm. |
| XRoboToolkit runs but tracks nothing | Check headset Send, controllers/trackers, Wi-Fi IP and the separate `pico` SSH terminal. Reconnect the headset after a backend restart. |
| Policy is missing | Read `policy-install` logs and check the pinned bundle download. A zero installer exit status is insufficient. |
| Controller combinations do nothing | Confirm both controllers are tracked, Send stays on, and the running policy is assigned with **Drive … from teleop**. |
| Lease expires or another browser controls the robot | Check the connection and active browser owner. Reacquire only after the old lease ends; inspect the operation state before starting again. |
| Stopped policy leaves a gain reservation blocking another run | Preserve the error/logs, then use the normal simulation Reset recovery. This was observed and remains an unresolved recovery defect. |

Useful passive diagnostics on the instance:

```bash
cd ~/ethrc-deployment/source/controls
bash sky/cluster/compose.sh ps -a
bash sky/cluster/compose.sh logs --tail 100 robot-api loop-host teleop sonic-teleop
bash sky/cluster/compose.sh logs --tail 100 humanoid-sim humanoid-sim-sensors novnc
nvidia-smi
```

On the PC, `ss -ltn` verifies listeners; `ss -tnp` helps inspect TCP queues.
The WAN headset stream accumulated substantial queued data even with SSH
compression. Instance receipt timestamps are not headset capture timestamps.

## 10. End the session

Stop the policy through the WebUI and confirm its reported state. Stop
XRoboToolkit and release your lease. Save any required recordings and logs.

**Instance:**

```bash
cd ~/ethrc-deployment/source/controls
bash sky/cluster/compose.sh down
```

**Operator PC:** stop the WebUI preview and headset tunnel with Ctrl+C, then:

```bash
systemctl --user stop ethrc-l40s-view-tunnel
sky stop --yes g1-l40s-teleop
```

Stopping the instance retains billed disk storage. `sky down` removes the
instance and disk; use it only when the deployment data is no longer needed.
For a later session, start the retained instance with `sky start`, refresh Sky
status/SSH configuration, establish that session's autostop, and repeat steps
5–8 with the existing source and images. Check the display service after boot.

## Evidence and remaining limits

During this session, SONIC GPU execution, concurrent noVNC viewing, gantry
lowering/release, real PICO tracking and accepted/applied teleop input were
observed. The reset-feedback CUDA regression failed on the old code and passed
on the fix; two subsequent live WebUI Reset → Arm trials kept the G1 upright.
The renderer's paused-pose behavior was also checked in the live viewer.

This does not yet establish a complete headset-motion-to-robot-motion acceptance
test. Remaining work includes capture-to-execution latency/backlog measurement,
coordinate/floor calibration, exact headset/app/tracker versions, and mode and
disconnect/recovery checks. Controller tracking was intermittent in the latest
tracking check. Browser lease/renewal failures and the gain-reservation recovery
defect were also observed. Full adversarial timing/isolation qualification was
explicitly deferred for this basic remote simulation trial; this is not a
physical-robot readiness claim.

The detailed execution checkpoint is in `plan.md` (not in the repository). Deployment evidence
is under `~/ethrc-deployment/evidence` on the instance and `.work/l40s` in the
task Controls checkout. Module contracts remain in [teleop](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/teleop.md),
[SONIC](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/sonic.md) and [simulator bringup](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/sim-bringup.md).
