# G1 Isaac Lab setup on a cloud GPU instance

Run the `sky/cluster` commands from a humanoid-sim checkout with `CONTROLS_DIR` set to the
Controls checkout ([cluster setup](README.md)).

For the automated deployment, use the shared [cloud teleop setup](README.md)
and its [agentic setup procedure](agentic-setup.md). This page is the manual setup:
a Unitree G1 on flat ground, SONIC inference and Isaac rendering on an AWS instance, and a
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
| GPU instance | Controls/Robot API, G1 physics, SONIC, XRoboToolkit PC Service and SDK, teleop bridge, Isaac renderer and noVNC. |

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

## 1. Prepare the local sources and tools

Use Linux with Git, Git LFS, `uv`, Bun, OpenSSH and an authenticated SkyPilot
client. The PC needs a 5 GHz hotspot-capable Wi-Fi adapter and a working internet
uplink; a second Wi-Fi adapter keeps the cloud connection up while the hotspot runs.

Use a reviewed Controls revision containing the dataset-recording backend, with
humanoid-webui beside it. For a fresh local
checkout, clone Controls with its pinned submodules beside humanoid-sim:

```bash
git clone --recurse-submodules \
  git@github.com:ETHRoboticsClub/ETHRC-Humanoid-Controls.git
git clone --recurse-submodules git@github.com:ETHRoboticsClub/humanoid-sim.git
cd humanoid-sim
```

If the deployment checkout already exists, use it instead of cloning over it.
Keep existing unrelated work intact. Before deploying a revision under review,
check out its integration branch explicitly and record its commit.

**Operator PC, humanoid-sim checkout:**

```bash
export CONTROLS_DIR="$(dirname "$PWD")/ETHRC-Humanoid-Controls"
export G1_WEBUI_DIR="$(dirname "$PWD")/humanoid-webui"
git status --short
git -C "$CONTROLS_DIR" status --short
git -C "$CONTROLS_DIR" submodule update --init --recursive
git -C "$CONTROLS_DIR" lfs pull
git -C "$CONTROLS_DIR" submodule foreach --recursive 'git lfs pull'
git -C "$CONTROLS_DIR" submodule status --recursive
```

The simulator images are built from Controls' pinned `third_party/humanoid-sim`;
this humanoid-sim checkout supplies only `sky/cluster`. Preserve unrelated work in existing checkouts.
If humanoid-webui is missing, clone and select the compatible revision:

```bash
git clone git@github.com:ETHRoboticsClub/humanoid-webui.git "$G1_WEBUI_DIR"
git -C "$G1_WEBUI_DIR" checkout --detach <compatible-revision>
```

Check the existing WebUI revision instead if it is already present. For a new
source combination, generate its API bindings from the selected Controls tree
and validate compatibility; independently updating only one repository is not
an established deployment.

## 2. Launch the GPU instance

For an existing running session, check `sky status --refresh` and reuse it.
For a new deployment, the committed
[SkyPilot task](../../sky/cluster/l40s.sky.yaml) selects an L40S instance.

**Operator PC, humanoid-sim checkout:**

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
active. Run it once after provisioning; repeating it resets the timer.
The bootstrap prepares Docker, NVIDIA Container Toolkit and display packages;
it does not start the simulator. Only SSH needs public ingress.

## 3. Transfer the committed source and assets

The deployment initially used remote Git clones with command-scoped SSH agent
forwarding, followed by Git bundles for unpublished changes. The repository's
snapshot tool provides one transfer containing the compatible repositories,
submodules, Git metadata and verified LFS assets, without copying private keys
or ignored local files. Use this path for a fresh instance:

**Operator PC, humanoid-sim checkout:**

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

**Instance, `~/ethrc-deployment/source/humanoid-sim`:**

```bash
cd ~/ethrc-deployment/source/humanoid-sim
export CONTROLS_DIR="$HOME/ethrc-deployment/source/controls"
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

**Instance, `~/ethrc-deployment/source/humanoid-sim`:**

```bash
cd ~/ethrc-deployment/source/humanoid-sim
export CONTROLS_DIR="$HOME/ethrc-deployment/source/controls"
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
git -C "$CONTROLS_DIR" rev-parse HEAD > ~/ethrc-deployment/evidence/controls-revision.txt
git rev-parse HEAD > ~/ethrc-deployment/evidence/humanoid-sim-revision.txt
git -C "$CONTROLS_DIR" submodule status --recursive > ~/ethrc-deployment/evidence/submodules.txt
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

**Operator PC, humanoid-sim checkout:**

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
CONTROLS_DIR="$CONTROLS_DIR" bun run build
bun run preview --host 127.0.0.1 --port 5173 --strictPort
```

Set the two checkout paths explicitly if this is a new terminal. The build
generates API bindings from this Controls checkout. For an unchanged, already
built WebUI, only the preview command is needed. Keep its terminal running.
Do not start `bun run stack:up`: that creates another local test runtime rather
than connecting this browser to the instance.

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
   headset's address is `10.42.0.1`.
3. Start the dedicated headset tunnel below and leave it running.
4. In WebUI **Run**, acquire the lease, select **XRoboToolkit**, and click
   **Start XRoboToolkit**. Selecting its radio button alone does not start it.
5. In the headset's XRoboToolkit app, enter PC address **`10.42.0.1`**, connect,
   and enable **Send**. Disable **Switch w/ A Button** so A does not turn off
   transmission when used in SONIC button combinations. Wake both controllers
   and complete the headset's body/feet-tracker setup.
6. Wait for actual tracked inputs in the WebUI. “XRoboToolkit running” alone
   means the backend started, not that tracking is arriving.

**Operator PC, humanoid-sim checkout, headset tunnel terminal:**

```bash
nmcli -f NAME,TYPE,DEVICE connection show --active
nmcli -g 802-11-wireless.ssid,802-11-wireless.band,ipv4.method connection show USB-Hotspot
ip -br -4 addr
SKY_CLUSTER=g1-l40s-teleop bash sky/cluster/tunnel.sh pico 10.42.0.1
```

The data path is local TCP `10.42.0.1:63901` → dedicated compressed SSH →
instance loopback TCP `63901` → XRoboToolkit PC Service. Its SDK talks to the
service on TCP `60061` inside the instance. The teleop bridge starts the PICO
manager when a running policy is assigned to that input source; the manager
does not listen directly to the PC's SSH tunnel.

SSH local forwarding does not carry UDP. That is compatible with this tested
path because XRoboToolkit tracking uses TCP; UDP `29888` is discovery, which
entering the PC address manually bypasses. No public cloud port `63901`,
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

**Instance, `~/ethrc-deployment/source/humanoid-sim`:**

```bash
cd ~/ethrc-deployment/source/humanoid-sim
export CONTROLS_DIR="$HOME/ethrc-deployment/source/controls"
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
cd ~/ethrc-deployment/source/humanoid-sim
export CONTROLS_DIR="$HOME/ethrc-deployment/source/controls"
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
cd ~/ethrc-deployment/source/humanoid-sim
export CONTROLS_DIR="$HOME/ethrc-deployment/source/controls"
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

## Related Controls docs

Module contracts are in [teleop](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/teleop.md),
[SONIC](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/sonic.md) and [simulator bringup](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Controls/blob/master/docs/sim-bringup.md).
