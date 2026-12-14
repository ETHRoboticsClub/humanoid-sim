"""The cloud overlay, resolved by sky/cluster/compose.sh through the Controls checkout CONTROLS_DIR names."""

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = Path(os.environ["CONTROLS_DIR"]).resolve() if os.environ.get("CONTROLS_DIR") else None
pytestmark = pytest.mark.skipif(
    CONTROLS is None or shutil.which("docker") is None,
    reason="needs CONTROLS_DIR (a Controls checkout with its submodules) and docker compose",
)
DOCKER_CLIENT_ENV = (
    "PATH",
    "HOME",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
)


def cloud_config(environment=None):
    env = {name: os.environ[name] for name in DOCKER_CLIENT_ENV if name in os.environ}
    env["CONTROLS_DIR"] = str(CONTROLS)
    env.update(environment or {})
    result = subprocess.run(
        ["bash", str(ROOT / "sky/cluster/compose.sh"), "config", "--format", "json"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("published", (False, True))
def test_cloud_deployment_shares_the_plant_and_keeps_browser_ports_private(tmp_path, published):
    token_dir = tmp_path / "huggingface"
    token_dir.mkdir()
    images = {
        "ETHRC_IMAGE": "ethrc-controls:simulation-gpu",
        "ETHRC_TELEOP_IMAGE": "ethrc-controls:teleop",
        "HSIM_IMAGE": "humanoid-sim:local",
        "HSIM_KIT_IMAGE": "humanoid-sim:kit",
        "ETHRC_NOVNC_IMAGE": "ethrc-sim-novnc:local",
    }
    if published:
        images = {
            key: f"registry.example/teleop/{key.lower()}@sha256:{index:064x}"
            for index, key in enumerate(images, start=1)
        }
    environment = {"HF_TOKEN_DIR": str(token_dir), **(images if published else {})}
    if published:
        environment["COMPOSE_PROJECT_NAME"] = "g1-frankfurt"
    config = cloud_config(environment)
    assert config["name"] == ("g1-frankfurt" if published else "g1-l40s")
    services = config["services"]
    ingress_config = next(
        v for v in services["ingress"]["volumes"] if v["target"] == "/etc/envoy/envoy.json"
    )
    assert Path(ingress_config["source"]) == CONTROLS / "containers/ingress/cloud.json"
    assert Path(ingress_config["source"]).is_file()
    for name, service in services.items():
        if name == "ingress":
            continue
        image_key = {
            "teleop": "ETHRC_TELEOP_IMAGE",
            "sonic-teleop": "ETHRC_TELEOP_IMAGE",
            "humanoid-sim": "HSIM_IMAGE",
            "humanoid-sim-viewer": "HSIM_IMAGE",
            "humanoid-sim-sensors": "HSIM_KIT_IMAGE",
            "novnc": "ETHRC_NOVNC_IMAGE",
        }.get(name, "ETHRC_IMAGE")
        assert service["image"] == images[image_key], name
        assert service["pull_policy"] == "missing", name
    assert services["core-body"]["build"]["target"] == "simulation-gpu"
    assert services["core-body"]["depends_on"]["humanoid-sim"]["condition"] == "service_healthy"
    assert services["core-body"]["image"] == services["loop-host"]["image"]
    builder = services["sonic-engines"]
    assert builder["image"] == services["loop-host"]["image"]
    assert builder["network_mode"] == "none"
    assert builder["deploy"]["resources"] == services["loop-host"]["deploy"]["resources"]
    for service, target, source, readonly in (
        ("sonic-engines", "/var/cache/ethrc/sonic-engines", "sonic-engines", False),
        ("loop-host", "/var/cache/ethrc/sonic-engines", "sonic-engines", True),
        ("robot-api", "/var/cache/ethrc/sonic-engines", "sonic-engines", True),
        ("sonic-engines", "/run/ethrc/sonic-gpu", "sonic-gpu", True),
        ("loop-host", "/run/ethrc/sonic-gpu", "sonic-gpu", False),
    ):
        mount = next(v for v in services[service]["volumes"] if v["target"] == target)
        assert mount["source"] == source
        assert mount.get("read_only", False) is readonly
    assert services["loop-host"]["deploy"]["resources"]["reservations"]["devices"] == [
        {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}
    ]
    for name in ("core-body", "loop-host", "humanoid-sim"):
        assert {"SYS_NICE", "IPC_LOCK"} <= set(services[name]["cap_add"])
        assert services[name]["ulimits"]["memlock"] == -1
    renderer = services["humanoid-sim-sensors"]
    # The plant, the renderer and the launcher stand the robot in one world.
    body_command = services["core-body"]["command"]
    world = body_command[body_command.index("--environment") + 1]
    assert world
    assert services["humanoid-sim"]["environment"]["SIM_ENVIRONMENT"] == world
    assert renderer["environment"]["SIM_ENVIRONMENT"] == world
    plant_mounts = {
        name: {(volume["source"], volume["target"]) for volume in services[name]["volumes"]}
        for name in ("core-body", "humanoid-sim", "humanoid-sim-sensors")
    }
    assert ("hsim-run", "/run/hsim") in set.intersection(*plant_mounts.values())
    assert {p["target"]: p["published"] for p in services["novnc"]["ports"]} == {6080: "6080"}
    assert Path(services["novnc"]["build"]["context"]) == ROOT / "sky/cluster/display"
    assert "vnc" not in services and "humanoid-sim-window" not in services
    assert services["robot-api"]["environment"]["ROBOT_API_RENDER_VIEW_URL"] == (
        "http://127.0.0.1:6080/vnc.html?autoconnect=1&resize=scale"
    )
    api = services["robot-api"]
    assert api["environment"]["ETHRC_HF_TOKEN_FILE"] == "/run/secrets/huggingface/token"
    token_mount = next(v for v in api["volumes"] if v["target"] == "/run/secrets/huggingface")
    assert token_mount["source"] == str(token_dir) and token_mount["read_only"]
    assert all(
        port["host_ip"] == "127.0.0.1"
        for service in services.values()
        for port in service.get("ports", [])
    )


@pytest.mark.parametrize("state", ("ready", "creating", "ended", "stale", "missing"))
def test_cloud_physics_readiness_uses_the_live_segment_without_sending_commands(tmp_path, state):
    from humanoid_sim.runtime.abi import plant_abi as abi

    services = cloud_config()["services"]
    command = services["humanoid-sim"]["healthcheck"]["test"][1:]
    command[0] = os.sys.executable
    path = tmp_path / "plant"
    command[-1] = str(path)
    stopped = threading.Event()
    publisher = None
    segment = None
    before = None
    if state != "missing":
        segment = abi.Segment.create(
            path,
            robot_id="health-fixture",
            description_digest="f" * 64,
            sim_revision="health-fixture",
            num_drives=1,
            num_joints=1,
            physics_period_ns=4_000_000,
            bus_period_ns=2_000_000,
            descriptor={},
            ready=state != "creating",
        )
        if state == "ended":
            segment.end()
        if state == "stale":
            segment.header["heartbeat_mono_ns"] = 1
        if state == "ready":

            def publish():
                while not stopped.wait(0.02):
                    segment.heartbeat()

            publisher = threading.Thread(target=publish)
            publisher.start()
        before = path.read_bytes()[abi.HEADER.itemsize :]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        assert (result.returncode == 0) == (state == "ready"), result.stderr
        if before is not None:
            assert path.read_bytes()[abi.HEADER.itemsize :] == before
    finally:
        stopped.set()
        if publisher is not None:
            publisher.join()
        if segment is not None:
            segment.close()


@pytest.mark.parametrize("controls", ("", "not-controls"))
def test_compose_refuses_a_missing_or_wrong_controls_checkout(tmp_path, controls):
    env = {name: os.environ[name] for name in DOCKER_CLIENT_ENV if name in os.environ}
    env["CONTROLS_DIR"] = str(tmp_path / controls) if controls else ""
    result = subprocess.run(
        ["bash", str(ROOT / "sky/cluster/compose.sh"), "config"], env=env, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "CONTROLS_DIR" in result.stderr
