"""The cloud session command is one path for every robot, policy and teleop."""

import json
import os
import socket
import subprocess
from pathlib import Path

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"
SESSION = CLUSTER / "session.sh"
ROBOT_SH = CLUSTER / "robot.sh"
V1 = "v1_description"
G1 = "g1_29dof_with_hand_rev_1_0_description"


def _bash(script: Path, *args: str, **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        check=False,
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", **kwargs},
    )


def compose_project(robot: str) -> str:
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; compose_project_for "$2"', "project", str(ROBOT_SH), robot],
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def plan(*args: str) -> dict:
    result = _bash(SESSION, "plan", *args)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_v1_and_g1_do_not_share_a_project_or_cluster():
    assert compose_project(V1) == "v1-l40s"
    assert compose_project(G1) == "g1-l40s"
    other = compose_project("new_humanoid_description")
    assert other == "new-humanoid-description-sim"
    assert other not in {"v1-l40s", "g1-l40s"}

    v1 = plan("--robot", V1)
    g1 = plan("--robot", G1)
    assert v1["project"] == "v1-l40s" and v1["cluster"] == "ethrc-v1"
    assert g1["project"] == "g1-l40s" and g1["cluster"] == "ethrc-g1"
    assert v1["policy"] is None and g1["policy"] is None


def test_either_robot_accepts_any_future_policy_bundle(tmp_path: Path):
    for robot, name in ((V1, "v1_next"), (G1, "g1_next")):
        bundle = tmp_path / name
        bundle.mkdir()
        (bundle / "policy.pt").write_bytes(b"weights")
        (bundle / "deploy.yaml").write_text("name: next\n")
        resolved = plan("--robot", robot, "--policy", str(bundle))
        assert resolved["robot"] == robot
        assert resolved["policy"] == str(bundle)


def test_a_bundle_without_a_contract_is_refused_for_both_robots(tmp_path: Path):
    bundle = tmp_path / "weights_only"
    bundle.mkdir()
    (bundle / "policy.pt").write_bytes(b"weights")
    for robot in (V1, G1):
        result = _bash(SESSION, "plan", "--robot", robot, "--policy", str(bundle))
        assert result.returncode != 0
        assert "deploy.yaml" in result.stderr


def test_a_plan_without_a_robot_is_refused():
    assert _bash(SESSION, "plan").returncode != 0


def _git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


_SKY_STATUS_STOPPED = (
    "NAME      INFRA              RESOURCES                      STATUS    AUTOSTOP  LAUNCHED\n"
    "ethrc-v1  AWS/eu-central-1   1x g7e.4xlarge (RTXPRO6000:1)  STOPPED   6h        12 mins ago\n"
)
_SKY_STATUS_UP = (
    "NAME      INFRA              RESOURCES                      STATUS    AUTOSTOP  LAUNCHED\n"
    "ethrc-v1  AWS/eu-central-1   1x g7e.4xlarge (RTXPRO6000:1)  \x1b[32mUP\x1b[0m        6h        12 mins ago\n"
)


def _bin_env(tmp_path: Path, sky_stdout: str) -> dict[str, str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    sky = bindir / "sky"
    sky.write_text("#!/bin/sh\nprintf '%s' \"$SKY_STATUS_TABLE\"\n")
    sky.chmod(0o755)
    ssh = bindir / "ssh"
    ssh.write_text("#!/bin/sh\necho 'ssh was invoked' >&2\nexit 1\n")
    ssh.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}{os.pathsep}/usr/bin{os.pathsep}/bin"
    env["SKY_STATUS_TABLE"] = sky_stdout
    controls = tmp_path / "controls"
    (controls / "containers").mkdir(parents=True, exist_ok=True)
    (controls / "containers/compose.py").touch()
    (controls / "compose.yaml").touch()
    env["CONTROLS_DIR"] = str(controls)
    token = tmp_path / "hf-token"
    token.write_text("hf_test\n")
    env["HF_TOKEN_FILE"] = str(token)
    return env


def test_sky_is_started_before_the_session_for_v1_and_g1(tmp_path: Path):
    env = _bin_env(tmp_path, _SKY_STATUS_STOPPED)
    for robot, cluster in ((V1, "ethrc-v1"), (G1, "ethrc-g1")):
        printed = _bash(SESSION, "sky", "--robot", robot)
        assert printed.returncode == 0, printed.stderr
        assert f"-c {cluster} " in printed.stdout
        assert "sky launch" in printed.stdout
        assert "/Users/" not in printed.stdout
        assert "sky/cluster/rtx-pro-6000.sky.yaml" in printed.stdout
        assert "l40s.sky.yaml" in printed.stdout
        assert "bash sky/cluster/session.sh up" in printed.stdout
        refused = subprocess.run(
            [str(SESSION), "up", "--robot", robot],
            check=False,
            text=True,
            capture_output=True,
            env=env,
        )
        assert refused.returncode != 0
        assert f"-c {cluster} " in refused.stderr
        assert "Launching" not in refused.stdout + refused.stderr
        assert "Cluster ethrc-v1 is AWS." not in refused.stderr
        assert "/Users/" not in refused.stderr


def test_up_and_stop_without_controls_are_refused_before_sky(tmp_path: Path):
    env = _bin_env(tmp_path, _SKY_STATUS_UP)
    del env["CONTROLS_DIR"]
    for action in ("up", "stop"):
        refused = subprocess.run(
            [str(SESSION), action, "--robot", V1], check=False, text=True, capture_output=True, env=env
        )
        assert refused.returncode == 2
        assert "Set CONTROLS_DIR" in refused.stderr
        assert "ssh was invoked" not in refused.stderr


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_colorized_up_status_is_accepted(tmp_path: Path):
    env = _bin_env(tmp_path, _SKY_STATUS_UP)
    env["ETHRC_SESSION_TUNNEL_PORTS"] = str(_free_port())
    refused = subprocess.run(
        [str(SESSION), "up", "--robot", V1],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    assert refused.returncode != 0
    combined = refused.stdout + refused.stderr
    assert "Cluster ethrc-v1 is AWS." not in combined
    assert "Start this cluster first" not in combined
    assert "ssh was invoked" in refused.stderr
    assert "/Users/" not in combined
    assert "../humanoid-webui" in combined
    assert f"CONTROLS_DIR={tmp_path / 'controls'} bun run build" in combined


def test_busy_local_port_stops_before_deploy(tmp_path: Path):
    env = _bin_env(tmp_path, _SKY_STATUS_UP)
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen(1)
    port = int(held.getsockname()[1])
    env["ETHRC_SESSION_TUNNEL_PORTS"] = str(port)
    try:
        refused = subprocess.run(
            [str(SESSION), "up", "--robot", V1],
            check=False,
            text=True,
            capture_output=True,
            env=env,
        )
    finally:
        held.close()
    assert refused.returncode != 0
    assert str(port) in refused.stderr
    assert "previous tunnel" in refused.stderr
    assert "ssh was invoked" not in refused.stderr


def _dirty_parent(tmp_path: Path) -> Path:
    leaf = tmp_path / "leaf"
    leaf.mkdir()
    _git(leaf, "init", "-q")
    _git(leaf, "config", "user.email", "fixture@example.invalid")
    _git(leaf, "config", "user.name", "Fixture")
    (leaf / "marker").write_text("pinned-urdf\n")
    _git(leaf, "add", "marker")
    _git(leaf, "commit", "-qm", "pinned urdf")

    mid = tmp_path / "mid"
    mid.mkdir()
    _git(mid, "init", "-q")
    _git(mid, "config", "user.email", "fixture@example.invalid")
    _git(mid, "config", "user.name", "Fixture")
    (mid / "third_party").mkdir()
    _git(mid, "-c", "protocol.file.allow=always", "submodule", "add", str(leaf), "third_party/humanoid-urdf")
    (mid / "sim.txt").write_text("pinned-sim\n")
    _git(mid, "add", "sim.txt")
    _git(mid, "commit", "-qm", "pinned sim with nested urdf")

    parent = tmp_path / "parent"
    parent.mkdir()
    _git(parent, "init", "-q")
    _git(parent, "config", "user.email", "fixture@example.invalid")
    _git(parent, "config", "user.name", "Fixture")
    (parent / "third_party").mkdir()
    _git(
        parent,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        str(mid),
        "third_party/humanoid-sim",
    )
    (parent / "README").write_text("committed\n")
    _git(parent, "add", "README")
    _git(parent, "commit", "-qm", "record the pinned sim tree")
    _git(parent, "-c", "protocol.file.allow=always", "submodule", "update", "--init", "--recursive")

    (leaf / "marker").write_text("drifted-urdf\n")
    _git(leaf, "add", "marker")
    _git(leaf, "commit", "-qm", "drifted urdf")
    drifted_leaf = _git(leaf, "rev-parse", "HEAD")
    (mid / "sim.txt").write_text("drifted-sim\n")
    _git(mid, "add", "sim.txt")
    _git(mid, "commit", "-qm", "drifted sim")
    drifted_mid = _git(mid, "rev-parse", "HEAD")

    sim = parent / "third_party" / "humanoid-sim"
    _git(sim, "-c", "protocol.file.allow=always", "fetch", str(mid), drifted_mid)
    _git(sim, "checkout", "--detach", drifted_mid)
    urdf = sim / "third_party" / "humanoid-urdf"
    _git(urdf, "-c", "protocol.file.allow=always", "fetch", str(leaf), drifted_leaf)
    _git(urdf, "checkout", "--detach", drifted_leaf)
    (parent / "README").write_text("local edit\n")
    (parent / "scratch.txt").write_text("scratch\n")
    return parent


def _prepare(parent: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", 'source "$1"; prepare_deploy_root "$2"', "deploy", str(CLUSTER / "deploy-root.sh"), str(parent)],
        check=False,
        text=True,
        capture_output=True,
        env={**os.environ, **env},
    )


def test_a_dirty_checkout_deploys_the_committed_revision(tmp_path: Path):
    parent = _dirty_parent(tmp_path)
    result = _prepare(
        parent,
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="protocol.file.allow",
        GIT_CONFIG_VALUE_0="always",
    )
    assert result.returncode == 0, result.stderr
    assert "Submodule path 'third_party/humanoid-sim'" in result.stderr
    assert "Submodule path 'third_party/humanoid-sim/third_party/humanoid-urdf'" in result.stderr
    assert "Deploying " in result.stderr
    assert "this checkout" in result.stderr
    assert "/Users/" not in result.stdout
    deployed = Path(result.stdout.strip())
    assert deployed != parent
    assert (deployed / "README").read_text() == "committed\n"
    assert not (deployed / "scratch.txt").exists()
    assert (deployed / "third_party" / "humanoid-sim" / "sim.txt").read_text() == "pinned-sim\n"
    assert (
        deployed / "third_party" / "humanoid-sim" / "third_party" / "humanoid-urdf" / "marker"
    ).read_text() == "pinned-urdf\n"
    assert (parent / "third_party" / "humanoid-sim" / "sim.txt").read_text() == "drifted-sim\n"
    assert (
        parent / "third_party" / "humanoid-sim" / "third_party" / "humanoid-urdf" / "marker"
    ).read_text() == "drifted-urdf\n"
    assert (parent / "README").read_text() == "local edit\n"


def test_a_submodule_that_cannot_be_checked_out_is_not_deployed(tmp_path: Path):
    result = _prepare(
        _dirty_parent(tmp_path),
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="protocol.file.allow",
        GIT_CONFIG_VALUE_0="user",
    )
    assert result.returncode != 0
    assert result.stdout.strip() == ""
