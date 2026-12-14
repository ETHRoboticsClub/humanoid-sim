"""Local deployment and forwarding through real subprocess/file boundaries."""

import importlib.util
import io
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"


@pytest.fixture
def connect(monkeypatch):
    monkeypatch.syspath_prepend(str(CLUSTER))
    spec = importlib.util.spec_from_file_location("cloud_connect", CLUSTER / "connect.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(path, *arguments):
    return subprocess.check_output(["git", "-C", str(path), *arguments], text=True).strip()


def repository(path, files):
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.name", "Fixture")
    git(path, "config", "user.email", "fixture@example.invalid")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "remote", "add", "origin", "https://example.invalid/source.git")
    files[".gitignore"] = ".work/\n.env\n"
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git(path, "add", ".")
    git(path, "commit", "-qm", "Source fixture")
    git(path, "update-ref", "refs/remotes/origin/master", "HEAD")
    return path


@pytest.fixture
def deployment(tmp_path, monkeypatch, connect):
    source = repository(tmp_path / "controls", {"containers/compose.py": "", "compose.yaml": ""})
    # The instance entrypoint records what it was started with in the Controls checkout it was given.
    sim = repository(
        tmp_path / "humanoid-sim",
        {
            "sky/cluster/instance-setup.sh": 'set -eu\ncd "$CONTROLS_DIR"\nmkdir -p .work\n'
            'printf "%s\\n" "${TELEOP_HOST:-none}" >> .work/starts\n'
            'printf "%s\\n" "${ETHRC_ROBOT_DESCRIPTION:-unset}" >> .work/robot\n'
            'printf "%s\\n" "${COMPOSE_PROJECT_NAME:-unset}" >> .work/project\n'
            'printf "%s\\n" "${HF_TOKEN_DIR:-unset}" >> .work/hf\n'
            'exit "${INSTANCE_FAILURE:-0}"\n'
        },
    )
    remote = tmp_path / "remote"
    remote.mkdir()
    binaries = tmp_path / "bin"
    binaries.mkdir()
    scripts = {
        "ssh": """import os, subprocess, sys
os.chdir(os.environ['REMOTE_TEST_HOME'])
raise SystemExit(subprocess.call(['bash', '-c', sys.argv[-1]], env={**os.environ, 'HOME': os.environ['REMOTE_TEST_HOME']}))
""",
        "scp": """import pathlib, shutil, sys
shutil.copyfile(sys.argv[-2], sys.argv[-1].split(':', 1)[1])
""",
        "nvidia-smi": 'print("GPU available")\n',
    }
    for name, body in scripts.items():
        path = binaries / name
        path.write_text("#!/usr/bin/env python3\n" + body)
        path.chmod(0o755)
    # The instance is Ubuntu. Its mv -T is what the extract uses; macOS mv has no -T.
    mv = binaries / "mv"
    mv.write_text("#!/bin/sh\n[ \"$1\" = -T ] && shift\nexec /bin/mv \"$@\"\n")
    mv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binaries}:{os.environ['PATH']}")
    monkeypatch.setenv("REMOTE_TEST_HOME", str(remote))
    monkeypatch.setenv("CONTROLS_DIR", str(source))
    # deploy() sets this in os.environ; monkeypatch removes it again at teardown.
    monkeypatch.setenv("ETHRC_RECREATE_ROBOT_API", "")
    monkeypatch.setattr(connect, "SIM", sim)
    return source, remote


def release_of(remote, source):
    revisions = [git(source, "rev-parse", "HEAD"), git(source.parent / "humanoid-sim", "rev-parse", "HEAD")]
    return remote / "ethrc-deployment/releases" / "-".join(revisions)


def test_deploy_transfers_committed_controls_and_sim_and_reuses_release(connect, deployment):
    source, remote = deployment
    (source / ".env").write_text("SECRET=not-for-deployment\n")
    connect.deploy("fixture-host", "10.42.0.9")
    release = release_of(remote, source)
    assert git(release / "controls", "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
    assert git(release / "humanoid-sim", "rev-parse", "HEAD") == git(connect.SIM, "rev-parse", "HEAD")
    assert not (release / "controls/.env").exists()
    assert not (release / "humanoid-webui").exists()
    assert len((release / "archive.sha256").read_text().strip()) == 64
    assert (release / "controls/.work/starts").read_text() == "10.42.0.9\n"
    connect.deploy("fixture-host", "10.42.0.9")
    assert (release / "controls/.work/starts").read_text() == "10.42.0.9\n10.42.0.9\n"


def test_dirty_local_sources_do_not_reach_instance(connect, deployment):
    source, remote = deployment
    (source / "uncommitted").touch()
    with pytest.raises(ValueError, match="clean committed"):
        connect.deploy("fixture-host", None)
    assert list(remote.iterdir()) == []


@pytest.mark.parametrize("controls", (None, "missing"))
def test_deploy_without_a_controls_checkout_reaches_no_instance(connect, deployment, monkeypatch, tmp_path, controls):
    _, remote = deployment
    if controls is None:
        monkeypatch.delenv("CONTROLS_DIR")
    else:
        monkeypatch.setenv("CONTROLS_DIR", str(tmp_path / controls))
    with pytest.raises(ValueError, match="CONTROLS_DIR"):
        connect.deploy("fixture-host", None)
    assert list(remote.iterdir()) == []


def test_remote_token_dir_rejects_a_parent_segment(connect, monkeypatch):
    monkeypatch.setenv("ETHRC_REMOTE_HF_TOKEN_DIR", "../secrets")
    with pytest.raises(ValueError, match="relative"):
        connect.setup_exports()


@pytest.mark.parametrize(
    ("robot", "project", "bundle_name"),
    [
        ("v1_description", "v1-l40s", "future_v1"),
        ("g1_29dof_with_hand_rev_1_0_description", "g1-l40s", None),
    ],
)
def test_a_robot_deploys_for_a_policy_or_for_teleop(
    connect, deployment, monkeypatch, tmp_path, robot, project, bundle_name
):
    source, remote = deployment
    monkeypatch.setenv("ETHRC_ROBOT_DESCRIPTION", robot)
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", project)
    monkeypatch.setenv("SIM_ENVIRONMENT", "empty")
    monkeypatch.setenv("ETHRC_REMOTE_HF_TOKEN_DIR", ".config/ethrc/huggingface")
    if bundle_name is None:
        monkeypatch.delenv("ETHRC_POLICY_BUNDLE", raising=False)
    else:
        bundle = tmp_path / bundle_name
        bundle.mkdir()
        (bundle / "policy.pt").write_bytes(b"weights")
        (bundle / "deploy.yaml").write_text(f"robot: {robot}\n")
        monkeypatch.setenv("ETHRC_POLICY_BUNDLE", str(bundle))
    connect.deploy("fixture-host", None)
    release = release_of(remote, source) / "controls"
    assert (release / ".work/robot").read_text() == f"{robot}\n"
    assert (release / ".work/project").read_text() == f"{project}\n"
    assert (release / ".work/hf").read_text() == f"{remote}/.config/ethrc/huggingface\n"
    library = release / "ros2_ws/policy_checkpoints"
    if bundle_name is None:
        assert not library.exists()
    else:
        assert (library / bundle_name / "policy.pt").read_bytes() == b"weights"
        assert (library / bundle_name / "deploy.yaml").read_text() == f"robot: {robot}\n"


def test_instance_failure_propagates_to_local_caller(connect, deployment, monkeypatch):
    monkeypatch.setenv("INSTANCE_FAILURE", "23")
    with pytest.raises(subprocess.CalledProcessError) as error:
        connect.deploy("fixture-host", None)
    assert error.value.returncode == 23


@pytest.fixture
def tunnels(tmp_path, monkeypatch, connect):
    (tmp_path / "tunnel.sh").write_text('exec python3 "$(dirname "$0")/tunnel.py" "$@"\n')
    (tmp_path / "tunnel.py").write_text("""import pathlib, signal, sys, time
root = pathlib.Path(__file__).parent
mode = sys.argv[1]
def stop(*_):
    (root / (mode + '.stopped')).touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
(root / (mode + '.started')).touch()
while not (root / (mode + '.fail')).exists():
    time.sleep(0.01)
raise SystemExit(23)
""")
    monkeypatch.setattr(connect, "HERE", tmp_path)
    monkeypatch.setattr(connect, "TUNNEL_POLL_S", 0.01)
    return tmp_path


def await_tunnels(path):
    deadline = time.monotonic() + 5
    while not all((path / f"{mode}.started").exists() for mode in ("view", "pico")):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_one_failed_tunnel_closes_the_other(connect, tunnels, monkeypatch):
    monkeypatch.setattr(connect.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO())

    def fail():
        await_tunnels(tunnels)
        (tunnels / "view.fail").touch()

    thread = threading.Thread(target=fail)
    thread.start()
    with pytest.raises(RuntimeError, match="tunnel exited"):
        connect.forward("fixture-host", "10.42.0.9")
    thread.join(timeout=5)
    assert (tunnels / "pico.stopped").exists()


def test_interrupt_during_connection_closes_both_tunnels(connect, tunnels, monkeypatch):
    def interrupt(*args, **kwargs):
        await_tunnels(tunnels)
        raise KeyboardInterrupt

    monkeypatch.setattr(connect.urllib.request, "urlopen", interrupt)
    with pytest.raises(KeyboardInterrupt):
        connect.forward("fixture-host", "10.42.0.9")
    assert all((tunnels / f"{mode}.stopped").exists() for mode in ("view", "pico"))
