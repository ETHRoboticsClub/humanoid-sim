"""Run the instance entrypoint against its external command/script boundaries."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"
pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")

FAKE = r"""#!/usr/bin/env python3
import json, os, pathlib, sys
tool, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
with pathlib.Path(os.environ['CALLS']).open('a') as log:
    log.write(json.dumps([tool, *args]) + '\n')
if tool == 'nvidia-smi':
    if os.environ.get('NO_DRIVER'): sys.exit(9)
    print('\n'.join([os.environ.get('GPU_ID', 'gpu')] * int(os.environ.get('GPU_COUNT', '1'))))
elif tool == 'git':
    if args[0] == 'rev-parse': print('f' * 40)
    if args[0] == 'status' and os.environ.get('DIRTY'): print(' M source')
elif tool == 'docker':
    if args[0] == 'ps' and os.environ.get('RUNNING'): print('container')
    if args[:2] == ['image', 'inspect']: print('image-ids-' + os.environ.get('IMAGE_VERSION', '1'))
elif tool == 'boundary':
    if args[0] == os.environ.get('FAIL_STAGE'): sys.exit(23)
"""


@pytest.fixture
def instance(tmp_path):
    cluster = tmp_path / "sim/sky/cluster"
    cluster.mkdir(parents=True)
    for name in ("instance-setup.sh", "images.sh", "robot.sh", "controls.sh"):
        shutil.copyfile(CLUSTER / name, cluster / name)
    (tmp_path / "controls/containers").mkdir(parents=True)
    (tmp_path / "controls/containers/compose.py").touch()
    (tmp_path / "controls/compose.yaml").touch()
    for name, stage in (
        ("sim/sky/cluster/bootstrap.sh", "bootstrap"),
        ("sim/sky/cluster/setup.sh", "build"),
        ("sim/sky/cluster/display/setup.sh", "display"),
        ("controls/containers/images/check-submodule-pins.sh", "pins"),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'exec boundary {stage} "$@"\n')
    (cluster / "compose.sh").write_text('exec boundary "$@"\n')
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for tool in ("nvidia-smi", "git", "docker", "uv", "systemctl", "boundary"):
        command = binaries / tool
        command.write_text(FAKE)
        command.chmod(0o755)
    return tmp_path


def run(instance, **settings):
    log = instance / "calls.jsonl"
    log.write_text("")
    result = subprocess.run(
        ["bash", str(instance / "sim/sky/cluster/instance-setup.sh")],
        env={
            **os.environ,
            "HOME": str(instance / "home"),
            "PATH": f"{instance / 'bin'}:{os.environ['PATH']}",
            "CALLS": str(log),
            "CONTROLS_DIR": str(instance / "controls"),
            **settings,
        },
        text=True,
        capture_output=True,
        timeout=10,
    )
    return result, [json.loads(line) for line in log.read_text().splitlines()]


def stages(calls):
    return [call[1] for call in calls if call[0] == "boundary"]


STARTED = ["-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "900"]


def assert_started_then_checked(calls, prepared):
    """`prepared` in order, then the stack brought up from the prepared images only (the
    start and its reconciling repeat), then the API check last."""
    order = stages(calls)
    assert order[: len(prepared)] == prepared
    assert order[-2:] == ["ps", "exec"]
    ups = order[len(prepared) : -2]
    assert ups and set(ups) == {"up"}
    assert all(call[2:] == STARTED for call in calls if call[:2] == ["boundary", "up"])


def test_first_setup_builds_before_start_and_checks_api(instance):
    result, calls = run(instance)
    assert result.returncode == 0, result.stderr
    assert_started_then_checked(calls, ["bootstrap", "pins", "build"])


def test_reconnect_to_prepared_running_stack_does_not_build_or_bootstrap(instance):
    assert run(instance)[0].returncode == 0
    result, calls = run(instance, RUNNING="1")
    assert result.returncode == 0, result.stderr
    assert_started_then_checked(calls, ["pins"])


def test_stopped_prepared_stack_restores_display_without_rebuilding(instance):
    assert run(instance)[0].returncode == 0
    result, calls = run(instance)
    assert result.returncode == 0, result.stderr
    assert_started_then_checked(calls, ["bootstrap", "pins", "display"])


@pytest.mark.parametrize(
    "settings",
    (
        {"RUNNING": "1"},
        {"RUNNING": "1", "IMAGE_VERSION": "2"},
        {"RUNNING": "1", "GPU_ID": "new-gpu"},
    ),
)
def test_unrecorded_or_changed_images_do_not_rebuild_beside_running_stack(instance, settings):
    if "IMAGE_VERSION" in settings or "GPU_ID" in settings:
        assert run(instance)[0].returncode == 0
    result, calls = run(instance, **settings)
    assert result.returncode != 0
    assert "Stop it from its checkout" in result.stderr
    assert stages(calls) == ["pins"]


@pytest.mark.parametrize("stage", ("bootstrap", "pins", "build", "up", "exec"))
def test_failure_stops_sequence_and_does_not_claim_api_reachable(instance, stage):
    result, calls = run(instance, FAIL_STAGE=stage)
    assert result.returncode == 23
    assert stages(calls)[-1] == stage
    assert "API is reachable" not in result.stdout


@pytest.mark.parametrize(
    "settings", ({"NO_DRIVER": "1"}, {"GPU_COUNT": "2"}, {"CLOUD_START_TIMEOUT_S": "oops"})
)
def test_invalid_host_or_timeout_stops_before_modifying_host(instance, settings):
    result, calls = run(instance, **settings)
    assert result.returncode != 0
    assert stages(calls) == []


def test_dirty_sources_are_never_built(instance):
    result, calls = run(instance, DIRTY="1")
    assert result.returncode != 0
    assert "clean committed" in result.stderr
    assert "build" not in stages(calls)


@pytest.mark.parametrize("controls", (None, "not-controls"))
def test_a_missing_or_wrong_controls_checkout_stops_before_modifying_host(instance, controls):
    settings = {"CONTROLS_DIR": str(instance / controls) if controls else ""}
    result, calls = run(instance, **settings)
    assert result.returncode == 2
    assert "CONTROLS_DIR" in result.stderr
    assert calls == []
