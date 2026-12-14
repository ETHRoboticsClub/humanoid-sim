"""Setup orchestration at the image, Compose and display script boundaries."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"
PUBLISHED_IMAGES = {
    name: f"registry.example/{name.lower()}@sha256:{index:064x}"
    for index, name in enumerate(
        ("ETHRC_IMAGE", "ETHRC_TELEOP_IMAGE", "HSIM_IMAGE", "HSIM_KIT_IMAGE", "ETHRC_NOVNC_IMAGE"),
        start=1,
    )
}


def setup(tmp_path, arguments, *, images=None, fail="", controls=True):
    cluster = tmp_path / "sim/sky/cluster"
    (cluster / "display").mkdir(parents=True)
    for name in ("setup.sh", "images.sh", "controls.sh"):
        shutil.copyfile(CLUSTER / name, cluster / name)
    checkout = tmp_path / "controls"
    (checkout / "containers").mkdir(parents=True)
    if controls:
        (checkout / "containers/compose.py").touch()
        (checkout / "compose.yaml").touch()
    for name, stage in (
        ("build.sh", "build"),
        ("compose.sh", "compose"),
        ("display/setup.sh", "display"),
    ):
        (cluster / name).write_text(f'exec docker {stage} "$@"\n')
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/env python3
import json, os, pathlib, sys
with pathlib.Path(os.environ['SETUP_TEST_LOG']).open('a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\\n')
sys.exit(23 if sys.argv[1] == os.environ.get('SETUP_TEST_FAIL') else 0)
""")
    docker.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = {k: v for k, v in os.environ.items() if k not in PUBLISHED_IMAGES}
    env.update(images or {})
    env.update(
        PATH=f"{tmp_path}:{env['PATH']}",
        SETUP_TEST_LOG=str(log),
        SETUP_TEST_FAIL=fail,
        CONTROLS_DIR=str(checkout),
    )
    result = subprocess.run(
        ["bash", str(cluster / "setup.sh"), *arguments],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls


@pytest.mark.parametrize("arguments", ([], ["build"]))
def test_build_prepares_display_without_starting_services(tmp_path, arguments):
    result, calls = setup(tmp_path, arguments)
    assert result.returncode == 0, result.stderr
    assert calls == [["build"], ["compose", "pull", "--policy", "missing"], ["display"]]
    assert "Images and display prepared" in result.stdout


def test_pull_validates_selected_image_before_display(tmp_path):
    result, calls = setup(tmp_path, ["pull"], images=PUBLISHED_IMAGES)
    assert result.returncode == 0, result.stderr
    assert calls == [
        ["compose", "pull"],
        [
            "run",
            "--rm",
            "--gpus",
            "all",
            PUBLISHED_IMAGES["ETHRC_IMAGE"],
            "python3",
            "containers/images/check-sim-gpu.py",
        ],
        ["display"],
    ]


@pytest.mark.parametrize("missing", PUBLISHED_IMAGES)
def test_pull_requires_all_image_references_before_any_action(tmp_path, missing):
    images = {k: v for k, v in PUBLISHED_IMAGES.items() if k != missing}
    result, calls = setup(tmp_path, ["pull"], images=images)
    assert result.returncode == 2
    assert missing in result.stderr
    assert calls == []


@pytest.mark.parametrize("arguments", (["unknown"], ["build", "extra"]))
def test_invalid_arguments_do_not_modify_host(tmp_path, arguments):
    result, calls = setup(tmp_path, arguments)
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert calls == []


@pytest.mark.parametrize("stage", ("build", "compose", "run", "display"))
def test_failure_stops_setup_and_never_reports_ready(tmp_path, stage):
    mode = "build" if stage == "build" else "pull"
    result, calls = setup(tmp_path, [mode], images=PUBLISHED_IMAGES, fail=stage)
    assert result.returncode == 23
    assert calls[-1][0] == stage
    assert "Images and display prepared" not in result.stdout


def test_a_missing_controls_checkout_is_refused_before_any_action(tmp_path):
    result, calls = setup(tmp_path, ["build"], controls=False)
    assert result.returncode == 2
    assert "not an ETHRC-Humanoid-Controls checkout" in result.stderr
    assert calls == []
