"""Cloud builds select the same images used for deployment and GPU validation."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"
DEFAULTS = {
    "ETHRC_IMAGE": "ethrc-controls:simulation-gpu",
    "ETHRC_TELEOP_IMAGE": "ethrc-controls:teleop",
    "HSIM_IMAGE": "humanoid-sim:local",
    "HSIM_KIT_IMAGE": "humanoid-sim:kit",
    "ETHRC_NOVNC_IMAGE": "ethrc-sim-novnc:local",
}


def build(tmp_path, overrides, controls=True):
    cluster = tmp_path / "sim/sky/cluster"
    cluster.mkdir(parents=True)
    for name in ("build.sh", "images.sh", "controls.sh"):
        shutil.copyfile(CLUSTER / name, cluster / name)
    checkout = tmp_path / "controls"
    image_builder = checkout / "containers/images"
    image_builder.mkdir(parents=True)
    if controls:
        (checkout / "containers/compose.py").touch()
        (checkout / "compose.yaml").touch()
    (image_builder / "build.sh").write_text('exec docker controls-build "$@"\n')
    (checkout / "third_party/humanoid-sim").mkdir(parents=True)
    docker = tmp_path / "docker"
    docker.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    docker.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in DEFAULTS}
    env.update(overrides)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    env["CONTROLS_DIR"] = str(checkout)
    return subprocess.run(
        ["bash", str(cluster / "build.sh")], env=env, capture_output=True, text=True
    )


@pytest.mark.parametrize("custom", (False, True))
def test_build_and_gpu_probe_use_selected_images(tmp_path, custom):
    images = (
        {key: f"registry.example/teleop/{key.lower()}:test" for key in DEFAULTS}
        if custom
        else DEFAULTS
    )
    result = build(tmp_path, images if custom else {})
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        ["controls-build", "simulation-gpu", images["ETHRC_IMAGE"]],
        [
            "run",
            "--rm",
            "--gpus",
            "all",
            images["ETHRC_IMAGE"],
            "python3",
            "containers/images/check-sim-gpu.py",
        ],
        ["controls-build", "teleop", images["ETHRC_TELEOP_IMAGE"]],
        ["build", "-t", images["HSIM_IMAGE"], "-f", "docker/Dockerfile", "."],
        [
            "build",
            "-t",
            images["HSIM_KIT_IMAGE"],
            "-f",
            "docker/Dockerfile.kit",
            "--build-arg",
            f"BASE_IMAGE={images['HSIM_IMAGE']}",
            ".",
        ],
        ["build", "-t", images["ETHRC_NOVNC_IMAGE"], str(tmp_path / "sim/sky/cluster/display")],
    ]


def test_digest_references_are_rejected_before_any_build(tmp_path):
    result = build(tmp_path, {"HSIM_KIT_IMAGE": "registry.example/kit@sha256:" + "a" * 64})
    assert result.returncode == 2
    assert "use compose.sh pull" in result.stderr
    assert result.stdout == ""


def test_a_directory_that_is_not_controls_is_refused_before_any_build(tmp_path):
    result = build(tmp_path, {}, controls=False)
    assert result.returncode == 2
    assert "not an ETHRC-Humanoid-Controls checkout" in result.stderr
    assert result.stdout == ""
