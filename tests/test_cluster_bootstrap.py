"""Host setup exercises package/runtime commands without modifying the test host."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"
OS_RELEASE = Path("/etc/os-release")
# bootstrap.sh reads the host's own identity before anything a stand-in could answer.
pytestmark = pytest.mark.skipif(
    platform.machine() != "x86_64"
    or not OS_RELEASE.is_file()
    or "ID=ubuntu" not in OS_RELEASE.read_text().splitlines(),
    reason="bootstrap.sh runs on Ubuntu amd64 only",
)
FAKE = r"""#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
tool, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
with pathlib.Path(os.environ['CALLS']).open('a') as log:
    log.write(json.dumps([tool, *args]) + '\n')
if tool == 'sudo':
    raise SystemExit(subprocess.call(args))
elif tool == 'nvidia-smi':
    if os.environ.get('NO_DRIVER'): sys.exit(9)
    print('L40S, driver, memory')
elif tool == 'dpkg-query':
    if args[-1] == 'docker-ce-cli' or args[-1] == os.environ.get('UNKNOWN_PACKAGE'): sys.exit(1)
    if os.environ.get('DPKG_BROKEN'): sys.exit(2)
    print('installed', end='')
elif tool == 'docker':
    if args[:2] == ['compose', 'version'] and os.environ.get('NO_COMPOSE') and not pathlib.Path(os.environ['CALLS'] + '.compose').exists(): sys.exit(1)
    if args[0] == 'info' and '--format' in args:
        print('{}' if os.environ.get('NO_RUNTIME') else '{"nvidia": {}}')
elif tool == 'apt-get' and 'docker-compose-v2' in args:
    pathlib.Path(os.environ['CALLS'] + '.compose').touch()
elif tool == 'apt-get' and any(arg.startswith('nvidia-container-toolkit=') for arg in args):
    target = pathlib.Path(sys.argv[0]).with_name('nvidia-ctk')
    target.write_text(pathlib.Path(__file__).read_text())
    target.chmod(0o755)
elif tool in ('gpg', 'tee'):
    sys.stdin.read()
elif tool == 'curl':
    print('deb https://vendor.invalid/stable /')
"""


def bootstrap(tmp_path, *, toolkit=True, **settings):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    # The test process cannot fall through to a real sudo, apt or Docker command.
    for name in ("uname", "mkdir", "sed", "date", "id"):
        command = shutil.which(name)
        assert command
        (binaries / name).symlink_to(command)
    (binaries / "python3").symlink_to(sys.executable)
    commands = [
        "sudo",
        "nvidia-smi",
        "dpkg-query",
        "docker",
        "apt-get",
        "systemctl",
        "usermod",
        "curl",
        "gpg",
        "tee",
    ]
    if toolkit:
        commands.append("nvidia-ctk")
    for name in commands:
        command = binaries / name
        command.write_text(FAKE)
        command.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    result = subprocess.run(
        ["/bin/bash", str(CLUSTER / "bootstrap.sh")],
        env={
            **os.environ,
            "HOME": str(tmp_path / "home"),
            "PATH": str(binaries),
            "CALLS": str(log),
            **settings,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, [json.loads(line) for line in log.read_text().splitlines()]


def test_configured_host_does_not_restart_docker_or_reinstall_packages(tmp_path):
    result, calls = bootstrap(tmp_path)
    assert result.returncode == 0, result.stderr
    assert ["systemctl", "restart", "docker"] not in calls
    assert not any(call[0] in ("apt-get", "nvidia-ctk") for call in calls)
    assert (tmp_path / "home/ethrc-deployment/host-packages.tsv").exists()


def test_missing_runtime_is_configured_before_docker_restarts(tmp_path):
    result, calls = bootstrap(tmp_path, NO_RUNTIME="1")
    assert result.returncode == 0, result.stderr
    configure = ["nvidia-ctk", "runtime", "configure", "--runtime=docker"]
    restart = ["systemctl", "restart", "docker"]
    assert calls.index(configure) < calls.index(restart)


def test_missing_toolkit_is_installed_from_signed_repository(tmp_path):
    result, calls = bootstrap(tmp_path, toolkit=False, NO_RUNTIME="1")
    assert result.returncode == 0, result.stderr
    assert any(call[:2] == ["gpg", "--batch"] for call in calls)
    install = next(call for call in calls if call[:2] == ["apt-get", "install"])
    assert "nvidia-container-toolkit=1.20.1-1" in install
    assert "libnvidia-container1=1.20.1-1" in install
    assert ["nvidia-ctk", "runtime", "configure", "--runtime=docker"] in calls


def test_missing_distribution_compose_plugin_is_installed(tmp_path):
    result, calls = bootstrap(tmp_path, NO_COMPOSE="1")
    assert result.returncode == 0, result.stderr
    assert ["apt-get", "install", "-y", "--no-install-recommends", "docker-compose-v2"] in calls


def test_missing_driver_stops_before_package_or_daemon_changes(tmp_path):
    result, calls = bootstrap(tmp_path, NO_DRIVER="1")
    assert result.returncode == 9
    assert not any(call[0] in ("apt-get", "systemctl", "usermod") for call in calls)


def test_an_unknown_package_is_installed(tmp_path):
    result, calls = bootstrap(tmp_path, UNKNOWN_PACKAGE="xauth")
    assert result.returncode == 0, result.stderr
    install = next(call for call in calls if call[:2] == ["apt-get", "install"])
    assert install[-1] == "xauth"


def test_a_failing_package_query_stops_before_package_changes(tmp_path):
    result, calls = bootstrap(tmp_path, DPKG_BROKEN="1")
    assert result.returncode == 1
    assert "dpkg-query failed with exit 2" in result.stderr
    assert not any(call[0] in ("apt-get", "systemctl", "usermod") for call in calls)
