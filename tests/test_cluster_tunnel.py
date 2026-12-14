"""Cloud forwarding contracts at the external SSH process boundary."""

import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "sky/cluster"


def test_port_preflight_reports_an_occupied_api_port_without_starting_ssh(tmp_path):
    ssh = tmp_path / "ssh"
    marker = tmp_path / "ssh-started"
    ssh.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    ssh.chmod(0o755)
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", 8082))
        except OSError:
            # An existing listener also exercises the same refusal without disturbing it.
            pass
        result = subprocess.run(
            ["bash", str(CLUSTER / "tunnel.sh"), "check"],
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SKY_CLUSTER": "unused"},
            capture_output=True,
            text=True,
            timeout=5,
        )
    assert result.returncode != 0
    assert "Cannot bind 127.0.0.1:8082" in result.stderr
    assert not marker.exists()


def test_tunnel_requires_an_explicit_instance(tmp_path):
    marker = tmp_path / "ssh-started"
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    ssh.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "SKY_CLUSTER"}
    env["PATH"] = f"{tmp_path}:{env['PATH']}"
    result = subprocess.run(
        ["bash", str(CLUSTER / "tunnel.sh"), "view"],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "Set SKY_CLUSTER" in result.stderr
    assert not marker.exists()


def test_headset_tunnel_compresses_tracking_on_its_own_connection(tmp_path):
    ssh = tmp_path / "ssh"
    ssh.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    ssh.chmod(0o755)
    result = subprocess.run(
        ["bash", str(CLUSTER / "tunnel.sh"), "pico", "10.42.0.1"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SKY_CLUSTER": "test-cloud"},
        capture_output=True,
        text=True,
        check=True,
    )
    args = json.loads(result.stdout)
    assert "-C" in args and "-g" in args
    assert "ControlMaster=no" in args and "ControlPath=none" in args
    assert args.count("-L") == 1
    assert args[args.index("-L") + 1] == "10.42.0.1:63901:127.0.0.1:63901"
    assert args[-1] == "test-cloud"


@pytest.mark.parametrize("exit_source", ("api", "viewer", "operator"))
def test_view_tunnels_separate_traffic_and_stop_together(tmp_path, exit_source):
    ssh = tmp_path / "ssh"
    ssh.write_text("""#!/usr/bin/env python3
import json, os, pathlib, signal, sys, time
root = pathlib.Path(os.environ['TUNNEL_TEST_DIR'])
name = 'api' if '127.0.0.1:8082:127.0.0.1:8082' in sys.argv else 'viewer'
def stop(signum, frame):
    (root / (name + '.stopped')).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(root / (name + '.json')).write_text(json.dumps(sys.argv[1:]))
while not (root / (name + '.fail')).exists():
    time.sleep(0.01)
sys.exit(23)
""")
    ssh.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "TUNNEL_TEST_DIR": str(tmp_path),
        "SKY_CLUSTER": "test-cloud",
    }
    process = subprocess.Popen(
        ["bash", str(CLUSTER / "tunnel.sh"), "view"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not all((tmp_path / f"{name}.json").exists() for name in ("api", "viewer")):
            assert time.monotonic() < deadline, "both SSH forwards must start"
            time.sleep(0.01)
        expected = {"api": {8082, 8083}, "viewer": {6080, 9090, 9876}}
        for name, ports in expected.items():
            args = json.loads((tmp_path / f"{name}.json").read_text())
            forwards = {args[i + 1] for i, arg in enumerate(args) if arg == "-L"}
            assert forwards == {f"127.0.0.1:{port}:127.0.0.1:{port}" for port in ports}
            assert args[-1] == "test-cloud"
            assert "ControlMaster=no" in args and "ControlPath=none" in args
            assert "ExitOnForwardFailure=yes" in args
        if exit_source == "operator":
            process.terminate()
        else:
            (tmp_path / f"{exit_source}.fail").touch()
        output = process.communicate(timeout=5)
        assert process.returncode == (143 if exit_source == "operator" else 23), output
        for name in ("api", "viewer"):
            if name != exit_source:
                assert (tmp_path / f"{name}.stopped").exists()
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=5)
