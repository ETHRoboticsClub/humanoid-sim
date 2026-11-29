"""Deploy committed Controls and humanoid-sim sources over SSH and supervise local simulation forwards."""

from __future__ import annotations

import argparse
import ipaddress
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import snapshot

SIM = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INGRESS_PROBE = "http://127.0.0.1:8083/ingress/probe"
# Only tunnel establishment is awaited here; remote cold startup has its own deadline.
TUNNEL_START_TIMEOUT_S = 30
TUNNEL_POLL_S = 0.25
# Allow tunnel.sh to reap its SSH children before terminating the whole group.
TUNNEL_STOP_TIMEOUT_S = 15
# A bundle directory name is also the policy's library display name.
BUNDLE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}")
TOKEN_DIR = re.compile(r"\.?[A-Za-z0-9][A-Za-z0-9._/-]{0,120}")


def remote(target: str, *command: str, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", target, shlex.join(command)],
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def _present(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def setup_exports() -> str:
    """Assignments the remote setup shell runs before instance-setup.

    ``ETHRC_REMOTE_HF_TOKEN_DIR`` is a path relative to the instance home. It is
    expanded there, so a laptop home directory is never sent as the mount.
    """
    lines: list[str] = []
    for name in ("ETHRC_ROBOT_DESCRIPTION", "COMPOSE_PROJECT_NAME", "SIM_ENVIRONMENT"):
        if (value := _present(name)) is not None:
            lines.append(f"export {name}={shlex.quote(value)}")
    if (token_dir := _present("ETHRC_REMOTE_HF_TOKEN_DIR")) is not None:
        if not TOKEN_DIR.fullmatch(token_dir) or token_dir.startswith("/") or ".." in token_dir.split("/"):
            raise ValueError("ETHRC_REMOTE_HF_TOKEN_DIR must be a relative path under the instance home.")
        lines.append(f'export HF_TOKEN_DIR="$HOME/{token_dir}"')
    if _present("ETHRC_RECREATE_ROBOT_API") is not None:
        lines.append("export ETHRC_RECREATE_ROBOT_API=1")
    return "\n".join(lines)


def controls_dir() -> Path:
    """The Controls checkout CONTROLS_DIR names; raises ValueError if it is unset or not one."""
    if (value := _present("CONTROLS_DIR")) is None:
        raise ValueError("Set CONTROLS_DIR to an ETHRC-Humanoid-Controls checkout.")
    path = Path(value).resolve()
    if not (path / "containers/compose.py").is_file() or not (path / "compose.yaml").is_file():
        raise ValueError(f"CONTROLS_DIR={value} is not an ETHRC-Humanoid-Controls checkout: no containers/compose.py.")
    return path


def install_policy(target: str, release: str, bundle: Path) -> None:
    """Copy one policy bundle into the release library before the stack starts."""
    if not BUNDLE_NAME.fullmatch(bundle.name):
        raise ValueError(f"Policy bundle directory name is not usable as a library name: {bundle.name}")
    files = ("policy.pt", "deploy.yaml")
    missing = [name for name in files if not (bundle / name).is_file()]
    if missing:
        raise ValueError(f"{bundle} is missing {', '.join(missing)}")
    relative = f"{release}/controls/ros2_ws/policy_checkpoints/{bundle.name}"
    destination = remote(
        target,
        "bash",
        "-c",
        'mkdir -p "$HOME/$1" && cd "$HOME/$1" && pwd',
        "policy",
        relative,
        capture=True,
    ).stdout.strip()
    for name in files:
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", str(bundle / name), f"{target}:{destination}/{name}"],
            check=True,
        )


def deploy(target: str, headset_ip: str | None) -> None:
    sources = {"controls": controls_dir(), "humanoid-sim": SIM}
    for name, source in sources.items():
        if snapshot.git(source, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError(
                f"Deploy from a clean committed {name} checkout ({source}); preserve unrelated work."
            )
    revisions = [snapshot.git(source, "rev-parse", "HEAD") for source in sources.values()]
    release = f"ethrc-deployment/releases/{'-'.join(revisions)}"
    remote(target, "bash", "-c", "command -v python3 && nvidia-smi")
    exists = (
        remote(
            target,
            "bash",
            "-c",
            'if test -d "$HOME/$1/controls"; then echo yes; fi',
            "release",
            release,
            capture=True,
        ).stdout.strip()
        == "yes"
    )
    if not exists:
        work = SIM / ".work/cloud"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="snapshot-", dir=work) as temporary:
            archive = Path(temporary) / "source.tar.gz"
            snapshot.package(sources, archive)
            staging = remote(
                target,
                "bash",
                "-c",
                'mkdir -p "$HOME/ethrc-deployment/releases" && mktemp -d "$HOME/ethrc-deployment/incoming.XXXXXX"',
                capture=True,
            ).stdout.strip()
            subprocess.run(
                ["scp", "-o", "BatchMode=yes", str(archive), f"{target}:{staging}/source.tar.gz"],
                check=True,
            )
            remote(
                target,
                "bash",
                "-c",
                """
set -euo pipefail
cd "$1"
printf '%s  source.tar.gz\n' "$2" | sha256sum -c -
mkdir source
tar -xzf source.tar.gz -C source
# Publish only a completely extracted release; never overwrite an existing checkout.
test ! -e "$HOME/$3"
mv -T source "$HOME/$3"
printf '%s\n' "$2" > "$HOME/$3/archive.sha256"
rm source.tar.gz
rmdir "$1"
""",
                "extract",
                staging,
                snapshot.digest(archive),
                release,
            )
    if (bundle := _present("ETHRC_POLICY_BUNDLE")) is not None:
        install_policy(target, release, Path(bundle))
        # The API registers policy_checkpoints only at process start.
        os.environ["ETHRC_RECREATE_ROBOT_API"] = "1"
    environment = ["env"]
    if headset_ip:
        environment.append(f"TELEOP_HOST={headset_ip}")
    remote(
        target,
        *environment,
        "bash",
        "-c",
        f"""
set -euo pipefail
{setup_exports()}
export CONTROLS_DIR="$HOME/$1/controls"
cd "$HOME/$1/humanoid-sim"
exec bash sky/cluster/instance-setup.sh
""",
        "setup",
        release,
    )
    print(f"Remote checkouts: ~/{release}/controls and ~/{release}/humanoid-sim", flush=True)


def check_ports(target: str, headset_ip: str | None) -> None:
    subprocess.run(
        ["bash", str(HERE / "tunnel.sh"), "check", *([headset_ip] if headset_ip else [])],
        env={**os.environ, "SKY_CLUSTER": target},
        check=True,
    )


def check_tunnels(processes: list[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        if (status := process.poll()) is not None:
            raise RuntimeError(f"SSH tunnel exited ({status}); all session forwards are closing.")


def forward(target: str, headset_ip: str | None) -> None:
    processes: list[subprocess.Popen[bytes]] = []
    environment = {**os.environ, "SKY_CLUSTER": target}
    try:
        processes.append(
            subprocess.Popen(
                ["bash", str(HERE / "tunnel.sh"), "view"], env=environment, start_new_session=True
            )
        )
        if headset_ip:
            processes.append(
                subprocess.Popen(
                    ["bash", str(HERE / "tunnel.sh"), "pico", headset_ip],
                    env=environment,
                    start_new_session=True,
                )
            )
        deadline = time.monotonic() + TUNNEL_START_TIMEOUT_S
        while True:
            check_tunnels(processes)
            try:
                with urllib.request.urlopen(INGRESS_PROBE, timeout=1):
                    break
            except (urllib.error.URLError, TimeoutError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Forwarded ingress did not respond; inspect the remote stack."
                    ) from error
                time.sleep(TUNNEL_POLL_S)
        check_tunnels(processes)
        print(
            "Ingress responds. Connect your existing WebUI to https://127.0.0.1:8082 "
            "and accept its certificate in the browser.\n"
            "Isaac viewport: http://127.0.0.1:6080/vnc.html\n"
            "Inspect simulation identity, readiness and tracking in the WebUI. "
            "No Arm or policy-start command was sent.\n"
            "Keep this command running. Ctrl-C closes the tunnels; the remote simulation keeps running.",
            flush=True,
        )
        if not headset_ip:
            print(
                "Headset forwarding is not configured; rerun with --headset-ip PC_IP when its network is ready.",
                flush=True,
            )
        while True:
            check_tunnels(processes)
            time.sleep(TUNNEL_POLL_S)
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in processes:
            try:
                process.wait(timeout=TUNNEL_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(prog="local-webui-setup.sh", description=__doc__)
    parser.add_argument("instance", help="An already running instance's SSH alias or user@host")
    parser.add_argument("--headset-ip", help="Existing PC IPv4 address reachable from the PICO")
    parser.add_argument(
        "--connect-only",
        action="store_true",
        help="Reconnect tunnels without deploying or building",
    )
    args = parser.parse_args()
    if args.instance.startswith("-") or any(character.isspace() for character in args.instance):
        parser.error("Use an SSH alias or user@host without whitespace or a leading '-'.")
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.headset_ip:
            address = ipaddress.IPv4Address(args.headset_ip)
            if address.is_unspecified or address.is_loopback or address.is_multicast:
                raise ValueError("The headset needs a non-loopback PC IPv4 address.")
        check_ports(args.instance, args.headset_ip)
        if not args.connect_only:
            deploy(args.instance, args.headset_ip)
        forward(args.instance, args.headset_ip)
    except KeyboardInterrupt:
        print("Local session ended. The remote instance/containers were not stopped.")
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Cloud setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
