"""Package committed checkouts, submodules and verified LFS assets without credentials.

The archive carries independent Git metadata so the normal build/pin checks still
run on the instance. No private GitHub key or developer's ignored files are copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def git(repository: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *args],
        text=True,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
    ).rstrip("\n")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def copy_repository(source: Path, destination: Path, expected: str | None = None) -> str:
    revision = git(source, "rev-parse", "HEAD")
    if expected is not None and revision != expected:
        raise ValueError(f"{source}: HEAD {revision} differs from parent gitlink {expected}")
    if git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"{source}: commit or remove task-owned changes before packaging")
    origin = git(source, "remote", "get-url", "origin")
    destination.mkdir(parents=True, exist_ok=True)
    git(destination, "init", "-q")
    git(destination, "remote", "add", "origin", origin)
    git(destination, "lfs", "install", "--local", "--skip-smudge")
    # Fetch objects, not the source's config, hooks, credentials or worktree pointers.
    git(
        destination,
        "fetch",
        "--quiet",
        "--no-tags",
        str(source),
        "HEAD",
        "+refs/remotes/origin/*:refs/remotes/origin/*",
    )
    git(destination, "checkout", "--quiet", "--detach", revision)

    assets = json.loads(git(source, "lfs", "ls-files", "--json"))["files"] or []
    for asset in assets:
        name, expected_hash = asset["name"], asset["oid"]
        path = source / name
        if asset["oid_type"] != "sha256" or digest(path) != expected_hash:
            raise ValueError(f"{path}: missing or corrupt LFS content; run git lfs pull")
        shutil.copyfile(path, destination / name)
        # Refresh the LFS index after replacing its pointer with verified content.
        # The final status check also rejects any changed staged blob.
        git(destination, "add", "--", name)

    for entry in git(source, "ls-files", "--stage", "-z").split("\0"):
        if not entry:
            continue
        metadata, name = entry.split("\t", 1)
        mode, child_revision, stage = metadata.split()
        if mode == "160000":
            if stage != "0":
                raise ValueError(f"{source / name}: unresolved submodule")
            copy_repository(source / name, destination / name, child_revision)
    # Initialize submodule bookkeeping using the original URLs, without a network fetch.
    if (destination / ".gitmodules").exists():
        git(destination, "submodule", "init")
        git(destination, "submodule", "absorbgitdirs")
    if git(destination, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"{destination}: exported source does not match its commit")
    return revision


def package(sources: dict[str, Path], output: Path) -> None:
    """Archive each named checkout under its name, with their revisions in snapshot.json."""
    output = output.resolve()
    if output.exists():
        raise ValueError(f"refusing to replace {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ethrc-snapshot-") as temporary:
        directory = Path(temporary)
        revisions = {
            name: copy_repository(source.resolve(), directory / name)
            for name, source in sources.items()
        }
        (directory / "snapshot.json").write_text(json.dumps(revisions, indent=2) + "\n")
        pending = output.with_suffix(output.suffix + ".partial")
        try:
            with tarfile.open(pending, "w:gz", compresslevel=1) as archive:
                for child in sorted(directory.iterdir()):
                    archive.add(child, arcname=child.name)
            pending.rename(output)
        finally:
            pending.unlink(missing_ok=True)
    print(json.dumps({"archive": str(output), "sha256": digest(output), **revisions}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True, help="The Controls checkout")
    parser.add_argument("--webui", type=Path, help="Also include a compatible WebUI checkout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {"controls": args.controls, "humanoid-sim": Path(__file__).resolve().parents[2]}
    if args.webui is not None:
        sources["humanoid-webui"] = args.webui
    package(sources, args.output)


if __name__ == "__main__":
    main()
