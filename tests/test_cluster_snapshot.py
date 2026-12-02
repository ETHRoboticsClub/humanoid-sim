from __future__ import annotations

import importlib.util
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "cluster_snapshot", Path(__file__).resolve().parents[1] / "sky/cluster/snapshot.py"
)
assert SPEC is not None and SPEC.loader is not None
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def repository(path: Path) -> Path:
    path.mkdir()
    git(path, "init", "-q", "--initial-branch=master")
    git(path, "config", "user.name", "Fixture")
    git(path, "config", "user.email", "fixture@example.invalid")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "remote", "add", "origin", "https://example.invalid/source.git")
    (path / ".gitignore").write_text(".env\n")
    (path / "source.txt").write_text("committed source\n")
    git(path, "add", ".")
    git(path, "commit", "-qm", "Fixture source")
    git(path, "update-ref", "refs/remotes/origin/master", "HEAD")
    return path


def test_snapshot_preserves_git_identity_and_omits_ignored_secrets(tmp_path):
    source = repository(tmp_path / "source")
    (source / ".env").write_text("SECRET=must-not-be-exported\n")
    target = tmp_path / "target"
    revision = snapshot.copy_repository(source, target)
    assert git(target, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD") == revision
    assert git(target, "rev-parse", "origin/master") == revision
    assert git(target, "remote", "get-url", "origin") == "https://example.invalid/source.git"
    assert (target / "source.txt").read_text() == "committed source\n"
    assert not (target / ".env").exists()
    assert not (target / ".git/objects/info/alternates").exists()
    assert git(target, "status", "--porcelain") == ""


@pytest.mark.parametrize("change", ["modified", "untracked", "wrong-pin"])
def test_snapshot_refuses_unreproducible_sources(tmp_path, change):
    source = repository(tmp_path / "source")
    expected = None
    if change == "modified":
        (source / "source.txt").write_text("uncommitted\n")
    elif change == "untracked":
        (source / "extra.txt").write_text("untracked\n")
    else:
        expected = "0" * 40
    with pytest.raises(ValueError):
        snapshot.copy_repository(source, tmp_path / "target", expected)


def test_snapshot_materializes_submodules_and_lfs_without_network(tmp_path):
    source = repository(tmp_path / "source")
    dependency = repository(tmp_path / "dependency")
    git(source, "-c", "protocol.file.allow=always", "submodule", "add", str(dependency), "module")
    git(source, "lfs", "install", "--local")
    git(source, "lfs", "track", "*.dat")
    content = b"verified asset\n" * 100
    (source / "asset.dat").write_bytes(content)
    git(source, "add", ".")
    git(source, "commit", "-qm", "Fixture assets")
    target = tmp_path / "target"
    snapshot.copy_repository(source, target)
    assert (target / "asset.dat").read_bytes() == content
    assert (target / "module/source.txt").read_text() == "committed source\n"
    assert git(target / "module", "rev-parse", "HEAD") == git(dependency, "rev-parse", "HEAD")
    assert git(target, "status", "--porcelain") == ""
    assert (
        git(target, "submodule", "status").strip().startswith(git(dependency, "rev-parse", "HEAD"))
    )


def test_archive_holds_each_named_checkout_and_no_other(tmp_path):
    controls = repository(tmp_path / "controls-source")
    sim = repository(tmp_path / "sim-source")
    archive = tmp_path / "source.tar.gz"
    snapshot.package({"controls": controls, "humanoid-sim": sim}, archive)
    with tarfile.open(archive) as contents:
        manifest = contents.extractfile("snapshot.json")
        assert manifest is not None
        assert json.load(manifest) == {
            "controls": git(controls, "rev-parse", "HEAD"),
            "humanoid-sim": git(sim, "rev-parse", "HEAD"),
        }
        assert not any(name.startswith("humanoid-webui") for name in contents.getnames())
        for name in ("controls", "humanoid-sim"):
            content = contents.extractfile(f"{name}/source.txt")
            assert content is not None and content.read() == b"committed source\n"
