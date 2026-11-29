"""A room in one USD file (``world/room.py``) against the separate files it is written from: every part read back
from the room at a spawn point must be what the separate file gives when placed at that point (``StaticBoxes.load``,
``StaticHulls.load``, ``GantryRig.placed``, ``Lighting.parse``). The room's values here are the test's own, not a
robot's or a real room's."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
pytest.importorskip("scipy")  # the pieces' hulls

from humanoid_sim.sensors.lights import Lighting  # noqa: E402
from humanoid_sim.world.boxes import StaticBoxes  # noqa: E402
from humanoid_sim.world.hulls import StaticHulls  # noqa: E402
from humanoid_sim.world.room import BOXES, HULLS, Room, SpawnPoint, write_room  # noqa: E402
from humanoid_sim.world.scan import ScanFiles  # noqa: E402
from humanoid_sim.world.splat import Splat, write_usd  # noqa: E402
from humanoid_sim.world.trolley import GantryRig  # noqa: E402

GANTRY = {"center_m": [1.0, -1.0], "yaw_rad": 0.03, "anchor_z_m": 3.0, "travel_x_m": [-2.0, 2.0],
          "travel_y_m": [-1.0, 1.0], "hook_z_m": [0.8, 2.6], "max_speed_m_s": [0.3, 0.3, 0.1],
          "max_accel_m_s2": [0.5, 0.5, 0.2], "home_m": [0.0, 0.0, 2.0], "scan_m": [-0.3, -0.2, 2.4]}
LIGHTS = {"fixtures": [{"position_m": [1.0, 2.0, 3.0], "size_m": [1.25, 0.5], "intensity": 3000, "temperature_k": 4000},
                       {"position_m": [-1.0, 0.0, 2.5], "radius_m": 0.25, "intensity": 2000, "color": [1, 0.75, 0.5]},
                       {"position_m": [0.0, -2.0, 2.0], "sphere_radius_m": 0.0625, "intensity": 800}],
          "dome_intensity": 100, "dome_temperature_k": 4500, "ambient_intensity": 0.5,
          "sun": {"azimuth_deg": 135, "elevation_deg": 40, "intensity": 3000, "angle_deg": 0.5}}
SPAWNS = [SpawnPoint("open_floor", (0.5, -2.0), 0.0, "standing"), SpawnPoint("corner", (-2.0, 2.0), 1.0, "home")]


def _cube(center, half) -> np.ndarray:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    return np.asarray(center) + signs * np.asarray(half)


@pytest.fixture
def parts(tmp_path) -> dict:
    """The room's separate files: boxes with walls and a floor outline, two cube pieces, a scan, a splat in the
    room's frame, lights and a crane."""
    boxes = tmp_path / "boxes.npz"
    np.savez(boxes, center=np.array([[3.0, 0.0, 0.5], [0.0, 4.0, 1.0], [-5.0, -5.0, 0.25]]),
             half=np.array([[0.5, 2.0, 0.5], [3.0, 0.1, 1.0], [0.3, 0.3, 0.25]]), yaw=np.array([0.1, -0.4, 1.2]),
             rgb=np.array([[0.2, 0.3, 0.4], [0.5, 0.5, 0.5], [0.9, 0.1, 0.1]]), wall=np.array([False, True, False]),
             floor_corners=np.array([[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0]]))
    hulls = tmp_path / "hulls.npz"
    np.savez(hulls, points=np.concatenate([_cube([3.0, 0.0, 0.5], [0.5, 2.0, 0.5]), _cube([-5.0, -5.0, 0.5],
                                                                                         [0.25, 0.5, 0.5])]),
             counts=np.array([8, 8]), rgb=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
    scan = {name: tmp_path / "scan" / name for name in ("room.obj", "room.png", "floor.png")}
    for i, path in enumerate(scan.values()):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"scan file {i}".encode())
    splat = tmp_path / "splat" / "room_splat.usda"
    n = 2
    write_usd(Splat(positions=np.zeros((n, 3), np.float32), orientations_xyzw=np.tile([0, 0, 0, 1], (n, 1)).astype(
        np.float32), scales=np.full((n, 3), 0.1, np.float32), opacities=np.full(n, 0.5, np.float32),
        sh=np.zeros((n, 1, 3), np.float32), sh_degree=0), splat)
    lights = tmp_path / "lights.json"
    lights.write_text(json.dumps(LIGHTS))
    gantry = tmp_path / "gantry.json"
    gantry.write_text(json.dumps(GANTRY))
    return {"boxes": boxes, "hulls": hulls, "scan": list(scan.values()), "splat": splat, "lights": lights,
            "gantry": gantry}


def _write(path, parts, *, spawns=SPAWNS, **overrides):
    kwargs = {"boxes": StaticBoxes.load(parts["boxes"]), "hulls": StaticHulls.load(parts["hulls"]),
              "scan": ScanFiles.of(*parts["scan"]), "splat": parts["splat"], "lighting": Lighting.load(parts["lights"]),
              "gantry": GantryRig.load(parts["gantry"])} | overrides
    return write_room(path, spawns, **kwargs)


def _close(a, b, tol: float = 1e-6) -> bool:
    """Equal up to ``tol``, through dataclasses, dicts, sequences and numbers (USD keeps light values as floats)."""
    if dataclasses.is_dataclass(a):
        return type(a) is type(b) and _close(dataclasses.asdict(a), dataclasses.asdict(b), tol)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return a == b


@pytest.mark.parametrize("spawn", [s.name for s in SPAWNS])
def test_room_matches_its_separate_files(tmp_path, parts, spawn):
    path = _write(tmp_path / "room.usda", parts)
    room = Room.load(path, spawn)
    point = next(s for s in SPAWNS if s.name == spawn)
    assert room.spawn.name == spawn and room.spawn_m == point.xy_m and room.spawn.pose == point.pose
    assert room.spawn.yaw_rad == pytest.approx(point.yaw_rad, abs=1e-12)
    assert room.spawns == tuple(sorted(s.name for s in SPAWNS))

    boxes = StaticBoxes.load(parts["boxes"], point.xy_m)
    got = room.boxes
    assert got.file == str(path) and got.sha256 == room.sha256 and got.spawn_m == point.xy_m
    for name in ("center", "half", "yaw"):
        np.testing.assert_allclose(getattr(got, name), getattr(boxes, name), atol=1e-12)
    np.testing.assert_allclose(got.rgb, boxes.rgb, atol=1e-6)  # display colours are floats
    np.testing.assert_array_equal(got.wall, boxes.wall)
    np.testing.assert_allclose(got.floor_corners, boxes.floor_corners)
    assert got.clearance_m() == pytest.approx(boxes.clearance_m(), abs=1e-9)

    hulls = StaticHulls.load(parts["hulls"], point.xy_m)
    np.testing.assert_array_equal(room.hulls.counts, hulls.counts)  # a cube's corners are all hull vertices
    np.testing.assert_allclose(room.hulls.points, hulls.points, atol=1e-5)  # mesh points are floats
    np.testing.assert_allclose(room.hulls.rgb, hulls.rgb, atol=1e-6)

    assert room.gantry == GantryRig.from_dict(GANTRY).placed(point.xy_m)
    assert _close(room.lighting, Lighting.parse(LIGHTS))
    assert room.scan.sha256 == ScanFiles.of(*parts["scan"]).sha256
    assert room.splat.file == str(parts["splat"])
    json.dumps(room.describe())


def test_default_spawn_and_unknown_spawn(tmp_path, parts):
    path = _write(tmp_path / "room.usda", parts)
    assert Room.load(path).spawn.name == SPAWNS[0].name
    assert Room.load(_write(tmp_path / "other.usda", parts, default_spawn="corner")).spawn.name == "corner"
    with pytest.raises(ValueError, match="no spawn point 'nowhere'"):
        Room.load(path, "nowhere")


def test_spawn_points_are_checked():
    with pytest.raises(ValueError, match="pose"):
        SpawnPoint("a", (0.0, 0.0), 0.0, "crouching")
    with pytest.raises(ValueError, match="name"):
        SpawnPoint("2nd", (0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        SpawnPoint("a", (math.nan, 0.0))


def test_a_spawn_inside_the_collision_is_refused(tmp_path, parts):
    inside = SpawnPoint("in_box", (3.0, 0.0))
    path = _write(tmp_path / "room.usda", parts, spawns=[SPAWNS[0], inside])
    with pytest.raises(ValueError, match="inside a convex piece"):
        Room.load(path, "in_box")
    path = _write(tmp_path / "boxes_only.usda", parts, spawns=[SPAWNS[0], inside], hulls=None)
    with pytest.raises(ValueError, match="inside a box"):
        Room.load(path, "in_box")


def test_the_colliding_set_has_the_collision_api(tmp_path, parts):
    from pxr import Usd, UsdPhysics

    def colliding(path, root):
        stage = Usd.Stage.Open(str(path))
        return {p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.GetPrimAtPath(root).GetChildren()}

    both = _write(tmp_path / "room.usda", parts)
    assert colliding(both, BOXES) == {False} and colliding(both, HULLS) == {True}
    assert colliding(_write(tmp_path / "boxes.usda", parts, hulls=None), BOXES) == {True}


def test_changed_files_are_refused_unless_not_read(tmp_path, parts):
    path = _write(tmp_path / "room.usda", parts)
    parts["scan"][1].write_bytes(b"another texture")
    with pytest.raises(ValueError, match="has changed since the room was written"):
        Room.load(path)
    room = Room.load(path, files=False)  # physics only: the scan and splat are not read
    assert room.scan.texture == str(parts["scan"][1])
    parts["splat"].unlink()
    Room.load(path, files=False)


def test_a_splat_placed_with_a_spawn_is_refused(tmp_path, parts):
    placed = tmp_path / "placed.usda"
    write_usd(Splat(positions=np.zeros((1, 3), np.float32), orientations_xyzw=np.array([[0, 0, 0, 1]], np.float32),
                    scales=np.full((1, 3), 0.1, np.float32), opacities=np.full(1, 0.5, np.float32),
                    sh=np.zeros((1, 1, 3), np.float32), sh_degree=0), placed, spawn_m=(1.0, 2.0))
    with pytest.raises(ValueError, match="placed with spawn"):
        _write(tmp_path / "room.usda", parts, splat=placed)


def test_parts_placed_with_a_spawn_are_refused(tmp_path, parts):
    with pytest.raises(ValueError, match="load them with none"):
        _write(tmp_path / "room.usda", parts, boxes=StaticBoxes.load(parts["boxes"], (1.0, 0.0)))


def test_a_room_can_be_its_spawns_alone(tmp_path):
    room = Room.load(write_room(tmp_path / "empty.usda", SPAWNS))
    assert room.boxes is room.hulls is room.scan is room.splat is room.lighting is room.gantry is None


def test_a_usd_file_that_is_no_room_is_refused(tmp_path):
    from pxr import Usd, UsdGeom

    path = tmp_path / "plain.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Room")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="not a room file"):
        Room.load(path)


def test_a_sensor_session_takes_its_scene_from_the_room(tmp_path, parts):
    from humanoid_sim.sensors.session import SessionCfg, with_room

    path = _write(tmp_path / "room.usda", parts)
    cfg, room = with_room(SessionCfg(room=str(path), spawn="corner"))
    assert room.spawn.name == "corner" and cfg.spawn_m == (-2.0, 2.0)
    assert cfg.scene == cfg.collision == str(path)
    assert cfg.scan_mesh == str(parts["scan"][0]) and cfg.splat == str(parts["splat"])
    assert _close(cfg.lights, Lighting.parse(LIGHTS))
    lidar_only, _ = with_room(SessionCfg(room=str(path), cameras=False))
    assert lidar_only.splat is None and lidar_only.lights is None and lidar_only.scan_mesh == str(parts["scan"][0])
    assert with_room(SessionCfg()) == (SessionCfg(), None)
    with pytest.raises(ValueError, match="no scene"):
        with_room(SessionCfg(room=str(path), scene=str(parts["boxes"])))
    with pytest.raises(ValueError, match="spawn point of its room"):
        with_room(SessionCfg(spawn="corner"))


def test_a_renderer_takes_the_hosts_room(tmp_path, parts):
    from humanoid_sim.runtime.render import host_room, with_host_scene
    from humanoid_sim.sensors.session import SessionCfg

    path = _write(tmp_path / "room.usda", parts)
    record = Room.load(path, "corner", files=False).describe()
    assert host_room(None) is None
    assert host_room(record) == (str(path), "corner")
    cfg = with_host_scene(SessionCfg(), {"room": record, "scene": {"file": str(path), "spawn_m": [-2.0, 2.0]}})
    assert (cfg.room, cfg.spawn, cfg.scene) == (str(path), "corner", None)
    with pytest.raises(ValueError, match="not the host's"):
        host_room(record | {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="not readable here"):
        host_room(record | {"file": str(tmp_path / "elsewhere.usda")})


def test_cli_room_usd_and_room_options(tmp_path, parts):
    from humanoid_sim import cli

    out = tmp_path / "cli_room.usda"
    assert cli.main(["room-usd", str(out), "--boxes", str(parts["boxes"]), "--collision", str(parts["hulls"]),
                     "--scan-mesh", str(parts["scan"][0]), "--scan-texture", str(parts["scan"][1]),
                     "--scan-floor-texture", str(parts["scan"][2]), "--splat", str(parts["splat"]),
                     "--lights", str(parts["lights"]), "--gantry", str(parts["gantry"]),
                     "--spawn-point", "open_floor", "0.5", "-2", "0", "standing",
                     "--spawn-point", "corner", "-2", "2", "1", "home", "--default-spawn", "corner"]) == 0
    room = Room.load(out)
    assert room.spawn.name == "corner" and room.boxes is not None and room.gantry is not None

    def args(**given):
        fields = dict.fromkeys(cli.ROOM_REPLACES) | {"room": str(out), "spawn_at": "open_floor"} | given
        return argparse.Namespace(**fields)

    assert cli._scene(args()).spawn_m == (0.5, -2.0)
    assert cli._collision(args()) is not None and cli._gantry(args()) is not None
    with pytest.raises(SystemExit, match="no --scene"):
        cli._scene(args(scene=str(parts["boxes"])))
    with pytest.raises(SystemExit, match="--spawn-at names a spawn point of a --room"):
        cli._room(args(room=None))
