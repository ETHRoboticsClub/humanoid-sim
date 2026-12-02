"""A room in one USD file: its collision, its look (scan, splat, lights), its gantry crane and the named points the
robot can start at, each with the pose it starts in.

The file (schema :data:`SCHEMA`, usually ``.usda``) is in the room's own frame (the scan's), in metres, z up, the
floor at z = 0. Its default prim is :data:`ROOT`, whose custom data names the schema:

* ``/Room/Boxes/box_NNNN``: the static boxes as ``Cube`` prims (``world/boxes.py``), ``humanoid:wall`` on each when
  the boxes say which are walls, the scan floor's outline as ``humanoid:floorCorners`` on ``/Room/Boxes``;
* ``/Room/Hulls/hull_NNNN``: the convex collision pieces as ``Mesh`` prims (``world/hulls.py``);
* ``/Room/Scan``: the scan's files (``world/scan.py``) as asset attributes ``humanoid:mesh``, ``humanoid:texture``
  and ``humanoid:floorTexture``, their SHA-256 digests in its custom data;
* ``/Room/Splat``: the splat (``humanoid-sim splat-usd`` with no spawn) as a payload, its digest in its custom data;
* ``/Room/Lights`` and ``/Room/Sun``: the lighting (``sensors/lights.py``) as UsdLux prims, the dome and ambient
  settings as attributes of ``/Room/Lights``;
* ``/Room/Gantry``: the crane (``world/trolley.py``), one ``humanoid:gantry:<field>`` attribute per
  :class:`~humanoid_sim.world.trolley.GantryRig` field;
* ``/Room/Spawns/<name>``: each spawn point as an Xform (a translation in x and y, a turn about z) with the named pose
  it starts in (``humanoid:pose``, one of :data:`~humanoid_sim.model.poses.POSES`); ``humanoid:defaultSpawn`` on
  ``/Room`` names the one used when none is asked for.

Every part but the spawns is optional. Asset paths are relative to the room file. The boxes, pieces and gantry are
kept in the room's frame and placed as the separate files are (``world = room frame - spawn``): the chosen spawn point
goes to the world origin, and the robot starts there, turned by the spawn's yaw. The room's other files are not read
for physics: :meth:`Room.load` checks their digests only with ``files``, for the front ends that read them (the RTX
sensors, the viewers).

:func:`write_room` writes one from the separate files (``humanoid-sim room-usd``). pxr is imported lazily.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_sim.model.poses import POSES

SCHEMA = "humanoid-sim-room/v1"
SUFFIXES = (".usd", ".usda", ".usdc")
ROOT = "/Room"
BOXES = f"{ROOT}/Boxes"
HULLS = f"{ROOT}/Hulls"
SCAN = f"{ROOT}/Scan"
SPLAT = f"{ROOT}/Splat"
LIGHTS = f"{ROOT}/Lights"
SUN = f"{ROOT}/Sun"
GANTRY = f"{ROOT}/Gantry"
SPAWNS = f"{ROOT}/Spawns"
SCHEMA_KEY = "humanoid:schema"
SHA_KEY = "humanoid:sha256"
DEFAULT_SPAWN_ATTR = "humanoid:defaultSpawn"
POSE_ATTR = "humanoid:pose"
FLOOR_ATTR = "humanoid:floorCorners"
GANTRY_PREFIX = "humanoid:gantry:"
SCAN_ATTRS = {"mesh": "humanoid:mesh", "texture": "humanoid:texture", "floor_texture": "humanoid:floorTexture"}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_room_file(path: str | Path) -> bool:
    """Whether ``path`` names a USD file, which a room's collision is read from."""
    return Path(path).suffix.lower() in SUFFIXES


@dataclass(frozen=True)
class SpawnPoint:
    """A named point of the room (its frame) the robot starts at, turned ``yaw_rad`` about z, in ``pose``."""

    name: str
    xy_m: tuple[float, float]
    yaw_rad: float = 0.0
    pose: str = "home"

    def __post_init__(self):
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"spawn {self.name!r}: a name of letters, digits and underscores, not starting with a digit")
        xy = tuple(float(v) for v in self.xy_m)
        if len(xy) != 2 or not all(math.isfinite(v) for v in (*xy, float(self.yaw_rad))):
            raise ValueError(f"spawn {self.name}: a finite (x, y) and yaw")
        if self.pose not in POSES:
            raise ValueError(f"spawn {self.name}: pose {self.pose!r}, one of {POSES}")
        object.__setattr__(self, "xy_m", xy)
        object.__setattr__(self, "yaw_rad", float(self.yaw_rad))

    def describe(self) -> dict:
        return {"name": self.name, "xy_m": list(self.xy_m), "yaw_rad": self.yaw_rad, "pose": self.pose}


@dataclass(frozen=True)
class RoomFile:
    """A file the room refers to and the digest the room records for it."""

    file: str
    sha256: str

    def describe(self) -> dict:
        return {"file": self.file, "sha256": self.sha256}


@dataclass(frozen=True)
class Room:
    """A room file as loaded at one of its spawn points: boxes, pieces and crane placed in the world frame."""

    file: str
    sha256: str
    spawn: SpawnPoint
    spawns: tuple[str, ...]
    boxes: object | None = None  # StaticBoxes, with the scan attached
    hulls: object | None = None  # StaticHulls
    scan: object | None = None  # ScanFiles
    splat: RoomFile | None = None
    lighting: object | None = None  # Lighting, fixtures in the room's frame
    gantry: object | None = None  # GantryRig, placed

    @property
    def spawn_m(self) -> tuple[float, float]:
        return self.spawn.xy_m

    @classmethod
    def load(cls, path: str | Path, spawn: str | None = None, *, files: bool = True) -> Room:
        """The room at ``path`` with its spawn point ``spawn`` (default: the room's default) at the world origin.
        With ``files`` the scan's and splat's files must be there with the digests the room records; without, they
        are not read (a front end that only steps the physics)."""
        from humanoid_sim.sensors.lights import read_lighting
        from humanoid_sim.world.boxes import StaticBoxes
        from humanoid_sim.world.hulls import StaticHulls
        from humanoid_sim.world.scan import ScanFiles, file_sha256

        path = Path(path)
        sha = file_sha256(path)
        stage = _open(path)
        points = _read_spawns(stage, path)
        name = spawn or _string(stage.GetPrimAtPath(ROOT), DEFAULT_SPAWN_ATTR)
        if name not in points:
            raise ValueError(f"{path}: no spawn point {name!r}; it has {sorted(points)}")
        point = points[name]
        scan = None
        if (recorded := _scan_files(stage, path)) is not None:
            if files:
                scan = ScanFiles.of(*(recorded[role].file if role in recorded else None for role in SCAN_ATTRS))
                for entry in recorded.values():
                    _check_digest(path, entry, scan.sha256[entry.file])
            else:
                scan = ScanFiles(**{role: recorded[role].file if role in recorded else None for role in SCAN_ATTRS},
                                 sha256={e.file: e.sha256 for e in recorded.values()})
        boxes = StaticBoxes.load(path, point.xy_m, scan=scan) if stage.GetPrimAtPath(BOXES).IsValid() else None
        hulls = StaticHulls.load(path, point.xy_m) if stage.GetPrimAtPath(HULLS).IsValid() else None
        splat = _splat_file(stage, path)
        if splat is not None and files:
            _check_digest(path, splat, file_sha256(Path(splat.file)))
        gantry = _read_gantry(stage, path)
        colliders = hulls if hulls is not None else boxes
        if colliders is not None and colliders.clearance_m() == 0.0:
            shape = "convex piece" if hulls is not None else "box"
            raise ValueError(f"{path}: spawn point {name} {point.xy_m} is inside a {shape}: the robot starts there")
        return cls(file=str(path), sha256=sha, spawn=point, spawns=tuple(sorted(points)), boxes=boxes, hulls=hulls,
                   scan=scan, splat=splat, lighting=read_lighting(stage, LIGHTS, SUN, str(path)),
                   gantry=None if gantry is None else gantry.placed(point.xy_m))

    def describe(self) -> dict:
        """What a client needs to tell which room it is in, where, and which files make its look."""
        return {"file": self.file, "sha256": self.sha256, "spawn": self.spawn.describe(), "spawns": list(self.spawns),
                "splat": None if self.splat is None else self.splat.describe(),
                "scan": None if self.scan is None else self.scan.describe(),
                "lighting": self.lighting is not None}


def read_boxes(path: str | Path) -> dict:
    """The room's boxes as the arrays of a boxes ``.npz`` (``world/boxes.py``), in the room's frame."""
    from pxr import Gf, UsdGeom

    from humanoid_sim.world.boxes import WALL_ATTR

    stage = _open(Path(path))
    root = stage.GetPrimAtPath(BOXES)
    if not root.IsValid():
        raise ValueError(f"{path}: the room has no boxes ({BOXES})")
    center, half, yaw, rgb, wall = [], [], [], [], []
    for prim in sorted((p for p in root.GetChildren() if p.IsA(UsdGeom.Cube)), key=lambda p: p.GetName()):
        cube = UsdGeom.Cube(prim)
        ops = cube.GetOrderedXformOps()
        kinds = [op.GetOpType() for op in ops]
        if kinds != [UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeOrient, UsdGeom.XformOp.TypeScale] or \
                cube.GetSizeAttr().Get() != 2.0:
            raise ValueError(f"{path}: {prim.GetPath()} is not a box as world/boxes.py writes one (size 2; translate, "
                             "orient, scale)")
        q = Gf.Quatd(ops[1].Get())
        x, y, z = q.GetImaginary()
        if abs(x) > 1e-9 or abs(y) > 1e-9:
            raise ValueError(f"{path}: {prim.GetPath()} is turned about more than the vertical")
        center.append(list(ops[0].Get()))
        half.append(list(ops[2].Get()))
        yaw.append(2.0 * math.atan2(z, q.GetReal()))
        color = cube.GetDisplayColorAttr().Get()
        rgb.append(list(color[0]) if color else [math.nan] * 3)
        wall.append(bool(prim.GetAttribute(WALL_ATTR).Get()) if prim.HasAttribute(WALL_ATTR) else None)
    if not center:
        raise ValueError(f"{path}: {BOXES} holds no boxes")
    data = {"center": np.array(center), "half": np.array(half), "yaw": np.array(yaw), "rgb": np.array(rgb)}
    if any(w is not None for w in wall):
        if any(w is None for w in wall):
            raise ValueError(f"{path}: {WALL_ATTR} on some boxes only")
        data["wall"] = np.array(wall, dtype=bool)
    if root.HasAttribute(FLOOR_ATTR):
        data["floor_corners"] = np.array([list(v) for v in root.GetAttribute(FLOOR_ATTR).Get()], dtype=np.float64)
    return data


def read_hulls(path: str | Path) -> dict:
    """The room's convex pieces as the arrays of a pieces ``.npz`` (``world/hulls.py``), in the room's frame."""
    from pxr import UsdGeom

    stage = _open(Path(path))
    root = stage.GetPrimAtPath(HULLS)
    if not root.IsValid():
        raise ValueError(f"{path}: the room has no convex pieces ({HULLS})")
    points, counts, rgb = [], [], []
    for prim in sorted((p for p in root.GetChildren() if p.IsA(UsdGeom.Mesh)), key=lambda p: p.GetName()):
        mesh = UsdGeom.Mesh(prim)
        if UsdGeom.Xformable(prim).GetOrderedXformOps():
            raise ValueError(f"{path}: {prim.GetPath()} has a transform; a piece's points are in the room's frame")
        p = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
        points.append(p)
        counts.append(len(p))
        color = mesh.GetDisplayColorAttr().Get()
        rgb.append(list(color[0]) if color else [math.nan] * 3)
    if not counts:
        raise ValueError(f"{path}: {HULLS} holds no pieces")
    return {"points": np.concatenate(points), "counts": np.array(counts, dtype=np.int64), "rgb": np.array(rgb)}


def write_room(out: str | Path, spawns: Sequence[SpawnPoint], *, default_spawn: str | None = None, boxes=None,
               hulls=None, scan=None, splat: str | Path | None = None, lighting=None, gantry=None) -> Path:
    """Write a room file at ``out`` with its ``spawns`` (``default_spawn`` the default, else the first) and any of:
    ``boxes`` (:class:`~humanoid_sim.world.boxes.StaticBoxes`) and ``hulls``
    (:class:`~humanoid_sim.world.hulls.StaticHulls`), both loaded with no spawn (the room's frame); the ``scan``
    (:class:`~humanoid_sim.world.scan.ScanFiles`); a ``splat`` file written by ``splat-usd`` with no spawn; the
    ``lighting`` (:class:`~humanoid_sim.sensors.lights.Lighting`); the ``gantry``
    (:class:`~humanoid_sim.world.trolley.GantryRig`, in the room's frame). The pieces collide when given, else the
    boxes, as in a scene (``world/hulls.py``)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from humanoid_sim.sensors.lights import write_lighting
    from humanoid_sim.world.boxes import author_boxes
    from humanoid_sim.world.hulls import author_hulls
    from humanoid_sim.world.scan import file_sha256
    from humanoid_sim.world.splat import written_spawn

    out = Path(out)
    if not is_room_file(out):
        raise ValueError(f"{out}: a room file is USD, one of {SUFFIXES}")
    names = [s.name for s in spawns]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"spawns {names}: at least one, each name once")
    default_spawn = default_spawn or names[0]
    if default_spawn not in names:
        raise ValueError(f"default spawn {default_spawn!r} is not one of {names}")
    for what, shapes in (("boxes", boxes), ("pieces", hulls)):
        if shapes is not None and tuple(shapes.spawn_m) != (0.0, 0.0):
            raise ValueError(f"the {what} are placed with spawn {shapes.spawn_m}: load them with none (the room's frame)")
    if splat is not None:
        placed = written_spawn(splat)
        if placed is None:
            raise ValueError(f"{splat} does not record its spawn: write it again with `humanoid-sim splat-usd`")
        if placed != (0.0, 0.0):
            raise ValueError(f"{splat} is placed with spawn {list(placed)}: write it with none (the room's frame)")

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    root.SetCustomDataByKey(SCHEMA_KEY, SCHEMA)
    root.CreateAttribute(DEFAULT_SPAWN_ATTR, Sdf.ValueTypeNames.String).Set(default_spawn)
    stage.GetRootLayer().documentation = "A humanoid-sim room (src/humanoid_sim/world/room.py)"

    def asset(path) -> Sdf.AssetPath:
        return Sdf.AssetPath(os.path.relpath(Path(path).resolve(), out.parent.resolve()).replace(os.sep, "/"))

    if boxes is not None:
        cubes = author_boxes(stage, BOXES, boxes)
        if hulls is None:
            for cube in cubes:
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if boxes.floor_corners is not None:
            stage.GetPrimAtPath(BOXES).CreateAttribute(FLOOR_ATTR, Sdf.ValueTypeNames.Double2Array).Set(
                [Gf.Vec2d(*map(float, c)) for c in boxes.floor_corners])
    if hulls is not None:
        author_hulls(stage, HULLS, hulls)
    if scan is not None:
        prim = UsdGeom.Scope.Define(stage, SCAN).GetPrim()
        digests = {}
        for role, attr in SCAN_ATTRS.items():
            file = getattr(scan, role)
            if file is not None:
                prim.CreateAttribute(attr, Sdf.ValueTypeNames.Asset).Set(asset(file))
                digests[role] = scan.sha256[file]
        prim.SetCustomDataByKey(SHA_KEY, digests)
    if splat is not None:
        prim = UsdGeom.Xform.Define(stage, SPLAT).GetPrim()
        prim.GetPayloads().AddPayload(asset(splat).path)
        prim.SetCustomDataByKey(SHA_KEY, file_sha256(Path(splat)))
    if lighting is not None:
        write_lighting(stage, lighting, LIGHTS, SUN)
    if gantry is not None:
        prim = UsdGeom.Scope.Define(stage, GANTRY).GetPrim()
        for key, value in gantry.describe().items():
            if value is None:
                continue
            if isinstance(value, list):
                prim.CreateAttribute(GANTRY_PREFIX + key, Sdf.ValueTypeNames.DoubleArray).Set([float(v) for v in value])
            else:
                prim.CreateAttribute(GANTRY_PREFIX + key, Sdf.ValueTypeNames.Double).Set(float(value))
    UsdGeom.Scope.Define(stage, SPAWNS)
    for s in spawns:
        xform = UsdGeom.Xform.Define(stage, f"{SPAWNS}/{s.name}")
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(s.xy_m[0], s.xy_m[1], 0.0))
        xform.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(math.degrees(s.yaw_rad))
        xform.GetPrim().CreateAttribute(POSE_ATTR, Sdf.ValueTypeNames.Token).Set(s.pose)
    stage.GetRootLayer().Save()
    return out


def _open(path: Path):
    """The room's stage, without its payloads (the splat), checked to be a room in metres with z up."""
    from pxr import Sdf, Usd, UsdGeom

    if (layer := Sdf.Layer.Find(str(path))) is not None:
        layer.Reload()  # a layer this process has open may be older than the file
    stage = Usd.Stage.Open(str(path), Usd.Stage.LoadNone)
    if stage is None:
        raise ValueError(f"{path}: not a USD file")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError(f"{path}: a room is in metres with z up")
    root = stage.GetPrimAtPath(ROOT)
    if not root.IsValid() or root.GetCustomDataByKey(SCHEMA_KEY) != SCHEMA:
        raise ValueError(f"{path}: not a room file ({ROOT} with schema {SCHEMA!r})")
    return stage


def _string(prim, name: str) -> str | None:
    attr = prim.GetAttribute(name)
    return attr.Get() if attr.IsValid() else None


def _read_spawns(stage, path: Path) -> dict[str, SpawnPoint]:
    from pxr import UsdGeom

    root = stage.GetPrimAtPath(SPAWNS)
    points = {}
    for prim in root.GetChildren() if root.IsValid() else []:
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if [op.GetOpType() for op in ops] != [UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeRotateZ]:
            raise ValueError(f"{path}: spawn {prim.GetPath()} is a translation and a turn about z")
        x, y, z = ops[0].Get()
        if z != 0.0:
            raise ValueError(f"{path}: spawn {prim.GetName()} is off the floor (z = {z})")
        try:
            points[prim.GetName()] = SpawnPoint(prim.GetName(), (x, y), math.radians(ops[1].Get()),
                                                str(_string(prim, POSE_ATTR)))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    if not points:
        raise ValueError(f"{path}: the room has no spawn points ({SPAWNS})")
    return points


def _resolve(stage, asset: str) -> str:
    from pxr import Sdf

    return str(Path(Sdf.ComputeAssetPathRelativeToLayer(stage.GetRootLayer(), asset)))


def _scan_files(stage, path: Path) -> dict[str, RoomFile] | None:
    prim = stage.GetPrimAtPath(SCAN)
    if not prim.IsValid():
        return None
    digests = prim.GetCustomDataByKey(SHA_KEY) or {}
    out = {}
    for role, attr in SCAN_ATTRS.items():
        if prim.HasAttribute(attr):
            if role not in digests:
                raise ValueError(f"{path}: the scan's {role} has no digest")
            out[role] = RoomFile(_resolve(stage, prim.GetAttribute(attr).Get().path), str(digests[role]))
    if "mesh" not in out or "texture" not in out:
        raise ValueError(f"{path}: a scan has a mesh and a texture")
    return out


def _splat_file(stage, path: Path) -> RoomFile | None:
    prim = stage.GetPrimAtPath(SPLAT)
    if not prim.IsValid():
        return None
    payloads = prim.GetMetadata("payload")
    items = [] if payloads is None else payloads.GetAddedOrExplicitItems()
    if len(items) != 1 or not items[0].assetPath or prim.GetCustomDataByKey(SHA_KEY) is None:
        raise ValueError(f"{path}: {SPLAT} is one payload, the splat file, with its digest")
    return RoomFile(_resolve(stage, items[0].assetPath), str(prim.GetCustomDataByKey(SHA_KEY)))


def _check_digest(path: Path, entry: RoomFile, got: str) -> None:
    if got != entry.sha256:
        raise ValueError(f"{path}: {entry.file} has changed since the room was written (sha256 {got}, the room "
                         f"records {entry.sha256})")


def _read_gantry(stage, path: Path):
    from humanoid_sim.world.trolley import GantryRig

    prim = stage.GetPrimAtPath(GANTRY)
    if not prim.IsValid():
        return None
    fields = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith(GANTRY_PREFIX):
            value = attr.Get()
            fields[name.removeprefix(GANTRY_PREFIX)] = float(value) if isinstance(value, float) else list(value)
    try:
        return GantryRig.from_dict(fields)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{path}: gantry: {e}") from None
