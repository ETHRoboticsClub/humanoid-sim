"""The hangar's table station: the table, the robot's spawn point, the prop and the splat cuts, as numbers and as the
files a room is written from.

Everything here is in the hangar scan's frame (the splat PLY's, Controls' proxy boxes'), in metres and radians, unless
it says otherwise. The table is the clean grey work table at the hangar's west end: top 0.705 m (the splat's surface
median 0.709 m), x -9.4 to -6.6, y 5.3 to 7.0, turned 0.0305 rad like the room's boxes. The robot stands at its west
end, 0.30 m from the near edge, facing +x. The prop stands on the table 0.42 m ahead of the pelvis and 0.12 m to its
right, in reach of the right hand.

``python real2sim/sim/station.py files OUT`` writes the table's collision piece (merged into a room's own pieces when
``--hulls`` gives them), the prop (a ``world/objects.py`` objects file) and the splat cuts (``splat-usd --parts``).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# The table (scan frame).
TABLE_CENTER_XY = (-8.0, 6.15)
TABLE_HALF_XY = (1.4, 0.85)
TABLE_YAW = 0.0305
TABLE_TOP_M = 0.705
TABLE_SLAB_M = 0.03  # the collision piece's thickness, its top at the table top

# Where the robot starts (scan frame), its heading and pose: the room's spawn point.
SPAWN_NAME = "table_station"
SPAWN_XY = (-9.70, 6.15)
SPAWN_YAW = 0.0
SPAWN_POSE = "home"


@dataclass(frozen=True)
class Prop:
    """The prop: a can-sized cylinder (radius, height in m), standing on the table at ``xy_m`` in the world frame (the
    spawn point at the origin, x ahead of the robot). With ``usd``, a fitted object's file (``object_usd.py``) with full
    extents ``size_m``; the radius is then half its wider side."""

    name: str = "can"
    radius_m: float = 0.03
    height_m: float = 0.14
    mass_kg: float = 0.15
    friction: float = 1.0
    xy_m: tuple[float, float] = (0.42, -0.12)
    drop_m: float = 0.001  # starts this far above the table and settles
    rgb: tuple[float, float, float] = (0.85, 0.12, 0.10)
    usd: str | None = None
    size_m: tuple[float, float, float] | None = None
    table_top_m: float = TABLE_TOP_M

    @classmethod
    def from_file(cls, path: Path) -> Prop:
        """The object of a ``prop.json`` (``object_usd.py``), its USD file next to it."""
        p = json.loads(Path(path).read_text())
        size = tuple(float(v) for v in p["size_m"])
        return cls(name=p["name"], radius_m=max(size[:2]) / 2, height_m=size[2], mass_kg=p["mass_kg"],
                   friction=p["friction"], usd=str(Path(path).parent / p["usd"]), size_m=size)

    @property
    def start_m(self) -> tuple[float, float, float]:
        """Its centre at the start, world frame."""
        return (self.xy_m[0], self.xy_m[1], self.table_top_m + self.height_m / 2 + self.drop_m)

    def free_object(self) -> dict:
        """Its entry in an objects file (``world/objects.py``, ``WorldObjects.load``)."""
        shape = ({"shape": "cylinder", "size": [self.radius_m, self.height_m]} if self.usd is None else
                 {"shape": "mesh", "size": list(self.size_m), "usd": Path(self.usd).name})
        return {"name": self.name, **shape, "mass_kg": self.mass_kg, "friction": self.friction,
                "position_m": list(self.start_m), "yaw_rad": 0.0, "rgb": list(self.rgb)}


PROP = Prop()


def table_box(z_lo: float, z_hi: float, grow_m: float = 0.0) -> dict:
    """The table's footprint, grown by ``grow_m``, between two heights: a ``{center, half, yaw}`` box (scan frame)."""
    return {"center": [TABLE_CENTER_XY[0], TABLE_CENTER_XY[1], (z_lo + z_hi) / 2],
            "half": [TABLE_HALF_XY[0] + grow_m, TABLE_HALF_XY[1] + grow_m, (z_hi - z_lo) / 2], "yaw": TABLE_YAW}


def box_corners(box: dict) -> np.ndarray:
    """The 8 corners [8, 3] of a ``{center, half, yaw}`` box."""
    c, h, yaw = np.asarray(box["center"], float), np.asarray(box["half"], float), float(box["yaw"])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return c + (signs * h) @ R.T


def in_box(points: np.ndarray, box: dict) -> np.ndarray:
    """Which of ``points`` [N, 3] lie in the box."""
    c, h, yaw = np.asarray(box["center"], float), np.asarray(box["half"], float), float(box["yaw"])
    d = points - c
    x = math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1]
    y = -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1]
    return (np.abs(x) <= h[0]) & (np.abs(y) <= h[1]) & (np.abs(d[:, 2]) <= h[2])


def table_slab() -> np.ndarray:
    """The table's collision piece: its top at the table top, :data:`TABLE_SLAB_M` thick, over the whole table."""
    return box_corners(table_box(TABLE_TOP_M - TABLE_SLAB_M, TABLE_TOP_M))


def collision_pieces(hulls: Path | None = None) -> dict:
    """The station's convex pieces (``world/hulls.py`` arrays): the table slab, after the pieces of ``hulls`` (a room's
    fit to its scan) less those over the table, whose one-voxel thickening puts them about 5 cm above its top."""
    points, counts, rgb, dropped = [], [], [], 0
    if hulls is not None:
        with np.load(hulls) as f:
            src_points, src_counts = f["points"], f["counts"]
            src_rgb = f["rgb"] if "rgb" in f.files else np.tile((0.55, 0.62, 0.7), (len(src_counts), 1))
        over_table = table_box(0.3, 2.0, grow_m=0.05)
        for piece, colour in zip(np.split(src_points, np.cumsum(src_counts)[:-1]), src_rgb):
            if in_box(piece, over_table).mean() > 0.5:
                dropped += 1
                continue
            points.append(piece)
            counts.append(len(piece))
            rgb.append(colour)
    slab = table_slab()
    points.append(slab)
    counts.append(len(slab))
    rgb.append((0.6, 0.6, 0.62))
    return {"points": np.concatenate(points), "counts": np.asarray(counts, np.int64), "rgb": np.asarray(rgb, float),
            "dropped_over_table": dropped, "kept_from_room": len(counts) - 1}


def splat_parts(crane_parts: Path) -> dict:
    """``splat-usd --parts``: the crane's moving parts (``examples/hangar_crane_parts.json``) and what the station
    drops: the clutter the scan caught on the table top (above 0.76 m), an item hanging off its near edge and what is
    left of the clutter in front of that edge (a red blur where the right forearm moves)."""
    parts = json.loads(Path(crane_parts).read_text())
    parts.setdefault("drop", [])
    parts["drop"] = list(parts["drop"]) + [
        table_box(0.76, 1.5),
        {"center": [-9.44, 5.86, 0.70], "half": [0.10, 0.10, 0.12], "yaw": TABLE_YAW},
        {"center": [-9.46, 5.99, 0.86], "half": [0.12, 0.14, 0.10], "yaw": TABLE_YAW},
    ]
    return parts


def write_files(out: Path, *, crane_parts: Path, hulls: Path | None = None, prop: Prop = PROP) -> dict:
    """The station's inputs to ``splat-usd`` and ``room-usd`` and its objects file, in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    pieces = collision_pieces(hulls)
    np.savez(out / "station_collision.npz", points=pieces["points"], counts=pieces["counts"], rgb=pieces["rgb"])
    if prop.usd is not None:  # the object's files, next to the objects file that names them
        for f in sorted(Path(prop.usd).parent.glob(f"{Path(prop.usd).stem}*")):
            shutil.copyfile(f, out / f.name)
    (out / "station_objects.json").write_text(json.dumps({"free": [prop.free_object()]}, indent=1) + "\n")
    (out / "station_splat_parts.json").write_text(json.dumps(splat_parts(crane_parts), indent=1) + "\n")
    return {"collision": str(out / "station_collision.npz"), "pieces": int(len(pieces["counts"])),
            "room_pieces_kept": pieces["kept_from_room"],
            "room_pieces_dropped_over_table": pieces["dropped_over_table"],
            "objects": str(out / "station_objects.json"), "splat_parts": str(out / "station_splat_parts.json"),
            "prop": asdict(prop), "spawn": {"name": SPAWN_NAME, "xy_m": list(SPAWN_XY), "yaw_rad": SPAWN_YAW,
                                            "pose": SPAWN_POSE},
            "table": {"center_xy_m": list(TABLE_CENTER_XY), "half_xy_m": list(TABLE_HALF_XY), "yaw_rad": TABLE_YAW,
                      "top_m": TABLE_TOP_M}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("files", help="write the station's collision, objects and splat cuts")
    f.add_argument("out")
    f.add_argument("--crane-parts", default=str(Path(__file__).resolve().parents[2] / "examples" /
                                              "hangar_crane_parts.json"))
    f.add_argument("--hulls", default=None, help="the room's convex pieces (.npz) to merge the table into")
    args = p.parse_args()
    print(json.dumps(write_files(Path(args.out), crane_parts=Path(args.crane_parts),
                                 hulls=None if args.hulls is None else Path(args.hulls)), indent=1))


if __name__ == "__main__":
    main()
