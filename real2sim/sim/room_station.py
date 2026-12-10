"""Write a room filmed by phone (phone_room.py) as a scene pick.py opens, in build_station.py's format: its splat with the
movable object taken out, the table, the wall and what stands around as convex pieces, and the object itself, fitted
(object_fit.py, object_usd.py), free to move and exactly where it stood in the video.

    python real2sim/sim/room_station.py --room room.json --splat SPLAT.ply --object DIR/prop.json --out OUT \\
        --heading-deg 90 [--reach 0.42,-0.12] [--grip '{"height_m": 0.13}']

The robot faces --heading-deg (0: x, away from the cameras, 90: y, along the table), with the object --reach ahead of
its pelvis and to its left. Two observers look from its left (--observers-right: from its right, as at the hangar table).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import station  # noqa: E402
from build_station import sha256  # noqa: E402

SPAWN = "at_the_table"


def box(center, half) -> np.ndarray:
    return station.box_corners({"center": center, "half": half, "yaw": 0.0})


def pieces(room: dict, prop_xy, prop_radius: float) -> list[tuple[str, np.ndarray]]:
    """The room's convex pieces by name: the table top and its legs, the wall, and every thing but the prop."""
    t = room["table"]
    (cx, cy), (hx, hy), top = t["center_xy_m"], t["half_xy_m"], t["top_m"]
    slab = station.TABLE_SLAB_M
    out = [("table", box([cx, cy, top - slab / 2], [hx, hy, slab / 2]))]
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        out.append((f"leg_{i}", box([cx + sx * (hx - 0.03), cy + sy * (hy - 0.03), (top - slab) / 2],
                                    [0.02, 0.02, (top - slab) / 2])))
    if room["wall"] is not None:
        n = np.array([*room["wall"]["normal_xy"], 0.0])
        along = np.array([-n[1], n[0], 0.0])
        mid = n * (room["wall"]["offset_m"] + 0.05)
        out.append(("wall", np.array([mid + a * 0.05 * n + b * 3.0 * along + [0, 0, z]
                                      for a in (-1, 1) for b in (-1, 1) for z in (0.0, 2.5)])))
    for i, thing in enumerate(room["things"]):
        if thing["on"] == "table" and math.dist(thing["middle_m"][:2], prop_xy) < prop_radius + 0.03:
            continue
        out.append((f"{thing['on']}_thing_{i}", np.asarray(thing["hull"], float)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--room", type=Path, required=True, help="phone_room.py's room.json")
    p.add_argument("--splat", type=Path, default=None, help="the room's splat (PLY, train_masked.py); none: physics only")
    p.add_argument("--object", type=Path, required=True, help="the fitted object's prop.json (object_usd.py)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--heading-deg", type=float, default=0.0)
    p.add_argument("--reach", default="0.42,-0.12")
    p.add_argument("--observers-right", action="store_true")
    p.add_argument("--grip", default=None, help="JSON of pick_plan.py's Grip fields for this object")
    args = p.parse_args()

    from humanoid_sim.world.hulls import StaticHulls
    from humanoid_sim.world.room import Room, SpawnPoint, write_room
    from humanoid_sim.world.splat import convert

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    room = json.loads(args.room.read_text())
    top = room["table"]["top_m"]
    at = json.loads(args.object.read_text())["position_m"]
    yaw = math.radians(args.heading_deg)
    ahead, left = (float(v) for v in args.reach.split(","))
    spawn_xy = (at[0] - math.cos(yaw) * ahead + math.sin(yaw) * left, at[1] - math.sin(yaw) * ahead - math.cos(yaw) * left)
    # The world is the room moved to the spawn point; only the robot is turned.
    prop = replace(station.Prop.from_file(args.object), xy_m=(at[0] - spawn_xy[0], at[1] - spawn_xy[1]), table_top_m=top)

    named = pieces(room, at[:2], prop.radius_m)
    np.savez(out / "room_collision.npz", points=np.concatenate([q for _, q in named]),
             counts=np.array([len(q) for _, q in named], np.int64), rgb=np.tile((0.6, 0.6, 0.62), (len(named), 1)))
    for f in sorted(Path(prop.usd).parent.glob(f"{Path(prop.usd).stem}*")):
        shutil.copyfile(f, out / f.name)
    objects = out / "room_objects.json"
    objects.write_text(json.dumps({"free": [prop.free_object()]}, indent=1) + "\n")

    report, splat = {"pieces": [n for n, _ in named]}, None
    if args.splat is not None:
        ply = out / "room_splat.ply"
        cut = subprocess.run([sys.executable, str(HERE.parent / "splat" / "cut_object.py"), str(args.splat), str(ply),
                              f"--at={at[0]},{at[1]},{top}", "--radius", str(prop.radius_m), "--height", str(prop.height_m),
                              "--room", str(args.room)], check=True, capture_output=True, text=True)
        report["cut"] = json.loads(cut.stdout)
        splat = out / "room_splat.usdc"
        report["splat"] = convert(ply, splat, half=True)
        ply.unlink()
    spawn = SpawnPoint(SPAWN, spawn_xy, yaw, station.SPAWN_POSE)
    path = out / "room.usda"
    write_room(path, [spawn], hulls=StaticHulls.load(out / "room_collision.npz"), splat=splat)
    loaded = Room.load(path, SPAWN, files=splat is not None)
    side = -1.0 if args.observers_right else 1.0
    manifest = {
        "schema": "real2sim-station/v1", "room": path.name, "spawn": SPAWN, "objects": objects.name,
        "prop": asdict(prop), "grip": json.loads(args.grip) if args.grip else {}, "table_top_m": top,
        "table": room["table"], "scale": room["scale"],
        "observers": {"observer_front": [[1.30, side * 1.05, 1.45], [0.25, -0.10, 0.85]],
                      "observer_back": [[-0.75, side * 0.80, 1.55], [0.50, -0.05, 0.80]]},
        "sha256": {"room": sha256(path), "objects": sha256(objects), "prop": sha256(out / Path(prop.usd).name),
                   **({"splat": sha256(splat)} if splat is not None else {})},
        "room_description": loaded.describe(),
    }
    (out / "station.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({**report, "spawn_xy_m": [round(v, 3) for v in spawn_xy], "prop": manifest["prop"],
                      "manifest": str(out / "station.json")}, indent=1, default=str))


if __name__ == "__main__":
    main()
