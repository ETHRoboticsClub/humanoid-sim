"""Write the hangar's table station as a scene the team can reopen: the room as one USD file (``humanoid-sim
room-usd``: the collision pieces, the room's boxes when they have no box at the spawn point, the splat as a payload,
the spawn point) and the prop as an objects file (``world/objects.py``), named together with their digests in a
manifest, ``station.json``, that ``pick.py --scene`` opens.

    python real2sim/sim/build_station.py --hangar /data/hangar --out outputs/real2sim/station

``--hangar`` is the folder of Controls' hangar files: ``hangar_splat.ply`` (required), ``hangar_proxy.npz`` (the boxes)
and a convex-piece fit of the scan (``*hulls*.npz``, ``spikes/hangar_collision/decompose.py``) when there are. The
station's table slab joins the pieces (``station.py``). The splat is written whole (the hangar around the station
stays in view of the observers), its crane parts cut into their own prims and the clutter on the table dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import station  # noqa: E402

ROOM_FILE = "hangar_table_station.usda"
SPLAT_FILE = "hangar_splat_station.usdc"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hangar", required=True, help="the folder with Controls' hangar files")
    p.add_argument("--out", required=True)
    p.add_argument("--hulls", default=None, help="the scan's convex pieces (default: a *hulls*.npz in --hangar)")
    p.add_argument("--no-splat", action="store_true", help="a room without the splat (physics only)")
    p.add_argument("--object", default=None, metavar="PROP.json",
                   help="a fitted object (object_usd.py) as the prop, instead of the can")
    p.add_argument("--grip", default=None, help="JSON of pick_plan.py's Grip fields for this prop, kept in the manifest")
    args = p.parse_args()

    from humanoid_sim.world.boxes import StaticBoxes
    from humanoid_sim.world.hulls import StaticHulls
    from humanoid_sim.world.room import Room, SpawnPoint, write_room
    from humanoid_sim.world.splat import convert

    hangar, out = Path(args.hangar), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hulls = Path(args.hulls) if args.hulls else next(iter(sorted(hangar.glob("*hulls*.npz"))), None)
    prop = station.PROP if args.object is None else station.Prop.from_file(Path(args.object))
    files = station.write_files(out, crane_parts=REPO / "examples" / "hangar_crane_parts.json", hulls=hulls, prop=prop)
    report = {"station": files, "hulls_source": None if hulls is None else str(hulls)}

    splat = None
    if not args.no_splat:
        splat = out / SPLAT_FILE
        cuts = splat.with_suffix(".parts-sha256")  # which cuts the file was written with
        if not splat.exists() or not cuts.exists() or cuts.read_text() != sha256(files["splat_parts"]):
            report["splat"] = convert(hangar / "hangar_splat.ply", splat, half=True, parts=files["splat_parts"])
            cuts.write_text(sha256(files["splat_parts"]))
    spawn = SpawnPoint(station.SPAWN_NAME, station.SPAWN_XY, station.SPAWN_YAW, station.SPAWN_POSE)
    pieces = StaticHulls.load(files["collision"])
    boxes_file = hangar / "hangar_proxy.npz"
    room_path = out / ROOM_FILE
    attempts = [StaticBoxes.load(boxes_file)] if boxes_file.exists() else []
    attempts.append(None)
    for boxes in attempts:  # the proxy boxes when the spawn point is clear of them, else the pieces alone
        try:
            write_room(room_path, [spawn], boxes=boxes, hulls=pieces, splat=splat)
            room = Room.load(room_path, files=splat is not None)
            Room.load(room_path, station.SPAWN_NAME, files=False)
            report["boxes"] = None if boxes is None else str(boxes_file)
            break
        except ValueError as e:
            report.setdefault("room_attempts", []).append(str(e))
            room_path.unlink(missing_ok=True)
    else:
        raise SystemExit(f"could not write the room: {report['room_attempts']}")
    objects = Path(files["objects"])
    manifest = {
        "schema": "real2sim-station/v1",
        "room": room_path.name, "spawn": station.SPAWN_NAME, "objects": objects.name,
        "prop": files["prop"], "grip": json.loads(args.grip) if args.grip else {}, "table_top_m": station.TABLE_TOP_M, "table": files["table"],
        "sha256": {"room": sha256(room_path), "objects": sha256(objects),
                   **({"splat": sha256(splat)} if splat is not None else {}),
                   **({} if prop.usd is None else {"prop": sha256(out / Path(prop.usd).name)})},
        "room_description": room.describe(),
    }
    (out / "station.json").write_text(json.dumps(manifest, indent=1) + "\n")
    report["manifest"] = str(out / "station.json")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
