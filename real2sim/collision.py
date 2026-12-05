"""Real2Sim step 4: convex collision pieces and a room USD from the static LiDAR map.

The static map (lidar_map.py) becomes a solid on a --pitch grid: cells with at least --min-returns returns, dilated
by one cell with holes filled. From there it follows spikes/hangar_collision/decompose.py (humanoid-sim #154), whose
functions it uses: content entirely below --low-m is not collided (floor noise, what a foot steps over), what crosses
--low-m is extended down to the floor, the solid is cut into --tile-m tiles and connected components, and CoACD
decomposes each. Pieces are written as world/hulls.py's .npz (points, counts), and a room USD (world/room.py) holds
them with a spawn point where the recording started.

Writes DATA/collision/:
  pieces.npz     the convex pieces, in the map's frame (floor at z = 0)
  room.usda      a humanoid-sim room with the pieces and the spawn point ``recording_start`` (the robot's first
                 position, facing as it did, standing)
  collision.json counts, coverage of the map by the pieces (as decompose.py reports it), options

    PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-image --with trimesh \
        --with coacd --with usd-core --with pyyaml python real2sim/collision.py DATA [--crop X0,X1,Y0,Y1]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_alignment import read_ply_xyz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def spike():
    """spikes/hangar_collision/decompose.py, the #154 fitter, as a module."""
    path = ROOT / "spikes" / "hangar_collision" / "decompose.py"
    spec = importlib.util.spec_from_file_location("hangar_decompose", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_counts(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        lines = head.decode().splitlines()
        n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
        types = {"float": "<f4", "uchar": "u1", "uint": "<u4", "double": "<f8", "int": "<i4"}
        props = [(x.split()[2], types[x.split()[1]]) for x in lines if x.startswith("property")]
        data = np.frombuffer(f.read(), dtype=np.dtype(props), count=n)
    return data["count"].astype(np.int64)


def solid_from_points(points, counts, pitch: float, low_m: float, max_z: float, min_returns: int):
    """Labels of the solid's connected components on the grid and the grid's index-to-map transform, as
    decompose.solid_components gives them for a mesh."""
    from scipy import ndimage

    keep = (points[:, 2] < max_z) & (points[:, 2] > -pitch)
    points, counts = points[keep], counts[keep]
    lo = points.min(axis=0) - 1.5 * pitch
    lo[2] = min(lo[2], -1.5 * pitch)
    ijk = np.floor((points - lo) / pitch).astype(np.int64)
    dims = ijk.max(axis=0) + 2
    flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    per_cell = np.bincount(flat, weights=counts, minlength=int(np.prod(dims)))
    occ = (per_cell >= min_returns).reshape(dims)
    occ = ndimage.binary_fill_holes(ndimage.binary_dilation(occ, iterations=1))
    origin = lo + 0.5 * pitch
    k_floor = int(np.ceil(-origin[2] / pitch))
    k_low = int(np.floor((low_m - origin[2]) / pitch))
    occ[:, :, :k_low] = False  # nothing below low_m on its own ...
    occ[:, :, k_floor:k_low] |= occ[:, :, k_low:k_low + 1]  # ... but what crosses it stands on the floor
    labels, _ = ndimage.label(occ)
    transform = np.eye(4)
    transform[:3, :3] *= pitch
    transform[:3, 3] = origin
    return labels, np.bincount(labels.ravel())[1:], transform


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--crop", default=None, metavar="X0,X1,Y0,Y1", help="only this x, y box of the map (m)")
    ap.add_argument("--pitch", type=float, default=0.05)
    ap.add_argument("--low-m", type=float, default=0.15)
    ap.add_argument("--max-z", type=float, default=2.5)
    ap.add_argument("--min-returns", type=int, default=3, help="returns a cell needs to be solid")
    ap.add_argument("--min-voxels", type=int, default=8)
    ap.add_argument("--tile-m", type=float, default=3.0)
    ap.add_argument("--threshold", type=float, default=0.1, help="CoACD concavity threshold")
    ap.add_argument("--max-hull-vertices", type=int, default=64)
    args = ap.parse_args()

    from scipy import ndimage

    dec = spike()
    t0 = time.time()
    pts = read_ply_xyz(args.data / "map" / "static.ply")
    cnt = read_counts(args.data / "map" / "static.ply")
    if args.crop:
        x0, x1, y0, y1 = (float(v) for v in args.crop.split(","))
        sel = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        pts, cnt = pts[sel], cnt[sel]
    labels, sizes, transform = solid_from_points(pts, cnt, args.pitch, args.low_m, args.max_z, args.min_returns)
    print(f"solid: grid {labels.shape}, {len(sizes)} components, {int((sizes >= args.min_voxels).sum())} with >= "
          f"{args.min_voxels} voxels ({time.time() - t0:.0f} s)", flush=True)
    occ = np.isin(labels, np.flatnonzero(sizes >= args.min_voxels) + 1)
    tile = max(1, round(args.tile_m / args.pitch))
    meshes = []
    for x0 in range(0, occ.shape[0], tile):
        for y0 in range(0, occ.shape[1], tile):
            block = occ[x0:x0 + tile, y0:y0 + tile]
            if not block.any():
                continue
            sub, _ = ndimage.label(block)
            for k, sl in enumerate(ndimage.find_objects(sub), start=1):
                if sl is None:
                    continue
                mask = sub[sl] == k
                if mask.sum() < args.min_voxels:
                    continue
                start = np.array([x0 + sl[0].start, y0 + sl[1].start, sl[2].start], dtype=np.float64)
                local = transform.copy()
                local[:3, 3] += transform[:3, :3] @ start
                meshes.append(dec.component_mesh(mask, local))
    print(f"tiles of {args.tile_m} m: {len(meshes)} solids ({time.time() - t0:.0f} s)", flush=True)
    pieces = []
    for i, m in enumerate(meshes):
        pieces += [p for p in dec.decompose(m, args.threshold, args.max_hull_vertices)
                   if p[:, 2].max() >= args.low_m + args.pitch]
        if i % 50 == 0:
            print(f"  {i}/{len(meshes)} solids, {len(pieces)} pieces ({time.time() - t0:.0f} s)", flush=True)
    out = args.data / "collision"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pieces.npz", points=np.concatenate(pieces), counts=np.array([len(p) for p in pieces]))
    rng = np.random.default_rng(0)
    above = pts[(pts[:, 2] > args.low_m) & (pts[:, 2] < args.max_z)]
    sample = above[rng.choice(len(above), min(200_000, len(above)), replace=False)]
    rep = dec.report("pieces", pieces, sample, args.low_m, rng)

    # A room with the pieces and the robot's start as its spawn point.
    from humanoid_sim.world.hulls import StaticHulls
    from humanoid_sim.world.room import Room, SpawnPoint, write_room

    # The spawn point: where the robot stood at the first frame, or the first later frame's spot that Room.load finds
    # clear of the pieces (the operator's legs or a ghost of the drift can sit on the first).
    frames = json.loads((args.data / "frames.json").read_text())["frames"]
    T_lc = np.array(json.loads((args.data / "meta.json").read_text())["T_lidar_camera"])
    hulls = StaticHulls.load(out / "pieces.npz")
    room_path = out / "room.usda"
    spawn, refused = None, []
    for f in frames[::5]:
        T_wc = np.array(f["T_world_camera"])
        T_wl = T_wc @ np.linalg.inv(T_lc)
        fwd = T_wc[:3, 2]  # the camera's optical axis: where the robot faced
        cand = SpawnPoint("recording_start", (float(T_wl[0, 3]), float(T_wl[1, 3])),
                          float(np.arctan2(fwd[1], fwd[0])), "standing")
        if args.crop:
            x0, x1, y0, y1 = (float(v) for v in args.crop.split(","))
            if not (x0 + 1 < cand.xy_m[0] < x1 - 1 and y0 + 1 < cand.xy_m[1] < y1 - 1):
                continue
        try:
            write_room(room_path, [cand], default_spawn="recording_start", hulls=hulls)
            Room.load(room_path)
            spawn = cand
            break
        except ValueError as e:
            refused.append(f"{Path(f['file']).stem}: {e}"[:200])
    report = {"pieces": len(pieces), "solids": len(meshes), "coverage": rep,
              "spawn": None if spawn is None else {"xy_m": list(spawn.xy_m), "yaw_rad": spawn.yaw_rad,
                                                   "pose": spawn.pose},
              "spawn_refused": refused[:10], "room": str(room_path) if spawn else None,
              "seconds": round(time.time() - t0, 1),
              "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    (out / "collision.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("pieces", "solids", "spawn", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
