"""Real2Sim step 3: the room's static LiDAR map, what moved taken out, and checks on it.

Reads DATA/lidar/sweeps.npz (ingest.py) and, on a --pitch grid, counts per cell the sweeps that ended a ray in it
(hits) and the sweeps whose rays passed through it (passes: the free part of each ray, from the sensor to
--margin short of the return). A cell that rays passed through more often than they hit it (passes >= --min-pass and
passes > --ratio x hits) held something only for a while: a person, a door, the robot's operator. Its returns are
taken out. A sweep never counts a pass in a cell next to one of its own returns (a ray grazing a tabletop or the floor
crosses cells that the same sweep hits), and cells below --keep-below (the floor layer) are never carved.

Writes DATA/map/:
  static.ply     the static returns on a 2 cm grid (centroid, hit count), floor at z = 0
  dynamic.ply    what was taken out, for a look
  map.json       counts, the floor's flatness (height of the floor per 0.5 m cell where it is seen), and the height of
                 each --surface asked for (a horizontal surface found in an x, y box: the densest 1 cm layer
                 between 0.3 and 1.6 m)

    uv run --no-project --python 3.12 --with numpy --with scipy python real2sim/lidar_map.py DATA \
        [--surface table:-9.4,-6.6,5.3,7.0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import voxel_centroids, write_ply  # noqa: E402


class Grid:
    def __init__(self, lo: np.ndarray, hi: np.ndarray, pitch: float):
        self.lo = np.floor(lo / pitch) * pitch - pitch
        self.pitch = pitch
        self.dims = (np.ceil((hi - self.lo) / pitch) + 2).astype(np.int64)

    def index(self, p: np.ndarray) -> np.ndarray:
        ijk = np.floor((p - self.lo) / self.pitch).astype(np.int64)
        ijk = np.clip(ijk, 0, self.dims - 1)
        return (ijk[:, 0] * self.dims[1] + ijk[:, 1]) * self.dims[2] + ijk[:, 2]

    @property
    def size(self) -> int:
        return int(np.prod(self.dims))


def neighbours(cells: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """The cells and their 26 neighbours (flat indices; wrap-around at the grid's faces is harmless here)."""
    off = np.array([(dx * dims[1] + dy) * dims[2] + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)])
    out = (cells[:, None] + off[None, :]).ravel()
    return np.unique(out[(out >= 0) & (out < int(np.prod(dims)))])


def carve(points, offsets, origin, grid: Grid, margin: float, ray_stride: int, sweep_stride: int):
    """Per cell, how many sweeps hit it and how many passed through it. A sweep never passes through a cell next to
    one of its own returns: a ray grazing a tabletop or the floor crosses the cells that the same sweep hits beside
    it, and those cells are not free."""
    hits = np.zeros(grid.size, np.uint16)
    passes = np.zeros(grid.size, np.uint16)
    step = grid.pitch
    for s in range(0, len(offsets) - 1):
        p = points[offsets[s]:offsets[s + 1]].astype(np.float64)
        cells = np.unique(grid.index(p))
        hits[cells] += 1
        if s % sweep_stride:
            continue
        own = neighbours(cells, grid.dims)
        rays = p[::ray_stride] - origin[s]
        length = np.linalg.norm(rays, axis=1)
        free = length - margin
        ok = free > step
        rays, length, free = rays[ok], length[ok], free[ok]
        unit = rays / length[:, None]
        n = int(np.ceil(free.max() / step))
        t = (np.arange(n) + 0.5) * step
        inside = t[None, :] < free[:, None]  # [R, n]
        samples = origin[s] + unit[:, None, :] * t[None, :, None]
        cells = np.unique(grid.index(samples[inside]))
        passes[np.setdiff1d(cells, own, assume_unique=True)] += 1
    return hits, passes


def floor_flatness(points: np.ndarray, cell: float = 0.5) -> dict:
    """Height of the floor in each cell where it is seen (the median of returns within 0.1 m of z = 0)."""
    low = points[np.abs(points[:, 2]) < 0.1]
    ij = np.floor(low[:, :2] / cell).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.argsort(key)
    key, z = key[order], low[order, 2]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    h = np.array([np.median(z[a:b]) for a, b in zip(starts, ends) if b - a >= 20])
    return {"cells": int(len(h)), "cell_m": cell, "p5_m": round(float(np.percentile(h, 5)), 4),
            "p50_m": round(float(np.percentile(h, 50)), 4), "p95_m": round(float(np.percentile(h, 95)), 4)}


def surface_height(points: np.ndarray, box) -> dict:
    """The densest 1 cm layer of returns between 0.3 and 1.6 m in an x, y box, refined as the median of the returns
    within 2 cm of it."""
    x0, x1, y0, y1 = box
    sel = points[(points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
                 & (points[:, 2] > 0.3) & (points[:, 2] < 1.6)]
    if len(sel) < 50:
        return {"returns": int(len(sel)), "height_m": None}
    hist, edges = np.histogram(sel[:, 2], bins=np.arange(0.3, 1.6001, 0.01))
    peak = edges[np.argmax(hist)] + 0.005
    near = sel[np.abs(sel[:, 2] - peak) < 0.02, 2]
    return {"returns": int(len(sel)), "layer_returns": int(len(near)), "height_m": round(float(np.median(near)), 4),
            "spread_p5_p95_m": [round(float(np.percentile(near, 5)), 4), round(float(np.percentile(near, 95)), 4)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--pitch", type=float, default=0.1, help="carving grid (m)")
    ap.add_argument("--margin", type=float, default=0.2, help="rays are free up to this far short of the return (m)")
    ap.add_argument("--min-pass", type=int, default=4)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--keep-below", type=float, default=0.12, help="never carve cells under this height (m)")
    ap.add_argument("--ray-stride", type=int, default=3, help="every n-th return casts a ray")
    ap.add_argument("--sweep-stride", type=int, default=2, help="every n-th sweep casts rays")
    ap.add_argument("--out-pitch", type=float, default=0.02)
    ap.add_argument("--surface", action="append", default=[], metavar="NAME:X0,X1,Y0,Y1",
                    help="report the height of the horizontal surface in this box (repeatable)")
    args = ap.parse_args()

    t0 = time.time()
    sw = np.load(args.data / "lidar" / "sweeps.npz")
    points, offsets, origin = sw["points"], sw["offsets"], sw["origin"].astype(np.float64)
    grid = Grid(points.min(axis=0).astype(np.float64), points.max(axis=0).astype(np.float64), args.pitch)
    print(f"grid {grid.dims.tolist()} of {args.pitch} m ({grid.size / 1e6:.1f} M cells)", flush=True)
    hits, passes = carve(points, offsets, origin, grid, args.margin, args.ray_stride, args.sweep_stride)
    # passes are counted on every sweep_stride-th sweep only: scale them to the hits' count of sweeps
    passes_scaled = passes.astype(np.float64) * args.sweep_stride
    dynamic_cell = (passes_scaled >= args.min_pass) & (passes_scaled > args.ratio * hits)
    print(f"carved in {time.time() - t0:.0f} s: {int((hits > 0).sum())} cells hit, {int(dynamic_cell.sum())} "
          f"dynamic", flush=True)
    idx = np.concatenate([grid.index(points[a:a + 4_000_000].astype(np.float64))
                          for a in range(0, len(points), 4_000_000)])
    dyn = dynamic_cell[idx] & (points[:, 2] >= args.keep_below)
    static, moved = points[~dyn], points[dyn]

    out = args.data / "map"
    out.mkdir(parents=True, exist_ok=True)
    cen, _, cnt = voxel_centroids(static, np.zeros(len(static)), args.out_pitch)
    write_ply(out / "static.ply", cen, count=cnt)
    dcen, _, dcnt = voxel_centroids(moved, np.zeros(len(moved)), args.out_pitch) if len(moved) else (
        np.zeros((0, 3)), None, np.zeros(0))
    write_ply(out / "dynamic.ply", dcen, count=dcnt)
    report = {
        "returns": int(len(points)), "static_returns": int(len(static)), "dynamic_returns": int(len(moved)),
        "static_voxels": int(len(cen)), "out_pitch_m": args.out_pitch,
        "bounds_m": [static.min(axis=0).astype(float).round(2).tolist(), static.max(axis=0).astype(float).round(2).tolist()],
        "floor": floor_flatness(static.astype(np.float64)),
        "surfaces": {},
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "seconds": round(time.time() - t0, 1),
    }
    for spec in args.surface:
        name, box = spec.split(":", 1)
        report["surfaces"][name] = {"box": [float(v) for v in box.split(",")],
                                    **surface_height(static, [float(v) for v in box.split(",")])}
    (out / "map.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("static_returns", "dynamic_returns", "static_voxels", "bounds_m",
                                             "floor", "surfaces", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
