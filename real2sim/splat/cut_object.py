"""A movable object taken out of a room's splat, and the table under it closed again.

train_masked.py leaves the object's pixels out, so what is left where it stood is unsupervised: floaters in its volume and
nothing on the spot it covered in every frame. This drops every Gaussian in the object's volume and over that spot, and
fills the spot with a copy of the table next to it: of the discs around it that are on the table and clear of the other
things, the one whose colours are the most even and nearest to the rim's.

    python real2sim/splat/cut_object.py IN.ply OUT.ply --at X,Y,Z --radius 0.04 --height 0.26 --room room.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

C0 = 0.28209479177387814  # the degree-0 spherical harmonic


def colours(g: np.ndarray) -> np.ndarray:
    return 0.5 + C0 * np.stack([g["f_dc_0"], g["f_dc_1"], g["f_dc_2"]], axis=1).astype(float)


def cut(g: np.ndarray, at, radius: float, height: float, table: dict, others: list, margin: float = 0.015,
        layer: float = 0.015) -> tuple[np.ndarray, dict]:
    """The Gaussians without the object that stands at ``at``, its spot filled; ``others``: (x, y, radius) of things
    the copied disc must be clear of."""
    P = np.stack([g["x"], g["y"], g["z"]], axis=1).astype(float)
    x, y, top = at
    r = radius + margin
    flat = np.hypot(P[:, 0] - x, P[:, 1] - y)
    inside = (flat < r) & (P[:, 2] > top - 0.03) & (P[:, 2] < top + height + 0.03)
    on_top = np.abs(P[:, 2] - top) < layer
    solid = on_top & (g["opacity"] > 0)  # more than half opaque
    rgb = colours(g)
    rim = solid & (flat > r) & (flat < r + 0.02)
    best = None
    for a in np.arange(24) * np.pi / 12:
        for far in (2 * r + 0.01, 2 * r + 0.04, 2 * r + 0.08):
            cx, cy = x + far * np.cos(a), y + far * np.sin(a)
            hx, hy = table["half_xy_m"]
            if abs(cx - table["center_xy_m"][0]) > hx - r - 0.02 or abs(cy - table["center_xy_m"][1]) > hy - r - 0.02:
                continue
            if any(np.hypot(cx - ox, cy - oy) < r + o for ox, oy, o in others):
                continue
            here = solid & (np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r)
            if here.sum() < 20:
                continue
            cost = rgb[here].std(axis=0).mean()
            if rim.sum() >= 20:
                cost += np.abs(np.median(rgb[here], axis=0) - np.median(rgb[rim], axis=0)).mean()
            if best is None or cost < best[0]:
                best = (cost, cx, cy)
    if best is None:
        raise SystemExit("no clear piece of table next to the object to copy")
    _, cx, cy = best
    patch = g[on_top & (np.hypot(P[:, 0] - cx, P[:, 1] - cy) < r)].copy()
    patch["x"] += x - cx
    patch["y"] += y - cy
    out = np.concatenate([g[~inside], patch])
    return out, {"dropped": int(inside.sum()), "copied": len(patch), "copied_from_m": [round(cx, 3), round(cy, 3)],
                 "cost": round(float(best[0]), 4), "gaussians": len(out)}


def main() -> int:
    from humanoid_sim.world.splat import read_ply_header

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ply", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--at", required=True, metavar="X,Y,Z", help="the middle of the object's foot, on the table top (m)")
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--height", type=float, required=True)
    ap.add_argument("--room", type=Path, required=True, help="phone_room.py's room.json")
    args = ap.parse_args()
    at = [float(v) for v in args.at.split(",")]
    room = json.loads(args.room.read_text())
    others = [(*t["middle_m"][:2], float(np.hypot(*t["size_m"][:2])) / 2) for t in room["things"] if t["on"] == "table"
              and np.hypot(t["middle_m"][0] - at[0], t["middle_m"][1] - at[1]) > args.radius + 0.03]
    count, dtype, start = read_ply_header(args.ply)
    g = np.fromfile(args.ply, dtype=dtype, count=count, offset=start)
    g, report = cut(g, at, args.radius, args.height, room["table"], others)
    header = args.ply.open("rb").read(start).replace(f"element vertex {count}".encode(), f"element vertex {len(g)}".encode())
    with args.out.open("wb") as f:
        f.write(header)
        g.tofile(f)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
