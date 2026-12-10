"""Real2Sim B1: a graspable object from the LiDAR returns around it, as a simple shape the sim can pick up.

The object is found from a seed box in the world frame (--box: a 3D box around it; on capture day the box comes from
lifting the object's image masks into the LiDAR map). Inside the box, the surface it rests on is the layer of
returns that covers most of the box (its height is the measured support height, e.g. a table's); the object is the
largest connected cluster (2 cm cells) of the returns above that surface by more than --clearance. The shape fitted
to those returns:

  box       the minimum-area rectangle of the returns in x, y (rotating calipers), from the support up to the
            98th percentile of z
  cylinder  a circle fitted to the returns in x, y (algebraic fit, refined on the inliers), same height
  auto      the cylinder when its radial residual is under --cylinder-tol of its radius, else the box

--clearance must clear the surface's own noise: a few millimetres on a table seen from close by, several centimetres
on a floor mapped from two passes that drifted apart. The LiDAR sees an object from the sides it walked past: a one-sided view makes the fitted footprint too small. The
report gives the directions the returns were seen from (their spread around the object) next to the fit.

Writes DATA/objects/NAME.json (the fit and its checks) and adds the object to DATA/objects/objects.json, a
world/objects.py objects file ({"free": [...]}), and its removal box (the fit grown by --grow) to
DATA/objects/removal.json, the boxes A cuts out of the room's collision (collision.py --drop) and its splat
(splat-usd --parts with a "drop" part).

    uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless \
        python real2sim/objects.py DATA can --box=CX,CY,CZ,HX,HY,HZ [--shape cylinder] [--mass 0.35]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def in_box(points: np.ndarray, center, half, yaw: float = 0.0) -> np.ndarray:
    d = points - np.asarray(center)
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)
    return (np.abs(local) <= np.asarray(half)).all(axis=1)


def support_height(points: np.ndarray, bottom: float, top: float) -> float | None:
    """The surface under the object: of the 5 mm layers of returns between the box's bottom and top, the one that
    covers most of the box in x, y (2 cm cells; an object's own top is smaller than what it stands on), refined as
    the median of the returns within 1 cm of it."""
    z = points[:, 2]
    best, best_cells = None, 0
    for lo in np.arange(bottom, top, 0.005):
        layer = points[(z >= lo) & (z < lo + 0.005)]
        if len(layer) < 30:
            continue
        cells = len(np.unique(np.floor(layer[:, :2] / 0.02).astype(np.int64), axis=0))
        if cells > best_cells:
            best, best_cells = lo + 0.0025, cells
    if best is None:
        return None
    return float(np.median(z[np.abs(z - best) < 0.01]))


def largest_cluster(points: np.ndarray, cell: float) -> np.ndarray:
    """The points in the largest 26-connected cluster of occupied cells of side ``cell`` (stray returns, a neighbour's edge)."""
    from scipy import ndimage

    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    ijk = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
    grid = np.zeros(ijk.max(axis=0) + 1, dtype=bool)
    grid[tuple(ijk.T)] = True
    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    lab = labels[tuple(ijk.T)]
    return lab == np.argmax(np.bincount(lab, minlength=n + 1)[1:]) + 1


def fit_circle(xy: np.ndarray, iters: int = 3) -> tuple[np.ndarray, float, float]:
    """Centre, radius and the RMS radial residual of a circle fitted to x, y points (Kasa's algebraic fit, refitted
    on the points within 2.5 sigma)."""
    keep = np.ones(len(xy), dtype=bool)
    for _ in range(iters):
        p = xy[keep]
        A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
        b = (p ** 2).sum(axis=1)
        (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
        r = math.sqrt(max(c + cx * cx + cy * cy, 1e-12))
        res = np.linalg.norm(xy - [cx, cy], axis=1) - r
        sigma = max(float(np.sqrt(np.mean(res[keep] ** 2))), 1e-4)
        keep = np.abs(res) < 2.5 * sigma
    return np.array([cx, cy]), r, float(np.sqrt(np.mean(res[keep] ** 2)))


def fit_rectangle(xy: np.ndarray) -> tuple[np.ndarray, tuple[float, float], float]:
    """Centre, side lengths and yaw of the minimum-area rectangle around x, y points (OpenCV's rotating calipers on
    the points in millimetres)."""
    import cv2

    (cx, cy), (w, h), ang = cv2.minAreaRect((xy * 1000.0).astype(np.float32))
    return np.array([cx, cy]) / 1000.0, (w / 1000.0, h / 1000.0), math.radians(ang)


def view_spread(points: np.ndarray, origins: np.ndarray, center: np.ndarray) -> dict:
    """From which directions (azimuth about the object, 30 deg bins) the returns were seen."""
    az = np.degrees(np.arctan2(origins[:, 1] - center[1], origins[:, 0] - center[0])) % 360
    bins = np.unique((az // 30).astype(int))
    return {"azimuth_bins_30deg": int(len(bins)), "of": 12}


def fit_object(points: np.ndarray, origins: np.ndarray, box: dict, shape: str, clearance: float,
               cylinder_tol: float) -> dict:
    sel = in_box(points, box["center"], box["half"], box.get("yaw", 0.0))
    pts, org = points[sel], origins[sel]
    bottom = box["center"][2] - box["half"][2]
    support = support_height(pts, bottom, box["center"][2] + box["half"][2])
    if support is None:
        raise SystemExit("no surface under the object inside the box: grow it downwards")
    above = pts[:, 2] > support + clearance
    obj, org = pts[above], org[above]
    keep = largest_cluster(obj, 0.02)
    obj, org = obj[keep], org[keep]
    # The surface again without the object's own footprint (its lowest returns sit in the surface's layer).
    layer = pts[np.abs(pts[:, 2] - support) < 0.01]
    foot = {tuple(c) for c in np.floor(obj[:, :2] / 0.02).astype(np.int64)}
    free = np.array([tuple(c) not in foot for c in np.floor(layer[:, :2] / 0.02).astype(np.int64)], dtype=bool)
    if free.sum() >= 30:
        support = float(np.median(layer[free, 2]))
    if len(obj) < 20:
        raise SystemExit(f"only {len(obj)} returns above the surface at {support:.3f} m")
    top = float(np.percentile(obj[:, 2], 98))
    height = top - support
    center_c, radius, rms = fit_circle(obj[:, :2])
    center_r, sides, yaw = fit_rectangle(obj[:, :2])
    if shape == "auto":
        shape = "cylinder" if rms < cylinder_tol * radius else "box"
    if shape == "cylinder":
        size = (radius, height)
        xy, yaw_out = center_c, 0.0
    else:
        size = (sides[0], sides[1], height)
        xy, yaw_out = center_r, yaw
    return {"shape": shape, "size_m": [round(float(v), 4) for v in size],
            "position_m": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(support + height / 2, 4)],
            "yaw_rad": round(float(yaw_out), 4), "support_height_m": round(support, 4), "returns": int(len(obj)),
            "circle": {"radius_m": round(radius, 4), "rms_m": round(rms, 4)},
            "rectangle": {"sides_m": [round(sides[0], 4), round(sides[1], 4)], "yaw_rad": round(yaw, 4)},
            "views": view_spread(obj, org, xy)}


def volume(shape: str, size) -> float:
    return math.pi * size[0] ** 2 * size[1] if shape == "cylinder" else size[0] * size[1] * size[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("name")
    ap.add_argument("--box", required=True, metavar="CX,CY,CZ,HX,HY,HZ[,YAW]",
                    help="a box around the object and a little of the surface under it (world frame, m, rad); write "
                         "--box=... when it starts with a minus")
    ap.add_argument("--shape", choices=("auto", "box", "cylinder"), default="auto")
    ap.add_argument("--clearance", type=float, default=0.01, help="returns this far above the surface are object (m)")
    ap.add_argument("--cylinder-tol", type=float, default=0.15)
    ap.add_argument("--mass", type=float, default=None, help="measured mass (kg); else --density times the volume")
    ap.add_argument("--density", type=float, default=300.0, help="a guess when the mass is not measured (kg/m^3)")
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--grow", type=float, default=0.03, help="the removal box's margin around the fit (m)")
    args = ap.parse_args()

    v = [float(x) for x in args.box.split(",")]
    box = {"center": v[:3], "half": v[3:6], "yaw": v[6] if len(v) > 6 else 0.0}
    sw = np.load(args.data / "lidar" / "sweeps.npz")
    points, offsets, origin = sw["points"], sw["offsets"], sw["origin"]
    near = in_box(points, box["center"], np.asarray(box["half"]) + 0.5, box["yaw"])
    idx = np.flatnonzero(near)
    sweep = np.searchsorted(offsets, idx, side="right") - 1
    fit = fit_object(points[idx].astype(np.float64), origin[sweep].astype(np.float64), box, args.shape,
                     args.clearance, args.cylinder_tol)
    mass = args.mass if args.mass is not None else args.density * volume(fit["shape"], fit["size_m"])
    free = {"name": args.name, "shape": fit["shape"], "size_m": fit["size_m"], "mass_kg": round(mass, 4),
            "friction": args.friction, "position_m": fit["position_m"], "yaw_rad": fit["yaw_rad"]}
    out = args.data / "objects"
    out.mkdir(parents=True, exist_ok=True)
    report = {"object": free, "mass_source": "measured" if args.mass is not None else f"density {args.density}",
              "seed_box": box, "fit": fit}
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=1))
    objs_path = out / "objects.json"
    objs = json.loads(objs_path.read_text()) if objs_path.exists() else {"free": []}
    objs["free"] = [o for o in objs.get("free", []) if o["name"] != args.name] + [free]
    objs_path.write_text(json.dumps(objs, indent=1))
    if fit["shape"] == "cylinder":
        half = [fit["size_m"][0] + args.grow] * 2 + [fit["size_m"][1] / 2 + args.grow]
    else:
        half = [fit["size_m"][0] / 2 + args.grow, fit["size_m"][1] / 2 + args.grow, fit["size_m"][2] / 2 + args.grow]
    rem_path = out / "removal.json"
    rem = json.loads(rem_path.read_text()) if rem_path.exists() else {}
    rem[args.name] = [{"center": fit["position_m"], "half": [round(h, 4) for h in half], "yaw": fit["yaw_rad"]}]
    rem_path.write_text(json.dumps(rem, indent=1))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
