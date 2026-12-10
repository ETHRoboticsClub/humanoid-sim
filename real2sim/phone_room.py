"""Real2Sim A0 for a phone: the room around a table, from a phone video's camera poses (phone_sfm.py), in the frame and
the files the rest of the pipeline takes. No LiDAR and no board, so one known length sets the scale: the table's.

  1. Floor and table: the level planes most sparse points lie on, the floor below, the table top above it. Both are
     fitted on their own, so the angle between them says how straight the reconstruction is.
  2. Wall, when there is one: the upright plane most other points lie on.
  3. Table top: every pixel of the table's plane looked up in the frames gives a picture from straight above
     (top_view.jpg); its edges are the first step in brightness going outwards, a line per side.
  4. World: metres, from --table-length-mm; z up, the floor at z = 0, the origin on the floor under the table's middle,
     y along the table's long side and x away from the cameras. The table's other two sizes are then a check:
     --expect-mm compares them.

Writes OUT/: images/, frames.json and sparse.npz (as phone_sfm.py's), colmap/sparse/0/*.txt (for splat/), top_view.jpg
and room.json: the table, the wall, what stands on and around the table as convex pieces, and the checks.

    uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless \\
        python real2sim/phone_room.py SFM --out DATA --table-length-mm 1400 [--assumed] [--expect-mm 800,740]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

WORLD = "the room: z up from the floor, origin under the table's middle, y along it, x away from the cameras, metres"


def level_planes(P: np.ndarray, camera_height: float, off_wall: np.ndarray) -> tuple[float, float]:
    """Heights of the floor (the lowest strong peak of the points' heights) and the table top (the strongest peak between
    a quarter and nine tenths of the way up to the cameras, away from the wall)."""
    step = camera_height / 400
    bins = np.arange(P[:, 2].min() - step, camera_height, step)
    h, e = np.histogram(P[:, 2], bins)
    floor = e[np.flatnonzero(h > 0.2 * h.max())[0]] + step
    up = camera_height - floor
    q = P[off_wall & (P[:, 2] > floor + 0.25 * up) & (P[:, 2] < floor + 0.9 * up), 2]
    h, e = np.histogram(q, np.arange(floor + 0.25 * up, floor + 0.9 * up, step))
    return float(floor), float(e[np.argmax(h)] + step / 2)


def refine_plane(P: np.ndarray, z: float, tol: float) -> tuple[np.ndarray, float, int]:
    """Least squares over the points within tol of the level z, repeated: unit normal (up), offset, inliers."""
    n, d = np.array([0.0, 0.0, 1.0]), z
    for _ in range(10):
        q = P[np.abs(P @ n - d) < tol]
        c = q.mean(axis=0)
        n = np.linalg.svd(q - c, full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n
        d = float(c @ n)
    return n, d, len(q)


def upright_plane(P: np.ndarray, tol: float, iters: int = 4000, seed: int = 0):
    """RANSAC over upright planes: the horizontal unit normal (2), the offset and the inliers."""
    rng, best = np.random.default_rng(seed), None
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False), :2]
        v = b - a
        if np.linalg.norm(v) < 20 * tol:
            continue
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        inl = np.abs(P[:, :2] @ n - a @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    q = P[best, :2]
    n = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)[2][1]
    return n, float(q.mean(axis=0) @ n), best


class TopView:
    """The plane z = height looked up in the frames: the median colour of every cell of a grid in x and y."""

    def __init__(self, data: Path, frames: list, cam: dict, height: float, lo, hi, cells: int = 1400, every: int = 5):
        import cv2

        self.res = float(max(np.subtract(hi, lo))) / cells
        self.lo = np.asarray(lo, float)
        nx, ny = (int(v) for v in np.subtract(hi, lo) / self.res)
        x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        G = np.stack([self.lo[0] + x * self.res, self.lo[1] + y * self.res, np.full(x.shape, height)], -1).reshape(-1, 3)
        stack = []
        for f in frames[::every]:
            T = np.linalg.inv(np.array(f["T_world_camera"]))
            q = G @ T[:3, :3].T + T[:3, 3]
            z = np.where(q[:, 2] > 1e-6, q[:, 2], np.nan)
            u = (q[:, 0] / z * cam["fx"] + cam["cx"]).reshape(x.shape).astype(np.float32)
            v = (q[:, 1] / z * cam["fy"] + cam["cy"]).reshape(x.shape).astype(np.float32)
            ok = (u >= 0) & (u <= cam["width"] - 1) & (v >= 0) & (v <= cam["height"] - 1)
            s = cv2.remap(cv2.imread(str(data / f["file"])), np.where(ok, u, 0), np.where(ok, v, 0), cv2.INTER_LINEAR)
            stack.append(np.where(ok[..., None], s.astype(np.float32), np.nan))
        with np.errstate(all="ignore"):
            import warnings

            warnings.simplefilter("ignore", RuntimeWarning)
            self.image = np.nan_to_num(np.nanmedian(np.stack(stack), axis=0)).astype(np.uint8)  # [x, y, bgr]

    def xy(self, cells) -> np.ndarray:
        return self.lo + np.asarray(cells, float) * self.res


def table_corners(view: TopView, on_table: np.ndarray) -> np.ndarray:
    """The corners [4, 2] of a light table top, in order around it, from a view from above and points on it."""
    import cv2
    from scipy.ndimage import gaussian_filter1d, map_coordinates

    gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ij = np.round((on_table - view.lo) / view.res).astype(int)
    ij = ij[((ij >= 0) & (ij < gray.shape)).all(axis=1)]
    # The top's own brightness: what is brightest next to each point, as the points sit on dark tape and on things.
    typical = np.median(cv2.dilate(gray, np.ones((21, 21)))[ij[:, 0], ij[:, 1]])
    mask = cv2.morphologyEx((gray > 0.8 * typical).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9)))
    _, lab = cv2.connectedComponents(mask)
    votes = np.bincount(lab[ij[:, 0], ij[:, 1]])
    votes[0] = 0
    hull = cv2.convexHull(np.argwhere(lab == np.argmax(votes)).astype(np.float32)).reshape(-1, 2)
    rough = cv2.boxPoints(cv2.minAreaRect(hull))
    middle = rough.mean(axis=0)
    reach = 0.12 * min(np.linalg.norm(rough[1] - rough[0]), np.linalg.norm(rough[2] - rough[1]))
    lines = []
    for a, b in zip(rough, np.roll(rough, -1, axis=0)):
        along = (b - a) / np.linalg.norm(b - a)
        out = np.array([along[1], -along[0]])
        out = out if out @ ((a + b) / 2 - middle) > 0 else -out
        t = np.arange(-reach, 0.5 * reach, 0.5)
        found = []
        for s in np.linspace(0.06, 0.94, 120):
            p = a + s * (b - a)
            line = gaussian_filter1d(map_coordinates(gray, (p[:, None] + out[:, None] * t), order=1, mode="nearest"), 1.5)
            step = np.gradient(line, t)
            k = np.flatnonzero((step < -5.0) & (step <= np.roll(step, 1)) & (step <= np.roll(step, -1)))
            if len(k):  # the first step down going out: past it is the top's side, then its frame
                found.append(p + out * t[k[0]])
        found = np.array(found)
        # The line most of them agree on: things near an edge give wrong ones.
        best, rng = None, np.random.default_rng(0)
        for _ in range(500):
            p, q = found[rng.choice(len(found), 2, replace=False)]
            if np.linalg.norm(q - p) < 20:
                continue
            n = np.array([p[1] - q[1], q[0] - p[0]]) / np.linalg.norm(q - p)
            if abs(n @ out) < 0.99:
                continue
            inl = np.abs((found - p) @ n) < 1.5
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 12:
            raise SystemExit("an edge of the table top was not found: look at top_view.jpg")
        c = found[best].mean(axis=0)
        n = np.linalg.svd(found[best] - c, full_matrices=False)[2][1]
        lines.append((n, c @ n))
    corners = []
    for (n1, d1), (n2, d2) in zip(lines, lines[1:] + lines[:1]):
        corners.append(np.linalg.solve(np.stack([n1, n2]), [d1, d2]))
    return view.xy(corners)


def clusters(P: np.ndarray, cell: float, min_points: int) -> list[np.ndarray]:
    """Groups of points joined by 26-neighbouring cells, the largest first."""
    from scipy.ndimage import label

    if len(P) < min_points:
        return []
    ij = np.floor((P - P.min(axis=0)) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, bool)
    grid[tuple(ij.T)] = True
    lab = label(grid, np.ones((3, 3, 3)))[0][tuple(ij.T)]
    groups = [P[lab == k] for k in range(1, lab.max() + 1)]
    return sorted((g for g in groups if len(g) >= min_points), key=len, reverse=True)


def hull_points(P: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    return P[ConvexHull(P).vertices]


def things(P: np.ndarray, table: dict, wall: dict | None) -> list[dict]:
    """What stands on the table and around it, as convex pieces from the sparse points: groups of points above the table
    top, and, off the table, above the floor and in front of the wall."""
    hx, hy = table["half_xy_m"]
    d = P[:, :2] - table["center_xy_m"]
    over = (np.abs(d[:, 0]) < hx) & (np.abs(d[:, 1]) < hy)
    free = np.ones(len(P), bool) if wall is None else P[:, :2] @ wall["normal_xy"] < wall["offset_m"] - 0.04
    out = []
    for where, keep, cell in (("table", over & (P[:, 2] > table["top_m"] + 0.01) & free, 0.02),
                              ("floor", ~over & (P[:, 2] > 0.06) & free & (np.abs(P[:, :2]).max(axis=1) < 2.5), 0.06)):
        if where == "floor":  # not the table's own legs and frame
            keep &= ~((np.abs(d[:, 0]) < hx + 0.06) & (np.abs(d[:, 1]) < hy + 0.06) & (P[:, 2] < table["top_m"] + 0.02))
        for g in clusters(P[keep], cell, 40):
            lo, hi = np.percentile(g, 1, axis=0), np.percentile(g, 99, axis=0)
            g = g[((g >= lo) & (g <= hi)).all(axis=1)]
            base = table["top_m"] if where == "table" else 0.0
            foot = g.copy()
            foot[:, 2] = base
            out.append({"on": where, "points": len(g), "middle_m": g.mean(axis=0).round(3).tolist(),
                        "size_m": np.ptp(g, axis=0).round(3).tolist(), "top_m": round(float(g[:, 2].max()), 3),
                        "hull": hull_points(np.concatenate([g, foot])).round(4).tolist()})
    return out


def write_colmap(path: Path, cam: dict, frames: list, P: np.ndarray, rgb: np.ndarray) -> None:
    """A COLMAP text model with these poses and coloured points, without tracks (splat/colmap_bin.py reads it)."""
    from scipy.spatial.transform import Rotation

    path.mkdir(parents=True, exist_ok=True)
    (path / "cameras.txt").write_text(
        f"1 PINHOLE {cam['width']} {cam['height']} {cam['fx']} {cam['fy']} {cam['cx'] + 0.5} {cam['cy'] + 0.5}\n")
    lines = []
    for i, f in enumerate(frames, start=1):
        T = np.linalg.inv(np.array(f["T_world_camera"]))
        x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
        lines.append(f"{i} {w} {x} {y} {z} {T[0, 3]} {T[1, 3]} {T[2, 3]} 1 {Path(f['file']).name}\n\n")
    (path / "images.txt").write_text("".join(lines))
    (path / "points3D.txt").write_text("".join(
        f"{i} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} 0\n" for i, (p, c) in enumerate(zip(P, rgb), 1)))


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sfm", type=Path, help="phone_sfm.py poses' output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table-length-mm", type=float, required=True, help="the table top's long side")
    ap.add_argument("--assumed", action="store_true", help="that length is a guess, not a measurement (recorded)")
    ap.add_argument("--expect-mm", default=None, metavar="DEPTH,HEIGHT", help="the table's other sizes, to compare")
    ap.add_argument("--min-track", type=int, default=4, help="frames a sparse point must be seen in")
    args = ap.parse_args()

    fj = json.loads((args.sfm / "frames.json").read_text())
    cam, frames = fj["camera"], fj["frames"]
    sp = np.load(args.sfm / "sparse.npz")
    good = sp["track"] >= args.min_track
    P, rgb = sp["points"].astype(float)[good], sp["rgb"][good]
    C = np.array([np.array(f["T_world_camera"])[:3, 3] for f in frames])
    h = float(np.median(C[:, 2]))

    floor0, _ = level_planes(P, h, np.ones(len(P), bool))
    above = P[:, 2] > floor0 + 0.5 * (h - floor0)
    wn, wd, inl = upright_plane(P[above], 0.01 * h)
    has_wall = inl.mean() > 0.3
    if np.mean(C[:, :2] @ wn - wd) > 0:
        wn, wd = -wn, -wd
    off_wall = P[:, :2] @ wn < wd - 0.08 * h if has_wall else np.ones(len(P), bool)
    floor0, table0 = level_planes(P, h, off_wall)
    n_floor, d_floor, k_floor = refine_plane(P, floor0, 0.006 * h)
    n_table, d_table, k_table = refine_plane(P[off_wall], table0, 0.004 * h)

    # Level on the floor's plane; heights from it.
    x = np.cross([0.0, 1.0, 0.0], n_floor)
    L = np.stack([x / np.linalg.norm(x), np.cross(n_floor, x / np.linalg.norm(x)), n_floor])
    P = P @ L.T - [0, 0, d_floor]
    for f in frames:
        T = np.array(f["T_world_camera"])
        T[:3] = L @ T[:3]
        T[2, 3] -= d_floor
        f["T_world_camera"] = T
    C = np.array([f["T_world_camera"][:3, 3] for f in frames])
    tilt = float(np.degrees(np.arccos(np.clip(n_floor @ n_table, -1, 1))))
    q = P[np.abs(P[:, 2] - (d_table - d_floor)) < 0.004 * h]
    if has_wall:
        wn3 = L @ [*wn, 0.0]
        wn, wd = wn3[:2] / np.linalg.norm(wn3[:2]), wd / np.linalg.norm(wn3[:2])
        q = q[q[:, :2] @ wn < wd - 0.08 * h]
    top = float(np.median(q[:, 2]))

    middle = np.median(q[:, :2], axis=0)
    view = TopView(args.sfm, frames, cam, top, middle - 1.1 * h, middle + 1.1 * h)
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "top_view.jpg"), view.image)
    corners = table_corners(view, q[:, :2])
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    k = int(np.argmax(lengths[:2]))
    long, short = (lengths[k] + lengths[k + 2]) / 2, (lengths[1 - k] + lengths[(3 - k) % 4]) / 2
    s = args.table_length_mm / 1000 / long

    y = sides[k] / lengths[k] - sides[k + 2] / lengths[k + 2]
    y /= np.linalg.norm(y)
    ahead = np.array([y[1], -y[0]])  # x, with y to its left
    centre = corners.mean(axis=0)
    if np.mean((C[:, :2] - centre) @ ahead) > 0:
        ahead, y = -ahead, -y
    A = np.array([[*ahead, 0], [*y, 0], [0, 0, 1.0]])
    origin = np.array([*centre, 0.0])
    P = s * (P - origin) @ A.T
    for f in frames:
        T = f["T_world_camera"]
        T[:3, :3] = A @ T[:3, :3]
        T[:3, 3] = s * A @ (T[:3, 3] - origin)
        f["T_world_camera"] = T.tolist()
    table = {"center_xy_m": [0.0, 0.0], "half_xy_m": [round(s * short / 2, 4), round(s * long / 2, 4)], "yaw_rad": 0.0,
             "top_m": round(s * top, 4)}
    wall = None
    if has_wall:
        wall = {"normal_xy": (A[:2, :2] @ wn).round(5).tolist(), "offset_m": round(s * float(wd - centre @ wn), 4)}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(exist_ok=True)
    for f in frames:
        shutil.copyfile(args.sfm / f["file"], args.out / f["file"])
    drawn = view.image.copy()
    cells = np.round((corners - view.lo) / view.res).astype(np.int32)
    cv2.polylines(drawn, [cells[:, ::-1].reshape(-1, 1, 2)], True, (0, 0, 255), 1)
    cv2.imwrite(str(args.out / "top_view.jpg"), drawn)
    fj.update({"world": WORLD, "frames": frames, "object_point": [0.0, 0.0, table["top_m"]]})
    (args.out / "frames.json").write_text(json.dumps(fj, indent=1))
    np.savez_compressed(args.out / "sparse.npz", points=P.astype(np.float32), rgb=rgb, track=sp["track"][good])
    write_colmap(args.out / "colmap" / "sparse" / "0", cam, frames, P, rgb)
    room = {"scale": {"source": f"the table's length {args.table_length_mm:g} mm, "
                                + ("assumed" if args.assumed else "measured")},
            "table": table, "wall": wall, "things": things(P, table, wall),
            "checks": {"table_mm": [round(1000 * s * v, 1) for v in (long, short, top)],
                       "sides_mm": (1000 * s * lengths).round(1).tolist(),
                       "table_against_floor_deg": round(tilt, 2), "floor_points": k_floor, "table_points": k_table,
                       "camera_height_m": [round(s * float(v), 2) for v in np.percentile(C[:, 2], [5, 50, 95])]}}
    if args.expect_mm:
        want = [float(v) for v in args.expect_mm.split(",")]
        room["checks"]["depth_height_error_mm"] = [round(1000 * s * a - b, 1) for a, b in zip((short, top), want)]
    (args.out / "room.json").write_text(json.dumps(room, indent=1))
    meta = json.loads((args.sfm / "meta.json").read_text())
    meta["scale"] = room["scale"]
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({**room, "things": [{k: v for k, v in t.items() if k != "hull"} for t in room["things"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
