"""Real2Sim A3, step 1: ingest.py's COLMAP text model as the binary model gsplat's trainer reads, in a scene folder.

gsplat's examples read COLMAP through rmbrualla/pycolmap, whose text readers fail under Python 3: they build arrays
from ``map`` objects, and they stop at the first empty line, which every image without 2D points has. Its binary
readers work. This writes COLMAP's binary layout (cameras.bin, images.bin, points3D.bin; little-endian, counts as
uint64, the points without tracks) from the text model and links the images, so that SCENE is what
``simple_trainer.py --data-dir`` wants (SCENE/images, SCENE/sparse/0). The poses are kept as they are (metres, the
floor at z = 0), or turned by --camera-rotation-deg about the camera's own axes, as check_alignment.py's search
applies its rotation (T_world_camera @ R, R from extrinsic x-y-z angles), to train on the alternative alignment.

When DATA/frames.json is there, the held-out split is checked against gsplat's: gsplat sorts the images by name and
holds out every --test-every-th (index % N == 0); ingest.py marks every 8th frame "test".

--points-ply starts the splat from other points than the text model's, such as thin_map.py's whole-room copy of the
LiDAR map (the text model holds the most often hit voxels, mostly floor). --depth-tracks gives every image the points
it sees as COLMAP tracks, so that gsplat's --depth-loss (which projects each image's track points and compares their
depth with the rendered depth, in disparity) is supervised by the LiDAR: a point is seen when it is in front of the
camera within --max-depth-m, inside the image, and no more than 10 % + 10 cm behind the nearest point in its 16 px
cell (an occlusion test, the map being surfaces); one point, the nearest, is kept per 8 px cell.

    python3 real2sim/splat/colmap_bin.py DATA SCENE [--camera-rotation-deg -2.65 0 0] [--points-ply MAP.ply] \
        [--depth-tracks]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path

import numpy as np

# COLMAP's camera model ids (src/colmap/sensor/models.h) and parameter counts.
MODELS = {"SIMPLE_PINHOLE": (0, 3), "PINHOLE": (1, 4), "SIMPLE_RADIAL": (2, 4), "RADIAL": (3, 5), "OPENCV": (4, 8),
          "OPENCV_FISHEYE": (5, 8)}
POINT = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")])
POINT2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<u8")])
TRACK = np.dtype([("image", "<u4"), ("point2d", "<u4")])


def euler_xyz(rpy_deg) -> np.ndarray:
    """scipy's Rotation.from_euler("xyz", rpy, degrees=True): extrinsic x, then y, then z (Rz @ Ry @ Rx)."""
    a, b, c = (math.radians(float(v)) for v in rpy_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z), w >= 0."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().split("\n") if not line.startswith("#")]


def read_cameras(path: Path) -> list[tuple[int, str, int, int, list[float]]]:
    cams = []
    for line in _lines(path):
        if line.strip():
            d = line.split()
            cams.append((int(d[0]), d[1], int(d[2]), int(d[3]), [float(v) for v in d[4:]]))
    return cams


def read_images(path: Path) -> list[tuple[int, np.ndarray, np.ndarray, int, str]]:
    """(image id, qvec wxyz, tvec, camera id, name): world -> camera. Each image is a header line and a 2D-point line,
    which may be empty; the 2D points are dropped (gsplat uses them only for depth supervision)."""
    lines, images, i = _lines(path), [], 0
    while i < len(lines):
        d = lines[i].split()
        if not d:  # a trailing empty line
            i += 1
            continue
        if len(d) < 10:
            raise ValueError(f"{path}: not an image line: {lines[i]!r}")
        images.append((int(d[0]), np.array([float(v) for v in d[1:5]]), np.array([float(v) for v in d[5:8]]),
                       int(d[8]), " ".join(d[9:])))
        i += 2
    return images


def read_points(path: Path) -> np.ndarray:
    rows = [line.split() for line in _lines(path) if line.strip()]
    pts = np.zeros(len(rows), dtype=POINT)
    pts["id"] = [int(r[0]) for r in rows]
    pts["xyz"] = np.array([r[1:4] for r in rows], dtype=np.float64)
    pts["rgb"] = np.array([r[4:7] for r in rows], dtype=np.uint8)
    pts["error"] = [float(r[7]) for r in rows]
    if any(len(r) > 8 for r in rows):
        raise ValueError(f"{path}: points with tracks are not supported here (ingest.py writes none)")
    return pts


def read_points_ply(path: Path) -> np.ndarray:
    """A binary PLY's vertices (x, y, z and, if there, red, green, blue) as points3D records without tracks."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint": "<u4", "int": "<i4", "ushort": "<u2"}
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        lines = header.decode().splitlines()
        n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
        dtype = np.dtype([(x.split()[2], types[x.split()[1]]) for x in lines if x.startswith("property")])
        v = np.frombuffer(f.read(dtype.itemsize * n), dtype=dtype, count=n)
    pts = np.zeros(n, dtype=POINT)
    pts["id"] = np.arange(1, n + 1)
    pts["xyz"] = np.stack([v["x"], v["y"], v["z"]], axis=1)
    if "red" in dtype.names:
        pts["rgb"] = np.stack([v["red"], v["green"], v["blue"]], axis=1)
    else:
        pts["rgb"] = 128
    return pts


def visible(xyz: np.ndarray, R: np.ndarray, t: np.ndarray, cam, max_depth: float, occlusion_px: int = 16,
            keep_px: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point indices, u, v) of the points one camera (world -> camera R, t; PINHOLE) sees; see the module doc."""
    _, _, w, h, (fx, fy, cx, cy) = cam
    pc = xyz @ R.T + t
    z = pc[:, 2]
    idx = np.nonzero((z > 0.2) & (z < max_depth))[0]
    pc, z = pc[idx], z[idx]
    u, v = fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, z = idx[inside], u[inside], v[inside], z[inside]
    cols = w // occlusion_px + 1
    cell = (v // occlusion_px).astype(np.int64) * cols + (u // occlusion_px).astype(np.int64)
    nearest = np.full(cols * (h // occlusion_px + 1), np.inf)
    np.minimum.at(nearest, cell, z)
    front = z <= nearest[cell] * 1.1 + 0.1
    idx, u, v, z = idx[front], u[front], v[front], z[front]
    cols = w // keep_px + 1
    cell = (v // keep_px).astype(np.int64) * cols + (u // keep_px).astype(np.int64)
    order = np.lexsort((z, cell))
    first = order[np.r_[True, cell[order][1:] != cell[order][:-1]]]
    return idx[first], u[first], v[first]


def write_binary(out: Path, cams, images, points: np.ndarray, points2d: dict | None = None) -> None:
    """COLMAP's binary model; ``points2d`` (image id -> POINT2D records) adds the observations and, in points3D, the
    tracks that point back to them."""
    out.mkdir(parents=True, exist_ok=True)
    points2d = points2d or {}
    with open(out / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cam_id, model, w, h, params in cams:
            model_id, n = MODELS[model]
            if len(params) != n:
                raise ValueError(f"camera {cam_id}: {model} takes {n} parameters, got {len(params)}")
            f.write(struct.pack("<IiQQ", cam_id, model_id, w, h) + struct.pack(f"<{n}d", *params))
    with open(out / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for image_id, q, t, cam_id, name in images:
            obs = points2d.get(image_id, np.zeros(0, dtype=POINT2D))
            f.write(struct.pack("<I4d3dI", image_id, *q, *t, cam_id) + name.encode() + b"\0"
                    + struct.pack("<Q", len(obs)) + obs.tobytes())
    if not points2d:
        with open(out / "points3D.bin", "wb") as f:
            f.write(struct.pack("<Q", len(points)))
            f.write(points.tobytes())  # no tracks: each record ends with a zero track length
        return
    row = {int(pid): i for i, pid in enumerate(points["id"])}
    owner, track = [], []
    for image_id, obs in points2d.items():
        owner.append(np.array([row[int(p)] for p in obs["id"]], dtype=np.int64))
        tr = np.zeros(len(obs), dtype=TRACK)
        tr["image"], tr["point2d"] = image_id, np.arange(len(obs))
        track.append(tr)
    owner, track = np.concatenate(owner), np.concatenate(track)
    order = np.argsort(owner, kind="stable")
    owner, track = owner[order], track[order]
    lengths = np.bincount(owner, minlength=len(points))
    starts = np.r_[0, np.cumsum(lengths)]
    records = points.copy()
    records["track"] = lengths
    with open(out / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i in range(len(points)):
            f.write(records[i : i + 1].tobytes())
            f.write(track[starts[i] : starts[i + 1]].tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path, help="ingest.py's output: images/ and colmap/sparse/0/*.txt")
    ap.add_argument("scene", type=Path, help="the folder to write: images (a link) and sparse/0/*.bin")
    ap.add_argument("--camera-rotation-deg", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("R", "P", "Y"),
                    help="turn every camera about its own axes (check_alignment.py's rotation_rpy_deg)")
    ap.add_argument("--max-points", type=int, default=None, help="keep the first N points (ingest.py writes the "
                    "most often hit voxels first)")
    ap.add_argument("--points-ply", type=Path, default=None, help="take the initial points from this binary PLY "
                    "(x, y, z, red, green, blue; thin_map.py's) instead of the text model's points3D")
    ap.add_argument("--depth-tracks", action="store_true", help="give every image the points it sees as tracks, "
                    "for gsplat's --depth-loss")
    ap.add_argument("--max-depth-m", type=float, default=15.0, help="--depth-tracks: farthest point used")
    ap.add_argument("--test-every", type=int, default=8)
    args = ap.parse_args()

    src = args.data / "colmap" / "sparse" / "0"
    cams, images = read_cameras(src / "cameras.txt"), read_images(src / "images.txt")
    points = read_points(src / "points3D.txt") if args.points_ply is None else read_points_ply(args.points_ply)
    if args.max_points is not None:
        points = points[: args.max_points]
    R = euler_xyz(args.camera_rotation_deg)
    turned, centers = [], []
    for image_id, q, t, cam_id, name in images:
        R_cw = quat_to_matrix(q)
        centers.append(-R_cw.T @ t)
        if np.any(np.asarray(args.camera_rotation_deg) != 0):
            # T_world_camera' = T_world_camera @ [R 0; 0 1]: the center stays, the camera turns about its own axes.
            R_cw, t = R.T @ R_cw, R.T @ t
            q = matrix_to_quat(R_cw)
        turned.append((image_id, q, t, cam_id, name))
    points2d, seen = {}, []
    if args.depth_tracks:
        cam = {c[0]: c for c in cams}
        if any(c[1] != "PINHOLE" for c in cams):
            raise SystemExit("--depth-tracks: PINHOLE cameras only")
        for image_id, q, t, cam_id, name in turned:
            idx, u, v = visible(points["xyz"], quat_to_matrix(q), np.asarray(t), cam[cam_id], args.max_depth_m)
            if len(idx) == 0:
                raise SystemExit(f"{name} sees no point: gsplat's depth loss needs at least one")
            obs = np.zeros(len(idx), dtype=POINT2D)
            obs["x"], obs["y"], obs["id"] = u, v, points["id"][idx]
            points2d[image_id] = obs
            seen.append(len(idx))
    write_binary(args.scene / "sparse" / "0", cams, turned, points, points2d)
    link = args.scene / "images"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink((args.data / "images").resolve(), link)

    names = sorted(name for *_, name in images)
    held_out = [n for i, n in enumerate(names) if i % args.test_every == 0]
    report = {"images": len(images), "points": len(points),
              "points_from": str(args.points_ply or src / "points3D.txt"), "held_out": len(held_out),
              "camera_rotation_deg": list(args.camera_rotation_deg)}
    frames_json = args.data / "frames.json"
    if frames_json.exists():
        frames = json.loads(frames_json.read_text())["frames"]
        theirs = sorted(Path(f["file"]).name for f in frames if f.get("split") == "test")
        if theirs != held_out:
            raise SystemExit(f"held-out frames differ: frames.json has {len(theirs)}, gsplat would hold out "
                             f"{len(held_out)} (--test-every {args.test_every})")
        report["held_out_matches_frames_json"] = True
    if seen:
        report["depth_points_per_image_min_p50_max"] = [int(min(seen)), int(np.median(seen)), int(max(seen))]
    c = np.array(centers)
    report["scene_scale_m"] = float(np.linalg.norm(c - c.mean(axis=0), axis=1).max())  # gsplat's, before its x1.1
    report["camera_centers_min_m"] = c.min(axis=0).round(3).tolist()
    report["camera_centers_max_m"] = c.max(axis=0).round(3).tolist()
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
