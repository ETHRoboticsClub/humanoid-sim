"""Real2Sim B0, without the board: camera poses for a phone capture from the video itself (COLMAP), the table as z = 0,
and the scale from one known dimension of the object. For a proof of concept: the scale is only as good as that number,
so no fitted size checks it. phone_ingest.py with the printed board is the metric route.

  poses  DATA_IN is a dataset of phone_ingest.py --frames-only. COLMAP (SIFT, every pair matched, one SIMPLE_RADIAL
         camera) solves the cameras up to scale. The point the cameras look at (nearest to all optical axes) marks the
         object; the plane most sparse points around it lie on is the table: z = 0, z up towards the cameras, the origin
         under the object. The scale is set for now so that the cameras are 0.45 m from the object (median). Writes OUT in
         ingest.py's format (undistorted images under their old names, frames.json, meta.json) and sparse.npz (points, colours).
  scale  once OUT/objects/NAME/masks exist: the object's height from its visual hull and a box, a cylinder or a turned profile fitted to the
         masks (object_fit.py), then every pose scaled so that this height is --height-mm. Running it again with another
         height replaces the scale.

    uv run --no-project --python 3.12 --with pycolmap --with numpy --with opencv-python-headless \\
        python real2sim/phone_sfm.py poses DATA_IN --out DATA
    uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless --with trimesh \\
        python real2sim/phone_sfm.py scale DATA mug --height-mm 95 --shape turned [--assumed]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

START_DISTANCE_M = 0.45
WORLD = "the table's plane from COLMAP: z up, origin under the object, metres by one known dimension"


def look_at_point(centres: np.ndarray, axes: np.ndarray, iters: int = 10) -> np.ndarray:
    """The point nearest to all optical axes (least squares, reweighted against frames that look elsewhere)."""
    w = np.ones(len(centres))
    p = centres.mean(axis=0)
    for _ in range(iters):
        P = np.eye(3)[None] - axes[:, :, None] * axes[:, None, :]
        A = (w[:, None, None] * P).sum(axis=0)
        b = (w[:, None] * np.einsum("nij,nj->ni", P, centres)).sum(axis=0)
        p = np.linalg.solve(A, b)
        d = np.linalg.norm(np.einsum("nij,nj->ni", P, p - centres), axis=1)
        w = 1.0 / np.maximum(d, 0.1 * np.median(d) + 1e-9)
    return p


def level_up(right: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Up, for a phone held level: the direction the cameras' x axes are most perpendicular to, against their y axes."""
    u = np.linalg.svd(right, full_matrices=False)[2][2]
    return -u if np.mean(down @ u) > 0 else u


def fit_plane(points: np.ndarray, tol: float, up: np.ndarray, max_tilt_deg: float = 20.0, iters: int = 20000,
              seed: int = 0):
    """RANSAC over planes within max_tilt_deg of level, then least squares: unit normal n and offset d with n . p = d,
    and the inliers."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n = n / length
        if abs(n @ up) < np.cos(np.radians(max_tilt_deg)):
            continue
        inl = np.abs(points @ n - a @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise SystemExit("no level plane among the sparse points")
    for _ in range(5):
        q = points[best]
        c = q.mean(axis=0)
        n = np.linalg.svd(q - c, full_matrices=False)[2][2]
        best = np.abs(points @ n - c @ n) < tol
    return n, float(c @ n), best


def poses(args) -> int:
    import cv2
    import pycolmap

    t0 = time.time()
    fj = json.loads((args.data / "frames.json").read_text())
    by_name = {Path(f["file"]).name: f for f in fj["frames"]}
    W, H = fj["camera"]["width"], fj["camera"]["height"]
    pycolmap.set_random_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "db.db"
        ex = pycolmap.FeatureExtractionOptions()
        ex.sift.peak_threshold = args.peak_threshold
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_RADIAL"
        pycolmap.extract_features(db, args.data / "images", camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=reader, extraction_options=ex)
        pycolmap.match_exhaustive(db)
        maps = pycolmap.incremental_mapping(db, args.data / "images", Path(tmp) / "sparse")
        if not maps:
            raise SystemExit("COLMAP found no reconstruction")
        rec = max(maps.values(), key=lambda m: m.num_reg_images())
        sizes = sorted((m.num_reg_images() for m in maps.values()), reverse=True)
        cam = next(iter(rec.cameras.values()))
        f, cx, cy, k1 = (float(v) for v in cam.params)
        T = {}
        for im in rec.images.values():
            if not im.has_pose:
                continue
            M = np.eye(4)
            pose = im.cam_from_world
            M[:3] = (pose() if callable(pose) else pose).matrix()
            T[im.name] = np.linalg.inv(M)
        xyz = np.array([p.xyz for p in rec.points3D.values()])
        rgb = np.array([p.color for p in rec.points3D.values()], np.uint8)
        track = np.array([p.track.length() for p in rec.points3D.values()])
        reproj = float(rec.compute_mean_reprojection_error())

    names = sorted(T)
    C = np.array([T[n][:3, 3] for n in names])
    Z = np.array([T[n][:3, 2] for n in names])
    look = look_at_point(C, Z)
    unit = float(np.median(np.linalg.norm(C - look, axis=1)))
    near = (np.linalg.norm(xyz - look, axis=1) < args.plane_radius * unit) & (track >= 3)
    up = level_up(np.array([T[q][:3, 0] for q in names]), np.array([T[q][:3, 1] for q in names]))
    n, d, inl = fit_plane(xyz[near], args.plane_tol * unit, up)
    if np.mean(C @ n - d) < 0:
        n, d = -n, -d
    x = np.cross([0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0], n)
    x /= np.linalg.norm(x)
    s = START_DISTANCE_M / unit
    A = np.stack([x, np.cross(n, x), n])
    origin = look - (look @ n - d) * n

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    K = np.array([[f, 0, cx - 0.5], [0, f, cy - 0.5], [0, 0, 1.0]])  # COLMAP's pixel centres are at 0.5
    D = np.array([k1, 0, 0, 0, 0])
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0.0, (W, H))
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (W, H), cv2.CV_32FC1)
    frames = []
    for i, name in enumerate(names):
        img = cv2.remap(cv2.imread(str(args.data / "images" / name)), m1, m2, cv2.INTER_LINEAR)
        cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        M = np.eye(4)
        M[:3, :3] = A @ T[name][:3, :3]
        M[:3, 3] = s * A @ (T[name][:3, 3] - origin)
        src = by_name[name]
        frames.append({"file": f"images/{name}", "stamp_ns": src["stamp_ns"], "sharpness": src["sharpness"],
                       "T_world_camera": M.tolist(), "split": "test" if i % args.test_every == 0 else "train"})
    camera = {"model": "PINHOLE", "width": W, "height": H, "fx": float(newK[0, 0]), "fy": float(newK[1, 1]),
              "cx": float(newK[0, 2]), "cy": float(newK[1, 2]), "recorded_model": "SIMPLE_RADIAL (COLMAP)",
              "recorded_params": [f, cx, cy, k1], "frame_id": "phone"}
    look_w = s * A @ (look - origin)
    (out / "frames.json").write_text(json.dumps({"version": 1, "world": WORLD, "camera_axes": "opencv",
                                                 "object_point": look_w.tolist(), "camera": camera,
                                                 "frames": frames}, indent=1))
    P = s * (xyz - origin) @ A.T
    np.savez_compressed(out / "sparse.npz", points=P.astype(np.float32), rgb=rgb, track=track)
    cams = np.array([np.array(q["T_world_camera"])[:3, 3] for q in frames]) - [look_w[0], look_w[1], 0]
    az = np.degrees(np.arctan2(cams[:, 1], cams[:, 0])) % 360
    el = np.degrees(np.arctan2(cams[:, 2], np.linalg.norm(cams[:, :2], axis=1)))
    meta = {"inputs": {"frames": str(args.data.resolve())},
            "seed_box": {"center": [float(look_w[0]), float(look_w[1]), 0.15], "half": [0.2, 0.2, 0.15]},
            "scale": {"source": "guess: cameras 0.45 m from the object", "factor": 1.0},
            "colmap": {"version": pycolmap.__version__, "registered": len(names), "of": len(by_name),
                       "models": sizes, "points": len(xyz), "mean_reprojection_px": round(reproj, 3)},
            "table": {"points_near": int(near.sum()), "inliers": int(inl.sum()),
                      "tilt_from_level_deg": round(float(np.degrees(np.arccos(min(1.0, abs(n @ up))))), 2),
                      "rms_mm_at_this_scale": round(float(np.sqrt(np.mean((xyz[near][inl] @ n - d) ** 2))) * s * 1000, 2)},
            "views": {"azimuth_bins_30deg": int(len(np.unique((az // 30).astype(int)))), "of": 12,
                      "elevation_deg": [round(float(el.min()), 1), round(float(el.max()), 1)]},
            "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    return 0


def scale(args) -> int:
    import object_fit as fit

    path = args.data / "frames.json"
    fj = json.loads(path.read_text())
    meta = json.loads((args.data / "meta.json").read_text())
    K, size, frames, _ = fit.load_frames(args.data)
    train = [v for v in fit.load_views(args.data, args.name, frames, K, size, 960, args.min_mask_score)
             if v.split == "train"]
    hull = fit.carve(train, meta["seed_box"], 0.0, 0.002, args.keep_frac, 5)
    if args.shape == "turned":
        model, x, _, _ = fit.fit_turned(hull["surface"], 0.0, fit.spread(train, 24))
        height = model.height(x)
    else:
        model, x, _, _, _ = fit.fit_simple(hull["surface"], 0.0, args.shape, 0.12, fit.spread(train, 24), None)
        height = float(model.params(x)[0][2])
    k = args.height_mm / 1000.0 / height
    for f in fj["frames"]:
        M = np.array(f["T_world_camera"])
        M[:3, 3] *= k
        f["T_world_camera"] = M.tolist()
    fj["object_point"] = [k * v for v in fj["object_point"]]
    path.write_text(json.dumps(fj, indent=1))
    meta["seed_box"] = {q: [k * v for v in meta["seed_box"][q]] for q in ("center", "half")}
    meta["scale"] = {"source": f"{args.name}'s height {args.height_mm:g} mm, " + ("assumed" if args.assumed else "measured"),
                     "factor": meta["scale"]["factor"] * k,
                     "fitted_shape": getattr(model, "shape", "turned")}
    (args.data / "meta.json").write_text(json.dumps(meta, indent=1))
    sp = dict(np.load(args.data / "sparse.npz"))
    sp["points"] = (sp["points"] * k).astype(np.float32)
    np.savez_compressed(args.data / "sparse.npz", **sp)
    print(json.dumps({"height_before_m": round(height, 4), "scaled_by": round(k, 5), **meta["scale"]}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("poses")
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--peak-threshold", type=float, default=0.002, help="SIFT's (COLMAP's default 0.0067): lower for dim video")
    p.add_argument("--plane-radius", type=float, default=0.8, help="table points: within this many camera distances")
    p.add_argument("--plane-tol", type=float, default=0.006, help="the plane's inlier band, in camera distances")
    p.add_argument("--test-every", type=int, default=8)
    p = sub.add_parser("scale")
    p.add_argument("data", type=Path)
    p.add_argument("name")
    p.add_argument("--height-mm", type=float, required=True)
    p.add_argument("--assumed", action="store_true", help="the height is a guess, not a measurement (recorded)")
    p.add_argument("--shape", choices=("auto", "box", "cylinder", "turned"), default="auto",
                   help="the shape whose height is --height-mm; turned for a round object that is no cylinder")
    p.add_argument("--keep-frac", type=float, default=0.9)
    p.add_argument("--min-mask-score", type=float, default=0.0)
    args = ap.parse_args()
    return poses(args) if args.step == "poses" else scale(args)


if __name__ == "__main__":
    raise SystemExit(main())
