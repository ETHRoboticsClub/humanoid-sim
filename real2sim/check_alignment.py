"""Real2Sim step 2: does the LiDAR line up with the camera? Overlays and an edge score, and a small search over the
camera's rotation and time offset that improves the score.

For each checked frame, the LiDAR map around the camera (lidar/map.ply, within --radius) is projected through the
frame's pose into a depth image (nearest return per pixel). Depth edges (jumps in log depth) are compared with the
image's own edges (Canny): the score is the mean distance, in pixels and truncated at 25, from a depth-edge pixel to
the nearest image edge (the median over frames). Only the sweeps within --window of the frame are projected, so
odometry drift and most of what moved stay out. A camera that is off by a rotation or a time offset moves the depth edges off the image edges and the score
grows. --search refines a rotation (roll, pitch, yaw about the camera's axes) and a time offset by coordinate
descent on the score over the checked frames, and writes the result to OUT/alignment.json; ingest.py takes the time
offset (--camera-time-offset-s) and, with --camera-rotation-deg, the rotation.

    uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless \
        python real2sim/check_alignment.py DATA [--search] [--frames 24]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import read_trajectory  # noqa: E402


def read_ply_xyz(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        lines = head.decode().splitlines()
        n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
        types = {"float": "<f4", "uchar": "u1", "uint": "<u4", "double": "<f8", "int": "<i4"}
        props = [(x.split()[2], types[x.split()[1]]) for x in lines if x.startswith("property")]
        data = np.frombuffer(f.read(), dtype=np.dtype(props), count=n)
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def rot(rpy_deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    return T


class Checker:
    def __init__(self, data: Path, n_frames: int, radius: float, window_s: float, max_points: int = 400_000):
        import cv2

        self.data = data
        fr = json.loads((data / "frames.json").read_text())
        meta = json.loads((data / "meta.json").read_text())
        cam = fr["camera"]
        self.K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
        self.W, self.H = cam["width"], cam["height"]
        frames = fr["frames"]
        idx = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).round().astype(int)
        self.frames = [frames[i] for i in idx]
        tum = data / "lidar" / "trajectory.tum"
        if tum.exists():  # the LiDAR's poses as ingest.py used them, already in the world frame
            self.traj = read_trajectory(tum, "lidar", np.eye(4))
            self.T_align = np.eye(4)
        else:
            self.traj = read_trajectory(Path(meta["inputs"]["trajectory"]), meta["inputs"]["trajectory_frame"],
                                        np.array(meta["T_lidar_imu"]))
            self.T_align = np.array(meta["T_world_trajectory"])
        self.T_lidar_cam = np.array(meta["T_lidar_camera"])
        self.offset0_ns = int(meta["options"].get("camera_time_offset_s", 0.0) * 1e9)
        sw = np.load(data / "lidar" / "sweeps.npz")
        pts, off, st = sw["points"], sw["offsets"], sw["stamp_ns"]
        self.local = []
        self.edges = []
        rng = np.random.default_rng(0)
        for f in self.frames:
            # The sweeps around the frame's time only: no drift between them and the frame's pose, and less of what
            # moved.
            near = np.flatnonzero(np.abs(st - int(f["stamp_ns"])) <= int(window_s * 1e9))
            local = np.concatenate([pts[off[k]:off[k + 1]] for k in near]).astype(np.float64)
            c = np.array(f["T_world_camera"])[:3, 3]
            local = local[np.linalg.norm(local - c, axis=1) <= radius]
            if len(local) > max_points:
                local = local[rng.choice(len(local), max_points, replace=False)]
            self.local.append(local)
            gray = cv2.imread(str(data / f["file"]), cv2.IMREAD_GRAYSCALE)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 40, 120)
            self.edges.append(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3))

    def pose(self, f: dict, rpy_deg, dt_s: float) -> np.ndarray:
        t = int(np.clip(int(f["stamp_ns"]) + int(dt_s * 1e9), self.traj.t[0], self.traj.t[-1]))
        return self.T_align @ self.traj.at(t)[0] @ self.T_lidar_cam @ rot(rpy_deg)

    def depth(self, pts: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
        T_cw = np.linalg.inv(T_wc)
        p = pts @ T_cw[:3, :3].T + T_cw[:3, 3]
        p = p[(p[:, 2] > 0.3) & (p[:, 2] < 30.0)]
        uv = p @ self.K.T
        u = np.floor(uv[:, 0] / uv[:, 2]).astype(np.int64)
        v = np.floor(uv[:, 1] / uv[:, 2]).astype(np.int64)
        ok = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v, z = u[ok], v[ok], p[ok, 2]
        order = np.argsort(-z)  # far first, so the nearest return per pixel is written last
        d = np.full((self.H, self.W), np.inf)
        d[v[order], u[order]] = z[order]
        return d

    def depth_edges(self, d: np.ndarray) -> np.ndarray:
        """Pixels on the near side of a jump of more than 15 % in depth to a pixel two to the right or below."""
        ld = np.log(np.where(np.isfinite(d), d, np.nan))
        e = np.zeros(d.shape, dtype=bool)
        for dy, dx in ((0, 2), (2, 0)):
            a = ld[: d.shape[0] - dy, : d.shape[1] - dx]
            b = ld[dy:, dx:]
            jump = np.abs(a - b) > 0.15
            near_a = jump & (a < b)
            near_b = jump & (b < a)
            e[: d.shape[0] - dy, : d.shape[1] - dx] |= near_a
            e[dy:, dx:] |= near_b
        return e

    def score(self, rpy_deg=(0, 0, 0), dt_s: float = 0.0, keep: bool = False):
        per = []
        out = []
        for f, pts, dist in zip(self.frames, self.local, self.edges):
            d = self.depth(pts, self.pose(f, rpy_deg, dt_s))
            e = self.depth_edges(d)
            if e.sum() < 200:
                continue
            per.append(float(np.minimum(dist[e], 25.0).mean()))  # truncated: clutter beyond 25 px counts once
            if keep:
                out.append((f, d))
        return (float(np.median(per)) if per else float("inf")), per, out

    def overlays(self, rpy_deg, dt_s, out_dir: Path, tag: str) -> None:
        import cv2

        out_dir.mkdir(parents=True, exist_ok=True)
        _, per, kept = self.score(rpy_deg, dt_s, keep=True)
        for (f, d), s in zip(kept, per):
            img = cv2.imread(str(self.data / f["file"]))
            valid = np.isfinite(d)
            level = np.zeros(d.shape, np.uint8)
            level[valid] = np.clip((np.log(d[valid]) - np.log(0.5)) / (np.log(20) - np.log(0.5)) * 254 + 1, 1, 255)
            level = cv2.dilate(level, np.ones((3, 3), np.uint8))  # nearest wins only roughly; for viewing
            col = cv2.applyColorMap(level, cv2.COLORMAP_TURBO)
            m = level > 0
            img[m] = (0.25 * img[m] + 0.75 * col[m]).astype(np.uint8)
            cv2.putText(img, f"{Path(f['file']).stem} {tag} edge {s:.1f} px", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255), 2)
            cv2.imwrite(str(out_dir / f"{Path(f['file']).stem}_{tag}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--radius", type=float, default=12.0, help="points within this distance of the camera (m)")
    ap.add_argument("--window", type=float, default=1.0, help="sweeps within this many seconds of the frame (s)")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default DATA/alignment")
    args = ap.parse_args()
    out = args.out or args.data / "alignment"
    ck = Checker(args.data, args.frames, args.radius, args.window)
    s0, per0, _ = ck.score()
    print(f"nominal: edge distance {s0:.2f} px over {len(per0)} frames "
          f"(p25 {np.percentile(per0, 25):.2f}, p75 {np.percentile(per0, 75):.2f})", flush=True)
    for name, rpy, dt in (("roll+1", (1, 0, 0), 0), ("pitch+1", (0, 1, 0), 0), ("yaw+1", (0, 0, 1), 0),
                          ("dt+50ms", (0, 0, 0), 0.05)):
        print(f"  sensitivity {name}: {ck.score(rpy, dt)[0]:.2f} px", flush=True)
    result = {"nominal_px": s0, "frames": len(per0)}
    rpy, dt = np.zeros(3), 0.0
    if args.search:
        best = s0
        for step_deg, step_s in ((1.0, 0.04), (0.5, 0.02), (0.25, 0.01), (0.1, 0.005)):
            improved = True
            while improved:
                improved = False
                for k in range(4):
                    for sgn in (-1, 1):
                        r2, d2 = rpy.copy(), dt
                        if k < 3:
                            r2[k] += sgn * step_deg
                        else:
                            d2 += sgn * step_s
                        s = ck.score(r2, d2)[0]
                        if s < best - 1e-3:
                            best, rpy, dt, improved = s, r2, d2, True
            print(f"  step {step_deg} deg / {step_s * 1e3:.0f} ms: {best:.2f} px at rpy {rpy.round(2).tolist()} deg, "
                  f"dt {dt * 1e3:.0f} ms", flush=True)
        result.update({"refined_px": best, "rotation_rpy_deg": rpy.round(3).tolist(), "time_offset_s": round(dt, 4)})
    ck.overlays((0, 0, 0), 0.0, out, "nominal")
    if args.search:
        ck.overlays(rpy, dt, out, "refined")
    out.mkdir(parents=True, exist_ok=True)
    (out / "alignment.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
