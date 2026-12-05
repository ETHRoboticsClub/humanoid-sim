"""Real2Sim step 1: a G1 recording and its GLIM trajectory, as one dataset in metres in one frame.

The camera and the MID-360 are both on the G1's torso, so every camera pose is GLIM's LiDAR pose at the image's stamp
times one fixed transform (the recording's /tf_static, optionally turned by --camera-rotation-deg and shifted in time
by --camera-time-offset-s, as check_alignment.py --search measures them); the waist chain is not needed. Every LiDAR point is placed by
the trajectory at its own time within the sweep (deskewed). The world is GLIM's odom frame, turned and shifted so that
the floor, fitted to the accumulated map, is z = 0.

Inputs:
  BAG         rosbag2 (sqlite3 or mcap; per-message zstd is fine) with /tf_static, the MID-360 points (fields x, y, z,
              intensity, t: seconds after the header stamp) and the camera's image_raw + camera_info
  TRAJECTORY  GLIM's odom.csv (stamp,x,y,z,qx,qy,qz,qw,...: the MID-360 IMU frame in GLIM's odom frame, one row per
              sweep), a TUM file (--trajectory-frame names the frame it tracks: imu, lidar, or a frame of the
              recording's /tf such as nav_base), or bag:TOPIC for the robot's own live GLIM odometry recorded in
              the bag (nav_msgs/Odometry, e.g. bag:/slam/odometry; its child frame is the tracked frame)

Writes OUT/:
  frames.json            the pinhole camera after undistortion and every kept frame: image, stamp, T_world_camera
                         (OpenCV axes: x right, y down, z forward), split (every 8th frame is "test", held out)
  transforms.json        the same for nerfstudio-style trainers (OpenGL camera axes), with ply_file_path
  colmap/sparse/0/*.txt  the same as a COLMAP text model (known poses; points3D from the LiDAR map), for gsplat
  images/NNNNNN.jpg      the undistorted frames (a grey camera is written as three equal channels)
  lidar/sweeps.npz       deskewed sweeps in the world frame: points [P, 3] float32, intensity [P] float16,
                         offsets [S + 1], stamp_ns [S], origin [S, 3] (the sensor at mid-sweep)
  lidar/map.ply          every sweep on a 3 cm grid (centroid per voxel, mean intensity as grey, hit count)
  lidar/trajectory.tum   the LiDAR's poses as used, in the world frame
  meta.json              inputs and their digests, the transforms used, the floor fit, counts

    uv run --no-project --python 3.12 --with 'rosbags>=0.11,<0.12' --with numpy --with scipy \
        --with opencv-python-headless --with zstandard python real2sim/ingest.py BAG odom.csv --out DATA
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CAMERA_TOPIC = "/sensors/camera0_left/image_raw"
INFO_TOPIC = "/sensors/camera0_left/camera_info"
POINTS_TOPIC = "/sensors/mid360/points"
LIDAR_FRAME = "mid360_link"
IMU_FRAME = "mid360_imu_frame"
CAMERA_FRAME = "camera0_left_optical_frame"
OPENGL_FROM_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matrix(p, q) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q).as_matrix()
    T[:3, 3] = p
    return T


class Trajectory:
    """Poses of one frame at stamps, interpolated (slerp, linear), refused across gaps longer than ``max_gap_s``."""

    def __init__(self, stamp_ns: np.ndarray, T: np.ndarray, max_gap_s: float = 0.3):
        from scipy.spatial.transform import Rotation, Slerp

        order = np.argsort(stamp_ns)
        self.t = stamp_ns[order].astype(np.int64)
        self.T = T[order]
        self.slerp = Slerp(self.t * 1e-9, Rotation.from_matrix(self.T[:, :3, :3]))
        self.max_gap_ns = int(max_gap_s * 1e9)

    def covers(self, t_ns) -> np.ndarray:
        t_ns = np.atleast_1d(np.asarray(t_ns, dtype=np.int64))
        i = np.clip(np.searchsorted(self.t, t_ns), 1, len(self.t) - 1)
        inside = (t_ns >= self.t[0]) & (t_ns <= self.t[-1])
        return inside & (self.t[i] - self.t[i - 1] <= self.max_gap_ns)

    def at(self, t_ns) -> np.ndarray:
        t_ns = np.atleast_1d(np.asarray(t_ns, dtype=np.int64))
        out = np.tile(np.eye(4), (len(t_ns), 1, 1))
        out[:, :3, :3] = self.slerp(t_ns * 1e-9).as_matrix()
        for k in range(3):
            out[:, k, 3] = np.interp(t_ns, self.t, self.T[:, k, 3])
        return out


def read_trajectory(path: Path, frame: str, T_lidar_imu: np.ndarray, tf: TfTree | None = None,
                    rows: np.ndarray | None = None) -> Trajectory:
    """The LiDAR's poses from GLIM's odom.csv (IMU frame), or from a TUM file (or ``rows``: stamp, x, y, z, qx, qy, qz,
    qw) of the IMU frame, the LiDAR frame or any frame of the recording's /tf tree (``tf``): a base frame's poses become
    the LiDAR's through the transforms at each pose's stamp (the G1's waist joints move between them)."""
    if rows is None and path.suffix == ".csv":
        o = np.genfromtxt(path, delimiter=",", names=True)
        rows = np.stack([o["stamp"], o["x"], o["y"], o["z"], o["qx"], o["qy"], o["qz"], o["qw"]], axis=1)
        frame = "imu"
    elif rows is None:
        rows = np.loadtxt(path, comments="#")[:, :8]
    t = np.round(rows[:, 0] * 1e9).astype(np.int64)
    T = np.array([matrix(r[1:4], r[4:8]) for r in rows])
    if frame == "imu":
        T = T @ np.linalg.inv(T_lidar_imu)
    elif frame != "lidar":
        if tf is None:
            raise SystemExit(f"a trajectory of {frame} needs the recording's /tf")
        T = T @ tf.at(frame, LIDAR_FRAME, t)
    return Trajectory(t, T)


class TfTree:
    """/tf_static and /tf of a recording: any frame's transform to another at given times, each moving edge
    interpolated (slerp, linear) and held at its first or last sample outside its span."""

    def __init__(self, static: dict, dynamic: dict):
        self.static = static
        self.dynamic = {}
        for edge, samples in dynamic.items():
            samples.sort(key=lambda s: s[0])
            t = np.array([s[0] for s in samples], dtype=np.int64)
            keep = np.r_[True, t[1:] != t[:-1]]
            self.dynamic[edge] = Trajectory(t[keep], np.array([s[1] for s in samples])[keep], max_gap_s=1e9)

    def path(self, parent: str, child: str) -> list[tuple[tuple[str, str], bool]]:
        """The edges from parent to child, each with whether it is walked backwards."""
        edges: dict[str, list] = {}
        for a, b in list(self.static) + list(self.dynamic):
            edges.setdefault(a, []).append((b, (a, b), False))
            edges.setdefault(b, []).append((a, (a, b), True))
        todo, prev = [parent], {parent: None}
        while todo:
            frame = todo.pop(0)
            if frame == child:
                out = []
                while prev[frame] is not None:
                    frame, edge, back = prev[frame]
                    out.append((edge, back))
                return out[::-1]
            for nxt, edge, back in edges.get(frame, []):
                if nxt not in prev:
                    prev[nxt] = (frame, edge, back)
                    todo.append(nxt)
        raise SystemExit(f"/tf has no path from {parent} to {child}")

    def at(self, parent: str, child: str, t_ns: np.ndarray) -> np.ndarray:
        t_ns = np.atleast_1d(np.asarray(t_ns, dtype=np.int64))
        out = np.tile(np.eye(4), (len(t_ns), 1, 1))
        for edge, back in self.path(parent, child):
            if edge in self.static:
                T = np.broadcast_to(self.static[edge], (len(t_ns), 4, 4))
            else:
                tr = self.dynamic[edge]
                T = tr.at(np.clip(t_ns, tr.t[0], tr.t[-1]))
            out = out @ (np.linalg.inv(T) if back else T)
        return out


def chain(static: dict, parent: str, child: str) -> np.ndarray:
    """parent -> child through /tf_static (breadth-first over both directions)."""
    edges: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (a, b), T in static.items():
        edges.setdefault(a, []).append((b, T))
        edges.setdefault(b, []).append((a, np.linalg.inv(T)))
    todo, seen = [(parent, np.eye(4))], {parent}
    while todo:
        frame, T = todo.pop(0)
        if frame == child:
            return T
        for nxt, E in edges.get(frame, []):
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt, T @ E))
    raise SystemExit(f"/tf_static has no path from {parent} to {child}")


def stamp_ns(header) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def cloud_fields(msg) -> dict[str, np.ndarray]:
    types = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32,
             8: np.float64}
    data = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
    out = {}
    for f in msg.fields:
        dt = np.dtype(types[f.datatype])
        out[f.name] = data[:, f.offset:f.offset + dt.itemsize].copy().view(dt).ravel()
    return out


def deskew(fields: dict, t0_ns: int, traj: Trajectory, bins: int = 11):
    """Sweep points in the world frame, each placed by the trajectory at its own time (``bins`` poses across the
    sweep, the nearest one per point), and the sensor's position at mid-sweep. None when the trajectory misses the
    sweep."""
    t_pt = t0_ns + np.round(fields["t"].astype(np.float64) * 1e9).astype(np.int64)
    edges = np.linspace(t_pt.min(), t_pt.max(), bins).astype(np.int64)
    if not traj.covers(edges).all():
        return None
    poses = traj.at(edges)
    span = max(1, int(edges[-1] - edges[0]))
    k = np.clip(np.round((t_pt - edges[0]) / span * (bins - 1)).astype(int), 0, bins - 1)
    p = np.stack([fields["x"], fields["y"], fields["z"]], axis=1).astype(np.float64)
    world = np.einsum("nij,nj->ni", poses[k, :3, :3], p) + poses[k, :3, 3]
    return world, poses[bins // 2, :3, 3]


def fit_floor(points: np.ndarray, cell_m: float = 1.0, rng=None) -> tuple[np.ndarray, dict]:
    """The transform that puts the floor plane at z = 0 with its normal along +z: RANSAC on the lowest returns of each
    ``cell_m`` cell (mean of those at or under the cell's 5th percentile of z), then a fit to every return near that
    plane. Also the spread of those returns about the plane."""
    from scipy.spatial.transform import Rotation

    rng = rng or np.random.default_rng(0)
    points = np.asarray(points, dtype=np.float64)
    ij = np.floor(points[:, :2] / cell_m).astype(np.int64)
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    order = np.argsort(key)
    key, pts = key[order], points[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    lows = []
    for a, b in zip(starts, np.r_[starts[1:], len(key)]):
        if b - a >= 30:
            z = pts[a:b, 2]
            lows.append(pts[a:b][z <= np.percentile(z, 5)].mean(axis=0))
    lows = np.array(lows)
    best, best_n = None, -1
    for _ in range(2000):
        a, b, c = lows[rng.choice(len(lows), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < np.cos(np.radians(15)):
            continue
        inl = np.abs((lows - a) @ n) < 0.05
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    sel = lows[best]
    centroid = sel.mean(axis=0)
    _, _, vt = np.linalg.svd(sel - centroid, full_matrices=False)
    n = vt[2] * np.sign(vt[2][2])
    # The cells' lowest returns sit under the floor by about the range noise: refit on every return within 8 cm of
    # that plane, so the floor's middle, not its lowest returns, ends at z = 0.
    near = points[np.abs((points - centroid) @ n) < 0.08]
    if len(near) > 200_000:
        near = near[rng.choice(len(near), 200_000, replace=False)]
    centroid = np.median(near, axis=0)
    _, _, vt = np.linalg.svd(near - near.mean(axis=0), full_matrices=False)
    n = vt[2] * np.sign(vt[2][2])
    centroid = centroid - ((centroid - np.median(near, axis=0)) @ n) * n
    sel = near
    axis = np.cross(n, [0.0, 0.0, 1.0])
    angle = float(np.arccos(np.clip(n[2], -1.0, 1.0)))
    Rm = np.eye(3) if angle < 1e-9 else Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = -Rm @ centroid
    resid = (sel - centroid) @ n
    return T, {"cells": int(len(lows)), "inlier_cells": best_n, "tilt_deg": round(np.degrees(angle), 3),
               "residual_p50_m": round(float(np.percentile(np.abs(resid), 50)), 4),
               "residual_p95_m": round(float(np.percentile(np.abs(resid), 95)), 4)}


def voxel_centroids(points: np.ndarray, values: np.ndarray, pitch: float, chunk: int = 4_000_000):
    """Centroid, mean value and hit count of the points in each ``pitch`` voxel (sorted by voxel key, so that tens of
    millions of float32 points fit in a laptop's memory)."""
    lo = points.min(axis=0).astype(np.float64)
    hi = points.max(axis=0).astype(np.float64)
    dims = (np.floor((hi - lo) / pitch) + 1).astype(np.int64)
    key = np.empty(len(points), np.int64)
    for a in range(0, len(points), chunk):
        ijk = np.floor((points[a:a + chunk].astype(np.float64) - lo) / pitch).astype(np.int64)
        key[a:a + chunk] = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    order = np.argsort(key)
    key = key[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    del key
    count = np.diff(np.r_[starts, len(points)])
    cen = np.empty((len(starts), 3))
    for k in range(3):
        cen[:, k] = np.add.reduceat(points[order, k].astype(np.float64), starts) / count
    val = np.add.reduceat(values[order].astype(np.float64), starts) / count
    return cen, val, count


def write_ply(path: Path, xyz: np.ndarray, gray: np.ndarray | None = None, count: np.ndarray | None = None) -> None:
    cols = [("x", "<f4", xyz[:, 0]), ("y", "<f4", xyz[:, 1]), ("z", "<f4", xyz[:, 2])]
    if gray is not None:
        g = np.clip(gray, 0, 255).astype(np.uint8)
        cols += [("red", "u1", g), ("green", "u1", g), ("blue", "u1", g)]
    if count is not None:
        cols += [("count", "<u4", count.astype(np.uint32))]
    arr = np.empty(len(xyz), dtype=[(n, t) for n, t, _ in cols])
    for n, _, v in cols:
        arr[n] = v
    types = {"<f4": "float", "u1": "uchar", "<u4": "uint"}
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
    head += [f"property {types[t]} {n}" for n, t, _ in cols] + ["end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(head).encode())
        f.write(arr.tobytes())


def undistorter(info, scale: float):
    """Maps from the recorded image to a pinhole image of the same size, and the pinhole K, for the plumb-bob and
    equidistant (fisheye) models."""
    import cv2

    K = np.array(info.k, dtype=np.float64).reshape(3, 3)
    D = np.array(info.d, dtype=np.float64)
    W, H = int(info.width), int(info.height)
    Kp = K.copy()
    Kp[0, 0] *= scale
    Kp[1, 1] *= scale
    Kp[0, 1] = 0.0
    if info.distortion_model == "equidistant":
        mx, my = cv2.fisheye.initUndistortRectifyMap(K, D[:4], np.eye(3), Kp, (W, H), cv2.CV_32FC1)
    else:
        mx, my = cv2.initUndistortRectifyMap(K, D, np.eye(3), Kp, (W, H), cv2.CV_32FC1)
    return mx, my, Kp, (W, H)


def to_gray_bgr(msg):
    import cv2

    raw = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ("mono8", "8UC1"):
        img = raw.reshape(msg.height, msg.step)[:, :msg.width]
        return img, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if msg.encoding in ("bgr8", "rgb8", "bgra8", "rgba8"):
        ch = 4 if msg.encoding.endswith("a8") else 3
        img = raw.reshape(msg.height, msg.step)[:, :msg.width * ch].reshape(msg.height, msg.width, ch)[:, :, :3]
        if msg.encoding.startswith("rgb"):
            img = img[:, :, ::-1]
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), np.ascontiguousarray(img)
    raise SystemExit(f"image encoding {msg.encoding} is not handled")


def write_colmap(path: Path, camera: dict, frames: list[dict], xyz: np.ndarray, gray: np.ndarray,
                 count: np.ndarray, max_points: int = 300_000) -> None:
    """A COLMAP text model with the known poses (world -> camera per image) and the LiDAR voxels as points3D (the
    most often hit first), without 2D tracks."""
    from scipy.spatial.transform import Rotation

    path.mkdir(parents=True, exist_ok=True)
    c = camera
    (path / "cameras.txt").write_text(f"1 PINHOLE {c['width']} {c['height']} {c['fx']} {c['fy']} {c['cx']} {c['cy']}\n")
    lines = []
    for i, f in enumerate(frames, start=1):
        T_cw = np.linalg.inv(np.array(f["T_world_camera"]))
        qx, qy, qz, qw = Rotation.from_matrix(T_cw[:3, :3]).as_quat()
        tx, ty, tz = T_cw[:3, 3]
        lines.append(f"{i} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 {Path(f['file']).name}\n\n")
    (path / "images.txt").write_text("".join(lines))
    keep = np.argsort(-count)[:max_points]
    g = np.clip(gray[keep], 0, 255).astype(int)
    with open(path / "points3D.txt", "w") as fp:
        for j, (p, v) in enumerate(zip(xyz[keep], g), start=1):
            fp.write(f"{j} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {v} {v} {v} 0\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bag", type=Path)
    ap.add_argument("trajectory", help="odom.csv, a TUM file, or bag:TOPIC (nav_msgs/Odometry in the bag)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trajectory-frame", default="imu",
                    help="for a TUM trajectory: the frame it tracks, imu, lidar or a /tf frame such as nav_base "
                         "(GLIM's odom.csv is always the IMU; bag:TOPIC takes the messages' child frame)")
    ap.add_argument("--image-hz", type=float, default=3.0, help="frames kept per second (the sharpest in each slot)")
    ap.add_argument("--camera-time-offset-s", type=float, default=0.0, help="added to every image stamp")
    ap.add_argument("--camera-rotation-deg", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("R", "P", "Y"),
                    help="turn the camera's mount about its own axes, as check_alignment.py --search reports it "
                         "(rotation_rpy_deg)")
    ap.add_argument("--min-range", type=float, default=0.8)
    ap.add_argument("--max-range", type=float, default=25.0)
    ap.add_argument("--body-radius", type=float, default=0.45,
                    help="returns this close (horizontally) to the sensor and below it are the robot's own body")
    ap.add_argument("--undistort-scale", type=float, default=1.0, help="pinhole focal length / recorded focal length")
    ap.add_argument("--start-s", type=float, default=0.0, help="skip this much of the trajectory's start")
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--map-pitch", type=float, default=0.03)
    args = ap.parse_args()

    import cv2
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    t_start = time.time()
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "lidar").mkdir(parents=True, exist_ok=True)
    from_bag = args.trajectory.startswith("bag:")
    traj_path = None if from_bag else Path(args.trajectory)
    with Reader(args.bag) as reader:
        static, dynamic, odom, odom_frame = {}, {}, [], None
        topics = ("/tf_static", "/tf") + ((args.trajectory[4:],) if from_bag else ())
        for c, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic in topics]):
            msg = ts.deserialize_cdr(raw, c.msgtype)
            if c.topic in ("/tf_static", "/tf"):
                for tr in msg.transforms:
                    p, q = tr.transform.translation, tr.transform.rotation
                    T = matrix([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                    edge = (tr.header.frame_id, tr.child_frame_id)
                    if c.topic == "/tf_static":
                        static[edge] = T
                    else:
                        dynamic.setdefault(edge, []).append((stamp_ns(tr.header), T))
            else:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                odom.append([stamp_ns(msg.header) * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                odom_frame = msg.child_frame_id
        tf = TfTree(static, {e: s for e, s in dynamic.items() if e not in static})
        T_lidar_imu = chain(static, LIDAR_FRAME, IMU_FRAME)
        T_lidar_cam = chain(static, LIDAR_FRAME, CAMERA_FRAME)
        if any(args.camera_rotation_deg):
            from scipy.spatial.transform import Rotation

            # check_alignment.py's rotation_rpy_deg: the camera turned about its own axes (extrinsic x, y, z)
            turn = np.eye(4)
            turn[:3, :3] = Rotation.from_euler("xyz", args.camera_rotation_deg, degrees=True).as_matrix()
            T_lidar_cam = T_lidar_cam @ turn
        if from_bag:
            if not odom:
                raise SystemExit(f"{args.trajectory}: no messages in the bag")
            traj = read_trajectory(Path("bag"), odom_frame, T_lidar_imu, tf, rows=np.array(odom))
        else:
            traj = read_trajectory(traj_path, args.trajectory_frame, T_lidar_imu, tf)
        t0 = int(traj.t[0] + int(args.start_s * 1e9))
        t1 = int(traj.t[-1] if args.duration_s is None else min(traj.t[-1], t0 + int(args.duration_s * 1e9)))

        info, undist = None, None
        sweeps, origins, sweep_t, inten = [], [], [], []
        frames, slot, slot_best = [], None, None

        def flush(best):
            if best is None:
                return
            sharp, s_ns, bgr = best
            rect = cv2.remap(bgr, undist[0], undist[1], cv2.INTER_LINEAR)
            name = f"images/{len(frames):06d}.jpg"
            cv2.imwrite(str(out / name), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append({"file": name, "stamp_ns": int(s_ns), "sharpness": round(float(sharp), 1)})

        conns = [c for c in reader.connections if c.topic in (CAMERA_TOPIC, INFO_TOPIC, POINTS_TOPIC)]
        for c, _, raw in reader.messages(connections=conns):
            if c.topic == INFO_TOPIC:
                if info is None:
                    info = ts.deserialize_cdr(raw, c.msgtype)
                    undist = undistorter(info, args.undistort_scale)
                continue
            msg = ts.deserialize_cdr(raw, c.msgtype)
            s = stamp_ns(msg.header)
            if c.topic == POINTS_TOPIC:
                if s < t0 or s > t1:
                    continue
                f = cloud_fields(msg)
                r = np.sqrt(f["x"].astype(np.float64) ** 2 + f["y"].astype(np.float64) ** 2
                            + f["z"].astype(np.float64) ** 2)
                keep = np.isfinite(r) & (r >= args.min_range) & (r <= args.max_range)
                f = {k: v[keep] for k, v in f.items()}
                placed = deskew(f, s, traj)
                if placed is None:
                    continue
                world, origin = placed
                body = (np.hypot(world[:, 0] - origin[0], world[:, 1] - origin[1]) < args.body_radius) & (
                    world[:, 2] < origin[2])
                sweeps.append(world[~body].astype(np.float32))
                inten.append(f["intensity"][~body].astype(np.float16))
                origins.append(origin)
                sweep_t.append(s)
                continue
            if undist is None:
                continue
            s += int(args.camera_time_offset_s * 1e9)
            if s < t0 or s > t1 or not traj.covers(s)[0]:
                continue
            k = int((s - t0) * args.image_hz // 1_000_000_000)
            gray, bgr = to_gray_bgr(msg)
            small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            sharp = cv2.Laplacian(small, cv2.CV_64F).var()
            if k != slot:
                flush(slot_best)
                slot, slot_best = k, None
            if slot_best is None or sharp > slot_best[0]:
                slot_best = (sharp, s, bgr)
        flush(slot_best)
    if info is None or not frames or not sweeps:
        raise SystemExit(f"nothing usable: camera_info {info is not None}, {len(frames)} frames, {len(sweeps)} sweeps")
    print(f"read: {len(sweeps)} sweeps, {len(frames)} frames ({time.time() - t_start:.0f} s)", flush=True)

    # The floor at z = 0, fitted on every 8th sweep.
    T_align, floor = fit_floor(np.concatenate(sweeps[::8]))
    R_a, p_a = T_align[:3, :3], T_align[:3, 3]
    print(f"floor: {json.dumps(floor)}", flush=True)

    offsets = np.r_[0, np.cumsum([len(s) for s in sweeps])]
    for i, s in enumerate(sweeps):
        sweeps[i] = (s.astype(np.float64) @ R_a.T + p_a).astype(np.float32)
    points = np.concatenate(sweeps)
    del sweeps
    intensity = np.concatenate(inten)
    origin = np.array(origins) @ R_a.T + p_a
    np.savez(out / "lidar" / "sweeps.npz", points=points, intensity=intensity, offsets=offsets,
             stamp_ns=np.array(sweep_t, dtype=np.int64), origin=origin.astype(np.float32))
    cen, val, cnt = voxel_centroids(points, intensity, args.map_pitch)
    gray = np.clip(val / max(np.percentile(val, 99), 1e-6) * 255, 0, 255)
    write_ply(out / "lidar" / "map.ply", cen, gray, cnt)
    print(f"map: {len(points)} returns -> {len(cen)} voxels of {args.map_pitch} m", flush=True)

    # The LiDAR's trajectory as used, in the world frame (TUM: stamp x y z qx qy qz qw), for the later steps.
    from scipy.spatial.transform import Rotation

    T_wl = T_align @ traj.T
    q = Rotation.from_matrix(T_wl[:, :3, :3]).as_quat()
    np.savetxt(out / "lidar" / "trajectory.tum", np.column_stack([traj.t * 1e-9, T_wl[:, :3, 3], q]),
               fmt="%.9f %.6f %.6f %.6f %.8f %.8f %.8f %.8f", header=f"{LIDAR_FRAME} in the world frame")

    Kp, (W, H) = undist[2], undist[3]
    stamps = np.array([f["stamp_ns"] for f in frames], dtype=np.int64)
    T_wc = T_align @ traj.at(stamps) @ T_lidar_cam
    for i, (f, T) in enumerate(zip(frames, T_wc)):
        f["T_world_camera"] = np.round(T, 7).tolist()
        f["split"] = "test" if i % 8 == 0 else "train"
    camera = {"model": "PINHOLE", "width": W, "height": H, "fx": float(Kp[0, 0]), "fy": float(Kp[1, 1]),
              "cx": float(Kp[0, 2]), "cy": float(Kp[1, 2]), "recorded_model": info.distortion_model,
              "recorded_K": [float(v) for v in info.k], "recorded_D": [float(v) for v in info.d],
              "frame_id": info.header.frame_id}
    (out / "frames.json").write_text(json.dumps({"version": 1, "world": "floor-aligned GLIM odom, metres, z up",
                                                  "camera_axes": "opencv", "camera": camera, "frames": frames},
                                                 indent=1))
    ns = {"camera_model": "OPENCV", "fl_x": camera["fx"], "fl_y": camera["fy"], "cx": camera["cx"],
          "cy": camera["cy"], "w": W, "h": H, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
          "ply_file_path": "lidar/map.ply",
          "frames": [{"file_path": f["file"],
                      "transform_matrix": (np.array(f["T_world_camera"]) @ OPENGL_FROM_OPENCV).tolist()}
                     for f in frames],
          "train_filenames": [f["file"] for f in frames if f["split"] == "train"],
          "test_filenames": [f["file"] for f in frames if f["split"] == "test"]}
    (out / "transforms.json").write_text(json.dumps(ns, indent=1))
    write_colmap(out / "colmap" / "sparse" / "0", camera, frames, cen, gray, cnt)

    bag_meta = args.bag / "metadata.yaml"
    meta = {
        "inputs": {"bag": str(args.bag.resolve()),
                   "bag_metadata_sha256": sha256(bag_meta) if bag_meta.exists() else None,
                   "trajectory": args.trajectory if from_bag else str(traj_path.resolve()),
                   "trajectory_sha256": None if from_bag else sha256(traj_path),
                   "trajectory_frame": odom_frame if from_bag else (
                       "imu" if traj_path.suffix == ".csv" else args.trajectory_frame)},
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "T_lidar_imu": T_lidar_imu.round(7).tolist(), "T_lidar_camera": T_lidar_cam.round(7).tolist(),
        "T_world_trajectory": T_align.round(7).tolist(), "floor": floor,
        "counts": {"sweeps": len(sweep_t), "returns": int(len(points)), "map_voxels": int(len(cen)),
                   "frames": len(frames), "test_frames": sum(f["split"] == "test" for f in frames)},
        "time_ns": [t0, t1], "seconds": round(time.time() - t_start, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["counts"]), f"done in {meta['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
