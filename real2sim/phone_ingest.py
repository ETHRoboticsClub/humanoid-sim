"""Real2Sim B0: a phone video (or photos) of an object standing on the printed board (board.py), as a dataset in
ingest.py's format: undistorted frames with their camera poses in metres, in the board's frame.

The board is the metric reference a phone lacks. In every frame OpenCV finds the board's ChArUco corners; the camera's
intrinsics are calibrated from a spread of those frames (focal length, principal point, k1, k2), and every frame's pose
follows from its corners (PnP, refined). The world frame is the board's, turned so that z points up out of the paper
and the origin is the board's centre: the paper is the surface the object stands on, z = 0.

Inputs: a video (frames are sampled: the sharpest of every 1 / --fps seconds) or a folder of photos (every photo, EXIF
orientation applied). --frames-only keeps the frames without the board (no poses, no undistortion, a guessed focal
length): enough for the masks and SAM 3D (object_gen/), not for object_fit.py. Lock focus and exposure while filming (the intrinsics are assumed fixed) and keep most of the
board in view. Frames with fewer than --min-corners corners, or whose corners reproject worse than --max-reproj-px, are
dropped.

Writes OUT/:
  frames.json        as ingest.py's: the pinhole camera after undistortion and every kept frame (image, stamp,
                     T_world_camera in OpenCV axes, split: every 8th frame "test", held out), plus each frame's corner
                     count and reprojection error
  images/NNNNNN.jpg  the undistorted frames
  alignment/         a few frames with the board's outline and axes drawn from the solved pose (a visual check)
  meta.json          inputs, the calibration (K, distortion, RMS), the board, counts

    uv run --no-project --python 3.12 --with numpy --with opencv-python-headless --with pillow \\
        python real2sim/phone_ingest.py VIDEO.mov --out DATA [--square-mm 38.0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import board as board_mod

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def board_size_m(square_m: float) -> tuple[float, float]:
    return board_mod.SQUARES[0] * square_m, board_mod.SQUARES[1] * square_m


def world_from_board(square_m: float) -> np.ndarray:
    """T_world_board: OpenCV's board frame (origin at the board's first corner, x along a row, y down the page, z into
    the paper) turned half a turn about x (z up out of the paper) and moved so the board's centre is the origin."""
    w, h = board_size_m(square_m)
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[:3, 3] = -T[:3, :3] @ np.array([w / 2, h / 2, 0.0])
    return T


def sharpness(gray: np.ndarray) -> float:
    import cv2

    small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    import cv2

    s = max_side / max(img.shape[:2])
    if s >= 1.0:
        return img
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def read_video(path: Path, fps: float, max_side: int):
    """(stamp_ns, BGR image, sharpness): the sharpest frame of every 1 / fps seconds of the video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    window = max(1, round(src_fps / fps))
    best, i = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_max(frame, max_side)
        s = sharpness(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if best is None or s > best[2]:
            best = (round(i / src_fps * 1e9), frame, s)
        i += 1
        if i % window == 0:
            yield best
            best = None
    cap.release()
    if best is not None:
        yield best


def read_photos(folder: Path, max_side: int):
    import cv2
    from PIL import Image, ImageOps

    for k, p in enumerate(sorted(q for q in folder.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES)):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        frame = resize_max(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), max_side)
        yield k * 1_000_000_000, frame, sharpness(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))


def detect(detector, brd, gray: np.ndarray, min_corners: int):
    """The board's corners in one image: (object points [N, 3], image points [N, 2], ids) or None."""
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < min_corners:
        return None
    obj, img = brd.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64), ids.ravel()


def spread_pick(n_items: int, scores: np.ndarray, k: int) -> list[int]:
    """k indices spread over the sequence, each the best-scoring in its stretch."""
    if n_items <= k:
        return list(range(n_items))
    edges = np.linspace(0, n_items, k + 1).astype(int)
    return [int(a + np.argmax(scores[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def calibrate(dets: list, size: tuple[int, int], k: int) -> tuple[np.ndarray, np.ndarray, float, list[int]]:
    """K and distortion (k1, k2) from k well-spread frames' corners; the RMS reprojection error (px)."""
    import cv2

    use = spread_pick(len(dets), np.array([len(d[0]) for d in dets], float), k)
    w, h = size
    K0 = np.array([[0.9 * max(w, h), 0, w / 2], [0, 0.9 * max(w, h), h / 2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_ASPECT_RATIO)
    rms, K, D, _, _ = cv2.calibrateCamera([dets[i][0].astype(np.float32) for i in use],
                                          [dets[i][1].astype(np.float32) for i in use], (w, h), K0, np.zeros(5),
                                          flags=flags)
    return K, D.ravel(), float(rms), use


def solve_pose(obj: np.ndarray, img: np.ndarray, K: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, float]:
    """T_camera_board from one frame's corners (IPPE for a plane, then Levenberg-Marquardt) and the RMS error (px)."""
    import cv2

    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, err


def draw_check(img: np.ndarray, K: np.ndarray, T_world_camera: np.ndarray, square_m: float) -> np.ndarray:
    """The board's outline (green) and the world axes at its centre (x red, y green, z blue, 10 cm) as the pose puts
    them."""
    import cv2

    w, h = board_size_m(square_m)
    T_cw = np.linalg.inv(T_world_camera)
    pts = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0],
                    [0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    cam = pts @ T_cw[:3, :3].T + T_cw[:3, 3]
    uv = (cam[:, :2] / cam[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    out = img.copy()
    p = [tuple(int(round(v)) for v in q) for q in uv]
    cv2.polylines(out, [np.array(p[:4], np.int32)], True, (0, 255, 0), 2)
    for end, colour in zip(p[5:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(out, p[4], end, colour, 3)
    return out


def frames_only(args) -> int:
    """The sampled frames as they are, without poses (a capture without the board)."""
    import cv2

    source = read_photos(args.input, args.max_side) if args.input.is_dir() else read_video(args.input, args.fps,
                                                                                            args.max_side)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    frames, size = [], None
    for stamp, frame, sharp in source:
        size = (frame.shape[1], frame.shape[0])
        name = f"images/{len(frames):06d}.jpg"
        cv2.imwrite(str(args.out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"file": name, "stamp_ns": int(stamp), "sharpness": round(sharp, 1),
                       "split": "test" if len(frames) % args.test_every == 0 else "train"})
    W, H = size
    f = 0.9 * max(W, H)
    camera = {"model": "PINHOLE", "width": W, "height": H, "fx": f, "fy": f, "cx": (W - 1) / 2, "cy": (H - 1) / 2,
              "recorded_model": "guessed: no board", "frame_id": "phone"}
    (args.out / "frames.json").write_text(json.dumps({"version": 1, "world": "none: frames without poses",
                                                      "camera_axes": "opencv", "camera": camera, "frames": frames},
                                                     indent=1))
    meta = {"inputs": {"source": str(args.input.resolve()),
                       "source_sha256": None if args.input.is_dir() else sha256(args.input)},
            "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "counts": {"kept": len(frames)}}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["counts"]))
    return 0


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path, help="a video file or a folder of photos")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--square-mm", type=float, default=board_mod.SQUARE_MM, help="the printed square, measured")
    ap.add_argument("--fps", type=float, default=3.0, help="frames kept per second of video")
    ap.add_argument("--max-side", type=int, default=1920, help="frames are scaled down to this longest side (px)")
    ap.add_argument("--min-corners", type=int, default=8)
    ap.add_argument("--max-reproj-px", type=float, default=2.0)
    ap.add_argument("--calib-frames", type=int, default=40)
    ap.add_argument("--test-every", type=int, default=8, help="every n-th kept frame is held out")
    ap.add_argument("--frames-only", action="store_true", help="no board: frames without poses")
    args = ap.parse_args()
    t_start = time.time()
    if args.frames_only:
        return frames_only(args)

    square_m = args.square_mm / 1000.0
    brd = board_mod.board(square_m)
    detector = cv2.aruco.CharucoDetector(brd)
    source = read_photos(args.input, args.max_side) if args.input.is_dir() else read_video(args.input, args.fps,
                                                                                            args.max_side)
    kept, dets, seen = [], [], 0
    size = None
    for stamp, frame, sharp in source:
        seen += 1
        size = (frame.shape[1], frame.shape[0])
        d = detect(detector, brd, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), args.min_corners)
        if d is None:
            continue
        kept.append((stamp, frame, sharp))
        dets.append(d)
    if len(dets) < 6:
        raise SystemExit(f"the board was found in {len(dets)} of {seen} frames: too few (keep it in view, in focus)")

    K, D, rms, used = calibrate(dets, size, args.calib_frames)
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, size, 0.0, size)
    maps = cv2.initUndistortRectifyMap(K, D, None, newK, size, cv2.CV_32FC1)
    T_wb = world_from_board(square_m)

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "alignment").mkdir(exist_ok=True)
    frames, dropped = [], []
    for (stamp, frame, sharp), (obj, img, ids) in zip(kept, dets):
        T_cb, err = solve_pose(obj, img, K, D)
        if err > args.max_reproj_px:
            dropped.append({"stamp_ns": stamp, "reproj_px": round(err, 2)})
            continue
        T_wc = T_wb @ np.linalg.inv(T_cb)
        name = f"images/{len(frames):06d}.jpg"
        rect = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
        cv2.imwrite(str(out / name), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"file": name, "stamp_ns": int(stamp), "sharpness": round(sharp, 1),
                       "T_world_camera": T_wc.round(7).tolist(), "corners": int(len(ids)),
                       "reproj_px": round(err, 3)})
    if not frames:
        raise SystemExit("no frame's corners reprojected within --max-reproj-px")
    for i, f in enumerate(frames):
        f["split"] = "test" if i % args.test_every == 0 else "train"
    for i in spread_pick(len(frames), np.ones(len(frames)), 6):
        img = cv2.imread(str(out / frames[i]["file"]))
        cv2.imwrite(str(out / "alignment" / f"board_{i:06d}.jpg"),
                    draw_check(img, newK, np.array(frames[i]["T_world_camera"]), square_m))

    W, H = size
    camera = {"model": "PINHOLE", "width": W, "height": H, "fx": float(newK[0, 0]), "fy": float(newK[1, 1]),
              "cx": float(newK[0, 2]), "cy": float(newK[1, 2]), "recorded_model": "phone, calibrated on the board",
              "recorded_K": K.ravel().tolist(), "recorded_D": D.tolist(), "frame_id": "phone"}
    (out / "frames.json").write_text(json.dumps({
        "version": 1, "world": "the board's frame: z up out of the paper, origin at its centre, metres",
        "camera_axes": "opencv", "camera": camera, "frames": frames}, indent=1))
    cams = np.array([np.array(f["T_world_camera"])[:3, 3] for f in frames])
    elev = np.degrees(np.arctan2(cams[:, 2], np.linalg.norm(cams[:, :2], axis=1)))
    azim = np.degrees(np.arctan2(cams[:, 1], cams[:, 0])) % 360
    meta = {
        "inputs": {"source": str(args.input.resolve()),
                   "source_sha256": None if args.input.is_dir() else sha256(args.input)},
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "board": {"squares": list(board_mod.SQUARES), "square_m": square_m, "dictionary": board_mod.DICTIONARY,
                  "T_world_board": T_wb.tolist()},
        "calibration": {"K": K.round(3).tolist(), "D": D.round(6).tolist(), "rms_px": round(rms, 3),
                        "frames_used": len(used), "image_size": [W, H]},
        "counts": {"frames_read": seen, "board_found": len(dets), "kept": len(frames),
                   "dropped_reproj": len(dropped), "test_frames": sum(f["split"] == "test" for f in frames)},
        "reproj_px": {"p50": round(float(np.median([f["reproj_px"] for f in frames])), 3),
                      "p95": round(float(np.percentile([f["reproj_px"] for f in frames], 95)), 3)},
        "views": {"elevation_deg": [round(float(elev.min()), 1), round(float(elev.max()), 1)],
                  "azimuth_bins_30deg": int(len(np.unique((azim // 30).astype(int)))), "of": 12,
                  "distance_m": [round(float(np.linalg.norm(cams, axis=1).min()), 3),
                                 round(float(np.linalg.norm(cams, axis=1).max()), 3)]},
        "seconds": round(time.time() - t_start, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("calibration", "counts", "reproj_px", "views", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
