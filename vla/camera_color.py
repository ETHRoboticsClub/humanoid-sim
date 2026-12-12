"""The robot camera's colours from the phone's: one affine colour map (3 x 3 matrix and offset) fitted from a colour chart
photographed by both, as LEGS (arXiv 2606.01458) calibrates its renders to the robot's camera.

The room's splat and the thermos' splat have the phone's colours; the policy sees the robot's head camera (OAK-D W).
Photograph a ColorChecker (24 patches, 4 x 6) with the phone that filmed the room and with the robot's head camera, at
the same spot and light, the robot camera's exposure and white balance fixed (auto off) as it will run. Then

    python vla/camera_color.py PHONE.jpg ROBOT.png --out vla/assets/camera_color.json [--check CHECK.png]

finds the chart in both (OpenCV's mcc, opencv-contrib-python) or takes its corner patches' centres
(--phone-corners / --robot-corners x,y x,y x,y x,y: dark skin, bluish green, black, white), fits robot = M phone + b
on the 24 patches' medians (sRGB, 0-1), and writes M, b and the fit's error. render.py (the training images) and
render_server.py (the closed-loop eval) map every robot-camera image through it, before the image augmentation, when
the file is there; without it, nothing changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROWS, COLS = 4, 6


def load(assets: Path) -> dict | None:
    p = Path(assets) / "camera_color.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    return {"M": np.array(c["M"], np.float32), "b": np.array(c["b"], np.float32)}


def apply(im: np.ndarray, cm: dict | None) -> np.ndarray:
    """im: float RGB in 0-1, [..., 3]."""
    return im if cm is None else im @ cm["M"].T + cm["b"]


def patches_from_corners(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """[24, 3] medians of the patches, row by row; corners: the centres of patches 1, 6, 24 and 19 (TL, TR, BR, BL)."""
    tl, tr, br, bl = corners
    out = []
    step = min(np.linalg.norm(tr - tl) / (COLS - 1), np.linalg.norm(bl - tl) / (ROWS - 1))
    r = max(2, int(0.22 * step))
    for i in range(ROWS):
        for j in range(COLS):
            u, v = j / (COLS - 1), i / (ROWS - 1)
            c = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
            x, y = int(round(c[0])), int(round(c[1]))
            out.append(np.median(img[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), axis=0))
    return np.array(out)


def patches_mcc(img_rgb: np.ndarray) -> np.ndarray:
    import cv2

    det = cv2.mcc.CCheckerDetector_create()
    bgr = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not det.process(bgr, cv2.mcc.MCC24, 1):
        raise SystemExit("no colour chart found; give its corner patches' centres (--*-corners)")
    stats = det.getBestColorChecker().getChartsRGB()  # per patch and channel: size, mean, stddev, max, min
    return stats[:, 1].reshape(24, 3) / 255.0


def fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A, *_ = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)
    return A[:3].T, A[3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("phone", type=Path)
    p.add_argument("robot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phone-corners", nargs=4)
    p.add_argument("--robot-corners", nargs=4)
    p.add_argument("--check", type=Path, help="the patches: phone, robot, phone mapped (PNG)")
    a = p.parse_args()
    import cv2

    def read(path):
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255

    def chart(img, corners):
        if corners:
            return patches_from_corners(img, np.array([[float(v) for v in c.split(",")] for c in corners]))
        return patches_mcc(img)

    x, y = chart(read(a.phone), a.phone_corners), chart(read(a.robot), a.robot_corners)
    M, b = fit(x, y)
    before = float(np.sqrt(((x - y) ** 2).mean()) * 255)
    after = float(np.sqrt(((x @ M.T + b - y) ** 2).mean()) * 255)
    a.out.write_text(json.dumps({"M": M.round(5).tolist(), "b": b.round(5).tolist(), "rms_error_0_255": {
        "phone_vs_robot": round(before, 2), "mapped_vs_robot": round(after, 2)}, "phone": a.phone.name,
        "robot": a.robot.name}, indent=1) + "\n")
    print(f"phone vs robot {before:.1f}, mapped vs robot {after:.1f} (RMS, 0-255); wrote {a.out}")
    if a.check:
        sw = lambda c: np.kron(c.reshape(ROWS, COLS, 3), np.ones((40, 40, 1)))
        im = np.vstack([sw(x), sw(y), sw(np.clip(x @ M.T + b, 0, 1))])
        cv2.imwrite(str(a.check), cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
