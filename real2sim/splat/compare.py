"""Real2Sim A3, step 3: what a trained splat shows on the held-out frames, and whether it kept the LiDAR's frame.

From gsplat's result folder (simple_trainer.py --result-dir) and the scene it trained on (colmap_bin.py's SCENE):

* the held-out metrics gsplat wrote (stats/val_stepN.json: PSNR, SSIM and LPIPS on AlexNet, means over the test
  frames) and its training stats (stats/train_stepN_rank0.json: peak allocated GPU memory, time, Gaussians);
* the PSNR of each held-out frame, from the real | render pairs gsplat saved (renders/val_stepN_IIII.png, 8-bit, so
  within a few hundredths of a dB of gsplat's float mean);
* the best, median and worst held-out pair, labelled (heldout_{best,median,worst}.png), the three stacked
  (heldout_montage.png), and every pair in frame order (heldout.mp4);
* from the exported PLY (ply/point_cloud_N.ply, a standard 3DGS PLY): the Gaussians' count, how far the opaque ones
  (opacity > 0.5) lie from the nearest LiDAR point of the scene's points3D, and the floor height the splat has near
  the walk next to the LiDAR's (ingest.py fitted the LiDAR floor to z = 0). A splat that was rescaled or moved
  would fail both.

    python3 real2sim/splat/compare.py --result-dir OUT/gsplat --scene OUT/scene --out OUT/compare
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

POINT = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")])


def step_of(path: Path) -> int:
    return int(re.search(r"step(\d+)", path.name).group(1))


def read_points_bin(path: Path) -> np.ndarray:
    """The positions in a COLMAP points3D.bin (with or without tracks)."""
    data = path.read_bytes()
    (n,) = struct.unpack_from("<Q", data, 0)
    xyz, offset = np.empty((n, 3)), 8
    for i in range(n):
        xyz[i] = struct.unpack_from("<3d", data, offset + 8)
        (track,) = struct.unpack_from("<Q", data, offset + 43)
        offset += POINT.itemsize + 8 * track
    return xyz


def read_images_bin(path: Path) -> dict[str, np.ndarray]:
    """Image name -> camera centre in the world."""
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<I4d3dI", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n2d, 1)
            w, x, y, z = np.array([qw, qx, qy, qz]) / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            out[name.decode()] = -R.T @ np.array([tx, ty, tz])
    return out


def read_ply(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        lines = header.decode().splitlines()
        n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
        names = [x.split()[2] for x in lines if x.startswith("property float")]
        if len(names) != sum(x.startswith("property") for x in lines):
            raise ValueError(f"{path}: expected float properties only")
        data = np.frombuffer(f.read(4 * len(names) * n), dtype="<f4").reshape(n, len(names))
    return {name: data[:, i] for i, name in enumerate(names)}


def labelled(img: Image.Image, text: str, band: int = 44) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + band), "black")
    out.paste(img, (0, band))
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    ImageDraw.Draw(out).text((12, 7), text, fill="white", font=font)
    return out


def floor_band(z: np.ndarray, lo: float = -0.3, hi: float = 0.3) -> dict | None:
    """Percentiles of the heights within 30 cm of z = 0 (the LiDAR map's floor is itself some 30 cm thick: the floor
    fit's residuals, drift and the 3 cm grid)."""
    z = z[(z > lo) & (z < hi)]
    if len(z) == 0:
        return None
    p10, p50, p90 = np.percentile(z, [10, 50, 90])
    return {"count": int(len(z)), "p10": round(float(p10), 3), "p50": round(float(p50), 3), "p90": round(float(p90), 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--result-dir", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--near-walk-m", type=float, default=3.0, help="floor check: within this of a camera (xy)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = args.result_dir / "stats"
    summary: dict = {"result_dir": str(args.result_dir)}

    val = {step_of(p) + 1: json.loads(p.read_text()) for p in stats.glob("val_step*.json")}
    train = {step_of(p) + 1: json.loads(p.read_text()) for p in stats.glob("train_step*_rank0.json")}
    summary["heldout_by_step"] = val
    summary["train_by_step"] = train  # mem: peak torch-allocated GiB; ellipse_time: seconds since training started
    if not val:
        raise SystemExit(f"no held-out stats in {stats}")
    step = max(val)

    centres = read_images_bin(args.scene / "sparse" / "0" / "images.bin")
    names = sorted(centres)
    held = names[:: args.test_every]
    pairs = sorted((args.result_dir / "renders").glob(f"val_step{step - 1}_*.png"))
    if len(pairs) != len(held):
        raise SystemExit(f"{len(pairs)} held-out renders at step {step}, {len(held)} held-out frames")
    per = []
    for name, p in zip(held, pairs):
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        w = a.shape[1] // 2
        mse = float(np.mean((a[:, :w] - a[:, w:]) ** 2))
        per.append({"frame": name, "psnr": 10.0 * math.log10(1.0 / max(mse, 1e-12))})
    psnr = np.array([x["psnr"] for x in per])
    order = np.argsort(psnr)
    picks = {"worst": int(order[0]), "median": int(order[len(order) // 2]), "best": int(order[-1])}
    summary["heldout_step"] = step
    summary["heldout_frames"] = per
    summary["heldout_psnr_8bit"] = {"mean": float(psnr.mean()), "min": float(psnr.min()), "max": float(psnr.max())}
    shown = []
    for tag in ("best", "median", "worst"):
        k = picks[tag]
        img = labelled(Image.open(pairs[k]).convert("RGB"), f"held-out {held[k]} ({tag}), step {step}: "
                       f"real (left) | splat (right), PSNR {psnr[k]:.2f} dB")
        img.save(args.out / f"heldout_{tag}.png")
        shown.append(img)
        summary[f"heldout_{tag}"] = held[k]
    width = 1920
    rows = [im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in shown]
    montage = Image.new("RGB", (width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        montage.paste(r, (0, y))
        y += r.height
    montage.save(args.out / "heldout_montage.png")
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(args.out / "heldout.mp4", fps=3, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=1) as writer:
            for name, p, x in zip(held, pairs, per):
                im = labelled(Image.open(p).convert("RGB"), f"held-out {name}: real | splat, PSNR {x['psnr']:.2f} dB")
                im = im.resize((width, 2 * round(im.height * width / im.width / 2)), Image.LANCZOS)
                writer.append_data(np.asarray(im))
    except Exception as e:  # the video is a convenience; the numbers above are what counts
        summary["heldout_mp4_error"] = repr(e)

    plys = sorted((args.result_dir / "ply").glob("point_cloud_*.ply"), key=lambda p: int(p.stem.split("_")[-1]))
    if plys:
        ply = read_ply(plys[-1])
        means = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float64)
        opacity = 1.0 / (1.0 + np.exp(-ply["opacity"].astype(np.float64)))
        scale = np.exp(np.stack([ply[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64)).max(axis=1)
        opaque = opacity > 0.5
        from scipy.spatial import cKDTree

        lidar = read_points_bin(args.scene / "sparse" / "0" / "points3D.bin")
        tree = cKDTree(lidar)
        d, _ = tree.query(means[opaque], workers=-1)
        spacing = tree.query(lidar[::50], k=2, workers=-1)[0][:, 1]
        cams = cKDTree(np.array([centres[n] for n in names])[:, :2])
        near_g = np.isfinite(cams.query(means[:, :2], distance_upper_bound=args.near_walk_m)[0])
        near_l = np.isfinite(cams.query(lidar[:, :2], distance_upper_bound=args.near_walk_m)[0])
        summary["ply"] = {
            "file": plys[-1].name,
            "gaussians": len(means),
            "opaque_gaussians": int(opaque.sum()),
            "largest_std_m_p50_p99": np.percentile(scale, [50, 99]).round(4).tolist(),
            "opaque_to_lidar_m": {"p50": float(np.median(d)), "p90": float(np.percentile(d, 90)),
                                  "within_0.05": float(np.mean(d < 0.05)), "within_0.10": float(np.mean(d < 0.10)),
                                  "within_0.25": float(np.mean(d < 0.25))},
            "lidar_point_spacing_m_p50": float(np.median(spacing)),
            "floor_z_m_near_walk": {"splat_opaque": floor_band(means[opaque & near_g, 2]),
                                    "lidar": floor_band(lidar[near_l, 2])},
            "bounds_opaque_p1_p99_m": [np.percentile(means[opaque], 1, axis=0).round(2).tolist(),
                                       np.percentile(means[opaque], 99, axis=0).round(2).tolist()],
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    s = val[step]
    print(f"held-out at step {step}: PSNR {s['psnr']:.3f}, SSIM {s['ssim']:.4f}, LPIPS {s['lpips']:.4f}, "
          f"{s['num_GS']} Gaussians")
    print(json.dumps({k: v for k, v in summary.items() if k in ("heldout_psnr_8bit", "ply")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
