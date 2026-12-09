"""The brief's part C check: does Kit show the robot and the object in the splat where they are?

Kit draws the splat, the robot and the prop in one pass (``world/splat.py``). RoboSnap draws the splat with a splat
renderer and puts the simulated meshes over it wherever their depth is the smaller. This script does the second for
the views ``pick.py --layers`` saved and compares the two pictures:

* the splat, from the scan's PLY less the station's cuts, rendered by gsplat at the same camera: colour and expected
  depth; next to Kit's own picture of the splat alone (PSNR, as rendered and after one gain and offset per channel,
  as Kit's exposure and tone curve are its own);
* the composite: a mesh pixel shows when the mesh is nearer than the splat;
* Kit's picture, pixel by pixel: how much of it is the mesh, from where its colour lies between Kit's picture of the
  meshes alone and Kit's picture of the splat alone (pixels where the two differ by less than --min-contrast say
  nothing and are left out);
* the share of those pixels where the two routes agree, and the share of the robot and of the prop each one hides
  behind the splat, the prop also in its lowest centimetre, where the splat's table could swallow it.

    python3 real2sim/sim/composite.py --layers RUN/layers --ply hangar_splat.ply --parts station_splat_parts.json \\
        --out RUN/composite    # needs CUDA and gsplat (real2sim/splat/Dockerfile)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import station  # noqa: E402


def mesh_share(full: np.ndarray, mesh: np.ndarray, splat: np.ndarray, min_contrast: float):
    """How much of each pixel of ``full`` is ``mesh`` rather than ``splat`` (0 to 1), and where that can be told."""
    f, m, s = (np.asarray(a, np.float64) for a in (full, mesh, splat))
    d = m - s
    n2 = (d * d).sum(axis=-1)
    share = ((f - s) * d).sum(axis=-1) / np.maximum(n2, 1e-9)
    return np.clip(share, 0.0, 1.0), np.sqrt(n2) >= min_contrast


def heights(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Every pixel's height (world z, m) at ``depth`` along the optical axis. Isaac Lab's matrix has the image's centre
    at half its width, so a pixel's centre is at 0.5, as for gsplat."""
    v, u = np.mgrid[: depth.shape[0], : depth.shape[1]]
    ray = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(depth, float)], axis=-1)
    return (ray * np.where(np.isfinite(depth), depth, 0.0)[..., None]) @ T[2, :3] + T[2, 3]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * math.log10(255.0 ** 2 / max(float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)), 1e-9))


def matched(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a`` with one gain and offset per channel, fitted to ``b``."""
    out = np.empty(a.shape)
    for c in range(3):
        x = a[..., c].ravel().astype(float)
        gain, offset = np.polyfit(x, b[..., c].ravel().astype(float), 1)
        out[..., c] = gain * a[..., c] + offset
    return np.clip(out, 0, 255)


def compare(view: dict, splat_rgb: np.ndarray, splat_depth: np.ndarray, min_contrast: float, table_top_m: float):
    """The numbers and the pictures of one view."""
    mesh_d, prop_d = view["depth_mesh"], view["depth_prop"]
    is_mesh = np.isfinite(mesh_d) & (mesh_d > 0) & (mesh_d < 50)
    near = np.where(is_mesh, mesh_d, 0.0)
    is_prop = is_mesh & (prop_d > 0) & (np.abs(np.where(np.isfinite(prop_d), prop_d, 1e6) - near) < 0.002)  # in front
    front = is_mesh & (mesh_d < splat_depth)
    share, told = mesh_share(view["rgb_full"], view["rgb_mesh"], view["rgb_splat"], min_contrast)
    told &= is_mesh
    kit = share > 0.5
    low = is_prop & (heights(prop_d, view["K"], view["T_world_camera"]) < table_top_m + 0.01)
    look = matched(splat_rgb, view["rgb_splat"])
    composite = np.where(front[..., None], view["rgb_mesh"], look).astype(np.uint8)

    def part(mask) -> dict:
        t = mask & told
        n = int(t.sum())
        return {"pixels": int(mask.sum()), "told": n,
                "agree": None if n == 0 else round(float((kit == front)[t].mean()), 4),
                "hidden_by_splat_kit": None if n == 0 else round(float((~kit)[t].mean()), 4),
                "hidden_by_splat_composite": None if n == 0 else round(float((~front)[t].mean()), 4)}

    report = {"robot": part(is_mesh & ~is_prop), "prop": part(is_prop), "prop_lowest_cm": part(low),
              "splat_psnr_db": round(psnr(splat_rgb, view["rgb_splat"]), 2),
              "splat_psnr_matched_db": round(psnr(look, view["rgb_splat"]), 2),
              "composite_psnr_db": round(psnr(composite, view["rgb_full"]), 2)}
    wrong = np.array(view["rgb_full"]) // 2
    wrong[told & kit & ~front] = (255, 60, 60)  # Kit shows the mesh, the composite the splat
    wrong[told & ~kit & front] = (60, 160, 255)  # the other way round
    return report, composite, wrong


def render_splat(splat, views: list[dict]):
    """gsplat's colour [H, W, 3] (0 to 255) and expected depth (m, infinite where nothing is) at each view."""
    import torch
    from gsplat import rasterization

    t = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device="cuda") for k, v in
         {"means": splat.positions, "quats": splat.orientations_xyzw[:, [3, 0, 1, 2]], "scales": splat.scales,
          "opacities": splat.opacities, "colors": splat.sh}.items()}
    for v in views:
        h, w = v["rgb_full"].shape[:2]
        with torch.inference_mode():
            out, alpha, _ = rasterization(
                **t, viewmats=torch.as_tensor(np.linalg.inv(v["T_world_camera"]), dtype=torch.float32, device="cuda")[None],
                Ks=torch.as_tensor(v["K"], dtype=torch.float32, device="cuda")[None], width=w, height=h,
                sh_degree=splat.sh_degree, render_mode="RGB+ED", near_plane=0.05)
        rgb = (out[0, ..., :3].clamp(0, 1) * 255).cpu().numpy()
        depth = torch.where(alpha[0, ..., 0] > 0.5, out[0, ..., 3], torch.inf).cpu().numpy()
        yield rgb, depth


def main() -> int:
    from PIL import Image

    from humanoid_sim.world.splat import placed, read_ply, split

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--ply", type=Path, required=True)
    p.add_argument("--parts", type=Path, required=True, help="the station's splat cuts (station_splat_parts.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-contrast", type=float, default=30.0, help="of two 8-bit colours (their distance in RGB)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    room, kept = split(read_ply(args.ply), json.loads(args.parts.read_text()))
    pieces = [placed(s, station.SPAWN_XY) for s in (room, *kept.values())]
    whole = type(room)(**{k: np.concatenate([getattr(s, k) for s in pieces]) for k in
                          ("positions", "orientations_xyzw", "scales", "opacities", "sh")}, sh_degree=room.sh_degree)
    files = sorted(args.layers.glob("*.npz"))
    views = [dict(np.load(f)) for f in files]
    summary = {"gaussians": len(whole), "views": {}}
    for f, v, (rgb, depth) in zip(files, views, render_splat(whole, views)):
        report, composite, wrong = compare(v, rgb, depth, args.min_contrast, station.TABLE_TOP_M)
        report["restored_psnr_db"] = round(psnr(v["rgb_restored"], v["rgb_full"]), 2)
        summary["views"][f.stem] = report
        Image.fromarray(np.vstack([np.hstack([v["rgb_full"], composite]), np.hstack([wrong, v["rgb_mesh"]])])).save(
            args.out / f"{f.stem}.png")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
