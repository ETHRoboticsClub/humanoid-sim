"""Real2Sim B1b: SAM 3D Objects meshes of the object from a few of its frames (masks from segment.py). Runs on a GPU
node in RoboSnap's robosnap-asset environment (object_gen/node.sh); SAM 3D needs about 32 GB of GPU memory.

The frames: training frames (never the held-out ones) whose mask is large and clear of the image border, the best of
each of --views stretches of the capture (so the views differ). SAM 3D makes, from each frame and mask alone, a mesh
with vertex colours and its guess of the object's pose and scale in that camera. object_fit.py uses only the mesh's
shape: its scale and placement are fitted to the dataset's metric views.

Writes DATA/objects/NAME/sam3d/view_<image stem>.glb (the mesh in SAM 3D's own frame), view_<stem>_gs.ply (its
Gaussian splat), view_<stem>_pose.json (SAM 3D's rotation, translation and scale) and generate.json (timings, memory).

    python real2sim/object_gen/generate.py DATA mug --config checkpoints/sam-3d-objects/pipeline.yaml \\
        --sam3d-dir third_party/sam-3d-objects
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def pick_frames(data: Path, name: str, frames: list, k: int) -> list[dict]:
    from PIL import Image

    masks = json.loads((data / "objects" / name / "masks.json").read_text())["frames"]
    by_file = {m["file"]: m for m in masks}
    cands = []
    for i, f in enumerate(frames):
        m = by_file.get(f["file"], {})
        if f["split"] != "train" or "score" not in m:
            continue
        mask = np.asarray(Image.open(data / "objects" / name / "masks" / (Path(f["file"]).stem + ".png"))) > 127
        border = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        if not border:
            cands.append((i, f, m["area_px"] * m["score"]))
    if not cands:
        raise SystemExit("no training frame has a mask clear of the image border")
    edges = np.linspace(0, len(cands), k + 1).astype(int)
    return [max(cands[a:b], key=lambda c: c[2])[1] for a, b in zip(edges[:-1], edges[1:]) if b > a]


def tolist(v):
    if hasattr(v, "detach"):
        v = v.detach().float().cpu().numpy()
    return np.asarray(v, float).reshape(-1).tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("name")
    ap.add_argument("--config", type=Path, required=True, help="SAM 3D Objects' pipeline.yaml")
    ap.add_argument("--sam3d-dir", type=Path, required=True, help="the sam-3d-objects checkout (its notebook/)")
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from PIL import Image

    sys.path.insert(0, str(args.sam3d_dir / "notebook"))
    from inference import Inference

    frames = json.loads((args.data / "frames.json").read_text())["frames"]
    chosen = pick_frames(args.data, args.name, frames, args.views)
    out = args.data / "objects" / args.name / "sam3d"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    inference = Inference(str(args.config), compile=False)
    t_load = time.time() - t0
    runs = []
    for f in chosen:
        stem = Path(f["file"]).stem
        image = np.asarray(Image.open(args.data / f["file"]).convert("RGB"))
        mask = np.asarray(Image.open(args.data / "objects" / args.name / "masks" / f"{stem}.png")) > 127
        t = time.time()
        res = inference(image, mask, seed=args.seed)
        dt = time.time() - t
        res["glb"].export(out / f"view_{stem}.glb")
        if "gs" in res:
            res["gs"].save_ply(str(out / f"view_{stem}_gs.ply"))
        pose = {k: tolist(res[k]) for k in ("rotation", "translation", "scale") if k in res}
        (out / f"view_{stem}_pose.json").write_text(json.dumps(pose))
        runs.append({"file": f["file"], "seconds": round(dt, 1), "keys": sorted(res.keys()),
                     "vertices": int(len(res["glb"].vertices))})
        print(json.dumps(runs[-1]), flush=True)
    report = {"views": runs, "model_load_s": round(t_load, 1), "seed": args.seed,
              "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    (out / "generate.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
