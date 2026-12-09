"""Real2Sim B1a without gated weights: the object's mask in every frame of a phone_sfm.py dataset, from SAM 2.1 (Apache
2.0) prompted with the object's own 3D points. Runs on a laptop (MPS or CPU).

COLMAP's sparse points (DATA/sparse.npz) above the table and around the point the cameras look at are the object; its
largest cluster, projected into a frame, gives the box prompt there. segment.py (SAM 3) needs no 3D points, only the
object's name, but its weights are gated.

Writes what segment.py writes: DATA/objects/NAME/masks/<image stem>.png and DATA/objects/NAME/masks.json.

    uv run --no-project --python 3.12 --with torch --with torchvision --with transformers --with pillow --with numpy \\
        --with scipy python real2sim/object_gen/segment_sam2.py DATA mug
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objects import largest_cluster  # noqa: E402


def object_points(data: Path, look: np.ndarray, radius: float, clearance: float, cell: float = 0.012) -> np.ndarray:
    sp = np.load(data / "sparse.npz")
    P = sp["points"].astype(float)[sp["track"] >= 3]
    near = P[(np.linalg.norm(P[:, :2] - look[:2], axis=1) < radius) & (P[:, 2] > clearance) & (P[:, 2] < 2 * radius)]
    if len(near) < 20:
        raise SystemExit(f"{len(near)} sparse points on the object: too few to prompt with")
    return near[largest_cluster(near, cell)]


def main() -> int:
    import torch
    from PIL import Image
    from scipy import ndimage
    from transformers import Sam2Model, Sam2Processor

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("name")
    ap.add_argument("--model", default="facebook/sam2.1-hiera-small")
    ap.add_argument("--radius", type=float, default=0.12, help="the object lies within this of the look-at point (m)")
    ap.add_argument("--clearance", type=float, default=0.006, help="its points are this far above the table (m)")
    ap.add_argument("--margin", type=float, default=0.06, help="the box prompt's margin, in box sizes")
    args = ap.parse_args()
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Sam2Model.from_pretrained(args.model).to(device).eval()
    proc = Sam2Processor.from_pretrained(args.model)

    fj = json.loads((args.data / "frames.json").read_text())
    cam = fj["camera"]
    P = object_points(args.data, np.array(fj["object_point"]), args.radius, args.clearance)
    out = args.data / "objects" / args.name / "masks"
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for f in fj["frames"]:
        T = np.linalg.inv(np.array(f["T_world_camera"]))
        q = P @ T[:3, :3].T + T[:3, 3]
        uv = q[:, :2] / q[:, 2:3] * [cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]
        lo, hi = np.percentile(uv, 1, axis=0), np.percentile(uv, 99, axis=0)
        pad = args.margin * (hi - lo)
        box = np.concatenate([np.maximum(lo - pad, 0), np.minimum(hi + pad, [cam["width"] - 1, cam["height"] - 1])])
        entry = {"file": f["file"], "detections": 0}
        if (box[2:] - box[:2] > 10).all():
            img = Image.open(args.data / f["file"]).convert("RGB")
            inp = proc(images=img, input_boxes=[[box.tolist()]], return_tensors="pt").to(device)
            with torch.inference_mode():
                res = model(**inp, multimask_output=False)
            m = proc.post_process_masks(res.pred_masks.cpu(), inp["original_sizes"].cpu())[0]
            m = m.reshape(-1, *m.shape[-2:])[0].numpy() > 0
            if m.any():
                lab, n = ndimage.label(m)
                m = ndimage.binary_fill_holes(lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]))
                Image.fromarray(m.astype(np.uint8) * 255).save(out / (Path(f["file"]).stem + ".png"))
                entry.update({"detections": 1, "score": round(float(res.iou_scores.reshape(-1)[0]), 3),
                              "area_px": int(m.sum()), "box": box.round(1).tolist(), "chosen_by": "box prompt"})
        report.append(entry)
    summary = {"model": args.model, "device": device, "object_points": len(P), "frames": len(report),
               "with_mask": sum("score" in e for e in report), "seconds": round(time.time() - t0, 1)}
    (out.parent / "masks.json").write_text(json.dumps({"summary": summary, "frames": report}, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
