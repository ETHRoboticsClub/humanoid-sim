"""Real2Sim B1a: the object's mask in every frame of a dataset (ingest.py's or phone_ingest.py's), from SAM 3 with a
text prompt. Runs on a GPU node in RoboSnap's robosnap-sam3 environment (object_gen/node.sh).

Each frame is segmented on its own. Of the detections above --threshold, the one kept is the one at the projection of
--near (a world point on the object: the board's centre for a board capture, 5 cm up) or, when no detection covers it,
the one whose centre is nearest it; without --near, the highest score. A frame with no detection gets no mask.

Writes DATA/objects/NAME/masks/<image stem>.png (0 or 255) and masks.json (per frame: detections, score, area, how the
mask was chosen).

    python real2sim/object_gen/segment.py DATA mug --prompt "white mug" --checkpoint checkpoints/sam3/sam3.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def project(K: np.ndarray, T_world_camera: np.ndarray, p: np.ndarray):
    T = np.linalg.inv(T_world_camera)
    c = T[:3, :3] @ p + T[:3, 3]
    if c[2] <= 0.01:
        return None
    return np.array([K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]])


def choose(masks: np.ndarray, scores: np.ndarray, near_uv) -> tuple[int, str]:
    if near_uv is None:
        return int(np.argmax(scores)), "score"
    u, v = int(round(near_uv[0])), int(round(near_uv[1]))
    h, w = masks.shape[1:]
    if 0 <= u < w and 0 <= v < h:
        covering = [i for i in range(len(masks)) if masks[i, v, u]]
        if covering:
            return max(covering, key=lambda i: scores[i]), "covers --near"
    cents = [np.argwhere(m).mean(axis=0)[::-1] for m in masks]
    return int(np.argmin([np.linalg.norm(c - near_uv) for c in cents])), "nearest --near"


def main() -> int:
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("name")
    ap.add_argument("--prompt", required=True, help="what the object is, in a few words")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--near", default=None, metavar="X,Y,Z", help="a world point on the object (m)")
    args = ap.parse_args()
    t0 = time.time()

    fj = json.loads((args.data / "frames.json").read_text())
    cam = fj["camera"]
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
    near = None
    if args.near:
        near = np.array([float(v) for v in args.near.split(",")])
    elif fj.get("world", "").startswith("the board"):
        near = np.array([0.0, 0.0, 0.05])

    model = build_sam3_image_model(checkpoint_path=str(args.checkpoint), load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=args.threshold)
    out = args.data / "objects" / args.name / "masks"
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for f in fj["frames"]:
        img = Image.open(args.data / f["file"]).convert("RGB")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = proc.set_image(img)
            res = proc.set_text_prompt(state=state, prompt=args.prompt)
        masks = res["masks"].detach().float().cpu().numpy()
        scores = res["scores"].detach().float().cpu().numpy().reshape(-1)
        masks = masks.reshape(len(scores), *masks.shape[-2:]) > 0.5 if len(scores) else masks
        entry = {"file": f["file"], "detections": int(len(scores))}
        if len(scores):
            uv = None if near is None else project(K, np.array(f["T_world_camera"]), near)
            i, how = choose(masks, scores, uv)
            Image.fromarray(masks[i].astype(np.uint8) * 255).save(out / (Path(f["file"]).stem + ".png"))
            entry.update({"score": round(float(scores[i]), 3), "area_px": int(masks[i].sum()), "chosen_by": how})
        report.append(entry)
    summary = {"prompt": args.prompt, "threshold": args.threshold, "near": None if near is None else near.tolist(),
               "frames": len(report), "with_mask": sum("score" in e for e in report),
               "seconds": round(time.time() - t0, 1),
               "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    (out.parent / "masks.json").write_text(json.dumps({"summary": summary, "frames": report}, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
