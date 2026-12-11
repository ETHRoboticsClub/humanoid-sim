"""gsplat's simple_trainer.py with the movable objects left out: their pixels, from part B's masks, count for nothing.

The trainer takes one mask per camera model only. Here every frame's mask is the union of MASKS/*/masks/<frame>.png
and MASKS/*/volume/<frame>.png (object_gen/segment*.py's), grown by GROW_PX, so that no rim of the object is left; the trainer renders those pixels
black and the frame is made black there too. What the object hides in every frame (where it stands) is then in no
picture at all: cut_object.py fills it.

    MASKS=DATA/objects GROW_PX=10 python3 real2sim/splat/train_masked.py default --data-dir ... (as simple_trainer.py)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/opt/gsplat/examples")
import datasets.colmap as data  # noqa: E402

MASKS, GROW_PX = Path(os.environ["MASKS"]), int(os.environ.get("GROW_PX", "10"))
plain = data.Dataset.__getitem__


def masked(self, item: int) -> dict:
    out = plain(self, item)
    h, w = out["image"].shape[:2]
    keep = np.ones((h, w), bool)
    stem = Path(self.parser.image_names[self.indices[item]]).stem
    for path in (*MASKS.glob(f"*/masks/{stem}.png"), *MASKS.glob(f"*/volume/{stem}.png")):
        m = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST) > 127
        keep &= cv2.dilate(m.astype(np.uint8), np.ones((2 * GROW_PX + 1,) * 2, np.uint8)) == 0
    out["mask"] = torch.from_numpy(keep)
    out["image"][~out["mask"]] = 0
    return out


if __name__ == "__main__":
    data.Dataset.__getitem__ = masked
    import runpy

    runpy.run_path("/opt/gsplat/examples/simple_trainer.py", run_name="__main__")
