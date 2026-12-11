"""The head-camera image the VLA is trained on and served with.

The OAK-D W streams 640 x 400 (Controls' depthai backend). The policy gets rows 150-399 of it, the whole width: above
row 150 the sim shows the top of the filmed wall and past it what the phone never filmed (black, floaters), and the real
camera the hangar's upper walls and ceiling. The table, the things on it and the hands are below: at the top of the
carry over the basket's rim only the thermos' lid goes above the cut, for under a second.

convert.py crops the training images with crop(); serve.py crops what the robot's bridge (or eval_mj.py) sends, as the
checkpoint's vla_image.json (spec()) says; the bridge sends the whole image.
"""
from __future__ import annotations

import numpy as np

SOURCE_HW = (400, 640)
CROP_TBLR = (150, 400, 0, 640)  # top, bottom, left, right (pixels of the 640 x 400 image)


def spec() -> dict:
    return {"camera": "OAK-D W colour, 640 x 400", "source_hw": list(SOURCE_HW), "crop_tblr": list(CROP_TBLR)}


def crop(img: np.ndarray, spec_: dict | None = None) -> np.ndarray:
    """img [..., H, W, C] at the source size -> the policy's view."""
    s = spec_ or spec()
    h, w = img.shape[-3], img.shape[-2]
    if [h, w] != list(s["source_hw"]):
        raise ValueError(f"image {w}x{h}, expected {s['source_hw'][1]}x{s['source_hw'][0]} ({s['camera']})")
    t, b, l, r = s["crop_tblr"]
    return img[..., t:b, l:r, :]


def shade_outside(img: np.ndarray, spec_: dict | None = None, keep: float = 0.45) -> np.ndarray:
    """For review videos: the full image with what the policy does not see darkened."""
    s = spec_ or spec()
    t, b, l, r = s["crop_tblr"]
    out = img.astype(np.float32) * keep
    out[t:b, l:r] = img[t:b, l:r]
    return out.astype(np.uint8)
