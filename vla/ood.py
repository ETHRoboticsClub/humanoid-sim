"""Out-of-distribution checks for the closed-loop evaluation (eval_mj.py --ood NAME): what the robot's head camera, its
mount, the table or the instruction may do on the robot that the training episodes never did.

The image changes are made to the head camera's whole image as the bridge sends it (640 x 400, before serve.py's crop),
in this order: the light (gain, white balance, contrast, colour, a shadow), the optics (a smudge, defocus), the sensor
(noise), the link (JPEG). The camera's and the table's changes go to the renderer (render.py's ZedView, as its look);
the head's pitch, the image's age and the instruction are eval_mj.py's own settings. Everything else, the scenes drawn
included, is as the plain evaluation: the same seed gives the same scenes.

For scale, what the training images were randomized by (render.py): gain 0.92-1.08 and offset +-0.03 per channel,
contrast 0.9-1.1, noise sigma 0.004-0.015, head pitch +-4 deg, camera roll +-2 deg and place sigma 4 mm, the image
1-3 ticks (20 ms) old; the instructions are gen_mj.PROMPTS'.
"""

from __future__ import annotations

import math

import numpy as np

# The table's other things where the phone filmed them (splat_scene.NAMES), at the far end of the table from the task's;
# the tasks hide them.
OTHERS = ("bottle_1", "bottle_2", "bottle_3", "bottle_4", "screwdriver", "glue", "cable")

CONDITIONS = {
    "none": dict(about="as trained"),
    "dark": dict(about="half the light (gain 0.5)", image=dict(gain=0.5)),
    "bright": dict(about="overexposed (gain 1.6, the highlights clip)", image=dict(gain=1.6)),
    "low_contrast": dict(about="contrast 0.5 about mid grey", image=dict(contrast=0.5)),
    "warm": dict(about="warm white balance (red x1.25, blue x0.75)", image=dict(wb=(1.25, 1.0, 0.75))),
    "cool": dict(about="cool white balance (red x0.8, blue x1.25)", image=dict(wb=(0.8, 1.0, 1.25))),
    "gray": dict(about="no colour (greyscale)", image=dict(sat=0.0)),
    "noise": dict(about="sensor noise sigma 0.06 (4x the training's most)", image=dict(noise=0.06)),
    "blur": dict(about="out of focus (Gaussian blur, sigma 2.5 px)", image=dict(blur=2.5)),
    "jpeg": dict(about="JPEG at quality 10", image=dict(jpeg=10)),
    "shadow": dict(about="a soft shadow edge across the view, its dark side at 45 %", image=dict(shadow=0.45)),
    "smudge": dict(about="a smudge on the lens: a milky blur about 140 px across", image=dict(smudge=70.0)),
    "pitch_down": dict(about="the head camera 8 deg further down", head_deg=8.0),
    "pitch_up": dict(about="the head camera 8 deg further up", head_deg=-8.0),
    "roll": dict(about="the head camera rolled 6 deg", look=dict(cam_roll=math.radians(6.0))),
    "clutter": dict(about="the table's other things where they were filmed: 4 bottles, a screwdriver, glue, a cable",
                    look=dict(show=list(OTHERS))),
    "bottles_near": dict(about="two other bottles behind the thermos and the basket (seen only: not in the physics)",
                         look=dict(show=["bottle_1", "bottle_2"],
                                   move={"bottle_1": [0.148, -1.06], "bottle_2": [0.247, -0.763]})),
    "delay": dict(about="the image 120 ms old (6 ticks of 20 ms)", image_delay_ticks=6),
    "prompt": dict(about="an instruction never trained on", prompt="grab the thermos and drop it in the basket"),
}


class Image:
    """One episode's image change (a condition's "image"); rng draws where its shadow and smudge fall, and the noise."""

    def __init__(self, spec: dict | None, rng: np.random.Generator, hw=(400, 640), rows=(150, 400)):
        self.s, self.rng = dict(spec or {}), rng
        h, w = hw
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        self.shade = self.blob = None
        if "shadow" in self.s:  # a straight edge through the policy's view at any angle, 12 px soft
            a = rng.uniform(0.0, 2 * math.pi)
            cu, cv = rng.uniform(160, w - 160), rng.uniform(rows[0] + 40, rows[1] - 40)
            k = 1.0 / (1.0 + np.exp(-((u - cu) * math.cos(a) + (v - cv) * math.sin(a)) / 12.0))
            self.shade = (1.0 - k * (1.0 - self.s["shadow"]))[..., None]
        if "smudge" in self.s:  # in the policy's view; strongest (80 %) at its middle
            cu, cv = rng.uniform(120, w - 120), rng.uniform(rows[0] + 50, rows[1] - 50)
            sig = self.s["smudge"] / 1.6
            self.blob = (0.8 * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * sig * sig)))[..., None]

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """uint8 [H, W, 3] RGB -> the same, changed."""
        s = self.s
        if not s:
            return img
        import cv2

        im = np.asarray(img, np.float32) / 255.0
        if "gain" in s:
            im = im * s["gain"]
        if "wb" in s:
            im = im * np.asarray(s["wb"], np.float32)
        if "contrast" in s:
            im = (im - 0.5) * s["contrast"] + 0.5
        if "sat" in s:
            g = (im @ np.float32([0.299, 0.587, 0.114]))[..., None]
            im = g + s["sat"] * (im - g)
        if self.shade is not None:
            im = im * self.shade
        if self.blob is not None:  # the smear scatters the light: blurred and milky
            im = im + self.blob * (0.55 * cv2.GaussianBlur(im, (0, 0), 10.0) + 0.45 * 0.8 - im)
        if "blur" in s:
            im = cv2.GaussianBlur(im, (0, 0), s["blur"])
        if "noise" in s:
            im = im + self.rng.normal(0.0, s["noise"], im.shape).astype(np.float32)
        out = (np.clip(im, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if "jpeg" in s:
            _, buf = cv2.imencode(".jpg", np.ascontiguousarray(out[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(s["jpeg"])])
            out = np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])
        return out
