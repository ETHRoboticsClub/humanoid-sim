"""Out-of-distribution checks for the closed-loop evaluation (eval_mj.py --ood NAME): what the robot's head camera, its
mount, the table or the instruction may do on the robot that the training episodes never did, and where the robot, the
thermos and the basket may stand when people place them by eye (the placement conditions, below CONDITIONS).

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

# Where the robot and the things stand. Their marks are the middle of the pick's training draws (scene.json: the stance's
# pelvis_xy_m square to the table, the objects' xy_m and yaw_rad); in the robot's frame at its mark (x ahead, y left):
# the pelvis 0.40 m from the table's edge, the thermos 0.54 m ahead and 0.17 m right, the basket's middle 0.64 m ahead
# and 0.11 m left. A placement condition puts one of them off its mark, in that frame: the robot further back from the
# edge, to its left or turned to its left; a thing further from the robot, to the robot's left or turned to its left. The
# others stay where they are; a turned basket is slid clear of the table's edge and the thermos, as a person would. Every
# episode also scatters all three as placing them by eye would (EYE, uniform), and draws the physics, the instruction
# and the thermos' look as the plain evaluation does.
# For scale, the training draws (scene.json, then kept where the scripted arm can do the pick): the stance +-6 cm to and
# from the table, +-15 cm sideways, +-15 deg; the thermos +-10 cm by +-12 cm (0.47-0.64 m ahead, 0.28 m right to 0.05 m
# left), the basket +-8 cm by +-10 cm and +-30 deg.
EYE = dict(robot_m=0.02, robot_deg=3.0, thing_m=0.02, basket_deg=5.0)
PLACES = {  # key: unit, the values, what + means
    "robot_back": ("cm", (-8, -4, 4, 8, 12), "the robot further back from the table's edge (mark: pelvis 40 cm from it)"),
    "robot_left": ("cm", (-20, -10, 10, 20), "the robot to its left along the table"),
    "robot_turn": ("deg", (-30, -20, -10, 10, 20, 30), "the robot turned to its left"),
    "thermos_far": ("cm", (-6, 6, 12, 18), "the thermos further from the robot"),
    "thermos_left": ("cm", (-10, 5), "the thermos to the robot's left, toward the basket"),  # 12 cm right: the table ends
    "basket_far": ("cm", (5, 10, 20), "the basket further from the robot"),
    "basket_left": ("cm", (-5, 10, 20), "the basket to the robot's left, away from the thermos"),
    "basket_turn": ("deg", (-60, -30, 30, 60, 90, 180), "the basket turned to the robot's left"),
}
CONDITIONS["at_marks"] = dict(about="the robot, the thermos and the basket at their marks, placed by eye", place={})
for _k, (_unit, _values, _what) in PLACES.items():
    for _v in _values:
        CONDITIONS[f"{_k}{_v:+d}"] = dict(about=f"{_what}: {_v:+d} {_unit}", place={_k: _v})


# The marks to put down on the floor and the table for a run on the robot: the middle of what the training episodes kept
# (400 draws: the pelvis 0.37 m from the table's edge, the thermos 0.51 m ahead and 0.22 m right of it, the basket's
# middle 0.62 m ahead and 0.08 m left, turned 10 deg to the right), placed by eye.
CONDITIONS["at_tape"] = dict(about="the robot and the things at the middle of the training episodes, placed by eye", place=dict(
    robot_back=-4.3, robot_left=3.0, basket_far=1.0, basket_turn=-10.0))

# Stand-ins for the basket at the tape marks (12-21: the real one went missing). Only the look changes: the physics keep
# the basket, so a drop counts where the basket would catch it (render.py's ZedView.stand_in).
CARDBOARD = (0.62, 0.47, 0.31)
BOX_M = (0.42, 0.29, 0.22)  # the basket's top is 43 x 29.5 cm, its foot 36 x 22, 22.5 cm high
for _name, _about, _as in (
    ("tape_cardboard_box", "an open cardboard box 42 x 29 x 22 cm instead of the basket", dict(kind="box", rgb=CARDBOARD, size=BOX_M)),
    ("tape_orange_box", "an open box of the basket's orange, 42 x 29 x 22 cm, instead of it", dict(kind="box", rgb="basket", size=BOX_M)),
    ("tape_brown_basket", "the basket coloured like cardboard (its own shape)", dict(kind="paint", rgb=CARDBOARD)),
    ("tape_no_basket", "no basket seen (the physics keep it)", dict(kind="hide")),
):
    CONDITIONS[_name] = dict(about=f"at the tape marks, {_about}", place=dict(CONDITIONS["at_tape"]["place"]),
                             look=dict(basket_as=_as))


# Boxes of other sizes in the basket's place (12-21: "smaller, bigger, longer"), [along the basket's long side, across it,
# height] m; the long side runs away from the robot. Unlike the stand-ins above these have their own walls in the physics
# (box_geometry), and the check is the box's outline.
BOXES = {
    "box_basket_size": (0.42, 0.29, 0.22), "box_small": (0.30, 0.21, 0.15), "box_tiny": (0.20, 0.15, 0.10),
    "box_big": (0.55, 0.38, 0.30), "box_long": (0.60, 0.25, 0.20), "box_tray": (0.42, 0.29, 0.08),
    "box_tall": (0.42, 0.29, 0.35), "box_wide": (0.29, 0.42, 0.22),
}
for _name, _size in BOXES.items():
    CONDITIONS[_name] = dict(about=f"at the tape marks, an open cardboard box {100 * _size[0]:.0f} x {100 * _size[1]:.0f} x "
                             f"{100 * _size[2]:.0f} cm instead of the basket (its own walls)", place=dict(CONDITIONS["at_tape"]["place"]),
                             look=dict(basket_as=dict(kind="box", rgb=CARDBOARD, size=_size)))


def box_geometry(cfg: dict, size, wall_m: float = 0.005):
    """(scene.json with the basket's outline and height those of an open box of size [x, y, height] m, the box's collision
    pieces as gen_mj.Scene takes them: its floor and four walls, each 8 corners). The box stands on the basket's middle,
    turned as its rim (render.py's ZedView.stand_in draws it there)."""
    import copy

    lx, ly, h = (float(v) for v in size)
    o = cfg["objects"]["basket"]
    rim = np.array(o["rim_corners_local"])
    c = rim.mean(0)
    yaw = math.atan2(*(rim[0] - rim[1])[::-1])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    corners = np.array([[lx / 2, ly / 2], [-lx / 2, ly / 2], [-lx / 2, -ly / 2], [lx / 2, -ly / 2]]) @ R.T + c

    def slab(x0, x1, y0, y1, z0, z1):
        p = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        p[:, :2] = p[:, :2] @ R.T + c
        return p

    pieces = [slab(-lx / 2, lx / 2, -ly / 2, ly / 2, 0.0, wall_m)]
    for s in (-1.0, 1.0):
        pieces.append(slab(s * lx / 2 - (s > 0) * wall_m, s * lx / 2 + (s < 0) * wall_m, -ly / 2, ly / 2, 0.0, h))
        pieces.append(slab(-lx / 2, lx / 2, s * ly / 2 - (s > 0) * wall_m, s * ly / 2 + (s < 0) * wall_m, 0.0, h))
    out = copy.deepcopy(cfg)
    ob = out["objects"]["basket"]
    ob["rim_corners_local"] = corners.round(4).tolist()
    ob["foot_corners_local"] = corners.round(4).tolist()
    ob["rim_m"] = h
    return out, {"points": np.concatenate(pieces), "counts": np.full(len(pieces), 8)}


def place_scene(cfg: dict, place: dict, rng: np.random.Generator, tries: int = 200, eye_scale: dict | None = None):
    """The pick's scene of a placement condition, as scene.draw_scene's: (the stance's yaw rad, room_from_robot [4x4],
    name -> (xy, yaw) in the room, name -> room pose [4x4])."""
    from scene import _gap_m, _on_table, yaw_R

    task, h = cfg["tasks"]["pick"], cfg["stance"]["heading_rad"]
    ahead, left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    off = lambda k: place.get(k, 0.0)  # noqa: E731
    for _ in range(tries):
        E = {**EYE, **(eye_scale or {})}
        eye = lambda k: float(rng.uniform(-E[k], E[k]))  # noqa: E731
        yaw = math.radians(off("robot_turn") + eye("robot_deg"))
        rfr = np.eye(4)
        rfr[:3, :3] = yaw_R(h + yaw)
        rfr[:2, 3] = (np.array(task["pelvis_xy_m"]) - ahead * (off("robot_back") / 100 + eye("robot_m"))
                      + left * (off("robot_left") / 100 + eye("robot_m")))
        placed = {}
        for n in ("thermos", "basket"):
            spot = task["objects"][n]
            xy = (np.array(spot["xy_m"]) + ahead * (off(f"{n}_far") / 100 + eye("thing_m"))
                  + left * (off(f"{n}_left") / 100 + eye("thing_m")))
            turn = off(f"{n}_turn") + (eye("basket_deg") if n == "basket" else 0.0)
            placed[n] = (xy, spot.get("yaw_rad", 0.0) + math.radians(turn))
        if "basket_turn" in place:  # turned, a corner may hang over the front edge or reach the thermos: a person slides
            for _ in range(15):  # the basket back onto the table, then to the robot's left until it is as clear of the
                if _on_table(cfg, {"basket": placed["basket"]}):  # thermos as the training's draws keep it (5 cm)
                    break
                placed["basket"] = (placed["basket"][0] + 0.01 * ahead, placed["basket"][1])
            for _ in range(15):
                if _gap_m(cfg, placed) >= 0.05:
                    break
                placed["basket"] = (placed["basket"][0] + 0.01 * left, placed["basket"][1])
        if _on_table(cfg, placed) and _gap_m(cfg, placed) >= 0.01:
            break
    else:
        raise RuntimeError(f"no placement {place} keeps the thermos and the basket on the table and apart")
    poses = {}
    for n, (xy, a) in placed.items():
        T = np.eye(4)
        T[:3, :3] = yaw_R(a)
        T[:3, 3] = [xy[0], xy[1], cfg["table"]["top_m"] + cfg["objects"][n]["base_above_top_m"] + 0.001]
        poses[n] = T
    return yaw, rfr, placed, poses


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
