"""The draw of a task's objects on the table (pure numpy, for gen_mj.py and eval_mj.py): each spot's place and turn
jittered as scene.json says, drawn again while the thermos would stand within a few centimetres of the basket's rim
(seen from above), so the wider jitter never puts one in or against the other."""

from __future__ import annotations

import math

import numpy as np


def _gap_m(cfg: dict, placed: dict) -> float:
    """Least distance from the thermos' side to the basket's rim outline (negative inside it), from above."""
    (txy, _), (bxy, ba) = placed["thermos"], placed["basket"]
    c, s = math.cos(ba), math.sin(ba)
    rim = np.array(cfg["objects"]["basket"]["rim_corners_local"]) @ np.array([[c, s], [-s, c]]) + bxy
    d = min(float(np.linalg.norm(txy - (p + np.clip(np.dot(txy - p, q - p) / np.dot(q - p, q - p), 0, 1) * (q - p))))
            for p, q in zip(rim, np.roll(rim, -1, axis=0)))
    e = np.roll(rim, -1, axis=0) - rim
    cross = e[:, 0] * (txy[1] - rim[:, 1]) - e[:, 1] * (txy[0] - rim[:, 0])
    inside = bool(np.all(cross > 0) or np.all(cross < 0))
    return (-d if inside else d) - cfg["objects"]["thermos"]["radius_m"]


def draw_objects(cfg: dict, task: dict, rng, gap_m: float = 0.03, tries: int = 100) -> dict:
    """name -> (xy [2], yaw rad) in the room for the task's objects."""
    for _ in range(tries):
        placed = {}
        for name, spot in task["objects"].items():
            xy = np.array(spot["xy_m"]) + rng.uniform(-1, 1, 2) * np.array(spot["jitter_m"])
            a = spot.get("yaw_rad", 0.0) + math.radians(rng.uniform(-1, 1) * spot.get("yaw_jitter_deg", 0.0))
            placed[name] = (xy, a)
        if not {"thermos", "basket"} <= placed.keys() or _gap_m(cfg, placed) >= gap_m:
            return placed
    raise RuntimeError(f"no draw of {list(task['objects'])} keeps the thermos {gap_m} m from the basket")
