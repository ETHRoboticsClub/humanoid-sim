"""The draw of an episode's scene (pure numpy, for gen_mj.py and eval_mj.py): where the robot stands at the table and
where the task's objects are, each as scene.json's ranges say, drawn again while an object would leave the table, the
thermos would stand within a few centimetres of the basket's rim, or the scripted arm could not do the task from there
(`feasible`, gen_mj.py's plan from a standing pelvis). The ranges are wider than the arm reaches; the plan check keeps
the draws it does, so the data covers all of the arm's reach and much more of the table and the room around it.
An object may also have a `robot_zone` (x_m, y_m, yaw_deg ranges in the robot's frame): where the scripted demonstration
works in physics too. The plan check passes some places where the grasp then slips or the arm meets the body (the first
v4 batch: thermos nearer than 0.47 m or further right than -0.28 m slipped or fell in 29 of 41 picks)."""

from __future__ import annotations

import math

import numpy as np


def yaw_R(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _outline(cfg: dict, name: str, xy: np.ndarray, a: float, key: str) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(cfg["objects"][name][key]) @ np.array([[c, s], [-s, c]]) + xy


def _gap_m(cfg: dict, placed: dict) -> float:
    """Least distance from the thermos' side to the basket's rim outline (negative inside it), from above."""
    (txy, _), (bxy, ba) = placed["thermos"], placed["basket"]
    rim = _outline(cfg, "basket", bxy, ba, "rim_corners_local")
    d = min(float(np.linalg.norm(txy - (p + np.clip(np.dot(txy - p, q - p) / np.dot(q - p, q - p), 0, 1) * (q - p))))
            for p, q in zip(rim, np.roll(rim, -1, axis=0)))
    e = np.roll(rim, -1, axis=0) - rim
    cross = e[:, 0] * (txy[1] - rim[:, 1]) - e[:, 1] * (txy[0] - rim[:, 0])
    inside = bool(np.all(cross > 0) or np.all(cross < 0))
    return (-d if inside else d) - cfg["objects"]["thermos"]["radius_m"]


def _on_table(cfg: dict, placed: dict, margin_m: float = 0.02) -> bool:
    """Every object's footprint (the thermos' circle, the basket's foot) margin_m inside the table's top."""
    (cx, cy), (hx, hy) = cfg["table"]["center_xy_m"], cfg["table"]["half_xy_m"]
    for name, (xy, a) in placed.items():
        o = cfg["objects"][name]
        pts, r = (xy[None], o["radius_m"]) if "radius_m" in o else (_outline(cfg, name, xy, a, "foot_corners_local"), 0.0)
        if np.any(np.abs(pts[:, 0] - cx) > hx - margin_m - r) or np.any(np.abs(pts[:, 1] - cy) > hy - margin_m - r):
            return False
    return True


def thermos_spin_deg(rng, assets_dir) -> float:
    """How far the thermos' look is turned about its axis: within the range object_splat.py found its trained splat
    good from the robot's side (its spin_deg), else anywhere."""
    from pathlib import Path
    p = Path(assets_dir) / "thermos_splat.npz"
    lo, hi = np.load(p)["spin_deg"] if p.exists() else (-180.0, 180.0)
    return float(rng.uniform(lo, hi))


def _in_zone(zone: dict | None, T: np.ndarray) -> bool:
    if not zone:
        return True
    v = {"x_m": T[0, 3], "y_m": T[1, 3], "yaw_deg": math.degrees(math.atan2(T[1, 0], T[0, 0]))}
    return all(lo <= v[k] <= hi for k, (lo, hi) in zone.items())


def draw_objects(cfg: dict, task: dict, rng, gap_m: float = 0.05, tries: int = 200) -> dict:
    """name -> (xy [2], yaw rad) in the room for the task's objects."""
    for _ in range(tries):
        placed = {}
        for name, spot in task["objects"].items():
            xy = np.array(spot["xy_m"]) + rng.uniform(-1, 1, 2) * np.array(spot["jitter_m"])
            a = spot.get("yaw_rad", 0.0) + math.radians(rng.uniform(-1, 1) * spot.get("yaw_jitter_deg", 0.0))
            placed[name] = (xy, a)
        if _on_table(cfg, placed) and (not {"thermos", "basket"} <= placed.keys() or _gap_m(cfg, placed) >= gap_m):
            return placed
    raise RuntimeError(f"no draw of {list(task['objects'])} stays on the table and keeps the thermos {gap_m} m from the basket")


def draw_scene(cfg: dict, task_name: str, rng, feasible=None, walk: bool = False, tries: int = 3000):
    """(stance yaw rad, stance offset [2], room_from_robot [4x4], objects name -> (xy, yaw), objects name -> room pose
    [4x4], draws taken). feasible(room_from_robot, poses) -> bool, or None to take the first draw."""
    st, task = cfg["stance"], cfg["tasks"][task_name]
    for i in range(tries):
        yaw = math.radians(rng.uniform(-st["yaw_deg"], st["yaw_deg"]))
        xr = st["x_m"] if isinstance(st["x_m"], (list, tuple)) else (-st["x_m"], st["x_m"])  # + is toward the table
        off = np.array([rng.uniform(*xr), rng.uniform(-st["y_m"], st["y_m"])])
        if walk:  # where the walk stops varies the stance by itself
            yaw, off = 0.0, np.zeros(2)
        rfr = np.eye(4)
        rfr[:3, :3] = yaw_R(st["heading_rad"] + yaw)
        rfr[:2, 3] = np.array(task["pelvis_xy_m"]) + off
        placed = draw_objects(cfg, task, rng)
        poses = {}
        for name, (xy, a) in placed.items():
            T = np.eye(4)
            T[:3, :3] = yaw_R(a)
            T[:3, 3] = [xy[0], xy[1], cfg["table"]["top_m"] + cfg["objects"][name]["base_above_top_m"] + 0.001]
            poses[name] = T
        robot_from_room = np.linalg.inv(rfr)
        if not all(_in_zone(task["objects"][n].get("robot_zone"), robot_from_room @ T) for n, T in poses.items()):
            continue
        if feasible is None or feasible(rfr, poses):
            return yaw, off, rfr, placed, poses, i + 1
    raise RuntimeError(f"no feasible {task_name} scene in {tries} draws")
