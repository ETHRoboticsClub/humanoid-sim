"""Scripted whole-body references for gen_mj.py, in the pelvis frame at SONIC's working height: the right Dex3 hand
picks the thermos with the handshake grip of real2sim/sim/pick_plan.py (the one that picked it 3 of 3 in Isaac), carries
it over the basket and lets go; or pushes the glue stick to the left with the side of the open hand.

A plan is a joint target per 20 ms tick for every SONIC joint (the waist's yaw and pitch and the right arm from inverse
kinematics, the rest held at SONIC's defaults) and per hand, and judges its own outcome from the objects' final poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from kinematics import FrameIK, transform
from pick_plan import ARM_JOINTS, HAND_CLOSED, HAND_OPEN, PALM_LINK, Grip, grip_rotation, quintic

HZ = 50
# The arm does the reaching: a forward lean of the torso sends SONIC's hips back (10 cm at 0.45 rad, the first runs), and
# the hand with them. The waist's pitch is costly in the IK and capped.
WAIST_COST = {"waist_yaw_joint": 6.0, "waist_pitch_joint": 8.0}
WAIST_PITCH_MAX = 0.2
# SONIC's tracking of the hand, measured on this plant (gen_mj.py --task pick, the first runs): it holds the palm this
# far from the planned one (m, pelvis frame), so the plan aims that much the other way.
TRACK_BIAS = np.zeros(3)


@dataclass
class Plan:
    ok: bool
    why: str = ""
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    body: dict = field(default_factory=dict)
    hand: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    judge: object = None
    tools: list = field(default_factory=list)  # per tick: the tool's target (4x4, planning frame) or None (joint moves)
    ik: object = None
    rest: dict = field(default_factory=dict)

    def replan(self, k0: int, k1: int, corr: np.ndarray, q_now: dict) -> None:
        """Re-solve ticks k0..k1 (those with a tool target) with every target moved by ``corr`` (the planning frame in
        the pelvis's present frame), seeded from ``q_now``: closes the loop on where SONIC's hips went."""
        seed = dict(self.rest)
        seed.update(q_now)
        for k in range(k0, min(k1, len(self.tools))):
            T = self.tools[k]
            if T is None:
                continue
            q, pe, re = self.ik.solve(corr @ T, seed, rest=self.rest, weights=WAIST_COST)
            seed = q
            for j in ARM_JOINTS:
                self.body[j][k] = q[j]


def _segments(phases: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    out, t = [], 0.0
    for name, d in phases:
        out.append((name, t, t + d))
        t += d
    return out


def _play(urdf, home, names, phases, tool_at, hand_at, grip, rng_rest=None):
    """Targets per tick: the tool (grip point in the palm) along tool_at(phase, s), the right hand along hand_at."""
    ik = FrameIK(urdf, PALM_LINK, ARM_JOINTS, tool=transform(p=grip.point_in_palm))
    rest = dict(home)
    seed = dict(home)
    segs = _segments(phases)
    total = segs[-1][2]
    n = int(round(total * HZ)) + 1
    worst = [0.0, 0.0]
    arm, hands, tags, tools = [], [], [], []
    start = np.array([home[j] for j in ARM_JOINTS])
    first = None
    last_arm = start
    for k in range(n):
        t = k / HZ
        name, t0, t1 = next(((a, b, c) for a, b, c in segs if b <= t < c), segs[-1])
        s = quintic((t - t0) / max(t1 - t0, 1e-9))
        target = tool_at(name, s)
        if target is None:  # joint-space move from home to the first tool pose (or back)
            if first is None:
                first_tool = tool_at("__first__", 0.0)
                q1, pe, re = ik.solve(first_tool, dict(home), rest=rest, weights=WAIST_COST)
                first = np.array([q1[j] for j in ARM_JOINTS])
                seed = q1
            back = name.startswith("home")
            a = (start + (first - start) * s) if not back else (last_arm + (start - last_arm) * s)
            q = dict(seed)
            q.update(zip(ARM_JOINTS, a))
        else:
            q, pe, re = ik.solve(target, seed, rest=rest, weights=WAIST_COST)
            if q["waist_pitch_joint"] > WAIST_PITCH_MAX:
                pe = max(pe, 0.02 + q["waist_pitch_joint"] - WAIST_PITCH_MAX)  # a plan that needs more lean is refused
            worst[0], worst[1] = max(worst[0], pe), max(worst[1], re)
            seed = q
            last_arm = np.array([q[j] for j in ARM_JOINTS])
        arm.append([q[j] for j in ARM_JOINTS])
        hands.append(hand_at(name, s))
        tags.append(name)
        tools.append(target)
    arm = np.array(arm)
    body = {j: np.full(n, home[j]) for j in names}
    for c, j in enumerate(ARM_JOINTS):
        body[j] = _smooth(arm[:, c])
    hand_r = np.array(hands)
    return np.arange(n) / HZ, body, {"left": np.zeros((n, 7)), "right": hand_r}, worst, tags, tools, ik, rest


def _smooth(v: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.concatenate([np.full(r, v[0]), v, np.full(r, v[-1])]), k, mode="valid")


def _yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def plan_pick(urdf, home, objs, cfg, rng, names) -> Plan:
    th, bk = objs["thermos"], objs["basket"]
    o_bk = cfg["objects"]["basket"]
    # Higher than the Isaac pick's 9 cm and the fingers tipped down: at half a metre the arm then reaches the thermos
    # with a lean of about 0.1 rad instead of 0.25 (plan_sweep.py), and the grip is near its centre of mass.
    grip = Grip(point_in_palm=(0.10, 0.06 + rng.uniform(-0.005, 0.005), 0.0), yaw_rad=-0.3 + rng.uniform(-0.1, 0.1),
                pitch_rad=rng.uniform(0.15, 0.3), height_m=0.14 + rng.uniform(-0.01, 0.01), approach_m=0.18,
                lift_m=o_bk["rim_m"] + 0.05 + rng.uniform(0.0, 0.03))
    R = grip_rotation(grip)
    base = th[:3, 3]
    # the drop: over the basket's near half (towards the robot), the thermos' foot a few cm over the rim
    corners = np.array(o_bk["rim_corners_local"])
    local = np.array([corners[:, 0].mean() - 0.25 * np.ptp(corners[:, 0]), corners[:, 1].mean() + rng.uniform(-0.03, 0.02)])
    drop = (bk @ np.r_[local, 0.0, 1.0])[:3]
    carry_dz = grip.lift_m
    release_dz = o_bk["rim_m"] + 0.02 + rng.uniform(0.0, 0.02)
    bias = TRACK_BIAS

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, grip.height_m + dz]) - bias)

    over = drop.copy()
    over[2] = base[2]

    def tool_at(name, s):
        if name == "__first__":
            return tool(base, grip.approach_m)
        if name in ("settle", "reach", "home"):
            return None
        if name == "descend":
            return tool(base, grip.approach_m * (1 - s))
        if name in ("close", "squeeze"):
            return tool(base, 0.0)
        if name == "lift":
            return tool(base, carry_dz * s)
        if name == "carry":
            return tool(base + (over - base) * s, carry_dz)
        if name == "lower":
            return tool(over, carry_dz + (release_dz - carry_dz) * s)
        if name == "open":
            return tool(over, release_dz)
        if name == "retreat":
            return tool(over + np.array([-0.06 * s, -0.03 * s, 0.0]), release_dz + 0.10 * s)
        raise KeyError(name)

    ho, hc = np.array(HAND_OPEN), np.array(HAND_CLOSED)

    def hand_at(name, s):
        if name == "settle":
            return ho * s
        if name in ("reach", "descend"):
            return ho
        if name == "close":
            return ho + (hc - ho) * s
        if name in ("squeeze", "lift", "carry", "lower"):
            return hc
        if name == "open":
            return hc + (ho - hc) * s
        if name == "retreat":
            return ho
        return ho * (1 - s)

    sp = lambda a, b: rng.uniform(a, b)  # noqa: E731
    phases = [("settle", 0.6), ("reach", sp(1.8, 2.4)), ("descend", sp(1.3, 1.7)), ("close", 1.0), ("squeeze", 0.5),
              ("lift", sp(1.3, 1.7)), ("carry", sp(1.8, 2.4)), ("lower", 0.8), ("open", 0.6), ("retreat", 0.8),
              ("home", sp(1.6, 2.0))]
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip)
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad")
    rim = np.array(o_bk["rim_corners_local"])

    def judge(final, placed, z_min):
        if z_min < 0.55:
            return False, "fell"
        p = final["thermos"][:3]
        B = placed["basket"]
        bq = final["basket"]
        # the basket's pose at the end (it may be nudged): its centre and yaw
        Rb = _quat_R(bq[3:])
        loc = Rb.T @ (p - bq[:3])
        inside = (rim[:, 0].min() + 0.02 < loc[0] < rim[:, 0].max() - 0.02) and (rim[:, 1].min() + 0.02 < loc[1] < rim[:, 1].max() - 0.02)
        if not inside:
            return False, f"thermos not over the basket ({loc[0]:+.2f}, {loc[1]:+.2f})"
        if p[2] - bq[2] > 0.20:
            return False, "thermos above the rim"
        if np.linalg.norm(bq[:2] - B[:2, 3]) > 0.08:
            return False, "basket pushed away"
        return True, "in the basket"

    info = dict(grip=dict(point_in_palm=list(grip.point_in_palm), yaw_rad=round(grip.yaw_rad, 3),
                          pitch_rad=round(grip.pitch_rad, 3), height_m=round(grip.height_m, 3), lift_m=round(grip.lift_m, 3)),
                ik_error=[round(worst[0], 4), round(worst[1], 3)], phases=[(a, round(b, 2)) for a, b in phases],
                drop_pelvis=np.round(drop, 3).tolist(), thermos_pelvis=np.round(base, 3).tolist(), tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def plan_push(urdf, home, objs, cfg, rng, names) -> Plan:
    base = objs["glue"][:3, 3]
    # the open fingers (the palm faces +y in the handshake grip), tipped well down so their ends reach the table with
    # little lean, sweep the glue to the left (+y) (push_sweep.py)
    grip = Grip(point_in_palm=(0.155, 0.02, 0.0), yaw_rad=rng.uniform(-0.1, 0.1), pitch_rad=rng.uniform(0.55, 0.75),
                height_m=0.033 + rng.uniform(-0.004, 0.006), approach_m=0.14)
    R = grip_rotation(grip)
    push = rng.uniform(0.12, 0.17)
    start = base + np.array([rng.uniform(-0.015, 0.015), -0.065, 0.0])
    end = start + np.array([0.0, push + 0.045, 0.0])
    bias = TRACK_BIAS

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, grip.height_m + dz]) - bias)

    def tool_at(name, s):
        if name == "__first__":
            return tool(start, grip.approach_m)
        if name in ("settle", "reach", "home"):
            return None
        if name == "descend":
            return tool(start, grip.approach_m * (1 - s))
        if name == "sweep":
            return tool(start + (end - start) * s, 0.0)
        if name == "back":
            return tool(end - np.array([0.0, 0.04 * s, 0.0]), 0.0)
        if name == "lift":
            return tool(end - np.array([0.0, 0.04, 0.0]), 0.12 * s)
        raise KeyError(name)

    ho = np.array(HAND_OPEN)
    hand_at = lambda name, s: ho * s if name == "settle" else (ho * (1 - s) if name == "home" else ho)  # noqa: E731
    sp = lambda a, b: rng.uniform(a, b)  # noqa: E731
    phases = [("settle", 0.6), ("reach", sp(1.8, 2.4)), ("descend", sp(1.2, 1.6)), ("sweep", sp(1.6, 2.2)),
              ("back", 0.4), ("lift", 0.8), ("home", sp(1.6, 2.0))]
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip)
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad")

    def judge(final, placed, z_min):
        if z_min < 0.55:
            return False, "fell"
        d = final["glue"][:3] - placed["glue"][:3, 3]
        if d[2] < -0.05:
            return False, "glue fell off the table"
        if d[1] < 0.04:
            return False, f"glue moved {d[1]:+.3f} m left"
        if abs(d[0]) > 0.08:
            return False, f"glue went {d[0]:+.3f} m forward/back"
        return True, f"glue {d[1]:.3f} m left"

    info = dict(grip=dict(yaw_rad=round(grip.yaw_rad, 3), pitch_rad=round(grip.pitch_rad, 3), height_m=round(grip.height_m, 3)),
                push_m=round(push, 3), ik_error=[round(worst[0], 4), round(worst[1], 3)],
                phases=[(a, round(b, 2)) for a, b in phases], tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


def plan_episode(task, urdf, home, objs, cfg, rng, names) -> Plan:
    return (plan_pick if task == "pick" else plan_push)(urdf, home, objs, cfg, rng, names)
