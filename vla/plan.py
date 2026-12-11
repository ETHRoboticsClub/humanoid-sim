"""Scripted whole-body references for gen_mj.py, in the pelvis frame at SONIC's working height: the right Dex3 hand
picks the thermos with the handshake grip of real2sim/sim/pick_plan.py (the one that picked it 3 of 3 in Isaac), carries
it over the basket and lets go; or pushes the empty basket to the left with the open palm on its right side.

A plan is a joint target per 20 ms tick for every SONIC joint (the waist's yaw and pitch and the right arm from inverse
kinematics, the rest held at SONIC's defaults) and per hand, and judges its own outcome from the objects' final poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from kinematics import FrameIK, transform
from pick_plan import ARM_JOINTS, HAND_OPEN, PALM_LINK, Grip, grip_rotation, quintic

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
    worst = [0.0, 0.0, ""]  # position and rotation error, and the phase of the worst position error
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
            if pe > worst[0]:
                worst[2] = name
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


# The pick's knobs (gen_mj.py --plan-opts overrides them): the thermos' axis in the palm's tool frame (along the
# fingers, off the palm), the grip's height on it, how far above it the hand starts down, the close and squeeze times,
# the closed hand, and the approach's wobble: with probability wobble_p the hand arrives above the thermos up to
# wobble_m off in a random direction and corrects on the way down, so the data shows the correction a policy needs.
# The closed hand drives each finger to its joint limit: the drives' P gain then squeezes harder than pick_plan.py's
# targets (15 of 21 picks against 11 of 18 in the 12-11 sweep, both with elliptic friction).
PICK = dict(palm_x=0.10, palm_y=0.06, height=0.14, approach=0.18, close_s=1.0, squeeze_s=0.5,
            closed=(0.0, -1.047, -1.745, 1.571, 1.745, 1.571, 1.745), wobble_m=0.03, wobble_p=0.5)


def plan_pick(urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    o = {**PICK, **(opts or {})}
    th, bk = objs["thermos"], objs["basket"]
    o_bk = cfg["objects"]["basket"]
    # Higher than the Isaac pick's 9 cm and the fingers tipped down: at half a metre the arm then reaches the thermos
    # with a lean of about 0.1 rad instead of 0.25 (plan_sweep.py), and the grip is near its centre of mass.
    grip = Grip(point_in_palm=(o["palm_x"], o["palm_y"] + rng.uniform(-0.005, 0.005), 0.0),
                yaw_rad=-0.3 + rng.uniform(-0.1, 0.1), pitch_rad=rng.uniform(0.15, 0.3),
                height_m=o["height"] + rng.uniform(-0.01, 0.01), approach_m=o["approach"],
                lift_m=o_bk["rim_m"] + 0.04 + rng.uniform(0.0, 0.03))
    R = grip_rotation(grip)
    base = th[:3, 3]
    delta = np.zeros(3)
    if o["wobble_m"] > 0 and rng.random() < o["wobble_p"]:
        a, r = rng.uniform(0.0, 2 * math.pi), o["wobble_m"] * rng.uniform(0.4, 1.0)
        delta = np.array([r * math.cos(a), r * math.sin(a), 0.0])

    def wob(s):  # the arrival's offset left at the descent's progress s: all of it at first, none from 0.45 on
        return delta * (1.0 - quintic(float(np.clip((s - 0.1) / 0.35, 0.0, 1.0))))
    # the drop: over the basket's near half, the thermos' foot a few cm over the rim. Not nearer the robot: the thermos
    # would come close to the ZED. Not over the middle: out of the arm's reach (40 of 45 plans refused).
    corners = np.array(o_bk["rim_corners_local"])
    local = np.array([corners[:, 0].mean() - 0.18 * np.ptp(corners[:, 0]), corners[:, 1].mean() + rng.uniform(-0.03, 0.02)])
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
            return tool(base + delta, grip.approach_m)
        if name in ("settle", "reach", "home"):
            return None
        if name == "descend":
            return tool(base + wob(s), grip.approach_m * (1 - s))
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
        if name == "retreat":  # the open hand out to the right, clear of the basket before it swings home; never up
            return tool(over + np.array([-0.05 * s, -0.20 * s, 0.0]), release_dz + 0.02 * s)
        raise KeyError(name)

    ho, hc = np.array(HAND_OPEN), np.array(o["closed"])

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
    phases = [("settle", 0.6), ("reach", sp(1.8, 2.4)), ("descend", sp(1.3, 1.7)), ("close", o["close_s"]),
              ("squeeze", o["squeeze_s"]),
              ("lift", sp(1.3, 1.7)), ("carry", sp(1.8, 2.4)), ("lower", 0.8), ("open", 0.6), ("retreat", 1.2),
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
                drop_pelvis=np.round(drop, 3).tolist(), thermos_pelvis=np.round(base, 3).tolist(),
                wobble_m=np.round(delta, 3).tolist(), opts={k: v for k, v in o.items() if k in (opts or {})}, tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def plan_push_basket(urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    """The open right palm flat on the empty basket's right side wall, pushing it 10-16 cm to the left (+y)."""
    bk = objs["basket"]
    o_bk = cfg["objects"]["basket"]
    foot, rim = np.array(o_bk["foot_corners_local"]), np.array(o_bk["rim_corners_local"])
    # the right side wall: the foot's and the rim's edges with the lowest y (the basket's frame is the room's, turned)
    fi, ri = np.argsort(foot[:, 1])[:2], np.argsort(rim[:, 1])[:2]
    # the contact's height above the table (the rim is 0.225 m up): low, so that even with friction 1 the push slides
    # the basket instead of tipping it (friction x height below the foot's half-width, 0.11 m)
    h = rng.uniform(0.07, 0.10)
    f_mid, r_mid = foot[fi].mean(0), rim[ri].mean(0)
    edge = foot[fi[1]] - foot[fi[0]]
    along = edge / np.linalg.norm(edge)
    inward = np.array([-along[1], along[0]])
    if inward @ (foot.mean(0) - f_mid) < 0:
        inward = -inward
    if (bk[:3, :2] @ along)[0] > 0:  # along the wall towards the robot: its near end is in the arm's reach
        along = -along
    local = f_mid + (r_mid - f_mid) * h / o_bk["rim_m"] + along * rng.uniform(0.10, 0.14)
    wall = (bk @ np.r_[local, h, 1.0])[:3]
    n_in = bk[:3, :2] @ inward
    n_in[2] = 0.0
    n_in /= np.linalg.norm(n_in)
    # the palm faces the wall: the handshake grip's palm faces +y, turned to the wall's normal; the fingers level-ish
    grip = Grip(point_in_palm=(0.07, 0.025, 0.0), yaw_rad=math.atan2(n_in[1], n_in[0]) - math.pi / 2 + rng.uniform(-0.08, 0.08),
                pitch_rad=rng.uniform(0.05, 0.25), height_m=0.0, approach_m=0.12)
    R = grip_rotation(grip)
    gap = 0.07
    push = rng.uniform(0.09, 0.14)
    start = wall - n_in * gap
    end = wall + n_in * push

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, dz]))

    def tool_at(name, s):
        if name == "__first__":
            return tool(start, grip.approach_m)
        if name in ("settle", "reach", "home"):
            return None
        if name == "descend":
            return tool(start, grip.approach_m * (1 - s))
        if name == "push":
            return tool(start + (end - start) * s, 0.0)
        if name == "back":
            return tool(end - n_in * 0.06 * s, 0.0)
        if name == "lift":
            return tool(end - n_in * 0.06, 0.12 * s)
        raise KeyError(name)

    ho = np.array(HAND_OPEN)
    hand_at = lambda name, s: ho * s if name == "settle" else (ho * (1 - s) if name == "home" else ho)  # noqa: E731
    sp = lambda a, b: rng.uniform(a, b)  # noqa: E731
    phases = [("settle", 0.6), ("reach", sp(1.8, 2.4)), ("descend", sp(1.2, 1.6)), ("push", sp(2.0, 2.6)),
              ("back", 0.5), ("lift", 0.8), ("home", sp(1.6, 2.0))]
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip)
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad in {worst[2]} (wall {np.round(wall, 3).tolist()})")

    def judge(final, placed, z_min):
        if z_min < 0.55:
            return False, "fell"
        b0, b1 = placed["basket"], final["basket"]
        d = b1[:3] - b0[:3, 3]
        up = _quat_R(b1[3:])[:, 2]
        if up[2] < math.cos(math.radians(15)):
            return False, "basket tipped"
        if d[2] < -0.05:
            return False, "basket fell off the table"
        if d[1] < 0.06:
            return False, f"basket moved {d[1]:+.3f} m left"
        if abs(d[0]) > 0.08:
            return False, f"basket went {d[0]:+.3f} m forward/back"
        return True, f"basket {d[1]:.3f} m left"

    info = dict(grip=dict(yaw_rad=round(grip.yaw_rad, 3), pitch_rad=round(grip.pitch_rad, 3)), contact_h_m=round(h, 3),
                push_m=round(push, 3), wall_pelvis=np.round(wall, 3).tolist(), ik_error=[round(worst[0], 4), round(worst[1], 3)],
                phases=[(a, round(b, 2)) for a, b in phases], tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


PLANS = {"pick": plan_pick, "push_basket": plan_push_basket}


def plan_episode(task, urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    return PLANS[task](urdf, home, objs, cfg, rng, names, opts)
