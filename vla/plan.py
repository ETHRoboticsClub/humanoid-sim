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

    def replan(self, k0: int, k1: int, corr: np.ndarray, q_now: dict, rot: np.ndarray | None = None) -> None:
        """Re-solve ticks k0..k1 (those with a tool target) with every target moved by ``corr`` (the planning frame in
        the pelvis's present frame), seeded from ``q_now``: closes the loop on where SONIC's hips went. ``rot`` turns
        each target about its own point first (the lift: the held thermos stood up straight)."""
        seed = dict(self.rest)
        seed.update(q_now)
        tags = self.info.get("tags", [])
        k1 = min(k1, len(self.tools))
        new = {j: self.body[j][k0:k1].copy() for j in ARM_JOINTS}
        # the reach and the way home, when planned in joint space, keep their joints (re-solving them pose by pose took
        # another way, the waist swinging 0.5 rad out and back): the correction at the last re-solved tick fades out
        # over their first ROUTE_FADE ticks
        routed = {p for p, kind in self.info.get("routes", {}).items() if kind != "bridge"}
        off, k_off = None, None
        for k in range(k0, k1):
            T = self.tools[k]
            if k < len(tags) and tags[k] in routed:
                if off is None and k > k0:
                    off = {j: new[j][k - 1 - k0] - self.body[j][k - 1] for j in ARM_JOINTS}
                    k_off = k
                if off is not None:
                    w = 1.0 - quintic(min((k - k_off) / ROUTE_FADE, 1.0))
                    for j in ARM_JOINTS:
                        new[j][k - k0] = self.body[j][k] + off[j] * w
                continue
            off = None
            if T is None:
                continue
            transit = k < len(tags) and tags[k] in TRANSIT
            if rot is not None:
                T = T.copy()
                T[:3, :3] = rot @ T[:3, :3]
            q, pe, re = self.ik.solve(corr @ T, seed, rest=self.rest, weights=WAIST_COST, iterations=30 if transit else 200)
            seed = q
            for j in ARM_JOINTS:
                new[j][k - k0] = q[j]
        # into the re-solved arm over 0.2 s and smoothed as the plan was: a correction never steps the targets
        w = np.array([quintic(i / REPLAN_FADE) for i in range(k1 - k0)])
        for j in ARM_JOINTS:
            old = self.body[j][k0:k1]
            self.body[j][k0:k1] = old + (_smooth(new[j], 3.0) - old) * w


ROUTE_FADE = 15  # ticks
REPLAN_FADE = 10  # ticks over which a closed-loop correction (gen_mj.py, every 10 ticks) blends in
CHECK_STRIDE = 10  # a plan check (opts check=True, scene.py's draws) solves every 10th tick: 0.2 s apart


def _segments(phases: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    out, t = [], 0.0
    for name, d in phases:
        out.append((name, t, t + d))
        t += d
    return out


def _play(urdf, home, names, phases, tool_at, hand_at, grip, rng_rest=None, linear=(), pitch_max=None, check=False,
          chains=(), boxes=(), done=None):
    """Targets per tick: the tool (grip point in the palm) along tool_at(phase, s), the right hand along hand_at. s eases
    in and out of each phase (quintic), except in the ``linear`` phases, which shape their own motion across phases,
    and in ``chains``: runs of phases the hand goes through as one motion, not stopping between them. A chain's path
    (its corners rounded) is solved at an even pace, then retimed in joint space: one minimum-jerk profile over the
    arm's joint-space path length, the run made longer where it would move the arm faster than ARM_SPEED_MAX.
    The reach (from the relaxed arm to the first tool pose) and the way home (from the last one) go in joint space,
    straight or bent through a raised posture, wherever the open hand then stays clear of the ``boxes`` (each its top
    face's frame in the pelvis frame, its half sizes and its height above that frame: the table's top, the basket);
    else along the bridge below. With ``done`` (the right arm's shoulder and elbow angles, as RELAXED's) the way home ends
    there instead of at the relaxed arm, and a "done" phase holds it.
    With check, only whether the arm can follow: every CHECK_STRIDE-th tick, each solved fully, and no trajectory."""
    ik = FrameIK(urdf, PALM_LINK, ARM_JOINTS, tool=transform(p=grip.point_in_palm))
    # the waist may not lean back past BACK_LEAN_MAX: the IK otherwise leant it back 12-20 deg whenever the hand came
    # up near the body (the reach, the approach, the way home), and the camera on the head looked at the wall
    ik.lower = np.array(ik.lower, dtype=float)
    ik.lower[list(ik.joints).index("waist_pitch_joint")] = -BACK_LEAN_MAX
    rest = dict(home)
    seed = dict(home)
    segs = _segments(phases)
    total = segs[-1][2]
    n = int(round(total * HZ)) + 1
    worst = [0.0, 0.0, ""]  # position and rotation error, and the phase of the worst position error
    arm, hands, tags, tools = [], [], [], []
    start = np.array([home[j] for j in ARM_JOINTS])
    end = start.copy()  # where the right arm comes home to: RELAXED
    for k_, v in RELAXED.items():
        if f"right_{k_}" in ARM_JOINTS:
            end[ARM_JOINTS.index(f"right_{k_}")] = -v if "roll" in k_ else v
    last_arm = start
    q_relax = dict(home)
    q_relax.update(zip(ARM_JOINTS, end))
    T_relax = ik.pose(q_relax)
    q_done = dict(q_relax)  # where the way home ends
    for k_, v in (done or {}).items():
        q_done[f"right_{k_}"] = -v if "roll" in k_ else v
    T_done = ik.pose(q_done)
    # the IK's rest posture is the relaxed arm: with SONIC's standing arm there it bent the elbow less and leant the
    # waist back up to 18 deg to bring the hand home (the 12-11 pilot)
    rest = dict(q_relax)
    T_first = tool_at("__first__", 0.0)
    i_home = [p[0] for p in phases].index("home")
    T_back = tool_at(phases[i_home - 1][0], 1.0) if i_home > 0 else None  # where the way home starts
    T_back = T_first if T_back is None else T_back

    def bridge(s, back):
        """The hand between the relaxed arm and the first tool pose: on the way out it rises before it comes forward
        and keeps its fingers down until it is over the table's height, on the way home the other way round. (In one
        straight line, turning as it went, the level fingers of the push grip touched the table's edge in 80 of 158
        pushes; the waist may not lean back to help, BACK_LEAN_MAX.)"""
        u = 1.0 - s if back else s  # progress from the relaxed arm to the first (or, home, the last) tool pose
        Tf = T_back if back else T_first
        wz, wxy, wr = quintic(min(u / 0.75, 1.0)), quintic(max((u - 0.25) / 0.75, 0.0)), quintic(max((u - 0.3) / 0.7, 0.0))
        T0 = T_done if back else T_relax
        p = T0[:3, 3].copy()
        p[:2] += (Tf[:2, 3] - T0[:2, 3]) * wxy
        p[2] += (Tf[2, 3] - T0[2, 3]) * wz
        return transform(_slerp(T0[:3, :3], Tf[:3, :3], wr), p)
    def path(name, s):
        T = tool_at(name, s)
        if T is None and name in ("reach", "home"):
            T = bridge(s, back=name.startswith("home"))
        return T

    # the chains: each phase's path sampled, its length (the tool's travel, and its turn at 8 cm a radian), and the run's
    # time; a tick in a chain finds its phase and s from how far along the whole run's length its progress is
    chain_of, runs = {}, []
    for ch in chains:
        span = [(a, b, c) for a, b, c in segs if a in ch]
        if not span:
            continue
        ctab = []  # (cumulative length, phase, s)
        L = 0.0
        for name, _, _ in span:
            prev = None
            for s in np.linspace(0.0, 1.0, 201):
                T = path(name, float(s))
                if prev is not None:
                    Rr = prev[:3, :3].T @ T[:3, :3]
                    L += np.linalg.norm(T[:3, 3] - prev[:3, 3]) + 0.08 * math.acos(min(max((np.trace(Rr) - 1) / 2, -1.0), 1.0))
                ctab.append((L, name, float(s)))
                prev = T
        runs.append((span[0][1], span[-1][2], max(L, 1e-9), ctab))
        for name, _, _ in span:
            chain_of[name] = len(runs) - 1
    cum = [np.array([e[0] for e in r[3]]) for r in runs]

    def phase_at(t):
        name, t0, t1 = next(((a, b, c) for a, b, c in segs if b <= t < c), segs[-1])
        lin = min(max((t - t0) / max(t1 - t0, 1e-9), 0.0), 1.0)
        if name in chain_of:  # an even pace along the path; _retime gives the run its profile
            r0, r1, L, ctab = runs[chain_of[name]]
            d = min(max((t - r0) / (r1 - r0), 0.0), 1.0) * L
            i = min(int(np.searchsorted(cum[chain_of[name]], d)), len(ctab) - 1)
            return ctab[i][1], ctab[i][2]
        return name, (lin if name in linear else quintic(lin))

    phase_s = [phase_at(k / HZ) for k in range(n)]
    routes, route_kind = {}, {}

    def clear(qs):
        for Tb, half, top in boxes:
            inv = np.linalg.inv(Tb)
            for q in qs:
                Tp = inv @ ik.urdf.link_pose(PALM_LINK, q)
                P = (Tp[:3, :3] @ HAND_POINTS.T).T + Tp[:3, 3]
                if np.any((np.abs(P[:, 0]) < half[0] + 0.02) & (np.abs(P[:, 1]) < half[1] + 0.02) & (P[:, 2] < top + TABLE_CLEAR_M)):
                    return False
        return True

    def route(name, q0):
        if not JOINT_ROUTES:
            route_kind[name] = "bridge"
            return None
        """The arm's way (s -> joint vector) from q0 to the first tool pose (the reach) or to the relaxed arm (home), or
        None when no candidate keeps the hand clear (the bridge is followed then)."""
        if name == "reach":
            q1 = ik.solve(T_first, q0, rest=rest, weights=WAIST_COST)[0]
            vias = [bridge(0.5, False), bridge(0.7, False)]
        else:
            q1 = dict(q_done)
            vias = [bridge(0.5, True), bridge(0.3, True)]
        a0, a1 = (np.array([q[j] for j in ARM_JOINTS]) for q in (q0, q1))
        # a cubic in joint space: straight, else with the elbow bent further as it leaves and as it arrives (the hand
        # comes up nearer the body first, as a person's does: the straight line swings the relaxed hand's fingers
        # forward into the table's edge before they rise, and on the way home down past it), else through the posture
        # at a raised pose of the bridge (its inverse kinematics swung the waist and the elbow about: the last resort)
        e = ARM_JOINTS.index("right_elbow_joint")
        cands = [("straight", (2 * a0 + a1) / 3, (a0 + 2 * a1) / 3)]
        for dl in ELBOW_FLEX:
            P1, P2 = (2 * a0 + a1) / 3, (a0 + 2 * a1) / 3
            P1[e] -= dl  # the G1's elbow bends towards negative (0: the forearm level)
            P2[e] -= dl
            cands.append((f"elbow -{dl}", P1, P2))
        for i, v in enumerate(vias):  # the waist held (with WAIST_COST it swung up to 0.5 rad out and back)
            qv = ik.solve(v, q0, rest=rest, weights=VIA_COST)[0]
            qm = np.array([qv[j] for j in ARM_JOINTS])
            X = (8 * qm - a0 - a1) / 6  # the cubic with both inner points at X passes through qm halfway
            cands.append((f"via {i}", X, X))
        for kind, P1, P2 in cands:
            def f(s, P1=P1, P2=P2):
                u = 1 - s
                return np.clip(u ** 3 * a0 + 3 * u * u * s * P1 + 3 * u * s * s * P2 + s ** 3 * a1, ik.lower, ik.upper)

            if clear([{**q0, **dict(zip(ARM_JOINTS, f(s)))} for s in np.linspace(0.0, 1.0, 41)]):
                route_kind[name] = kind
                return f
        route_kind[name] = "bridge"
        return None
    targets = [path(*ps) for ps in phase_s]
    # the chains' corners rounded: the tool's place smoothed over 0.1 s on either side (2-3 cm of path; at a chain's
    # ends it does not move)
    for r0, r1, _, _ in runs:
        k0, k1 = int(round(r0 * HZ)), min(int(round(r1 * HZ)), n - 1)
        if k1 - k0 > 10 and all(targets[k] is not None for k in range(k0, k1 + 1)):
            P = _smooth_rows(np.array([targets[k][:3, 3] for k in range(k0, k1 + 1)]), 5.0)
            for i, k in enumerate(range(k0, k1 + 1)):
                targets[k] = targets[k].copy()
                targets[k][:3, 3] = P[i]
    for k in (sorted({*range(0, n, CHECK_STRIDE), n - 1}) if check else range(n)):
        name, s = phase_s[k]
        target = targets[k]
        if name in ("reach", "home") and name not in routes:
            routes[name] = route(name, dict(seed))
        if routes.get(name) is not None:  # the reach or the way home, in joint space
            q = dict(seed)
            q.update(zip(ARM_JOINTS, routes[name](s)))
            seed = dict(q)
            last_arm = np.array([q[j] for j in ARM_JOINTS])
            target = ik.pose(q)
        elif target is None and name == "done":  # the arm stays where the way home left it
            q = dict(seed)
            q.update(zip(ARM_JOINTS, last_arm))
        elif target is None:  # joint-space: the settle, from SONIC's standing arm to the relaxed one
            a = start + (end - start) * s  # (it went to the first tool pose here before: a jerk at the start)
            q = dict(seed)
            q.update(zip(ARM_JOINTS, a))
            seed = dict(q)
        else:
            q, pe, re = ik.solve(target, seed, rest=rest, weights=WAIST_COST,
                                 iterations=40 if name in TRANSIT and not check and name not in chain_of else 200)
            cap = WAIST_PITCH_MAX if pitch_max is None else pitch_max
            if q["waist_pitch_joint"] > cap:
                pe = max(pe, 0.02 + q["waist_pitch_joint"] - cap)  # a plan that needs more lean is refused
            if name in TRANSIT:  # on the way between places a few cm off the straight line do no harm
                pe, re = max(pe - 0.035, 0.0), max(re - 0.1, 0.0)
            if pe > worst[0]:
                worst[2] = name
            worst[0], worst[1] = max(worst[0], pe), max(worst[1], re)
            seed = q
            last_arm = np.array([q[j] for j in ARM_JOINTS])
        arm.append([q[j] for j in ARM_JOINTS])
        hands.append(hand_at(name, s))
        tags.append(name)
        tools.append(target)
    worst.append(route_kind)
    if check:
        return None, None, None, worst, tags, tools, ik, rest
    arm, hands, tags, tools = _retime([(int(round(r0 * HZ)), min(int(round(r1 * HZ)), n - 1)) for r0, r1, _, _ in runs],
                                      arm, hands, tags, tools)
    n = len(arm)
    arm = np.array(arm)
    body = {j: np.full(n, home[j]) for j in names}
    for c, j in enumerate(ARM_JOINTS):
        body[j] = _smooth(arm[:, c], 3.0)
    ramp = np.array([quintic(min(k / HZ / RELAX_S, 1.0)) for k in range(n)])
    for k_, v in RELAXED.items():
        if f"left_{k_}" in body:
            body[f"left_{k_}"] = home[f"left_{k_}"] + (v - home[f"left_{k_}"]) * ramp
    hand_r = np.array(hands)
    return np.arange(n) / HZ, body, {"left": np.zeros((n, 7)), "right": hand_r}, worst, tags, tools, ik, rest


# Points of the open right hand (palm frame): the palm's corners, the fingertips, the thumb's tip swung back. On the
# reach and the way home none may come within TABLE_CLEAR_M above the table's top (or 2 cm off its sides).
HAND_POINTS = np.array([[0.0, 0.0, 0.0], [0.087, 0.02, 0.04], [0.087, 0.02, -0.04], [0.087, -0.02, 0.04], [0.087, -0.02, -0.04],
                        [0.0, -0.02, 0.04], [0.0, -0.02, -0.04], [0.18, 0.0, 0.0285], [0.18, 0.0, -0.0285], [-0.028, 0.102, 0.0]])
TABLE_CLEAR_M = 0.04
JOINT_ROUTES = True
VIA_COST = {"waist_yaw_joint": 200.0, "waist_pitch_joint": 200.0}
ELBOW_FLEX = (0.4, 0.7, 1.0)  # rad: the reach's and the way home's extra elbow bend (cubic's inner points), in turn
# The arm's top speed in a chain (rad/s, the joint-space norm, wrists at half weight): up to v7 the reach and the way home
# peaked at 6-7 rad/s measured (9-11 in the reference), the arm flung up in a fraction of a second.
ARM_SPEED_MAX = 3.0
ARM_SPEED_W = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5])  # ARM_JOINTS' order: waist yaw, pitch, ..., wrist


def _retime(spans, arm, hands, tags, tools):
    """Each span (first and last tick of a chain, solved at an even pace along its path) retimed: the arm along the same
    joint-space path with one minimum-jerk profile over its length, as long as the span or as ARM_SPEED_MAX needs; the
    hand's targets, the tags and the tool's targets go with it."""
    out = ([], [], [], [])
    k = 0
    for k0, k1 in sorted(spans):
        if k1 - k0 < 2:
            continue
        for o, src in zip(out, (arm, hands, tags, tools)):
            o.extend(src[k:k0])
        P = np.array(arm[k0:k1 + 1], dtype=float)
        J = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0) * ARM_SPEED_W, axis=1) + 1e-9)]
        m = max(int(round(max((k1 - k0) / HZ, 1.875 * J[-1] / ARM_SPEED_MAX) * HZ)), 1)
        for i in range(m + 1):
            f = float(np.interp(quintic(i / m) * J[-1], J, np.arange(len(J))))
            a = min(int(f), len(J) - 2)
            w = f - a
            out[0].append(list(P[a] * (1 - w) + P[a + 1] * w))
            near = k0 + int(round(f))
            out[1].append(hands[near])
            out[2].append(tags[near])
            Ta, Tb = tools[k0 + a], tools[k0 + a + 1]
            if Ta is None or Tb is None:
                out[3].append(tools[near])
            else:
                T = np.eye(4)
                T[:3, :3] = _slerp(Ta[:3, :3], Tb[:3, :3], w)
                T[:3, 3] = Ta[:3, 3] * (1 - w) + Tb[:3, 3] * w
                out[3].append(T)
        k = k1 + 1
    for o, src in zip(out, (arm, hands, tags, tools)):
        o.extend(src[k:])
    return out


def _slerp(A: np.ndarray, B: np.ndarray, w: float) -> np.ndarray:
    """The rotation w of the way from A to B (about the axis of A^T B)."""
    Rr = A.T @ B
    c = min(max((np.trace(Rr) - 1.0) / 2.0, -1.0), 1.0)
    ang = math.acos(c)
    if ang < 1e-6:
        return A.copy()
    axis = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2.0 * math.sin(ang))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = w * ang
    return A @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)


def _smooth_rows(V: np.ndarray, sigma: float) -> np.ndarray:
    return np.stack([_smooth(V[:, c], sigma) for c in range(V.shape[1])], 1)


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
# The whole hand holds it: its axis 6.2 cm along the palm (the Dex3 palm runs 0-8.7 cm, the fingers start at 7.8 cm), so
# the palm comes onto the thermos and the fingers wrap its far side, the thumb its near one. Up to v7 the axis was planned
# at 10 cm, past the palm's end: the fingertips met it first and it was carried 1.5 cm off the palm, 70% of the picks
# kept (b5); with this grip 0.9 cm, 22 of 23 (the 12-12 pilots). Nearer the wrist than 5.5 cm the open thumb, swung back,
# meets the thermos on the way down. The hand comes down `seat` off the palm's side of it and moves the palm onto it
# as the fingers start to close.
PICK = dict(palm_x=0.062, palm_y=0.057, seat=0.014, height=0.14, approach=0.18, close_s=1.0, squeeze_s=0.5,
            closed=(0.0, -1.047, -1.745, 1.571, 1.745, 1.571, 1.745), wobble_m=0.03, wobble_p=0.5,
            lift_clear=(0.03, 0.045), release_below=(0.05, 0.07), drop_near=(0.04, 0.08), drop_side=(0.02, 0.05),
            drop_inset=0.085, pitch=(0.15, 0.3))
BACK_LEAN_MAX = 0.06  # rad: how far the IK may lean the waist back
TRANSIT = ("reach", "retreat", "home")  # phases whose tool path is only a way between places
# The idle left arm, and the right one at the end: further out and down than SONIC's standing arms, whose fingertips are
# 0.28-0.30 m ahead at the table's height. Held that way, a hand touched the table's edge when the waist leant and the
# left thumb the left hip when it turned (the 12-11 pilot). Left side; the right's roll is negated.
RELAXED = {"shoulder_pitch_joint": 0.2, "shoulder_roll_joint": 0.35, "elbow_joint": 0.9}
RELAX_S = 0.8  # the arms' move into it, from the start (the settle phase)


def _boxes(objs, cfg, basket=False):
    """What the reach and the way home keep the hand clear of: the table's top (when the caller placed it, objs["table"])
    and, with basket, the basket up to its rim."""
    out = [(objs["table"], cfg["table"]["half_xy_m"], 0.0)] if "table" in objs else []
    if basket:
        o = cfg["objects"]["basket"]
        out.append((objs["basket"], np.abs(np.array(o["rim_corners_local"])).max(0), o["rim_m"]))
    return out


def _inset(p, poly):
    """How far the point p (xy) is inside the convex polygon poly (corners in order, either way round): the least
    distance to its edges, negative outside."""
    n = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    sign = 1.0 if area > 0 else -1.0
    out = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        out.append(sign * (e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) / np.linalg.norm(e))
    return min(out)


def plan_pick(urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    o = {**PICK, **(opts or {})}
    th, bk = objs["thermos"], objs["basket"]
    o_bk = cfg["objects"]["basket"]
    rim_h = o_bk["rim_m"]
    # Higher than the Isaac pick's 9 cm and the fingers tipped down: at half a metre the arm then reaches the thermos
    # with a lean of about 0.1 rad instead of 0.25 (plan_sweep.py), and the grip is near its centre of mass. It is
    # carried with its foot 3-4.5 cm over the rim (no higher than it needs) and let go with its foot 5-7 cm below the
    # rim, the hand still clear above it: a drop of about 15 cm onto the basket's floor instead of 25.
    grip = Grip(point_in_palm=(o["palm_x"] + rng.uniform(-0.005, 0.005), o["palm_y"] + rng.uniform(0.0, 0.003), 0.0),
                yaw_rad=-0.3 + rng.uniform(-0.1, 0.1), pitch_rad=rng.uniform(*o["pitch"]),
                height_m=o["height"] + rng.uniform(-0.01, 0.01), approach_m=o["approach"],
                lift_m=rim_h + rng.uniform(*o["lift_clear"]))
    R = grip_rotation(grip)
    base = th[:3, 3]
    off_palm = -R[:, 1] * o["seat"]  # the palm's normal is level (grip_rotation): the hand this far back from its grip
    delta = np.zeros(3)
    if o["wobble_m"] > 0 and rng.random() < o["wobble_p"]:
        a, r = rng.uniform(0.0, 2 * math.pi), o["wobble_m"] * rng.uniform(0.4, 1.0)
        delta = np.array([r * math.cos(a), r * math.sin(a), 0.0])

    def wob(s):  # the arrival's offset left at the descent's progress s: all of it at first, none from 0.45 on
        return delta * (1.0 - quintic(float(np.clip((s - 0.1) / 0.35, 0.0, 1.0))))
    # the drop: in the basket's quarter nearest the robot and the thermos (the shortest carry, the least twist of the
    # waist), the thermos' axis at least drop_inset inside the rim all round
    rim_p = (bk @ np.c_[np.array(o_bk["rim_corners_local"]), np.zeros(4), np.ones(4)].T).T[:, :3]
    c = rim_p.mean(0)
    side = math.copysign(1.0, base[1] - c[1])
    a_, b_ = rng.uniform(*o["drop_near"]), rng.uniform(*o["drop_side"])
    for _ in range(12):
        drop = c + np.array([-a_, side * b_, 0.0])
        if _inset(drop[:2], rim_p[:, :2]) >= o["drop_inset"]:
            break
        a_, b_ = a_ * 0.8, b_ * 0.8
    carry_dz = grip.lift_m
    release_dz = rim_h - rng.uniform(*o["release_below"])
    bias = TRACK_BIAS

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, grip.height_m + dz]) - bias)

    over = drop.copy()
    over[2] = base[2]
    above = base + delta + off_palm + np.array([0.0, 0.0, grip.height_m + grip.approach_m])
    # lift, carry and lower are one motion: the foot rises straight up until it is over the rim, goes across while the
    # rise ends, and starts down only once the thermos is over the basket (progress g over the three phases)
    tr = rng.uniform(3.0, 3.6)
    split = {"lift": (0.0, 0.3), "carry": (0.3, 0.78), "lower": (0.78, 1.0)}
    retreat_to = over + np.array([-0.02, -0.08, 0.0])
    retreat_dz = release_dz + 0.05

    def transfer(g):
        u = quintic(float(np.clip((g - 0.3) / 0.55, 0.0, 1.0)))
        z = carry_dz * quintic(float(np.clip(g / 0.4, 0.0, 1.0)))
        if g > 0.78:
            z = carry_dz + (release_dz - carry_dz) * quintic(float(np.clip((g - 0.78) / 0.22, 0.0, 1.0)))
        return tool(base + (over - base) * u, z)

    def tool_at(name, s):
        if name == "__first__":  # the reach ends above the grip (up to v8 it went to a waypoint behind the table's edge
            return transform(R, above)  # first: the elbow straightened and bent again, 1.5 rad of detour)
        if name in ("settle", "reach", "home"):
            return None
        if name == "descend":
            return tool(base + wob(s) + off_palm, grip.approach_m * (1 - s))
        if name == "close":  # the palm onto the thermos in the first half, before the fingers reach it
            return tool(base + off_palm * (1.0 - quintic(min(s / 0.5, 1.0))), 0.0)
        if name == "squeeze":
            return tool(base, 0.0)
        if name in split:
            g0, g1 = split[name]
            return transfer(g0 + (g1 - g0) * s)
        if name == "open":
            return tool(over, release_dz)
        if name == "retreat":  # the open hand up a little and out to the right, clear of the thermos and the rim
            return tool(over + (retreat_to - over) * s, release_dz + (retreat_dz - release_dz) * s)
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
    phases = [("settle", RELAX_S), ("reach", sp(1.4, 1.8)), ("descend", sp(1.2, 1.5)),
              ("close", o["close_s"]), ("squeeze", o["squeeze_s"]),
              ("lift", 0.3 * tr), ("carry", 0.48 * tr), ("lower", 0.22 * tr), ("open", 0.6), ("retreat", 0.6),
              ("home", sp(1.4, 1.8))]
    # one motion each from the relaxed arm down to the grip and from the release back home (they stopped at every
    # phase's end before: a jerky, robotic look in every episode up to v7)
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip,
                                                        linear=tuple(split), check=bool(o.get("check")),
                                                        chains=(("reach", "descend"), ("retreat", "home")),
                                                        boxes=_boxes(objs, cfg, basket=True))
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad in {worst[2]}")
    if o.get("check"):
        return Plan(True, "plan check")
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
                          pitch_rad=round(grip.pitch_rad, 3), height_m=round(grip.height_m, 3), lift_m=round(grip.lift_m, 3),
                          seat_m=o["seat"]),
                ik_error=[round(worst[0], 4), round(worst[1], 3)], phases=[(a, round(b, 2)) for a, b in phases],
                routes=worst[3], drop_pelvis=np.round(drop, 3).tolist(), thermos_pelvis=np.round(base, 3).tolist(),
                wobble_m=np.round(delta, 3).tolist(), opts={k: v for k, v in o.items() if k in (opts or {})}, tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


# The lift (12-21, the basket gone missing): the pick's grasp, the thermos lifted off the table, held, set down again about
# where it stood and let go, the open hand back out to the right and home. Its foot goes up `lift` m, is held there
# hold_s, and comes down to set_dz over the table (a few millimetres: SONIC's tracking would otherwise press it into the
# top) up to set_off from where it stood.
# 12-22 set-down sweep (seeds 700-705): the hand opening in place tipped 4 of 5 over (it rose as it opened and dragged
# the thermos' top); opening while the palm draws 4 cm back off the thermos set 4 of 5 down upright
# 12-22 lift1: after the way home the robot looks as it did before the task (the relaxed arm, the thermos standing), and
# the policy began the lift again (from SONIC's idle start, with 6 s left, 13 of 20 episodes ended holding it or knocked
# over). The way home now ends lower (done_arm: the forearm let down, done) and the arm stays there for done_s, so the
# end looks different from the start and has its own frames: staying still. (Rolled in 0.25 the thumb brushed the hip on
# the way down in 2 of 14 pilots: 0.4.)
LIFT = dict(lift=(0.10, 0.16), hold_s=(0.4, 0.9), set_off=(0.0, 0.03), set_dz=0.008, open_s=0.8, open_dz=0.0, open_away=0.04,
            done_arm=dict(shoulder_pitch_joint=0.25, shoulder_roll_joint=0.4, elbow_joint=1.35), done_s=(3.0, 4.0))
LIFT_SET_MAX_M = 0.06  # a lift is kept when the thermos stands within this of where it stood, upright, let go


def plan_lift(urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    o = {**PICK, **LIFT, **(opts or {})}
    th = objs["thermos"]
    grip = Grip(point_in_palm=(o["palm_x"] + rng.uniform(-0.005, 0.005), o["palm_y"] + rng.uniform(0.0, 0.003), 0.0),
                yaw_rad=-0.3 + rng.uniform(-0.1, 0.1), pitch_rad=rng.uniform(*o["pitch"]),
                height_m=o["height"] + rng.uniform(-0.01, 0.01), approach_m=o["approach"],
                lift_m=rng.uniform(*o["lift"]))
    R = grip_rotation(grip)
    base = th[:3, 3]
    off_palm = -R[:, 1] * o["seat"]
    delta = np.zeros(3)
    if o["wobble_m"] > 0 and rng.random() < o["wobble_p"]:
        a, r = rng.uniform(0.0, 2 * math.pi), o["wobble_m"] * rng.uniform(0.4, 1.0)
        delta = np.array([r * math.cos(a), r * math.sin(a), 0.0])

    def wob(s):
        return delta * (1.0 - quintic(float(np.clip((s - 0.1) / 0.35, 0.0, 1.0))))
    a_, r_ = rng.uniform(0.0, 2 * math.pi), rng.uniform(*o["set_off"])
    down = base + np.array([r_ * math.cos(a_), r_ * math.sin(a_), 0.0])
    up_dz, set_dz = grip.lift_m, o["set_dz"]
    above = base + delta + off_palm + np.array([0.0, 0.0, grip.height_m + grip.approach_m])
    # while it opens, the palm may go down (open_dz < 0: SONIC lifts the opening hand) and away from the thermos (along
    # the palm's normal, open_away)
    away = -R[:, 1] * o["open_away"] + np.array([0.0, 0.0, o["open_dz"]])
    retreat_to = down + away + np.array([-0.02, -0.08, 0.0])  # as the pick's: out to the right, off the palm's side

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, grip.height_m + dz]) - TRACK_BIAS)

    def tool_at(name, s):
        if name == "__first__":
            return transform(R, above)
        if name in ("settle", "reach", "home", "done"):
            return None
        if name == "descend":
            return tool(base + wob(s) + off_palm, grip.approach_m * (1 - s))
        if name == "close":
            return tool(base + off_palm * (1.0 - quintic(min(s / 0.5, 1.0))), 0.0)
        if name == "squeeze":
            return tool(base, 0.0)
        if name == "lift":  # straight up
            return tool(base, up_dz * s)
        if name == "hold":  # held up, drifting over to where it goes down
            return tool(base + (down - base) * s, up_dz)
        if name == "lower":
            return tool(down, up_dz + (set_dz - up_dz) * s)
        if name == "open":
            return tool(down + away * quintic(s), set_dz)
        if name == "retreat":
            return tool(down + away + (retreat_to - down - away) * s, set_dz + 0.05 * s)
        raise KeyError(name)

    ho, hc = np.array(HAND_OPEN), np.array(o["closed"])

    def hand_at(name, s):
        if name == "settle":
            return ho * s
        if name in ("reach", "descend", "retreat"):
            return ho
        if name == "close":
            return ho + (hc - ho) * s
        if name in ("squeeze", "lift", "hold", "lower"):
            return hc
        if name == "open":
            return hc + (ho - hc) * s
        if name == "done":
            return ho * 0.0
        return ho * (1 - s)

    sp = lambda a, b: rng.uniform(a, b)  # noqa: E731
    phases = [("settle", RELAX_S), ("reach", sp(1.4, 1.8)), ("descend", sp(1.2, 1.5)),
              ("close", o["close_s"]), ("squeeze", o["squeeze_s"]), ("lift", sp(1.0, 1.4)), ("hold", sp(*o["hold_s"])),
              ("lower", sp(1.1, 1.5)), ("open", o["open_s"]), ("retreat", 0.6), ("home", sp(1.4, 1.8))]
    if o["done_arm"]:
        phases.append(("done", sp(*o["done_s"])))
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip,
                                                        check=bool(o.get("check")),
                                                        chains=(("reach", "descend"), ("retreat", "home")),
                                                        boxes=_boxes(objs, cfg), done=o["done_arm"])
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad in {worst[2]}")
    if o.get("check"):
        return Plan(True, "plan check")

    def judge(final, placed, z_min):
        if z_min < 0.55:
            return False, "fell"
        p, p0 = final["thermos"], placed["thermos"][:3, 3]
        if _quat_R(p[3:])[2, 2] < math.cos(math.radians(10)):
            return False, "thermos not upright"
        if abs(p[2] - p0[2]) > 0.015:
            return False, f"thermos {p[2] - p0[2]:+.3f} m off the table's height"
        d = float(np.linalg.norm(p[:2] - p0[:2]))
        if d > LIFT_SET_MAX_M:
            return False, f"thermos set down {d:.3f} m away"
        return True, f"set down {d:.3f} m from where it stood"

    info = dict(grip=dict(point_in_palm=list(grip.point_in_palm), yaw_rad=round(grip.yaw_rad, 3),
                          pitch_rad=round(grip.pitch_rad, 3), height_m=round(grip.height_m, 3), lift_m=round(grip.lift_m, 3),
                          seat_m=o["seat"]),
                ik_error=[round(worst[0], 4), round(worst[1], 3)], phases=[(a, round(b, 2)) for a, b in phases],
                routes=worst[3], thermos_pelvis=np.round(base, 3).tolist(), down_pelvis=np.round(down, 3).tolist(),
                wobble_m=np.round(delta, 3).tolist(), opts={k: v for k, v in o.items() if k in (opts or {})}, tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def plan_push_basket(urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    """The open right palm flat on the empty basket's right-hand wall, pushing it 10-16 cm to the left (+y)."""
    bk = objs["basket"]
    o_bk = cfg["objects"]["basket"]
    foot, rim = np.array(o_bk["foot_corners_local"]), np.array(o_bk["rim_corners_local"])
    # the wall on the robot's right: of the foot's four edges (the corners go round, the rim's with them), the one whose
    # middle is furthest right in the pelvis frame
    world = lambda pts: (bk @ np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))].T).T[:, :3]  # noqa: E731
    fw = world(foot)
    i0 = int(np.argmin([(fw[i, 1] + fw[(i + 1) % 4, 1]) for i in range(4)]))
    fi, ri = [i0, (i0 + 1) % 4], [i0, (i0 + 1) % 4]
    h = rng.uniform(*PUSH_H)  # the contact's height above the table (the rim is 0.225 m up)
    f_mid, r_mid = foot[fi].mean(0), rim[ri].mean(0)
    edge = foot[fi[1]] - foot[fi[0]]
    half = np.linalg.norm(edge) / 2
    along = edge / (2 * half)
    inward = np.array([-along[1], along[0]])
    if inward @ (foot.mean(0) - f_mid) < 0:
        inward = -inward
    if (bk[:3, :2] @ along)[0] > 0:  # along the wall towards the robot: its near end is in the arm's reach
        along = -along
    local = f_mid + (r_mid - f_mid) * h / o_bk["rim_m"] + along * half * rng.uniform(*PUSH_ALONG)
    wall = (bk @ np.r_[local, h, 1.0])[:3]
    n_in = bk[:3, :2] @ inward
    n_in[2] = 0.0
    n_in /= np.linalg.norm(n_in)
    # the palm faces the wall: the handshake grip's palm faces +y, turned to the wall's normal; the fingers level-ish
    # turned a little to the right of square (fingers outwards, as the pick's 0.3 rad): the right arm reaches the low,
    # far wall with less lean, the palm still flat enough on it
    grip = Grip(point_in_palm=(0.07, 0.025, 0.0), yaw_rad=math.atan2(n_in[1], n_in[0]) - math.pi / 2 - 0.15 + rng.uniform(-0.08, 0.08),
                pitch_rad=rng.uniform(0.0, 0.15), height_m=0.0, approach_m=0.12)
    R = grip_rotation(grip)
    gap = 0.05
    # the palm's travel past the wall: the basket goes about 4-5 cm less (the 12-11 data: 9-14 cm moved it 6-11 cm, and
    # the policy trained on it fell short of 6 cm in 15 of 20 runs; v8's 15-21 cm moved it 8-12 cm, and v8's policy
    # still fell short of 6 cm in all 22 of its missed wide pushes, gentler than the demonstrations)
    push = rng.uniform(0.19, 0.25)
    start = wall - n_in * gap
    end = wall + n_in * push

    def tool(p, dz):
        return transform(R, p + np.array([0.0, 0.0, dz]))

    def tool_at(name, s):
        if name == "__first__":  # the reach ends above where the palm goes down beside the wall
            return transform(R, start + np.array([0.0, 0.0, grip.approach_m]))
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
    phases = [("settle", RELAX_S), ("reach", sp(1.4, 1.8)), ("descend", sp(1.0, 1.3)),
              ("push", sp(2.0, 2.6)), ("back", 0.5), ("lift", 0.8), ("home", sp(1.4, 1.8))]
    # more lean than the pick's: the wall is lower and the basket further left
    t, body, hand, worst, tags, tools, ik, rest = _play(urdf, home, names, phases, tool_at, hand_at, grip, pitch_max=PUSH_LEAN,
                                                        check=bool((opts or {}).get("check")),
                                                        chains=(("reach", "descend"), ("back", "lift", "home")),
                                                        boxes=_boxes(objs, cfg))
    if worst[0] > 0.015 or worst[1] > 0.15:
        return Plan(False, f"ik {worst[0]:.3f} m {worst[1]:.2f} rad in {worst[2]} (wall {np.round(wall, 3).tolist()})")
    if (opts or {}).get("check"):
        return Plan(True, "plan check")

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
        if d[1] < PUSH_KEEP_M:
            return False, f"basket moved {d[1]:+.3f} m left"
        if abs(d[0]) > 0.08:
            return False, f"basket went {d[0]:+.3f} m forward/back"
        return True, f"basket {d[1]:.3f} m left"

    info = dict(grip=dict(yaw_rad=round(grip.yaw_rad, 3), pitch_rad=round(grip.pitch_rad, 3)), contact_h_m=round(h, 3),
                push_m=round(push, 3), wall_pelvis=np.round(wall, 3).tolist(), ik_error=[round(worst[0], 4), round(worst[1], 3)], routes=worst[3],
                phases=[(a, round(b, 2)) for a, b in phases], tags=tags)
    return Plan(True, "", t, body, hand, info, judge, tools, ik, rest)


# A basket push is kept as a demonstration from 7.5 cm (the evaluation counts 6 cm): the policy imitates the decisive
# pushes, not the ones that barely made it.
PUSH_KEEP_M = 0.075
# Where on the wall the palm goes: from its middle towards the robot's end, as a fraction of its half-length (the long
# wall's near half; the basket stands lengthwise, 0.57 m ahead, its foot on the table). The contact's height: the push
# slides the basket rather than tipping it while friction x height stays below the foot's half-width (0.13 m). The
# basket turned a quarter, pushed on its short wall, tipped or fell off the table's edge (18 of 29, 12-11 pilot).
PUSH_ALONG = (0.55, 0.8)
PUSH_H = (0.08, 0.11)
PUSH_LEAN = 0.30  # rad: the push's cap on the waist's pitch

PLANS = {"pick": plan_pick, "push_basket": plan_push_basket, "lift": plan_lift}


def plan_episode(task, urdf, home, objs, cfg, rng, names, opts=None) -> Plan:
    return PLANS[task](urdf, home, objs, cfg, rng, names, opts)
