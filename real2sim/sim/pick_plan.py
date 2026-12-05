"""A scripted pick for the G1's right Dex3-1 hand, planned in joint space before the simulation starts.

The hand comes over the prop from above in a handshake grip (palm vertical, facing the prop, fingers forward), goes
down around it, closes the thumb and the two fingers on it, lifts it and holds it. Every pose is in the pelvis frame
(the robot's root link; the base is welded, so it is the world shifted by the pelvis height). The plan is a joint
target for every control tick: the waist's yaw and pitch and the right arm's seven joints from inverse kinematics
(``kinematics.FrameIK``) along the hand's path, the fingers from open to closed. The runner (``pick.py``) plays it
and removes the arm's sag under gravity from the measured joints.

Phases, in order (``PickTiming``): settle, reach (joint space, to above the prop), descend (straight down to the
grip), close, settle again, lift (straight up), hold.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from kinematics import FrameIK, Urdf, transform

ROBOT = "g1_29dof_with_hand_rev_1_0"
PALM_LINK = "right_hand_palm_link"
# The joints the plan moves: the waist's yaw and pitch (its roll stays at zero) and the right arm.
ARM_JOINTS = ("waist_yaw_joint", "waist_pitch_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
              "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
              "right_wrist_yaw_joint")
# The right Dex3-1's motors in HandCmd_ slot order (humanoid-urdf unitree-hands.yaml).
HAND_JOINTS = ("right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
               "right_hand_index_0_joint", "right_hand_index_1_joint", "right_hand_middle_0_joint",
               "right_hand_middle_1_joint")
# Open: fingers straight, the thumb swung back towards the wrist (thumb_1 near its upper limit, 0.61 rad), clear of
# the prop on the way down. Closed: past where the fingers meet a 6 cm prop, so they squeeze it at the motors' limit.
HAND_OPEN = (0.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0)
HAND_CLOSED = (0.0, -1.0, -1.6, 1.5, 1.7, 1.5, 1.7)
# A waist joint costs this many times an arm joint in the inverse kinematics: the arm does the reaching.
WAIST_COST = {"waist_yaw_joint": 4.0, "waist_pitch_joint": 3.0}


@dataclass(frozen=True)
class PickTiming:
    """Phase durations (s)."""

    settle: float = 1.0
    reach: float = 2.0
    descend: float = 1.5
    close: float = 1.0
    squeeze: float = 0.5
    lift: float = 2.0
    hold: float = 2.0

    def phases(self) -> list[tuple[str, float, float]]:
        out, t = [], 0.0
        for name, dt in asdict(self).items():
            out.append((name, t, t + dt))
            t += dt
        return out

    @property
    def total(self) -> float:
        return sum(asdict(self).values())


@dataclass(frozen=True)
class Grip:
    """Where the prop sits in the hand: its axis through ``point_in_palm`` (m, palm frame: x along the fingers, y out
    of the palm towards the thumb, z from the middle finger to the index), the palm turned ``yaw_rad`` from straight
    ahead (positive: fingers to the left) and its fingers ``pitch_rad`` below the horizontal, gripped ``height_m``
    above the prop's base; the hand comes down from ``approach_m`` above the grip and lifts ``lift_m``."""

    point_in_palm: tuple[float, float, float] = (0.095, 0.06, 0.0)
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    height_m: float = 0.08
    approach_m: float = 0.12
    lift_m: float = 0.15


@dataclass
class PickPlan:
    """Joint targets at every control tick: ``t_s`` [T], ``arm`` [T, len(ARM_JOINTS)], ``hand`` [T, 7] (rad), the
    phase of each tick and the planned grip pose (palm tool frame, pelvis frame) at each tick, with the IK's
    residuals."""

    t_s: np.ndarray
    arm: np.ndarray
    hand: np.ndarray
    phase: list[str]
    tool: np.ndarray  # [T, 4, 4]
    ik_error_m: float
    ik_error_rad: float
    timing: PickTiming
    grip: Grip
    prop_base_m: tuple[float, float, float]
    info: dict = field(default_factory=dict)

    def at(self, t_s: float) -> tuple[np.ndarray, np.ndarray, str]:
        """The targets in force at time ``t_s`` (the last tick at or before it; the last one after the end)."""
        k = int(np.clip(np.searchsorted(self.t_s, t_s, side="right") - 1, 0, len(self.t_s) - 1))
        return self.arm[k], self.hand[k], self.phase[k]


def quintic(s: float) -> float:
    """Minimum-jerk blend 0 to 1 over s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def grip_rotation(grip: Grip) -> np.ndarray:
    """The palm's orientation in the pelvis frame: fingers ahead turned by the grip's yaw and tipped down by its pitch,
    the palm facing left (+y), the index above the middle finger."""
    cy, sy, cp, sp = math.cos(grip.yaw_rad), math.sin(grip.yaw_rad), math.cos(grip.pitch_rad), math.sin(grip.pitch_rad)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Ry


def plan_pick(urdf: Urdf, home: dict[str, float], prop_base_m: tuple[float, float, float], *,
              grip: Grip | None = None, timing: PickTiming | None = None, control_dt_s: float = 0.02) -> PickPlan:
    """The pick of a prop standing with its base's centre at ``prop_base_m`` (pelvis frame), the robot starting in
    ``home`` (joint positions by name)."""
    grip = grip or Grip()
    timing = timing or PickTiming()
    ik = FrameIK(urdf, PALM_LINK, ARM_JOINTS, tool=transform(p=grip.point_in_palm))
    R = grip_rotation(grip)
    base = np.asarray(prop_base_m, dtype=float)

    def tool_at(dz: float) -> np.ndarray:
        return transform(R, base + np.array([0.0, 0.0, grip.height_m + dz]))

    q = dict(home)
    rest = dict(home)
    worst = [0.0, 0.0]

    def solve(target, seed):
        out, pe, re = ik.solve(target, seed, rest=rest, weights=WAIST_COST)
        worst[0], worst[1] = max(worst[0], pe), max(worst[1], re)
        return out

    above = solve(tool_at(grip.approach_m), q)
    start = np.array([home.get(n, 0.0) for n in ARM_JOINTS])
    above_v = np.array([above[n] for n in ARM_JOINTS])
    hand_open, hand_closed = np.array(HAND_OPEN), np.array(HAND_CLOSED)
    hand_home = np.array([home.get(n, 0.0) for n in HAND_JOINTS])

    ts, arms, hands, phases, tools = [], [], [], [], []
    seed = dict(above)
    n_ticks = int(round(timing.total / control_dt_s)) + 1
    for k in range(n_ticks):
        t = k * control_dt_s
        name, t0, t1 = next(((n, a, b) for n, a, b in timing.phases() if a <= t < b), timing.phases()[-1])
        s = quintic((t - t0) / max(t1 - t0, 1e-9))
        hand = hand_open
        if name == "settle":
            arm = start
            hand = hand_home + (hand_open - hand_home) * quintic(t / timing.settle)
            tool = ik.pose({**home})
        elif name == "reach":
            arm = start + (above_v - start) * s
            tool = ik.pose({**home, **dict(zip(ARM_JOINTS, arm))})
        else:
            if name == "descend":
                dz = grip.approach_m * (1 - s)
            elif name in ("close", "squeeze"):
                dz = 0.0
                hand = hand_open + (hand_closed - hand_open) * (s if name == "close" else 1.0)
            elif name == "lift":
                dz, hand = grip.lift_m * s, hand_closed
            else:  # hold
                dz, hand = grip.lift_m, hand_closed
            tool = tool_at(dz)
            seed = solve(tool, seed)
            arm = np.array([seed[n] for n in ARM_JOINTS])
        ts.append(t)
        arms.append(np.asarray(arm, dtype=float))
        hands.append(np.asarray(hand, dtype=float))
        phases.append(name)
        tools.append(tool)
    return PickPlan(np.array(ts), np.stack(arms), np.stack(hands), phases, np.stack(tools), worst[0], worst[1],
                    timing, grip, tuple(float(v) for v in base),
                    info={"above": {n: above[n] for n in ARM_JOINTS}})


__all__ = ["ARM_JOINTS", "HAND_CLOSED", "HAND_JOINTS", "HAND_OPEN", "Grip", "PALM_LINK", "PickPlan", "PickTiming",
           "ROBOT", "grip_rotation", "plan_pick", "quintic"]
