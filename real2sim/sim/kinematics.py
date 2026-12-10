"""Forward and inverse kinematics of a robot's URDF in NumPy, for scripted arm and hand motions.

The pick planner (``pick_plan.py``) uses it to turn a hand path into joint targets before the simulation starts, and
the pick runner (``pick.py``) to correct them from the simulated joint state. It reads the URDF the asset is built
from (the description's ``actuators.yaml`` names it), so the joint frames are the simulator's. Only revolute and
fixed joints are modeled; the root link (the pelvis) is the frame every pose is given in unless a root pose is passed.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def transform(R: np.ndarray | None = None, p: Iterable[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = np.asarray(tuple(p), dtype=float)
    return T


def rotation_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The rotation vector (axis times angle, rad) that turns ``R`` into ``R_target``, in the frame both are in."""
    E = R_target @ R.T
    c = max(-1.0, min(1.0, (np.trace(E) - 1.0) / 2.0))
    angle = math.acos(c)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    if angle < 1e-9:
        return 0.5 * v
    if math.pi - angle < 1e-6:  # half a turn: the axis from the symmetric part
        w, V = np.linalg.eigh((E + E.T) / 2.0)
        return angle * V[:, int(np.argmax(w))]
    return angle / (2.0 * math.sin(angle)) * v


@dataclass(frozen=True)
class Joint:
    name: str
    type: str  # revolute, continuous, fixed (prismatic is refused)
    parent: str
    child: str
    origin: np.ndarray  # 4x4, parent link to joint frame
    axis: np.ndarray  # unit, in the joint frame
    lower: float
    upper: float


class Urdf:
    """A URDF's kinematic tree: links, joints, limits."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        self.joints: dict[str, Joint] = {}
        self.child_joint: dict[str, Joint] = {}  # link -> the joint that carries it
        for j in root.findall("joint"):
            kind = j.get("type")
            if kind == "prismatic":
                raise ValueError(f"{self.path}: prismatic joint {j.get('name')} is not modeled")
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            a = j.find("axis")
            axis = np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()])
            lim = j.find("limit")
            lower = float(lim.get("lower", "-inf")) if lim is not None and kind == "revolute" else -math.inf
            upper = float(lim.get("upper", "inf")) if lim is not None and kind == "revolute" else math.inf
            joint = Joint(j.get("name"), kind, j.find("parent").get("link"), j.find("child").get("link"),
                          transform(rpy_matrix(*rpy), xyz), axis / np.linalg.norm(axis), lower, upper)
            self.joints[joint.name] = joint
            self.child_joint[joint.child] = joint
        children = {j.child for j in self.joints.values()}
        roots = {j.parent for j in self.joints.values()} - children
        if len(roots) != 1:
            raise ValueError(f"{self.path}: expected one root link, found {sorted(roots)}")
        self.root = roots.pop()

    def chain(self, link: str) -> list[Joint]:
        """The joints from the root to ``link``, root first."""
        out = []
        while link != self.root:
            if link not in self.child_joint:
                raise KeyError(f"{self.path}: no link {link!r}")
            j = self.child_joint[link]
            out.append(j)
            link = j.parent
        return out[::-1]

    def link_pose(self, link: str, q: Mapping[str, float], root: np.ndarray | None = None) -> np.ndarray:
        """``link``'s frame (4x4) in the root link's frame, or in the frame ``root`` (the root link's pose) is in;
        joints missing from ``q`` are at zero."""
        T = np.eye(4) if root is None else np.asarray(root, dtype=float).copy()
        for j in self.chain(link):
            T = T @ j.origin
            if j.type != "fixed":
                T = T @ transform(axis_rotation(j.axis, float(q.get(j.name, 0.0))))
        return T

    def clamp(self, name: str, value: float) -> float:
        j = self.joints[name]
        return min(max(value, j.lower), j.upper)


class FrameIK:
    """Damped least squares on a tool frame fixed to ``link`` (``tool``, 4x4 in the link's frame), over the joints
    named in ``joints`` (the others keep the values they are given), within the URDF's limits.

    Each iteration takes the damped, joint-weighted least-squares step towards the tool's error ``e`` (position error
    in m and rotation vector in rad, scaled by ``rotation_weight``) and, in what the task leaves free (its null
    space), a step of ``posture`` times the way back to the rest posture. The posture never pulls the tool off its
    target: a reachable target converges to the tolerances."""

    def __init__(self, urdf: Urdf, link: str, joints: Iterable[str], tool: np.ndarray | None = None, *,
                 rotation_weight: float = 0.3, damping: float = 0.01, posture: float = 0.1):
        self.urdf, self.link = urdf, link
        self.tool = np.eye(4) if tool is None else np.asarray(tool, dtype=float)
        self.joints = list(joints)
        on_chain = {j.name for j in urdf.chain(link) if j.type != "fixed"}
        stray = [n for n in self.joints if n not in on_chain]
        if stray:
            raise ValueError(f"{stray} do not move {link}")
        self.rotation_weight, self.damping, self.posture = rotation_weight, damping, posture
        self.lower = np.array([urdf.joints[n].lower for n in self.joints])
        self.upper = np.array([urdf.joints[n].upper for n in self.joints])

    def pose(self, q: Mapping[str, float], root: np.ndarray | None = None) -> np.ndarray:
        return self.urdf.link_pose(self.link, q, root) @ self.tool

    def jacobian(self, q: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """The tool's pose in the root link's frame and its geometric Jacobian [6, n] (linear rows first) over
        :attr:`joints`."""
        T = np.eye(4)
        frames = {}
        for j in self.urdf.chain(self.link):
            T = T @ j.origin
            if j.type != "fixed":
                frames[j.name] = (T[:3, 3].copy(), T[:3, :3] @ j.axis)
                T = T @ transform(axis_rotation(j.axis, float(q.get(j.name, 0.0))))
        tool = T @ self.tool
        p = tool[:3, 3]
        J = np.zeros((6, len(self.joints)))
        for k, name in enumerate(self.joints):
            origin, axis = frames[name]
            J[:3, k] = np.cross(axis, p - origin)
            J[3:, k] = axis
        return tool, J

    def solve(self, target: np.ndarray, q: Mapping[str, float], *, rest: Mapping[str, float] | None = None,
              weights: Mapping[str, float] | None = None, iterations: int = 200, tolerance_m: float = 2e-4,
              tolerance_rad: float = 2e-3, step_rad: float = 0.2) -> tuple[dict[str, float], float, float]:
        """Joint positions putting the tool at ``target`` (4x4, root link frame), started from ``q``; returns them with
        the remaining position error (m) and rotation error (rad). ``weights`` scale each joint's cost (a stiffer
        joint moves less: the waist, say); ``rest`` is the posture (default: the start)."""
        q = dict(q)
        x = np.array([q.get(n, 0.0) for n in self.joints])
        q_rest = np.array([(rest or q).get(n, 0.0) for n in self.joints])
        cost = np.array([(weights or {}).get(n, 1.0) for n in self.joints])
        W = np.diag([1.0, 1.0, 1.0] + [self.rotation_weight] * 3)
        pos_err = rot_err = math.inf
        Winv = np.diag(1.0 / cost)  # joint metric: a costly joint takes less of each step
        for _ in range(iterations):
            for n, v in zip(self.joints, x):
                q[n] = float(v)
            tool, J = self.jacobian(q)
            e = np.concatenate([target[:3, 3] - tool[:3, 3], rotation_error(target[:3, :3], tool[:3, :3])])
            pos_err, rot_err = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if pos_err < tolerance_m and rot_err < tolerance_rad:
                break
            Jw = W @ J
            pinv = Winv @ Jw.T @ np.linalg.inv(Jw @ Winv @ Jw.T + self.damping ** 2 * np.eye(6))
            dx = pinv @ (W @ e) + (np.eye(len(x)) - pinv @ Jw) @ (self.posture * (q_rest - x))
            scale = max(1.0, float(np.max(np.abs(dx))) / step_rad)
            x = np.clip(x + dx / scale, self.lower, self.upper)
        for n, v in zip(self.joints, x):
            q[n] = float(v)
        return q, pos_err, rot_err


__all__ = ["FrameIK", "Joint", "Urdf", "axis_rotation", "rotation_error", "rpy_matrix", "transform"]
