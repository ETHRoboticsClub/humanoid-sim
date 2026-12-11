"""The ZED's pose on the G1 (pure numpy, for gen_mj.py, eval_mj.py and render.py): the left eye's frame in torso_link's,
from the description's head pitch joint and camera mount joints (humanoid-urdf), with the head pitched by a given angle.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def joint_T(urdf: Path, name: str) -> np.ndarray:
    j = next(j for j in ET.parse(urdf).getroot().findall("joint") if j.get("name") == name)
    o = j.find("origin")
    T = np.eye(4)
    T[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


# Where the head turns when it is re-seated, in torso_link: on its seat, the head mesh's lowest point (z 0.281 m). The
# description's head_pitch_joint turns about the head frame's origin instead, which its own comment calls provisional
# (0.33 m below the seat): at 20 deg that would put the ZED 10 cm too far forward and 6 cm too low.
HEAD_SEAT = np.array([0.0039635, 0.0, 0.281])


def torso_to_camera(urdf: Path, head_rad: float) -> np.ndarray:
    """camera0_camera in torso_link's frame with the head pitched by head_rad about its seat (the camera mount's joints at
    zero); at zero it is the description's mount."""
    turn = np.eye(4)
    turn[:3, :3] = rpy(0.0, head_rad, 0.0)
    turn[:3, 3] = HEAD_SEAT - turn[:3, :3] @ HEAD_SEAT
    return turn @ joint_T(urdf, "head_pitch_joint") @ joint_T(urdf, "camera0_pitch_joint") @ joint_T(urdf, "camera0_roll_joint")


def thermos_axis(pose: np.ndarray, height: float, n: int = 8) -> np.ndarray:
    """Points along an upright object's axis, foot to top, from its pose [7] (pos of the foot's middle, wxyz)."""
    w, x, y, z = pose[3:]
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    return pose[:3] + np.outer(np.linspace(0.0, height, n), up)
