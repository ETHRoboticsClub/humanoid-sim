"""The Dex3 hands' joint limits, in the columns of unitree_g1_sonic's hand actions (thumb 0-2, index 0-1, middle 0-1).

The robot's bridge (Controls' ethrc_decoupled_inference_bridge) checks each hand frame against the joints' limits and never
clamps: one value past its limit and that hand gets nothing from the frame. The demonstrations close the fingers to
their limits, 1.571 rad on joints that end at 1.57079632 (plan.PICK), so a policy that learnt them asks for a closed hand
the robot refuses. serve.py therefore clamps what the model answers, INSET_RAD inside the limits: a limit itself does
not pass either once it is a float32 (1.5707963705). eval_mj.py refuses the frames the bridge would.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path(__file__).resolve().parent / "assets" / "g1.urdf"  # the description's limits, as the robot's API reads them
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
INSET_RAD = 1e-3


def limits(urdf: Path = URDF) -> dict[str, np.ndarray]:
    """Action key -> [7, 2] lower and upper limit (rad, float64)."""
    found = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().iter("joint")}
    return {f"{side}_hand_joints": np.array([[float(found[f"{side}_hand_{f}_joint"].get(k)) for k in ("lower", "upper")]
                                             for f in FINGERS]) for side in ("left", "right")}


def outside(values: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """[..., 7] -> [...]: the frames the bridge refuses (any value not finite or past its limit)."""
    v = np.asarray(values, np.float64)
    return (~np.isfinite(v) | (v < lim[:, 0]) | (v > lim[:, 1])).any(axis=-1)


def clamp(values: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """[..., 7] float32, INSET_RAD inside the limits."""
    return np.clip(values, lim[:, 0] + INSET_RAD, lim[:, 1] - INSET_RAD).astype(np.float32)
