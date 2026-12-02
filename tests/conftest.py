"""Shared test helpers: the robots the physics tests run on, and their built assets."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch

from humanoid_sim.model.asset import asset_dir, load_profile
from humanoid_sim.model.description import Description

ASSETS = Path(__file__).resolve().parents[1] / "outputs" / "assets"
GRAVITY = 9.81


def pytest_addoption(parser):
    parser.addoption("--device", default="cpu", help="Physics test device: cpu or cuda:0")
    parser.addoption("--replay-device", default="cpu", help="Device for the replay mechanism physics check")


@pytest.fixture
def device(request):
    return request.config.getoption("--device")

# The robots the physics, world, training and runtime tests step: the ETHRC V1 and both G1 variants (the one with
# hands is the G1 Controls launches).
PHYSICS_ROBOTS = ("ethrc_v1", "g1_29dof_rev_1_0", "g1_29dof_with_hand_rev_1_0")

# Parts of each robot a test acts on by name. Test inputs, not expectations: what a test expects of them comes from
# the description.
#   torso: the upper-body link (a push's point of application)
#   vertical_joint: a joint turning about the vertical axis at home (gravity adds no torque of its own)
#   elbow: a 1:1 elbow drive's joint
#   ankle_pitch: the two ankle pitch hinges
_G1 = {"torso": "torso_link", "vertical_joint": "waist_yaw_joint", "elbow": "right_elbow_joint",
       "ankle_pitch": ("left_ankle_pitch_joint", "right_ankle_pitch_joint")}
PARTS = {
    "ethrc_v1": {"torso": "base_link", "vertical_joint": "torso_axial_rotation", "elbow": "elbow_flexion_r",
                 "ankle_pitch": ("ankle_dorsiflexion_l", "ankle_dorsiflexion_r")},
    "g1_29dof_rev_1_0": _G1,
    "g1_29dof_with_hand_rev_1_0": _G1,
}


def built_usd(robot: str, *, base_joints: bool = False, ankle_compliance: bool = False,
              joint_give: tuple[str, ...] | None = None, load_tilt: tuple[str, ...] = ()) -> Path:
    """The built asset's USD for ``robot`` (``joint_give`` None: the profile's joint give, as `build-asset` builds it;
    an empty tuple: none, built here when missing, as the CLI does not build it); skips the test when it is not
    built."""
    desc, profile = Description.load(robot), load_profile(robot)
    out = asset_dir(desc, profile, ASSETS, base_joints=base_joints, ankle_compliance=ankle_compliance,
                    joint_give=joint_give, load_tilt=load_tilt)
    if not (out / "asset.json").exists() and joint_give == () and asset_dir(
            desc, profile, ASSETS, base_joints=base_joints, ankle_compliance=ankle_compliance).joinpath(
            "asset.json").exists():
        from humanoid_sim.model.asset import build_asset

        build_asset(desc, profile, ASSETS, base_joints=base_joints, ankle_compliance=ankle_compliance, joint_give=())
    if not (out / "asset.json").exists():
        flag = (" --base-joints" if base_joints else " --ankle-compliance" if ankle_compliance
                else f" --joint-give {' '.join(joint_give)}" if joint_give
                else f" --load-tilt {' '.join(load_tilt)}" if load_tilt else "")
        pytest.skip(f"robot asset not built ({out}); run `humanoid-sim --robot {robot} build-asset{flag}` in the "
                    "Isaac Lab image")
    return out / json.loads((out / "asset.json").read_text())["usd"]


def urdf_mass_kg(robot: str) -> float:
    """Total delivered body mass (including welded links), from USD when available."""
    desc = Description.load(robot)
    if desc.usd_model is not None:
        return sum(m for m, _ in desc.usd_model.mass_properties().values())
    root = ET.parse(desc.urdf_path).getroot()
    return sum(float(m.get("value")) for m in root.findall("link/inertial/mass"))


def joints_below(robot: str, link: str) -> set[str]:
    """The URDF joints whose chain to the root passes through ``link``: the ones it carries."""
    desc = Description.load(robot)
    if desc.usd_model is not None:
        joints = {n: desc.usd_model.joint_bodies(n) for n, j in desc.usd_model.joints.items()
                  if not j.GetExcludeFromArticulationAttr().Get()}
    else:
        root = ET.parse(desc.urdf_path).getroot()
        joints = {j.get("name"): (j.find("parent").get("link"), j.find("child").get("link"))
                  for j in root.iter("joint") if j.find("child") is not None}
    parent = {child: parent for parent, child in joints.values()}

    def carried(name):
        while name in parent:
            if name == link:
                return True
            name = parent[name]
        return name == link

    return {name for name, (parent, _) in joints.items() if carried(parent)}


def imu_samples_per_s(robot: str) -> float:
    """Mean IMU delivery rate of the robot's profile: one sample every ``sample_period_ns``."""
    from humanoid_sim.sensors import rigs

    return 1e9 / rigs.rig(robot).imu.sample_period_ns


def gravity_torque(usd, joints, q, base_height_m):
    """Gravity torque ``[J]`` (Nm) on each joint at ``q`` with the base welded upright, from host forward
    kinematics alone: minus the gradient of the potential energy, by central differences."""
    from humanoid_sim.model.kinematics import RobotKinematics, _rotate

    kin = RobotKinematics(usd, joints, base_height_m=base_height_m)
    mass = kin.model.body_mass.numpy().astype(np.float64)
    com = kin.model.body_com.numpy().astype(np.float64)

    def energy(qq):
        poses = kin.body_poses(qq.reshape(1, -1))
        z = np.array([_rotate(p[3:], c)[2] + p[2] for p, c in zip(poses, com, strict=True)])
        return GRAVITY * float((mass * z).sum())

    h = 1e-4
    tau = np.zeros(len(joints))
    for j in range(len(joints)):
        dq = torch.zeros_like(q)
        dq[j] = h
        tau[j] = -(energy(q + dq) - energy(q - dq)) / (2 * h)
    return tau


@pytest.fixture(scope="session")
def controls_cameras():
    """Controls' ``ethrc_cameras`` package (ROS-free modules only) from the checkout ``HUMANOID_SIM_CONTROLS`` names,
    as the oracle for what humanoid-sim's sensor feeds write; skips when the variable is unset."""
    import importlib
    import os
    import sys

    root = os.environ.get("HUMANOID_SIM_CONTROLS")
    if not root:
        pytest.skip("HUMANOID_SIM_CONTROLS (a Controls checkout) not set")
    package = Path(root) / "ros2_ws" / "src" / "drivers" / "ethrc_cameras"
    if not (package / "ethrc_cameras" / "sim_feed.py").is_file():
        pytest.skip(f"no ethrc_cameras in {root}")
    sys.path.insert(0, str(package))
    return importlib.import_module("ethrc_cameras")
