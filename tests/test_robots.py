"""Every robot in humanoid-urdf loads, builds and steps the plant: the ETHRC V1 and the Unitree G1 variants."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import yaml

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.demand import DriveDemand
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description, robots
from humanoid_sim.model.mirror import mirror_map
from humanoid_sim.model.poses import home_pose, pose_joint_positions, start_pose
from humanoid_sim.model.urdf import PreparedUrdf
from humanoid_sim.transmissions.drive_map import DriveJointMap

ROBOTS = robots()


def test_the_description_root_holds_the_v1_and_the_g1():
    assert {"ethrc_v1", "g1_29dof_rev_1_0", "g1_29dof_with_hand_rev_1_0"} <= set(ROBOTS)


def _described(root, **keys):
    """A description root holding one robot with the URDF bytes below and these sidecar keys."""
    urdf = root / "robot" / "robot_description" / "urdf" / "robot.urdf"
    urdf.parent.mkdir(parents=True)
    urdf.write_bytes(b'<robot name="x"/>')
    table = {"schema": "ethrc-actuators/v1", "urdf": "urdf/robot.urdf", **keys}
    (root / "robot" / "actuators.yaml").write_text(yaml.safe_dump(table))
    return Description.load("robot", root)


def test_the_model_revision_is_the_first_16_hex_of_the_urdfs_sha256(tmp_path):
    # sha256 of those URDF bytes begins 69d5ba9798cd4d91.
    assert _described(tmp_path).model_revision == "69d5ba9798cd4d91"


def test_the_calibration_revision_is_the_sidecars_own_or_none(tmp_path):
    assert _described(tmp_path / "stated", calibration_revision="zero-7").calibration_revision == "zero-7"
    assert _described(tmp_path / "silent").calibration_revision is None
    with pytest.raises(ValueError, match="calibration_revision"):
        _ = _described(tmp_path / "empty", calibration_revision="").calibration_revision


def test_an_unknown_robot_names_the_known_ones():
    with pytest.raises(ValueError, match="ethrc_v1"):
        Description.load("no_such_robot")


@pytest.mark.parametrize("robot", ROBOTS)
def test_drives_cover_every_joint(robot):
    desc = Description.load(robot)
    one_to_one = {d.joints[0] for d in desc.drives.values() if d.crank is None}
    linked = {j for lk in desc.linkages for j in lk.joints}
    assert one_to_one | linked == set(desc.joints)
    assert not one_to_one & linked
    for d in desc.drives.values():
        assert d.baseline_stiffness > 0 and d.baseline_damping > 0 and d.effort_peak > 0
        assert desc.drive_torque_speed(d.name)
    for j in desc.joints.values():
        assert j.armature > 0 and j.damping >= 0 and j.friction >= 0


def test_unitree_motors_keep_their_slots():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    slots = [d.motor_index for name, d in desc.drives.items() if name not in desc.hand_joints]
    assert all(isinstance(i, int) and i >= 0 for i in slots) and len(set(slots)) == len(slots)
    # A hand motor has no LowCmd slot: its hand's driver addresses it.
    assert all(desc.drives[name].motor_index is None for name in desc.hand_joints)


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_profile_merges_over_the_defaults(robot):
    profile = load_profile(robot)
    assert profile["robot"] == robot
    assert profile["physics"]["solver"] in profile["physics"]


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_prepared_urdf_limits_every_joint(robot):
    desc = Description.load(robot)
    p = PreparedUrdf(desc, load_profile(robot)).build()
    movable = {j.get("name") for j in p.root.findall("joint") if j.get("type") != "fixed"}
    assert movable == set(desc.joints)


@pytest.mark.parametrize("robot", ROBOTS)
def test_each_foot_has_a_sole_box(robot):
    p = PreparedUrdf(Description.load(robot), load_profile(robot)).build()
    assert sorted(s.side for s in p.soles) == ["l", "r"]
    for s in p.soles:
        assert (s.half_extents[:2] > 0).all()  # a foot's footprint, not a point


def test_the_g1_sole_box_bounds_its_contact_spheres():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    p = PreparedUrdf(desc, load_profile(desc.robot))
    p.build()
    links = {link.get("name"): link for link in ET.parse(desc.urdf_path).getroot().findall("link")}
    for s in p.soles:
        assert s.mesh is None  # describes the sole, replaces nothing
        spheres = [(np.array([float(v) for v in c.find("origin").get("xyz").split()]),
                    float(c.find("geometry/sphere").get("radius")))
                   for c in links[s.body].findall("collision") if c.find("geometry/sphere") is not None]
        assert spheres
        lo, hi = s.center - s.half_extents, s.center + s.half_extents
        for c, r in spheres:
            assert (lo <= c - r + 1e-12).all() and (c + r <= hi + 1e-12).all()
        assert lo[2] == pytest.approx(min(c[2] - r for c, r in spheres))  # the box's bottom is the spheres'
    assert not p.root.findall(".//collision[@name='sole_box_l']")


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_mirror_map_pairs_left_with_right(robot):
    m = mirror_map(Description.load(robot))
    for i, name in enumerate(m.joint_names):
        partner = m.joint_names[m.joint_perm[i]]
        assert m.joint_perm[m.joint_perm[i]] == i
        if name.startswith("left_") or name.endswith("_l"):
            assert partner != name


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_home_pose_lies_inside_the_travel(robot):
    desc = Description.load(robot)
    home = home_pose(desc, load_profile(robot))
    for name, q in home.items():
        lo, hi = desc.calibration_travel(name)
        assert lo <= q <= hi, name


# The new-legs draft: its knees' travel ends at the straight knee of the zero pose (the new CAD range), so the
# straight-legged start pose sits on the knee stop. It trains from its own bent stance and is not served by the runtime.
NOT_SERVED = ("ethrc_v1_newlegs",)


@pytest.mark.parametrize("robot", [r for r in ROBOTS if r not in NOT_SERVED])
def test_the_runtime_start_pose_lies_inside_every_drive_window(robot):
    """Controls arms a drive only inside its window: the joint's position_limit (standing-relative) for a 1:1 drive,
    the device-frame position_limit for an ankle crank."""
    desc, profile = Description.load(robot), load_profile(robot)
    pose = pose_joint_positions(desc, profile, start_pose(profile))
    joints = list(desc.joints)
    q = torch.tensor([[pose[n] for n in joints]], dtype=torch.float64)
    drive_map = DriveJointMap(desc, joints, dtype=torch.float64)
    at = dict(zip(drive_map.drive_names, drive_map.drive_state(q, torch.zeros_like(q))[0][0].tolist()))
    for name, d in desc.drives.items():
        if d.joints[0] in desc.hand_joints:
            # A hand motor has no arming window; its neutral, the URDF zero, may lie on a limit.
            lo, hi = desc.calibration_travel(d.joints[0])
            assert lo <= pose[d.joints[0]] <= hi, name
        elif d.crank is None:
            entry = desc.table["joints"][d.joints[0]]
            lo, hi = (float(b) + float(entry.get("standing_offset_rad", 0.0)) for b in entry["position_limit"])
            assert lo < pose[d.joints[0]] < hi, name
        else:
            lo, hi = d.position_limit_device
            assert lo < at[name] < hi, name


def test_the_v1_and_the_g1_start_a_session_standing():
    for robot in ("ethrc_v1", "g1_29dof_rev_1_0", "g1_29dof_with_hand_rev_1_0"):
        assert start_pose(load_profile(robot)) == "standing"
    with pytest.raises(ValueError, match="poses.start"):
        start_pose({"poses": {"start": "crouch"}})


def test_the_g1_home_pose_is_its_profiles_preset():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    preset_id = load_profile(desc.robot)["poses"]["home"]["preset"]
    presets = yaml.safe_load((desc.robot_dir / "position-presets.yaml").read_text())["presets"]
    positions = next(p for p in presets if p["preset_id"] == preset_id)["positions_rad"]
    home = home_pose(desc, load_profile(desc.robot))
    assert home == {n: pytest.approx(float(positions.get(n, 0.0))) for n in desc.joints}  # unlisted joints at zero


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_plant_holds_the_home_pose(robot):
    desc = Description.load(robot)
    joints = list(desc.joints)
    plant = PlantCore(desc, joints, 2, PlantCfg(robot=robot))
    home = home_pose(desc, load_profile(robot))
    q = torch.tensor([[home[n] for n in joints]] * 2)
    qd = torch.zeros_like(q)
    q_drive, _, _ = plant.map.drive_state(q, qd)
    hold = DriveDemand.pd(q_drive, plant.drive_stiffness.expand(2, -1), plant.drive_damping.expand(2, -1))
    plant.submit(hold, torch.zeros(2, dtype=torch.long))
    target = plant.pre_physics(0, q, qd)
    assert torch.isfinite(target).all()
    assert torch.allclose(target, q, atol=1e-4)  # at the target already: no torque, the target stays put


def test_a_built_asset_opens_only_for_its_robot(tmp_path):
    import json

    from humanoid_sim.model.asset import check_asset_robot

    usd = tmp_path / "g1" / "usd" / "robot.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n")
    (tmp_path / "g1" / "asset.json").write_text(json.dumps({
        **Description.load("g1_29dof_rev_1_0").identity(), "usd": "usd/robot.usda"}))
    check_asset_robot(usd, "g1_29dof_rev_1_0")
    with pytest.raises(ValueError, match="pass robot='g1_29dof_rev_1_0'"):
        check_asset_robot(usd, "ethrc_v1")
    loose = tmp_path / "loose.usda"
    loose.write_text("#usda 1.0\n")
    check_asset_robot(loose, "ethrc_v1")  # outside a built asset: not checked
