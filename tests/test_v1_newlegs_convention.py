"""The new-legs V1 (``ethrc_v1_newlegs``) keeps today's V1 conventions, so a policy trained on it reads and commands its
ankles as on today's robot. A description check, against today's description rather than fixed values: every joint
turns about the same world axis at the zero pose (the forearms and hands excepted, which the delivery turned on
purpose), the ankle cranks turn the same way in device angle for the same foot motion, and the new crank stops and
hinge travel are mirror symmetric left to right."""

import numpy as np
import pytest
import torch

from humanoid_sim.model.description import Description

OLD, NEW = "ethrc_v1", "ethrc_v1_newlegs"
# Turned on purpose by the new delivery (forearms turned 90 deg, palms to the thighs).
TURNED = ("wrist_", "thumb_", "index_", "middle_", "ring_", "little_")


@pytest.fixture(scope="module")
def descs():
    return Description.load(OLD), Description.load(NEW)


def _world_axes(desc):
    """Each USD revolute joint's axis in world coordinates at the zero pose (the delivered pose)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(desc.usd_path))
    cache = UsdGeom.XformCache()
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        body = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
        world = cache.GetLocalToWorldTransform(body).ExtractRotationMatrix()
        local = Gf.Matrix3d(Gf.Rotation(joint.GetLocalRot0Attr().Get()))
        axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[joint.GetAxisAttr().Get()]
        v = np.array(axis * local * world)
        out[prim.GetName()] = v / np.linalg.norm(v)
    return out


def test_the_joints_and_their_order_are_todays(descs):
    old, new = descs
    assert list(new.joints) == list(old.joints)
    assert list(new.drives) == list(old.drives)


def test_every_joint_turns_about_todays_world_axis(descs):
    old, new = (_world_axes(d) for d in descs)
    names = [n for n in old if n in new and not n.startswith(TURNED)]
    assert {"ankle_inversion_l", "ankle_inversion_r", "ankle_dorsiflexion_l", "ankle_dorsiflexion_r", "ankle_drive_r_1",
            "knee_flexion_l", "knee_flexion_r"} <= set(names)
    wrong = {n: (old[n].round(3).tolist(), new[n].round(3).tolist()) for n in names if old[n] @ new[n] < 0.99}
    assert not wrong


@pytest.mark.parametrize("side", ["l", "r"])
def test_the_same_foot_motion_turns_the_cranks_the_same_way(descs, side):
    # Toes up (positive dorsiflexion) and positive inversion, from each model's flat foot: every crank's device angle
    # moves the same way in both models.
    for desc_old, desc_new in [descs]:
        signs = []
        for desc in (desc_old, desc_new):
            tr = desc.ankle_transmission(side, dtype=torch.float64)
            q = torch.zeros(2, dtype=torch.float64)
            signs.append(torch.sign(tr.jacobian(q)).numpy())
        np.testing.assert_array_equal(signs[0], signs[1])


@pytest.mark.parametrize("side", ["l", "r"])
def test_cranks_and_hinges_round_trip_over_the_travel(descs, side):
    _, desc = descs
    tr = desc.ankle_transmission(side, dtype=torch.float64)
    (p0, p1), (r0, r1) = desc.ankle_model.bounds(side)
    grid = np.stack(np.meshgrid(np.linspace(p0, p1, 41), np.linspace(r0, r1, 41)), -1).reshape(-1, 2)
    q = torch.as_tensor(grid[desc.ankle_model.feasible(grid, side)])
    assert len(q) > 400
    np.testing.assert_allclose(tr.cranks(q).numpy(), desc.ankle_model.cranks(q.numpy(), side)[0], atol=1e-10)
    back = tr.joints_from_cranks(tr.cranks(q), torch.zeros(2, dtype=torch.float64), iterations=20)
    np.testing.assert_allclose(back.numpy(), q.numpy(), atol=1e-9)


def test_crank_stops_and_hinge_travel_are_mirror_symmetric(descs):
    _, desc = descs
    for upper_or_lower in (0, 1):
        left = desc.drives[desc.ankle_cranks("l")[upper_or_lower]].position_limit_device
        right = desc.drives[desc.ankle_cranks("r")[upper_or_lower]].position_limit_device
        np.testing.assert_allclose(left, (-right[1], -right[0]), atol=1e-9)
    (lp, lr), (rp, rr) = desc.ankle_model.bounds("l"), desc.ankle_model.bounds("r")
    np.testing.assert_allclose(lp, rp, atol=2e-3)
    np.testing.assert_allclose(lr, (-rr[1], -rr[0]), atol=2e-3)


def test_the_new_travel_holds_todays(descs):
    # Every ankle pose today's robot allows (either side, mirrored into the left) is allowed on the new legs.
    old, new = descs
    g = np.stack(np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201)), -1).reshape(-1, 2)
    mirror = np.array([1.0, -1.0])
    today = g[old.ankle_model.feasible(g, "l") | old.ankle_model.feasible(g * mirror, "r")]
    assert new.ankle_model.feasible(today, "l").all()
    assert new.ankle_model.feasible(today * mirror, "r").all()
