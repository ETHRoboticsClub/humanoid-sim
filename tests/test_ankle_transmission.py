"""Golden tests: the torch ankle transmission against humanoid-urdf ``ankle_model``, the description geometry
and frame signs this package reads."""

import numpy as np
import pytest
import torch

from humanoid_sim.model.description import Description
from humanoid_sim.transmissions.ankle import AnkleTransmission

RNG = np.random.default_rng(0)
UNIT = RNG.uniform(-1.0, 1.0, size=(1024, 2))
# The V1 and its new-legs variant, whose roll axis passes the pitch axis at a distance (ankle_model schema v6).
ROBOTS = ("ethrc_v1", "ethrc_v1_newlegs")


@pytest.fixture(scope="module", params=ROBOTS)
def desc(request):
    return Description.load(request.param)


def poses(desc, side, n=256):
    """Hinge poses the crank stops allow, spread over the middle 80% of the side's hinge box, in URDF angles."""
    (p0, p1), (r0, r1) = desc.ankle_model.bounds(side)
    centre, half = np.array([(p0 + p1) / 2, (r0 + r1) / 2]), 0.4 * np.array([p1 - p0, r1 - r0])
    q = centre + UNIT * half
    q = q[desc.ankle_model.feasible(q, side)]
    assert len(q) >= n
    return q[:n]


@pytest.mark.parametrize("side", ["l", "r"])
def test_jacobian_matches_finite_difference(desc, side):
    tr = desc.ankle_transmission(side, dtype=torch.float64)
    q = torch.as_tensor(poses(desc, side, 32))
    eps = 1e-6
    fd = torch.stack([(tr.cranks(q + eps * e) - tr.cranks(q - eps * e)) / (2 * eps)
                      for e in torch.eye(2, dtype=torch.float64)], dim=-1)
    assert torch.allclose(tr.jacobian(q), fd, atol=1e-7)


@pytest.mark.parametrize("side", ["l", "r"])
def test_cranks_match_humanoid_urdf_ankle_model(desc, side):
    model = desc.ankle_model
    tr = desc.ankle_transmission(side, dtype=torch.float64)
    q = poses(desc, side)
    ref, _ = model.cranks(q, side)
    assert np.allclose(tr.cranks(torch.as_tensor(q)).numpy(), ref, atol=1e-12)
    # Both cranks read zero at the description's linkage neutral.
    assert np.allclose(tr.cranks(torch.as_tensor(model.neutral(side))).numpy(), 0.0, atol=1e-12)


def test_float32_batched_and_power_consistent(desc):
    tr = desc.ankle_transmission("l", dtype=torch.float32)
    q = torch.as_tensor(poses(desc, "l"), dtype=torch.float32).reshape(16, 16, 2)
    qd = torch.randn_like(q)
    theta, omega, jac = tr.crank_state(q, qd)
    assert theta.shape == (16, 16, 2) and jac.shape == (16, 16, 2, 2)
    tau_m = torch.randn_like(q)
    # Power through the transmission is conserved: tau_m . omega == (J^T tau_m) . qd
    tau_q = AnkleTransmission.joint_torque(jac, tau_m)
    assert torch.allclose((tau_m * omega).sum(-1), (tau_q * qd).sum(-1), atol=1e-4)


@pytest.mark.parametrize("side", ["l", "r"])
def test_joints_from_cranks_inverts(desc, side):
    tr = desc.ankle_transmission(side, dtype=torch.float64)
    q = torch.as_tensor(poses(desc, side))
    back = tr.joints_from_cranks(tr.cranks(q), torch.as_tensor(desc.ankle_neutral(side), dtype=torch.float64))
    assert torch.allclose(back, q, atol=1e-10)


def test_the_new_legs_roll_axis_passes_below_the_pitch_axis():
    # The variant the parametrized tests cover really has the offset (else they would test nothing new).
    desc = Description.load("ethrc_v1_newlegs")
    for side in ("l", "r"):
        assert abs(desc.ankle_transmission(side).roll_offset) > 1e-3
