"""The shaped step's stability on a light shaft (devices.shaping.shaped_damping_bound, PlantCore.step_warnings) and a
hung foot's crank drives at the training randomization's corners: the baseline scheme rings at the 5 ms step, the solver
gains "demand" (with or without the target lead) never do.

The solver is a stand-in for Kamino's implicit joint PD row (Newton 1.6.1, solvers/kamino/_src/kinematics/joints.py:
``k0 (target - q - dt qd+) - d0 qd+``), integrated with the plant's targets; the plant is the code under test.

Fixture values (not the description's): the cranks at 160 and 4.2 N m (s)/rad (humanoid-learning's walk), crank shaft
armatures over the range the 2026-11-16 PACE fits gave and above it, a foot of 0.01 kg m^2 behind an ankle spring of
350 N m/rad and 0.5 N m s/rad (crank frame), the drive gain scales at and past the walk's randomization (P 0.93 to 1.03,
D 0.94 to 1.06).
"""
import itertools
import math

import pytest
import torch

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.demand import DriveDemand
from humanoid_sim.devices.shaping import shaped_damping_bound, unstable_shaped_step
from humanoid_sim.model.description import Description
from humanoid_sim.timing import NS_PER_MS
from humanoid_sim.transmissions.drive_map import native_joint_names

D64 = torch.float64
STEP_NS = 5 * NS_PER_MS
DT = STEP_NS * 1e-9
CRANK_GAINS = (160.0, 4.2)
ARMATURES = (0.0015, 0.002, 0.0027, 0.0056)  # kg m^2: the lightest PACE crank row up to a heavy shaft
D_SCALES = (0.9, 0.94, 1.0, 1.06, 1.2)
P_SCALES = (0.93, 1.03)
FOOT_INERTIA, SPRING, SPRING_DAMPING = 0.01, 350.0, 0.5
RINGING_NM = 5.0  # peak to peak of the demanded torque at rest, a few N m


@pytest.fixture(scope="module")
def desc():
    return Description.load("ethrc_v1")


def _map_eigenvalues(J, K, D, k0, d0, lead):
    """Eigenvalues of one shaft's two-state step map on the implicit PD row with the drive law shaped on top."""
    den = J / DT + k0 * DT + d0
    alpha = (J / DT + d0 - D + (k0 * DT if lead else 0.0)) / den
    beta = K / den
    m = torch.tensor([[alpha, -beta], [DT * alpha, 1.0 - DT * beta]], dtype=D64)
    return torch.linalg.eigvals(m).abs()


def test_bound_is_the_step_maps_stability_edge():
    """The closed form agrees with the step map's spectral radius over a spread of shafts, gains and solver gains, with
    and without the lead; at the drive's own gains (solver gains "demand") nothing rings at any inertia."""
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        J, K, D, k0, d0 = (10 ** (torch.rand(1, generator=g, dtype=D64) * (hi - lo) + lo).item()
                           for lo, hi in ((-4, -1), (1, 3), (-1, 1.3), (1, 2.7), (-1, 1.2)))
        for lead in (False, True):
            rings = bool(unstable_shaped_step(torch.tensor(K), torch.tensor(D), torch.tensor(k0), torch.tensor(d0),
                                              torch.tensor(J), DT, lead=lead))
            radius = _map_eigenvalues(J, K, D, k0, d0, lead).max().item()
            margin = D / shaped_damping_bound(torch.tensor(K), torch.tensor(k0), torch.tensor(d0), torch.tensor(J), DT,
                                              lead=lead).item()
            if abs(margin - 1.0) > 1e-6:
                assert rings == (radius > 1.0), (J, K, D, k0, d0, lead, radius)
            assert not bool(unstable_shaped_step(torch.tensor(K), torch.tensor(D), torch.tensor(K), torch.tensor(D),
                                                 torch.tensor(J), DT, lead=lead))
            assert _map_eigenvalues(J, K, D, K, D, lead).max().item() < 1.0


def _plant(desc, mode, lead, envs):
    cfg = PlantCfg(dtype=D64, physics_period_ns=STEP_NS, solver_gains=mode, target_lead=lead)
    plant = PlantCore(desc, list(desc.joints), envs, cfg, solver_joint_names=native_joint_names(desc))
    plant.friction_relief.zero_()
    return plant


def _gains(plant):
    """The description's baseline on every drive, the cranks at CRANK_GAINS; and the crank drive indices."""
    kp, kd = plant.drive_stiffness.clone(), plant.drive_damping.clone()
    cranks = [k for k, n in enumerate(plant.map.drive_names) if plant.desc.drives[n].crank is not None]
    kp[cranks], kd[cranks] = CRANK_GAINS
    return kp, kd, cranks


@pytest.mark.parametrize(("mode", "lead"), [("baseline", False), ("demand", False), ("demand", True)])
def test_step_warnings_flag_a_light_crank_only_on_the_baseline(desc, mode, lead):
    plant = _plant(desc, mode, lead, 2)
    kp, kd, cranks = _gains(plant)
    shafts = plant.solver_map._lin_j[cranks]
    armature = torch.full((len(plant.solver_map.joint_names),), 1.0, dtype=D64)  # heavy everywhere
    armature[shafts] = torch.tensor([0.0015, 0.0056, 0.0015, 0.0056], dtype=D64)
    plant.set_drive_inertia(armature)
    hold = DriveDemand.pd(torch.zeros(2, plant.map.num_drives, dtype=D64), kp.expand(2, -1), kd.expand(2, -1))
    plant.reset(torch.arange(2), hold)
    plant.submit(hold, torch.zeros(2, dtype=torch.long))
    report = plant.step_report(kp, kd)
    light = [cranks[0], cranks[2]]
    expected = torch.zeros(plant.map.num_drives, dtype=torch.bool)
    if mode == "baseline":
        expected[light] = True
    assert torch.equal(plant.step_warnings, expected.expand(2, -1))
    assert [report[n]["rings"] for n in plant.map.drive_names] == expected.tolist()
    one = DriveDemand.pd(torch.zeros(1, plant.map.num_drives, dtype=D64), kp.expand(1, -1), kd.expand(1, -1))
    plant.reset(torch.tensor([0]), one)
    assert not plant.step_warnings[0].any()


def _hung_cranks(desc, mode, lead, seconds=1.0):
    """Every crank of a hung foot at every corner of (armature, D scale, P scale), one env each, holding the pose: the
    crank shaft (armature) on the implicit PD row, an ankle spring to a foot (FOOT_INERTIA), gravity on the foot.
    Returns the corners and the demanded torque per physics step ``[steps, E, cranks]``."""
    corners = list(itertools.product(ARMATURES, D_SCALES, P_SCALES))
    e = len(corners)
    plant = _plant(desc, mode, lead, e)
    kp, kd, cranks = _gains(plant)
    sm = plant.solver_map
    cols = sm._lin_j[cranks]
    J = torch.tensor([c[0] for c in corners], dtype=D64).unsqueeze(1).expand(-1, len(cranks))
    plant.bank.d_scale[:] = torch.tensor([c[1] for c in corners], dtype=D64).unsqueeze(1)
    plant.bank.p_scale[:] = torch.tensor([c[2] for c in corners], dtype=D64).unsqueeze(1)
    armature = torch.ones(e, len(sm.joint_names), dtype=D64)
    armature[:, cols] = J
    plant.set_drive_inertia(armature)
    q = torch.zeros(e, len(sm.joint_names), dtype=D64)
    qd = torch.zeros_like(q)
    hold_q, _, _ = sm.drive_state(q, qd)
    hold = DriveDemand.pd(hold_q, kp.expand(e, -1), kd.expand(e, -1))
    plant.reset(torch.arange(e), hold)
    plant.refresh_solver_gains(torch.arange(e))
    plant.submit(hold, torch.zeros(e, dtype=torch.long))
    k0, d0 = plant.k0[:, cols], plant.d0[:, cols]
    # the two DoFs of each crank: shaft angle x and spring deflection s; the foot is at x + s
    s, sd = torch.zeros_like(J), torch.zeros_like(J)
    q[:, cols] = 1e-3  # a small kick off the hold, so a marginal loop shows itself
    gravity = 0.3  # N m on the foot (fixture)
    m11, m12, m22 = J + FOOT_INERTIA, torch.full_like(J, FOOT_INERTIA), torch.full_like(J, FOOT_INERTIA)
    demanded = []
    for k in range(int(seconds / DT)):
        target = plant.pre_physics(k * STEP_NS, q, qd)[:, cols]
        x, xd = q[:, cols], qd[:, cols]
        # implicit rows: (M/dt + diag(d0 + dt k0, c + dt k)) v+ = M v/dt + [k0 (target - x), -k s] + gravity on both
        a11 = m11 / DT + d0 + DT * k0
        a12 = m12 / DT
        a22 = m22 / DT + SPRING_DAMPING + DT * SPRING
        b1 = (m11 * xd + m12 * sd) / DT + k0 * (target - x) + gravity
        b2 = (m12 * xd + m22 * sd) / DT - SPRING * s + gravity
        det = a11 * a22 - a12 * a12
        v1, v2 = (b1 * a22 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
        qd[:, cols], sd = v1, v2
        q[:, cols], s = x + DT * v1, s + DT * v2
        plant.feedback(q, qd)
        demanded.append(plant.last.demanded[:, cranks].clone())
    return corners, torch.stack(demanded), plant


@pytest.mark.parametrize(("mode", "lead"), [("demand", False), ("demand", True)])
def test_a_hung_foots_cranks_stay_quiet_on_demand_gains_and_ring_on_the_baseline(desc, mode, lead):
    """Peak to peak of each crank's demanded torque over the last half second: under "demand" (and with the lead) at
    most RINGING_NM at every corner, the lightest shaft at the highest D scale included; on the baseline the light shafts
    ring inside the walk's randomization (D 0.94 to 1.06), so the same test fails there."""
    corners, demanded, plant = _hung_cranks(desc, mode, lead)
    late = demanded[demanded.shape[0] // 2:]
    p2p = late.amax(0) - late.amin(0)  # [E, cranks]
    assert torch.isfinite(demanded).all()
    assert p2p.max() < RINGING_NM, [(corners[i], p2p[i].tolist()) for i in range(len(corners)) if p2p[i].max() >= RINGING_NM]
    assert not plant.step_warnings.any()

    corners, demanded, plant = _hung_cranks(desc, "baseline", False)
    late = demanded[demanded.shape[0] // 2:]
    p2p = (late.amax(0) - late.amin(0)).amax(1)
    in_draw = [i for i, (a, d, p) in enumerate(corners) if 0.94 <= d <= 1.06]
    ringing = [corners[i] for i in in_draw if p2p[i] >= RINGING_NM]
    assert ringing, "the baseline scheme no longer rings: the test lost its contrast"
    assert all(a <= 0.0027 for a, _, _ in ringing)  # the light shafts, not the heavy one
    # the plant's own check flags every corner that rang
    flagged = plant.step_warnings.any(1)
    assert all(bool(flagged[i]) for i in in_draw if p2p[i] >= RINGING_NM)


def test_demand_gains_follow_scales_changed_after_the_reset(desc):
    """A front end that changes the gain scales after the reset demand (a curriculum level, a probe) must refresh the
    solver gains, or the solver integrates the old ones and shaping carries the difference explicitly: then the shaped
    target depends on the state again. After refresh_solver_gains it does not."""
    plant = _plant(desc, "demand", True, 1)
    kp, kd, cranks = _gains(plant)
    sm = plant.solver_map
    q = torch.zeros(1, len(sm.joint_names), dtype=D64)
    hold_q, _, _ = sm.drive_state(q, torch.zeros_like(q))
    hold = DriveDemand.pd(hold_q, kp.expand(1, -1), kd.expand(1, -1))
    plant.reset(torch.arange(1), hold)
    plant.submit(hold, torch.zeros(1, dtype=torch.long))
    plant.bank.d_scale[:, cranks] = 1.2
    cols = sm._lin_j[cranks]

    def targets():
        out = []
        for v in (0.0, 1.0):
            qd = torch.zeros_like(q)
            qd[:, cols] = v
            out.append(plant.pre_physics(0, q, qd)[:, cols] - DT * qd[:, cols])  # the lead taken out
        return out

    still, moving = targets()
    assert (still - moving).abs().max() > 1e-4  # stale solver damping: the 20% excess is shaped explicitly
    plant.refresh_solver_gains(torch.arange(1))
    still, moving = targets()
    torch.testing.assert_close(still, moving)
    assert math.isclose(plant.solver_damping[0, cranks[0]].item(), 1.2 * CRANK_GAINS[1])
