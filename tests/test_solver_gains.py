"""PlantCfg.solver_gains: the solver PD at the baseline gains (default, unchanged) or at each env's reset demand's gains
("demand"), so the solver integrates the drive's PD and target shaping leaves it alone.

Fixture gains (not the description's): every drive at 1.5x its baseline P and 1.2x its D, the ankle cranks at 160 and
4.2 N m (s)/rad, the gains humanoid-learning's walk drives them at."""
import pytest
import torch

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.demand import LAW_DISABLED, DriveDemand
from humanoid_sim.devices.shaping import outside_stable_region
from humanoid_sim.model.description import Description
from humanoid_sim.timing import NS_PER_MS
from humanoid_sim.transmissions.drive_map import native_joint_names

D64 = torch.float64
CRANK_GAINS = (160.0, 4.2)
STEP_5MS = 5 * NS_PER_MS


@pytest.fixture(scope="module")
def desc():
    return Description.load("ethrc_v1")


def _plant(desc, mode=None, *, envs=2, native=True, period_ns=STEP_5MS, lead=False):
    cfg = PlantCfg(dtype=D64, physics_period_ns=period_ns, target_lead=lead,
                   **({} if mode is None else {"solver_gains": mode}))
    plant = PlantCore(desc, list(desc.joints), envs, cfg,
                      solver_joint_names=native_joint_names(desc) if native else None)
    plant.friction_relief.zero_()  # the shaped target then depends on the drive law alone
    return plant


def _gains(plant):
    """Per drive ``[D]``: 1.5x / 1.2x the baseline, the cranks at CRANK_GAINS."""
    kp, kd = plant.drive_stiffness * 1.5, plant.drive_damping * 1.2
    for k, name in enumerate(plant.map.drive_names):
        if plant.desc.drives[name].crank is not None:
            kp[k], kd[k] = CRANK_GAINS
    return kp, kd


def _standing(plant, envs):
    q = torch.tensor([plant.desc.joints[n].standing_offset_rad if n in plant.desc.joints else 0.0
                      for n in plant.solver_map.joint_names], dtype=D64)
    if plant.solver_map is not plant.map:  # the crank shafts at the standing pose's crank angles
        q_sem = torch.tensor([plant.desc.joints[n].standing_offset_rad for n in plant.map.joint_names], dtype=D64)
        drive, _, _ = plant.map.drive_state(q_sem.unsqueeze(0), torch.zeros(1, len(q_sem), dtype=D64))
        q = _solver_q(plant, drive[0], q)
    return q.expand(envs, -1).clone()


def _solver_q(plant, drive_q, q):
    """Solver joint positions with the 1:1 drives (crank shafts included) at drive-frame ``drive_q`` ``[D]``."""
    sm = plant.solver_map
    q = q.clone()
    q[sm._lin_j] = drive_q[sm._lin_d] * sm._lin_s + sm._lin_z
    return q


def _demand(plant, q, kp, kd, envs, offset=0.02):
    """PD demands ``offset`` rad past the drives' reading at ``q``."""
    drive, _, _ = plant.solver_map.drive_state(q, torch.zeros_like(q))
    return DriveDemand.pd(drive + offset, kp.expand(envs, -1), kd.expand(envs, -1))


def test_unknown_solver_gains_raise(desc):
    with pytest.raises(ValueError, match="solver_gains"):
        _plant(desc, "capture")


def test_joint_space_gains_batched_as_per_row(desc):
    plant = _plant(desc, native=False)
    standing = torch.tensor([desc.joints[n].standing_offset_rad for n in plant.map.joint_names], dtype=D64)
    kp = plant.drive_stiffness * torch.linspace(0.5, 2.0, plant.map.num_drives, dtype=D64)
    kd = plant.drive_damping * torch.linspace(2.0, 0.5, plant.map.num_drives, dtype=D64)
    k_rows, d_rows = plant.map.joint_space_gains(torch.stack([kp, 2 * kp]), torch.stack([kd, 3 * kd]), standing)
    for row, (k, d) in enumerate(((kp, kd), (2 * kp, 3 * kd))):
        k1, d1 = plant.map.joint_space_gains(k, d, standing)
        torch.testing.assert_close(k_rows[row], k1)
        torch.testing.assert_close(d_rows[row], d1)


@pytest.mark.parametrize("native", [True, False])
def test_baseline_is_unchanged(desc, native):
    """The default keeps k0, d0 at the baseline through a reset demand, flags nothing to write, and still warns of
    demands past twice the baseline."""
    plant = _plant(desc, native=native)
    assert plant.cfg.solver_gains == "baseline"
    k0, d0 = plant.k0.clone(), plant.d0.clone()
    kp, kd = _gains(plant)
    q = _standing(plant, 2)
    plant.reset(torch.arange(2), _demand(plant, q, kp, kd, 2))
    plant.refresh_solver_gains(torch.arange(2))
    torch.testing.assert_close(plant.k0, k0)
    torch.testing.assert_close(plant.d0, d0)
    assert not plant.solver_gains_changed
    plant.submit(_demand(plant, q, kp, kd, 2), torch.zeros(2, dtype=torch.long))
    expected = outside_stable_region(kp, kd, plant.drive_stiffness, plant.drive_damping)
    assert torch.equal(plant.gain_warnings, expected.expand(2, -1))


def test_demand_gains_follow_the_reset_demand(desc):
    """Each env's solver gains become its reset demand's realized gains (scales included), on the 1:1 joints and the
    native crank shafts; a disabled drive keeps its baseline; a reset without a demand leaves them; nothing warns."""
    plant = _plant(desc, "demand")
    bank, sm = plant.bank, plant.solver_map
    kp, kd = _gains(plant)
    bank.p_scale[1] = 1.1
    bank.d_scale[1] = 0.9
    q = _standing(plant, 2)
    demand = _demand(plant, q, kp, kd, 2)
    off = plant.map.drive_names.index("maxonHEJ70AL1")
    demand.law[0, off] = LAW_DISABLED
    plant.reset(torch.arange(2), demand)
    assert plant.solver_gains_changed
    realized_kp = kp * torch.tensor([[1.0], [1.1]], dtype=D64)
    realized_kd = kd * torch.tensor([[1.0], [0.9]], dtype=D64)
    realized_kp[0, off], realized_kd[0, off] = plant.drive_stiffness[off], plant.drive_damping[off]
    torch.testing.assert_close(plant.solver_stiffness, realized_kp)
    torch.testing.assert_close(plant.solver_damping, realized_kd)
    torch.testing.assert_close(plant.k0[:, sm._lin_j], realized_kp[:, sm._lin_d])  # native: every drive is 1:1
    torch.testing.assert_close(plant.d0[:, sm._lin_j], realized_kd[:, sm._lin_d])
    crank_cols = [sm.joint_names.index(n) for n in native_joint_names(desc)[len(desc.joints):]]
    torch.testing.assert_close(plant.k0[0, crank_cols], torch.full((4,), CRANK_GAINS[0], dtype=D64))
    plant.solver_gains_changed = False
    k0 = plant.k0.clone()
    plant.reset(torch.tensor([1]))
    torch.testing.assert_close(plant.k0, k0)
    plant.reset(torch.arange(2), demand)
    plant.submit(demand, torch.zeros(2, dtype=torch.long))
    assert not plant.gain_warnings.any()


def test_refresh_follows_redrawn_scales(desc):
    plant = _plant(desc, "demand")
    kp, kd = _gains(plant)
    q = _standing(plant, 2)
    plant.reset(torch.arange(2), _demand(plant, q, kp, kd, 2))
    plant.bank.p_scale[0] = 0.95
    plant.refresh_solver_gains(torch.tensor([0]))
    torch.testing.assert_close(plant.solver_stiffness[0], kp * 0.95)
    torch.testing.assert_close(plant.solver_stiffness[1], kp)


@pytest.mark.parametrize("native", [True, False])
def test_demand_gains_leave_the_pd_to_the_solver(desc, native):
    """At the demand's gains the shaped target is the drive's target, whatever the state: the solver's PD is the
    drive's. At the baseline it moves with the state (the excess gains are shaped). Native: every drive; hinge
    ankles: the 1:1 drives (the hinges' diagonal J^T K J is only the standing pose's)."""
    sm_cols = None
    targets = {}
    for mode in ("baseline", "demand"):
        plant = _plant(desc, mode, native=native)
        kp, kd = _gains(plant)
        q = _standing(plant, 2)
        demand = _demand(plant, q, kp, kd, 2)
        plant.reset(torch.arange(2), demand)
        sm = plant.solver_map
        sm_cols = sm._lin_j
        moved, qd = q.clone(), torch.zeros_like(q)
        moved[1, sm_cols] += 0.01
        qd[1, sm_cols] = 0.3
        both_q, both_qd = torch.stack([q[0], moved[1]]), qd
        targets[mode] = plant.pre_physics(0, both_q, both_qd)[:, sm_cols]
    torch.testing.assert_close(targets["demand"][0], targets["demand"][1])
    assert (targets["baseline"][0] - targets["baseline"][1]).abs().max() > 1e-3


@pytest.mark.parametrize("lead", [False, True])
def test_crank_step_is_stable_at_5ms_with_kamino_pd(desc, lead):
    """A crank's step response at 160/4.2 and a 5 ms step on Kamino's implicit joint PD (Newton 1.6.1,
    solvers/kamino/_src/kinematics/joints.py: the PD row adds dt kd + dt^2 kp to the joint's inertia), the shaft alone
    (inertia: fixture armature 0.0015 kg m^2, the lightest the PACE fits gave) and the target from the plant: with
    demand gains it settles on the target without overshoot growing; the plant is the code under test, the solver a
    stand-in for it."""
    plant = _plant(desc, "demand", envs=1, lead=lead)
    sm = plant.solver_map
    crank = plant.map.drive_names.index("maxonHEJ50L_ANK1")
    col = int(sm._lin_j[crank])
    kp, kd = _gains(plant)
    q = _standing(plant, 1)
    hold = _demand(plant, q, kp, kd, 1, offset=0.0)
    plant.reset(torch.arange(1), hold)
    step = hold.target_position_rad.clone()
    step[0, crank] += 0.1
    plant.submit(DriveDemand.pd(step, kp.expand(1, -1), kd.expand(1, -1)), torch.zeros(1, dtype=torch.long))
    inertia, dt = 0.0015, STEP_5MS * 1e-9
    k0, d0 = plant.k0[0, col].item(), plant.d0[0, col].item()
    qd = torch.zeros_like(q)
    trace = []
    for k in range(200):  # 1 s
        target = plant.pre_physics(k * STEP_5MS, q, qd)
        # Kamino's implicit PD row on the shaft: v+ = (I v + dt k0 (target - q)) / (I + dt d0 + dt^2 k0)
        v = (inertia * qd[0, col] + dt * k0 * (target[0, col] - q[0, col])) / (inertia + dt * d0 + dt * dt * k0)
        qd[0, col] = v
        q[0, col] = q[0, col] + dt * v
        plant.feedback(q, qd)
        drive, _, _ = sm.drive_state(q, qd)
        trace.append(drive[0, crank].item())
    error = torch.tensor(trace) - step[0, crank].item()
    assert torch.isfinite(error).all()
    assert error[-40:].abs().max() < 1e-4  # settled within the last 0.2 s
    assert (error[1:] * error[:-1] < 0).sum() <= 2  # no step-to-step sign flipping: no 100 Hz ringing
    assert not plant.gain_warnings.any()


def test_replay_refuses_or_reports_gain_warnings(desc):
    """A capture-gain replay refuses a run with gain warnings (its solver gains should leave none); a baseline-gain
    replay, which shapes the capture's gains as training does, reports them by drive."""
    from types import SimpleNamespace

    from humanoid_sim.replay.gains import check_run_gain_support
    from humanoid_sim.replay.replay import _run_steps

    plant = _plant(desc)
    kp, kd = _gains(plant)
    plant.submit(_demand(plant, _standing(plant, 2), kp, kd, 2), torch.zeros(2, dtype=torch.long))
    assert plant.gain_warnings.any()
    with pytest.raises(RuntimeError, match="gain support"):
        check_run_gain_support(plant)
    report = check_run_gain_support(plant, refuse=False)
    flagged = outside_stable_region(kp, kd, plant.drive_stiffness, plant.drive_damping)
    assert report["drive_warning"]
    assert report["warned_drives"] == [d for d, f in zip(plant.map.drive_names, flagged.tolist(), strict=True) if f]
    with pytest.raises(ValueError, match="solver_gains"):
        _run_steps(None, SimpleNamespace(), None, None, "demand")


def test_target_lead_moves_the_target_by_one_period_of_velocity(desc):
    """With the lead the shaped target is the one without it plus the period times the joint's velocity, so an
    implicit PD row's P term, ``k0 (target - q - dt qd+)``, is the step start's up to ``k0 dt (qd+ - qd)``."""
    targets = {}
    for lead in (False, True):
        plant = _plant(desc, "demand", lead=lead)
        kp, kd = _gains(plant)
        q = _standing(plant, 2)
        plant.reset(torch.arange(2), _demand(plant, q, kp, kd, 2))
        qd = torch.zeros_like(q)
        qd[:, plant.actuated] = 0.4
        targets[lead] = plant.pre_physics(0, q, qd)
    a = plant.actuated
    torch.testing.assert_close(targets[True][:, a] - targets[False][:, a], torch.full_like(targets[True][:, a], 0.4 * 5e-3))
    passive = [j for j in range(targets[True].shape[1]) if j not in set(a.tolist())]
    torch.testing.assert_close(targets[True][:, passive], targets[False][:, passive])
