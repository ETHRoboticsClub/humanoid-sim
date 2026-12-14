"""TrainPlantCfg.solver_gains="demand" on Kamino at the training plant's 5 ms step: a reset demand's gains reach the
solver (with and without the drive graph), and an ankle crank answers a 0.1 rad step at 160/4.2 and settles, on a crank
shaft as light as the PACE fits make it, with and without the target lead.

The V1 hangs by its base on the rigid asset, without gravity (the step's settled error is then the hinges' friction's
alone). Every drive holds the pose it starts in at its baseline gains, the cranks at the fixture's 160 and 4.2.
"""
import pytest
import torch
from conftest import built_usd

from humanoid_sim.devices.demand import DriveDemand

PERIOD_NS = 5_000_000  # the training plant's Kamino step
CRANK_GAINS = (160.0, 4.2)  # fixture: humanoid-learning's walk gains for the cranks
CRANK_ARMATURE = 0.0015  # fixture: the lightest crank shaft the 2026-11-16 PACE fits gave (kg m^2)
STEP_RAD = 0.1
STEPS = 200  # 1 s


@pytest.fixture(autouse=True)
def clean_solver_output(capfd):
    yield
    output = "".join(capfd.readouterr())
    assert "possibly invalid inertia tensor" not in output
    assert "Contact buffer overflowed" not in output


def _cuda():
    pytest.importorskip("isaaclab_newton")
    if not torch.cuda.is_available():
        pytest.skip("physics checks run on CUDA")


@pytest.mark.physics
@pytest.mark.parametrize(("cuda_graph", "lead"), [(False, False), (True, False), (False, True)])
def test_demand_gains_reach_kamino_and_a_crank_step_settles_at_5ms(request, cuda_graph, lead):
    _cuda()
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg

    overrides = {"period_ns": PERIOD_NS}
    sim = SimCore(built_usd("ethrc_v1", joint_give=()), device="cuda:0", num_envs=2, fixed_base=True, solver="kamino",
                  period_ns=PERIOD_NS, gravity_m_s2=(0.0, 0.0, 0.0), physics_overrides=overrides)
    request.addfinalizer(sim.close)
    plant = RobotPlant(sim.backend.robot, TrainPlantCfg(
        reporting=False, feedback_sampling=False, cuda_graph=cuda_graph, solver_gains="demand", target_lead=lead,
        physics_overrides=overrides, randomization=[
            {"param": "joint_armature", "joints": "ankle_drive_.*", "dist": "uniform",
             "range": [CRANK_ARMATURE, CRANK_ARMATURE], "op": "set", "levels": False},
            {"param": "drive_stiffness", "dist": "uniform", "range": [0.94, 1.06], "op": "scale"}]))
    core, robot = plant.core, plant.robot
    cranks = [k for k, d in enumerate(core.map.drive_names) if plant.desc.drives[d].crank is not None]
    kp, kd = core.drive_stiffness.clone(), core.drive_damping.clone()
    kp[cranks], kd[cranks] = CRANK_GAINS
    ids = torch.arange(2, device="cuda:0")
    hold = plant.truth().drive.position_rad.clone()
    plant.reset(ids, demand=DriveDemand.pd(hold, kp.expand(2, -1), kd.expand(2, -1)))
    plant.pre_physics()  # writes the reset's solver gains before the step
    sim.backend.step()
    shafts = plant.solver_joint_ids[core.solver_map._lin_j[cranks]]
    realized = kp[cranks] * core.bank.p_scale[:, cranks]
    torch.testing.assert_close(robot.data.joint_stiffness.torch[:, shafts], realized.float())
    torch.testing.assert_close(robot.data.joint_damping.torch[:, shafts], kd[cranks].expand(2, -1).float())
    assert not core.solver_gains_changed

    crank = cranks[0]
    step = hold.clone()
    step[:, crank] += STEP_RAD
    plant.submit(DriveDemand.pd(step, kp.expand(2, -1), kd.expand(2, -1)), torch.full((2,), plant.t_ns, device="cuda:0"))
    trace, applied = [], []
    for _ in range(STEPS):
        plant.pre_physics()
        sim.backend.step()
        drive = plant.truth().drive
        trace.append(drive.position_rad[:, crank].clone())
        applied.append(core.last.applied[:, crank].clone())
    trace, applied = torch.stack(trace), torch.stack(applied)
    error = trace - step[:, crank]
    assert torch.isfinite(trace).all() and torch.isfinite(applied).all()
    assert not core.gain_warnings.any()
    assert error[-1].abs().max() < 0.02  # got there (the hinges' friction holds a few mrad off)
    late = trace[-STEPS // 4:]
    assert (late.amax(0) - late.amin(0)).max() < 1e-3  # settled: nothing ringing in the last 0.25 s
    peak = plant.desc.drives[core.map.drive_names[crank]].effort_peak
    assert applied[-STEPS // 4:].abs().max() < 0.5 * peak  # not riding the torque limit
