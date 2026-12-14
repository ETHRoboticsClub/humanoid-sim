"""A hung V1's drives at rest on Kamino at the training plant's 5 ms step, over the corners of the drive randomization:
with the solver PD at the baseline gains (shaping) a light crank shaft rings at the step (its demanded torque flips sign
every step), with solver gains "demand" (and the target lead) no drive does.

The V1 hangs by its fixed base, under gravity, on the asset with the crank springs (the foot behind a spring, so the
crank shaft moves its armature alone at high frequency), every drive holding the pose it starts in. Fixture values
(not the description's): the cranks at 160 and 4.2 N m (s)/rad (humanoid-learning's walk), every other drive at its
baseline; per env one corner of crank shaft armature x D scale x P scale, the scales on every drive; the crank springs
at 150 N m/rad and 0.3 N m s/rad (a stiff spring ties the foot's inertia to the shaft and hides the ringing).
"""
import itertools

import pytest
import torch
from conftest import built_usd

from humanoid_sim.devices.demand import DriveDemand

PERIOD_NS = 5_000_000
CRANK_GAINS = (160.0, 4.2)
ARMATURES = (0.0015, 0.002, 0.0027, 0.0056)  # kg m^2: the lightest PACE crank row up to a heavy shaft
D_SCALES = (0.9, 0.94, 1.0, 1.06, 1.2)  # the walk draws 0.94 to 1.06 on the cranks
P_SCALES = (0.93, 1.03)  # the walk's draw
SPRING = {"stiffness_nm_per_rad": 150.0, "damping_nm_s_per_rad": 0.3}  # about the walk plant's order (275); at 600 nothing rings
STEPS = 200  # 1 s
RINGING_NM = 5.0  # peak to peak of a demanded torque at rest over the last half second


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


def _hang(request, mode: str, lead: bool):
    """Peak to peak demanded torque ``[E, D]`` over the last half second, the corners, the crank drive indices and the
    plant's step warnings ``[E, D]``."""
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg

    corners = list(itertools.product(ARMATURES, D_SCALES, P_SCALES))
    e, dev = len(corners), "cuda:0"
    overrides = {"period_ns": PERIOD_NS, "ankle_compliance": SPRING}
    sim = SimCore(built_usd("ethrc_v1", ankle_compliance=True), device=dev, num_envs=e, fixed_base=True,
                  solver="kamino", period_ns=PERIOD_NS, physics_overrides=overrides)
    request.addfinalizer(sim.close)
    plant = RobotPlant(sim.backend.robot, TrainPlantCfg(reporting=False, feedback_sampling=False, solver_gains=mode,
                                                        target_lead=lead, physics_overrides=overrides))
    core, robot = plant.core, plant.robot
    cranks = [k for k, d in enumerate(core.map.drive_names) if plant.desc.drives[d].crank is not None]
    shafts = plant.solver_joint_ids[core.solver_map._lin_j[cranks]]
    armature = torch.tensor([c[0] for c in corners], device=dev).unsqueeze(1).expand(-1, len(cranks)).contiguous()
    robot.write_joint_armature_to_sim_index(armature=armature, joint_ids=shafts)
    core.set_drive_inertia(robot.data.joint_armature.torch[:, plant.solver_joint_ids])
    kp, kd = core.drive_stiffness.clone(), core.drive_damping.clone()
    kp[cranks], kd[cranks] = CRANK_GAINS
    ids = torch.arange(e, device=dev)
    hold = DriveDemand.pd(plant.truth().drive.position_rad.clone(), kp.expand(e, -1), kd.expand(e, -1))
    plant.reset(ids, demand=hold)
    core.bank.d_scale[:] = torch.tensor([c[1] for c in corners], device=dev, dtype=core.bank.d_scale.dtype).unsqueeze(1)
    core.bank.p_scale[:] = torch.tensor([c[2] for c in corners], device=dev, dtype=core.bank.p_scale.dtype).unsqueeze(1)
    core.refresh_solver_gains(ids)  # the scales changed after the reset demand
    plant.submit(hold, torch.full((e,), plant.t_ns, device=dev))
    demanded = []
    for _ in range(STEPS):
        plant.pre_physics()
        sim.backend.step()
        plant.truth()
        demanded.append(core.last.demanded.clone())
    demanded = torch.stack(demanded)
    assert torch.isfinite(demanded).all()
    late = demanded[STEPS // 2:]
    if mode == "demand":  # the solver integrates each env's realized gains
        torch.testing.assert_close(robot.data.joint_damping.torch[:, shafts],
                                   (kd[cranks] * core.bank.d_scale[:, cranks]).float())
    return late.amax(0) - late.amin(0), corners, cranks, core.step_warnings.clone()


@pytest.mark.physics
@pytest.mark.parametrize("lead", [False, True])
def test_no_drive_rings_at_rest_on_demand_gains(request, lead):
    _cuda()
    p2p, corners, _, warnings = _hang(request, "demand", lead)
    worst = p2p.amax(1)
    assert worst.max() < RINGING_NM, [(corners[i], float(worst[i])) for i in range(len(corners)) if worst[i] >= RINGING_NM]
    assert not warnings.any()


@pytest.mark.physics
def test_a_light_crank_rings_at_rest_on_the_baseline(request):
    """The contrast: the same hang with the solver at the baseline gains rings on the light crank shafts inside the
    walk's draw, and the plant's step check flags each env that rang."""
    _cuda()
    p2p, corners, cranks, warnings = _hang(request, "baseline", False)
    crank_p2p = p2p[:, cranks].amax(1)
    in_draw = [i for i, (_, d, _) in enumerate(corners) if 0.94 <= d <= 1.06]
    rang = [i for i in in_draw if crank_p2p[i] >= RINGING_NM]
    assert rang, "the baseline no longer rings: the test lost its contrast"
    assert all(corners[i][0] <= 0.0027 for i in rang)
    assert all(bool(warnings[i, cranks].any()) for i in rang)
