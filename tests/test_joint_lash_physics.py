"""Lash and the drive's closing on the link, on the solvers: a load on a link takes up the gap and then the spring
(``τ / k + b sign τ``), a drive that closes on the link regulates the link and reports it, and a give with play stays
stable at the ends of the fitted ranges under a shaking load at the training plant's 5 ms step: bounded, no energy
gained, nothing left ringing once the load is gone.

The V1 hangs by its base. The training plant (RobotPlant) steps it: its targets carry the play, and its drives hold
the pose they start in with the baseline PD. Loads on a given link are an internal ``+τ`` on the link and ``-τ`` on its
parent about the joint's axis, as in test_joint_give_physics; loads on the crank springs go through the ankle hinges.
"""
import math

import pytest
import torch
from conftest import built_usd

from humanoid_sim.devices.demand import DriveDemand

GIVE = ("hip_flexion_.*", "hip_abduction_.*", "hip_internal_rotation_.*", "knee_flexion_.*")
NOMINAL = {"stiffness_nm_per_rad": 20000.0, "damping_nm_s_per_rad": 2.0}
CRANK = {"stiffness_nm_per_rad": 5000.0, "damping_nm_s_per_rad": 0.3}
PERIOD_NS = 5_000_000  # the training plant's Kamino step
# Test inputs: loads (N m) on the given links, one per env: none, inside the fitted drive's noise, both ways, larger.
LOADS = (0.0, 0.5, -0.5, 6.0, -6.0, 12.0)


@pytest.fixture(autouse=True)
def clean_solver_output(capfd):
    yield
    output = "".join(capfd.readouterr())
    assert "possibly invalid inertia tensor" not in output
    assert "exceeded MJWarp limit" not in output
    assert "Contact buffer overflowed" not in output


def _cuda():
    pytest.importorskip("isaaclab_newton")
    if not torch.cuda.is_available():
        pytest.skip("physics checks run on CUDA")


def _names():
    from humanoid_sim.model.description import Description
    from humanoid_sim.transmissions.compliance import resolve_give

    return resolve_give(Description.load("ethrc_v1"), GIVE)


def _geometry(desc, robot, names):
    """Each given joint's parent and link body ids and its axis in the parent body's frame."""
    bodies = list(robot.body_names)
    parents, links, axes = [], [], []
    for name in names:
        parent, link = desc.usd_model.joint_bodies(name)
        frame0, _ = desc.usd_model.joint_frames(name)
        parents.append(bodies.index(parent))
        links.append(bodies.index(link))
        axes.append(frame0[:3, :3] @ desc.usd_model.joint_axis(name))
    return (torch.tensor(parents, device="cuda:0"), torch.tensor(links, device="cuda:0"),
            torch.tensor(axes, device="cuda:0", dtype=torch.float32))


def _run(*, specs=(), play=0.0035, link_feedback=True, loads=LOADS, steps=200, gravity=(0.0, 0.0, 0.0),
         shake_hz: float | None = None, release_after: int | None = None, compliance=False, hinge_load=0.0,
         period_ns=PERIOD_NS, record=False):
    """Hang the robot, hold the drives, load the given links (a static ``loads`` per env, or shaken at ``shake_hz``;
    removed after ``release_after`` steps) and step the training plant. Returns the state after the steps and, with
    ``record``, the give angle and the joint rate at every step. The simulation is closed."""
    from humanoid_sim.physics.crank_stops import _rotate
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg

    names = _names()
    envs = len(loads)
    spawn = {"joint_give": NOMINAL, "period_ns": period_ns, **({"ankle_compliance": CRANK} if compliance else {})}
    knobs = {"joint_give": {**NOMINAL, "play_rad": play}, "link_feedback": link_feedback, "period_ns": period_ns}
    if compliance:
        knobs["ankle_compliance"] = {**CRANK, "play_rad": play}
    sim = SimCore(built_usd("ethrc_v1", ankle_compliance=compliance, joint_give=names), device="cuda:0", num_envs=envs,
                  fixed_base=True, solver="kamino", gravity_m_s2=gravity, physics_overrides=spawn)
    try:
        plant = RobotPlant(sim.backend.robot, TrainPlantCfg(reporting=False, feedback_sampling=False,
                                                            randomization=list(specs), physics_overrides=knobs))
        sim.write_joint_state(*sim.joint_state())
        desc, core, robot = sim.desc, plant.core, sim.backend.robot
        assert plant.link_feedback == link_feedback
        cols = [core.solver_map.joint_names.index(n) for n in names]
        core.friction_relief[:, cols] = 0.0
        robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=torch.full((envs, len(cols)), 1e-6, device="cuda:0"), joint_ids=sim._to_solver[cols])
        parents, links, axes = _geometry(desc, robot, names)
        held = plant.truth().drive.position_rad.clone()
        plant.submit(DriveDemand.pd(held, core.drive_stiffness, core.drive_damping),
                     torch.zeros(envs, dtype=torch.int64, device="cuda:0"))
        load = torch.tensor(loads, device="cuda:0", dtype=torch.float32).unsqueeze(1).expand(envs, len(names))
        everyone = torch.arange(envs, device="cuda:0")
        both = torch.cat([parents, links]).unique()
        share = torch.zeros(len(names), len(both), device="cuda:0")
        for c in range(len(names)):
            share[c, (both == links[c]).nonzero()] = 1.0
            share[c, (both == parents[c]).nonzero()] = -1.0
        hinges = [j for lk in desc.linkages for j in lk.joints]
        hinge_ids = torch.tensor([core.map.joint_names.index(j) for j in hinges], device="cuda:0")
        series = {"give": [], "qd": [], "torque": []}
        for step in range(steps):
            on = release_after is None or step < release_after
            gain = (1.0 if shake_hz is None else math.sin(2 * math.pi * shake_hz * step * period_ns * 1e-9)) * on
            axis_w = _rotate(robot.data.body_link_pose_w.torch[:, parents, 3:], axes.expand(envs, -1, -1))
            wrench = torch.einsum("egx,gb->ebx", (gain * load).unsqueeze(-1) * axis_w, share).contiguous()
            robot.instantaneous_wrench_composer.add_forces_and_torques_index(
                forces=torch.zeros_like(wrench), torques=wrench, body_ids=both, env_ids=everyone, is_global=True)
            if compliance:
                core.external_torque[:, hinge_ids] = hinge_load * gain
            plant.pre_physics()
            sim.backend.step()
            if record:
                truth = plant.truth()
                series["give"].append(truth.joint_give_rad.clone())
                series["qd"].append(truth.joint_vel.clone())
                series["torque"].append(truth.drive.applied_torque_nm.clone())
        truth = plant.truth()
        measured = plant.measured()
        pose = robot.data.body_link_pose_w.torch
        return {"truth": truth, "reading": measured.drive.position_rad.clone(), "names": names, "desc": desc,
                "plant": plant, "load": load.clone(), "parents": parents, "links": links, "pose": pose.clone(),
                "series": {k: torch.stack(v) for k, v in series.items() if v}, "robot": robot, "geometry": (parents, links),
                "held": held, "kp": core.drive_stiffness.clone()}
    finally:
        sim.close()


def _link_angle(state):
    """Each given joint's link angle ``[E, G]`` from the bodies' poses (independent of the joint states)."""
    from humanoid_sim.physics.crank_stops import _matrix

    desc, pose = state["desc"], state["pose"]
    parents, links = state["geometry"]
    out = []
    for c, name in enumerate(state["names"]):
        frame0, frame1 = (torch.tensor(f[:3, :3], device="cuda:0", dtype=torch.float32)
                          for f in desc.usd_model.joint_frames(name))
        axis = torch.tensor(desc.usd_model.joint_axis(name), device="cuda:0", dtype=torch.float32)
        m = frame0.T @ _matrix(pose[:, parents[c], 3:]).transpose(-1, -2) @ _matrix(pose[:, links[c], 3:]) @ frame1
        sin = axis @ torch.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]]) / 2
        out.append(torch.atan2(sin, (m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2] - 1) / 2))
    return torch.stack(out, -1)


def _specs(k=(4000.0, 40000.0), b=(0.002, 0.005), c=(1.5, 3.5)):
    from humanoid_sim.randomization import ParamSpec

    return [ParamSpec("joint_give_stiffness", "uniform", k, "set"), ParamSpec("joint_give_play", "uniform", b, "set"),
            ParamSpec("joint_give_damping", "uniform", c, "set")]


@pytest.mark.physics
def test_a_load_takes_up_the_gap_then_the_spring_and_no_load_leaves_the_link_where_it_is():
    _cuda()
    from humanoid_sim.transmissions.compliance import give_deflection

    state = _run(specs=_specs(), steps=600)
    plant, truth = state["plant"], state["truth"]
    k, b = plant.params()["joint_give_stiffness"], plant.params()["joint_give_play"]
    torch.testing.assert_close(plant.play_rad[:, :len(state["names"])], b)
    assert b.min() >= 0.002 and b.max() <= 0.005 and (b[:, 0] != b[:, 1]).any()
    # Settled to a ripple: inside and at the edge of the gap the lash leaves a few microradians of numerical movement at the
    # step's own rate (under 0.015 rad/s at 5 ms, about 0.1 mrad of the second difference in the shaking test below).
    assert truth.joint_vel.abs().max() < 1.5e-2, "not settled"
    expected = give_deflection(state["load"], k, b)
    give = truth.joint_give_rad
    assert give[0].abs().max() < 1e-4  # no load, no deflection
    # Loaded the gap is taken up first: even half a newton metre puts the link at the gap's edge plus its spring.
    torch.testing.assert_close(give[1:], expected[1:], rtol=0.05, atol=5e-4)
    assert (give[1:].abs() > 0.8 * b[1:]).all()
    # The link is where the bodies' poses say: the drive's own side plus the give.
    names = list(state["desc"].joints)
    q = truth.joint_pos[:, [names.index(n) for n in state["names"]]]
    torch.testing.assert_close(_link_angle(state), q + give, rtol=0, atol=5e-4)


@pytest.mark.physics
def test_a_drive_that_closes_on_the_link_regulates_it_and_reports_it():
    _cuda()
    on = _run(link_feedback=True, loads=(6.0, -6.0, 12.0), steps=300)
    off = _run(link_feedback=False, loads=(6.0, -6.0, 12.0), steps=300)
    desc, names = on["desc"], on["names"]
    plant = on["plant"]
    drives = [plant.drives.index(next(n for n, d in desc.drives.items() if d.joints == (j,) and d.crank is None))
              for j in names]
    sign = torch.tensor([float(desc.drives[plant.drives[d]].sign) for d in drives], device="cuda:0")
    # On: the reading is the link's angle (drive frame); off: the drive's own side's.
    link_on = _link_angle(on)
    torch.testing.assert_close(on["reading"][:, drives], sign * link_on, rtol=0, atol=5e-4)
    link_off = _link_angle(off)
    torch.testing.assert_close(off["reading"][:, drives], sign * (link_off - off["truth"].joint_give_rad), rtol=0, atol=5e-4)
    # The P term is on what the drive reports: kp times the reading's error from the held angle is the torque it applies,
    # whichever side that reading is (the load is held, so the speed is about nil).
    for state in (on, off):
        error = state["held"][:, drives] - state["reading"][:, drives]
        torch.testing.assert_close(state["kp"][drives] * error, state["truth"].drive.applied_torque_nm[:, drives],
                                   rtol=0.05, atol=0.5)
    # So the two laws hold different things at the same load: the link sits the give's angle from where the drive side
    # sat, which is the stationary difference between the plants (more than a milliradian at these loads).
    assert (link_on - link_off).abs().max() > 1e-3
    torch.testing.assert_close(link_on - link_off, -off["truth"].joint_give_rad, rtol=0.0, atol=3e-3)


@pytest.mark.physics
@pytest.mark.parametrize("compliance, k_max", [(False, 40000.0), (True, 40000.0), (False, 1e5)])
def test_the_lash_stays_stable_at_the_ends_of_the_fitted_ranges_under_a_shaking_load_at_5_ms(compliance, k_max):
    """Gravity on, a 10 N m load shaking at 8 Hz on every given link (and on the ankle hinges with the crank springs),
    corner draws of the fitted stiffness (to 40,000 N m/rad; and to 100,000, stiffer than any fit), play and damping
    ranges, then no load: bounded, the energy not rising, nothing left ringing."""
    _cuda()
    from humanoid_sim.randomization import ParamSpec

    specs = [ParamSpec("joint_give_stiffness", "discrete_uniform", (4000.0, k_max), "set", quantum=k_max - 4000.0),
             ParamSpec("joint_give_play", "discrete_uniform", (0.002, 0.005), "set", quantum=0.003),
             ParamSpec("joint_give_damping", "discrete_uniform", (1.5, 3.5), "set", quantum=2.0)]
    if compliance:
        specs += [ParamSpec("ankle_spring_stiffness", "discrete_uniform", (3500.0, 8500.0), "set", quantum=5000.0),
                  ParamSpec("ankle_spring_play", "discrete_uniform", (0.004, 0.005), "set", quantum=0.001)]
    shake, hold = 400, 400  # 2 s shaken, 2 s released, at 5 ms
    state = _run(specs=specs, loads=(10.0,) * 16, steps=shake + hold, gravity=(0.0, 0.0, -9.81), shake_hz=8.0,
                 release_after=shake, compliance=compliance, hinge_load=10.0, record=True)
    plant, series = state["plant"], state["series"]
    corners = {(round(float(k), 0), round(float(b), 4), round(float(c), 1))
               for k, b, c in zip(plant.params()["joint_give_stiffness"][:, 0], plant.params()["joint_give_play"][:, 0],
                                  plant.params()["joint_give_damping"][:, 0], strict=True)}
    assert len(corners) >= 6, corners
    give, qd = series["give"], series["qd"]
    assert torch.isfinite(give).all() and torch.isfinite(qd).all()
    # Bounded: the give stays within the gap plus the softest spring's static deflection (with headroom), and the joint
    # rates within what the shaking and gravity drive.
    assert give.abs().max() < 0.05 and qd.abs().max() < 30.0
    # No energy gained, no chatter: after the load is gone the link settles; its speed in the last second is a small
    # share of the shaking's and does not grow from the first released second to the last.
    shaken = qd[shake // 2:shake].abs().amax()
    first, last = qd[shake:shake + hold // 2], qd[shake + hold // 2:]
    assert last.abs().amax() < max(0.05 * float(shaken), 5e-3), (float(last.abs().amax()), float(shaken))
    assert float(last.square().mean()) <= float(first.square().mean()) + 1e-6
    # Chatter shows in the step-to-step jitter of the give angle: its second difference over the last second, against
    # the gap, in every env.
    jitter = (give[-100:, :, :].diff(dim=0).diff(dim=0)).abs().amax()
    assert jitter < 2e-4, float(jitter)
    print(f"[lash shaking compliance={compliance} k_max={k_max:g}] peak |give| {float(give.abs().max()) * 1e3:.2f} mrad, peak |qd| "
          f"{float(qd.abs().max()):.2f} rad/s, released-state |qd| {float(last.abs().amax()):.4f} rad/s, jitter {float(jitter) * 1e3:.4f} mrad")
