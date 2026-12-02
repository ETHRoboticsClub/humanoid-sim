"""The ankle's modes on the crank springs, on Kamino at the training plant's 5 ms step: the foot's pitch is a spring of its own
stiffness beyond a small gap and its roll a spring of its own, whatever the two cranks' springs would tie them to; with the
cranks not closing on the link the drive's readings do not see any of it while the foot does; both feet on the floor, a load
that goes from one way to the other gives the softer ankle (the left, a soft zone of 34 mrad half width and 116 N m/rad, against 2.5 mrad and 188) the larger tilt; and the plant stays
stable at the ends of the ranges under a shaking load.

The first two hang the V1 by its base without gravity, hold the cranks with their drives' baseline PD and put a static torque on
the ankle hinges with the hinges' Coulomb friction all but removed. The foot's deflection is its hinge angles less the pose the
cranks' readings imply through the rigid linkage (as in test_ankle_compliance_physics).
"""
import math

import pytest
import torch
from conftest import built_usd

from humanoid_sim.devices.demand import DriveDemand

PERIOD_NS = 5_000_000  # the training plant's Kamino step
PLAY = {"l": 0.034, "r": 0.0025}  # test inputs: the half play of each ankle's pitch, rad
PITCH = {"l": 116.0, "r": 188.0}  # test inputs: each ankle's pitch stiffness beyond the play, N m/rad
ROLL = {"l": 455.0, "r": 260.0}  # test inputs: each ankle's roll stiffness, N m/rad
DAMPING = 0.5  # test input: the springs' damping, N m s/rad
# Hinge torques (pitch, roll), N m, the same on both ankles: none, toes up, toes down, roll one way, roll the other.
LOAD = 2.0  # test input: the pitch torque on each ankle hinge of the floor check, N m, each way (a change of 4 N m)
LOADS = ((0.0, 0.0), (4.0, 0.0), (-4.0, 0.0), (0.0, 5.0), (0.0, -5.0))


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


def _gains(desc):
    """The cranks' equal stiffness per ankle, by crank drive: the stiffer of the two modes' wanted stiffness over the squares of
    J's columns at the standing pose, with 5 % to spare (the springs' own caps the modes)."""
    out = {}
    for lk in desc.linkages:
        q = torch.tensor([desc.joints[n].standing_offset_rad for n in lk.joints], dtype=torch.float64)
        jac = desc.ankle_transmission(lk.side, dtype=torch.float64).jacobian(q)
        wanted = max(1.3 * PITCH[lk.side] / float(jac[:, 0].square().sum()), 1.3 * ROLL[lk.side] / float(jac[:, 1].square().sum()))
        out[lk.upper] = out[lk.lower] = 1.05 * wanted
    return out


def _knobs(desc, link_feedback):
    by_hinge = lambda table: {lk.joints[0]: table[lk.side] for lk in desc.linkages}  # noqa: E731
    spawn = {"ankle_compliance": {"stiffness_nm_per_rad": _gains(desc), "damping_nm_s_per_rad": DAMPING},
             "period_ns": PERIOD_NS}
    knobs = {"ankle_compliance": {**spawn["ankle_compliance"], "pitch_play_rad": by_hinge(PLAY),
                                  "pitch_stiffness_nm_per_rad": by_hinge(PITCH), "roll_stiffness_nm_per_rad": by_hinge(ROLL)},
             "link_feedback": link_feedback, "period_ns": PERIOD_NS}
    return spawn, knobs


def _hang(link_feedback, *, loads=LOADS, steps=800, specs=(), gravity=(0.0, 0.0, 0.0), shake_hz: float | None = None,
          shake_load=None):
    """Hang the robot, hold the cranks, load the hinges (a static ``loads`` per env, or ``shake_load`` shaken at ``shake_hz``)
    and step the training plant. Returns the settled state; the simulation is closed."""
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg

    envs = len(loads)
    spawn, knobs = _knobs(sim_desc(), link_feedback)
    sim = SimCore(built_usd("ethrc_v1", ankle_compliance=True), device="cuda:0", num_envs=envs, fixed_base=True,
                  solver="kamino", gravity_m_s2=gravity, physics_overrides=spawn)
    try:
        desc = sim.desc
        plant = RobotPlant(sim.backend.robot, TrainPlantCfg(reporting=False, feedback_sampling=False,
                                                            randomization=list(specs), physics_overrides=knobs))
        sim.write_joint_state(*sim.joint_state())
        core, robot = plant.core, sim.backend.robot
        hinges = [j for lk in desc.linkages for j in lk.joints]
        ids = torch.tensor([core.map.joint_names.index(j) for j in hinges], device="cuda:0")
        cols = [core.solver_map.joint_names.index(j) for j in hinges]
        core.friction_relief[:, cols] = 0.0
        robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=torch.full((envs, len(cols)), 1e-6, device="cuda:0"), joint_ids=sim._to_solver[cols])
        load = torch.tensor(shake_load or loads, device="cuda:0", dtype=torch.float32).repeat(1, len(desc.linkages))
        held = plant.truth().drive.position_rad.clone()
        plant.submit(DriveDemand.pd(held, core.drive_stiffness, core.drive_damping),
                     torch.zeros(envs, dtype=torch.int64, device="cuda:0"))
        series = []
        for step in range(steps):
            gain = 1.0 if shake_hz is None else math.sin(2 * math.pi * shake_hz * step * PERIOD_NS * 1e-9)
            core.external_torque[:, ids] = load * gain
            plant.pre_physics()
            sim.backend.step()
            if shake_hz is not None:
                series.append(torch.cat([plant.truth().ankle_spring_rad, plant.truth().joint_vel], 1))
        truth = plant.truth()
        return {"truth": truth, "plant": plant, "desc": desc, "load": load.clone(), "core": core,
                "series": torch.stack(series) if series else None}
    finally:
        sim.close()


def sim_desc():
    from humanoid_sim.model.description import Description

    return Description.load("ethrc_v1")


def _per_side(state):
    """Per ankle: the foot's deflection past the pose the cranks' readings imply (pitch, roll), the springs' stiffness and the
    nominal half play of its pitch."""
    desc, truth, core = state["desc"], state["truth"], state["core"]
    plant = state["plant"]
    names = list(desc.joints)
    out = []
    for k, lk in enumerate(desc.linkages):
        tr = desc.ankle_transmission(lk.side, device="cuda:0", dtype=torch.float64)
        q = truth.joint_pos[:, [names.index(j) for j in lk.joints]].double()
        drives = [core.map.drive_names.index(d) for d in (lk.upper, lk.lower)]
        theta = truth.drive.position_rad[:, drives].double()
        rigid = tr.joints_from_cranks(theta, q, iterations=20)
        spring = [plant.cranks.index(d) for d in (lk.upper, lk.lower)]
        out.append({"side": lk.side, "deflection": q - rigid, "theta": theta, "jac": tr.jacobian(q),
                    "k": plant.robot.data.joint_stiffness.torch[:, plant.spring_ids[spring]].double(),
                    "load": state["load"][:, 2 * k:2 * k + 2].double()})
    return out


@pytest.mark.physics
def test_the_foot_plays_in_pitch_and_is_a_spring_in_roll_and_the_readings_see_neither():
    _cuda()
    state = _hang({"ankle_compliance": False})
    assert state["truth"].joint_vel.abs().max() < 0.05, "not settled"
    for side in _per_side(state):
        play, kp, kr = PLAY[side["side"]], PITCH[side["side"]], ROLL[side["side"]]
        load = side["load"]
        d = side["deflection"]
        assert d[0].abs().max() < 1e-3  # no load, no deflection
        # the pitch: the gap's edge plus the pitch spring beyond it; the roll: its own spring, whichever way it is loaded
        torch.testing.assert_close(d[1:3, 0], load[1:3, 0] / kp + play * torch.sign(load[1:3, 0]), rtol=0.15, atol=3e-3)
        torch.testing.assert_close(d[3:, 1], load[3:, 1] / kr, rtol=0.15, atol=2e-3)
        # no play in the roll, and a roll load puts next to no torque on the pitch, which stays inside its gap; a pitch load
        # puts the roll within a few mrad
        assert d[3:, 0].abs().max() < play + 2e-3 and d[1:3, 1].abs().max() < 5e-3
        assert (d[1:3, 0].abs() > 0.5 * abs(float(load[1, 0])) / kp).all()
    # Closing on the link instead (the lash plant's cranks): the drive reports the springs' far side, so the foot is where the
    # readings put it although the springs are deflected by the play and the load: the readings do see it.
    seen = _hang({"ankle_compliance": True})
    for side in _per_side(seen):
        assert side["deflection"].abs().max() < 3e-3
    assert seen["truth"].ankle_spring_rad.abs().max() > 0.02
    assert state["truth"].ankle_spring_rad.abs().max() > 0.02  # with the cranks' own side reported the springs deflect as much


@pytest.mark.physics
def test_the_lean_sweeps_signature_the_left_takes_up_its_soft_zone_within_a_newton_metre_then_springs():
    """The robot's lean sweep (ankle_fit.json): the left ankle takes up about 4 deg within about 1 N m, then 116 N m/rad; the
    right is a plain spring of 188 N m/rad with next to no play."""
    _cuda()
    state = _hang({"ankle_compliance": False}, loads=((-1.0, 0.0), (1.0, 0.0), (4.0, 0.0)))
    assert state["truth"].joint_vel.abs().max() < 0.05, "not settled"
    left, right = _per_side(state)
    for side, soft in ((left, True), (right, False)):
        d = side["deflection"][:, 0]
        zone, spring = float(d[1] - d[0]), float(d[2] - d[1])
        print(f"[lean] {side['side']}: +-1 N m moves the foot {zone * 57.2958:.2f} deg, 1 to 4 N m a further {spring * 57.2958:.2f} deg"
              f" ({3.0 / spring:.0f} N m/rad)")
        assert spring == pytest.approx(3.0 / PITCH[side["side"]], rel=0.25)  # then the spring
        if soft:
            assert 3.0 < zone * 57.2958 < 6.0  # about 4 deg of soft zone and the spring's share of 2 N m, within 1 N m
        else:
            assert zone < 0.03  # a few mrad of play and the spring's share of 2 N m


@pytest.mark.physics
def test_the_modes_are_randomized_per_ankle_and_reach_the_foot():
    _cuda()
    from humanoid_sim.randomization import ParamSpec

    specs = [ParamSpec("ankle_pitch_stiffness", "discrete_uniform", (0.7, 1.3), "scale", quantum=0.6),
             ParamSpec("ankle_roll_stiffness", "discrete_uniform", (0.7, 1.3), "scale", quantum=0.6),
             ParamSpec("ankle_pitch_play", "discrete_uniform", (0.0, 2.0), "scale", quantum=1.0)]
    state = _hang({"ankle_compliance": False}, loads=((4.0, 5.0),) * 12, specs=specs, steps=800)
    plant = state["plant"]
    params = plant.params()
    torch.testing.assert_close(plant.mode_stiffness[:, :, 0], params["ankle_pitch_stiffness"])
    assert len(params["ankle_pitch_stiffness"][:, 0].unique()) >= 2 and len(params["ankle_pitch_play"][:, 0].unique()) >= 2
    for k, side in enumerate(_per_side(state)):  # the foot's pitch and roll deflections follow each env's own draw
        load = side["load"]
        want_pitch = load[:, 0] / params["ankle_pitch_stiffness"][:, k].double() + params["ankle_pitch_play"][:, k].double()
        want_roll = load[:, 1] / params["ankle_roll_stiffness"][:, k].double()
        torch.testing.assert_close(side["deflection"][:, 0], want_pitch, rtol=0.15, atol=3e-3)
        torch.testing.assert_close(side["deflection"][:, 1], want_roll, rtol=0.15, atol=3e-3)


@pytest.mark.physics
def test_the_plant_stays_stable_at_the_ends_of_the_ranges_under_a_shaking_load_at_5_ms():
    """Gravity on, a 10 N m pitch and roll torque shaking at 8 Hz on the hinges, the stiffest and softest springs, no play and
    one and a half times it, the least and most damping, then no load."""
    _cuda()
    from humanoid_sim.randomization import ParamSpec

    specs = [ParamSpec("ankle_pitch_stiffness", "discrete_uniform", (0.7, 1.3), "scale", quantum=0.6),
             ParamSpec("ankle_roll_stiffness", "discrete_uniform", (0.7, 1.3), "scale", quantum=0.6),
             ParamSpec("ankle_pitch_play", "discrete_uniform", (0.0, 2.0), "scale", quantum=2.0),
             ParamSpec("ankle_spring_damping", "discrete_uniform", (0.05, 1.0), "set", quantum=0.95)]
    state = _hang({"ankle_compliance": False}, loads=((10.0, 4.0),) * 16, steps=800, specs=specs,
                  gravity=(0.0, 0.0, -9.81), shake_hz=8.0)
    plant, series = state["plant"], state["series"]
    stiffness = plant.params()["ankle_pitch_stiffness"]
    assert len({round(float(k), 1) for k in stiffness.flatten()}) >= 3  # both ends of each ankle's range
    assert torch.isfinite(series).all() and torch.isfinite(state["truth"].joint_pos).all()
    spring, qd = series[..., :4], series[..., 4:]
    assert spring.abs().max() < 0.4 and qd.abs().max() < 50.0


@pytest.mark.physics
def test_both_feet_on_the_floor_a_load_the_other_way_tilts_the_side_with_more_play_further():
    """The structure's signature: with both feet flat on the floor, a load taken from one way to the other (a pitch torque on
    both ankle hinges, ``LOAD`` N m each way; the floor takes it as the foot's moment, the springs as the shank's) moves each
    ankle's unobserved tilt (the foot's deflection past the pose the cranks' readings imply: what the torso's IMU shows beyond
    the joint encoders' forward kinematics on that chain) by the small gap and the pitch spring beyond it, so the left ankle (a
    34 mrad soft zone, then 116 N m/rad) tilts several times as far as the right (2.5 mrad, then 188)."""
    _cuda()
    from humanoid_sim.model.poses import initial_pose
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg

    desc = sim_desc()
    usd = built_usd("ethrc_v1", ankle_compliance=True)
    q0, height = initial_pose(usd, "ethrc_v1", "standing")
    spawn, knobs = _knobs(desc, {"ankle_compliance": False})
    envs = 2
    sim = SimCore(usd, device="cuda:0", num_envs=envs, fixed_base=False, base_height_m=height + 0.003, solver="kamino",
                  physics_overrides=spawn)
    try:
        plant = RobotPlant(sim.backend.robot, TrainPlantCfg(reporting=False, feedback_sampling=False,
                                                            physics_overrides=knobs))
        sim.write_joint_state(q0.to("cuda:0").expand(envs, -1).clone(), torch.zeros(envs, len(q0), device="cuda:0"))
        core = plant.core
        pitch_ids = torch.tensor([core.map.joint_names.index(lk.joints[0]) for lk in desc.linkages], device="cuda:0")
        held = plant.truth().drive.position_rad.clone()
        plant.submit(DriveDemand.pd(held, 3.0 * core.drive_stiffness, core.drive_damping),
                     torch.zeros(envs, dtype=torch.int64, device="cuda:0"))

        def settle(load):
            for _ in range(600):
                core.external_torque[:, pitch_ids] = load
                plant.pre_physics()
                sim.backend.step()
            state = {"truth": plant.truth(), "plant": plant, "desc": desc, "core": core,
                     "load": torch.zeros(envs, 4, device="cuda:0")}
            assert torch.isfinite(state["truth"].joint_pos).all() and state["truth"].joint_vel.abs().max() < 1.0
            out = {}
            for side, lk in zip(_per_side(state), desc.linkages, strict=True):
                drives = [core.map.drive_names.index(d) for d in (lk.upper, lk.lower)]
                tau_d = state["truth"].drive.applied_torque_nm[:, drives].double()
                tau = -(side["jac"].transpose(-1, -2) @ tau_d.unsqueeze(-1)).squeeze(-1)  # the hinges' load the cranks hold
                gap = torch.stack([PLAY[side["side"]] * torch.sign(tau[:, 0]), torch.zeros_like(tau[:, 0])], 1)
                expected = tau[:, 0] / PITCH[side["side"]] + gap[:, 0]
                out[side["side"]] = {"tilt": side["deflection"][:, 0], "torque": tau[:, 0], "expected": expected}
            return out

        back, forward = settle(-LOAD), settle(LOAD)
        moved = {s: (forward[s]["tilt"] - back[s]["tilt"]).abs() for s in "lr"}
        for s in "lr":
            print(f"[floor] {s}: tilt {back[s]['tilt'].tolist()} -> {forward[s]['tilt'].tolist()} rad (statics "
                  f"{back[s]['expected'].tolist()} -> {forward[s]['expected'].tolist()}), pitch torque "
                  f"{back[s]['torque'].tolist()} -> {forward[s]['torque'].tolist()} N m, half play {PLAY[s]}")
            assert (back[s]["torque"] * forward[s]["torque"] < 0).all(), "the load did not change the ankle's side"
            for phase in (back, forward):  # the foot is where the gap and the spring put it, floor or not
                torch.testing.assert_close(phase[s]["tilt"], phase[s]["expected"], rtol=0.15, atol=4e-3)
            assert (moved[s] > 1.6 * PLAY[s]).all()  # at least most of the gap's width, crossed
        print(f"[floor] the left ankle tilts {float((moved['l'] - moved['r']).mean()) * 57.2958:.2f} deg more than the right "
              f"(left {float(moved['l'].mean()) * 57.2958:.2f}, right {float(moved['r'].mean()) * 57.2958:.2f} deg)")
        ratio = moved["l"] / moved["r"]
        print(f"[floor] left over right: {ratio.tolist()}")
        assert (ratio > 2.5).all()  # the soft zone and the softer spring: far more give on the left
    finally:
        sim.close()
