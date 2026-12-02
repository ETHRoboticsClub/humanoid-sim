"""Pitch lash on the crank springs, on Kamino at the training plant's 5 ms step: the foot plays in its pitch by the gap and
then deflects by the spring, deflects in its roll by the spring alone, and with the cranks not closing on the link the drive's
readings do not see any of it while the foot does; both feet on the floor, a load that goes from one way to the other moves the
side with the larger play further (the signature measured on the V1's structure); and the plant stays stable at the ends of the
ranges under a shaking load.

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
PLAY = {"l": 0.030, "r": 0.008}  # test inputs: the half play of each ankle's pitch, rad
ROLL = {"l": 455.0, "r": 260.0}  # test inputs: each ankle's roll stiffness, N m/rad
DAMPING = 0.5  # test input: the springs' damping, N m s/rad
# Hinge torques (pitch, roll), N m, the same on both ankles: none, toes up, toes down, roll one way, roll the other.
LOAD = 4.0  # test input: the pitch torque on each ankle hinge of the floor check, N m, each way (a change of 8 N m)
LOADS = ((0.0, 0.0), (8.0, 0.0), (-8.0, 0.0), (0.0, 5.0), (0.0, -5.0))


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
    """The cranks' equal stiffness per ankle for ``ROLL``, by crank drive (the roll diagonal of J^T K J at the standing pose)."""
    out = {}
    for lk in desc.linkages:
        q = torch.tensor([desc.joints[n].standing_offset_rad for n in lk.joints], dtype=torch.float64)
        jac = desc.ankle_transmission(lk.side, dtype=torch.float64).jacobian(q)
        out[lk.upper] = out[lk.lower] = ROLL[lk.side] / float(jac[:, 1].square().sum())
    return out


def _knobs(desc, link_feedback):
    play = {lk.joints[0]: PLAY[lk.side] for lk in desc.linkages}
    spawn = {"ankle_compliance": {"stiffness_nm_per_rad": _gains(desc), "damping_nm_s_per_rad": DAMPING},
             "period_ns": PERIOD_NS}
    knobs = {"ankle_compliance": {**spawn["ankle_compliance"], "pitch_play_rad": play},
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
    from humanoid_sim.transmissions.compliance import foot_compliance

    state = _hang({"ankle_compliance": False})
    assert state["truth"].joint_vel.abs().max() < 0.05, "not settled"
    for side in _per_side(state):
        play = PLAY[side["side"]]
        c = foot_compliance(side["jac"], side["k"])  # the springs' statics, no gap
        spring = (c @ side["load"].unsqueeze(-1)).squeeze(-1)
        gap = torch.stack([play * torch.sign(side["load"][:, 0]), torch.zeros_like(side["load"][:, 0])], 1)
        expected = spring + gap  # the pitch gap is taken up first, the roll has none
        d = side["deflection"]
        assert d[0].abs().max() < 1e-3  # no load, no deflection
        # the pitch: the gap's edge plus the spring beyond it; the roll: the spring alone, whichever way it is loaded
        torch.testing.assert_close(d[1:3, 0], expected[1:3, 0], rtol=0.1, atol=2e-3)
        torch.testing.assert_close(d[3:, 1], expected[3:, 1], rtol=0.1, atol=2e-3)
        # No play in the roll: loaded in roll alone the foot's roll is the spring's, and its pitch, free inside the gap, stays
        # inside it (a roll load puts next to no torque on the pitch); a pitch load puts the roll within a few mrad.
        assert d[3:, 0].abs().max() < play + 1e-3 and d[1:3, 1].abs().max() < 4e-3
        assert d[1:3, 0].abs().min() > 0.9 * play  # the pitch played by the whole gap and more
    # Closing on the link instead (the lash plant's cranks): the drive reports the springs' far side, so the foot is where the
    # readings put it although the springs are deflected by the play and the load: the readings do see it.
    seen = _hang({"ankle_compliance": True})
    for side in _per_side(seen):
        assert side["deflection"].abs().max() < 3e-3
    assert seen["truth"].ankle_spring_rad.abs().max() > 0.02
    assert state["truth"].ankle_spring_rad.abs().max() > 0.02  # with the cranks' own side reported the springs deflect as much


@pytest.mark.physics
def test_the_pitch_play_is_randomized_per_ankle_and_reaches_the_foot():
    _cuda()
    from humanoid_sim.randomization import ParamSpec

    specs = [ParamSpec("ankle_pitch_play", "discrete_uniform", (0.0, 1.5), "scale", quantum=0.75)]
    state = _hang({"ankle_compliance": False}, loads=((8.0, 0.0),) * 9, specs=specs, steps=800)
    plant = state["plant"]
    play = plant.params()["ankle_pitch_play"]
    torch.testing.assert_close(plant.pitch_play_rad, play)
    assert {round(float(x) / PLAY["l"], 2) for x in play[:, 0]} <= {0.0, 0.75, 1.5} and len(play[:, 0].unique()) >= 2
    for k, side in enumerate(_per_side(state)):  # the foot's pitch deflection rises with the play, one for one
        base = PLAY[side["side"]]
        spring = (side["load"][:, 0] / (side["k"].sum(1) * side["jac"][:, :, 0].square().mean(1))).abs()
        torch.testing.assert_close(side["deflection"][:, 0], play[:, k].double() + spring, rtol=0.15, atol=3e-3)
        assert float(play[:, k].max()) <= 1.5 * base + 1e-9


@pytest.mark.physics
def test_the_plant_stays_stable_at_the_ends_of_the_ranges_under_a_shaking_load_at_5_ms():
    """Gravity on, a 10 N m pitch and roll torque shaking at 8 Hz on the hinges, the stiffest and softest springs, no play and
    one and a half times it, the least and most damping, then no load."""
    _cuda()
    from humanoid_sim.randomization import ParamSpec

    gains = _gains(sim_desc())
    low, high = 0.7 * min(gains.values()), 1.3 * max(gains.values())
    specs = [ParamSpec("ankle_spring_stiffness", "discrete_uniform", (low, high), "set", quantum=high - low),
             ParamSpec("ankle_pitch_play", "discrete_uniform", (0.0, 1.5), "scale", quantum=1.5),
             ParamSpec("ankle_spring_damping", "discrete_uniform", (0.05, 1.0), "set", quantum=0.95)]
    state = _hang({"ankle_compliance": False}, loads=((10.0, 4.0),) * 16, steps=800, specs=specs,
                  gravity=(0.0, 0.0, -9.81), shake_hz=8.0)
    plant, series = state["plant"], state["series"]
    stiffness = plant.params()["ankle_spring_stiffness"]
    assert len({round(float(k), 1) for k in stiffness.flatten()}) >= 2  # both ends of each ankle's range
    assert torch.isfinite(series).all() and torch.isfinite(state["truth"].joint_pos).all()
    spring, qd = series[..., :4], series[..., 4:]
    assert spring.abs().max() < 0.4 and qd.abs().max() < 50.0


@pytest.mark.physics
def test_both_feet_on_the_floor_a_load_the_other_way_tilts_the_side_with_more_play_further():
    """The structure's signature: with both feet flat on the floor, a load taken from one way to the other (a pitch torque on
    both ankle hinges, ``LOAD`` N m each way; the floor takes it as the foot's moment, the springs as the shank's) moves each
    ankle's unobserved tilt (the foot's deflection past the pose the cranks' readings imply: what the torso's IMU shows beyond
    the joint encoders' forward kinematics on that chain) by the gap crossed plus the spring's share, so the left ankle (half
    play 30 mrad) tilts further than the right (8 mrad)."""
    _cuda()
    from humanoid_sim.model.poses import initial_pose
    from humanoid_sim.sim import SimCore
    from humanoid_sim.train.plant import RobotPlant, TrainPlantCfg
    from humanoid_sim.transmissions.compliance import foot_compliance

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
                expected = (foot_compliance(side["jac"], side["k"]) @ tau.unsqueeze(-1)).squeeze(-1) + gap
                out[side["side"]] = {"tilt": side["deflection"][:, 0], "torque": tau[:, 0], "expected": expected[:, 0]}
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
        assert (moved["l"] > moved["r"] + 0.5 * (PLAY["l"] - PLAY["r"])).all()
    finally:
        sim.close()
