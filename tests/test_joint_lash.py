"""Lash and the drive's closing on the link: the give's play (a gap with the spring beyond it), the target the plant
moves each step to carry it on a constant-gain joint PD, and the drive law that regulates the link's angle with the
drive side's velocity. CPU only: the plant's pieces on a recorder robot, the drive bank on tensors, and an implicit
one-joint model of the solver's PD.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.demand import DriveDemand
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description
from humanoid_sim.randomization import ParamSpec, Randomizer
from humanoid_sim.train.plant import RobotPlant
from humanoid_sim.transmissions import compliance

GIVE = ("hip_flexion_.*", "knee_flexion_.*")  # test inputs: the joints that carry give
PLAY = 0.0035  # rad, half width
STIFFNESS, DAMPING = 20000.0, 2.0


@pytest.fixture(scope="module")
def desc():
    return Description.load("ethrc_v1")


# -- the gap and the spring ----------------------------------------------------------------------------------------

def test_the_gives_torque_is_zero_inside_the_gap_the_spring_beyond_it_and_odd():
    theta = torch.tensor([0.0, 0.5 * PLAY, -0.5 * PLAY, PLAY, -PLAY, PLAY + 1e-3, -PLAY - 1e-3, 0.02, -0.02],
                         dtype=torch.float64)
    zero, k, play = torch.zeros_like(theta), torch.full_like(theta, STIFFNESS), torch.full_like(theta, PLAY)
    tau = compliance.lash_torque(theta, zero, k, zero, play)
    torch.testing.assert_close(tau[:5], torch.zeros(5, dtype=torch.float64))  # inside and at the gap's edge: nothing
    torch.testing.assert_close(tau[5:7], torch.tensor([-STIFFNESS * 1e-3, STIFFNESS * 1e-3], dtype=torch.float64))
    torch.testing.assert_close(tau[7:], torch.tensor([-STIFFNESS * (0.02 - PLAY), STIFFNESS * (0.02 - PLAY)],
                                                     dtype=torch.float64))
    sweep = torch.linspace(-0.03, 0.03, 61, dtype=torch.float64)
    one = torch.ones_like(sweep)
    up = compliance.lash_torque(sweep, 0 * one, STIFFNESS * one, 0 * one, PLAY * one)
    down = compliance.lash_torque(-sweep, 0 * one, STIFFNESS * one, 0 * one, PLAY * one)
    torch.testing.assert_close(up, -down)  # symmetric
    # no play: the plain spring
    torch.testing.assert_close(compliance.lash_torque(sweep, 0 * one, STIFFNESS * one, 0 * one, 0 * one),
                               -STIFFNESS * sweep)
    # damping acts across the gap too
    assert float(compliance.lash_torque(torch.zeros(()), torch.tensor(0.1), torch.tensor(STIFFNESS), torch.tensor(DAMPING),
                                        torch.tensor(PLAY))) == pytest.approx(-0.2)


def test_the_statics_take_up_the_gap_first_then_the_spring():
    load = torch.tensor([0.0, 0.01, -0.01, 10.0, -10.0, 30.0])
    k = torch.full_like(load, 15000.0)
    expected = load / 15000.0 + PLAY * torch.sign(load)
    torch.testing.assert_close(compliance.give_deflection(load, k, PLAY), expected)
    assert float(compliance.give_deflection(torch.zeros(()), torch.tensor(15000.0), PLAY)) == 0.0
    torch.testing.assert_close(compliance.give_deflection(load, k), load / k)  # no play given: as before
    # the spring's torque at that deflection is the load, so the lash and the statics agree
    theta = compliance.give_deflection(load, k, PLAY)
    tau = -compliance.lash_torque(theta, torch.zeros_like(load), k, torch.zeros_like(load), torch.full_like(load, PLAY))
    torch.testing.assert_close(tau[1:], load[1:], rtol=1e-4, atol=1e-4)


def test_the_target_is_the_clip_of_where_the_link_is_going_and_nothing_without_play():
    theta = torch.tensor([0.0, 0.002, 0.01, -0.01, 0.003])
    rate = torch.tensor([0.0, 0.1, 0.0, 0.0, 0.2])
    play = torch.full_like(theta, PLAY)
    dt = 0.005
    torch.testing.assert_close(compliance.lash_target(theta, rate, play, dt),
                               torch.tensor([0.0, 0.0025, PLAY, -PLAY, PLAY]))
    assert float(compliance.lash_target(theta, rate, torch.zeros_like(theta), dt).abs().max()) == 0.0


def _implicit(mode, dt, k, inertia, c, b, force, horizon):
    """One link about a fixed drive, I θ'' = F - k (θ - t) - c θ' with the solver's PD held constant over each step and
    taken implicitly (backward Euler), the target t from ``mode``; the same, with the true gap, as the reference."""
    x, v, out = 0.0, 0.0, []
    for i in range(round(horizon / dt)):
        f = force((i + 1) * dt)
        t = {"lag": min(max(x, -b), b), "extrapolated": min(max(x + v * dt, -b), b)}[mode]
        v1 = (inertia * v / dt + f - k * (x - t)) / (inertia / dt + k * dt + c)
        x, v = x + dt * v1, v1
        out.append(x)
    return out


def _exact(dt, k, inertia, c, b, force, horizon):
    x, v, out = 0.0, 0.0, []
    for i in range(round(horizon / dt)):
        a = (force(i * dt) - k * (x - min(max(x, -b), b)) - c * v) / inertia
        v += a * dt
        x += v * dt
        out.append(x)
    return out


@pytest.mark.parametrize("k, inertia", [(20000.0, 0.5), (20000.0, 0.05), (4000.0, 0.0056)])
def test_the_extrapolated_target_follows_the_true_gap_where_the_held_one_drags(k, inertia):
    """A 2 Hz load of 10 N m takes the link through the gap and back, on a joint whose PD the solver holds implicitly at
    the plant's 5 ms step and at 1 ms. The target from the angle alone adds ``k Δt`` of damping inside the gap; the
    extrapolated one does not."""
    force = lambda t: 10.0 * math.sin(2 * math.pi * 2.0 * t)  # noqa: E731
    c, fine = 0.7 * 2 * math.sqrt(k * inertia), 2e-6 if inertia < 0.01 else 1e-5  # a damped joint: no ringing to alias
    reference = _exact(fine, k, inertia, c, PLAY, force, 1.0)
    rms = lambda x: math.sqrt(sum(v * v for v in x) / len(x))  # noqa: E731
    for dt in (0.001, 0.005):
        stride = round(dt / fine)
        ref = reference[stride - 1::stride]
        err = {m: rms([a - b for a, b in zip(_implicit(m, dt, k, inertia, c, PLAY, force, 1.0), ref, strict=True)])
               for m in ("lag", "extrapolated")}
        assert err["extrapolated"] < 0.5 * err["lag"], (dt, err)
        assert err["extrapolated"] < 0.12 * rms(ref), (dt, err, rms(ref))  # a tenth of the motion at most, on the crank's inertia
    assert float(compliance.lash_drag(torch.tensor(k), 0.005)) == pytest.approx(k * 0.005)
    assert float(compliance.lash_inertia(torch.tensor(k), 0.005)) == pytest.approx(k * 0.005**2)


def test_the_gaps_edge_holds_the_load_with_the_spring_and_a_released_link_loses_energy_every_step():
    """A steady load beyond the gap settles at its statics; released, the link springs back, crosses into the gap and
    comes to rest in it, and its energy (kinetic plus the spring's) never rises: the moving target adds none."""
    k, inertia, c, dt = 15000.0, 0.2, 30.0, 0.005

    def step(x, v, f):
        t = min(max(x + v * dt, -PLAY), PLAY)
        v1 = (inertia * v / dt + f - k * (x - t)) / (inertia / dt + k * dt + c)
        return x + dt * v1, v1

    energy = lambda x, v: 0.5 * inertia * v * v + 0.5 * k * (x - min(max(x, -PLAY), PLAY)) ** 2  # noqa: E731
    x, v = 0.0, 0.0
    for _ in range(400):  # a 12 N m load held 2 s
        x, v = step(x, v, 12.0)
    assert x == pytest.approx(float(compliance.give_deflection(torch.tensor(12.0), torch.tensor(k), PLAY)), abs=2e-5)
    assert abs(v) < 1e-6
    worst = 0.0
    for _ in range(400):  # then none
        before = energy(x, v)
        x, v = step(x, v, 0.0)
        worst = max(worst, energy(x, v) - before)
    assert worst < 1e-9, worst
    assert -PLAY - 1e-5 < x < PLAY + 1e-5 and abs(v) < 1e-6  # at rest in the gap


# -- the drive law ------------------------------------------------------------------------------------------------

def test_the_drive_closes_on_the_link_with_the_drive_sides_velocity_and_reports_the_link(desc):
    joints = list(desc.joints)
    core = PlantCore(desc, joints, 2, PlantCfg(dtype=torch.float64))
    name = next(n for n in joints if n.startswith("hip_flexion"))
    d = next(i for i, n in enumerate(core.map.drive_names) if desc.drives[n].joints == (name,))
    sign = float(desc.drives[core.map.drive_names[d]].sign)
    q = torch.zeros(2, len(joints), dtype=torch.float64)
    qd = torch.zeros_like(q)
    j = joints.index(name)
    q[:, j], qd[:, j] = 0.30, torch.tensor([0.5, -0.5], dtype=torch.float64)
    give = torch.tensor([0.004, -0.004], dtype=torch.float64)  # the link's angle past the drive's reading (joint coordinates)
    link = torch.zeros(2, core.map.num_drives, dtype=torch.float64)
    link[:, d] = compliance.link_offset(torch.tensor(sign, dtype=torch.float64), give)
    kp, kd = float(core.drive_stiffness[d]), float(core.drive_damping[d])
    target = torch.zeros(2, core.map.num_drives, dtype=torch.float64)
    target[:, d] = 0.20
    core.submit(DriveDemand.pd(target, core.drive_stiffness.double(), core.drive_damping.double()),
                torch.zeros(2, core.map.num_drives, dtype=torch.int64))

    fb = core.feedback(q, qd, link)
    own = core.map.drive_state(q, qd)
    torch.testing.assert_close(fb.position_rad[:, d], own[0][:, d] + sign * give)  # reports the link
    torch.testing.assert_close(fb.velocity_rad_s[:, d], own[1][:, d])  # the drive side's velocity
    core.pre_physics(0, q, qd, core.post_state)
    expected = kp * (0.20 - (own[0][:, d] + sign * give)) - kd * own[1][:, d]  # P on the link, D on the drive side
    torch.testing.assert_close(core.last.demanded[:, d], expected)
    # closing on the drive's own side gives a different torque by kp times the give
    own_side = PlantCore(desc, joints, 2, PlantCfg(dtype=torch.float64))
    own_side.submit(DriveDemand.pd(target, own_side.drive_stiffness.double(), own_side.drive_damping.double()),
                    torch.zeros(2, own_side.map.num_drives, dtype=torch.int64))
    own_side.feedback(q, qd)
    own_side.pre_physics(0, q, qd, own_side.post_state)
    torch.testing.assert_close(own_side.last.demanded[:, d] - core.last.demanded[:, d], kp * sign * give)
    # without a link the call is the old one
    plain = PlantCore(desc, joints, 2, PlantCfg(dtype=torch.float64))
    torch.testing.assert_close(plain.feedback(q, qd).position_rad, own[0])


# -- the plant's pieces on a recorder robot ------------------------------------------------------------------------

class _Robot:
    def __init__(self, names, envs):
        self.joint_names = names
        pos, vel = torch.zeros(envs, len(names)), torch.zeros(envs, len(names))
        self.data = SimpleNamespace(joint_pos=SimpleNamespace(torch=pos), joint_vel=SimpleNamespace(torch=vel),
                                    joint_stiffness=SimpleNamespace(torch=torch.full((envs, len(names)), 1000.0)))


def _plant(desc, envs=3, physics=None):
    """A RobotPlant with only what the lash and the link need: the give joints of GIVE, the crank springs of the
    description, a recorder for the solver's joint state."""
    joints = list(desc.joints)
    give = compliance.resolve_give(desc, GIVE)
    names = joints + [compliance.give_joint(n) for n in give]
    springs = {d: f"spring_{d}" for d in desc.drives if desc.drives[d].crank is not None}
    names += list(springs.values())
    p = RobotPlant.__new__(RobotPlant)
    profile = load_profile("ethrc_v1", physics_overrides=physics or {})
    p.profile, p.desc, p.num_envs, p.device = profile, desc, envs, torch.device("cpu")
    p.period_ns = int(profile["physics"]["period_ns"])
    p.robot = _Robot(names, envs)
    p.joints = joints
    p.give_joints = list(give)
    p.give_ids = torch.tensor([names.index(compliance.give_joint(n)) for n in give])
    p.cranks = [d for d in desc.drives if desc.drives[d].crank is not None]
    p.springs = springs
    p.spring_ids = torch.tensor([names.index(springs[d]) for d in p.cranks])
    p.drives = list(desc.drives)
    p._targets = torch.zeros(envs, len(names))
    p._init_lash()
    p._has_play = bool((p._play_nominal > 0).any())
    return p, names


def test_a_plant_without_the_knobs_has_no_play_and_closes_on_the_drive_side(desc):
    p, _ = _plant(desc)
    assert not p.link_feedback and p._link_offset() is None
    assert float(p.play_rad.abs().max()) == 0.0
    p.robot.data.joint_pos.torch[:, p.give_ids] = 0.01
    p._lash_targets()
    assert float(p._targets.abs().max()) == 0.0  # no play: the targets stay at the zero the springs were spawned at


def test_the_plants_targets_carry_the_play_per_joint_and_crank_and_the_link_is_the_drives_reading_past_its_side(desc):
    give = compliance.resolve_give(desc, GIVE)
    cranks = [d for d in desc.drives if desc.drives[d].crank is not None]
    knob = {n: 0.002 + 0.0005 * i for i, n in enumerate(give)}
    p, names = _plant(desc, physics={"link_feedback": True, "joint_give": {"play_rad": knob},
                                     "ankle_compliance": {"play_rad": 0.0045}})
    g, c = len(give), len(cranks)
    torch.testing.assert_close(p.play_rad[0, :g], torch.tensor([knob[n] for n in give]))
    torch.testing.assert_close(p.play_rad[0, g:], torch.full((c,), 0.0045))
    pos, vel = p.robot.data.joint_pos.torch, p.robot.data.joint_vel.torch
    pos[:, p.lash_ids] = torch.linspace(-0.01, 0.01, len(p.lash_ids)).expand(3, -1)  # some inside, some beyond the gap
    vel[:, p.lash_ids] = 0.0
    p._lash_targets()
    expected = torch.minimum(torch.maximum(pos[:, p.lash_ids], -p.play_rad), p.play_rad)
    torch.testing.assert_close(p._targets[:, p.lash_ids], expected)
    others = torch.ones(len(names), dtype=torch.bool)
    others[p.lash_ids] = False
    assert float(p._targets[:, others].abs().max()) == 0.0  # nothing else is moved
    link = p._link_offset()
    assert link.shape == (3, len(desc.drives))
    for k, n in enumerate(give):  # the drive of the joint, sign times the give angle
        drive = next(i for i, d in enumerate(p.drives) if desc.drives[d].joints == (n,) and desc.drives[d].crank is None)
        assert float(link[0, drive]) == pytest.approx(float(desc.drives[p.drives[drive]].sign * pos[0, p.give_ids[k]]))
    for k, d in enumerate(cranks):
        assert float(link[0, p.drives.index(d)]) == pytest.approx(float(desc.drives[d].sign * pos[0, p.spring_ids[k]]))
    unmoved = [i for i, d in enumerate(p.drives) if d not in cranks and desc.drives[d].joints[0] not in give]
    assert float(link[:, unmoved].abs().max()) == 0.0


def test_the_play_and_the_gives_are_randomizable_per_joint_and_crank(desc):
    give = compliance.resolve_give(desc, GIVE)
    p, _ = _plant(desc, physics={"joint_give": {"play_rad": 0.003}})
    nominal = p._play_nominal_by_param()
    assert nominal["joint_give_play"].shape == (3, len(give)) and nominal["ankle_spring_play"].shape == (3, len(p.cranks))
    specs = [ParamSpec("joint_give_play", "uniform", (0.002, 0.004), "set"),
             ParamSpec("ankle_spring_play", "uniform", (0.004, 0.005), "set", select="maxonHEJ50L_.*")]
    r = Randomizer(specs, nominal, {"give": list(give), "crank": p.cranks}, num_envs=3, seed=1)
    play = r.values["joint_give_play"]
    assert play.min() >= 0.002 and play.max() <= 0.004 and play[:, 0].unique().numel() == 3  # one draw per env
    assert play[0].unique().numel() == len(give)  # and per joint
    crank = r.values["ankle_spring_play"]
    left = torch.tensor([bool(__import__("re").fullmatch("maxonHEJ50L_.*", n)) for n in p.cranks])
    assert float(crank[:, left].min()) >= 0.004 and float(crank[:, ~left].abs().max()) == 0.0
    assert PARAMS_KIND("joint_give_play") == PARAMS_KIND("ankle_spring_play") == "device"  # drawn at every reset


def PARAMS_KIND(name):
    from humanoid_sim.randomization import PARAMS

    return PARAMS[name].kind


def test_the_profile_asks_for_no_play_and_the_drive_side_by_default():
    physics = load_profile("ethrc_v1")["physics"]
    assert physics["link_feedback"] is False
    assert physics["joint_give"]["play_rad"] is None and physics["ankle_compliance"]["play_rad"] is None
    with pytest.raises(ValueError, match="play_rad"):
        desc = Description.load("ethrc_v1")
        _plant(desc, physics={"joint_give": {"play_rad": -0.001}})
