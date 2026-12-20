"""Pitch lash on the ankle's crank springs: a gap in the foot's pitch with the roll a plain spring, the targets the plant
moves for it, the profile's and the randomization's knobs, and the drive's closing on the link for the give and not for
the cranks. CPU only: the equations on the description's Jacobian, and the plant's pieces on a recorder robot.
"""
import re

import pytest
import torch
from test_joint_lash import _plant

from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description
from humanoid_sim.randomization import PARAMS, ParamSpec, Randomizer
from humanoid_sim.transmissions import compliance

PITCH = ("ankle_dorsiflexion_l", "ankle_dorsiflexion_r")
GAP = {PITCH[0]: 0.030, PITCH[1]: 0.008}  # test inputs: half play of each ankle's pitch, rad
K = 300.0  # test input: both springs of an ankle, N m/rad
DT = 0.005


@pytest.fixture(scope="module")
def desc():
    return Description.load("ethrc_v1")


def _jacobian(desc, side):
    linkage = next(lk for lk in desc.linkages if lk.side == side)
    q0 = torch.tensor([desc.joints[n].standing_offset_rad for n in linkage.joints], dtype=torch.float64)
    return desc.ankle_transmission(side, dtype=torch.float64).jacobian(q0)


def _foot_torque(jac, spring, target):
    """The torque the two springs (equal stiffness K) put on the foot's hinges: ``-Jᵀ K (s - t)``."""
    return -K * (jac.transpose(-1, -2) @ (spring - target).unsqueeze(-1)).squeeze(-1)


def _targets(jac, spring, play, share=(1.0, 1.0), rate=None):
    rows = torch.linalg.inv(jac)
    rate = torch.zeros_like(spring) if rate is None else rate
    return compliance.ankle_mode_target(rows, jac, spring, rate, torch.tensor(play, dtype=torch.float64),
                                        torch.tensor(share, dtype=torch.float64), DT)


# -- the equations ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["l", "r"])
def test_inside_the_gap_the_springs_resist_the_roll_alone_and_beyond_it_the_pitch_from_the_edge(desc, side):
    jac = _jacobian(desc, side)
    play = GAP[PITCH[0] if side == "l" else PITCH[1]]
    stiffness = compliance.foot_stiffness(jac, torch.full((2,), K, dtype=torch.float64))
    for pitch in (0.0, 0.5 * play, -0.9 * play, 2.0 * play, -3.0 * play):
        for roll in (0.0, 0.02, -0.04):
            q = torch.tensor([pitch, roll], dtype=torch.float64)
            spring = jac @ q  # the springs' angles when the foot sits at q past the cranks' reading
            tau = _foot_torque(jac, spring, _targets(jac, spring, play))
            edge = max(-play, min(play, pitch))
            expected_pitch = -stiffness[0, 0] * (pitch - edge) - stiffness[0, 1] * roll
            assert float(tau[0]) == pytest.approx(float(expected_pitch), abs=1e-9)
            assert float(tau[1]) == pytest.approx(float(-stiffness[1, 1] * roll - stiffness[1, 0] * (pitch - edge)),
                                                  abs=1e-9)
            if abs(pitch) < play:  # inside the gap: the pitch torque is the (small) coupling to the roll, no more
                assert abs(float(tau[0])) < 0.01 * abs(float(stiffness[1, 1] * roll)) + 1e-12
    # the statics: a pitch torque is taken up by the gap first and then the spring (k_pitch), a roll by the spring alone
    k_pitch, k_roll = float(stiffness[0, 0]), float(stiffness[1, 1])
    assert k_pitch == pytest.approx(K * float((jac[:, 0] ** 2).sum()))
    assert k_roll == pytest.approx(K * float((jac[:, 1] ** 2).sum()))


def test_the_shares_scale_each_modes_stiffness_and_the_play_stays_in_the_pitch(desc):
    jac = _jacobian(desc, "l")
    stiffness = compliance.foot_stiffness(jac, torch.full((2,), K, dtype=torch.float64))
    share = (0.2, 0.55)  # a pitch softer than the roll by more than the springs' geometry gives
    for pitch, roll in ((0.0, 0.03), (0.01, 0.0), (0.06, -0.02), (-0.07, 0.04)):
        q = torch.tensor([pitch, roll], dtype=torch.float64)
        spring = jac @ q
        tau = _foot_torque(jac, spring, _targets(jac, spring, 0.002, share))
        edge = max(-0.002, min(0.002, pitch))
        # The linkage couples the modes a little: each mode's torque also carries the other's deflection.
        coupling = [abs(float(stiffness[0, 1])) * abs(d) for d in (roll, pitch - edge)]
        assert float(tau[0]) == pytest.approx(float(-share[0] * stiffness[0, 0] * (pitch - edge)), rel=0.02,
                                              abs=0.05 + coupling[0])
        assert float(tau[1]) == pytest.approx(float(-share[1] * stiffness[1, 1] * roll), rel=0.02, abs=0.05 + coupling[1])


def test_the_target_looks_ahead_and_a_share_of_one_is_the_pitch_gap_alone(desc):
    jac = _jacobian(desc, "l")
    play = 0.03
    spring = jac @ torch.tensor([0.028, 0.01], dtype=torch.float64)
    rate = jac @ torch.tensor([0.5, 0.0], dtype=torch.float64)  # the pitch rising, 2.5 mrad in a step
    target = _targets(jac, spring, play, rate=rate)
    torch.testing.assert_close(target, jac[:, 0] * 0.03)  # 28 + 2.5 mrad is past the edge: held at it, the roll relaxed
    slow = _targets(jac, spring, play, rate=rate * 0.2)  # 28.5 mrad: still inside
    torch.testing.assert_close(slow, jac[:, 0] * 0.0285)
    none = _targets(jac, spring, 0.0)
    torch.testing.assert_close(none, torch.zeros_like(none))  # no play, the whole spring: the rest point is zero
    free = _targets(jac, spring, play, share=(0.0, 0.0))
    torch.testing.assert_close(free, spring)  # no share: the springs follow, no force


# -- the plant's pieces -------------------------------------------------------------------------------------------

def _pitch_plant(desc, envs=3, link=None, play=GAP, **knobs):
    physics = {"ankle_compliance": {"pitch_play_rad": play, **knobs}}
    if link is not None:
        physics["link_feedback"] = link
    return _plant(desc, envs=envs, physics=physics)


def test_the_plants_targets_carry_the_pitch_play_per_ankle(desc):
    p, names = _pitch_plant(desc)
    assert p.pitch_joints == list(PITCH) and p._pitch_on
    torch.testing.assert_close(p.pitch_play_rad[0], torch.tensor([GAP[PITCH[0]], GAP[PITCH[1]]]))
    p._has_play = True
    pos, vel = p.robot.data.joint_pos.torch, p.robot.data.joint_vel.torch
    vel[:] = 0.0
    hinge = {"l": torch.tensor([0.05, 0.02]), "r": torch.tensor([-0.01, -0.03])}  # the feet's deflection (pitch, roll)
    for side, play in (("l", GAP[PITCH[0]]), ("r", GAP[PITCH[1]])):
        jac = _jacobian(desc, side).float()
        linkage = next(lk for lk in desc.linkages if lk.side == side)
        spring = jac @ hinge[side]  # the drive frame
        for crank, angle in zip((linkage.upper, linkage.lower), spring, strict=True):
            pos[:, p.spring_ids[p.cranks.index(crank)]] = angle * float(desc.drives[crank].sign)  # joint coordinates
    p._lash_targets()
    for side, play in (("l", GAP[PITCH[0]]), ("r", GAP[PITCH[1]])):
        jac = _jacobian(desc, side).float()
        linkage = next(lk for lk in desc.linkages if lk.side == side)
        edge = max(-play, min(play, float(hinge[side][0])))
        want = jac @ torch.tensor([edge, 0.0])  # the pitch mode at the gap's edge, no roll
        for crank, w in zip((linkage.upper, linkage.lower), want, strict=True):
            got = p._targets[0, p.spring_ids[p.cranks.index(crank)]] * float(desc.drives[crank].sign)
            assert float(got) == pytest.approx(float(w), abs=1e-6)
    others = torch.ones(len(names), dtype=torch.bool)
    others[p.spring_ids] = False
    assert float(p._targets[:, others].abs().max()) == 0.0  # nothing else is moved


def test_the_stiffness_shares_follow_the_wanted_foot_stiffness_over_the_springs(desc):
    stiff = {PITCH[0]: 76.0, PITCH[1]: 190.0}
    roll = {PITCH[0]: 455.0, PITCH[1]: 260.0}
    p, _ = _pitch_plant(desc, play=0.0, pitch_stiffness_nm_per_rad=stiff, roll_stiffness_nm_per_rad=roll)
    assert p._pitch_on and torch.isfinite(p.mode_stiffness).all()
    torch.testing.assert_close(p.mode_stiffness[0, :, 0], torch.tensor([76.0, 190.0]))
    k = {"l": 300.0, "r": 200.0}  # the springs' own (solver) stiffness per side, test inputs
    for side, lk in zip("lr", desc.linkages, strict=True):
        for crank in (lk.upper, lk.lower):
            p.robot.data.joint_stiffness.torch[:, p.spring_ids[p.cranks.index(crank)]] = k[lk.side]
    p.robot.data.joint_pos.torch[:] = 0.0
    p.robot.data.joint_vel.torch[:] = 0.0
    for lk in desc.linkages:  # deflect the left foot in pitch only, past a zero gap: the foot torque is the wanted stiffness
        if lk.side == "l":
            jac = _jacobian(desc, "l").float()
            spring = jac @ torch.tensor([0.02, 0.01])
            for crank, angle in zip((lk.upper, lk.lower), spring, strict=True):
                p.robot.data.joint_pos.torch[:, p.spring_ids[p.cranks.index(crank)]] = angle * float(desc.drives[crank].sign)
    p._has_play = True
    p._lash_targets()
    lk = desc.linkages[0]
    jac = _jacobian(desc, "l")
    ids = [p.spring_ids[p.cranks.index(c)] for c in (lk.upper, lk.lower)]
    signs = torch.tensor([float(desc.drives[c].sign) for c in (lk.upper, lk.lower)], dtype=torch.float64)
    target = p._targets[0, ids].double() * signs
    spring = (jac @ torch.tensor([0.02, 0.01], dtype=torch.float64))
    tau = -300.0 * (jac.T @ (spring - target))
    coupling = 300.0 * abs(float((jac.T @ jac)[0, 1]))  # the linkage's own, small
    assert float(tau[0]) == pytest.approx(-76.0 * 0.02, rel=0.02, abs=coupling * 0.01)  # the foot's pitch stiffness as wanted
    assert float(tau[1]) == pytest.approx(-455.0 * 0.01, rel=0.02, abs=coupling * 0.02)  # and its roll's


def test_the_drive_reports_the_link_for_the_give_and_its_own_side_for_the_cranks(desc):
    p, _ = _pitch_plant(desc, link={"joint_give": True, "ankle_compliance": False})
    assert p.link_feedback
    p.robot.data.joint_pos.torch[:, p.lash_ids] = 0.01
    link = p._link_offset()
    crank_drives = [p.drives.index(d) for d in p.cranks]
    assert float(link[:, crank_drives].abs().max()) == 0.0  # the cranks' springs are not seen
    assert float(link.abs().max()) > 0.0  # the give's are
    both, _ = _pitch_plant(desc, link=True)
    both.robot.data.joint_pos.torch[:, both.lash_ids] = 0.01
    assert float(both._link_offset()[:, crank_drives].abs().min()) > 0.0  # a boolean is both, as before
    off, _ = _pitch_plant(desc, link={"joint_give": False, "ankle_compliance": False})
    assert not off.link_feedback and off._link_offset() is None
    with pytest.raises(ValueError, match="link_feedback"):
        _pitch_plant(desc, link={"ankle": True})
    with pytest.raises(ValueError, match="link_feedback"):
        _pitch_plant(desc, link="yes")


def test_the_pitch_play_is_randomizable_per_ankle_around_its_nominal(desc):
    p, _ = _pitch_plant(desc, envs=2000)
    nominal = p._play_nominal_by_param()
    assert nominal["ankle_pitch_play"].shape == (2000, 2)
    spec = ParamSpec("ankle_pitch_play", "uniform", (0.0, 1.5), "scale")
    r = Randomizer([spec], {"ankle_pitch_play": nominal["ankle_pitch_play"]}, {"ankle": p.pitch_joints}, num_envs=2000,
                   seed=3)
    play = r.values["ankle_pitch_play"]
    for k, n in enumerate(PITCH):  # per ankle: 0 to 1.5 times its own nominal, and the draws of the ankles differ
        assert float(play[:, k].min()) >= 0.0 and float(play[:, k].max()) <= 1.5 * GAP[n] + 1e-9
        assert float(play[:, k].max()) > 1.4 * GAP[n] and float(play[:, k].min()) < 0.1 * GAP[n]
        assert float(play[:, k].mean()) == pytest.approx(0.75 * GAP[n], rel=0.05)
    assert abs(float(torch.corrcoef(play.T)[0, 1])) < 0.1  # independent
    r.set_level(0.0)
    torch.testing.assert_close(r.values["ankle_pitch_play"], nominal["ankle_pitch_play"])  # the level pulls to nominal
    assert PARAMS["ankle_pitch_play"].kind == "device"  # redrawn at every reset
    left = ParamSpec.from_dict({"param": "ankle_pitch_play", "ankles": "ankle_dorsiflexion_l", "dist": "uniform",
                                "range": [0.5, 1.0], "op": "scale"})
    assert left.select == "ankle_dorsiflexion_l"
    assert re.fullmatch(left.select, PITCH[0]) and not re.fullmatch(left.select, PITCH[1])


def test_the_mode_stiffness_is_randomizable_around_the_profiles_value_and_needs_it(desc):
    stiff = {PITCH[0]: 76.0, PITCH[1]: 190.0}
    p, _ = _pitch_plant(desc, envs=500, pitch_stiffness_nm_per_rad=stiff, roll_stiffness_nm_per_rad=455.0)
    nominal = p._play_nominal_by_param()
    assert set(nominal) >= {"ankle_pitch_play", "ankle_pitch_stiffness", "ankle_roll_stiffness"}
    specs = [ParamSpec("ankle_pitch_stiffness", "uniform", (0.7, 1.3), "scale"),
             ParamSpec("ankle_roll_stiffness", "uniform", (0.7, 1.3), "scale")]
    r = Randomizer(specs, {k: nominal[k] for k in ("ankle_pitch_stiffness", "ankle_roll_stiffness")},
                   {"ankle": p.pitch_joints}, num_envs=500, seed=2)
    x = r.values["ankle_pitch_stiffness"]
    assert float(x[:, 0].min()) >= 0.7 * 76.0 - 1e-4 and float(x[:, 1].max()) <= 1.3 * 190.0 + 1e-4
    assert float(x[:, 1].mean()) == pytest.approx(190.0, rel=0.03)
    assert PARAMS["ankle_pitch_stiffness"].kind == PARAMS["ankle_roll_stiffness"].kind == "device"
    bare, _ = _pitch_plant(desc)  # no stiffness knob: nothing to randomize around, the springs' own
    assert "ankle_pitch_stiffness" not in bare._play_nominal_by_param() and not torch.isfinite(bare.mode_stiffness).any()


def test_pitch_play_and_the_cranks_own_play_exclude_each_other_and_none_asks_for_neither(desc):
    with pytest.raises(ValueError, match="pitch_play_rad"):
        _plant(desc, physics={"ankle_compliance": {"pitch_play_rad": 0.01, "play_rad": 0.004}})
    p, _ = _plant(desc)
    assert not p._pitch_on and p.pitch_play_rad.shape == (3, 2) and float(p.pitch_play_rad.abs().max()) == 0.0
    with pytest.raises(ValueError, match="pitch_play_rad"):
        _plant(desc, physics={"ankle_compliance": {"pitch_play_rad": -0.01}})


def test_the_profile_asks_for_no_pitch_play_by_default():
    assert load_profile("ethrc_v1")["physics"]["ankle_compliance"]["pitch_play_rad"] is None
