import pytest
import torch

from humanoid_sim.core import PlantCfg, PlantCore
from humanoid_sim.devices.bank import DriveBank
from humanoid_sim.devices.demand import LAW_DISABLED, LAW_FREEZE, DriveDemand
from humanoid_sim.devices.envelope import TorqueSpeedEnvelope
from humanoid_sim.devices.shaping import shaped_position_target, solver_force
from humanoid_sim.model.description import Description
from humanoid_sim.timing import NS_PER_MS

D64 = torch.float64
STEP = 4 * NS_PER_MS
HEJ90 = [(0.0, 140.0), (5.0, 140.0), (6.0, 135.0), (8.0, 100.0), (10.0, 25.0), (10.4, 0.0)]


def _bank():
    return DriveBank(TorqueSpeedEnvelope([HEJ90], dtype=D64), 1, 1, dtype=D64)


def _pd(pos, kp=320.0, kd=12.0, **kw):
    return DriveDemand.pd(torch.tensor([[pos]], dtype=D64), kp, kd, **kw)


def test_pd_law_matches_controls_plant():
    bank = _bank()
    bank.submit(_pd(0.1, feedforward=torch.tensor([[2.0]], dtype=D64)), torch.tensor([0]))
    out = bank.compute(0, STEP, torch.tensor([[0.05]], dtype=D64), torch.tensor([[0.5]], dtype=D64))
    expect = 320.0 * 0.05 + 12.0 * (0 - 0.5) + 2.0
    assert out.demanded.item() == pytest.approx(expect)
    assert out.applied.item() == pytest.approx(expect)


def test_envelope_and_cap_clip_applied_not_demanded():
    bank = _bank()
    bank.submit(_pd(2.0, torque_limit_nm=torch.tensor([[100.0]], dtype=D64)), torch.tensor([0]))
    out = bank.compute(0, STEP, torch.zeros(1, 1, dtype=D64), torch.tensor([[7.0]], dtype=D64))
    assert out.demanded.item() == pytest.approx(320 * 2.0 - 12 * 7.0)
    assert out.applied.item() == pytest.approx(100.0)  # cap 100 < motoring limit 117.5 at 7 rad/s


def test_freeze_latches_on_entry_and_off_is_zero():
    bank = _bank()
    d = _pd(0.0)
    d.law[:] = LAW_FREEZE
    bank.submit(d, torch.tensor([0]))
    bank.compute(0, STEP, torch.tensor([[0.3]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    out = bank.compute(STEP, 2 * STEP, torch.tensor([[0.2]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    assert out.demanded.item() == pytest.approx(320 * (0.3 - 0.2))
    bank.submit(DriveDemand.disabled(1, 1, dtype=D64), torch.tensor([2 * STEP]))
    out = bank.compute(2 * STEP, 3 * STEP, torch.zeros(1, 1, dtype=D64), torch.ones(1, 1, dtype=D64))
    assert out.applied.item() == 0 and out.enabled_fraction.item() == 0


def test_freeze_latches_when_it_arrives_not_when_queued():
    bank = _bank()
    bank.submit(_pd(0.0), torch.tensor([0]))
    bank.compute(0, STEP, torch.tensor([[0.5]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    d = _pd(0.0)
    d.law[:] = LAW_FREEZE
    bank.submit(d, torch.tensor([3 * STEP]))  # queued now, in force from the start of the fourth step
    bank.compute(STEP, 2 * STEP, torch.tensor([[0.4]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    bank.compute(2 * STEP, 3 * STEP, torch.tensor([[0.3]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    bank.compute(3 * STEP, 4 * STEP, torch.tensor([[0.2]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    out = bank.compute(4 * STEP, 5 * STEP, torch.tensor([[0.1]], dtype=D64), torch.zeros(1, 1, dtype=D64))
    assert out.demanded.item() == pytest.approx(320 * (0.2 - 0.1))  # held where it was when freeze began


def test_a_disabled_drive_applies_no_torque():
    bank = _bank()
    bank.submit(DriveDemand.disabled(1, 1, dtype=D64), torch.tensor([0]))
    out = bank.compute(0, STEP, torch.tensor([[0.3]], dtype=D64), torch.tensor([[1.0]], dtype=D64))
    assert out.applied.item() == 0 and out.demanded.item() == 0 and out.enabled_fraction.item() == 0


def test_arrival_blends_forces():
    bank = _bank()
    bank.submit(_pd(0.0), torch.tensor([0]))
    bank.compute(0, STEP, torch.zeros(1, 1, dtype=D64), torch.zeros(1, 1, dtype=D64))
    bank.submit(_pd(0.1), torch.tensor([STEP + 1 * NS_PER_MS]))  # lands 1 ms into the next step
    out = bank.compute(STEP, 2 * STEP, torch.zeros(1, 1, dtype=D64), torch.zeros(1, 1, dtype=D64))
    assert out.demanded.item() == pytest.approx(0.75 * 320 * 0.1)


def test_shaping_is_identity_at_solver_gains():
    q, qd, k0, d0 = torch.tensor(0.2), torch.tensor(-1.0), torch.tensor(320.0), torch.tensor(12.0)
    force = k0 * (0.5 - q) + d0 * (0.3 - qd)
    target = shaped_position_target(q, qd, force, k0, d0)
    assert target.item() == pytest.approx(0.5 + 12.0 * 0.3 / 320.0)
    assert solver_force(target, q, qd, k0, d0).item() == pytest.approx(force.item())


@pytest.fixture(scope="module")
def desc():
    return Description.load("ethrc_v1")


def test_plant_core_on_description(desc):
    joints = list(desc.joints)
    plant = PlantCore(desc, joints, 2, PlantCfg(dtype=D64))
    assert plant.map.num_drives == len(desc.drives) and len(plant.map.ankles) == len(desc.linkages)
    standing = torch.tensor([desc.joints[n].standing_offset_rad for n in joints], dtype=D64).expand(2, -1)
    qdrv, _, _ = plant.map.drive_state(standing, torch.zeros_like(standing))
    demand = DriveDemand.pd(qdrv.clone(), plant.drive_stiffness.expand(2, -1), plant.drive_damping.expand(2, -1))
    plant.submit(demand, torch.zeros(2, dtype=torch.long))
    target = plant.pre_physics(0, standing, torch.zeros_like(standing))
    # Demanding the current pose at the baseline gains: zero force, target = current pose.
    assert torch.allclose(target, standing, atol=1e-9)
    fb = plant.feedback(standing, torch.zeros_like(standing))
    assert torch.allclose(fb.applied_torque_nm, torch.zeros(2, len(desc.drives), dtype=D64), atol=1e-9)
    # Ankle solver gains are the crank gains through J at standing: diag(J^T K J).
    for lk in desc.linkages:
        cols = [joints.index(j) for j in lk.joints]
        jac = desc.ankle_transmission(lk.side, dtype=D64).jacobian(standing[:1, cols])[0]
        k = torch.tensor([desc.drives[c].baseline_stiffness for c in (lk.upper, lk.lower)], dtype=D64)
        assert torch.allclose(plant.k0[0, cols], (jac**2 * k[:, None]).sum(0))


def test_drive_deviations_and_per_drive_arrival():
    env = TorqueSpeedEnvelope([HEJ90, HEJ90], dtype=D64)
    bank = DriveBank(env, 1, 2, dtype=D64)
    bank.p_scale[:] = torch.tensor([[1.1, 1.0]], dtype=D64)
    bank.position_offset[:] = torch.tensor([[0.0, 0.02]], dtype=D64)  # drive 1 reads 0.02 rad high
    bank.torque_scale[:] = torch.tensor([[1.0, 0.5]], dtype=D64)
    demand = DriveDemand.pd(torch.tensor([[0.1, 2.0]], dtype=D64), 320.0, 12.0)
    bank.submit(demand, torch.tensor([[0, STEP // 2]]))  # drive 1 arrives half way through the step
    out = bank.compute(0, STEP, torch.zeros(1, 2, dtype=D64), torch.zeros(1, 2, dtype=D64))
    assert out.demanded[0, 0].item() == pytest.approx(1.1 * 320.0 * 0.1)
    # Drive 1: off for the first half, then 320 * (2.0 - 0.02) demanded, capped at half the 140 Nm peak.
    assert out.demanded[0, 1].item() == pytest.approx(0.5 * 320.0 * 1.98)
    assert out.applied[0, 1].item() == pytest.approx(0.5 * 70.0)


def test_zero_torque_scale_applies_no_torque():
    """A full power sag (torque scale 0) leaves the drive law's demand and applies nothing, without NaNs."""
    bank = _bank()
    bank.torque_scale.zero_()
    bank.submit(_pd(0.0), torch.tensor([0]))
    out = bank.compute(0, STEP, torch.zeros(1, 1, dtype=D64), torch.zeros(1, 1, dtype=D64))
    assert out.applied.item() == 0.0 and out.demanded.item() == 0.0
    bank.submit(_pd(0.1), torch.tensor([STEP]))
    out = bank.compute(STEP, 2 * STEP, torch.zeros(1, 1, dtype=D64), torch.zeros(1, 1, dtype=D64))
    assert out.applied.item() == 0.0 and out.demanded.item() == pytest.approx(32.0)


def test_sliding_friction_relief(desc):
    """A sliding joint gets static minus dynamic friction back along its motion; at rest, or with its drive off,
    none."""
    from humanoid_sim.core import SLIDING_VELOCITY_RAD_S

    joints = list(desc.joints)
    plant = PlantCore(desc, joints, 2, PlantCfg(dtype=D64))
    expect = [desc.joints[n].friction - desc.joints[n].dynamic_friction for n in joints]
    assert plant.friction_relief[0].tolist() == pytest.approx(expect)
    standing = torch.tensor([desc.joints[n].standing_offset_rad for n in joints], dtype=D64).expand(2, -1)
    i = joints.index("elbow_flexion_l")
    qd = torch.zeros_like(standing)
    qd[:, i] = torch.tensor([10 * SLIDING_VELOCITY_RAD_S, -10 * SLIDING_VELOCITY_RAD_S], dtype=D64)

    def target(relief, enabled=True):
        plant.reset(torch.arange(2))
        plant.friction_relief[:] = relief
        if enabled:
            qdrv, _, _ = plant.map.drive_state(standing, qd)
            demand = DriveDemand.pd(qdrv.clone(), plant.drive_stiffness.expand(2, -1), plant.drive_damping.expand(2, -1))
            plant.submit(demand, torch.zeros(2, dtype=torch.long))
        return plant.pre_physics(0, standing, qd)

    shift = (target(0.3) - target(0.0))[:, i] * plant.k0[:, i]
    assert shift.tolist() == pytest.approx([0.3 * torch.tanh(torch.tensor(10.0)).item(), -0.3 * torch.tanh(
        torch.tensor(10.0)).item()])
    assert torch.allclose(target(0.3, enabled=False), target(0.0, enabled=False))


def test_an_off_drive_takes_its_back_drive_friction(desc):
    """The joint of a 1:1 drive that is off (after a reset, or by its demand) takes the family's backdrive torque as
    friction, per env; one that is on, its enabled friction; a crank-driven joint always keeps its own."""
    joints = list(desc.joints)
    plant = PlantCore(desc, joints, 2, PlantCfg(dtype=D64))
    enabled = torch.tensor([desc.joints[n].friction for n in joints], dtype=D64)
    backdrive = enabled.clone()
    for d in desc.drives.values():
        value = desc.family_value(d.family, "backdrive_torque")
        if d.crank is None and value is not None:
            backdrive[joints.index(d.joints[0])] = float(value)
    if torch.equal(backdrive, enabled):
        pytest.skip("the description records no backdrive torque")
    for lk in desc.linkages:
        for name in lk.joints:
            assert backdrive[joints.index(name)] == enabled[joints.index(name)]

    assert plant.friction_changed  # every drive starts off
    torch.testing.assert_close(plant.joint_friction(), backdrive.expand(2, -1))
    plant.friction_changed = False

    n = plant.map.num_drives
    demand = DriveDemand.pd(torch.zeros(2, n, dtype=D64), plant.drive_stiffness.expand(2, -1),
                            plant.drive_damping.expand(2, -1))
    demand.law[1] = LAW_DISABLED  # env 1: every drive disabled
    plant.submit(demand, torch.zeros(2, n, dtype=torch.long))
    assert plant.friction_changed
    torch.testing.assert_close(plant.joint_friction(), torch.stack([enabled, backdrive]))

    plant.enabled_friction[:] = 2 * enabled  # a randomized or fitted friction is the enabled one
    switched = torch.zeros(len(joints), dtype=torch.bool)
    switched[plant.backdrive_joints] = True
    torch.testing.assert_close(plant.joint_friction(),
                               torch.stack([2 * enabled, torch.where(switched, backdrive, 2 * enabled)]))

    plant.submit(demand, torch.zeros(2, n, dtype=torch.long), env_mask=torch.tensor([True, False]))
    plant.friction_changed = False
    plant.reset(torch.tensor([0]))  # a reset without a demand turns env 0's drives off
    assert plant.friction_changed
    torch.testing.assert_close(plant.joint_friction(), torch.where(switched, backdrive, 2 * enabled).expand(2, -1))


def test_dynamic_friction_from_the_description(tmp_path):
    import shutil

    import yaml

    root = Description.default_root()
    shutil.copytree(root / "ethrc_v1", tmp_path / "ethrc_v1", symlinks=True)
    path = tmp_path / "ethrc_v1" / "actuators.yaml"
    manifest = yaml.safe_load(path.read_text())
    table = manifest["spec"]
    table["joints"]["elbow_flexion_l"]["dynamic_friction"] = 0.004
    path.write_text(yaml.safe_dump(manifest))
    desc = Description.load("ethrc_v1", tmp_path)
    assert desc.joints["elbow_flexion_l"].dynamic_friction == 0.004
    assert desc.joints["elbow_flexion_r"].dynamic_friction == desc.joints["elbow_flexion_r"].friction
    plant = PlantCore(desc, list(desc.joints), 1, PlantCfg(dtype=D64))
    i = list(desc.joints).index("elbow_flexion_l")
    assert plant.friction_relief[0, i].item() == pytest.approx(desc.joints["elbow_flexion_l"].friction - 0.004)
    table["joints"]["elbow_flexion_l"]["dynamic_friction"] = 1.0  # above the static friction
    path.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="dynamic_friction"):
        _ = Description.load("ethrc_v1", tmp_path).joints
