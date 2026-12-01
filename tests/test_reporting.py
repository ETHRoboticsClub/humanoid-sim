"""Drive reporting against Controls' fake drive: the values its own tests pin (Epos4Slave @ 3fa2c567a,
slave_bank_test.cpp Encoder.* and test_bank_binding.py)."""

import copy
import math

import pytest
import torch

from humanoid_sim.devices.feedback import DriveFeedback
from humanoid_sim.devices.reporting import DriveReporting, motor_increments_per_revolution
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description

# The fake drive's motor side (Epos4Profile's defaults): a 20480-pulse quadrature encoder behind a 4761/169 gear.
INCREMENTS = 4 * 20480 * 4761 / 169
STEP = 2 * math.pi / INCREMENTS / 400e-6  # rad/s per increment per 400 us sample
MILLI_RPM = 2 * math.pi / 60000


def _fb(position, velocity, torque):
    t = lambda v: torch.tensor([[v]], dtype=torch.float64)  # noqa: E731
    return DriveFeedback(t(position), t(velocity), t(torque), t(torque))


def test_counts_velocity_and_torque_as_epos4slave_reports_them():
    r = DriveReporting([4096], [2500.0], jitter=False, dtype=torch.float64)
    out = r.report(_fb(1.0, 5.0, 10.0))
    assert out.position_rad.item() == 652 * 2 * math.pi / 4096  # round(4096 / 2pi) counts
    assert out.velocity_rad_s.item() / MILLI_RPM == pytest.approx(47772, abs=1e-6)  # 735 increments per sample
    assert out.applied_torque_nm.item() == 10.0
    hi = DriveReporting([16384], [2500.0], jitter=False, dtype=torch.float64)
    assert round(hi.position(torch.tensor([[-0.5]], dtype=torch.float64)).item() * 16384 / (2 * math.pi)) == -1304


def test_velocity_is_whole_motor_encoder_increments_per_controller_sample():
    """0x34CA as test_bank_binding.py pins it: whole increments per sample, then whole milli-rpm."""
    r = DriveReporting([4096], [2500.0], jitter=False, dtype=torch.float64)
    for true in (0.123, -0.123, 3.0, 0.4 * STEP, 0.6 * STEP, -1.7 * STEP):
        v = r.velocity(torch.tensor([[true]], dtype=torch.float64)).item()
        assert v == pytest.approx(round(true / STEP) * STEP, abs=MILLI_RPM), true
        assert v / MILLI_RPM == pytest.approx(round(v / MILLI_RPM), abs=1e-6), true  # whole milli-rpm
    assert r.velocity(torch.tensor([[0.4 * STEP]], dtype=torch.float64)).item() == 0.0  # under half an increment


def test_velocity_ignores_the_output_encoder_and_follows_the_motor_increments():
    """The output encoder's counts no longer bound the velocity: 0.5 rad/s, a seventh of a 4096-count drive's
    0x606C count per sample, reads as itself to within an increment; a coarser motor side reads coarser."""
    fine = DriveReporting([4096], [2500.0], jitter=False, dtype=torch.float64)
    assert fine.velocity(torch.tensor([[0.5]], dtype=torch.float64)).item() == pytest.approx(0.5, abs=STEP / 2)
    coarse = DriveReporting([4096], [2500.0], jitter=False, dtype=torch.float64, motor_increments=[4 * 1024.0])
    step = 2 * math.pi / 4096 / 400e-6
    assert coarse.velocity(torch.tensor([[0.6 * step]], dtype=torch.float64)).item() == pytest.approx(step, abs=1e-3)


def test_jitter_is_one_count_at_most_and_takes_every_value():
    jittered = DriveReporting([4096] * 3, [2500.0] * 3, seed=3, dtype=torch.float64)
    exact = DriveReporting([4096] * 3, [2500.0] * 3, jitter=False, dtype=torch.float64)
    x = torch.full((500, 3), 0.25, dtype=torch.float64)
    delta = torch.round((jittered.position(x) - exact.position(x)) * 4096 / (2 * math.pi))
    assert set(delta.unique().tolist()) == {-1.0, 0.0, 1.0}


def test_profile_covers_every_drive_family():
    desc, profile = Description.load(), load_profile("ethrc_v1")
    r = DriveReporting.for_drives(desc, list(desc.drives), profile)
    hej90 = [i for i, d in enumerate(desc.drives) if desc.drives[d].family.startswith("HEJ90")]
    assert torch.allclose(r.counts_per_rad[hej90], torch.tensor(4096 / (2 * math.pi)))
    encoders = profile["devices"]["encoders"]
    want = [motor_increments_per_revolution(encoders[desc.drives[d].family]) for d in desc.drives]
    assert r.motor_increments.tolist() == want


def test_motor_increments_come_from_the_profile_or_the_fake_drive():
    assert motor_increments_per_revolution() == INCREMENTS
    assert motor_increments_per_revolution({"counts_per_revolution": 4096}) == INCREMENTS
    assert motor_increments_per_revolution({"motor_encoder_pulses": 1024, "gear_reduction": [25, 1]}) == 4 * 1024 * 25
    with pytest.raises(ValueError, match="go together"):
        motor_increments_per_revolution({"motor_encoder_pulses": 1024})
    with pytest.raises(ValueError, match="numerator, denominator"):
        motor_increments_per_revolution({"motor_encoder_pulses": 1024, "gear_reduction": 25})
    with pytest.raises(ValueError, match="positive integers"):
        motor_increments_per_revolution({"motor_encoder_pulses": 1024, "gear_reduction": [25, 0]})


def test_a_familys_motor_encoder_in_the_profile_sets_its_velocity_step():
    desc, profile = Description.load(), copy.deepcopy(load_profile("ethrc_v1"))
    drives = list(desc.drives)
    family = desc.drives[drives[0]].family
    profile["devices"]["encoders"][family].update(motor_encoder_pulses=1024, gear_reduction=[25, 1])
    r = DriveReporting.for_drives(desc, drives, profile, jitter=False)
    ours = torch.tensor([desc.drives[d].family == family for d in drives])
    assert set(r.motor_increments[ours].tolist()) == {4 * 1024 * 25.0}
    assert set(r.motor_increments[~ours].tolist()) == {INCREMENTS}


# -- the measured error a drive's reading carries on top of the quantization ---------------------------------------

# Standard deviation of the torque reading of a drive at rest, per family, in the V1 excitation captures exc-53f09771
# and exc-5fd2bcca (2026-10-28), pdo_feedback.csv, windows of 100 samples in which the position stayed within 2
# counts: 65 HEJ90, 16 HEJ70 and 35 HEJ50 windows.
MEASURED_AT_REST = {"HEJ90-48-140": 0.463, "HEJ70-48-50": 0.107, "HEJ50-48-30": 0.052}


def _rest(n, d=1):
    z = torch.zeros(n, d, dtype=torch.float64)
    return DriveFeedback(z, z.clone(), z.clone(), z.clone())


def test_a_drive_at_rest_reads_zero_velocity_with_the_profiles_noise():
    """No velocity noise: the dither measured on 0x606C is not 0x34CA's, whose noise is unmeasured."""
    desc = Description.load()
    r = DriveReporting.for_drives(desc, list(desc.drives), load_profile("ethrc_v1"), jitter=False, seed=1)
    out = r.report(DriveFeedback(*(torch.zeros(2000, len(desc.drives)) for _ in range(4))))
    assert not out.velocity_rad_s.any() and out.applied_torque_nm.any()


def test_a_leftover_velocity_dither_in_the_profile_raises():
    desc, profile = Description.load(), copy.deepcopy(load_profile("ethrc_v1"))
    for entry in profile["devices"]["feedback_noise"].values():
        entry["velocity_dither_counts"] = 0.5
    with pytest.raises(ValueError, match="velocity_dither_counts"):
        DriveReporting.for_drives(desc, list(desc.drives), profile)
    DriveReporting.for_drives(desc, list(desc.drives), profile, noise=False)  # the noise block is not read


@pytest.mark.parametrize("family", MEASURED_AT_REST)
def test_profile_torque_noise_has_the_standard_deviation_measured_at_rest(family):
    desc = Description.load()
    drives = [d for d in desc.drives if desc.drives[d].family == family][:1]
    r = DriveReporting.for_drives(desc, drives, load_profile("ethrc_v1"), jitter=False, seed=5)
    out = r.report(_rest(200_000)).applied_torque_nm.double()
    sigma = MEASURED_AT_REST[family]
    assert abs(out.std().item() / sigma - 1) < 0.04  # the reading is 0.462 against 0.463 Nm; the profile rounds it
    assert abs(out.mean().item()) < 5 * sigma / math.sqrt(len(out))
    assert torch.equal(out, torch.round(out * 1000) / 1000)  # still whole mNm
    assert torch.equal(r.report(_rest(10)).demanded_torque_nm, torch.zeros(10, 1, dtype=torch.float64))


def test_noise_off_reports_exactly_and_noise_is_reproducible_per_seed():
    desc, profile = Description.load(), load_profile("ethrc_v1")
    quiet = DriveReporting.for_drives(desc, list(desc.drives), profile, noise=False, jitter=False)
    out = quiet.report(DriveFeedback(*(torch.zeros(500, len(desc.drives)) for _ in range(4))))
    assert not out.velocity_rad_s.any() and not out.applied_torque_nm.any()
    a, b = (DriveReporting.for_drives(desc, list(desc.drives), profile, seed=9) for _ in range(2))
    fb = DriveFeedback(*(torch.zeros(50, len(desc.drives)) for _ in range(4)))
    assert torch.equal(a.report(fb).applied_torque_nm, b.report(fb).applied_torque_nm)
    assert a.report(fb).applied_torque_nm.any()


def test_noise_and_motor_increments_need_one_valid_value_per_drive():
    with pytest.raises(ValueError, match="sigmas"):
        DriveReporting([4096, 4096], [2500.0] * 2, torque_noise_nm=[0.5])
    with pytest.raises(ValueError, match="sigmas"):
        DriveReporting([4096], [2500.0], torque_noise_nm=[-0.1])
    with pytest.raises(ValueError, match="motor increments"):
        DriveReporting([4096, 4096], [2500.0] * 2, motor_increments=[INCREMENTS])
    with pytest.raises(ValueError, match="motor increments"):
        DriveReporting([4096], [2500.0], motor_increments=[0.0])
