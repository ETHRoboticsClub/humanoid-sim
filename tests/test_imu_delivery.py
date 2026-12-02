"""IMU sampling, errors and burst delivery."""

import math

import pytest
import torch

from humanoid_sim.model.asset import load_profile
from humanoid_sim.sensors.imu import (
    ImuDelivery,
    ImuDeliveryCfg,
    mount_misalignment_rad,
    pending_slots,
    rotvec_matrix,
)

STEP = 4_000_000
CFG = ImuDeliveryCfg(sample_period_ns=2_740_000, burst_period_ns=(13_900_000, 17_600_000), in_burst_spacing_ns=13_000,
                     gyro_noise_density=0.0, accel_noise_density=0.0)


def _run(imu, steps, fn, t0=0):
    for k in range(1, steps + 1):
        t = t0 + k * STEP
        g, f = fn(t)
        imu.step(t, g, f)


def test_ramp_is_sampled_on_the_sensor_clock_and_delivered_in_bursts():
    e = 8
    imu = ImuDelivery(CFG, e, dtype=torch.float64)
    imu.reset(torch.arange(e), 0, torch.zeros(e, 6, dtype=torch.float64))

    def ramp(t):  # gyro x = t in seconds, exactly linear
        g = torch.zeros(e, 3, dtype=torch.float64)
        g[:, 0] = t / 1e9
        return g, torch.zeros(e, 3, dtype=torch.float64)

    _run(imu, 250, ramp)  # 1 s
    s = imu.samples
    valid = s.stamp_ns >= 0
    assert valid[:, :5].all()
    # Interpolated value equals the ramp at each sample's measurement time.
    assert torch.allclose(s.gyro[..., 0][valid], s.sample_ns[valid].double() / 1e9, atol=1e-9)
    # Newest first: measurement times and sequence numbers descend; a sample is received after it is measured.
    assert (s.sample_ns[:, :-1] > s.sample_ns[:, 1:]).all()
    assert (s.seq[:, :-1] == s.seq[:, 1:] + 1).all()
    assert (s.stamp_ns >= s.sample_ns).all()
    # ~365 samples per second delivered (bursts every 14-18 ms carry 5-7 samples each).
    rate = s.count.double()
    assert ((rate > 330) & (rate < 370)).all()
    age = (s.stamp_ns[:, 0] - s.sample_ns[:, 0]).double()
    assert (age >= 0).all() and (age < CFG.burst_period_ns[1]).all()


def test_burst_stamps_and_sizes():
    imu = ImuDelivery(CFG, 1, dtype=torch.float64, seed=3)
    imu.reset(torch.arange(1), 0, torch.zeros(1, 6, dtype=torch.float64))
    stamps = []
    for k in range(1, 500):
        imu.step(k * STEP, torch.zeros(1, 3, dtype=torch.float64), torch.zeros(1, 3, dtype=torch.float64))
        stamps.append(imu.samples.stamp_ns[0].clone())
    s = imu.samples.stamp_ns[0]
    gaps = (s[:-1] - s[1:]).tolist()
    in_burst = [g for g in gaps if g < 1_000_000]
    between = [g for g in gaps if g >= 1_000_000]
    assert set(in_burst) == {CFG.in_burst_spacing_ns}
    assert all(CFG.burst_period_ns[0] - 2 * CFG.in_burst_spacing_ns * 8 <= g <= CFG.burst_period_ns[1] for g in between)


def test_errors_bias_misalignment_and_noise():
    e = 4
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_noise_density": 1e-3, "accel_noise_density": 0.0})
    imu = ImuDelivery(cfg, e, dtype=torch.float64)
    imu.reset(torch.arange(e), 0)
    imu.gyro_bias[:] = torch.tensor([0.01, 0.0, 0.0])
    imu.misalignment[:, 2] = math.pi / 2  # 90° about z: x → y
    f = torch.tensor([[1.0, 0.0, 9.81]], dtype=torch.float64).expand(e, 3)
    g = torch.zeros(e, 3, dtype=torch.float64)
    imu.step(0, g, f)  # sets the interpolation start
    for k in range(1, 100):
        imu.step(k * STEP, g, f)
    s = imu.samples
    assert torch.allclose(s.specific_force[:, 0], torch.tensor([0.0, 1.0, 9.81], dtype=torch.float64), atol=1e-9)
    gx = s.gyro[..., 0][s.stamp_ns >= 0]
    sigma = 1e-3 * math.sqrt(1e9 / cfg.sample_period_ns)
    assert gx.mean().item() == pytest.approx(0.01, abs=4 * sigma / math.sqrt(gx.numel()))
    assert gx.std().item() == pytest.approx(sigma, rel=0.3)
    r = rotvec_matrix(torch.tensor([[0.3, -0.2, 0.5]], dtype=torch.float64))[0]
    assert torch.allclose(r.T @ r, torch.eye(3, dtype=torch.float64), atol=1e-12)


def test_noise_off_gives_an_ideal_sensor_and_back():
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_noise_density": 1e-3, "accel_noise_density": 1e-3})
    imu = ImuDelivery(cfg, 1, dtype=torch.float64)
    imu.reset(torch.arange(1), 0)
    f = torch.tensor([[0.0, 0.0, 9.81]], dtype=torch.float64)
    g = torch.zeros(1, 3, dtype=torch.float64)

    def run(start):
        for k in range(start, start + 60):
            imu.step(k * STEP, g, f)
        valid = imu.samples.stamp_ns[0] >= 0
        return imu.samples.gyro[0][valid], imu.samples.specific_force[0][valid]

    imu.step(0, g, f)
    imu.set_noise(False)
    gyro, acc = run(1)
    assert gyro.abs().max().item() == 0.0 and torch.allclose(acc, f.expand_as(acc), atol=1e-12)
    imu.set_noise(True)
    gyro, _ = run(200)
    assert gyro.std().item() > 0


def test_reset_clears_an_env_only():
    imu = ImuDelivery(CFG, 2, dtype=torch.float64)
    imu.reset(torch.arange(2), 0, torch.zeros(2, 6, dtype=torch.float64))
    z = torch.zeros(2, 3, dtype=torch.float64)
    _run(imu, 50, lambda t: (z, z))
    before = imu.samples.count.clone()
    imu.reset(torch.tensor([1]), 50 * STEP)
    assert imu.samples.count.tolist() == [before[0].item(), 0]
    assert (imu.samples.stamp_ns[1] == -1).all() and (imu.samples.stamp_ns[0, :5] >= 0).all()
    _run(imu, 50, lambda t: (z, z), t0=50 * STEP)
    assert imu.samples.seq[1, 0].item() == imu.samples.count[1].item()


def test_turn_on_bias_is_drawn_per_env_at_reset():
    e = 4000
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_turn_on_bias": 1.5e-3, "accel_turn_on_bias": 0.02})
    imu = ImuDelivery(cfg, e, dtype=torch.float64)
    imu.reset(torch.arange(e), 0)
    std = imu.turn_on.std(dim=0)
    assert torch.allclose(std[:3], torch.full((3,), 1.5e-3, dtype=torch.float64), rtol=0.05)
    assert torch.allclose(std[3:], torch.full((3,), 0.02, dtype=torch.float64), rtol=0.05)
    before = imu.turn_on.clone()
    imu.reset(torch.tensor([0]), 0)
    assert not torch.equal(imu.turn_on[0], before[0]) and torch.equal(imu.turn_on[1:], before[1:])
    # A sample at rest reads the bias (no white noise configured).
    z = torch.zeros(e, 3, dtype=torch.float64)
    _run(imu, 10, lambda t: (z, z))
    assert torch.allclose(imu.samples.gyro[:, 0], imu.turn_on[:, :3], atol=1e-12)


def test_the_model_bias_survives_a_reset_that_keeps_it_and_changes_at_power_on():
    e = 64
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_turn_on_bias": 1.5e-3, "accel_turn_on_bias": 0.02,
                            "gyro_bias_instability": 1e-3, "accel_bias_instability": 1e-3})
    imu = ImuDelivery(cfg, e, dtype=torch.float64, seed=5)
    everyone = torch.arange(e)
    imu.reset(everyone, 0, keep_seq=True)  # power-on: drawn
    turn_on, drift = imu.turn_on.clone(), imu.drift.clone()
    assert turn_on.abs().max() > 0 and drift.abs().max() > 0
    z = torch.zeros(e, 3, dtype=torch.float64)
    _run(imu, 20, lambda t: (z, z))
    held = imu.turn_on.clone()
    _run(imu, 5, lambda t: (z, z), t0=20 * STEP)
    imu.reset(everyone, 25 * STEP, keep_seq=True, redraw_bias=False)  # the runtime's RESET
    assert torch.equal(imu.turn_on, held) and torch.equal(imu.turn_on, turn_on)
    assert (imu.samples.count == 0).all() and (imu.samples.stamp_ns == -1).all()  # the buffers still restart
    _run(imu, 10, lambda t: (z, z), t0=25 * STEP)
    assert torch.allclose(imu.samples.gyro[:, 0], imu.turn_on[:, :3] + imu.drift[:, :3], atol=1e-4)  # still read
    imu.reset(everyone, 35 * STEP, keep_seq=True)  # a new power-on: drawn again, for every env
    assert not (imu.turn_on == turn_on).any(dim=1).any()


MOUNT = {"devices": {"imu_mount": {"misalignment_deg": [0.0, 1.0, -0.5]}}}  # a profile with a mount tilt


def test_a_profiles_mount_tilt_is_read_in_radians():
    x, y, z = mount_misalignment_rad(MOUNT)
    assert (x, y, z) == (0.0, math.radians(1.0), math.radians(-0.5))
    assert mount_misalignment_rad({"devices": {}}) == (0.0, 0.0, 0.0)
    for robot in ("ethrc_v1", "g1_29dof_rev_1_0"):  # neither profile applies a tilt (docs/sensors.md)
        assert mount_misalignment_rad(load_profile(robot)) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="three finite numbers"):
        mount_misalignment_rad({"devices": {"imu_mount": {"misalignment_deg": [0.0, 1.0]}}})


def test_the_mount_tilt_turns_a_level_chip_reading_into_the_robots_at_rest():
    # The V1 on the gantry's bars (docs/sensors.md): the chip, -x up when level, read (-9.7821, -0.0177, 0.3312) m/s2
    # with the torso, by a phone on its shoulders, 0.94 deg forward and 0.57 deg low on the right. imu_joint's
    # axes: chip -x is base up, chip -y is base left, chip -z is base forward. A tilt of 1.0 deg about chip y and
    # -0.5 deg about chip z accounts for it.
    g = 9.7875
    pitch, roll = math.radians(0.94), math.radians(0.57)
    up_chip = torch.tensor([-math.cos(pitch) * math.cos(roll), -math.sin(roll), math.sin(pitch)], dtype=torch.float64)
    m = torch.tensor(mount_misalignment_rad(MOUNT), dtype=torch.float64)
    read = (rotvec_matrix(m) @ up_chip) * g
    assert read.tolist() == pytest.approx([-9.7821, -0.0177, 0.3312], abs=0.03)


def test_bias_drift_is_stationary_and_decorrelates():
    e, tau_ns = 2000, 200_000_000
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_bias_instability": 1e-3, "bias_correlation_time_ns": tau_ns})
    imu = ImuDelivery(cfg, e, dtype=torch.float64)
    imu.reset(torch.arange(e), 0)
    z = torch.zeros(e, 3, dtype=torch.float64)
    start = imu.drift[:, 0].clone()
    _run(imu, 100, lambda t: (z, z))  # 0.4 s, two correlation times
    end = imu.drift[:, 0]
    assert end.std().item() == pytest.approx(1e-3, rel=0.1)
    assert torch.corrcoef(torch.stack([start, end]))[0, 1].item() == pytest.approx(math.exp(-2), abs=0.06)
    assert imu.samples.gyro[:, 0, 0].std().item() == pytest.approx(1e-3, rel=0.1)  # the samples carry it


def test_noise_off_also_drops_the_models_bias():
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "gyro_turn_on_bias": 1e-2, "gyro_bias_instability": 1e-3})
    imu = ImuDelivery(cfg, 3, dtype=torch.float64)
    imu.reset(torch.arange(3), 0)
    imu.gyro_bias[:] = 0.5  # the randomization's bias stays
    imu.set_noise(False)
    z = torch.zeros(3, 3, dtype=torch.float64)
    _run(imu, 20, lambda t: (z, z))
    assert torch.allclose(imu.samples.gyro[:, 0], torch.full((3, 3), 0.5, dtype=torch.float64), atol=1e-12)


def test_a_latency_holds_each_sample_at_least_that_long_per_env():
    cfg = ImuDeliveryCfg(**{**CFG.__dict__, "sample_period_ns": 2_500_000, "burst_period_ns": (2_500_000, 2_500_000),
                            "in_burst_spacing_ns": 0})
    latency = torch.tensor([0, 1_000_000, 2_100_000, 5_000_000, 12_000_000, 60_000_000])
    e = len(latency)
    cfg = ImuDeliveryCfg(**{**cfg.__dict__, "pending": pending_slots(cfg, int(latency.max()), STEP)})
    imu = ImuDelivery(cfg, e, dtype=torch.float64)
    imu.reset(torch.arange(e), 0, torch.zeros(e, 6, dtype=torch.float64))
    imu.latency_ns.copy_(latency)
    _run(imu, 250, lambda t: (torch.zeros(e, 3, dtype=torch.float64), torch.zeros(e, 3, dtype=torch.float64)))
    s = imu.samples
    age = s.stamp_ns - s.sample_ns
    assert (age >= latency.unsqueeze(1)).all()
    # Bursts every sample period: at most one period beyond the latency, and none missed.
    assert (age < latency.unsqueeze(1) + cfg.burst_period_ns[1]).all()
    assert (s.seq[:, :-1] == s.seq[:, 1:] + 1).all()


def test_an_output_field_rounds_each_sample_to_whole_counts_and_saturates():
    imu = ImuDelivery(CFG, 2)
    imu.reset(torch.arange(2), 0, torch.zeros(2, 6))
    lsb = torch.tensor([2.0**-9] * 3 + [2.0**-8] * 3)
    imu.lsb.copy_(lsb)
    g = torch.tensor([[0.3e-3, 1.1e-3, -40.0], [-3.0e-3, 1.0, 70.0]])
    f = torch.tensor([[0.0, 1.0e-3, 9.80665], [-200.0, 0.5, 3.0e-3]])
    _run(imu, 10, lambda t: (g, f))
    got = torch.cat([imu.samples.gyro[:, 0], imu.samples.specific_force[:, 0]], dim=1)
    want = torch.round(torch.cat([g, f], dim=1) / lsb).clamp(-32768, 32767) * lsb
    assert torch.equal(got, want)
    assert got[1, 2].item() == 32767 * 2.0**-9 and got[1, 3].item() == -32768 * 2.0**-8  # saturated
    assert torch.equal(torch.round(got / lsb), got / lsb)  # on the grid


def test_without_an_output_field_samples_are_not_quantized():
    imu = ImuDelivery(CFG, 1)
    imu.reset(torch.arange(1), 0, torch.zeros(1, 6))
    g, f = torch.tensor([[0.3e-3, 1.1e-3, -0.7e-3]]), torch.tensor([[1e-3, 2e-3, 9.80665]])
    _run(imu, 10, lambda t: (g, f))
    assert torch.equal(imu.samples.gyro[:, 0], g) and torch.equal(imu.samples.specific_force[:, 0], f)


def _every_sample(**kw):
    """One sample per burst, so every sample is its own delivery."""
    return ImuDeliveryCfg(**{**CFG.__dict__, "sample_period_ns": 2_500_000, "burst_period_ns": (2_500_000, 2_500_000),
                             "in_burst_spacing_ns": 0, **kw})


def _stepped(cfg, n, g, f, *, seed=0, dtype=torch.float64, e=1, steps=1):
    """``n`` sensor samples of a constant input; the newest delivered samples."""
    imu = ImuDelivery(cfg, e, dtype=dtype, seed=seed)
    imu.reset(torch.arange(e), 0, torch.zeros(e, 6, dtype=dtype))
    t = 0
    for _ in range(n):
        t += cfg.sample_period_ns
        imu.step(t, g.expand(e, 3), f.expand(e, 3))
    return imu


def test_samples_saturate_at_the_configured_full_scale_per_axis():
    cfg = _every_sample(gyro_range=34.9, accel_range=98.0665)
    g = torch.tensor([[40.0, -40.0, 1.0]], dtype=torch.float64)
    f = torch.tensor([[120.0, -120.0, 9.8]], dtype=torch.float64)
    imu = _stepped(cfg, 20, g, f)
    assert imu.samples.gyro[0, 0].tolist() == [34.9, -34.9, 1.0]
    assert imu.samples.specific_force[0, 0].tolist() == [98.0665, -98.0665, 9.8]


def test_saturation_clips_the_sample_with_its_errors_before_the_output_field_rounds_it():
    cfg = _every_sample(gyro_range=1.0, accel_range=10.0)
    imu = ImuDelivery(cfg, 1, dtype=torch.float64)
    imu.reset(torch.arange(1), 0, torch.zeros(1, 6, dtype=torch.float64))
    imu.gyro_bias.fill_(0.5)  # 0.8 rad/s + 0.5 bias = 1.3: clipped
    imu.lsb.copy_(torch.tensor([0.3] * 3 + [0.3] * 3, dtype=torch.float64))
    g = torch.tensor([[0.8, 0.0, 0.0]], dtype=torch.float64)
    _run(imu, 5, lambda t: (g, torch.zeros(1, 3, dtype=torch.float64)))
    assert imu.samples.gyro[0, 0, 0].item() == pytest.approx(0.9)  # clipped to 1.0, then 3 counts (4 counts, 1.2, if rounded first)


def test_a_latency_of_n_samples_delays_a_step_input_by_exactly_n_samples():
    n_delay = [0, 1, 4]
    cfg = _every_sample(pending=16)
    t = cfg.sample_period_ns
    arrival = []
    for n in n_delay:
        imu = ImuDelivery(cfg, 1, dtype=torch.float64)
        imu.reset(torch.arange(1), 0, torch.zeros(1, 6, dtype=torch.float64))
        imu.next_sample.fill_(t)  # phase fixed so sample k is taken at k * t
        imu.next_burst.fill_(t)
        imu.latency_ns.fill_(n * t)
        seen = None
        for k in range(1, 40):
            step = torch.zeros(1, 3, dtype=torch.float64)
            g = step + (1.0 if k >= 10 else 0.0)  # the input steps at sample 10
            imu.step(k * t, g, torch.zeros(1, 3, dtype=torch.float64))
            if seen is None and imu.samples.gyro[0, 0, 0].item() == 1.0:
                seen = k
        arrival.append(seen)
    assert arrival[1] - arrival[0] == 1 and arrival[2] - arrival[0] == 4


def test_drop_rate_converges_to_p_and_omitted_samples_leave_gaps_in_seq():
    p, n = 0.2, 4000
    cfg = _every_sample(drop_probability=p, history=n, pending=16)
    imu = ImuDelivery(cfg, 4, dtype=torch.float64, seed=1)
    imu.reset(torch.arange(4), 0, torch.zeros(4, 6, dtype=torch.float64))
    t = 0
    for _ in range(n + 8):
        t += cfg.sample_period_ns
        imu.step(t, torch.zeros(4, 3, dtype=torch.float64), torch.zeros(4, 3, dtype=torch.float64))
    taken = imu.seq  # every sample taken, lost or not
    delivered = imu.samples.count
    rate = 1.0 - delivered.double() / taken.double()
    assert (rate - p).abs().max() < 0.03
    s = imu.samples
    for e in range(4):
        sq = s.seq[e, : int(min(delivered[e], n))]
        gaps = sq[:-1] - sq[1:]
        assert (gaps >= 1).all() and (gaps > 1).any()


def test_a_held_drop_repeats_the_previous_output_and_keeps_the_sequence():
    p, n = 0.3, 3000
    cfg = _every_sample(drop_probability=p, drop_mode="hold", history=n, pending=16)
    imu = ImuDelivery(cfg, 1, dtype=torch.float64, seed=2)
    imu.reset(torch.arange(1), 0, torch.zeros(1, 6, dtype=torch.float64))
    t = 0
    for k in range(n):
        t += cfg.sample_period_ns
        imu.step(t, torch.full((1, 3), float(k), dtype=torch.float64), torch.zeros(1, 3, dtype=torch.float64))
    s = imu.samples
    m = int(min(s.count[0], n))
    assert (s.seq[0, : m - 1] - s.seq[0, 1:m] == 1).all()  # nothing missing
    g = s.gyro[0, :m, 0]
    held = g[:-1] == g[1:]  # newer sample equals the one before it
    assert abs(held.double().mean().item() - p) < 0.03
    assert (g[:-1] >= g[1:]).all()  # a held value is never newer than the truth, and the ramp never goes back


def test_without_drops_or_ranges_the_output_is_unchanged():
    base = _every_sample(gyro_noise_density=1e-4, accel_noise_density=5e-4, gyro_turn_on_bias=1e-3,
                         gyro_bias_instability=1e-5)
    off = _every_sample(gyro_noise_density=1e-4, accel_noise_density=5e-4, gyro_turn_on_bias=1e-3,
                        gyro_bias_instability=1e-5, gyro_range=0.0, accel_range=0.0, drop_probability=0.0)
    on_but_loose = _every_sample(gyro_noise_density=1e-4, accel_noise_density=5e-4, gyro_turn_on_bias=1e-3,
                                 gyro_bias_instability=1e-5, gyro_range=1e9, accel_range=1e9)
    g, f = torch.tensor([[0.1, -0.2, 0.3]]), torch.tensor([[0.0, 0.1, 9.8]])
    ref = _stepped(base, 50, g, f, seed=7, dtype=torch.float32, e=3)
    for cfg in (off, on_but_loose):
        got = _stepped(cfg, 50, g, f, seed=7, dtype=torch.float32, e=3)
        assert torch.equal(got.samples.gyro, ref.samples.gyro)
        assert torch.equal(got.samples.specific_force, ref.samples.specific_force)
        assert torch.equal(got.samples.seq, ref.samples.seq)


@pytest.mark.parametrize("kw", [dict(gyro_range=-1.0), dict(drop_probability=1.5), dict(drop_mode="skip")])
def test_a_bad_range_or_drop_setting_is_refused(kw):
    with pytest.raises(ValueError):
        ImuDelivery(_every_sample(**kw), 1)
