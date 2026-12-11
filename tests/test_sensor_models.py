"""Sensor models and every robot's rig."""

import configparser
import math
from pathlib import Path

import numpy as np
import pytest

from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description, robots
from humanoid_sim.model.urdf import PreparedUrdf
from humanoid_sim.sensors import rigs
from humanoid_sim.sensors.geometry import ENCODINGS, Mount, quat_matrix
from humanoid_sim.sensors.models import (
    Camera,
    Imu,
    LivoxMid360,
    Mti610,
    OakDW,
    RealSenseD435i,
    Rig,
    UnitreeG1Imu,
    ZedMini,
    ZedMiniImu,
    ZedMiniLeftColour,
)

ROBOTS = robots()
CALIBRATION = Path(__file__).resolve().parents[1] / "calibration"
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes (x right, y down, z forward)


def test_the_mti_610_is_its_leaflet():
    assert Mti610.gyro_noise_density_rad_s_sqrt_hz == pytest.approx(1.2217e-4, rel=1e-4)
    assert Mti610.accel_noise_density_m_s2_sqrt_hz == pytest.approx(5.884e-4, rel=1e-3)
    assert Mti610.gyro_bias_instability_rad_s == pytest.approx(3.878e-5, rel=1e-3)
    assert Mti610.accel_bias_instability_m_s2 == pytest.approx(1.471e-4, rel=1e-3)
    assert LivoxMid360.elevation_max_rad == pytest.approx(math.radians(52.0))


def test_an_imu_without_figures_is_ideal():
    cfg = UnitreeG1Imu("imu_link", sample_period_ns=2_000_000).delivery_cfg()
    assert cfg.gyro_noise_density == cfg.gyro_turn_on_bias == cfg.gyro_bias_instability == 0.0
    assert cfg.burst_period_ns == (2_000_000, 2_000_000) and cfg.in_burst_spacing_ns == 0


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_rig_sits_on_its_description(robot):
    desc = Description.load(robot)
    imu = rigs.imu(desc)
    assert imu.frame == desc.imu_link()
    cfg = imu.delivery_cfg()
    assert cfg.pending * cfg.sample_period_ns >= cfg.burst_period_ns[1]


def test_the_v1_carries_the_mti_610_on_can_and_an_oak_d_w():
    rig = rigs.rig("ethrc_v1")
    assert {n: type(s) for n, s in rig.sensors.items()} == {"imu": Mti610, "camera0": OakDW}
    assert rig.unsimulated() == ["camera0"] and rig.unsimulated(rtx=True) == []  # the RTX sensors render it
    cfg = rig.imu.delivery_cfg()
    assert cfg.gyro_turn_on_bias == Mti610.gyro_turn_on_bias_rad_s
    assert (cfg.sample_period_ns, cfg.burst_period_ns) == (2_500_000, (2_500_000, 2_500_000))  # 400 Hz, no bursts
    assert rig.imu.output_lsb == (2.0**-9, 2.0**-8)  # the MTi's CAN RateOfTurn and Acceleration fields


@pytest.mark.parametrize("lsb", [(0.0, 1.0), (1.0,), (1.0, -1.0)])
def test_an_output_field_needs_two_positive_resolutions(lsb):
    with pytest.raises(ValueError, match="output_lsb"):
        Mti610("imu_link", sample_period_ns=2_500_000, output_lsb=lsb)


@pytest.mark.parametrize("robot", ["g1_29dof_rev_1_0", "g1_29dof_with_hand_rev_1_0"])
def test_the_g1_carries_its_body_imu_and_a_mid360(robot):
    rig = rigs.rig(robot)
    assert {n: type(s) for n, s in rig.sensors.items()} == {"imu": UnitreeG1Imu, "mid360": LivoxMid360}
    assert rig.unsimulated() == ["mid360"] and rig.unsimulated(rtx=True) == []


def test_an_extra_rig_adds_sensors_and_unknown_or_clashing_ones_are_refused():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    rig = rigs.load(desc.robot, desc, "g1-cameras")
    assert {n: type(s) for n, s in rig.sensors.items()} == {
        "imu": UnitreeG1Imu, "mid360": LivoxMid360, "zed": ZedMini, "zed_imu": ZedMiniImu}
    rig = rigs.load(desc.robot, desc, "g1-cameras-d435")
    assert {n: type(s) for n, s in rig.sensors.items()} == {
        "imu": UnitreeG1Imu, "mid360": LivoxMid360, "zed": ZedMini, "zed_imu": ZedMiniImu, "d435": RealSenseD435i}
    with pytest.raises(ValueError, match="g1-cameras"):
        rigs.load(desc.robot, desc, "g1-lidars")
    with pytest.raises(ValueError, match="already in the rig"):
        rigs.rig(desc.robot).extended(Rig(mid360=LivoxMid360("mid360_link")))


def _rotation_vector(v):
    """The rotation matrix of a rotation vector (axis times angle in radians), Rodrigues' formula."""
    theta = float(np.linalg.norm(v))
    kx, ky, kz = np.asarray(v) / theta
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def test_the_g1_zed_mini_is_its_units_factory_calibration():
    """The ZED Mini against the factory file of the unit the G1 carries, at HD720 as Controls' zed backend opens it:
    each eye's lens, and the right eye placed (Baseline, TY, TZ in mm) and turned (the rotation vector RX, CV, RZ) in
    the left eye's optical frame."""
    ini = configparser.ConfigParser()
    ini.read(CALIBRATION / "zed-mini_SN19945568.conf")
    zed = rigs.g1_cameras().sensors["zed"]
    for eye in ("left", "right"):
        lens = ini[f"{eye.upper()}_CAM_HD"]
        assert zed.intrinsics[eye] == pytest.approx([float(lens[k]) for k in ("fx", "fy", "cx", "cy")])
        model, coefficients = zed.distortion[eye]
        assert model == "equidistant"
        assert coefficients == pytest.approx([float(lens[k]) for k in ("k1", "k2", "k3", "k4")])
    stereo = ini["STEREO"]
    place_mm = [float(stereo[k]) for k in ("Baseline", "TY", "TZ")]
    turn = [float(stereo[f"{k}_HD"]) for k in ("RX", "CV", "RZ")]
    np.testing.assert_allclose(zed.stream_offsets_m["right"], OPTICAL @ place_mm / 1000.0, atol=1e-12)
    np.testing.assert_allclose(quat_matrix(zed.stream_rotations_xyzw["right"]), OPTICAL @ _rotation_vector(turn),
                               atol=1e-9)
    assert zed.stream_offsets_m["left"] == (0.0, 0.0, 0.0) and "left" not in zed.stream_rotations_xyzw


def test_the_zed_left_eye_is_in_colour_when_the_unit_env_says_so(monkeypatch):
    """As Controls' zed backend: ETHRC_CAMERA_ZED_LEFT_COLOR=1 makes the left eye colour (bgr8), the right stays grey;
    unset or 0 leaves both grey; anything else is refused."""
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    monkeypatch.delenv(rigs.ZED_LEFT_COLOR_ENV, raising=False)
    assert dict(rigs.load(desc.robot, desc, "g1-cameras").sensors["zed"].stream_kinds) == {"left": "mono",
                                                                                          "right": "mono"}
    monkeypatch.setenv(rigs.ZED_LEFT_COLOR_ENV, "1")
    for extra in ("g1-cameras", "g1-cameras-d435"):
        zed = rigs.load(desc.robot, desc, extra).sensors["zed"]
        assert isinstance(zed, ZedMiniLeftColour) and dict(zed.stream_kinds) == {"left": "color", "right": "mono"}
        assert ENCODINGS[zed.stream_kinds["left"]] == "bgr8"
        # the same unit, lens and calibration as the grey one
        assert zed.intrinsics == rigs.g1_cameras(left_colour=False).sensors["zed"].intrinsics
    monkeypatch.setenv(rigs.ZED_LEFT_COLOR_ENV, "0")
    assert type(rigs.g1_cameras().sensors["zed"]) is ZedMini
    assert type(rigs.g1_cameras(left_colour=True).sensors["zed"]) is ZedMiniLeftColour
    monkeypatch.setenv(rigs.ZED_LEFT_COLOR_ENV, "yes")
    with pytest.raises(ValueError, match="1, 0 or unset"):
        rigs.g1_cameras()


def test_a_robot_without_a_rig_has_no_imu():
    with pytest.raises(ValueError, match="no IMU"):
        rigs.rig("no_such_robot").imu


def test_a_sensor_takes_one_name():
    imu = Mti610("imu_link", sample_period_ns=2_500_000)
    Rig(imu=imu)
    with pytest.raises(ValueError, match="already named 'imu'"):
        Rig(body_imu=imu)


def test_frames_are_checked_against_the_description():
    desc = Description.load("ethrc_v1")
    with pytest.raises(ValueError, match="no link"):
        Rig(imu=Mti610("no_such_link", sample_period_ns=2_500_000)).check_frames(desc)
    with pytest.raises(ValueError, match="imu_joint"):
        Rig(imu=Mti610("base_link", sample_period_ns=2_500_000)).check_frames(desc)


def _d435(**kw):
    intrinsics = dict.fromkeys(RealSenseD435i.streams, (300.0, 300.0, 320.0, 240.0))
    return RealSenseD435i("d435_link", **{"width": 640, "height": 480, "frame_period_ns": 33_333_333,
                                          "intrinsics": intrinsics, **kw})


def test_a_camera_unit_places_its_streams_over_the_nominal_ones():
    assert _d435().stream_offsets_m["mono_right"] == (0.0, -0.050, 0.0)
    assert _d435(stream_offsets_m={"mono_right": (0.0, -0.0502, 0.0)}).stream_offsets_m["mono_right"] == (
        0.0, -0.0502, 0.0)
    assert _d435().rtx_ready
    assert not _d435(intrinsics={"rgb": (300.0, 300.0, 320.0, 240.0)}).rtx_ready  # streams without intrinsics


def test_values_are_checked():
    with pytest.raises(ValueError, match="sample_period_ns"):
        Mti610("imu_link", sample_period_ns=0)
    with pytest.raises(ValueError, match="sample_period_ns"):
        Mti610("imu_link", sample_period_ns=2.5e6)  # a float is not integer ns
    with pytest.raises(ValueError, match="low > high"):
        Mti610("imu_link", sample_period_ns=2_500_000, burst_period_ns=(3_000_000, 2_000_000))
    with pytest.raises(ValueError, match="thermal"):
        OakDW("camera0_camera", width=640, height=400, frame_period_ns=33_333_333,
              intrinsics={"thermal": (1.0, 1.0, 0.0, 0.0)})
    with pytest.raises(ValueError, match="coefficients"):
        _d435(distortion={"rgb": ("plumb_bob", (0.1, 0.0))})
    with pytest.raises(ValueError, match="coefficients"):
        _d435(distortion={"rgb": ("rational_polynomial", (0.0,) * 5)})
    with pytest.raises(ValueError, match="does not have"):
        _d435(stream_offsets_m={"thermal": (0.0, 0.0, 0.0)})
    with pytest.raises(ValueError, match="depth_focal_px"):
        _d435(depth_focal_px=0.0)
    with pytest.raises(ValueError, match="unit quaternion"):
        _d435(stream_rotations_xyzw={"depth": (0.0, 0.0, 1.0)})
    with pytest.raises(ValueError, match="unit quaternion"):
        _d435(stream_rotations_xyzw={"depth": (0.5, 0.5, 0.5, 0.6)})
    with pytest.raises(ValueError, match="does not have"):
        _d435(stream_rotations_xyzw={"thermal": (0.0, 0.0, 0.0, 1.0)})
    with pytest.raises(ValueError, match="link_from_camera_xyzw"):
        _d435(link_from_camera_xyzw=(0.5, 0.5, 0.5, 0.6))
    assert _d435().link_from_camera_xyzw is None
    with pytest.raises(ValueError, match="bias_correlation_time_ns"):
        type("Bad", (Imu,), {"bias_correlation_time_ns": 0})
    with pytest.raises(ValueError, match="gyro_noise_density"):
        type("Bad", (Imu,), {"gyro_noise_density_rad_s_sqrt_hz": -1.0})
    with pytest.raises(ValueError, match="stream_kinds"):
        type("Bad", (Camera,), {"streams": ("left",), "stream_kinds": {"left": "thermal"}})
    with pytest.raises(ValueError, match="depth_range_m"):
        type("Bad", (Camera,), {"streams": ("depth",), "depth_range_m": (2.0, 1.0)})


def test_review_regressions_integer_ns_shapes_frozen_defaults_and_names():
    with pytest.raises(ValueError, match="in_burst_spacing_ns"):
        Mti610("imu_link", sample_period_ns=2_500_000, in_burst_spacing_ns=13.5)
    with pytest.raises(ValueError, match="expected \\(low, high\\)"):
        Mti610("imu_link", sample_period_ns=2_500_000, burst_period_ns=(1, 2, 3))
    with pytest.raises(ValueError, match="resolution"):
        _d435(width=640.5)
    with pytest.raises(ValueError, match="coefficients"):
        _d435(distortion={"rgb": "equidistant"})
    with pytest.raises(TypeError):
        RealSenseD435i.stream_kinds["rgb"] = "depth"  # product figures are read-only
    assert type("StereoBase", (Camera,), {})  # an intermediate base without figures
    a, b = Mti610("imu_link", sample_period_ns=2_500_000), LivoxMid360("mid360_link")
    with pytest.raises(ValueError, match="two names"):
        Rig(imu=a, mid360=b, spare=a)
    assert (a.name, b.name) == ("", "")  # nothing named before the rig is accepted


def test_the_zed_imu_declares_measured_noise_at_a_guessed_mount():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    zed_imu = rigs.load(desc.robot, desc, "g1-cameras").sensors["zed_imu"]
    assert zed_imu.frame == rigs.load(desc.robot, desc, "g1-cameras").sensors["zed"].frame
    assert "MODELED GUESS" in ZedMiniImu.source  # the mount
    assert ZedMiniImu.noise_basis == "measured" and ZedMiniImu.gyro_noise_density_rad_s_sqrt_hz > 0
    cfg = zed_imu.delivery_cfg()
    assert cfg.sample_period_ns == 1_250_000  # 800 Hz, the datasheet's
    assert cfg.gyro_noise_density > 0 and cfg.accel_noise_density > 0
    assert cfg.gyro_bias_instability > 0 and cfg.accel_bias_instability > 0
    assert rigs.imu(desc).frame == desc.imu_link()  # the plant's own IMU stays the body one


def test_the_zed_imu_mounts_on_the_body_the_physics_keeps_its_frame_on():
    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    mount = Mount.from_description(desc, "camera0_camera")
    bodies = PreparedUrdf(desc, load_profile(desc.robot)).build().body_tree()
    assert mount.link in bodies and mount.link != desc.imu_link()


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_runtime_descriptor_declares_whether_the_imu_has_errors(robot):
    from humanoid_sim.runtime.host import imu_descriptor

    desc = Description.load(robot)
    noise = imu_descriptor(desc)["noise"]
    cfg = rigs.imu(desc).delivery_cfg()
    figures = (cfg.gyro_noise_density, cfg.accel_noise_density, cfg.gyro_turn_on_bias, cfg.accel_turn_on_bias,
               cfg.gyro_bias_instability, cfg.accel_bias_instability)
    assert noise["kind"] == ("modeled" if any(figures) else "ideal")
    assert noise["gyro_noise_density_rad_s_sqrt_hz"] == cfg.gyro_noise_density


def test_the_descriptor_declares_the_extra_rigs_imus_with_a_rigid_mount():
    from humanoid_sim.runtime.host import extra_imu_descriptors

    desc = Description.load("g1_29dof_with_hand_rev_1_0")
    assert extra_imu_descriptors(desc, None) == {}
    block = extra_imu_descriptors(desc, "g1-cameras")["zed_imu"]
    cfg = rigs.load(desc.robot, desc, "g1-cameras").sensors["zed_imu"].delivery_cfg()
    assert block["noise"]["gyro_noise_density_rad_s_sqrt_hz"] == cfg.gyro_noise_density
    assert block["noise"]["bias_model"] == "gauss_markov" and block["noise"]["kind"] in ("modeled", "measured")
    assert block["frame"] == "camera0_camera" and block["sample_period_ns"] == cfg.sample_period_ns
    assert block["mount"]["body"] in desc.link_names() and len(block["mount"]["rotation"]) == 3


def test_a_feedback_transfer_parses_into_the_delivered_samples_newest_first():
    import numpy as np

    from humanoid_sim.runtime.host import imu_samples

    h = 4
    gyro, accel = np.arange(12.0).reshape(h, 3), np.arange(12.0).reshape(h, 3) + 100
    ints = np.array([7, 6, 5, 0, 70, 60, 50, 0, 71, 61, 51, 0, 3], dtype=np.int64)  # seq, sample_ns, stamp_ns, count
    out = imu_samples(gyro, accel, ints, h)
    assert list(out["seq"]) == [7, 6, 5] and list(out["sample_ns"]) == [70, 60, 50] and list(out["stamp_ns"]) == [71, 61, 51]
    assert out["gyro_rad_s"][2].tolist() == [6.0, 7.0, 8.0] and out["specific_force_m_s2"][0].tolist() == [100.0, 101.0, 102.0]


def test_the_mti_610_clips_at_its_datasheet_full_scale_and_the_unmeasured_imus_do_not():
    cfg = Mti610("imu_link", sample_period_ns=2_500_000).delivery_cfg()
    assert cfg.gyro_range == pytest.approx(2000 * math.pi / 180) and cfg.accel_range == pytest.approx(10 * 9.80665)
    assert cfg.drop_probability == 0.0
    ideal = UnitreeG1Imu("imu_link", sample_period_ns=2_500_000).delivery_cfg()
    assert ideal.gyro_range == 0.0 and ideal.accel_range == 0.0 and ideal.drop_probability == 0.0
    assert Mti610("imu_link", sample_period_ns=2_500_000, drop_probability=0.1).delivery_cfg().drop_probability == 0.1
    with pytest.raises(ValueError):
        Mti610("imu_link", sample_period_ns=2_500_000, drop_probability=2.0)
