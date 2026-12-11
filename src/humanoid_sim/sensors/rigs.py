"""Each robot's sensors, as on the robot (read from the running stacks, 2026-10-20), and extra rigs that add sensors a
robot's rig does not declare (``EXTRAS``, by name: ``examples/rtx_sensors.py --sensors NAME``). Sensors Controls does not
read are left out of a robot's rig: the G1's torso IMU, its Mid-360's own IMU and a stock G1's head D435 (the lab unit
has none; ``g1-cameras-d435`` adds it). The cameras' factory calibrations are in ``calibration/``."""

from __future__ import annotations

import os

from humanoid_sim.sensors.models import (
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

# The unit env's switch for the ZED's left eye, as Controls' zed backend reads it: "1" colour (bgr8), "0" or unset grey
# (mono8, the default). The right eye is grey either way.
ZED_LEFT_COLOR_ENV = "ETHRC_CAMERA_ZED_LEFT_COLOR"


def zed_left_colour(text: str | None = None) -> bool:
    """Whether the ZED's left eye is in colour: ``text``, or the environment's ZED_LEFT_COLOR_ENV when None."""
    if text is None:
        text = os.environ.get(ZED_LEFT_COLOR_ENV, "")
    if text not in ("", "0", "1"):
        raise ValueError(f"{ZED_LEFT_COLOR_ENV}={text}: 1, 0 or unset")
    return text == "1"


def ethrc_v1() -> Rig:
    return Rig(
        # 400 Hz over CAN (Controls ethrc_mti_can), each sample reaching the host as it is sent: kernel stamps of
        # /imu/data_raw on the V1 (2026-10-20, 2000 samples) are 2.47 ms apart (median; p1 2.33, p99 3.12 ms), none
        # missed. The exc-* captures' bursts were the earlier serial path.
        # Over CAN the host reads RateOfTurn in counts of 2^-9 rad/s and Acceleration in 2^-8 m/s^2, signed 16-bit
        # (MT CAN Protocol MT1604P 2020.A 6.4.2 and 6.4.4, as Controls' ethrc_mti_can decodes them; the 2026-10-28
        # exc-* captures sit on that grid).
        imu=Mti610("imu_link", sample_period_ns=2_500_000, output_lsb=(2.0**-9, 2.0**-8)),
        # As Controls' camera service opens it, with the unit's calibration (camera_info on the V1: rgb and mono_left
        # 2026-10-20, mono_right and depth 2026-11-02, unchanged rgb and mono_left). Depth is on the rectified left
        # image, whose camera matrix DepthAI takes from the right imager: close to mono_right's, not mono_left's.
        # The unit turns disparity back into depth with mono_left's fx instead: every depth in 60 s of its depth
        # stream (2026-11-02, sub-pixel off) is 21339 mm px over a whole number, 283.60 px times the 75.243 mm
        # baseline of /tf_static, so it reports depths 0.5 % farther than they are.
        # The raw streams' lenses are rational polynomials, as their camera_info gives them (2026-11-02: Controls'
        # backend reads the device's calibration and refits fx, fy, cx, cy, p1, p2 without its tilt terms tau_x,
        # tau_y, 0.08 to 0.20 deg; its thin-prism terms are zero); depth is rectified, a plain pinhole. Each stream's
        # place and orientation are the unit's calibration, as /tf_static gives them (2026-11-02): mono_left is the
        # camera frame's origin at the nominal orientation; the rectified depth view is turned 0.38 deg from it,
        # mono_right sits 75.243 mm away, turned 0.12 deg, and rgb 37.65 mm away, turned 0.78 deg. The device's own
        # calibration (readCalibration(), 2026-11-07: its factory calibration;
        # calibration/oak-d-w_19443010313B604800.json) agrees to 0.42 px.
        # The camera frame is mono_left's link, camera2_link, turned in it: no camera link is a camera frame
        # (humanoid-urdf's known gaps). The V1's USD, which places it here, points the camera links x left, y down
        # and z backward; its URDF points them x left, y up and z forward, a half turn about x from the USD's.
        # Modeled until the description has the camera's own frame.
        camera0=OakDW("camera2_link", width=640, height=400, frame_period_ns=33_333_333,
                      intrinsics={"rgb": (283.087462, 282.805448, 325.969479, 198.375709),
                                  "mono_left": (283.604271, 283.556541, 321.744194, 196.769579),
                                  "mono_right": (282.176691, 282.201086, 322.219193, 195.29002),
                                  "depth": (282.187653, 282.203949, 322.194153, 195.345032)},
                      distortion={"rgb": ("rational_polynomial", (
                                      2.8050684928894043, 0.7706795334815979, -0.000120536, -2.0345e-05,
                                      0.01219945028424263, 3.1599576473236084, 1.589902639389038,
                                      0.10351193696260452)),
                                  "mono_left": ("rational_polynomial", (
                                      0.31908977031707764, -0.04265667125582695, 0.000121868, 6.615e-05,
                                      -0.001490763621404767, 0.6519906520843506, -0.0185304693877697,
                                      -0.009558772668242455)),
                                  "mono_right": ("rational_polynomial", (
                                      7.652671813964844, 2.6182069778442383, 1.8047e-05, 7.6019e-05,
                                      0.05332671478390694, 8.02845287322998, 5.012196063995361,
                                      0.39285749197006226))},
                      stream_offsets_m={"mono_right": (0.0002542755126580528, -0.07524099355566531,
                                                       0.0004318634125514962),
                                        "rgb": (0.0004073064796734663, -0.03765055989466586, -0.000130909748825339)},
                      stream_rotations_xyzw={
                          "depth": (0.5021788678878597, -0.4976191082071747, 0.5006850616628487, -0.499505832620234),
                          "mono_right": (-0.4991427636162324, 0.5004618262050996, -0.5004456956959954,
                                         0.4999485650548041),
                          "rgb": (0.5022736427256218, -0.5015980737137385, 0.5019821939719118, -0.49409962275329394)},
                      depth_focal_px=283.604271,
                      link_from_camera_xyzw=(0.5, 0.5, -0.5, 0.5),  # camera x, y, z along the link's -z, x, -y
                      # MODELED until the unit is measured (#40): from Luxonis' 7.5 ms of a 400P mono stream over USB 3
                      # (its frame stamp to the host's receipt, docs "Optimizing FPS & Latency") to that plus the
                      # stereo node's time (about 15 ms with rectification, the same page's trace), for depth. No
                      # frame loss measured: none.
                      latency_ns=(7_500_000, 25_000_000)),
    )


def g1() -> Rig:
    return Rig(
        # LowState at 500 Hz, each sample delivered as it is taken (modeled; the delivery is unmeasured).
        imu=UnitreeG1Imu("imu_link", sample_period_ns=2_000_000),
        mid360=LivoxMid360("mid360_link"),
    )


def g1_cameras(left_colour: bool | None = None) -> Rig:
    """The camera the lab G1 carries, at the description's camera link, until its rig declares it: the ZED Mini, and its
    IMU (a placeholder at the same frame). Its left eye is in colour with ``left_colour`` (None: as the environment's
    ETHRC_CAMERA_ZED_LEFT_COLOR says, the unit env's switch)."""
    zed_model = ZedMiniLeftColour if (zed_left_colour() if left_colour is None else left_colour) else ZedMini
    return Rig(
        # The helmet mount: the left eye's optical centre (the G1 URDF's camera0_camera). HD720 at 30 Hz as Controls'
        # zed backend opens it, with the factory calibration of the lab's unit (SN19945568, the serial the G1's
        # camera reports, 2026-11-16; calibration/zed-mini_SN19945568.conf): fisheye (equidistant) lenses, the right
        # eye's place and orientation from [STEREO] (Baseline 62.8272 mm, TY -0.181381 mm, TZ 0.233734 mm; the
        # rotation vector RX -0.00267053, CV 0.00645504, RZ 0.000385081 rad, 0.40 deg), placed as
        # zed_backend.parse_calibration places them.
        zed=zed_model(
            "camera0_camera", width=1280, height=720, frame_period_ns=33_333_333,
            intrinsics={"left": (771.4, 771.14, 629.115, 353.0685), "right": (772.01, 771.55, 641.75, 346.6085)},
            distortion={"left": ("equidistant", (-0.0358597, 0.0185157, -0.00496448, 0.00194007)),
                        "right": ("equidistant", (-0.0368591, 0.0234426, -0.0128113, 0.00625172))},
            stream_offsets_m={"right": (0.000233734, -0.0628272, 0.000181381)},
            stream_rotations_xyzw={"right": (-0.49895454515661564, 0.5023745986814694, -0.5008467962973987,
                                             0.49781182298717985)},
            # MODELED: Stereolabs gives its USB 3 cameras 3 to 4 frames from capture to display ("What is the latency
            # of the ZED camera"); less the display, 2 to 3 frames at 30 Hz to the host. No frame loss measured: none.
            latency_ns=(66_666_667, 100_000_000),
        ),
        # MODELED GUESS: the ZED's IMU at the left eye's optical centre, in the camera frame's axes. The real one sits
        # a few cm away (camera_imu_transform, per unit); 800 Hz is the datasheet's.
        zed_imu=ZedMiniImu("camera0_camera", sample_period_ns=1_250_000),
    )


def g1_cameras_d435() -> Rig:
    """:func:`g1_cameras` and the G1's head D435, which the lab unit's camera service does not find."""
    return g1_cameras().extended(Rig(
        # Unitree's d435_joint on the torso. 640 x 480 at 30 Hz as Controls' realsense adapter opens it. No unit's
        # calibration: centred pinholes with the datasheet's fields of view, colour 69 deg across
        # (fx = 320 / tan(34.5 deg)), the infrared imagers and depth 87 x 58 deg (fx = 320 / tan(43.5 deg),
        # fy = 240 / tan(29 deg)).
        d435=RealSenseD435i(
            "d435_link", width=640, height=480, frame_period_ns=33_333_333,
            intrinsics={"rgb": (465.6029, 465.6029, 320.0, 240.0),
                        "mono_left": (337.2096, 432.9715, 320.0, 240.0),
                        "mono_right": (337.2096, 432.9715, 320.0, 240.0),
                        "depth": (337.2096, 432.9715, 320.0, 240.0)},
            # MODELED GUESS: Intel publishes no latency; from a frame period to the 60 to 70 ms an Intel community
            # reply gives for the depth stream. No frame loss measured: none.
            latency_ns=(33_333_333, 70_000_000),
        ),
    ))


RIGS = {"ethrc_v1": ethrc_v1, "g1_29dof_rev_1_0": g1, "g1_29dof_with_hand_rev_1_0": g1}
EXTRAS = {"g1-cameras": g1_cameras, "g1-cameras-d435": g1_cameras_d435}


def rig(robot: str) -> Rig:
    """The robot's sensors; none for a robot without a rig here."""
    make = RIGS.get(robot)
    return make() if make else Rig()


def load(robot: str, desc, extra: str | None = None) -> Rig:
    """The robot's rig with the extra rig named ``extra`` added, every frame checked against the description."""
    r = rig(robot)
    if extra:
        if extra not in EXTRAS:
            raise ValueError(f"unknown extra rig {extra!r}; known: {sorted(EXTRAS)}")
        r = r.extended(EXTRAS[extra]())
    r.check_frames(desc)
    return r


def imu(desc) -> Imu:
    """The robot's IMU, its rig checked against the description."""
    return load(desc.robot, desc).imu


__all__ = ["EXTRAS", "RIGS", "ZED_LEFT_COLOR_ENV", "imu", "load", "rig", "zed_left_colour"]
