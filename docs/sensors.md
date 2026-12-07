# Sensors

The plant reports three kinds of signal: [drive feedback](glossary.md#feedback) per drive, in the physical drive-output frame; raw IMU samples, as the robot's host receives them; and [truth](glossary.md#truth), which covers joint state, base pose and twist, contacts, and in the runtime the sole plates.

Drive feedback and IMU samples are measured signals, the ones the real robot has. Truth exists only in simulation. A policy's inputs are built from measured signals only: `RobotPlant.measured()` in training and the feedback region in the runtime. Truth is for critics, rewards, terminations and tests. The plant has no sensor the robot lacks, and processing on top of the raw signals, such as orientation filtering (Madgwick) and the standing frame, belongs to the consumer, which on the robot is Controls.

## Sensor models and the rig

`src/humanoid_sim/sensors/models.py` has one class per sensor product. A kind's base class (`Imu`, `Camera`, `Lidar`) declares what a product of that kind is described by, with defaults that make an ideal sensor; a product subclasses it and sets its own figures as class attributes, each with its `source`. An instance is that product mounted on a robot: the URDF link it sits at and what the robot sets around it. Instantiating a product gives its whole behaviour.

| Class | Kind | Product | On |
|---|---|---|---|
| `Mti610` | `imu` | Xsens (Movella) MTi-610 | V1 |
| `UnitreeG1Imu` | `imu` | Unitree G1 body IMU (figures unmeasured: an ideal sensor) | G1 |
| `OakDW` | `camera` | Luxonis OAK-D-W | V1 |
| `RealSenseD435i` | `camera` | Intel RealSense D435i | the `g1-cameras-d435` extra rig (a stock G1's; the lab unit has none) |
| `ZedMini` | `camera` | Stereolabs ZED Mini | the `g1-cameras` extra rig |
| `ZedMiniImu` | `imu` | The ZED Mini's built-in IMU (**a modeled guess**: rate from the datasheet, noise and mount not published) | the `g1-cameras` extra rig, as `zed_imu` |
| `LivoxMid360` | `lidar` | Livox Mid-360 | G1 |

A camera class lists its streams as Controls' backend for the product publishes them, and may give each stream's kind (`stream_kinds`: `color`, `mono` or `depth`), its nominal optical centre in the camera frame (`nominal_offsets_m`) and the depth range (`depth_range_m`).

What an instance takes depends on the kind. An `Imu` takes its configured `sample_period_ns` and its delivery to the host (`burst_period_ns`, `in_burst_spacing_ns`; by default every sample as it is taken). A `Camera` takes its resolution, `frame_period_ns` and the unit's calibration per stream: its pinhole `intrinsics` `(fx, fy, cx, cy)` (OpenCV's convention), and where the unit's calibration gives them its lens `distortion` (`(model, coefficients)`, model `plumb_bob`, `rational_polynomial` or `equidistant`, coefficients in camera_info's order) its optical centre (`stream_offsets_m`, in place of the nominal one) and its optical frame's orientation (`stream_rotations_xyzw`, a unit quaternion in the camera frame, in place of the nominal x right, y down, z forward). A camera whose rig frame is a link with other axes than the camera frame's (x forward, y left, z up) also takes `link_from_camera_xyzw`, the camera frame's orientation in that link (a unit quaternion; its origin is the link's), and the sensors render it turned that way. A `Camera` also takes its frames' delivery to the robot's stack: `latency_ns` `(low, high)`, from a frame's exposure to its arrival, and `drop_probability`, the chance that a frame is lost (none by default; applied with the `latency` and `drops` camera effects, [rtx-sensors.md](rtx-sensors.md#frame-latency-and-drops)). A `Lidar` takes only its frame. Figures are checked when a class is defined, an instance's values when it is made.

A `Rig` names a robot's instances. Each robot's rig is in `src/humanoid_sim/sensors/rigs.py`, as on the robot; `rigs.EXTRAS` holds rigs that add sensors a robot's rig does not declare, by name (`g1-cameras`: the ZED Mini the lab G1 carries; `g1-cameras-d435` adds a stock G1's head D435i). The cameras' factory calibrations, read off each unit and named by serial, are in [`calibration/`](../calibration/README.md). The runtime names the rig's IMU in its descriptor (`imu`: model, product, frame and delivery; [runtime.md](runtime.md#descriptor)), so a client such as Controls' `xsens_sim` can check which device its samples come from.

```python
def ethrc_v1() -> Rig:
    return Rig(
        imu=Mti610("imu_link", sample_period_ns=2_500_000),  # 400 Hz over CAN, each sample as it is sent
        camera0=OakDW("camera0_camera", width=640, height=400, frame_period_ns=33_333_333, intrinsics={...}),
    )
```

The plant simulates the instance named `imu`, which must sit at the child of the URDF's `imu_joint` (the mount the physics uses); a robot without a rig has no IMU. Cameras and lidars are simulated only by the RTX sensors in the Isaac Sim image ([rtx-sensors.md](rtx-sensors.md)): every lidar, and a camera whose class places and names the kind of every stream and whose instance calibrates every stream (`Camera.rtx_ready`). `Rig.unsimulated()` names what the plant does not simulate, `Rig.unsimulated(rtx=True)` what nothing does. `rigs.load(robot, desc, extra)` builds a robot's rig with an extra rig added and checks every frame against the description; `rigs.imu(desc)` returns its IMU, whose `delivery_cfg()` is what `ImuDelivery` runs:

```python
from humanoid_sim.model.description import Description
from humanoid_sim.sensors import rigs

desc = Description.load("g1_29dof_with_hand_rev_1_0")
rigs.imu(desc)                                  # UnitreeG1Imu(frame='imu_link')
rig = rigs.load(desc.robot, desc, "g1-cameras")
rig.unsimulated()                               # ['mid360', 'zed', 'd435']
rig.unsimulated(rtx=True)                       # []: the RTX sensors simulate them all
```

The V1's OAK-D-W places its streams as Controls' depthai backend does (the left mono at the camera frame's origin, depth aligned to it, the right mono a baseline away), each where the unit's calibration puts it. The camera frame sits at the left mono's link, `camera2_link`, turned in it: the V1's camera links are not camera frames, and its USD and URDF point them differently (`sensors/rigs.py`). That mount is modeled until the description has the camera's own frame.

Frames and units are as in [drives.md](drives.md#frames): drive quantities in rad, rad/s and Nm at the drive output (crank angle for the ankle cranks), joint quantities in URDF joint coordinates, all times in integer nanoseconds on the plant clock.

## Drive feedback

`DriveFeedback` in `src/humanoid_sim/devices/feedback.py` is the physical feedback of every drive, `[E, D]`. It is what Controls' fake bank accepts (`fake_bank_feedback`).

| Field | Unit | Meaning |
|---|---|---|
| `position_rad` | rad | Drive-output position after the step (crank angle for the cranks) |
| `velocity_rad_s` | rad/s | Drive-output velocity after the step |
| `applied_torque_nm` | Nm | Torque the drive applied during the step, after the envelope and cap, time-weighted |
| `demanded_torque_nm` | Nm | Control-law output during the step, before any clip, time-weighted |

`PlantCore.feedback(q, qd)` builds it from the joint state after a solver step: position and velocity through the drive map, torques from the step just taken (`PlantCore.last`). Physical feedback has no encoder offset and no quantization.

### Reporting in training

A real drive does not report its physical state exactly. It reports whole encoder counts, a velocity measured over its controller sample, and a torque in whole mNm. In the runtime, Controls' `Epos4Slave` (its simulated EPOS4 drive) turns the plant's feedback into the drive's process data. The runtime runs `DriveReporting` too, without the position's one-count jitter: whole counts, whole motor-encoder increments per sample and whole mNm are what `Epos4Slave` rounds to, so a second rounding leaves them as they are, and the torque noise below is what the fake drive lacks (it is added here once, [runtime.md](runtime.md#drive-feedback-as-the-master-reads-it)). Training has no Controls in the loop, so `DriveReporting` in `src/humanoid_sim/devices/reporting.py` mirrors `Epos4Slave` at Controls 3fa2c567a (`setFeedback`, `reportedPosition`, `reportedMotorEncoderVelocityMilliRpm`, `torqueEstimate_mNm`):

- Position: whole encoder counts of the drive's reading (the truth plus its `encoder_offset`), `round(position · cpr / 2π)`, plus a jitter of -1, 0 or +1 count drawn uniformly on every read, converted back with `counts · 2π / cpr`. `cpr` is the output encoder's counts per revolution.
- Velocity: the joint velocity the drive computes from its motor encoder, EPOS4 0x34CA. Joint Host reads it since Controls e81f4ec15, and a policy bundle without a `joint_velocity` declaration observes it; 0x606C, whole output-encoder counts per sample, is no longer mapped. The model is whole motor-encoder increments per controller sample through the gear, `round(velocity · n / 2π · T)` with `T = 1 / controller_rate_hz`, converted back to rad/s and rounded to whole milli-rpm, the object's unit. `n = 4 · pulses · numerator / denominator` is the motor encoder's increments per joint revolution: a quadrature encoder of `pulses` lines behind a gear of `numerator / denominator`. A profile gives them per family in `devices.encoders.<family>` as `motor_encoder_pulses` (0x3010:01) and `gear_reduction: [numerator, denominator]` (0x3003), both or neither. Where it gives neither, as the V1's does for every family, they are the fake drive's HEJ90 figures, 20480 pulses behind 4761/169, which Controls' fake bank also uses for every family. The velocity is the drive side's: with a give or a crank spring the reported position is the link's, but the velocity stays the motor's, as 0x34CA is.
- Applied torque: rounded to whole mNm. The demanded torque passes through unchanged.

On top of that, `DriveReporting` adds one error that Controls' fake drive does not have, measured on the robot (the V1 excitation captures exc-53f09771 and exc-5fd2bcca, 2026-10-28, in windows where a drive stayed within 2 counts for 0.5 s). It is a per-family sigma in the profile's `devices.feedback_noise`, and `for_drives(..., noise=False)` or `TrainPlantCfg.feedback_noise=False` turns it off:

- Torque noise: white Gaussian noise of `torque_nm` (0.46 Nm on the HEJ90, 0.11 on the HEJ70, 0.05 on the HEJ50) on the applied torque before the rounding. It is the standard deviation of the torque reading of a drive at rest. In motion the reading varies much more, which is the drive's current, and is not modeled.

The velocity has no noise beyond its quantization. The same captures show 0x606C at rest a count off zero in 31 to 33 % of its samples, but that dither was the 0x606C reading's, and 0x34CA's noise has not been measured, so none is added. The position jitter stays as it is. At rest the sim's reading differs from the window's median count in 67 % of the samples and the robot's in 25 to 30 %, which is 1 count at most either way.

Rounding is half away from zero, as C's `lround` does. The resulting resolution (controller rate 2500 Hz for every family, so `T` = 400 µs):

| Family | Encoder (counts/rev) | Position step | Motor increments/rev | Velocity step |
|---|---|---|---|---|
| HEJ90-48-140 | 4096 | 1.534 mrad | 2,307,817 | 6.81 mrad/s |
| HEJ70-48-50 | 16384 | 0.383 mrad | 2,307,817 (the fake drive's) | 6.81 mrad/s |
| HEJ50-48-30 (arms and ankle cranks) | 16384 | 0.383 mrad | 2,307,817 (the fake drive's) | 6.81 mrad/s |

A joint moving slower than half a step, 3.4 mrad/s, reports 0. The old 0x606C reading's step was 3.835 rad/s on a HEJ90 and 0.959 rad/s on a HEJ70 or HEJ50.

```python
import torch
from humanoid_sim.devices.feedback import DriveFeedback
from humanoid_sim.devices.reporting import DriveReporting
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description

desc = Description.load("ethrc_v1")
drives = list(desc.drives)
reporting = DriveReporting.for_drives(desc, drives, load_profile("ethrc_v1"), jitter=False, noise=False)
fb = DriveFeedback(*(torch.zeros(1, len(drives)) for _ in range(4)))
knee = drives.index("maxonHEJ90L4")
fb.position_rad[0, knee], fb.velocity_rad_s[0, knee], fb.applied_torque_nm[0, knee] = 2.3074, 1.0, 12.3456
out = reporting.report(fb)
# knee: 2.30711 rad (1504 counts), 1.00049 rad/s (147 increments per sample, 9554 milli-rpm), 12.346 Nm
```

### Measured feedback in training

`RobotPlant.measured()` in `src/humanoid_sim/train/plant.py` returns a `Measured`:

| Field | Shape | Meaning |
|---|---|---|
| `drive` | `DriveFeedback [E, D]` | Feedback as the master holds it now: offset included, quantized with its noise when `TrainPlantCfg.reporting` is true (the default), and the drive's last sample (below) |
| `history` | `DriveFeedback [E, H, D]` | One entry per physics step, newest first, reported the same way. H is `TrainPlantCfg.feedback_history` (16) |
| `history_ns` | `[E, H]` | Plant time of each history entry; -1 for none yet |
| `imu` | `ImuSamples` or None | The raw IMU samples received so far (below) |

A history entry is taken at the start of each physics step: the state at that time and the torques of the step that just ended. `history[:, 0]` is therefore one physics period older than `drive`. Each entry is reported once, when it is taken. `drive` is reported on every `measured()` call, so two calls in the same step give different jitter (and noise). With `reporting=False` the feedback is unquantized but still includes the encoder offset.

#### Feedback age

The master does not see the drives' state at every step. The robot's drives deliver their process data (PDO feedback) at whole bus cycles (1.5 ms when measured, the profile's `devices.feedback_sampling.cycle_ns`; the bus has run at 2 ms since), but only every 3.4 cycles on average: 35,814 spacings in the same captures have a mean of 5.08 ms and 3.0 to 7.5 ms from p5 to p95, and all 22 drives of a frame arrive together. `FeedbackSampler` (`src/humanoid_sim/devices/sampling.py`) holds the reported feedback between such samples: a sample is taken when its time comes (at the first physics step that starts at or after it), and the next one `k` bus cycles after the nominal time of this one, `k` drawn from the profile's `devices.feedback_sampling` (probabilities of 1 to 10 cycles). One draw per env, shared by its drives. Each held value repeats exactly, noise included, until the next sample. The spacing of the measured samples has a lag-1 autocorrelation of -0.40; the draws are independent. `TrainPlantCfg.feedback_sampling=False` reports the present state at every step. The publish delay past a sample, 2.24 ms median (`t_publish - t_source` of the same captures; 1.58 to 2.94 ms from p5 to p95), is the profile's `devices.feedback_sampling.publish_delay_ns`: a sample is visible that long after it was taken, at the first physics step at or after that time (its median; the spread is not modeled), and the first sample after a reset is visible at once. So a reading is on average 5.3 ms old at 1 ms steps (the held sample's 2.8 ms and the delay's 2.2 ms, rounded by the step grid); the policy's 8.4 ms on the robot includes Controls' own cycle. A physics period longer than a bus cycle takes at most one sample per step. The runtime holds its feedback the same way.

```python
plant = env.action_manager.get_term("drives").plant
m = plant.measured()
q = m.drive.position_rad          # [E, 22] rad, whole encoder counts, offset included
v = m.drive.velocity_rad_s        # [E, 22] rad/s, whole motor-encoder increments per 400 us sample
tau = m.drive.applied_torque_nm   # [E, 22] Nm, whole mNm
gyro = m.imu.gyro[:, 0]           # [E, 3] rad/s, newest delivered sample
```

## IMU

### The ZED Mini's IMU

Stereolabs publishes only the ZED Mini's rate (800 Hz) for its gyroscope and accelerometer; the chip, noise and bias figures and the mount are "Not published", and `camera_imu_transform` (IMU to left camera) is read per unit from the ZED SDK. `ZedMiniImu`'s noise is measured on one unit and its mount is a guess:

| Figure | Value | Basis |
|---|---|---|
| Gyro noise density | 1.0e-4 rad/s/√Hz | measured: Allan deviation at 1 s, the three axes 0.95 to 1.09e-4 |
| Accel noise density | 1.4e-3 m/s²/√Hz | measured: the axes 1.2 to 1.5e-3 |
| Gyro bias instability | 3.0e-5 rad/s | measured, unresolved: the Allan minimum sits at the longest averaging time with quiet data (100 s), so a lower bound |
| Accel bias instability | 9.4e-4 m/s² | measured, unresolved; the y axis is 3 to 4 times the others |
| Gyro turn-on bias | 7.2e-3 rad/s | modeled from that unit's gyro axis means |
| Accel turn-on bias, bias correlation time | 0, 100 s | not separable from gravity and the uncalibrated scale; modeled |
| Mount | the camera frame `camera0_camera`, its axes, no offset | guess |

The capture is 55 minutes of the camera lying still on a desk (with a person typing and standing up nearby; the disturbed seconds are masked, and Allan deviation is taken only over windows that lie wholly in quiet data), logged raw with zed-open-capture. Its accelerometer is uncalibrated (about 4 % high) and its axes are the sensor's, not the camera frame's, so the mount is the weakest figure; replace it with the unit's `camera_imu_transform`. The bias is a first-order Gauss-Markov process (its stationary sigma is the bias instability), not a random walk. `SimCore(..., imu=True, extra_rig="g1-cameras")` simulates the IMU: `SimCore.extra_imus["zed_imu"]` is an `ImuDelivery` like `SimCore.imu`, stepped with it, inside the CUDA graphs too (training's `RobotPlant` has only the body IMU). The 800 Hz samples are linear interpolations between physics-step boundaries with fresh noise per sample (see below), so a 4 ms physics step carries no motion detail above 250 Hz.

### Body IMU

The plant simulates the rig's `imu`: on the V1 an MTi-610, on the G1 its body IMU. `ImuDelivery` in `src/humanoid_sim/sensors/imu.py` turns the ideal readings of Isaac Lab's IMU sensor into raw samples as the robot's host receives them.

### Mount and ideal input

The sensor sits at the URDF's `imu_joint` (`Description.imu_mount`, `imu_sensor_cfg` in `src/humanoid_sim/physics/isaaclab.py`): its parent link and the joint's origin. Its frame is the chip frame given by that joint; on the V1 it is measured about 1.1° off the description's, which the sim does not apply (see [The V1's MTi-610 at rest](#the-v1s-mti-610-at-rest)). Isaac Lab's IMU sensor provides, at each step boundary, the angular velocity (rad/s) and the specific force (m/s²) in the sensor frame. Specific force is what an accelerometer measures: at rest it reads gravity's reaction, 9.81 m/s² pointing up.

The plant advances the IMU at the start of every physics step, to that step's start time (`SimCore.step`, `RobotPlant.pre_physics`). What a consumer reads after a step therefore holds the samples measured and delivered up to the start of that step; a sample or burst that falls inside the step shows up one step later.

### Sampling and errors

The sensor takes a sample every `sample_period_ns` (on the V1 2.5 ms, 400 Hz) on its own clock, with a random phase per env drawn at reset. Each sample's value is linearly interpolated between the two step-boundary readings around it.

Each sample and axis gets Gaussian white noise with `σ = density · √(sample rate)`. The densities are the model's; for the MTi-610 its leaflet's (as Controls' `ethrc_ssot/imu_sensors.py` carries them):

| Channel | Density | σ per sample |
|---|---|---|
| Gyro | 1.2217e-4 rad/s/√Hz (0.007 °/s/√Hz) | 2.44e-3 rad/s |
| Accelerometer | 5.884e-4 m/s²/√Hz (60 µg/√Hz) | 0.0118 m/s² |

The V1's MTi at rest bears out both the formula and the figures (`/imu/data_raw` on the idle robot, 2026-11-02, 124 s at 400 Hz, chip axes): the gyro's spectrum is flat to 200 Hz, its Allan deviation at 0.1 s gives densities of 1.06, 1.06 and 0.91e-4 rad/s/√Hz, and its per-sample σ less the CAN quantization is 1.99, 1.95 and 1.58e-3 rad/s, 0.87 to 0.94 of density · √(sample rate) (density · √(rate / 2), the Nyquist band alone, would give 0.71). The accelerometer's densities are 5.8, 5.3 and 4.4e-4 m/s²/√Hz. With the drives energized the robot reads 2.1 to 2.9e-3 rad/s per sample in `base_link`, so the leaflet's figure sits between the two.

The model also gives the sensor a bias, per axis and env:

- Turn-on bias (`turn_on`): drawn at every reset from a normal distribution with the model's 1σ (`gyro_turn_on_bias_rad_s`, `accel_turn_on_bias_m_s2`), constant until the next reset. The runtime draws it once per power-on, at a session's start (`ImuDelivery.reset(..., redraw_bias=False)` for a RESET), as the sensor keeps it until its power is cycled. The MTi-610's figures, 1.8e-3 rad/s and 0.02 m/s², are modeled from the V1's unit ([below](#the-v1s-mti-610-at-rest)); the 2026-10-28 excitation captures (`exc-53f09771`, `exc-5fd2bcca`) read gyro run means of 0.0 to 0.1, 2.1 to 2.2 and 1.3 to 1.7e-3 rad/s in `base_link`, the same size, and 0.09 to 0.12 rad of yaw over their first 60 s against 0.11 rad RMS for the model. A RESET command in the runtime keeps it and the drift.
- In-run drift (`drift`): a first-order Gauss-Markov process advanced every sample, whose stationary σ is the model's bias instability (`gyro_bias_instability_rad_s`, `accel_bias_instability_m_s2`: for the MTi-610 8 °/h and 15 µg) and whose correlation time is `bias_correlation_time_ns` (for the MTi-610 200 s, modeled from the V1's unit). A reset draws it from its stationary distribution.

On top of the model, each env has a gyro bias `gyro_bias` (rad/s), an accelerometer bias `accel_bias` (m/s²) and a `misalignment` (a rotation vector in rad: the sensor's rotation in its mount). A sample is `R(misalignment) · ideal + bias + turn_on + drift + noise`. In training the three come from the `imu_gyro_bias`, `imu_accel_bias` and `imu_misalignment` [randomization](training.md#randomization) parameters and stay constant through an episode; a task adds them to widen what the model gives. `misalignment` starts at the profile's mount rotation `devices.imu_mount` (`misalignment_deg`, a rotation vector in chip axes) if it has one, else at zero, in training and in the runtime, and a randomization `add` widens it around that. The V1 profile has none ([below](#the-v1s-mti-610-at-rest)). The gyro and accelerometer biases are zero in the runtime unless an `imu_bias` or `imu_spike` fault is injected (see [drives.md](drives.md#physical-faults)).

Each of the three is a vector over the sensor axes `x`, `y` and `z`. A spec draws every axis unless its `select` key, a regular expression over the axis names, picks some. The dict form takes `select` as `ParamSpec` does:

```python
from humanoid_sim.train.plant import TrainPlantCfg

cfg = TrainPlantCfg(randomization=[
    {"param": "imu_gyro_bias", "dist": "normal", "range": [0.0, 0.0015], "op": "add"},                  # x, y and z
    {"param": "imu_gyro_bias", "select": "z", "dist": "uniform", "range": [-0.01, 0.01], "op": "add"},  # z only
])
```

Each selected axis gets its own draw; `"per_target": False` shares one draw across them.

### The V1's MTi-610 at rest

The MTi-610's turn-on biases and correlation time come from the V1's unit at rest, measured on 2026-11-05. The robot rested at its lower torso on the gantry's bars, rope slack, drives off. Four runs logged the raw chip-axis samples at 400 Hz: 10, 10, 10 and 45 minutes, with the robot's power cycled before the third and the fourth. The MTi's SampleTime starts again from 0 at power-on, which showed each cycle reached the MTi; a cycle before the second run was not checked. The first two runs are `/imu/data_raw` bags. The last two are `candump` of `orin_can0` on the host, decoded as Controls' `ethrc_mti_can` decodes them (SampleTime `0x005`, RateOfTurn `0x032`, Acceleration `0x034`); they lost no sample. The captures are not in this repo.

| Run | Gyro mean x, y, z (1e-3 rad/s) | Accelerometer mean x, y, z (m/s²) |
|---|---|---|
| 1 | 3.40, 0.42, 2.43 | −9.7821, −0.0177, 0.3312 |
| 2 | 3.15, 0.35, 2.50 | −9.7819, −0.0177, 0.3313 |
| 3 | 3.19, 0.43, 2.44 | −9.7821, −0.0176, 0.3317 |
| 4 | 3.34, 0.52, 2.44 | −9.7818, −0.0174, 0.3341 |

- Gyro turn-on bias: one day's power-ons moved the means by 0.3e-3 rad/s at most, but the days differ by up to 2.3e-3 (2026-11-02: 1.0, 0.3 and 2.1e-3 rad/s). The model's 1σ, 1.8e-3 rad/s, is the RMS of the axes' means over 2026-10-06, 2026-11-02 and 2026-11-05.
- Accelerometer turn-on bias: the means moved by 3e-3 m/s² at most across the power-ons, partly the robot settling on the bars. Their norm is 9.7875 to 9.7877 m/s² every time, 0.02 m/s² below local gravity (about 9.807 m/s²). That is a bias or a scale error; gravity alone does not tell which. The model's 1σ is that size, 0.02 m/s².
- Noise and bias instability (overlapping Allan deviation of the 45-minute run): the gyro reads 0.90 to 1.10e-4 rad/s/√Hz and 3.4 to 4.3e-5 rad/s; the accelerometer 4.6 to 5.6e-4 m/s²/√Hz and 0.5 to 1.5e-4 m/s². That bears out the leaflet's figures (1.22e-4, 3.88e-5, 5.88e-4 and 1.47e-4), which the model keeps.
- Correlation time: a fit of white noise plus a first-order Gauss-Markov process to each axis' Allan variance gives 103 s (gyro x), 285 s (gyro y) and 194 s (accelerometer y and z). Gyro z and accelerometer x are longer than the run resolves. The model takes 200 s.
- Mount: the URDF's `imu_joint` puts the chip's −x up when `base_link` is level, so it should read (−9.81, 0, 0) m/s². The means put the torso 1.94° pitched forward and 0.10° low on the right. A phone on the top of the shoulders, read once each way round so its own offset cancels, puts the torso 0.94° forward and 0.57° low on the right. If the shoulder top is level in `base_link`, the chip sits about 1.0° in pitch and 0.5° in roll (1.1°) off the URDF's mount. Gravity alone does not show yaw. This is unconfirmed: the shoulder face is not checked against the CAD, and the phone was read off its plot. The description keeps its mount until Controls' IMU mount calibration measures it. As a mount rotation the tilt is about [0, 1.0, -0.5]° in chip axes (about the chip's y for the pitch, about its z for the roll). The V1 profile does not apply it: humanoid-learning's training plant carries the IMU pitch from a static fit (2.8°), and a profile tilt would add to it.
- Latency against the drives (2026-11-07, the robot hanging from the gantry's cables, drives powered and disarmed): 31 sharp taps on the pelvis, `/imu/data_raw` and `/ethrc/drive_feedback` recorded together. The IMU sees each tap first, by its CAN receipt stamp. The drives' motor encoders (`motor_position_rad`, by `source_stamp_ns`) start moving 5 to 7 ms later on average (± 0.4 ms over the taps, depending on how the encoders' onset is extrapolated between their samples, 4.5 ms apart). On every tap they still read still at least 0.8 ms after the IMU's onset. So the MTi's delay before the host's stamp is shorter than the drive feedback's, by 5 to 7 ms less the time the limbs take to start moving against the pelvis. The test does not give that delay alone, because the drive chain's own delay is unknown. The profile's `devices.imu_path` starts at that stamp.

### Delivery

The plant delivers samples as the rig says. Both robots' rigs deliver every sample as it is taken: the V1's MTi-610 sends each one over CAN (measured on the V1: 400 samples/s, 2.47 ms apart at the median, none missed), the G1's LowState carries each one (modeled). A sensor whose host reads it in [bursts](glossary.md#imu-burst) is described by the burst parameters:

- Measured samples wait in a pending buffer of 16 samples (`ImuDeliveryCfg.pending`); if it fills, the oldest pending sample is dropped.
- A burst arrives every `burst_period_ns`, drawn uniformly from its range for each burst, starting from a random phase per env. It delivers every pending sample measured by the burst time.
- Delivered samples get host-receipt stamps: the oldest sample of a burst is stamped at the burst time and each newer one `in_burst_spacing_ns` later.

A consumer that reads "the latest sample" then sees it up to one burst period late.

In training, a sample is also held for the plant's IMU latency (`ImuDelivery.latency_ns`, per env) before a burst can deliver it: the host's path from the sensor to the consumer, which the burst model leaves out. Its nominal is the profile's `devices.imu_path.sample_to_host_ns` and the `imu_latency` randomization parameter draws it ([training.md](training.md#parameters)). The runtime leaves it at 0, as Controls' own IMU chain runs on top of what it publishes. The V1's earlier serial path did this (bursts every 13.9 to 17.6 ms, 13 µs apart, on the `exc-*` captures), and replays of those captures still read it.

In training, each sample is also written as the host decodes it from the sensor's output fields (`ImuDelivery.lsb`, from the rig instance's `output_lsb`): rounded to whole counts and saturated at a signed 16-bit count. The V1's MTi-610 sends RateOfTurn in counts of 2^-9 rad/s and Acceleration in counts of 2^-8 m/s² over CAN (MT1604P 6.4.2 and 6.4.4, as Controls' `ethrc_mti_can` decodes them), so a policy reads the gyro at rest in steps of 1.95e-3 rad/s, as on the robot. The runtime leaves it at 0: Controls encodes the samples into the MTi's CAN frames itself (`ethrc_fake_ethercat/mti_can.py`), and quantizing in both places would be redundant, as for the drives' reporting.

### Range and lost samples

Each sample is clipped per axis to the model's full scale (`gyro_range_rad_s`, `accel_range_m_s2`; 0 is unbounded, the default) after the errors are added and before the output field rounds it, so a bias or noise can push a reading over the limit as it would on the part. The V1's MTi-610 clips at ±2000 deg/s and ±10 g (MTi 600-series datasheet MT1603P 2020.B). The G1's body IMU and the ZED Mini's are unbounded: Unitree publishes no ranges and the ZED's part is unconfirmed. The runtime clips too, since it runs the same `ImuDelivery`.

An instance can lose samples: `Mti610("imu_link", sample_period_ns=2_500_000, drop_probability=0.01)`. Each sample is lost with that probability (`ImuDelivery.drop_probability`, per env, starts at the instance's; the `imu_drop_probability` randomization parameter writes it, also on a cfg of 0; envs at 0 lose nothing and the default output is bit-identical to before). `drop_mode="omit"` (the default) never delivers a lost sample, leaving a gap in `seq` and `sample_ns`: Controls' `ethrc_mti_can` assembler sees the same on the wire as a skipped SampleTime and counts it as `missed`, and publishes nothing for it. `drop_mode="hold"` delivers the sample with the previous output's value, for a stale read; the first sample after a reset is never held. Losses use their own random stream, so the noise draws are the same with and without them. Both rigs default to none lost: the V1 measured none missed in 124 s at 400 Hz (2026-11-02), and the G1's rate of loss is unmeasured.

The output latency has no model knob: it is the profile's `devices.imu_path.sample_to_host_ns` (measured on the V1, 2.1 ms), applied per env in training and overridable by the `imu_latency` randomization parameter (see Delivery above).

### `ImuSamples`

The last H delivered samples per env, newest first. H is `ImuDeliveryCfg.history`: 16 by default, which is what training keeps, and 32 in the runtime, which builds its `SimCore` with `imu_history=abi.IMU_SAMPLES` so the feedback region's 32 slots can fill. Slots not yet filled have a `sample_ns` and `stamp_ns` of -1.

| Field | Shape | Unit | Meaning |
|---|---|---|---|
| `gyro` | `[E, H, 3]` | rad/s | Angular velocity, sensor frame |
| `specific_force` | `[E, H, 3]` | m/s² | Specific force, sensor frame |
| `sample_ns` | `[E, H]` | ns | Measurement time, plant clock |
| `stamp_ns` | `[E, H]` | ns | Host receipt time, plant clock |
| `seq` | `[E, H]` | count | Per-env sequence number of the sample (see below) |
| `count` | `[E]` | count | Samples delivered since the last reset |

The tensors are updated in place every step; clone what you keep. A reset (`ImuDelivery.reset`) empties the buffers, sets `count` to 0 and draws new sample and burst phases. What happens to `seq` depends on the front end:

- Training: every env reset restarts `seq`, so the first sample after it is number 1.
- Runtime: `RESET` and a new session call `ImuDelivery.reset(..., keep_seq=True)`, and `PRESCRIBE_POSE` does not reset the IMU at all, so sequence numbers keep rising for as long as the host runs. A client that remembers the last `seq` it saw and takes only newer samples (as Controls' `new_imu_samples` does) keeps receiving samples across a reset.

### Ideal or real IMU

`ImuDelivery.set_noise(enabled)` turns the model's errors (white noise, turn-on bias, drift) off (an ideal sensor) or back on, in place, so it also works inside a captured CUDA graph. The sample clock, interpolation, burst delivery and the randomized or injected bias stay as they are. The runtime exposes it as the `SET_FIDELITY` mailbox command; every session starts with `"real"`:

```python
from humanoid_sim.runtime.abi import plant_abi as abi

seg = abi.Segment.open("/run/hsim/plant", wait_s=5)
seq = seg.send(abi.CMD_SET_FIDELITY, {"imu": "ideal"})  # or "real"
print(seg.wait_ack(seq))  # (0, 'imu ideal')
```

## What the runtime publishes

Every physics period, paused or not, the runtime host writes the feedback region of the segment (`RuntimeHost._publish_feedback` in `src/humanoid_sim/runtime/host.py`; layout in `src/humanoid_sim/runtime/abi/plant_abi.py`):

| Field | Meaning |
|---|---|
| `drive[:num_drives]` | Physical `DriveFeedback` per drive (`position_rad`, `velocity_rad_s`, `applied_torque_nm`, `demanded_torque_nm`), with no offset or quantization |
| `imu[:imu_count]` | The latest delivered IMU samples, newest first (`seq`, `sample_ns`, `stamp_ns`, `gyro_rad_s`, `specific_force_m_s2`). The region has 32 slots and the runtime keeps 32 delivered samples, so `imu_count` reaches 32 about 0.1 s after a reset. `seq` keeps rising across resets. |
| `imu_total` | Samples delivered since the IMU was last reset (host start, `RESET` or a new session) |
| `sim_time_ns` | Plant time after the step |
| `written_mono_ns` | The host's `CLOCK_MONOTONIC` when the record was written |

IMU times are plant time. A plant time `t` maps to the host clock as `written_mono_ns - (sim_time_ns - t)`:

```python
from humanoid_sim.runtime.abi import plant_abi as abi

seg = abi.Segment.open("/run/hsim/plant", wait_s=5)
_, fb = seg.regions["feedback"].read()
n, k = int(fb["num_drives"]), int(fb["imu_count"])
position = fb["drive"]["position_rad"][:n]   # rad, physical drive-output frame
gyro = fb["imu"]["gyro_rad_s"][:k]           # rad/s, sensor frame, newest first
offset = int(fb["written_mono_ns"]) - int(fb["sim_time_ns"])
stamp_mono_ns = fb["imu"]["stamp_ns"][:k] + offset  # receipt stamps on CLOCK_MONOTONIC
```

The other feedback fields (lateness, pause) and the session protocol are in [runtime.md](runtime.md).

## Truth

### Training

`RobotPlant.truth()` returns a `Truth`:

| Field | Shape | Unit | Meaning |
|---|---|---|---|
| `joint_pos` | `[E, J]` | rad | Joint positions, URDF joint coordinates, description joint order |
| `joint_vel` | `[E, J]` | rad/s | Joint velocities |
| `root_pose_w` | `[E, 7]` | m, quaternion xyzw | Base pose in the world (the env's origin is not subtracted) |
| `root_lin_vel_w` | `[E, 3]` | m/s | Linear velocity of the base's centre of mass, world frame |
| `root_ang_vel_b` | `[E, 3]` | rad/s | Base angular velocity, base frame |
| `drive` | `DriveFeedback [E, D]` | | Physical drive feedback: no offset, no quantization |
| `contact_forces_w` | `[E, B, 3]` or None | N | Net contact force on each body, world frame (None without the contact sensor) |

The base frame is that of `base_link`. With the base upright its x axis is lateral (the left foot at -x), y points forward and z up; see [robot-model.md](robot-model.md#base-frame-and-forward-direction).

### Runtime truth region

The runtime host writes the truth region every `truth_every` steps (default 5, so every 20 ms; `serve --truth-every`) and after every mailbox command it applies (`ACK_OK`); its `sim_time_ns` says when (`RuntimeHost._publish_truth`). It is the oracle for tests; a controller must not read it.

| Field | Unit | Meaning |
|---|---|---|
| `base_position_m`, `base_quat_xyzw` | m, quaternion | Base pose, world |
| `base_lin_vel_m_s`, `base_ang_vel_rad_s` | m/s, rad/s | Base link twist, world frame |
| `com_m` | m | Whole-robot centre of mass, world |
| `joint_pos_rad[:num_joints]`, `joint_vel_rad_s[:num_joints]` | rad, rad/s | Joint state, URDF joint coordinates |
| `gantry_tension_n` | N | Gantry rope tension (0 without a gantry) |
| `mass_kg` | kg | Total robot mass |
| `sole[2]` | | The two sole plates, left then right |

The sole plates are the [sole boxes](glossary.md#sole-box), the box contact primitives fitted under each foot (on the body carrying each ankle_inversion joint; see [robot-model.md](robot-model.md#the-prepared-urdf)). Per plate:

| Field | Unit | Meaning |
|---|---|---|
| `position_m`, `quat_xyzw` | m, quaternion | Pose of the sole body's frame, world |
| `lowest_z_m` | m | Height of the plate's lowest corner |
| `normal_force_n` | N | Vertical component of the net contact force on the sole body |
| `plate_normal_w` | unit vector | The plate's z axis in the world, pointing up into the plate: (0, 0, 1) when it lies flat |
| `plate_face_height_span_m` | m | Height difference across the plate's bottom face (0 when it lies flat) |
| `face_xy_m` | m, `[4, 2]` | The plate's bottom-face corners, world x and y |

In the home pose under an upright base the plates lie flat. See [robot-model.md](robot-model.md#standing-on-the-ground).
