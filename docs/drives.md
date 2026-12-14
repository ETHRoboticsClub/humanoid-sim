# Drives

The plant's input is one [demand](glossary.md#demand) per EtherCAT drive, the same record Controls' fake EtherCAT bank hands to its plant. Its output is what each drive output physically does: position, velocity, the torque the drive applied and the torque its control law asked for. Everything above that line (the standing frame, ankle targets in joint space, slew and blend, trip rules, the policy contract) belongs to Controls. This page covers the path from a demand to the physics solver. What the plant reports back is in [sensors.md](sensors.md).

## The drives

The robot has 22 drives. Eighteen are 1:1 drives: the drive output turns one joint. The other four are the ankle cranks, two per ankle, which move the foot's pitch and roll together through rods.

| Family | Drives | Joints | Peak torque | No-load speed | Encoder |
|---|---|---|---|---|---|
| HEJ90-48-140 | `maxonHEJ90M1`, `M2`, `L1` to `L4`, `R1` to `R4` (10) | torso_lateral_bending, torso_axial_rotation, hip_flexion, hip_abduction, hip_internal_rotation, knee_flexion | 140 Nm | 10.4 rad/s | 4096 counts/rev |
| HEJ70-48-50 | `maxonHEJ70AL1`, `AR1`, `AL2`, `AR2` (4) | shoulder_flexion, shoulder_abduction | 50 Nm | 22 rad/s | 16384 counts/rev |
| HEJ50-48-30 | `maxonHEJ50AL3`, `AR3`, `AL4`, `AR4` (4) | shoulder_internal_rotation, elbow_flexion | 30 Nm | 21 rad/s | 16384 counts/rev |
| HEJ50-48-30 | `maxonHEJ50L_ANK1`, `L_ANK2`, `R_ANK1`, `R_ANK2` (4) | ankle_dorsiflexion and ankle_inversion, through the cranks | 30 Nm | 21 rad/s | 16384 counts/rev |

Drive facts (family, sign, gains, torque-speed curves, ankle geometry) come from `third_party/humanoid-urdf/ethrc_v1/actuators.yaml` through `Description` in `src/humanoid_sim/model/description.py`. Encoder resolution is in `profiles/ethrc_v1.yaml` under `devices.encoders`. Every `[E, D]` tensor (envs by drives) uses the description's drive order, the 18 1:1 drives in joint order and then the four cranks; `PlantCore.map.drive_names` lists it.

## One physics step

`PlantCore` in `src/humanoid_sim/core.py` sits between the demands and the solver. For each physics step `[t0, t0 + physics_period_ns)` it does the following:

1. Reads drive-frame state (`PlantCore.solver_map.drive_state`): signed joint coordinates for one-to-one drives and actual native shaft coordinates for USD ankles.
2. Runs the drive bank (`DriveBank.compute`) over every demand in force during the step, giving demanded and applied drive torque.
3. Applies drive torque to the driven coordinates, including native crank shafts, and adds external joint torque. The closed mechanism transfers crank torque to the passive ankle hinges; the analytical semantic-only map uses Jᵀ when no native shafts are present.
4. Turns the joint torque into a position target for the solver's constant PD ([target shaping](glossary.md#target-shaping)).
5. After the solver step, `PlantCore.feedback` returns drive-frame feedback.

The native V1 physics period is 1 ms (`physics.period_ns` in `profiles/ethrc_v1.yaml`). All times are integer nanoseconds on the plant clock.

## Frames

The public plant API separates semantic joint coordinates from drive coordinates. The native solver additionally contains crank and rod coordinates; callers do not append those to semantic observations or commands.

URDF joint coordinates are what the solver and the URDF use: one angle per joint, with the ankle as two hinges, ankle_dorsiflexion and ankle_inversion. URDF zero is the [calibration pose](glossary.md#calibration-pose). A joint's [standing offset](glossary.md#standing-offset) (`standing_offset_rad` in actuators.yaml) is its URDF angle in the robot's reference standing pose. Controls works in standing-relative angles, `q_URDF - standing_offset_rad`; none of the plant's interfaces use them. [robot-model.md](robot-model.md#joint-coordinates) covers joint travel and the base frame.

The physical [drive-output frame](glossary.md#drive-frame) is what a drive measures and what its demand is written in:

| Drive kind | Position | Velocity | Torque to the joints |
|---|---|---|---|
| 1:1 | `q_drive = sign · q_URDF` | `sign · q̇` | `τ_joint = sign · τ_drive` |
| Ankle crank | crank angle relative to the linkage neutral | `J q̇` | `τ_hinges = Jᵀ τ_cranks` |

`sign` is the joint's `sign` (±1) in actuators.yaml. Positions are in rad, velocities in rad/s, torques in Nm at the drive output. The crank's zero (linkage neutral) is the drive's calibration zero; the ankle hinges are then at `ankle_model.semantic_neutral_rad` (pitch -0.329 rad, roll 0), not at URDF zero. Some readings at the [home pose](glossary.md#home-pose), which is URDF zero:

| Drive | Joint(s) | sign | URDF angle at home (rad) | Drive reading (rad) |
|---|---|---|---|---|
| `maxonHEJ90L4` | knee_flexion_l | -1 | 0.0 | 0.0 |
| `maxonHEJ90R4` | knee_flexion_r | +1 | 0.0 | 0.0 |
| `maxonHEJ50L_ANK1` | ankle_dorsiflexion_l, ankle_inversion_l | crank | 0.0, 0.0 | -0.3317 |
| `maxonHEJ50L_ANK2` | ankle_dorsiflexion_l, ankle_inversion_l | crank | 0.0, 0.0 | 0.3310 |

To compute them (CPU, no physics backend needed):

```python
import torch
from humanoid_sim.core import PlantCore
from humanoid_sim.model.asset import load_profile
from humanoid_sim.model.description import Description
from humanoid_sim.model.poses import home_pose

desc = Description.load("ethrc_v1")
joints = list(desc.joints)
plant = PlantCore(desc, joints, num_envs=1)
home = home_pose(desc, load_profile("ethrc_v1"))
q = torch.tensor([[home[n] for n in joints]])  # [1, 22] rad, URDF
q_drive, v_drive, jacobians = plant.map.drive_state(q, torch.zeros_like(q))
print(dict(zip(plant.map.drive_names, q_drive[0].tolist())))
```

### Encoder offsets

In training a drive can read its position with an offset from the truth: `DriveBank.position_offset` (`[E, D]`, rad), drawn by the `encoder_offset` randomization parameter. The drive closes its loop on its own reading, `q + position_offset`, so it settles where the reading equals the target and the true position is off by the offset. `RobotPlant.measured()` includes the offset in the reported position; `RobotPlant.truth()` does not. The runtime host leaves the offset at zero, because Controls' fake bank carries its own encoder bias.

## The demand

`DriveDemand` in `src/humanoid_sim/devices/demand.py` tells each drive which control law to run and with what targets and gains, in SI units and with nothing vendor-specific in it. It is the record of Controls' `docs/sim-learning-api-plan.md` (§1.2). Every field is `[E, D]`.

| Field | dtype | Unit | Meaning |
|---|---|---|---|
| `law` | int8 | | `LAW_DISABLED` (0), `LAW_PD` (1) or `LAW_FREEZE` (2). |
| `target_position_rad` | float | rad | Position target, drive-output frame. PD only. |
| `target_velocity_rad_s` | float | rad/s | Velocity target. PD only. |
| `feedforward_torque_nm` | float | Nm | Feed-forward torque. PD only. |
| `stiffness_nm_per_rad` | float | Nm/rad | P gain. |
| `damping_nm_s_per_rad` | float | Nm·s/rad | D gain. |
| `torque_limit_nm` | float | Nm | Cap on the applied torque; `inf` for none. |

Laws:

| Law | What the drive does |
|---|---|
| Disabled | No torque. |
| PD | Tracks the position and velocity targets with the demand's gains plus the feed-forward torque. |
| Freeze | Holds the position it read when it entered the law. |

A client converts its own device command into this at its boundary. For the ETHRC V1's maxon EPOS4 drives, Controls' plant host maps the CiA-402 mode of operation (object 0x6061): [JVPT](glossary.md#jvpt) (-64) is PD, freeze (-62) and homing (6) are freeze, anything else or a disabled power stage is disabled; the raw JVPT gains are divided by 1000 and a torque cap of 0 becomes `inf`. For a Unitree motor, `LowCmd` mode 1 is PD with the command's `kp`, `kd`, `q`, `dq` and `tau`, and mode 0 is disabled.

Helper constructors:

- `DriveDemand.disabled(num_envs, num_drives, device=..., dtype=...)` disables every drive, with no torque limit. Drives start with this demand, and an env reset puts it in force unless another demand is passed to `reset`.
- `DriveDemand.pd(position, stiffness, damping, *, velocity=None, feedforward=None, torque_limit_nm=None, law=LAW_PD)` builds an enabled demand. `position` is `[E, D]` in rad; `stiffness` (Nm/rad), `damping` (Nm·s/rad) and `torque_limit_nm` may be scalars, `[D]` or `[E, D]`. Pass `law=LAW_FREEZE` for a freeze demand.
- `as_dict()` and `DriveDemand.from_dict(d)` convert to and from a dict of tensors.

```python
import torch
from humanoid_sim.core import PlantCore
from humanoid_sim.devices.demand import DriveDemand
from humanoid_sim.model.description import Description

desc = Description.load("ethrc_v1")
joints = list(desc.joints)
plant = PlantCore(desc, joints, num_envs=1)
standing = torch.tensor([[desc.joints[n].standing_offset_rad for n in joints]])
q_drive, _, _ = plant.map.drive_state(standing, torch.zeros_like(standing))

# 0.05 rad past standing on every drive, at the baseline gains (humanoid-urdf baseline_position_gains).
demand = DriveDemand.pd(q_drive + 0.05, plant.drive_stiffness, plant.drive_damping)
print(demand.stiffness_nm_per_rad[0, :3])  # tensor([197.4, 197.4, 197.4]) Nm/rad

plant.submit(demand, torch.tensor([1_000_000]))  # in force 1 ms into the first step
plant.pre_physics(0, standing, torch.zeros_like(standing))
print(plant.last.demanded[0, :3])  # 7.40 Nm each: 197.4 Nm/rad · 0.05 rad over 3/4 of the step
```

## Drive models

Each drive is a product, and `src/humanoid_sim/devices/models.py` has one class per product, as the sensors do: `Hej90`, `Hej70` and `Hej50` (maxon HEJ joints on EPOS4 controllers, `Epos4Drive`) for the ETHRC V1, and `UnitreeN7520_14`, `UnitreeN7520_22`, `UnitreeN5020` and `UnitreeW4010` (`UnitreeMotor`) for the G1, with `UnitreeDex3Motor` for the motors of its Dex3-1 hands when the profile drives them ([robot-model.md](robot-model.md#unitree-hands)). A class names its `actuators.yaml` family; its figures are robot facts, so the description holds them and an instance reads them: `Hej90(desc)` is a HEJ 90 on that robot. `drive_models(desc)` gives every drive its model and refuses a family without a class.

| Attribute | Meaning |
|---|---|
| `family`, `product`, `interface` | The family key, the product, how the robot's controller drives it |
| `drive_delay_ns` | The family's `drive_delay_s` in integer ns: from the controller staging a demand (its APPLIED acknowledgement) to the drive acting on it, which is the bus master's staging, the bus and the drive's interpolation. 0 when the description records none |
| `delay_measured` | Whether the description records the delay; the runtime lists the families that do not in its fidelity gaps |

On the current V1 description every family has 5.0 ms, one whole-robot figure, until a per-family fit replaces it (fitting lives in humanoid-learning, [replay-and-sysid.md](replay-and-sysid.md#fitting)). Gantry captures of 2026-11-16 put the delay from APPLIED to the drive's position demand starting to move at 3.75 to 5.25 ms on the HEJ90 leg drives and the ankle cranks alike. The 200 Hz feedback lands on a 1.5 ms grid relative to APPLIED, so the captures cannot resolve it more finely; 5.0 ms lies inside that window. The G1's families record no delay.

## Arrival and latency

A demand leaves the master at `sent_ns` and takes effect at the drive at `arrival_ns`. `ArrivalQueue` in `src/humanoid_sim/timing/arrival.py` holds the demands in flight, per env, with one lane per drive so that each drive can have its own arrival time.

Where the arrival time comes from depends on the front end:

- Training: `RobotPlant.submit(demand, sent_ns)` (`src/humanoid_sim/train/plant.py`) sets `arrival_ns[e, d] = sent_ns[e] + latency_ns[e, d] + drive_delay_ns[d]`. `latency_ns` is the latency before the drive (the controller's path), the profile's measured `devices.command_path.frame_to_drive_ns` less the drive's own delay (0 without one), which the `latency` randomization parameter (seconds, per env and drive, redrawn for envs being reset) scales, offsets or replaces; `drive_delay_ns` is the drive's own delay from its [model](#drive-models), always applied. On the V1 the profile's 5.3 ms less the 5.0 ms drive delay leaves 0.3 ms nominal before the drive, so a `scale` of it spans little; `set` or `add` in seconds gives a range independent of the profile. The measured spread around the 5.3 ms mean, 0.68 ms standard deviation, is that of a uniform ±1.2 ms: the profile's `devices.command_path.jitter_ns` (1.2 ms on the V1), which the plant adds per demand and drive (generator seeded `seed + 4`), always, as the runtime does; there is no switch. A robot whose profile has none gets none.
- Runtime: the host takes every record the client appended to the demand ring since the last physics step, oldest first, and queues each to arrive at drive `d` at its send time (`sent_mono_ns` mapped to plant time) plus that drive's `drive_delay_ns`, moved by the profile's `devices.command_path.jitter_ns` as in training ([Drive models](#drive-models); `RuntimeHost._take_demands` in `src/humanoid_sim/runtime/host.py`, the same `command_arrival_ns` as the training plant). The record's send time maps to plant time through the host's schedule ([runtime.md](runtime.md#the-clock)), so the host's own timing jitter does not move an arrival; the demand queue is sized for the longest delay with its jitter. Controls' fake bank sends each record when its bus delivers that cycle's outputs, so the lane's timing is the real master's up to the bus, then the drive's delay here.
- Replay: recorded demands with an optional fixed delay; see [replay-and-sysid.md](replay-and-sysid.md).

In training, with `plant = env.action_manager.get_term("drives").plant`:

```python
sent_ns = torch.full((plant.num_envs,), plant.t_ns, dtype=torch.int64, device=plant.device)
plant.submit(demand, sent_ns)  # each drive applies it latency_ns[e, d] later
```

Arrivals rarely fall on step boundaries. For a step `[t0, t1)`, `ArrivalQueue.weights` gives the fraction of the step covered by the record in force at `t0` and by each pending record from its arrival on. The bank evaluates its law once per record, at the step-start state, and sums the results weighted by those fractions. A demand arriving 1 ms into a 4 ms step therefore contributes with weight 0.75, as in the example above. A record whose arrival time is already past counts from the step start.

Other queue rules:

- Per lane, a record never overtakes an earlier one. An arrival earlier than the last queued arrival is moved up to it.
- A record leaves the queue once it has arrived on every lane.
- Capacity is the number of pending records per env: `PlantCfg.queue_capacity` (default 4, used by `SimCore` and the runtime) or `TrainPlantCfg.queue_capacity` (default 8). Size it as `ceil(max latency / demand period) + 1`. For example, 40 ms of latency at a 20 ms policy period needs 3.
- When an env's queue is full, its oldest pending record is dropped and `ArrivalQueue.overflows[e]` counts it. In training that counter is `plant.core.bank.queue.overflows`.

## The drive law

`DriveBank` in `src/humanoid_sim/devices/bank.py` follows Controls' MuJoCo plant (`ethrc_sim/plant.py` `Plant.step`). With `q̃ = q + position_offset` (the drive's reading) and `v` the drive velocity at the step start, each record in force gives:

- PD: `τ = kp (target_position - q̃) + kd (target_velocity - v) + feedforward`, with `kp = stiffness · p_scale` and `kd = damping · d_scale`.
- Freeze: the same law with the target latched to `q̃` when the drive enters the freeze, velocity target 0 and no feed-forward. The latch happens when the freeze demand arrives at the drive: the target is the reading at the start of the step in which the freeze demand first has a share of the step. A freeze demand that is queued but has not arrived latches nothing, and the drive keeps following the demand in force (`test_freeze_latches_when_it_arrives_not_when_queued` in `tests/test_devices.py`). Further freeze demands while the drive is frozen keep the latched target. The gains are those carried by the freeze demand, so a freeze demand with zero gains holds nothing.
- Disabled: zero torque, demanded and applied.

The bank returns a `DriveOutput`, kept as `PlantCore.last`. Each field is `[E, D]` and time-weighted over the step:

| Field | Unit | Meaning |
|---|---|---|
| `demanded` | Nm | Control-law output before any clip |
| `applied` | Nm | After the torque-speed envelope, the torque cap and the [current limits](#current-limits) the profile enables |
| `enabled_fraction` | | Fraction of the step the drive was not disabled |
| `target_velocity` | rad/s | Velocity target (0 when disabled or frozen) |

## Torque-speed envelope and torque cap

`TorqueSpeedEnvelope` in `src/humanoid_sim/devices/envelope.py` limits the applied torque by the drive velocity at the step start, using each family's `torque_speed` curve from actuators.yaml (maxon datasheets, 48 V):

- Motoring (torque and velocity of the same sign): the curve at `|v|`, linearly interpolated between points, and zero at or beyond the last point (the no-load speed).
- Braking (opposite signs) and standstill: the rated peak, the curve's first point.

| Family | Curve points (rad/s, Nm) | Nominal torque (`effort_nominal`) |
|---|---|---|
| HEJ90-48-140 | (0, 140), (5, 140), (6, 135), (8, 100), (10, 25), (10.4, 0) | 75 Nm |
| HEJ70-48-50 | (0, 50), (10, 45), (15, 30), (20, 10), (22, 0) | 19 Nm |
| HEJ50-48-30 | (0, 30), (10, 25), (15, 20), (20, 5), (21, 0) | 11 Nm |

The nominal (continuous) torque is `effort_nominal` in actuators.yaml. The envelope does not clip to it: only the winding's I²t limit does, when the profile enables it ([Current limits](#current-limits)). Without it a drive holds its peak indefinitely.

A finite `torque_limit_nm` then clips the applied torque to `±torque_limit_nm`. Both the envelope and the limit are multiplied by the drive's `torque_scale`. The demanded torque is never clipped.

```python
import torch
from humanoid_sim.devices.envelope import TorqueSpeedEnvelope
from humanoid_sim.model.description import Description

desc = Description.load("ethrc_v1")
env = TorqueSpeedEnvelope([desc.torque_speed("HEJ90-48-140")])
lower, upper = env.limits(torch.tensor([[-7.0], [0.0], [7.0], [11.0]]))  # rad/s
# lower: -117.5, -140, -140, -140 Nm; upper: 140, 140, 117.5, 0 Nm
```

## Current limits

Two limits on a drive's current, both `modeled` and off by default, clip the applied torque after the envelope and the cap. The profile turns each on:

```yaml
devices:
  current: {output_current_limit: true, winding_i2t: true}
```

`PlantCfg` has the same two fields, and `SimCore` (replays, the runtime) and the training `RobotPlant` pass the profile's block on. Unknown keys and values that are not booleans raise. A limit asked for on a drive whose description lacks its figures raises; nothing falls back.

| Limit | What it models | Clip | Figures (actuators.yaml) |
|---|---|---|---|
| Output current limit | The drive's current loop saturating at its output current limit (EPOS4 `0x3001:02`) | `±max_current_a × effort_nominal / nominal_current_a` | `max_current_a`, `nominal_current_a`, `effort_nominal` per family |
| Winding I²t | The drive protecting its motor winding (EPOS4 motor I²t): above the nominal current the winding heats, and once hot the drive falls back to its nominal current | `±effort_nominal` while the winding is hot | `effort_nominal`, `winding_time_constant_s` (EPOS4 `0x3001:04`) per family |

The output limit converts current to torque with the family's nominal pair, `effort_nominal / nominal_current_a`, since the drive's own gear (object `0x3003`) is not in the description. On the V1 this puts the limit above every peak, so the envelope stays the tighter clip.

The winding's heat (`DriveBank.winding_heat`, `[E, D]`) is a first-order low-pass of the squared applied torque with the time constant `τ`: over a step of `dt`, `heat ← sq + (heat − sq) · exp(−dt / τ)`, `sq` the step's time-weighted squared applied torque. While `heat ≥ effort_nominal²` the applied torque is clipped to `±effort_nominal`, and `winding_heat.limited` is set. From a cold winding, a constant torque `T` above nominal is limited after

```
t = τ · ln(T² / (T² − effort_nominal²))
```

and a drive under nominal torque, or off, cools. A reset starts the env's windings cold. Torque stands for current, so gear losses are ignored. The rule (low-passed I², fall back to nominal, no hysteresis) and the time constants are unverified: no capture of the drive's I²t level (`0x3200:01`) has checked them, nor has a read of `0x3001:04` on the drives. The V1's come from maxon's datasheets: HEJ 90 21 s, HEJ 70 12 s (from the HEJ 70-48-60 sheet, as the 48-50's gives none), HEJ 50 15.9 s. The G1's description records none, so `winding_i2t` raises on it.

Neither limit changes the demanded torque, neither is scaled by `torque_scale`, and neither is reported to the runtime's client: the drive's status word is Controls' fake bank's.

```python
import torch
from humanoid_sim.devices.bank import DriveBank
from humanoid_sim.devices.envelope import TorqueSpeedEnvelope
from humanoid_sim.devices.winding import WindingI2t

winding = WindingI2t(torch.tensor([80.0]), torch.tensor([2_000_000_000]))  # 80 Nm nominal, τ = 2 s
bank = DriveBank(TorqueSpeedEnvelope([[(0.0, 140.0), (10.4, 0.0)]]), 1, 1, winding=winding)
# Held at 120 Nm from cold, the drive applies 120 Nm for 2 s · ln(120² / (120² − 80²)) ≈ 1.18 s, then 80 Nm.
```

## Per-drive deviations

The bank also carries how each drive deviates from what it is told. All are `[E, D]`, with no deviation by default, and written by `RobotPlant._write_device` from the randomization parameters (redrawn for envs being reset; see [training.md](training.md)):

| Bank field | Randomization parameter | Unit | Effect |
|---|---|---|---|
| `p_scale` | `drive_stiffness` | ratio | Realized P gain over the demanded one |
| `d_scale` | `drive_damping` | ratio | Realized D gain over the demanded one |
| `torque_scale` | `torque_limit` | ratio | Scales the envelope and the torque cap |
| `position_offset` | `encoder_offset` | rad | Drive's position reading minus the truth |
| `RobotPlant.latency_ns` | `latency` | s, stored as ns | Time from sent to the controller staging it; the drive's own delay follows |

In the runtime these stay at identity, except `torque_scale`, which the `power_sag` fault sets.

## Target shaping with constant solver gains

Isaac Lab's articulation has a joint PD inside the solver. MJWarp's `rk4`, the profiles' integrator, integrates it explicitly, damping included; `implicitfast` would treat the damping implicitly but does not conserve angular momentum at 4 ms. Changing solver gains requires a model update, so they are fixed when the plant is built. The gains `k0`, `d0` on one-to-one joints and native crank shafts are the drive's baseline gains from `actuators.yaml`; passive ankle hinges have zero drive gains. They are written at spawn (`src/humanoid_sim/physics/joint_properties.py`). The analytical semantic-only map retains standing-pose reflected gains for calculations without native shafts, not for the delivered USD physics.

| Joints | `k0` (Nm/rad) | `d0` (Nm·s/rad) |
|---|---|---|
| HEJ90 joints | 197.4 | 12.6 |
| HEJ70 shoulders | 100 | 5 |
| HEJ50 arm joints | 22.1 | 1.41 |
| Ankle hinges (from 22.1 Nm/rad and 1.41 Nm·s/rad per crank) | 47 to 50 | 3.0 to 3.2 |

Every other force law (the drive's own gains, the envelope and cap, arrival blending, external torque) is realized by moving the solver's position target, with its velocity target at 0 (`shaped_position_target` in `src/humanoid_sim/devices/shaping.py`, called from `PlantCore.pre_physics`):

```
target = q + (τ + d0 · q̇) / k0      so that      k0 · (target - q) - d0 · q̇ = τ   at the step start
```

For a 1:1 drive whose demanded gains equal `k0` and `d0` and whose torque is not clipped, the shaped target reduces to the demanded target and the solver runs exactly its implicit PD on it. With other gains the solver applies `τ - k0 Δq - d0 Δq̇` over the step, where Δ is the change during the step. The module documents this as stable while the demanded gains stay within `K ≤ 2 k0` and `D ≤ 2 d0`.

`PlantCore.gain_warnings` (`[E, D]` bool) flags demands outside that region. `PlantCore.submit` sets it for every enabled demand whose P gain exceeds twice the drive's solver stiffness or whose D gain exceeds twice its solver damping (`outside_stable_region`; `PlantCore.solver_stiffness` and `solver_damping`, `[E, D]`: the baseline unless the solver gains follow the demand, below). It compares the realized gains, the raw gains times the bank's `p_scale` and `d_scale` at submission, so randomized gain scales count. It only flags the envs the demand reaches (`env_mask`). It latches until the env is reset and does not change the demand. A demand put in force through `reset(env_ids, demand)` does not pass through `submit` and is not checked. In training check `plant.core.gain_warnings.any()`.

### Solver gains from the demand

`PlantCfg.solver_gains` (and `TrainPlantCfg.solver_gains`) chooses what `k0`, `d0` are. `"baseline"`, the default, is the table above for every env, whatever the drives are told. `"demand"` sets each env's `k0`, `d0` at every reset to the gains of the demand the reset puts in force, times the drive's realized `p_scale` and `d_scale` (`PlantCore.refresh_solver_gains`; the training plant calls it again after a reset redraws the scales, and after `set_level`). The solver then integrates each drive's linear PD itself, and target shaping is left with what the solver's PD is not: the torque-speed envelope and caps, arrival blending between demands, external and friction-relief torques, and any later demand at other gains (shaped against the reset's gains, and checked against twice them). A drive the reset demand disables, or gives no positive stiffness and damping, keeps its baseline. A reset without a demand leaves an env's gains as they are. On native crank shafts and 1:1 joints the solver's PD is then exactly the drive's; on the analytical hinge ankles it is `diag(Jᵀ K J)` at standing and shaping carries the rest. The training plant writes the new gains to the solver (`write_joint_stiffness_to_sim_index`, `write_joint_damping_to_sim_index`) in its next `pre_physics`, before the step; `PlantCore.solver_gains_changed` is the flag. SimCore and the runtime keep the baseline; replays set the capture's gains themselves ([replay-and-sysid.md](replay-and-sysid.md)).

Why: shaping applies the gains beyond `k0`, `d0` explicitly, from the step-start state, held over the step. On a light shaft that is only stable while the step is short: for Kamino's implicit PD row with the explicit excess on top, a lone inertia `I` driven at `K`, `D` over solver gains `k0`, `d0` with period `dt` grows unless roughly `(D − 2 d0) dt < 2 I` (and the stiffness term likewise). For the V1's ankle cranks at 160 and 4.2 over the 22.1 and 1.41 baseline at 5 ms that needs a shaft inertia of about 0.0042 kg m² or more (80 and 3: about 0.0007), while the 2026-11-16 PACE fits put the crank shafts at 0.0015 to 0.0032. With `"demand"` Kamino integrates the whole PD implicitly, stable at any gains. MJWarp's `rk4` is explicit, so on MJWarp the solver's own PD at high gains is bounded by its step just as the shaping is.

The implicit row has a cost of its own: it takes the P term at the step's end, `k0 (target − q − dt q̇⁺)`, which on an overdamped drive is `k0 dt` of extra damping, 0.8 N m s/rad on a crank at 160 N m/rad and 5 ms against its 4.2: the joint lags its demand by more than the drive does. `PlantCfg.target_lead` (and `TrainPlantCfg.target_lead`) moves every shaped target ahead by `dt q̇`, the step-start velocity, so the P term is the step start's, as in the drive's own fast loop, and only `−k0 dt (q̇⁺ − q̇)` stays implicit: still stable on a lone shaft at any inertia. It is meant for `"demand"` on Kamino; on MJWarp's `rk4` it is velocity feedback the explicit step has to carry.

The solver's effort limit is the drive peak on each directly driven coordinate, including native crank shafts. Passive ankle hinges have no extra drive-effort clamp; their torque comes through the closed mechanism. This avoids imposing a standing-pose torque limit on a configuration-dependent transmission.

## The ankle transmission

The V1 asset uses the delivered `humanoid_V1.usda` and mesh layer. Each ankle retains its two crank shafts, rods, spherical joints and loop closures. Drive torque acts on the crank shafts; the solver transfers it through the linkage. The passive pitch/roll hinges receive no drive PD and no duplicate reflected rotor armature.

`Description.joints` remains the semantic joint inventory used by runtime clients, replay and training observations. `PlantCore.solver_map.joint_names` additionally includes the native crank shafts. The plant's solver map applies drive torques directly to those shafts and reads feedback from their physical positions and velocities.

The description's `ankle_model` extracts geometry and joint names from USD. `AnkleTransmission` implements its analytic map in batched torch for semantic command conversion, initialization and model checks:

- `cranks(q)` maps USD/URDF pitch and roll angles to absolute CAD crank angles.
- `jacobian(q)` is `dθ/dq`; it converts hinge velocities to crank velocities.
- `joints_from_cranks(theta, q0)` reconstructs semantic poses for replay initialization.
- `NativeState` also closes the rods at reset by setting their ball-joint orientations and angular velocities. Host visualization uses the same construction.

Rotor armature is attached to each native crank shaft. The linkage supplies its configuration-dependent reflection and coupling through the solver; the constant semantic `armature_joint` approximation is not added to the hinges. Rod and crank body inertias remain those delivered in USD. Friction, drive delay, compliance and stop stiffness remain modeled until robot traces establish them.

### Linkage compliance

The real linkage gives under load: the foot moves away from the pose its crank readings imply, and the crank encoders do not see it. The asset variant built with `humanoid-sim build-asset --ankle-compliance` models that as a torsional spring and damper at each crank shaft. The crank's USD joint keeps its name, frames, axis and stops and is still the drive's joint, but it now turns a light output body (`<crank joint>_output`, 10 g on the shaft axis). A coaxial revolute joint, `<crank joint>_spring`, joins that output to the crank arm. The spring is a joint PD to a zero target, so both solvers carry it the way they carry any joint gain. Kamino treats it implicitly at any stiffness. MJWarp's `rk4` integrates it explicitly. On the V1 at 1 ms it held from 100 to 4000 N m/rad per crank with damping up to 0.3 N m s/rad; 1.0 N m s/rad diverged with springs of 1000 N m/rad or softer once the hinges' friction was removed. The damping acts on the light crank arm next to the spring, which bounds `rk4`'s step.

The drive's encoder reads the output, so the drive feedback, and with it `RobotPlant.measured()`, is the crank reading a rigid linkage would give. The hinges, which `truth()` reports, are the deflected foot, and `Truth.ankle_spring_rad` is each crank arm's angle past its drive's reading. A rigid asset is unchanged: it keeps its key and bytes, and the defaults leave the knobs empty.

| Knob | Where | Unit |
|---|---|---|
| `physics.ankle_compliance.stiffness_nm_per_rad`, `damping_nm_s_per_rad` | profile or `physics_overrides`; a number for every crank or a mapping by crank drive name; required by an asset with springs | N m/rad, N m s/rad per crank |
| `ankle_spring_stiffness`, `ankle_spring_damping` | randomization specs, per env and crank (selector `cranks`), positive | the same |

Statics (`src/humanoid_sim/transmissions/compliance.py`): with `J = dθ/dq` and `K = diag(k)`, a static hinge torque `τ` moves the foot by `J⁻¹ K⁻¹ J⁻ᵀ τ` from the pose its crank readings imply, and the drives' own torques give the same deflection, `-J⁻¹ K⁻¹ τ_d`. On the V1's symmetric ankle the foot's pitch and roll stiffness both follow the sum of the two cranks' stiffness, in a ratio the geometry fixes; their difference sets the pitch-roll coupling. A spring along each rod instead would give the same statics with `k = k_rod r²`, `r` the crank's moment arm, and differs only in how `r` changes with the crank angle, which a static sweep cannot resolve. The physics tests (`tests/test_ankle_compliance_physics.py`) check on both solvers that a static load deflects the foot by these statics, that no load gives no deflection, that stiff springs reproduce the rigid linkage, and that the springs stay stable at the ends of a fitted range under a shaking load. The fitted values come from humanoid-learning.

### Joint give

The V1's hips and knees give under load between the drive's encoder and the link, and a rigid joint hides it from a policy. A profile names the joints that give in every asset of the robot (`model.joint_give`: joint names or regexes over the description's joints, matched in full; only joints a drive moves one to one qualify, not the ankle hinges), and `humanoid-sim build-asset --joint-give JOINT...` builds another set in their place; through the Python API, `joint_give=()` builds an asset without give. Each given joint gets a torsional spring and damper. It is the crank compliance's construction on any named joint: the joint keeps its name, parent, frames, axis and stops and is still the drive's joint, but turns a light output body (`<joint>_output`, 10 g on the axis, a sibling of the link at the link's pose). A coaxial revolute joint, `<joint>_give`, joins that output to the link, which keeps its other joints. The give is a joint PD to a zero target, so both solvers carry it as they carry any joint gain: Kamino implicitly, MJWarp's `rk4` explicitly. On the V1 at 1 ms, hung with gravity under an 8 Hz 10 N m shaking load on every given link, MJWarp stayed bounded from 100 to 20,000 N m/rad with damping from 0.05 to 10 N m s/rad (the tests cover 100 to 5000 and up to 2; the larger ends were probed one at a time), and Kamino from 100 to 100,000 N m/rad with damping up to 5. The local mode that bounds `rk4` is the drive's armature against the link's inertia about the axis, far slower than a crank arm's. The pair of bodies the joint kept apart before (parent and link) stays excluded from contact, as the joint had it; self-collision is not otherwise touched. A different set of joints is a different asset, and an asset without give keeps its key and bytes.

The drive's encoder reads the output, so the drive feedback, `RobotPlant.measured()` and `Truth.joint_pos` stay the drive side's. `Truth.joint_give_rad` (in `RobotPlant.give_joints` order, the joint's own coordinates) is the link's angle past that reading; the link's angle is the sum. Without give it is `None`.

| Knob | Where | Unit |
|---|---|---|
| `physics.joint_give.stiffness_nm_per_rad`, `damping_nm_s_per_rad` | profile or `physics_overrides`; a number for every joint or a mapping by joint name; `null` (the default) leaves a joint to the description | N m/rad, N m s/rad per joint |
| `give_stiffness_nm_per_rad`, `give_damping_nm_s_per_rad` | `actuators.yaml`, on a joint or its family; read when the profile gives none for that joint | the same |
| `joint_give_stiffness`, `joint_give_damping` | randomization specs, per env and joint (selector `give_joints`), positive | the same |

An asset with give refuses to spawn for a joint that neither the profile nor the description gives a positive stiffness and damping.

The V1's profile gives its hip flexion, knee and hip abduction joints (`model.joint_give`) at the shank phone push tests' values of 2026-11-16 (humanoid-learning #90): hip flexion and knee 600 N m/rad (folds 494 to 743 and 579 to 694), hip abduction 950 (736 to 1391), damping 2.3 N m s/rad (not measured; the middle of humanoid-learning's give-2026-11-18 range, 1.5 to 3.5). On the floor it is what the V1's pitch needs. In the 2026-11-16 gantry walks (rope slack; v11 11400 in closed loop on the walks' command timelines at the measured command path), the rigid plant's pitch rate over the symmetric hip flexion target is 43 to 55 deg RMS off the robot's at 3 to 12.5 Hz (the robot scores 15 against itself). With this give it is 25. Twice as stiff gives 36; half as stiff, the robot falls. Softer or stiffer ankle cranks changed nothing, and a pitch tap test on the robot found no give at the waist (pelvis and torso turn together to 0.5 mrad). The ranges a training draws around these values are humanoid-learning's.

Statics: a torque `τ` on the link about the joint's axis, held by the drive, deflects the link `τ / k` past the drive's reading (`give_deflection` in `src/humanoid_sim/transmissions/compliance.py`), whatever the drive's own softness lets the output move. The physics tests (`tests/test_joint_give_physics.py`) check on both solvers that a load deflects the link by that, that no load gives none, that a stiff give reproduces the rigid joint, that a rigid asset ignores the give's settings and refuses its knobs, and that the give stays stable at the ends of a range under a shaking load.

#### Lash and the drive's closing on the link

The give can carry play, and the training plant's drive can close on the link, as the robot's does. Both belong to `RobotPlant` (SimCore, the replay and the runtime step give at a zero target on the drive side and raise for these knobs), and both are off unless the profile or a caller asks.

*Lash.* The gears between the drive's side and the link have a gap of half width `b`; the spring acts beyond it. With `θ` the link's angle past the drive's reading, the give's torque on the link is `-k (θ - clip(θ, -b, b)) - c θ̇`: none inside the gap, the spring beyond it, odd in `θ` (`lash_torque`). A joint PD carries `-k (θ - t) - c θ̇` for a constant target `t` and cannot have a dead zone, so every physics step the plant writes `t = clip(θ + θ̇ Δt, -b, b)` into the give joint's target (`lash_target`): the clip of where the link is about to be. Beyond the gap this is the spring about the gap's edge exactly. Inside it the joint is free but for `k Δt²` of added inertia about its axis (`lash_inertia`: 0.5 kg m² at k 20,000 N m/rad and the plant's 5 ms step, 0.02 at 1 ms); a target from the angle alone would add a viscous drag of `k Δt` (100 N m s/rad at the same k and step) and hold the link inside the gap as if the gap were full of grease, which is why the target looks ahead. On a one-joint implicit model of the solver's PD (`tests/test_joint_lash.py`), the look-ahead's rms error against the true gap is 0.04 to 0.5 mrad at 5 ms (0.01 at 1 ms) against 1.2 to 1.8 mrad (0.3 to 0.6) for the target from the angle alone, on motions of 3 to 5 mrad rms. Statics: a load `τ` held by the drive deflects the link by `τ / k + b sign(τ)`, and not at all when it is zero (`give_deflection(load, k, play)`). Damping acts across the gap too, a viscous term of the gears that the fits do not separate from the spring's.

| Knob | Where | Unit |
|---|---|---|
| `physics.joint_give.play_rad` | profile or `physics_overrides`; a number for every joint or a mapping by joint name; `null` or a missing joint: no play | rad, half width |
| `physics.ankle_compliance.play_rad` | the same, by crank drive, for the crank springs of an asset built with `--ankle-compliance` | rad, half width |
| `joint_give_play`, `ankle_spring_play` | randomization specs, per env and joint or crank (selectors `give_joints`, `cranks`), not negative; device parameters, so redrawn at every reset | rad |
| `physics.link_feedback` | a boolean, or `{joint_give: bool, ankle_compliance: bool}` (an absent key is false) | |

*The drive law.* On the robot's drives the P term closes on the link (the joint encoder) and the D term on the motor's velocity. With `physics.link_feedback: true` the plant does the same for every drive with a give joint or a crank spring: the position the bank regulates on, and that the plant reports (`measured()`, `truth().drive`), is the link's, the drive side's plus `sign · θ` (`link_offset`), and the velocity stays the drive side's. Off (the default), the drive regulates and reports its own side, and the link sags behind it unobserved. `Truth.joint_pos` stays the solver joint's, the drive side's, either way; `Truth.joint_give_rad` is the link's angle past it. A policy that reads the reported angle sees the link when the knob is on, so its target is the link's: the P term's static error is `τ / kp` of the link, whatever the stiffness behind it.

*The ankle's modes, and a compliance the drive does not see.* A V1 ankle has compliance in its pitch and roll behind the crank encoders (rods, ball joints and sole), and the two differ: the pitch is softer than the geometry of two equal crank springs would make it, and may carry a small gap. Per-crank lash and per-crank stiffness cannot give that: the two cranks of an ankle turn together for a roll and against each other for a pitch, which fixes the foot's pitch stiffness at about 0.83 of its roll stiffness (`Jᵀ K J`) and makes a crank's gap open for both. The plant therefore sets the springs' targets from the foot's own pitch and roll. With `s` the two springs' angles in the drive frame and `J` the crank-per-hinge Jacobian at the standing pose (fixed), the foot's pitch and roll they allow are `δ = J⁻¹ s`, and the targets go to `J (δ' - β (δ' - edge))` with `δ'` the look-ahead `δ + δ̇ Δt`, `edge = (clip(δ'_pitch, -P, P), 0)` and `β` the share of the springs' stiffness left in each mode (`ankle_mode_target`). Beyond the gap the foot's pitch stiffness is `β_pitch (Jᵀ K J)[pitch, pitch]`, its roll stiffness `β_roll (Jᵀ K J)[roll, roll]`; each share is the mode's wanted stiffness over what the springs give, capped at 1, so the springs are spawned stiff enough for the stiffer mode. A pitch torque `τ` deflects the foot by `τ / K_pitch + P sign(τ)`, a roll torque by `τ / K_roll`. The springs of an ankle must share their stiffness. The part of a mode that the target follows adds `k Δt²` of inertia about it, as a lash does.

| Knob | Where | Unit |
|---|---|---|
| `physics.ankle_compliance.pitch_play_rad` | a number, or a mapping by pitch hinge (`ankle_dorsiflexion_l`, `ankle_dorsiflexion_r`); excludes the cranks' own `play_rad` | rad, half width |
| `physics.ankle_compliance.pitch_stiffness_nm_per_rad`, `roll_stiffness_nm_per_rad` | the same; null: what the springs give | N m/rad of the foot |
| `ankle_pitch_play`, `ankle_pitch_stiffness`, `ankle_roll_stiffness` | randomization specs, per env and ankle (selector `ankles`), device parameters redrawn at every reset; the two stiffnesses need their profile value as nominal | rad, N m/rad |

With `physics.link_feedback: {joint_give: true, ankle_compliance: false}` the cranks do not close on the link, so the drive reports its own side: the policy reads the crank angles a rigid linkage would give, and the foot sags behind them by the play and the springs. `tests/test_ankle_pitch_play.py` checks the equations and the plant on the CPU, and `tests/test_ankle_pitch_play_physics.py` on Kamino at 5 ms that the foot's pitch and roll follow their own stiffnesses and the gap, that the readings do not see what the foot does, that each ankle's draws reach the foot and that the plant stays stable.

`tests/test_joint_lash.py` checks the equations on the CPU (the deadband, the statics, the target, the drive law). `tests/test_joint_lash_physics.py` checks them on Kamino at 5 ms: the statics, a drive that regulates and reports the link, and the stability of the lash at the ends of the fitted ranges under a shaking load.

### Load tilt

Under vertical load the V1's shank tilts relative to what the hip and knee encoders imply, by an amount that grows with the load, levels off, and changes from one session to the next with the leg's mechanical state. A torque-loaded joint spring does not reproduce it: nothing about it follows a torque on the joint. The asset variant built with `humanoid-sim build-asset --load-tilt JOINT...` (joint names or regexes over the joints a drive moves one to one on a leg's chain: the V1's hips and knees, matched in full) adds a tilt to the named joints. For the shank, name the knee: the knee's link is the shank with the ankle linkage on it, so the tilt carries the shank, the crank drives and the foot together, and the ankle drives' readings, taken on the shank, are unchanged, as on the robot. A thigh tilt is the hip flexion joint's.

It is the construction of the joint give, with a different law. The joint keeps its name, parent, frames, axis and stops and is still the drive's joint, but turns a light body (`<joint>_tilt_output`, 10 g on the axis, a sibling of the link at the link's pose). A coaxial revolute joint, `<joint>_tilt`, joins that body to the link. A joint carries at most one compliance: a joint named in `--load-tilt` has no joint give, whatever the profile's `model.joint_give` or `--joint-give` say (the other joints keep theirs, and `physics.joint_give` is unchanged). The build prints which gives it dropped and records them in `asset.json` (`load_tilt.replaces_give`) and in the asset's key. A give and a tilt in series on one joint cannot be told apart from the encoder data and would count the sag twice; they also make an interface of three light bodies, which the solver does not hold at 5 ms. The tilt joint is a stiff joint PD (`physics.load_tilt.stiffness_nm_per_rad`, `damping_nm_s_per_rad`; solver choices, not robot values) whose target the plant sets every physics step to

`θ = θ_max * min(1, F / F_sat)`

with `F` the vertical (world z) contact force on the sole of the leg the joint is on, from the contact sensor at the step start, and zero for no load. The link sits `θ` past the pose the encoders imply, in the joint's own coordinates (`θ_max` is signed: positive turns the link about the joint's positive axis, and the two legs' joints mirror, so the sign is chosen per leg). The drive's torque passes through the tilt joint, which would give by `τ / k` (about 0.3 deg for 50 N m at the default stiffness); the plant adds the drive's applied torque from the step before, over the joint's stiffness, to the target, so that the tilt is the law and a leg with no tilt angle stays as rigid as the asset without tilt, up to a step of lag in the drive's torque.

The damping is chosen against the inertia behind the tilt joint (the shank and foot), not the interface body's: at 20 N m s/rad the tilt rang about 6 percent past a step of its target (the sole touching down in an 8 Hz shake), at 5 about 70 percent, at 40 (the default) 0.1 percent; 60 and more lose accuracy again because RK4 does not resolve the damping at 1 ms, and 320 diverges.

The drive's encoder reads the drive side, so the drive feedback, `RobotPlant.measured()` and `Truth.joint_pos` stay the encoders'. `Truth.load_tilt_rad` (in `RobotPlant.tilt_joints` order) is the tilt joint's angle; the link's angle is `joint_pos + load_tilt_rad` (a joint with tilt has no give). Without tilt it is `None`. The contact sensor must be in the scene (`robot_scene_cfg(contacts=True)`, the default). The tilt is the plant's: a `SimCore` (replays and the runtime) refuses an asset with tilt rather than hold it at zero.

| Knob | Where | Unit |
|---|---|---|
| `physics.load_tilt.angle_rad` | profile or `physics_overrides`; a number for every joint or a mapping by joint name; the nominal `θ_max`; 0 (the default) is no tilt | rad |
| `physics.load_tilt.saturation_load_n` | the same; the nominal `F_sat`; `null` (the default) refuses to spawn an asset with tilt | N |
| `physics.load_tilt.stiffness_nm_per_rad`, `damping_nm_s_per_rad` | the PD that holds the tilt joint | N m/rad, N m s/rad |
| `load_tilt_angle`, `load_tilt_saturation_load` | randomization specs, per env and joint (selector `tilt_joints`), device kind: redrawn at each reset, no solver write; the load must be positive | rad, N |

The tilt is part of a loop through the contact: the load sets the tilt and the tilt moves the load. A robot holding the home pose at the baseline gains stands with the same angle on both legs at 3 deg of either sign, and topples with a large left-right difference in angle (one sole on its edge), so the ranges a policy trains against should be chosen with its stand in view.

The range for `θ_max` (a few degrees for the V1's shank, from the measured leg-chain against the phones) and for `F_sat` is humanoid-learning's choice; none is set here, and the defaults are off. An asset without tilt ignores the block. A different set of joints is a different asset, and an asset without tilt keeps its key and bytes. Contacts and self-collision are untouched: the pair of bodies the joint kept apart before (parent and link) stays excluded from contact, as with give.

The physics tests (`tests/test_load_tilt_physics.py`) check on both solvers, with a standing V1 loaded by a known extra force on its base: the tilt equals the law at the sole's load (saturated and linear regimes, per-env `θ_max` and `F_sat`), the link's angle from the bodies' poses is the reading plus the tilt, an asset with tilt at zero angle stands as the rigid asset does (same contact forces and pose within the solver's run to run noise), an unloaded leg does not tilt, the tilt stays bounded and the solver finite under a shaking load, and the knobs are checked. `tests/test_load_tilt.py` covers the law, the asset variant, the gains and the knobs without physics.

### The crank stops

Each crank's `position_limit` in `actuators.yaml` becomes the corresponding USD revolute joint's physical limits. The semantic hinge bounds remain the axis hull computed by the description's ankle model. Both MJWarp and Kamino receive the explicit crank stops and closed mechanism.

Training can randomize the stops' stiffness and damping per env with the `crank_stop_stiffness` and `crank_stop_damping` parameters, ratios over a nominal ([training.md](training.md#parameters)). The ranges to draw are a training choice: the real stops' stiffness has not been measured, so the sim sets none.

**MJWarp.** The plant writes the stops' MuJoCo `solref` per world: to the crank joints' raw `solreflimit` on the native USD, to the spatial tendons' limit solref on the reduced model. The nominal is the profile's `ankle_stop_solref`, which is modeled: gantry runs suggest the hardware stops are softer.

**Kamino.** Its joint limits are hard constraints with no softness, and the crank joint's torque path is the drive's PD row, bounded by the drive's effort limit (30 N m), which would cap what a stop can hold. So a soft stop (`KaminoCrankStops` in `src/humanoid_sim/physics/crank_stops.py`) is an explicit torque on the crank joint, added every physics step as an equal and opposite pair of torques on the joint's two bodies through the articulation's wrench composer, about the joint's axis. Past the crank's window by `x` it is `-(k x + b q̇)` on the upper bound (the mirror on the lower), never pulling the crank back in nor holding it out while it moves back. The crank joint itself goes past its window, so the drive's encoder reads the overshoot as on the robot; a static push `τ` rests `τ / k` past the stop. The solver's hard limit moves out to `backstop_rad` past the window and stays as the backstop (Kamino fixes whether a limit exists at build, not its value), and the ankle compliance asset works the same: the stop acts on the drive's joint, ahead of the spring.

The profile's `physics.kamino.crank_stops`:

| Key | Default | Meaning |
|---|---|---|
| `soft` | `false` | `false`: the crank joints' hard limits, as before. `true`: soft stops (SimCore and RobotPlant). A plant that randomizes `crank_stop_stiffness` or `crank_stop_damping` turns them on whatever this says |
| `stiffness_nm_per_rad`, `damping_nm_s_per_rad` | 2000, 2 | the nominal `k` and `b` of every crank (modeled) |
| `backstop_rad` | 0.5 | how far past the window the hard limit sits |

An explicit torque has a stability limit at the solver step `dt`. With `I` the crank joint's armature (0.0056 kg m² on the V1, the least inertia its row has), the spring-damper is stable in the solver's step while `k dt²/I + 2 b dt/I < 4` and `b dt/I < 2` (Jury's test of the discrete map), and the plant keeps `k dt²/I + 2 b dt/I` under 2. At the V1's 1 ms that is `k` up to about 11,000 N m/rad with no damping, `b` up to about 5.6 N m s/rad with none of the spring, and for example 6000 N m/rad with 1 N m s/rad or the nominal with up to 5. The plant checks every env's realized pair when it writes them (startup and level changes) and raises, naming the limit. At 4 ms the nominal does not fit (about 700 N m/rad). Softer than the hard backstop: a stop gives way `τ / k` and must stay under `backstop_rad`, so 30 N m needs `k` above 60 N m/rad.

The delivered-USD path does not add the reduced model's spatial stop tendons. `robot_build` remains the scene-construction entry point, and startup checks that the native crank joints and their limits reached Newton. The reduced model on Kamino has no cranks to carry the stops: the knobs raise there.

### Validation

`tests/test_description_delivery.py` compares crank angles and Jacobians over the reachable workspace with the description's USD-derived reference. `tests/test_native_usd.py` and `tests/test_native_integration.py` check preserved masses and loop closures, native torque/feedback mapping, base-joint assets, and rod closure under Newton forward kinematics. `tests/test_native_physics.py` exercises native actuation on CUDA with MJWarp and Kamino, in eager and CUDA-graph modes. `tests/test_native_collision_physics.py` runs the native V1 with self-collision on, on both solvers, in the training scene: standing on its feet with a gantry rope carrying part of its weight (held at the baseline gains the native V1 does not balance without a policy), a scripted hip and knee march and random drive targets, each finite and without a spinning body. `tests/test_kamino_crank_stops_physics.py` checks Kamino's soft crank stops on the solver, on the native asset and the compliance asset: a static push rests past the stop by the drive's torque over the stiffness (per-env stiffness from 200 to 6000 N m/rad, within 0.1 mrad), no push gives no overshoot, a stiff stop gives the hard stop's crank angles and torques, damping takes the energy out of an impact, and the stops stay stable under the shaking load across the stiffness and damping range the plant accepts.

Run the CPU checks with `uv run pytest -m "not physics"`. Run the CUDA lane in the Isaac Lab environment, or use `sky/native-usd.sky.yaml`; a skipped CUDA test is not physics validation.


## Dynamic friction

The solver's Coulomb friction (MJWarp frictionloss) holds a joint at rest up to the joint's static `friction`, and resists a sliding joint with the same torque. A joint whose `dynamic_friction` is lower gets the difference back while it moves: `PlantCore` adds the joint torque `friction_relief · tanh(q̇ / v_s)` before target shaping, with `friction_relief = friction − dynamic_friction` (`[E, J]`, Nm) and `v_s = SLIDING_VELOCITY_RAD_S` = 0.02 rad/s (`src/humanoid_sim/core.py`). At rest the tanh vanishes and the static friction holds; above a few `v_s` the net friction is the dynamic one. `v_s` is modeled: the drives' breakaway speed has not been measured.

The description states no dynamic friction yet, so the relief is zero by default. Training draws it through `joint_friction_ratio` (dynamic over static) and recomputes it from the solver's static friction, randomized or not, at every reset; `fit-pace` writes it per candidate. A 1:1 joint whose drive is off gets no relief, since its friction is then the back-drive torque below.

## Disabled drives: back-drive friction

A disabled drive is back-driven through its gearbox, the same way in training, replay and the runtime. `PlantCore` (`src/humanoid_sim/core.py`) keeps which 1:1 drives are off from the latest demand submitted or reset (a reset without a demand, like the bank's, turns every drive off), and `PlantCore.joint_friction` gives their joints the family's `backdrive_torque` as Coulomb friction in place of the enabled-drive friction (a family without one keeps the joint's friction). The switch happens when the demand is submitted, not when it arrives. `SimCore` (replays, the runtime) and `RobotPlant` (training) write that friction to the solver before a step that follows a submit or a reset; the runtime host, whose demands reach the plant through a CUDA graph, flags it when the on/off pattern of the latest demand record changes. Before a client attaches every drive is disabled.

| Family | `backdrive_torque` | Datasheet figure |
|---|---|---|
| HEJ90-48-140 | 1.5 Nm | upper bound |
| HEJ70-48-50 | 0.5 Nm | approximate |
| HEJ50-48-30 | 0.8 Nm | upper bound |

The ankle hinges keep their friction, since a crank's figure has no joint-space equivalent. A randomized `joint_friction` or a friction fitted in humanoid-learning is the enabled-drive friction; the back-drive torque itself is not randomized.

## Physical faults

The runtime host injects physical faults on the `INJECT_FAULT` mailbox command (`RuntimeHost._inject`), with arguments `{"fault": name, "drive": name | null, "value": number, "duration_s": s | null}`. A null duration lasts until cleared; sending the fault's no-fault value clears it. Injecting a fault again replaces the earlier one of the same kind (and drive). The host checks the arguments first: the fault name, the drive for `encoder_freeze`, and a `value` that is finite and, for `power_sag`, within 0 to 1. A rejected command (`ACK_REJECTED`) leaves an active fault of that kind in place. Expiry is checked at the start of each physics step, so a paused host keeps its faults.

| Fault | Drive | `value` | Effect | No-fault value |
|---|---|---|---|---|
| `encoder_freeze` | required | any non-zero (default 1) | The published position and velocity of that drive hold the values of the last feedback before injection. The torques keep updating and the drive's law keeps acting on the true state. | 0 |
| `imu_bias` | ignored | rad/s | Added to the gyro bias on all three axes | 0 |
| `imu_spike` | ignored | m/s² | Added to the accelerometer bias on all three axes, for `duration_s` or else one physics period (4 ms) | 0 |
| `power_sag` | ignored | torque scale, 0 to 1 | Every drive's `torque_scale` is set to `value`, scaling the envelope and the cap | 1 |

Bus and protocol faults, and a drive whose encoder stops reporting, belong to Controls' fake bank (see `FAULTS` in `src/humanoid_sim/runtime/abi/plant_abi.py`). Training has no fault injection; `torque_limit` randomization covers reduced torque there.

```python
from humanoid_sim.runtime.abi import plant_abi as abi

seg = abi.Segment.open("/run/hsim/plant", wait_s=5)
seq = seg.send(abi.CMD_INJECT_FAULT, {"fault": "power_sag", "value": 0.6, "duration_s": 2.0})
print(seg.wait_ack(seq))  # (0, 'power_sag active'); 0 is abi.ACK_OK
```

The mailbox and its other commands are described in [runtime.md](runtime.md).

## What is not modeled

The runtime publishes its known gaps in the segment descriptor (`fidelity_gaps` in `src/humanoid_sim/runtime/host.py`):

- There are no current-loop dynamics and no backlash model. The output current limit and the winding I²t limit are modeled, unverified, and off unless the profile enables them ([Current limits](#current-limits)); without them the applied torque is the envelope-clipped control law.
- The passive joint parameters of the upper body (waist, shoulders, elbows) are the description's values and have not been identified from captures.
- The native USD ankle includes its closed chain. Stop stiffness, joint friction and compliance are modeled rather than verified against hardware traces.
- IMU errors are the rig's model's: white noise, a turn-on bias and a slow drift (`SET_FIDELITY` ideal turns them off). See [sensors.md](sensors.md#sampling-and-errors).
- Each drive's delay is its family's fixed figure, with the command path's measured jitter on top where the profile has it (uniform ±1.2 ms on the V1, the same in training; [Arrival and latency](#arrival-and-latency)), not measured per family. A family whose description records no delay (the G1's) has none, and the gap names it.
- The runtime's drive feedback goes through the training plant's measured models where the profile has them (the V1): whole encoder counts, the motor encoder's velocity in whole increments per sample (0x34CA, no noise added: none is measured) and torque noise (0.05 to 0.46 Nm), held between samples 3.0 to 7.5 ms apart and published 2.24 ms after one ([Drive feedback as the master reads it](runtime.md#drive-feedback-as-the-master-reads-it)). The sample spacings are drawn independently (the measured lag-1 autocorrelation is -0.40), the publish delay is its median, and there is no position offset. The position's one-count jitter is left to Controls' fake bank.
- The backend's `mode_ramp_s` (the ramp when a drive's mode is enabled or disabled) and its control period's jitter are not modeled: the ramp is the controller's behavior and neither has been measured.
- Angular momentum is not conserved under fast joint motion at the 4 ms MJWarp step. A hung robot whose waist and hips move fast picks up a spin about the vertical; the gantry's spreader bar turns it back and damps it ([world.md](world.md#suspended-the-lab-gantry)).

For the drive model this means the applied torque follows the law within the step, with no current-loop dynamics, and unless the winding I²t limit is on, a drive can hold its peak torque indefinitely. Gearbox losses are only the joints' Coulomb friction and viscous damping from actuators.yaml, plus the back-drive friction of an off drive. There is no integral term. The cranks' stops are enforced by the solver on MJWarp (see [The crank stops](#the-crank-stops)); the drive model itself does not clamp a crank's target to them.
